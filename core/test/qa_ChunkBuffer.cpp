#include <boost/ut.hpp>

#include <gnuradio-4.0/ChunkBuffer.hpp>
#include <gnuradio-4.0/ChunkPool.hpp>
#include <gnuradio-4.0/MemoryAllocators.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/Tensor.hpp>
#include <gnuradio-4.0/ValueMap.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory_resource>
#include <ranges>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace boost::ut;

namespace {
using gr::pmt::ValueMap;
using gr::pmt::ValueMapView;

struct TestRecord {
    std::size_t                sequence{};
    std::span<const std::byte> payload{};
};

static_assert(std::is_trivially_copyable_v<TestRecord>);
static_assert(gr::BufferLike<gr::ChunkBuffer<TestRecord, gr::ProducerType::Single>>);

struct CountingDefaultResource : std::pmr::memory_resource {
    std::pmr::memory_resource* upstream   = std::pmr::new_delete_resource();
    std::size_t                nAllocated = 0UZ;

    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        ++nAllocated;
        return upstream->allocate(bytes, alignment);
    }
    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override { upstream->deallocate(p, bytes, alignment); }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

// distinct small packed map per tag (each blob ~300 B with the default 8-entry reservation)
[[nodiscard]] ValueMap makeMap(int i) {
    ValueMap m;
    m.insert_or_assign("idx", std::int32_t{i});
    m.insert_or_assign("rate", 48'000.0f + static_cast<float>(i));
    return m;
}

[[nodiscard]] bool publishTag(gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::Writer& w, std::size_t index, const ValueMap& m) {
    auto span = w.tryReserve(1UZ);
    if (span.size() == 0UZ) {
        return false;
    }
    const std::span<const std::byte> blob   = gr::tagPayloadBlob(m);
    const std::span<std::byte>       stored = span.storeBlob(0UZ, blob, gr::pmt::kBlobAlignment);
    if (stored.size() != blob.size()) {
        return false;
    }
    span[0UZ] = gr::makeStoredTag(index, stored);
    span.publish(1UZ);
    return true;
}

// publish n tags (index = k * 10) and return the originals for later comparison
[[nodiscard]] std::vector<ValueMap> publishTags(gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::Writer& w, int n) {
    std::vector<ValueMap> originals;
    originals.reserve(static_cast<std::size_t>(n));
    for (int k = 0; k < n; ++k) {
        ValueMap   m  = makeMap(k);
        const bool ok = publishTag(w, static_cast<std::size_t>(k) * 10UZ, m);
        expect(ok) << "publishTag must not backpressure in a sized buffer";
        originals.push_back(std::move(m));
    }
    return originals;
}

struct DeviceOnlyResource final : gr::MemoryResource {
    [[nodiscard]] gr::MemoryResourceCapabilities capabilities() const noexcept override { return {.deviceOnly = true}; }

    void* do_allocate(std::size_t bytes, std::size_t alignment) override { return ::operator new(bytes, std::align_val_t{alignment}); }
    void  do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override { ::operator delete(p, bytes, std::align_val_t{alignment}); }
};

template<typename T, gr::ProducerType producerType>
[[nodiscard]] std::size_t deviceOnlySlotBytes() {
    DeviceOnlyResource               deviceOnly;
    gr::ChunkBuffer<T, producerType> buffer(8UZ, std::pmr::polymorphic_allocator<T>(&deviceOnly));
    auto                             writer = buffer.new_writer();
    const auto                       span   = writer.tryReserve(1UZ);
    const auto                       area   = span.slotArea();
    return area.slots == nullptr ? 0UZ : area.count * area.slotBytes;
}

[[nodiscard]] bool sameMap(const ValueMapView& view, const ValueMap& owning) { return view == static_cast<const ValueMapView&>(owning); }
} // namespace

const boost::ut::suite<"ChunkBuffer"> _chunkBuffer = [] {
    "direct descriptor assignment works without blobs"_test = [] {
        gr::ChunkBuffer<std::uint32_t, gr::ProducerType::Single> buf(8UZ);

        auto w = buf.new_writer();
        auto r = buf.new_reader();
        {
            auto span = w.reserve(3UZ);
            expect(eq(span.size(), 3UZ));
            span[0UZ] = 11U;
            span[1UZ] = 22U;
            span[2UZ] = 33U;
            span.publish(3UZ);
        }

        auto read = r.get();
        expect(eq(read.size(), 3UZ));
        expect(eq(read[0UZ], 11U));
        expect(eq(read[1UZ], 22U));
        expect(eq(read[2UZ], 33U));
        expect(read.consume(3UZ));
    };

    "a writer span is empty exactly when it claimed no slot, as a full buffer leaves it"_test = [] {
        gr::ChunkBuffer<std::uint32_t, gr::ProducerType::Single> buf(8UZ);

        auto w = buf.new_writer();
        auto r = buf.new_reader();
        {
            auto span = w.reserve(buf.size());
            expect(!span.empty());
            span.publish(span.size());
        }
        auto span = w.tryReserve(1UZ);
        expect(span.empty()) << "no slot is free until the reader consumes";
        expect(eq(span.size(), 0UZ));
        expect(eq(r.available(), buf.size()));
    };

    "blobs of odd sizes stored one after another each start on the ValueMap blob alignment"_test = [] {
        gr::allocator::pmr::CountingResource                  upstream;
        gr::ChunkBuffer<TestRecord, gr::ProducerType::Single> buf(8UZ, gr::ChunkBuffer<TestRecord, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 4096UZ);
        constexpr std::array<std::size_t, 4>                  kOddSizes{911UZ, 1UZ, 1290UZ, 7UZ};
        const std::vector<std::byte>                          bytes(1290UZ, std::byte{0x5A});

        auto w    = buf.new_writer();
        auto span = w.reserve(kOddSizes.size());
        expect(eq(span.size(), kOddSizes.size()));
        for (std::size_t i = 0UZ; i < kOddSizes.size(); ++i) {
            const std::span<std::byte> stored = span.storeBlob(i, std::span<const std::byte>(bytes).first(kOddSizes[i]), gr::pmt::kBlobAlignment);
            expect(eq(stored.size(), kOddSizes[i]));
            expect(eq(reinterpret_cast<std::uintptr_t>(stored.data()) % gr::pmt::kBlobAlignment, 0UZ)) << "blob" << i << "of" << kOddSizes[i] << "bytes";
            span[i] = TestRecord{.sequence = i, .payload = stored};
        }
        span.publish(kOddSizes.size());
    };

    "generic blob-backed descriptors round-trip without Tag or ValueMap"_test = [] {
        gr::allocator::pmr::CountingResource                  upstream;
        gr::ChunkBuffer<TestRecord, gr::ProducerType::Single> buf(8UZ, gr::ChunkBuffer<TestRecord, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 256UZ);
        constexpr std::array<std::byte, 5>                    payload{std::byte{0x01}, std::byte{0x02}, std::byte{0x03}, std::byte{0x04}, std::byte{0x05}};

        auto w = buf.new_writer();
        auto r = buf.new_reader();
        {
            auto span = w.reserve(2UZ);
            expect(eq(span.size(), 2UZ));
            span[0UZ]                         = TestRecord{.sequence = 41UZ, .payload = {}};
            const std::span<std::byte> stored = span.storeBlob(1UZ, payload, 1UZ);
            expect(eq(stored.size(), payload.size()));
            span[1UZ] = TestRecord{.sequence = 42UZ, .payload = stored};
            span.publish(2UZ);
        }

        {
            auto read = r.get();
            expect(eq(read.size(), 2UZ));
            expect(eq(read[0UZ].sequence, 41UZ));
            expect(read[0UZ].payload.empty());
            expect(eq(read[1UZ].sequence, 42UZ));
            expect(std::ranges::equal(read[1UZ].payload, payload));
            expect(read.consume(2UZ));
        }
        buf.houseKeeping(gr::HouseKeepDepth::Deep);
        expect(eq(buf.pool().residentChunks(), 0UZ));
    };

    "content round-trips and lower_bound-by-index works on the descriptor span (R7 reader side)"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(64UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto       w         = buf.new_writer();
        auto       r         = buf.new_reader();
        const auto originals = publishTags(w, 6);

        auto span = r.get();
        expect(eq(span.size(), 6UZ));

        for (std::size_t k = 0; k < span.size(); ++k) {
            expect(eq(span[k].index, static_cast<std::size_t>(k) * 10UZ));
            expect(sameMap(span[k].map, originals[k])) << "Tag view aliases the chunk bytes and matches the published map";
        }

        // the central reader-side claim, exercised at runtime: random-access + &Tag::index projection
        auto it = std::ranges::lower_bound(span, std::size_t{30U}, std::ranges::less{}, &gr::Tag::index);
        expect((it != span.end()) and eq(it->index, std::size_t{30U}));
        expect(span.consume(6UZ));
    };

    "blobs span multiple chunks intact (bip-packed, cross-boundary)"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ); // small ⇒ a couple dozen tags need several chunks

        auto       w         = buf.new_writer();
        auto       r         = buf.new_reader();
        const auto originals = publishTags(w, 24);

        expect(buf.pool().residentChunks() >= 2UZ) << "24 tags must straddle more than one chunk";

        auto span = r.get();
        expect(eq(span.size(), 24UZ));
        bool allEqual = true;
        for (std::size_t k = 0; k < span.size(); ++k) {
            allEqual = allEqual and sameMap(span[k].map, originals[k]);
        }
        expect(allEqual) << "every blob intact across chunk boundaries";
        expect(span.consume(24UZ));
    };

    "UAF guard: a got-but-not-consumed chunk is NOT reclaimed; consume then release"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(64UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto       w         = buf.new_writer();
        auto       r         = buf.new_reader();
        const auto originals = publishTags(w, 3); // one chunk

        {
            auto span = r.get(); // got, NOT consumed
            expect(eq(span.size(), 3UZ));

            buf.houseKeeping(gr::HouseKeepDepth::Deep); // gating cursor unmoved ⇒ chunk pinned
            expect(eq(buf.pool().freeChunks(), 0UZ)) << "chunk must NOT be released while a reader holds views";
            expect(ge(buf.pool().residentChunks(), 1UZ));
            expect(sameMap(span[0].map, originals[0])) << "view still valid after housekeeping";

            expect(span.consume(3UZ)); // now consumed
        }
        buf.houseKeeping(gr::HouseKeepDepth::Deep); // drained ⇒ released + returned upstream
        expect(eq(buf.pool().residentChunks(), 0UZ)) << "drained chunk returns to upstream under Deep";
    };

    "SIMO: chunks reclaim only behind the slowest reader"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto w      = buf.new_writer();
        auto r1     = buf.new_reader();
        auto r2     = buf.new_reader(); // both registered before publishing
        std::ignore = publishTags(w, 24);
        expect(ge(buf.pool().residentChunks(), 2UZ));

        {
            auto s1 = r1.get();
            expect(s1.consume(s1.size())); // r1 fully consumed
        }
        buf.houseKeeping(gr::HouseKeepDepth::Deep);
        expect(ge(buf.pool().residentChunks(), 2UZ)) << "r2 still lagging ⇒ nothing released";

        {
            auto s2 = r2.get();
            expect(s2.consume(s2.size())); // r2 catches up
        }
        buf.houseKeeping(gr::HouseKeepDepth::Deep);
        expect(eq(buf.pool().residentChunks(), 0UZ)) << "both consumed ⇒ all chunks reclaimed";
    };

    "chunks reclaim without readers"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto w      = buf.new_writer();
        std::ignore = publishTags(w, 24);
        expect(ge(buf.pool().residentChunks(), 2UZ));

        buf.houseKeeping(gr::HouseKeepDepth::Deep);
        expect(eq(buf.pool().residentChunks(), 0UZ));
    };

    "return-policy knob rides HouseKeepDepth: Shallow keeps resident, Deep returns upstream"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto w      = buf.new_writer();
        auto r      = buf.new_reader();
        std::ignore = publishTags(w, 24);
        {
            auto s = r.get();
            expect(s.consume(s.size()));
        }

        const std::size_t deallocsBeforeShallow = upstream.deallocCount; // the descriptors share the resource
        buf.houseKeeping(gr::HouseKeepDepth::Shallow);                   // dead chunks → pool free-list, NOT upstream
        expect(gt(buf.pool().freeChunks(), 0UZ));
        expect(gt(buf.pool().residentChunks(), 0UZ));
        expect(eq(upstream.deallocCount, deallocsBeforeShallow)) << "Shallow keeps RAM resident for fast re-acquire";

        buf.houseKeeping(gr::HouseKeepDepth::Deep); // now hand it back
        expect(eq(buf.pool().residentChunks(), 0UZ));
        expect(gt(upstream.deallocCount, deallocsBeforeShallow)) << "Deep returns idle RAM upstream";
    };

    "steady state is allocation-free: warm-up grows, then chunks recycle from the free-list"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto w = buf.new_writer();
        auto r = buf.new_reader();

        auto roundTrip = [&] {
            std::ignore = publishTags(w, 16);
            {
                auto s = r.get();
                expect(s.consume(s.size()));
            } // release the span before housekeeping (mirrors the scheduler: housekeeping runs between work() calls)
            buf.houseKeeping(gr::HouseKeepDepth::Shallow); // keep chunks resident on the free-list
        };

        roundTrip(); // warm-up: grows the pool to the working set
        const std::size_t allocsAfterWarmup = upstream.allocCount;
        expect(gt(allocsAfterWarmup, 0UZ));

        for (int round = 0; round < 5; ++round) {
            roundTrip();
        }
        expect(eq(upstream.allocCount, allocsAfterWarmup)) << "steady state touches no upstream — chunks reused from the free-list";
    };

    "recycling (Shallow): a second burst reuses the first burst's returned chunks (peak-concurrent, not Σ)"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> edgeA(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto wA                 = edgeA.new_writer();
        auto rA                 = edgeA.new_reader();
        std::ignore             = publishTags(wA, 24); // first burst
        const std::size_t peakA = edgeA.pool().residentChunks();
        expect(ge(peakA, 2UZ));
        {
            auto s = rA.get();
            expect(s.consume(s.size()));
        }
        edgeA.houseKeeping(gr::HouseKeepDepth::Shallow); // A drains → its chunks go to the shared free-list
        expect(eq(edgeA.pool().freeChunks(), peakA));
        const std::size_t allocsAfterA = upstream.allocCount;

        std::ignore = publishTags(wA, 24); // second burst of the same size, temporally disjoint
        expect(eq(upstream.allocCount, allocsAfterA)) << "B reused A's freed chunks — no new upstream allocation";
        expect(eq(edgeA.pool().residentChunks(), peakA)) << "resident ≈ one edge's worth (peak-concurrent), not 2N";
        {
            auto s = rA.get();
            expect(s.consume(s.size()));
        }
    };

    "owned pool: blobs draw from the injected (descriptor-allocator) resource, not a global pool"_test = [] {
        gr::allocator::pmr::CountingResource upstream;
        // no explicit ChunkPool: the buffer owns one whose upstream is the descriptor allocator's resource
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(64UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto       w         = buf.new_writer();
        auto       r         = buf.new_reader();
        const auto originals = publishTags(w, 6);
        expect(gt(upstream.allocCount, 0UZ)) << "tag blobs (and the descriptor ring) allocate from the injected resource";

        {
            auto span = r.get();
            expect(eq(span.size(), 6UZ));
            bool allEqual = true;
            for (std::size_t k = 0; k < span.size(); ++k) {
                allEqual = allEqual and sameMap(span[k].map, originals[k]);
            }
            expect(allEqual) << "content round-trips through the owned pool";
            expect(span.consume(6UZ));
        } // release the span first: the gating cursor advances on release, not consume()

        const std::size_t deallocBefore = upstream.deallocCount;
        buf.houseKeeping(gr::HouseKeepDepth::Deep);
        expect(gt(upstream.deallocCount, deallocBefore)) << "Deep returns the owned pool's chunks to the injected resource";
    };

    "owned pool: steady state is allocation-free (Shallow recycles from the free-list)"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto w = buf.new_writer();
        auto r = buf.new_reader();

        auto roundTrip = [&] {
            std::ignore = publishTags(w, 16);
            {
                auto s = r.get();
                expect(s.consume(s.size()));
            }
            buf.houseKeeping(gr::HouseKeepDepth::Shallow); // active-work cadence: keep chunks resident
        };

        roundTrip(); // warm-up grows the owned pool to the working set
        const std::size_t allocsAfterWarmup = upstream.allocCount;
        expect(gt(allocsAfterWarmup, 0UZ));

        for (int round = 0; round < 5; ++round) {
            roundTrip();
        }
        expect(eq(upstream.allocCount, allocsAfterWarmup)) << "owned-pool steady state touches no upstream — the MCU no-heap path";
    };

    "jumbo tag (blob > chunk size) round-trips via the oversized size-class — no silent drop"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buf(64UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 256UZ); // small chunk so an ordinary map is jumbo

        ValueMap big;
        big.insert_or_assign("payload", std::string(400, 'x')); // single large value ⇒ blob exceeds a standard chunk
        expect(gt(big.blob().size(), 256UZ)) << "precondition: the blob must exceed the standard chunk size";

        auto w = buf.new_writer();
        auto r = buf.new_reader();
        expect(publishTag(w, 7UZ, big)) << "jumbo publish must succeed (oversized size-class), not backpressure or drop";

        {
            auto span = r.get();
            expect(eq(span.size(), 1UZ));
            expect(eq(span[0].index, std::size_t{7U}));
            expect(sameMap(span[0].map, big)) << "jumbo blob content intact end-to-end (the qa_Tags forward-loss case)";
            expect(span.consume(1UZ));
        }
        buf.houseKeeping(gr::HouseKeepDepth::Deep);
        expect(eq(buf.pool().residentChunks(), 0UZ)) << "a Deep pass returns the released oversized chunk upstream";
        expect(eq(buf.pool().freeChunks(), 0UZ)) << "oversized chunks never land on the recyclable free-list";
    };

    "recycling (Deep): idle RAM returns upstream (available elsewhere); a second burst re-acquires it"_test = [] {
        gr::allocator::pmr::CountingResource               upstream;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> edgeA(128UZ, gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>::DescAllocator{&upstream}, 0UZ, 1024UZ);

        auto wA     = edgeA.new_writer();
        auto rA     = edgeA.new_reader();
        std::ignore = publishTags(wA, 24);
        {
            auto s = rA.get();
            expect(s.consume(s.size()));
        }
        edgeA.houseKeeping(gr::HouseKeepDepth::Deep); // eager return: A's RAM goes back to the shared upstream
        expect(eq(edgeA.pool().residentChunks(), 0UZ)) << "A's chunks fully returned — RAM available elsewhere";
        expect(gt(upstream.deallocCount, 0UZ));
        const std::size_t allocsAfterADeep = upstream.allocCount;

        std::ignore = publishTags(wA, 24); // B must re-acquire from upstream — the cost of eager return
        expect(gt(upstream.allocCount, allocsAfterADeep)) << "B re-allocates — the re-acquire cost of returning RAM elsewhere";
        {
            auto s = rA.get();
            expect(s.consume(s.size()));
        }
    };
};

const boost::ut::suite<"ChunkBuffer fan-in"> _chunkBufferFanIn = [] {
    using namespace boost::ut;

    // a blob filed at the publish cursor rather than at its own claimed position lets housekeeping recycle a live chunk
    "a blob survives housekeeping while another producer is mid-claim"_test = [] {
        using Buffer = gr::ChunkBuffer<gr::pmt::ValueMapView, gr::ProducerType::Multi>;
        Buffer buffer(64UZ);
        auto   reader  = buffer.new_reader();
        auto   writerA = buffer.new_writer();
        auto   writerB = buffer.new_writer();

        const auto storeEventAt = [](auto& span, std::int64_t seq) {
            gr::pmt::StackValueMap<1UZ, 32UZ> event;
            expect(event.view().try_emplace(std::string_view{"seq"}, seq));
            const std::span<const std::byte> image  = event.view().blob();
            const std::span<std::byte>       stored = span.storeBlob(0UZ, image, gr::pmt::kBlobAlignment);
            expect(eq(stored.size(), image.size()));
            span[0] = gr::pmt::ValueMap::makeView(stored);
        };

        { // A claims the earlier slot but B files its blob first, so the store order does not follow the claim order
            auto spanA = writerA.template reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            auto spanB = writerB.template reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            storeEventAt(spanB, 200);
            storeEventAt(spanA, 100);
            spanA.publish(1UZ);
            spanB.publish(1UZ);
        }

        {
            auto first = reader.template get<gr::SpanReleasePolicy::ProcessAll>(1UZ);
            expect(eq(first.size(), 1UZ));
        }
        buffer.houseKeeping(gr::HouseKeepDepth::Shallow);
        {
            auto span = writerA.template reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            storeEventAt(span, 300);
            span.publish(1UZ);
        }

        auto rest = reader.template get<gr::SpanReleasePolicy::ProcessNone>(2UZ);
        expect(eq(rest.size(), 2UZ));
        const std::int64_t* stillThere = rest[0].get_if<std::int64_t>(std::string_view{"seq"});
        expect(stillThere != nullptr) << "an unread event must still decode after housekeeping";
        if (stillThere != nullptr) {
            expect(eq(*stillThere, std::int64_t{200})) << std::format("unread event read back as {}, so its chunk was recycled", *stillThere);
        }
    };
};

const boost::ut::suite<"ChunkBuffer threads"> _chunkBufferThreads = [] {
    using namespace std::chrono_literals;
    static constexpr std::size_t kChunkBytes = 1024UZ; // a few tags per chunk, so chunks seal and recycle throughout

    "a reader on another thread decodes every tag intact while the single producer housekeeps its own ring"_test = [] {
        static constexpr int                               kTags = 20'000;
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buffer(16UZ, 0UZ, kChunkBytes);
        auto                                               writer = buffer.new_writer();
        auto                                               reader = buffer.new_reader();
        std::atomic<bool>                                  giveUp{false};

        std::thread producer([&buffer, &writer, &giveUp] {
            for (int k = 0; k < kTags && !giveUp.load(std::memory_order_relaxed);) {
                if (publishTag(writer, static_cast<std::size_t>(k), makeMap(k))) {
                    ++k;
                }
                if (k % 8 == 0) {
                    buffer.houseKeeping(k % 64 == 0 ? gr::HouseKeepDepth::Deep : gr::HouseKeepDepth::Shallow);
                }
            }
        });

        const auto  deadline        = std::chrono::steady_clock::now() + 60s;
        int         received        = 0;
        std::size_t mismatches      = 0UZ;
        std::size_t refusedConsumes = 0UZ;
        while (received < kTags && std::chrono::steady_clock::now() < deadline) {
            auto in = reader.get();
            for (const gr::Tag& arrived : in) {
                mismatches += arrived.index != static_cast<std::size_t>(received) || !sameMap(arrived.map, makeMap(received)) ? 1UZ : 0UZ;
                ++received;
            }
            refusedConsumes += in.consume(in.size()) ? 0UZ : 1UZ;
        }
        giveUp.store(true, std::memory_order_relaxed);
        producer.join();
        expect(eq(received, kTags)) << "every published tag arrives before the deadline";
        expect(eq(refusedConsumes, 0UZ));
        expect(eq(mismatches, 0UZ)) << "a tag decoded with another tag's index or content, so a chunk was recycled while unread";
    };

    "events from two producer threads arrive intact and in each producer's order while both housekeep the shared ring"_test = [] {
        static constexpr std::int64_t                          kEventsPerProducer = 10'000;
        static constexpr std::int64_t                          kSecondProducer    = 1'000'000; // producer B's sequence numbers start here
        gr::ChunkBuffer<ValueMapView, gr::ProducerType::Multi> buffer(16UZ, 0UZ, kChunkBytes);
        auto                                                   reader  = buffer.new_reader();
        auto                                                   writerA = buffer.new_writer();
        auto                                                   writerB = buffer.new_writer();
        std::atomic<bool>                                      giveUp{false};
        std::atomic<std::size_t>                               storeFailures{0UZ};

        const auto produce = [&buffer, &giveUp, &storeFailures](auto& writer, std::int64_t first) {
            for (std::int64_t seq = first; seq < first + kEventsPerProducer && !giveUp.load(std::memory_order_relaxed);) {
                auto span = writer.tryReserve(1UZ);
                if (span.empty()) {
                    buffer.houseKeeping(gr::HouseKeepDepth::Shallow);
                    continue;
                }
                gr::pmt::StackValueMap<1UZ, 32UZ> event;
                std::ignore                             = event.view().try_emplace(std::string_view{"seq"}, seq);
                const std::span<const std::byte> image  = event.view().blob();
                const std::span<std::byte>       stored = span.storeBlob(0UZ, image, gr::pmt::kBlobAlignment);
                storeFailures.fetch_add(stored.size() == image.size() ? 0UZ : 1UZ, std::memory_order_relaxed);
                span[0] = ValueMap::makeView(stored);
                span.publish(1UZ);
                if (++seq % 8 == 0) {
                    buffer.houseKeeping(gr::HouseKeepDepth::Shallow);
                }
            }
        };
        std::thread producerA([&] { produce(writerA, 0); });
        std::thread producerB([&] { produce(writerB, kSecondProducer); });

        const auto   deadline        = std::chrono::steady_clock::now() + 60s;
        std::int64_t nextA           = 0;
        std::int64_t nextB           = kSecondProducer;
        std::size_t  mismatches      = 0UZ;
        std::size_t  refusedConsumes = 0UZ;
        while ((nextA < kEventsPerProducer || nextB < kSecondProducer + kEventsPerProducer) && std::chrono::steady_clock::now() < deadline) {
            auto in = reader.get();
            for (const ValueMapView& event : in) {
                const std::int64_t* seq = event.get_if<std::int64_t>(std::string_view{"seq"});
                if (seq == nullptr) {
                    ++mismatches;
                } else if (*seq < kSecondProducer) {
                    mismatches += *seq != nextA++ ? 1UZ : 0UZ;
                } else {
                    mismatches += *seq != nextB++ ? 1UZ : 0UZ;
                }
            }
            refusedConsumes += in.consume(in.size()) ? 0UZ : 1UZ;
        }
        giveUp.store(true, std::memory_order_relaxed);
        producerA.join();
        producerB.join();
        expect(eq(storeFailures.load(), 0UZ)) << "an uncapped pool always stores the blob";
        expect(eq(nextA, kEventsPerProducer)) << "every event of producer A arrives before the deadline";
        expect(eq(nextB, kSecondProducer + kEventsPerProducer)) << "every event of producer B arrives before the deadline";
        expect(eq(refusedConsumes, 0UZ));
        expect(eq(mismatches, 0UZ)) << "an event decoded out of its producer's order or not at all, so a chunk was recycled while unread";
    };
};

const boost::ut::suite<"ChunkBuffer zero capacity"> _chunkBufferZeroCapacity = [] {
    "a zero-capacity buffer allocates nothing and has no readers, writers or content"_test = [] {
        CountingDefaultResource          counting;
        std::pmr::memory_resource* const previous = std::pmr::set_default_resource(&counting);
        {
            gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buffer(0UZ);
            auto                                               writer = buffer.new_writer();
            auto                                               reader = buffer.new_reader();
            expect(eq(buffer.size(), 0UZ));
            expect(eq(buffer.n_writers(), 0UZ));
            expect(eq(buffer.n_readers(), 0UZ));
            expect(writer.bufferIdentity() == nullptr);
            expect(reader.bufferIdentity() == nullptr);
            buffer.houseKeeping(gr::HouseKeepDepth::Deep);
        }
        std::pmr::set_default_resource(previous);
        expect(eq(counting.nAllocated, 0UZ)) << "allocations from the default resource";
    };

    "a span reserved from a zero-capacity writer is empty and answers its blob queries"_test = [] {
        gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single> buffer(0UZ);
        auto                                               writer = buffer.new_writer();
        auto                                               span   = writer.tryReserve(1UZ);
        expect(eq(span.size(), 0UZ));
        expect(span.blobsHostAddressable());
        expect(eq(span.storeBlob(0UZ, {}, gr::pmt::kBlobAlignment).size(), 0UZ));
        expect(eq(span.slotArea().count, 0UZ));
    };
};

const boost::ut::suite<"ChunkBuffer device-only slot area"> _chunkBufferSlotArea = [] {
    "a device-only event ring keeps one payload slot per descriptor"_test = [] { expect(eq(deviceOnlySlotBytes<ValueMapView, gr::ProducerType::Multi>(), 8UZ * gr::kDeviceEventSlotBytes)); };

    "a device-only tensor ring has no event slot area"_test = [] { expect(eq(deviceOnlySlotBytes<gr::TensorView<float>, gr::ProducerType::Single>(), 0UZ)); };

    "a device-only tag ring has no event slot area"_test = [] { expect(eq(deviceOnlySlotBytes<gr::Tag, gr::ProducerType::Single>(), 0UZ)); };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
