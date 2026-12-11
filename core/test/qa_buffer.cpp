#include <algorithm>
#include <array>
#include <complex>
#include <cstdio>
#include <mutex>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/ut.hpp>

#include <gnuradio-4.0/meta/formatter.hpp>

#include <gnuradio-4.0/Buffer.hpp>
#include <gnuradio-4.0/BufferSkeleton.hpp>
#include <gnuradio-4.0/CircularBuffer.hpp>
#include <gnuradio-4.0/HistoryBuffer.hpp>
#include <gnuradio-4.0/Sequence.hpp>
#include <gnuradio-4.0/WaitStrategy.hpp>
#include <gnuradio-4.0/test/AbortsWith.hpp>
#include <gnuradio-4.0/thread/thread_affinity.hpp>

template<gr::WaitStrategyLike auto wait = gr::NoWaitStrategy()>
struct TestStruct {
    [[nodiscard]] constexpr bool test() const noexcept { return true; }
};

struct AllocatorPortable {};
struct AllocatorPosix {};
using CircularBufferSingle = gr::CircularBuffer<int32_t, std::dynamic_extent, gr::ProducerType::Single>;
using CircularBufferMulti  = gr::CircularBuffer<int32_t, std::dynamic_extent, gr::ProducerType::Multi>;

template<typename TCircularBuffer, typename TAllocator>
struct CircularBufferTestTypes {
    using CircularBuffer = TCircularBuffer;
    using Allocator      = TAllocator;

    constexpr static bool isMulti = std::is_same_v<TCircularBuffer, CircularBufferMulti>;
    constexpr static bool isPosix = std::is_same_v<TAllocator, AllocatorPosix>;
};

using CircularBufferTypesToTest = std::tuple< //
#ifdef HAS_POSIX_MAP_INTERFACE
    CircularBufferTestTypes<CircularBufferSingle, AllocatorPosix>, //
    CircularBufferTestTypes<CircularBufferMulti, AllocatorPosix>,  //
#endif
    CircularBufferTestTypes<CircularBufferSingle, AllocatorPortable>, //
    CircularBufferTestTypes<CircularBufferMulti, AllocatorPortable>>;

const boost::ut::suite BasicConceptsTests = [] {
    using namespace boost::ut;

    "BasicConcepts"_test = []<typename T> {
        using namespace gr;

        const auto      allocator = (std::is_same_v<typename T::Allocator, AllocatorPosix>) ? gr::double_mapped_memory_resource::allocator<int32_t>() : std::pmr::polymorphic_allocator<int32_t>();
        BufferLike auto buffer    = typename T::CircularBuffer(1024, allocator);

        auto typeName = std::format("test({}-{})", reflection::type_name<typename T::CircularBuffer>(), reflection::type_name<typename T::Allocator>());
        std::println("BasicConcepts: {}", typeName);

        // N.B. GE because some buffers need to intrinsically allocate more to meet e.g. page-size requirements
        expect(ge(buffer.size(), 1024UZ)) << "for " << typeName << "\n";

        // compile-time interface tests
        BufferReaderLike auto reader = buffer.new_reader(); // tests matching read concept
        BufferWriterLike auto writer = buffer.new_writer(); // tests matching write concept

        static_assert(std::is_same_v<decltype(reader.buffer().new_reader()), decltype(reader)>);
        static_assert(std::is_same_v<decltype(reader.buffer().new_writer()), decltype(writer)>);
        static_assert(std::is_same_v<decltype(writer.buffer().new_writer()), decltype(writer)>);
        static_assert(std::is_same_v<decltype(writer.buffer().new_reader()), decltype(reader)>);

        // runtime interface tests
        expect(eq(reader.available(), 0UZ));
        expect(eq(reader.position(), kInitialCursorValue));
        ReaderSpanLike auto cSpan = reader.get(0UZ);
        expect(eq(cSpan.size(), 0UZ)) << typeName << "\n";
        expect(cSpan.consume(0UZ));

        expect(writer.available() >= buffer.size());

        {
            WriterSpanLike auto value = writer.tryReserve(1);
            expect(eq(1LU, value.size())) << "for " << typeName << "\n";
            value.publish(1);
        }

        { // publish remaining slots
            WriterSpanLike auto value = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(1023);
            expect(eq(1023UZ, value.size())) << "for " << typeName << "\n";
        }

        if constexpr (!T::isPosix) { // no more available slots, some buffers intrinsically allocate more to meet e.g. page-size requirements
            WriterSpanLike auto value = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(10);
            expect(eq(0UZ, value.size())) << "for " << typeName << "\n";
        }
    } | CircularBufferTypesToTest();
};

const boost::ut::suite SequenceTests = [] {
    using namespace boost::ut;

    "Sequence"_test = [] {
        using namespace gr;
#if not defined(__APPLE__)
        expect(eq(alignof(Sequence), 64UZ));
#endif
        expect(eq(0UZ, kInitialCursorValue));
        std::ignore = Sequence();
        std::ignore = Sequence(2);

        auto s1 = Sequence();
        expect(eq(s1.value(), kInitialCursorValue));

        const auto s2 = Sequence(2);
        expect(eq(s2.value(), 2UZ));

        s1.setValue(3);
        expect(eq(s1.value(), 3UZ));

        expect(s1.compareAndSet(3, 4));
        expect(eq(s1.value(), 4UZ));
        expect(!s1.compareAndSet(3, 5));
        expect(eq(s1.value(), 4UZ));

        expect(eq(s1.incrementAndGet(), 5UZ));
        expect(eq(s1.value(), 5UZ));
        expect(eq(s1.addAndGet(2), 7UZ));
        expect(eq(s1.value(), 7UZ));

        std::shared_ptr<std::vector<std::shared_ptr<Sequence>>> sequences{std::make_shared<std::vector<std::shared_ptr<Sequence>>>()};
        expect(eq(gr::detail::getMinimumSequence(*sequences), std::numeric_limits<std::size_t>::max()));
        expect(eq(gr::detail::getMinimumSequence(*sequences, 2), 2UZ));
        sequences->emplace_back(std::make_shared<Sequence>(4));
        expect(eq(gr::detail::getMinimumSequence(*sequences), 4UZ));
        expect(eq(gr::detail::getMinimumSequence(*sequences, 5), 4UZ));
        expect(eq(gr::detail::getMinimumSequence(*sequences, 2), 2UZ));

        auto s3 = std::make_shared<Sequence>(1);

        std::stringstream ss;
        expect(eq(ss.str().size(), 0UZ));
        ss << std::format("{}", *s3);
        expect(not ss.str().empty());
    };
};

const boost::ut::suite<"ReaderCursors"> ReaderCursorsTests = [] {
    using namespace boost::ut;
    using gr::ReaderCursors;

    "a cursor joins at the publish position, and a released one is reused and no longer holds back the writer"_test = [] {
        ReaderCursors readers;
        gr::Sequence  publishCursor{10UZ};
        expect(eq(readers.min(), ReaderCursors::kFree)) << "no reader";

        ReaderCursors::Cursor* first = readers.add(publishCursor);
        expect(eq(first->position.load(), 10UZ));
        publishCursor.setValue(15UZ);
        ReaderCursors::Cursor* second = readers.add(publishCursor);
        expect(eq(second->position.load(), 15UZ));
        expect(eq(readers.min(), 10UZ));

        ReaderCursors::release(first);
        expect(eq(readers.min(), 15UZ));
        ReaderCursors::Cursor* third = readers.add(publishCursor);
        expect(third == first) << "a released cursor is claimed again instead of a new one";

        ReaderCursors::release(second);
        ReaderCursors::release(third);
        expect(eq(readers.min(), ReaderCursors::kFree));
    };

    "the remaining capacity is the ring size less the slots between the slowest reader and the reservation, and never wraps"_test = [] {
        expect(eq(gr::remainingCapacity(8UZ, 4UZ, 4UZ), 8UZ)) << "empty ring";
        expect(eq(gr::remainingCapacity(8UZ, 10UZ, 4UZ), 2UZ));
        expect(eq(gr::remainingCapacity(8UZ, 12UZ, 4UZ), 0UZ)) << "full ring";
        expect(eq(gr::remainingCapacity(8UZ, 20UZ, 4UZ), 0UZ)) << "a joining reader more than one ring behind";
    };

    "readers join and leave on other threads while the writer publishes, and each reads contiguous values"_test = []<typename TProducer>() {
        static constexpr std::size_t kWrites   = 100'000UZ;
        static constexpr std::size_t kChurners = 3UZ;
        static constexpr std::size_t kMaxChunk = 7UZ;

        gr::CircularBuffer<std::size_t, std::dynamic_extent, TProducer::value> buffer(256UZ);
        gr::BufferWriterLike auto                                              writer = buffer.new_writer();
        gr::BufferReaderLike auto                                              steady = buffer.new_reader();
        std::atomic<bool>                                                      steadyDone{false};
        std::atomic<std::size_t>                                               errors{0UZ};

        std::thread              writerThread([&writer] {
            std::size_t nWritten = 0UZ;
            while (nWritten < kWrites) {
                gr::WriterSpanLike auto out = writer.tryReserve(std::min(kMaxChunk, kWrites - nWritten));
                for (std::size_t i = 0UZ; i < out.size(); ++i) {
                    out[i] = nWritten + i;
                }
                nWritten += out.size();
                out.publish(out.size());
            }
        });
        std::thread              steadyThread([&steady, &steadyDone, &errors] {
            std::size_t expected = 0UZ;
            while (expected < kWrites) {
                auto in = steady.get();
                for (const std::size_t value : in) {
                    errors.fetch_add(value != expected++ ? 1UZ : 0UZ);
                }
                errors.fetch_add(in.consume(in.size()) ? 0UZ : 1UZ);
            }
            steadyDone.store(true, std::memory_order_release);
        });
        std::vector<std::thread> churners;
        for (std::size_t c = 0UZ; c < kChurners; ++c) {
            churners.emplace_back([&buffer, &steadyDone, &errors] {
                while (!steadyDone.load(std::memory_order_acquire)) {
                    gr::BufferReaderLike auto reader   = buffer.new_reader();
                    const std::size_t         joinedAt = reader.position();
                    auto                      in       = reader.get();
                    for (std::size_t i = 0UZ; i < in.size(); ++i) {
                        errors.fetch_add(in[i] != joinedAt + i ? 1UZ : 0UZ);
                    }
                    errors.fetch_add(in.consume(in.size()) ? 0UZ : 1UZ);
                }
            });
        }
        writerThread.join();
        steadyThread.join();
        std::ranges::for_each(churners, &std::thread::join);
        expect(eq(errors.load(), 0UZ)) << "values out of order or overwritten while being read";
    } | std::tuple<std::integral_constant<gr::ProducerType, gr::ProducerType::Single>, std::integral_constant<gr::ProducerType, gr::ProducerType::Multi>>{};
};

#if defined(HAS_POSIX_MAP_INTERFACE) && !defined(_GLIBCXX_DEBUG)
const boost::ut::suite DoubleMappedAllocatorTests = [] {
    using namespace boost::ut;

    "DoubleMappedAllocator"_test = [] {
        using Allocator                                       = std::pmr::polymorphic_allocator<int32_t>;
        std::size_t                     size                  = static_cast<std::size_t>(getpagesize()) / sizeof(int32_t);
        auto                            doubleMappedAllocator = gr::double_mapped_memory_resource::allocator<int32_t>();
        std::vector<int32_t, Allocator> vec(size, doubleMappedAllocator);
        expect(eq(vec.size(), size));
        std::iota(vec.begin(), vec.end(), 1);
        for (std::size_t i = 0UZ; i < vec.size(); ++i) {
            expect(eq(vec[i], static_cast<std::int32_t>(i + 1)));
            // to note: can safely read beyond size for this special vector
            expect(eq(vec[size + i], vec[i])); // identical to mirrored copy
        }
    };

#ifdef __linux__
    "deallocate releases both mappings"_test = [] {
        const auto virtualPages = [] -> std::size_t {
            std::size_t pages = 0UZ;
            if (std::FILE* statm = std::fopen("/proc/self/statm", "re"); statm != nullptr) {
                if (std::fscanf(statm, "%zu", &pages) != 1) {
                    pages = 0UZ;
                }
                std::fclose(statm);
            }
            return pages;
        };

        constexpr std::size_t      kRounds  = 64UZ;
        constexpr std::size_t      kAlign   = alignof(std::max_align_t);
        const std::size_t          nBytes   = 64UZ * static_cast<std::size_t>(getpagesize());
        std::pmr::memory_resource* resource = gr::double_mapped_memory_resource::defaultAllocator();

        resource->deallocate(resource->allocate(nBytes, kAlign), nBytes, kAlign); // warm up, so the baseline is steady
        const std::size_t before = virtualPages();
        for (std::size_t i = 0UZ; i < kRounds; ++i) {
            resource->deallocate(resource->allocate(nBytes, kAlign), nBytes, kAlign);
        }
        const std::size_t after = virtualPages();

        // do_allocate maps 2*nBytes; unmapping only nBytes orphans the upper half every round
        expect(ge(before, 1UZ)) << "/proc/self/statm unreadable — cannot judge the mapping balance";
        expect(le(after, before + 8UZ)) << std::format("virtual pages grew {} -> {} over {} alloc/dealloc rounds of {} B (leak would add {} pages)", before, after, kRounds, nBytes, kRounds * nBytes / static_cast<std::size_t>(getpagesize()));
    };
#endif
};
#endif

template<typename Writer, std::size_t N>
void writeVaryingChunkSizes(Writer& writer, std::size_t writerID, std::size_t& errors) {
    gr::thread_pool::thread::setThreadName(std::format("writer#{}", writerID));
    std::size_t pos    = 0;
    std::size_t iWrite = 0;
    while (pos < N) {
        constexpr auto          kChunkSizes = std::array{1UZ, 2UZ, 3UZ, 5UZ, 7UZ, 42UZ};
        const auto              chunkSize   = std::min(kChunkSizes[iWrite % kChunkSizes.size()], N - pos);
        gr::WriterSpanLike auto out         = writer.tryReserve(chunkSize);
        if (out.size() != 0) {
            errors += (writer.nRequestedSamplesToPublish() != 0UZ) ? 1UZ : 0UZ;
            for (std::size_t i = 0UZ; i < out.size(); i++) {
                out[i] = {{0, static_cast<int>(pos + i)}, {1, static_cast<int>(writerID)}};
            }
            out.publish(out.size());
            errors += (writer.nRequestedSamplesToPublish() != chunkSize) ? 1UZ : 0UZ;
            pos += chunkSize;
            ++iWrite;
        }
    }
}

const boost::ut::suite WaitStrategiesTests = [] {
    using namespace boost::ut;

    "WaitStrategies"_test = [] {
        using namespace gr;

        expect(isWaitStrategy<BusySpinWaitStrategy>);
        expect(isWaitStrategy<SleepingWaitStrategy>);
        expect(isWaitStrategy<SleepingWaitStrategy>);
        expect(isWaitStrategy<SpinWaitWaitStrategy>);
        expect(isWaitStrategy<YieldingWaitStrategy>);
        expect(not isWaitStrategy<int>);

        expect(WaitStrategyLike<BusySpinWaitStrategy>);
        expect(WaitStrategyLike<SleepingWaitStrategy>);
        expect(WaitStrategyLike<SleepingWaitStrategy>);
        expect(WaitStrategyLike<SpinWaitWaitStrategy>);
        expect(WaitStrategyLike<YieldingWaitStrategy>);
        expect(not WaitStrategyLike<int>);

        TestStruct a;
        expect(a.test());
    };

    "AtomicMutex keeps a shared count exact under contending threads, whether its waiters sleep or back off"_test = []<typename TSleep>() {
        constexpr std::size_t   kThreads             = 4UZ;
        constexpr std::size_t   kIncrementsPerThread = 100'000UZ;
        gr::AtomicMutex<TSleep> mutex;
        std::size_t             count = 0UZ;
        {
            std::vector<std::jthread> threads;
            for (std::size_t i = 0UZ; i < kThreads; ++i) {
                threads.emplace_back([&mutex, &count] {
                    for (std::size_t n = 0UZ; n < kIncrementsPerThread; ++n) {
                        std::lock_guard lock(mutex);
                        ++count;
                    }
                });
            }
        }
        expect(eq(count, kThreads * kIncrementsPerThread));
    } | std::tuple<gr::DefaultMutexSleep, gr::BackoffSleep>{};
};

const boost::ut::suite UserApiExamples = [] {
    using namespace boost::ut;

    "UserApi"_test = [] {
        using namespace gr;
        BufferLike auto buffer = CircularBuffer<int32_t>(1024);

        BufferWriterLike auto writer = buffer.new_writer();
        { // source only write example
            BufferReaderLike auto localReader = buffer.new_reader();
            expect(eq(localReader.available(), 0UZ));

            expect(ge(writer.available(), buffer.size()));
            {
                WriterSpanLike auto pSpan = writer.tryReserve(10);
                expect(eq(pSpan.size(), 10UZ));
                pSpan.publish(10);
            }
            expect(eq(writer.available(), buffer.size() - 10UZ));
            expect(eq(localReader.available(), 10UZ));
            expect(eq(buffer.n_readers(), 1UZ)); // N.B. circular_buffer<..> specific
        }
        expect(eq(buffer.n_readers(), 0UZ)); // reader not in scope release atomic reader index

        BufferReaderLike auto reader = buffer.new_reader();
        // reader does not know about previous submitted data as it joined only after
        // data has been written <-> needed for thread-safe joining of readers while writing
        expect(eq(reader.available(), 0UZ));
        // populate with some more data
        for (std::size_t i = 0; i < 3; i++) {
            {
                WriterSpanLike auto pSpan = writer.tryReserve(5);
                expect(eq(pSpan.size(), 5UZ));
                pSpan.publish(5);
            }
            expect(eq(reader.available(), (i + 1) * 5)) << std::format("iteration: {}", i);
        }

        // N.B. here using a simple read-only (sink) example:
        for (int i = 0; reader.available() != 0; i++) {
            ReaderSpanLike auto fixedLength = reader.get(3); // 'std::span<const int32_t> fixedLength' is not allowed explicitly
            ReaderSpanLike auto available   = reader.get();
            std::print("iteration {} - fixed-size data[{:2}]: [{}]\n", i, fixedLength.size(), gr::join(fixedLength, ", "));
            std::print("iteration {} - full-size  data[{:2}]: [{}]\n", i, available.size(), gr::join(available, ", "));

            // consume data -> allows corresponding buffer to be overwritten by writer
            // if there are no other reader claiming that buffer segment
            if (fixedLength.consume(fixedLength.size())) {
                // for info-only - since available() can change in parallel
                // N.B. lock-free buffer and other writer may add while processing
                std::print("iteration {} - consumed {} elements - still available: {}\n", i, fixedLength.size(), reader.available());
            } else {
                expect(false) << "could not consume data";
            }
        }
    };

    "writer without readers"_test = [] {
        using namespace gr;
        CircularBuffer<int32_t> buffer(1024);
        BufferWriterLike auto   writer = buffer.new_writer();
        for (int round = 0; round < 3; round++) {
            WriterSpanLike auto span = writer.tryReserve(buffer.size());
            expect(eq(span.size(), buffer.size()));
            span.publish(span.size());
        }
    };
};

const boost::ut::suite<"CircularBuffer<T>"> _circ0 = [] {
    using namespace boost::ut;
    using namespace gr;

    "CircularBuffer"_test = []<typename T>() {
        const auto      allocator = (std::is_same_v<typename T::Allocator, AllocatorPosix>) ? gr::double_mapped_memory_resource::allocator<int32_t>() : std::pmr::polymorphic_allocator<int32_t>();
        BufferLike auto buffer    = typename T::CircularBuffer(1024, allocator);

        std::println("CircularBufferTest: {}", std::format("test({}-{})", gr::meta::type_name<typename T::CircularBuffer>(), gr::meta::type_name<typename T::Allocator>()));

        expect(ge(buffer.size(), 1024u));

        BufferWriterLike auto writer = buffer.new_writer();
        expect(eq(writer.buffer().n_readers(), 0UZ)); // no reader, just writer
        BufferReaderLike auto reader = buffer.new_reader();
        expect(eq(reader.buffer().n_readers(), 1UZ)); // created one reader

        expect(eq(reader.available(), 0UZ));
        expect(eq(reader.get().size(), 0UZ));
#if not defined(__EMSCRIPTEN__) && not defined(NDEBUG) && not defined(_WIN32)
        expect(aborts([&reader] { std::ignore = reader.get(1); }));
#endif
        expect(eq(writer.available(), buffer.size()));
        { // fully fill buffer
            WriterSpanLike auto pSpan = writer.tryReserve(buffer.size());
            pSpan.publish(buffer.size());
        }
        expect(eq(writer.available(), 0UZ));
        expect(eq(reader.available(), buffer.size()));
        expect(eq(reader.get().size(), buffer.size()));
        {
            ReaderSpanLike auto inSpan = reader.get(2);
            expect(eq(inSpan.size(), 2UZ));
            expect(eq(reader.nSamplesConsumed(), 0UZ));
            {
                // Subsequent calls to get(), without calling consume() again, will return maximum of _nSamplesFirstGet (2)
                ReaderSpanLike auto inSpan2 = reader.get(3);
                expect(eq(inSpan2.size(), 2UZ));
                expect(eq(reader.nSamplesConsumed(), 0UZ));
                {
                    ReaderSpanLike auto inSpan3 = reader.get(1);
                    expect(eq(inSpan3.size(), 1UZ));
                    expect(eq(reader.nSamplesConsumed(), 0UZ));
                }
            }
            expect(eq(reader.nSamplesConsumed(), 0UZ));
            expect(!inSpan.isConsumeRequested());

            expect(inSpan.consume(0UZ));
            expect(inSpan.isConsumeRequested());
            expect(eq(reader.nSamplesConsumed(), 0UZ));
        }
        expect(eq(reader.nSamplesConsumed(), 0UZ));
        expect(!reader.isConsumeRequested());
        expect(eq(reader.available(), buffer.size()));

#if not defined(__EMSCRIPTEN__) && not defined(NDEBUG) && not defined(_WIN32)
        expect(aborts([&reader] {
            {
                ReaderSpanLike auto inSpan4 = reader.template get<SpanReleasePolicy::Terminate>(3);
                expect(eq(inSpan4.size(), 3UZ));
                expect(!inSpan4.isConsumeRequested());
            }
        }));
#endif
        {
            ReaderSpanLike auto inSpan5 = reader.template get<SpanReleasePolicy::ProcessNone>(3);
            expect(eq(inSpan5.size(), 3UZ));
            expect(!inSpan5.isConsumeRequested());
        }
        expect(eq(reader.nSamplesConsumed(), 0UZ));
        expect(!reader.isConsumeRequested());
        expect(eq(reader.available(), buffer.size()));
        std::size_t inSpan6Size{0UZ};
        {
            ReaderSpanLike auto inSpan6 = reader.template get<SpanReleasePolicy::ProcessAll>();
            inSpan6Size                 = inSpan6.size();
            expect(eq(inSpan6.size(), reader.available()));
            expect(!inSpan6.isConsumeRequested());
        }
        expect(eq(reader.nSamplesConsumed(), inSpan6Size));
        expect(!reader.isConsumeRequested());
        expect(eq(reader.available(), 0UZ));

        expect(eq(writer.available(), buffer.size()));

        // test buffer wrap around twice
        std::size_t counter = 1;
        for (const int _blockSize : {1, 2, 3, 5, 7, 42}) {
            auto blockSize = static_cast<std::size_t>(_blockSize);
            for (std::size_t i = 0; i < buffer.size(); i++) {
                if (i != 0) {
                    expect(eq(reader.nSamplesConsumed(), blockSize));
                }
                {
                    WriterSpanLike auto pSpan = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(blockSize);
                    expect(eq(pSpan.size(), blockSize));
                    std::iota(pSpan.begin(), pSpan.end(), counter += pSpan.size());
                }
                ReaderSpanLike auto cSpan = reader.get(blockSize);
                expect(eq(cSpan.size(), blockSize));
                expect(eq(cSpan.front(), static_cast<int>(counter)));
                expect(eq(cSpan.back(), static_cast<int>(counter + blockSize - 1)));
                expect(cSpan.consume(blockSize));
                expect(eq(reader.nSamplesConsumed(), 0UZ));
            }
        }
        // basic expert writer api
        for (int k = 0; k < 3; k++) {
            // case 0: write fully reserved data
            {
                WriterSpanLike auto pSpan = writer.tryReserve(4);
                expect(eq(pSpan.size(), 4UZ));
                expect(eq(writer.nRequestedSamplesToPublish(), 0UZ));
                for (std::size_t i = 0; i < pSpan.size(); i++) {
                    pSpan[i] = static_cast<int>(i + 1);
                }
                pSpan.publish(4);
                expect(eq(writer.nRequestedSamplesToPublish(), 4UZ));
            }
            ReaderSpanLike auto cSpan = reader.get();
            expect(eq(cSpan.size(), 4UZ));
            for (std::size_t i = 0; i < cSpan.size(); i++) {
                expect(eq(static_cast<int>(i + 1), cSpan[i])) << "case 0: read index " << i;
            }
            expect(cSpan.consume(4));
        }

        if constexpr (!T::isMulti) { // MultiThreaded does not allow to publish less than reserved
            for (int k = 0; k < 3; k++) {
                // case 1: reserve more than actually written
                const auto cursor_initial = buffer.cursor_sequence().value();
                {
                    WriterSpanLike auto pSpan = writer.tryReserve(4);
                    expect(eq(pSpan.size(), 4UZ));
                    expect(eq(writer.nRequestedSamplesToPublish(), 0UZ));
                    for (std::size_t i = 0; i < pSpan.size(); i++) {
                        pSpan[i] = static_cast<int>(i + 1);
                    }
                    pSpan.publish(2);
                    expect(eq(writer.nRequestedSamplesToPublish(), 2UZ));
                }
                const auto cursor_after = buffer.cursor_sequence().value();
                expect(eq(cursor_initial + 2, cursor_after)) << std::format("cursor sequence moving by two: {} -> {}", cursor_initial, cursor_after);
                ReaderSpanLike auto cSpan = reader.get();
                expect(eq(2UZ, cSpan.size())) << std::format("received {} samples instead of expected 2", cSpan.size());
                for (std::size_t i = 0; i < cSpan.size(); i++) {
                    expect(eq(static_cast<int>(i + 1), cSpan[i])) << "read 1: index " << i;
                }
                expect(cSpan.consume(2));
            }

            for (int k = 0; k < 3; k++) {
                // case 2: reserve using RAII token
                const auto cursor_initial = buffer.cursor_sequence().value();
                {
                    WriterSpanLike auto pSpan = writer.tryReserve(4);
                    expect(eq(pSpan.size(), 4UZ));
                    expect(eq(writer.nRequestedSamplesToPublish(), 0UZ));
                    std::span<int32_t> span = pSpan; // tests conversion operator
                    for (std::size_t i = 0; i < pSpan.size(); i++) {
                        pSpan[i] = static_cast<int>(i + 1);
                        expect(eq(pSpan[i], span[i]));
                    }
                    pSpan.publish(2);
                    expect(eq(writer.nRequestedSamplesToPublish(), 2UZ));
                }
                const auto cursor_after = buffer.cursor_sequence().value();
                expect(eq(cursor_initial + 2, cursor_after)) << std::format("cursor sequence moving by two: {} -> {}", cursor_initial, cursor_after);
                ReaderSpanLike auto cSpan = reader.get();
                expect(eq(2UZ, cSpan.size())) << std::format("received {} samples instead of expected 2", cSpan.size());
                for (std::size_t i = 0; i < cSpan.size(); i++) {
                    expect(eq(static_cast<int>(i + 1), cSpan[i])) << "read 1: index " << i;
                }
                expect(cSpan.consume(2));
            }
        }
    } | CircularBufferTypesToTest();

    "MultiProducerStdMapSingleWriter"_test = [] {
        // Using std::map exposed some race conditions in the multi-producer buffer implementation
        // that did not surface with trivial types. (two readers for good measure, issues occurred also
        // with single reader)
        gr::CircularBuffer<std::map<int, int>, std::dynamic_extent, gr::ProducerType::Multi> buffer(1024);

        gr::BufferWriterLike auto writer  = buffer.new_writer();
        gr::BufferReaderLike auto reader1 = buffer.new_reader();
        gr::BufferReaderLike auto reader2 = buffer.new_reader();

        constexpr auto kWrites      = 200000UZ;
        std::size_t    writerErrors = 0;
        auto           writerThread = std::thread(&writeVaryingChunkSizes<decltype(writer), kWrites>, std::ref(writer), 0Uz, std::ref(writerErrors));

        auto readerFnc = [](auto reader, std::size_t readerID, std::size_t& errors) {
            gr::thread_pool::thread::setThreadName(std::format("reader#{}", readerID));
            std::size_t i = 0;
            while (i < kWrites) {
                auto in = reader.get().get();
                for (auto j = 0UZ; j < in.size(); j++) {
                    auto vIt = in[j].find(0);
                    errors += (vIt == in[j].end()) ? 1UZ : 0UZ;
                    if (vIt != in[j].end()) {
                        errors += (vIt->second != static_cast<int>(i)) ? 1UZ : 0UZ;
                    }
                    i++;
                }
                errors += !in.consume(in.size()) ? 1UZ : 0UZ;
            }
        };

        std::size_t reader1Errors = 0, reader2Errors = 0;
        auto        reader1Thread = std::thread(readerFnc, std::ref(reader1), 0UZ, std::ref(reader1Errors));
        auto        reader2Thread = std::thread(readerFnc, std::ref(reader2), 1UZ, std::ref(reader2Errors));
        writerThread.join();
        reader1Thread.join();
        reader2Thread.join();
        expect(eq(writerErrors, 0UZ)) << "writer errors";
        expect(eq(reader1Errors, 0UZ)) << "reader1 errors";
        expect(eq(reader2Errors, 0UZ)) << "reader2 errors";
    };

    "MultiProducerStdMapMultipleWriters"_test = [] {
        // now actually use multiple writers, and ensure we see all expected values, in a valid order.
        constexpr auto kNWriters = 5UZ;
        constexpr auto kWrites   = 20000UZ;

        gr::CircularBuffer<std::map<int, int>, std::dynamic_extent, gr::ProducerType::Multi> buffer(1024);
        using WriterType                  = decltype(buffer.new_writer());
        gr::BufferReaderLike auto reader1 = buffer.new_reader();
        gr::BufferReaderLike auto reader2 = buffer.new_reader();

        std::vector<WriterType> writers;
        for (std::size_t i = 0UZ; i < kNWriters; i++) {
            writers.push_back(buffer.new_writer());
        }

        std::array<std::size_t, kNWriters> writerErrors{};
        std::array<std::thread, kNWriters> writerThreads;
        for (std::size_t i = 0UZ; i < kNWriters; i++) {
            writerThreads[i] = std::thread(&writeVaryingChunkSizes<decltype(writers[i]), kWrites>, std::ref(writers[i]), i, std::ref(writerErrors[i]));
        }

        struct FirstMismatch {
            std::size_t writer;
            int         expected;
            int         got;
            std::size_t position;
            std::size_t spanStart;
            std::size_t spanSize;
        };
        auto readerFnc = [](auto reader, std::size_t& errors, std::optional<FirstMismatch>& firstMismatch) {
            std::array<int, kNWriters> next{};
            std::size_t                read = 0UZ;
            while (read < kWrites * kNWriters) {
                auto        in       = reader.get().get();
                std::size_t position = read;
                for (const auto& map : in) {
                    const auto valueIt  = map.find(0);
                    const auto writerIt = map.find(1);
                    if (valueIt == map.end() || writerIt == map.end() || writerIt->second < 0 || writerIt->second >= static_cast<int>(kNWriters)) {
                        ++errors;
                        if (!firstMismatch) {
                            firstMismatch = FirstMismatch{.writer = kNWriters, .expected = -1, .got = valueIt == map.end() ? -1 : valueIt->second, .position = position, .spanStart = read, .spanSize = in.size()};
                        }
                        ++position;
                        continue;
                    }
                    const auto writer = static_cast<std::size_t>(writerIt->second);
                    if (valueIt->second != next[writer]) {
                        ++errors;
                        if (!firstMismatch) {
                            firstMismatch = FirstMismatch{.writer = writer, .expected = next[writer], .got = valueIt->second, .position = position, .spanStart = read, .spanSize = in.size()};
                        }
                    }
                    next[writer] = valueIt->second + 1;
                    ++position;
                }
                read += in.size();
                errors += !in.consume(in.size()) ? 1UZ : 0UZ;
            }
        };
        auto describe = [](const std::optional<FirstMismatch>& mismatch) { return mismatch ? std::format("first at #{} (ring {}, span from ring {} of {}): writer {} expected {} got {}", mismatch->position, mismatch->position % 1024UZ, mismatch->spanStart % 1024UZ, mismatch->spanSize, mismatch->writer, mismatch->expected, mismatch->got) : std::string{}; };

        std::size_t                  reader1Errors = 0, reader2Errors = 0;
        std::optional<FirstMismatch> reader1Mismatch, reader2Mismatch;
        auto                         reader1Thread = std::thread(readerFnc, std::ref(reader1), std::ref(reader1Errors), std::ref(reader1Mismatch));
        auto                         reader2Thread = std::thread(readerFnc, std::ref(reader2), std::ref(reader2Errors), std::ref(reader2Mismatch));
        for (std::size_t i = 0; i < kNWriters; i++) {
            writerThreads[i].join();
        }
        reader1Thread.join();
        reader2Thread.join();
        const auto totalWriterErrors = std::accumulate(writerErrors.begin(), writerErrors.end(), 0UZ);
        expect(eq(totalWriterErrors, 0UZ)) << "writer errors";
        expect(eq(reader1Errors, 0UZ)) << "reader1 errors" << describe(reader1Mismatch);
        expect(eq(reader2Errors, 0UZ)) << "reader2 errors" << describe(reader2Mismatch);
    };
};

const boost::ut::suite UserDefinedTypeCasting = [] {
    using namespace boost::ut;
    "UserDefinedTypeCasting"_test = [] {
        using namespace gr;
        BufferLike auto buffer = CircularBuffer<std::complex<float>>(1024);
        expect(ge(buffer.size(), 1024u));

        BufferWriterLike auto writer = buffer.new_writer();
        BufferReaderLike auto reader = buffer.new_reader();
        {
            WriterSpanLike auto pSpan = writer.tryReserve<SpanReleasePolicy::ProcessAll>(2);
            expect(eq(pSpan.size(), 2UZ));
            pSpan[0] = std::complex(1.0f, -1.0f);
            pSpan[1] = std::complex(2.0f, -2.0f);
        }
        expect(eq(reader.available(), 2UZ));
        {
            ReaderSpanLike auto cSpan = reader.get(reader.available());
            expect(eq(cSpan.size(), 2UZ));

            auto const const_bytes = std::as_bytes(static_cast<std::span<const std::complex<float>>>(cSpan));
            expect(eq(const_bytes.size(), cSpan.size() * sizeof(std::complex<float>)));

            auto convertToFloatSpan = [](std::span<const std::complex<float>>& c) -> std::span<const float> {
                return {reinterpret_cast<const float*>(c.data()), c.size() * 2}; // NOSONAR(cpp:S3630) //NOPMD needed
            };
            auto floatArray = convertToFloatSpan(cSpan);
            expect(eq(floatArray[0], +1.0f));
            expect(eq(floatArray[1], -1.0f));
            expect(eq(floatArray[2], +2.0f));
            expect(eq(floatArray[3], -2.0f));

            expect(cSpan.consume(cSpan.size()));
            expect(eq(reader.available(), cSpan.size()));
        }
        expect(eq(reader.available(), 0UZ)); // needed otherwise buffer write will not be called
    };
};

const boost::ut::suite StreamTagConcept = [] {
    using namespace boost::ut;

    "StreamTagConcept"_test = [] {
        // implements a proof-of-concept how stream-tags could be dealt with
        using namespace gr;
        struct alignas(gr::kCacheLine) buffer_tag {
            // N.B. type need to be favourably sized e.g. 1 or a power of 2
            // -> otherwise the automatic buffer sizes are getting very large
            int64_t     index;
            std::string data;
        };
#if not defined(__APPLE__)
        expect(eq(sizeof(buffer_tag), 64UZ)) << "tag size";
#endif
        BufferLike auto buffer    = CircularBuffer<int32_t>(1024);
        BufferLike auto tagBuffer = CircularBuffer<buffer_tag>(32);
        expect(ge(buffer.size(), 1024u));
        expect(ge(tagBuffer.size(), 32u));

        BufferWriterLike auto writer    = buffer.new_writer();
        BufferReaderLike auto reader    = buffer.new_reader();
        BufferWriterLike auto tagWriter = tagBuffer.new_writer();
        BufferReaderLike auto tagReader = tagBuffer.new_reader();

        for (int i = 0; i < 3; i++) { // write-only worker (source) mock-up
            WriterSpanLike auto pSpan = writer.tryReserve<SpanReleasePolicy::ProcessAll>(10);
            expect(eq(pSpan.size(), 10UZ));
            static std::size_t offset = 1;
            std::iota(pSpan.begin(), pSpan.end(), offset);
            offset += pSpan.size();

            WriterSpanLike auto pSpanTag = tagWriter.tryReserve<SpanReleasePolicy::ProcessAll>(1);
            expect(eq(pSpanTag.size(), 1UZ));
            pSpanTag[0] = {static_cast<int64_t>(offset), std::format("<tag data at index {:3}>", offset)};
        }

        { // read-only worker (sink) mock-up
            std::print("read position: {}\n", reader.position());
            ReaderSpanLike auto cSpanData = reader.get(reader.available());
            ReaderSpanLike auto cSpanTags = tagReader.get(tagReader.available());

            std::print("received {} tags\n", cSpanTags.size());
            for (auto& readTag : cSpanTags) {
                std::print("stream-tag @{:3}: '{}'\n", readTag.index, readTag.data);
            }

            expect(cSpanData.consume(cSpanData.size()));
            expect(cSpanTags.consume(cSpanTags.size())); // N.B. consume tag based on expiry
        }
    };
};

const boost::ut::suite NonPowerTwoTests = [] {
    using namespace boost::ut;
    using namespace gr;

    "std::vector<T>"_test = [] {
        using Type                     = std::vector<int>;
        constexpr std::size_t typeSize = sizeof(std::vector<int>);
        expect(not std::has_single_bit(typeSize)) << "type is non-power-of-two";
        BufferLike auto buffer = CircularBuffer<Type>(1024);
        expect(ge(buffer.size(), 1024u));

        BufferWriterLike auto writer = buffer.new_writer();
        BufferReaderLike auto reader = buffer.new_reader();

        const auto genSamples = [&buffer, &writer] {
            for (std::size_t i = 0UZ; i < buffer.size() - 10UZ; i++) { // write-only worker (source) mock-up
                WriterSpanLike auto pSpan = writer.tryReserve<SpanReleasePolicy::ProcessAll>(1);
                expect(eq(pSpan.size(), 1UZ));
                static int offset = 0;
                for (auto& vector : pSpan) {
                    vector.resize(1);
                    vector[0] = offset++;
                }
            }
        };

        const auto readSamples = [&reader] {
            while (reader.available()) {
                ReaderSpanLike auto cSpan = reader.get(reader.available());
                for (auto& vector : cSpan) {
                    static int offset = -1;
                    expect(eq(vector.size(), 1u)) << "vector size == 1";
                    expect(eq(vector[0] - offset, 1)) << "vector offset == 1";
                    offset = vector[0];
                }
                expect(cSpan.consume(cSpan.size()));
            }
        };

        // write-read twice to test wrap-around
        genSamples();
        readSamples();
        genSamples();
        readSamples();
    };
};

const boost::ut::suite<"Small Buffers"> _smallBufferTests = [] {
    using namespace boost::ut;
    using namespace gr;

    // N.B. small buffers are needed for composite types that themselves can store large amount of data (>1 MB)
    // the default mmap posix buffer size is typically multiple of the memory page size (e.g. 4096) which would
    // make those buffers quite expensive. Thus, if there are composite types (i.e. other than fundamental or
    // std::complex<> types, the buffer implementation should default to the non-posix/STL C++ allocator
    std::println("start small buffer test");
    "std::vector<T>"_test = [] {
        using Type = std::vector<int>;
        static_assert(not std::is_trivially_copyable_v<Type>);
        BufferLike auto buffer = CircularBuffer<Type>(4UZ);
        expect(eq(buffer.size(), 4UZ));
    };
};

const boost::ut::suite HistoryBufferTest = [] {
    using namespace boost::ut;
    using namespace gr;
#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
#endif

    "HistoryBuffer<double>"_test = [](const std::size_t& capacity) {
        HistoryBuffer<int> hb(capacity);
        const auto&        const_hb = hb; // tests const access
        expect(eq(hb.capacity(), capacity));
        expect(eq(hb.size(), 0UZ));

        for (std::size_t i = 1; i <= capacity + 1; ++i) {
            hb.push_front(static_cast<int>(i));
        }
        expect(eq(hb.capacity(), capacity));
        expect(eq(hb.size(), capacity));

        expect(eq(hb[0], static_cast<int>(capacity + 1))) << "access the last/actual sample";
        expect(eq(hb[1], static_cast<int>(capacity))) << "access the previous sample";
        expect(eq(const_hb[0], static_cast<int>(capacity + 1))) << "const access the last/actual sample";
        expect(eq(const_hb[1], static_cast<int>(capacity))) << "const access the previous sample";

        expect(eq(hb.at(0), static_cast<int>(capacity + 1))) << "checked access the last/actual sample";
        expect(eq(hb.at(1), static_cast<int>(capacity))) << "checked access the previous sample";
        expect(eq(const_hb.at(0), static_cast<int>(capacity + 1))) << "checked const access the last/actual sample";
        expect(eq(const_hb.at(1), static_cast<int>(capacity))) << "checked const access the previous sample";
    } | std::vector<std::size_t>{5, 3, 10};

    "HistoryBuffer - range tests"_test = [] {
        HistoryBuffer<int> hb(5);
        hb.push_front(std::array{1, 2, 3});
        hb.push_front(std::vector{4, 5, 6});
        expect(eq(hb.capacity(), 5UZ));
        expect(eq(hb.size(), 5UZ));

        auto equal = [](const auto& range1, const auto& range2) { // N.B. TODO replacement until libc++ fully supports ranges
            return std::equal(range1.begin(), range1.end(), range2.begin(), range2.end());
        };

        expect(equal(hb.get_span(0, 3), std::vector{6, 5, 4})) << std::format("failed - got [{}]", gr::join(hb.get_span(0, 3), ", "));
        expect(equal(hb.get_span(1, 3), std::vector{5, 4, 3})) << std::format("failed - got [{}]", gr::join(hb.get_span(1, 3), ", "));

        expect(equal(hb.get_span(0), std::vector{6, 5, 4, 3, 2})) << std::format("failed - got [{}]", gr::join(hb.get_span(0), ", "));
        expect(equal(hb.get_span(1), std::vector{5, 4, 3, 2})) << std::format("failed - got [{}]", gr::join(hb.get_span(1), ", "));

        std::vector<int> forward_bracket;
        for (std::size_t i = 0; i < hb.size(); i++) {
            forward_bracket.push_back(hb[i]);
        }
        expect(equal(forward_bracket, std::vector{6, 5, 4, 3, 2})) << std::format("failed - got [{}]", gr::join(forward_bracket, ", "));

        std::vector<int> forward(hb.begin(), hb.end());
        expect(equal(forward, std::vector{6, 5, 4, 3, 2})) << std::format("failed - got [{}]", gr::join(forward, ", "));

        std::vector<int> reverse(hb.rbegin(), hb.rend());
        expect(equal(reverse, std::vector{2, 3, 4, 5, 6})) << std::format("failed - got [{}]", gr::join(reverse, ", "));

        expect(equal(std::vector(hb.cbegin(), hb.cend()), std::vector(hb.begin(), hb.end()))) << "const non-const iterator equivalency";
        expect(equal(std::vector(hb.crbegin(), hb.crend()), std::vector(hb.rbegin(), hb.rend()))) << "const non-const iterator equivalency";
    };

    "HistoryBuffer - push_front then iterate (lazy mirror)"_test = [] {
        auto equal = [](const auto& range1, const auto& range2) { return std::equal(range1.begin(), range1.end(), range2.begin(), range2.end()); };

        HistoryBuffer<int> hb(5);
        for (int i = 1; i <= 7; ++i) {
            hb.push_front(i); // only writes to primary half
        }
        // logical: [7,6,5,4,3]

        // get_span triggers mirror sync
        auto span = hb.get_span(0);
        expect(eq(span.size(), 5UZ));
        expect(eq(span[0], 7));
        expect(eq(span[4], 3));

        // forward iteration via begin/end triggers mirror sync
        std::vector<int> forward(hb.begin(), hb.end());
        expect(equal(forward, std::vector{7, 6, 5, 4, 3}));

        // reverse iteration via rbegin/rend triggers mirror sync
        std::vector<int> reverse(hb.rbegin(), hb.rend());
        expect(equal(reverse, std::vector{3, 4, 5, 6, 7}));

        // const iterators
        const auto&      chb = hb;
        std::vector<int> cforward(chb.begin(), chb.end());
        expect(equal(cforward, std::vector{7, 6, 5, 4, 3}));
    };

    "HistoryBuffer - interleaved push_front and push_back"_test = [] {
        auto equal = [](const auto& range1, const auto& range2) { return std::equal(range1.begin(), range1.end(), range2.begin(), range2.end()); };

        HistoryBuffer<int> hb(5);

        // push_front writes lazily, push_back syncs mirror eagerly
        hb.push_front(1); // [1]
        hb.push_front(2); // [2, 1]
        hb.push_back(10); // triggers syncMirror, appends => [2, 1, 10]

        expect(eq(hb.size(), 3UZ));
        expect(eq(hb[0], 2));
        expect(eq(hb[1], 1));
        expect(eq(hb[2], 10));

        // verify span and iterator access after interleaving
        expect(equal(hb.get_span(0), std::vector{2, 1, 10}));
        expect(equal(std::vector(hb.begin(), hb.end()), std::vector{2, 1, 10}));

        // fill to capacity and overflow
        hb.push_front(3); // [3, 2, 1, 10]
        hb.push_front(4); // [4, 3, 2, 1, 10]
        hb.push_back(20); // syncs mirror, discards oldest front => [3, 2, 1, 10, 20]

        expect(eq(hb.size(), 5UZ));
        expect(eq(hb[0], 3));
        expect(eq(hb[4], 20));
        expect(equal(std::vector(hb.begin(), hb.end()), std::vector{3, 2, 1, 10, 20}));
    };

    "HistoryBuffer<T> constexpr sized"_test = [] {
        HistoryBuffer<int, 5UZ> buffer5;
        HistoryBuffer<int, 8UZ> buffer8;

        for (std::size_t i = 0UZ; i <= buffer8.capacity(); ++i) {
            buffer5.push_front(static_cast<int>(i));
            buffer8.push_front(static_cast<int>(i));
        }

        expect(eq(buffer5[0], 8));
        expect(eq(buffer8[0], 8));
    };

    "HistoryBuffer<T> edge cases"_test = [&] {
        std::print("\n\ntesting edge cases:\n");
#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
        expect(gr::test::abortsWith("HistoryBuffer: capacity is zero", [] { HistoryBuffer<int>(0); })) << "aborts for 0 capacity";
        expect(gr::test::abortsWith("new capacity is zero", [] { HistoryBuffer<int>(1).resize(0UZ); })) << "aborts for resizing to 0 capacity";
#endif

        // Create a history buffer of size 1
        HistoryBuffer<int> hb_one(1);
        expect(eq(hb_one.capacity(), 1UZ));
        expect(eq(hb_one.size(), 0UZ));
        hb_one.push_front(41);
        hb_one.push_front(42);
        expect(eq(hb_one.capacity(), 1UZ));
        expect(eq(hb_one.size(), 1UZ));
        expect(eq(hb_one[0], 42));

#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
        const HistoryBuffer<int>& constHbOne = hb_one;
        expect(gr::test::abortsWith("HistoryBuffer: index", [&hb_one] { [[maybe_unused]] auto a = hb_one.at(2); })) << "aborts for index > size";
        expect(gr::test::abortsWith("HistoryBuffer: index", [&constHbOne] { [[maybe_unused]] auto a = constHbOne.at(2); })) << "aborts for index > size, through a const reference";
#endif

        // Push more elements than buffer size
        HistoryBuffer<int> hb_overflow(5);
        auto               in = std::vector{1, 2, 3, 4, 5, 6};
        hb_overflow.push_front(in.begin(), in.end());
        expect(eq(hb_overflow[0], 6));
        hb_overflow.push_front(std::vector{7, 8, 9, 10, 11, 12, 13, 14});
        expect(eq(hb_overflow[0], 14));
        hb_overflow.push_front(std::array{15, 16, 17});
        expect(eq(hb_overflow[0], 17));

        // Test with different types, e.g., double
        HistoryBuffer<double> hb_double(5);
        for (int i = 0; i < 10; ++i) {
            hb_double.push_front(i * 0.1);
        }
        expect(eq(hb_double.capacity(), 5UZ));
        expect(eq(hb_double.size(), 5UZ));

        hb_double.reset();
        expect(eq(hb_double.size(), 0UZ));
        expect(std::all_of(hb_double.begin(), hb_double.end(), [](const auto& elem) { return elem == 0.0; }));
        hb_double.reset(2.0);
        const auto& const_hb_double = hb_double; // tests const access
        expect(std::all_of(const_hb_double.begin(), const_hb_double.end(), [](const auto& elem) { return elem == 2.0; }));

        for (std::size_t i = 0UZ; i < hb_double.capacity(); ++i) {
            expect(eq(2.0, hb_double.data()[i]));
            expect(eq(2.0, const_hb_double.data()[i]));
        }

        static_assert(!std::is_const_v<std::remove_pointer_t<decltype(hb_double.data())>>, "is non-const");
        const auto& const_buffer = hb_double;
        static_assert(std::is_const_v<std::remove_pointer_t<decltype(const_buffer.data())>>, "is const");
    };

    "HistoryBuffer - forward/reversed usage"_test = [&] {
        HistoryBuffer<int> forward(5);  // stores push_front(..) with forward[0] being newest sample
        HistoryBuffer<int> backward(5); // stores push_back(..) with backward[0] being the oldest sample

        // push {1,2,3,4,5,6} individually to both
        for (int i = 1; i <= 6; ++i) {
            forward.push_front(i);
            backward.push_back(i);
        }

        // expected content of forward:  [6,5,4,3,2]
        expect(eq(forward.size(), 5UZ));
        expect(eq(forward[0], 6));
        expect(eq(forward[1], 5));
        expect(eq(forward[4], 2));

        // expected content of backward: [2,3,4,5,6]
        expect(eq(backward.size(), 5UZ));
        expect(eq(backward[0], 2));
        expect(eq(backward[1], 3));
        expect(eq(backward[2], 4));
        expect(eq(backward[3], 5));
        expect(eq(backward[4], 6));

        // Bulk test:
        backward.reset();
        backward.push_back(std::vector<int>{10, 11, 12, 13, 14, 15, 16}); // push more than capacity:
        expect(eq(backward[0], 12));
        expect(eq(backward[4], 16));

#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
        expect(gr::test::abortsWith("HistoryBuffer: index", [&] { (void)backward.at(5); }));
#endif
    };

    "HistoryBuffer - resize test"_test = [] {
        using namespace boost::ut;
        using namespace gr;

        // Only for dynamic-extent
        HistoryBuffer<int> hb(5);
        for (int i = 1; i <= 5; ++i) {
            hb.push_front(i);
        }
        // now: [5,4,3,2,1]
        expect(eq(hb.size(), 5UZ));

        // resize to bigger capacity
        hb.resize(8);
        expect(eq(hb.capacity(), 8UZ));
        expect(eq(hb.size(), 5UZ));
        // index[0] should still be '5'
        expect(eq(hb[0], 5));

        // push more data
        for (int i = 6; i <= 10; ++i) {
            hb.push_front(i); // if we keep pushing
        }
        expect(eq(hb.size(), 8UZ)); // now full at 8
        expect(eq(hb[0], 10));      // newest => 10

        // shrink
        hb.resize(3);
        expect(eq(hb.capacity(), 3UZ));
        expect(eq(hb.size(), 3UZ));
        // we keep the "most recent" 3 => new index[0] should be 10 still, if it fits
        expect(eq(hb[0], 10));
    };

    "HistoryBuffer - resize with dirty mirror"_test = [] {
        auto equal = [](const auto& range1, const auto& range2) { return std::equal(range1.begin(), range1.end(), range2.begin(), range2.end()); };

        HistoryBuffer<int> hb(5);
        for (int i = 1; i <= 5; ++i) {
            hb.push_front(i); // lazy mirror: primary half only
        }
        // [5,4,3,2,1] — mirror is dirty

        // resize must sync mirror before copying
        hb.resize(8);
        expect(eq(hb.capacity(), 8UZ));
        expect(eq(hb.size(), 5UZ));

        // verify data survived the resize via iteration (which reads from mirror)
        expect(equal(std::vector(hb.begin(), hb.end()), std::vector{5, 4, 3, 2, 1}));

        // verify push_front still works after resize
        hb.push_front(6);
        expect(eq(hb[0], 6));
        expect(equal(std::vector(hb.begin(), hb.end()), std::vector{6, 5, 4, 3, 2, 1}));
    };

    "HistoryBuffer - dynamic non-power-of-two capacity"_test = [] {
        // bit_ceil(5) = 8, but user-visible capacity must remain 5
        HistoryBuffer<int> hb(5);
        expect(eq(hb.capacity(), 5UZ));

        for (int i = 1; i <= 7; ++i) {
            hb.push_front(i);
        }
        expect(eq(hb.size(), 5UZ));
        expect(eq(hb.capacity(), 5UZ)); // still 5, not 8
        expect(eq(hb[0], 7));
        expect(eq(hb[4], 3));

        // same for push_back
        HistoryBuffer<int> hb2(3);
        expect(eq(hb2.capacity(), 3UZ));
        for (int i = 1; i <= 5; ++i) {
            hb2.push_back(i);
        }
        expect(eq(hb2.size(), 3UZ));
        expect(eq(hb2.capacity(), 3UZ)); // still 3, not 4
        expect(eq(hb2[0], 3));
        expect(eq(hb2[2], 5));
    };

    "HistoryBuffer - front/back test"_test = [] {
        HistoryBuffer<int> hb(5);
        expect(eq(hb.empty(), true));

        for (int i = 1; i <= 6; ++i) {
            hb.push_front(i);
        }
        // final ring => [6,5,4,3,2]
        expect(eq(hb.front(), 6)) << "front == [0] => newest sample in push_back orientation";
        expect(eq(hb.back(), 2)) << "back == [size-1] => oldest sample";

        hb.reset();
        for (int i = 1; i <= 6; ++i) {
            hb.push_back(i);
        }
        // final ring => [2,3,4,5,6] in logical terms
        expect(eq(hb.front(), 2)) << "front == [0] => oldest sample in push_front orientation";
        expect(eq(hb.back(), 6)) << "back == [size-1] => newest sample";
    };

    "HistoryBuffer - pop_front/pop_back"_test = [&] {
        using namespace boost::ut;
        using namespace gr;

        HistoryBuffer<int> hb(5);
        for (int i = 1; i <= 5; ++i) { // push_back => newest @ [0]
            hb.push_front(i);          // final ring => [5,4,3,2,1]
        }
        expect(eq(hb.size(), 5UZ));
        expect(eq(hb[0], 5));
        expect(eq(hb[4], 1));

        // pop_front => removes [0] => was '5'
        hb.pop_front();
        expect(eq(hb.size(), 4UZ));
        expect(eq(hb[0], 4)); // now ring => [4,3,2,1]

        // pop_back => removes [size()-1] => was '1'
        hb.pop_back();
        expect(eq(hb.size(), 3UZ));
        expect(eq(hb[0], 4)); // ring => [4,3,2]
        expect(eq(hb[2], 2));

        // test emptiness
        hb.pop_front(); // remove '4' => size=2
        hb.pop_front(); // remove '3' => size=1
        hb.pop_back();  // remove '2' => size=0
        expect(eq(hb.size(), 0UZ));
#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
        expect(gr::test::abortsWith("pop_back() called on an empty", [&] { hb.pop_back(); }));
        expect(gr::test::abortsWith("pop_front() called on an empty", [&] { hb.pop_front(); }));
#endif

        // test push_front orientation
        HistoryBuffer<int> hb2(5);
        for (int i = 1; i <= 5; ++i) {
            hb2.push_back(i); // final ring => [1,2,3,4,5] logically
        }
        expect(eq(hb2[0], 1));
        hb2.pop_front(); // remove '1'
        expect(eq(hb2[0], 2));
        hb2.pop_back(); // remove '5'
        expect(eq(hb2[hb2.size() - 1], 4));
    };
};

template<std::size_t N = 46UZ>
struct NonPowerOfTwoStruct {
    static_assert(!std::has_single_bit(N));
    std::array<std::uint8_t, N> data;

    bool operator==(const NonPowerOfTwoStruct& other) const { return data == other.data; }

    static NonPowerOfTwoStruct make(int value) {
        NonPowerOfTwoStruct result;
        std::uint8_t        byte_value = static_cast<uint8_t>(value % 256);
        std::fill(result.data.begin(), result.data.end(), byte_value);
        return result;
    }

    int getValue() const { return static_cast<int>(data[0]); }
};

const boost::ut::suite<"non power of two"> _nonPo2 = [] {
    using namespace boost::ut;

    "non-power-of-2 buffer size bug with mmap alignment"_test = [] {
        // test with a 46-byte struct that will cause mmap page alignment issues
        using value_type = NonPowerOfTwoStruct<46UZ>;
        using TestBuffer = gr::CircularBuffer<value_type>;

        // Request 256 elements (power of 2)
        // 251 * 46 = 11'546 bytes (NOT power of 2)
        // after page alignment (4096-byte pages): 94'208 bytes (or 2048 elements of T)
        // 94'208 bytes / 4096 = 23 (x2) pages
        constexpr std::size_t requested_elements = 251UZ;

        auto buffer = TestBuffer(requested_elements);
        auto writer = buffer.new_writer();
        auto reader = buffer.new_reader();

        expect(!std::has_single_bit(requested_elements * sizeof(TestBuffer::value_type))) << std::format("requested_elements = {} should not be power-of-two", requested_elements);
        expect(ge(buffer.size(), requested_elements)) << std::format("requested {} elements, got {}", requested_elements, buffer.size());
#ifdef HAS_POSIX_MAP_INTERFACE
        expect(std::has_single_bit(buffer.size())) << std::format("requested {} elements, got {} (not power of two)", requested_elements, buffer.size());
#endif

        // test wraparound behavior - this will fail with incorrect index calculation
        const std::size_t test_count = buffer.size() * 2; // Test wraparound

        // write data in chunks
        std::size_t written = 0UZ;
        while (written < test_count) {
            const std::size_t chunk_size = std::min(32UZ, test_count - written);

            auto write_span = writer.tryReserve(chunk_size);
            if (write_span.size() == 0) {
                // read some data to make space
                auto read_span = reader.get();
                if (read_span.size() > 0) {
                    // verify data integrity
                    for (std::size_t i = 0; i < read_span.size(); ++i) {
                        int expected_value = static_cast<int>((written - reader.available() + i) % 256);
                        int actual_value   = read_span[i].getValue();
                        expect(eq(actual_value, expected_value)) << std::format("Data corruption at read index {}: expected {}, got {}", i, expected_value, actual_value);
                        if (actual_value != expected_value) {
                            break;
                        }
                    }
                    std::ignore = read_span.consume(read_span.size());
                }
                continue;
            }

            // write test pattern
            for (std::size_t i = 0; i < write_span.size(); ++i) {
                write_span[i] = value_type::make(static_cast<int>((written + i) % 256));
            }
            write_span.publish(write_span.size());
            written += write_span.size();
        }

        // read remaining data and verify
        while (reader.available() > 0) {
            auto read_span = reader.get();
            for (std::size_t i = 0; i < read_span.size(); ++i) {
                int expected_value = static_cast<int>((written - reader.available() + i) % 256);
                int actual_value   = read_span[i].getValue();
                expect(eq(actual_value, expected_value)) << std::format("Final read - data corruption at index {}: expected {}, got {}", i, expected_value, actual_value);
                if (actual_value != expected_value) {
                    break;
                }
            }
            std::ignore = read_span.consume(read_span.size());
        }
    };

    "power-of-2 fast path preservation"_test = [] {
        // ensure power-of-2 sizes still work efficiently
        using TestBuffer = gr::CircularBuffer<int32_t>;

        auto buffer = TestBuffer(1024); // Should remain power of 2

        expect(eq(buffer.size(), 1024UZ));
        expect(std::has_single_bit(buffer.size())) << "Power-of-2 sizes should be preserved for performance";

        auto writer = buffer.new_writer();
        auto reader = buffer.new_reader();

        // quick wraparound test
        constexpr std::size_t writeReadQuanta = 511UZ;
        for (std::size_t round = 0UZ; round < 3UZ; ++round) {
            {
                auto write_span = writer.tryReserve(writeReadQuanta);
                std::iota(write_span.begin(), write_span.end(), round * writeReadQuanta);
                write_span.publish(writeReadQuanta);
            } // RAII mechanics - bytes published on destruction of the 'writer_span'.

            auto read_span = reader.get(writeReadQuanta);
            expect(eq(read_span.size(), writeReadQuanta));
            for (std::size_t i = 0UZ; i < writeReadQuanta; ++i) {
                expect(eq(read_span[i], static_cast<int32_t>(round * writeReadQuanta + i)));
            }
            std::ignore = read_span.consume(writeReadQuanta);
        }
    };
};

namespace {
using boost::ut::eq;
using boost::ut::expect;
using boost::ut::ge;

template<typename Writer>
void writerJob(Writer& w, std::size_t wid, std::size_t total, std::span<const std::size_t> quanta) {
    std::size_t produced = 0, q = 0;
    while (produced < total) {
        const auto want = std::min(quanta[q % quanta.size()], total - produced);
        auto       span = w.template tryReserve<gr::SpanReleasePolicy::ProcessAll>(want);
        if (span.size() == 0) {
            ++q;
            continue;
        }
        constexpr unsigned kSeqBits = 48u;
        for (std::size_t i = 0; i < span.size(); ++i) {
            const std::uint64_t packed = (std::uint64_t{wid} << kSeqBits) | (produced + i);
            span[i]                    = static_cast<std::int64_t>(packed);
        }
        span.publish(span.size());
        produced += span.size();
        ++q;
    }
}

void checkReader(auto& r, std::size_t writers, std::size_t per_writer) {
    std::vector<std::size_t> next(writers, 0);
    const std::size_t        total = writers * per_writer;
    std::size_t              read  = 0;
    while (read < total) {
        auto in = r.get(r.available());
        for (auto v : in) {
            const auto u = static_cast<std::uint64_t>(v);

            constexpr std::uint64_t kSeqBits = 48u;
            constexpr std::uint64_t kSeqMask = (std::uint64_t{1} << kSeqBits) - 1;
            const std::uint64_t     u64      = u;
            const std::uint64_t     seq64    = (u64 & kSeqMask);
            const std::size_t       wid32    = (u64 >> kSeqBits);
            expect(ge(wid32, 0UZ) and ge(writers, wid32 + 1));
            expect(eq(seq64, next[wid32]));
            ++next[wid32];
            ++read;
        }
        expect(in.consume(in.size()));
    }
    for (std::size_t i = 0; i < writers; ++i) {
        expect(eq(next[i], per_writer));
    }
}
} // anonymous namespace

const boost::ut::suite<"MultiProducerStrategy"> _multiProducerStrategy1 = [] {
    using namespace boost::ut;
    using gr::CircularBuffer;
    using gr::ProducerType;

    // needs a tiny ring to reuse slots, and ThreadSanitizer to see -- benign on x86, not on ARM
    "MultiProducerStrategy - reader-cursor hand-off survives heavy slot reuse"_test = [] {
        using Buffer                        = CircularBuffer<std::int64_t, std::dynamic_extent, ProducerType::Multi>;
        constexpr std::size_t  kWriters     = 4UZ;
        constexpr std::int64_t kPerWriter   = 5000;
        constexpr std::size_t  kTinyRing    = 32UZ; // << total writes, so slots recycle constantly
        constexpr std::int64_t kWriterScale = 1'000'000;

        Buffer buf(kTinyRing);
        auto   reader = buf.new_reader();

        std::vector<std::thread> writerThreads;
        writerThreads.reserve(kWriters);
        for (std::size_t w = 0UZ; w < kWriters; ++w) {
            writerThreads.emplace_back([&buf, w] {
                auto writer = buf.new_writer();
                for (std::int64_t i = 0; i < kPerWriter; ++i) {
                    auto span = writer.template reserve<gr::SpanReleasePolicy::ProcessAll>(1UZ);
                    span[0]   = static_cast<std::int64_t>(w) * kWriterScale + i;
                    span.publish(1UZ);
                }
            });
        }

        std::vector<std::int64_t> nextExpected(kWriters, 0);
        std::size_t               received   = 0UZ;
        std::size_t               outOfOrder = 0UZ;
        std::size_t               corrupt    = 0UZ;
        const auto                deadline   = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (received < kWriters * static_cast<std::size_t>(kPerWriter) && std::chrono::steady_clock::now() < deadline) {
            auto in = reader.template get<gr::SpanReleasePolicy::ProcessAll>();
            for (const std::int64_t value : in) {
                const auto w   = static_cast<std::size_t>(value / kWriterScale);
                const auto seq = value % kWriterScale;
                if (w >= kWriters || seq < 0 || seq >= kPerWriter) {
                    ++corrupt;
                    continue;
                }
                if (seq != nextExpected[w]) {
                    ++outOfOrder;
                }
                nextExpected[w] = seq + 1;
                ++received;
            }
        }
        for (auto& t : writerThreads) {
            t.join();
        }

        expect(eq(corrupt, 0UZ)) << "no slot may decode as a value that was never published";
        expect(eq(outOfOrder, 0UZ)) << "each writer's own sequence must arrive in order";
        expect(eq(received, kWriters * static_cast<std::size_t>(kPerWriter))) << "every published item must arrive exactly once";
    };

    "MultiProducerStrategy - non-power_of-two wrap"_test = [] {
        using Buffer                    = CircularBuffer<std::int64_t, std::dynamic_extent, ProducerType::Multi>;
        constexpr std::size_t kWriters  = 4UZ;
        constexpr std::size_t perWriter = 4000UZ;
        constexpr std::size_t cap       = 1500UZ; // deliberately non-power-of-two
        Buffer                buf(cap);
        auto                  reader = buf.new_reader();

        using Writer = decltype(buf.new_writer());
        std::vector<Writer> writers;
        writers.reserve(kWriters);
        for (std::size_t i = 0UZ; i < kWriters; ++i) {
            writers.emplace_back(buf.new_writer()); // moves
        }

        const std::array<std::size_t, 6UZ> quanta{1UZ, 2UZ, 3UZ, 5UZ, 7UZ, 11UZ};

        std::vector<std::thread> threads;
        for (std::size_t wid = 0UZ; wid < kWriters; ++wid) {
            threads.emplace_back(writerJob<decltype(writers[wid])>, std::ref(writers[wid]), wid, perWriter, std::span(quanta));
        }

        checkReader(reader, kWriters, perWriter);

        for (auto& t : threads) {
            t.join();
        }
    };

    "MultiProducerStrategy - power-of-two wrap fast-path"_test = [] {
        using Buffer                    = CircularBuffer<std::int64_t, std::dynamic_extent, ProducerType::Multi>;
        constexpr std::size_t kWriters  = 3UZ;
        constexpr std::size_t perWriter = 3000UZ;
        constexpr std::size_t cap       = 1024UZ; // power-of-two
        Buffer                buf(cap);
        auto                  reader = buf.new_reader();

        using Writer = decltype(buf.new_writer());
        std::vector<Writer> writers;
        writers.reserve(kWriters);
        for (std::size_t i = 0UZ; i < kWriters; ++i) {
            writers.emplace_back(buf.new_writer()); // moves
        }

        const std::array<std::size_t, 5> quanta{2UZ, 4UZ, 8UZ, 16UZ, 32UZ};

        std::vector<std::thread> threads;
        for (std::size_t wid = 0UZ; wid < kWriters; ++wid) {
            threads.emplace_back(writerJob<decltype(writers[wid])>, std::ref(writers[wid]), wid, perWriter, std::span(quanta));
        }

        checkReader(reader, kWriters, perWriter);

        for (auto& t : threads) {
            t.join();
        }
    };
};

const boost::ut::suite<"SingleProducerStrategy"> _singleProducerStrategy = [] {
    using namespace boost::ut;
    using gr::CircularBuffer;
    using gr::ProducerType;

    "single - non-power-of-two wrap + partial publish + monotonic cursor"_test = [] {
        using namespace boost::ut;
        using gr::ProducerType;
        using Buffer                 = gr::CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        constexpr std::size_t reqCap = 750; // non-power-of two
        Buffer                buf(reqCap, std::pmr::polymorphic_allocator<int>{});

        expect(ge(buf.size(), reqCap));
        expect(!std::has_single_bit(buf.size()));

        auto writer = buf.new_writer();
        auto reader = buf.new_reader();

        const auto c0 = buf.cursor_sequence().value();

        { // partial publish is allowed for Single
            auto s = writer.tryReserve(16);
            expect(eq(s.size(), 16UZ));
            for (std::size_t i = 0; i < 10; ++i) {
                s[i] = int(i);
            }
            s.publish(10);
        }
        const auto c1 = buf.cursor_sequence().value();
        expect(eq(c0 + 10, c1));

        // Produce past one wrap; drain when full
        std::size_t       produced = 0, consumed_total = 0;
        bool              backpressured = false;
        const std::size_t target        = buf.size() + 32;

        while (produced < target) {
            auto s = writer.template tryReserve<gr::SpanReleasePolicy::ProcessAll>(8);
            if (s.empty()) {
                backpressured = true;
                auto n        = std::min<std::size_t>(reader.available(), 64);
                if (n) {
                    auto in = reader.get(n);
                    consumed_total += in.size();
                    expect(in.consume(in.size()));
                }
                continue;
            }
            std::iota(s.begin(), s.end(), int(produced));
            s.publish(s.size());
            produced += s.size();
        }

        // final drain
        while (reader.available()) {
            auto in = reader.get(reader.available());
            consumed_total += in.size();
            expect(in.consume(in.size()));
        }

        const auto        c2              = buf.cursor_sequence().value();
        const std::size_t published_total = (c2 - c0); // exactly what we made visible

        expect(backpressured) << "writer should have hit a full ring at least once";
        expect(ge(c2 - c1, buf.size())) << "writer advanced by >= capacity → crossed wrap";
        expect(eq(consumed_total, published_total)) << "reader consumed everything published";
    };

    "single - power-of-two fast-path sanity"_test = [] {
        using Buffer              = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        constexpr std::size_t cap = 1024UZ;
        Buffer                buf(cap);
        expect(std::has_single_bit(buf.size()));

        auto writer = buf.new_writer();
        auto reader = buf.new_reader();

        for (int round = 0; round < 4; ++round) {
            { // RAII commit
                auto s = writer.template tryReserve<gr::SpanReleasePolicy::ProcessAll>(64);
                std::iota(s.begin(), s.end(), round * 64);
                s.publish(64);
            }
            auto in = reader.get(64);
            expect(eq(in.size(), 64UZ));
            for (std::size_t i = 0; i < in.size(); ++i) {
                expect(eq(in[i], round * 64 + int(i)));
            }
            expect(in.consume(in.size()));
        }
    };
};

const boost::ut::suite<"CursorCacheStaleness"> _cursorCacheTests = [] {
    using namespace boost::ut;
    using gr::CircularBuffer;
    using gr::ProducerType;
    using gr::SpanReleasePolicy;

    auto writeAndPublish = [](auto& writer, std::size_t n, int fillValue = 0) {
        auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(n);
        if (!span.empty()) {
            std::iota(span.begin(), span.end(), fillValue);
            span.publish(n);
        }
        return !span.empty();
    };

    auto consumeAll = [](auto& reader, std::size_t n) {
        auto in = reader.get(n);
        bool ok = in.consume(n);
        return ok;
    };

    "single reader - burst fill then full drain then refill"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap = buf.size();

        expect(writeAndPublish(writer, cap, 0)) << "initial reserve must succeed";
        expect(eq(writer.available(), 0UZ)) << "buffer must be full after burst";

        expect(consumeAll(reader, cap));

        expect(eq(writer.available(), cap)) << "stale cache: writer sees 0 after full drain";
        expect(writeAndPublish(writer, cap, 1000)) << "stale cache prevented second burst";
    };

    "single reader - repeated burst/drain cycles"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap = buf.size();

        for (int cycle = 0; cycle < 200; ++cycle) {
            expect(writeAndPublish(writer, cap, cycle * static_cast<int>(cap))) << "cycle " << cycle << ": tryReserve failed (stale cache?)";
            expect(consumeAll(reader, cap));
        }
    };

    "two readers at different rates - producer must track slowest"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer     = buf.new_writer();
        auto   readerFast = buf.new_reader();
        auto   readerSlow = buf.new_reader();

        const std::size_t cap       = buf.size();
        const std::size_t batchSize = cap / 4;

        expect(writeAndPublish(writer, batchSize));

        // fast reader consumes everything, slow reader consumes nothing
        expect(consumeAll(readerFast, batchSize));

        // writer capacity must reflect the slow reader
        expect(le(writer.available(), cap - batchSize)) << "cache overestimates: ignores slow reader";

        // slow reader catches up
        expect(consumeAll(readerSlow, batchSize));

        expect(eq(writer.available(), cap)) << "cache stale after slow reader consumed";
    };

    "reader added mid-stream - cache must not overestimate capacity"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer  = buf.new_writer();
        auto   reader1 = buf.new_reader();

        const std::size_t cap = buf.size();

        // advance cursors well past zero
        for (int i = 0; i < 50; ++i) {
            expect(writeAndPublish(writer, cap, i * static_cast<int>(cap)));
            expect(consumeAll(reader1, cap));
        }

        // add second reader — starts at current publish cursor
        auto reader2 = buf.new_reader();
        expect(eq(reader2.available(), 0UZ)) << "new reader should see 0 samples";

        expect(writeAndPublish(writer, cap, 0));

        // reader1 consumes all, reader2 does not
        expect(consumeAll(reader1, cap));

        // buffer must appear full — reader2 blocks the producer
        expect(eq(writer.available(), 0UZ)) << "cache overestimate: ignored new slow reader";

        // verify data integrity for reader2
        {
            auto in = reader2.get(cap);
            expect(eq(in.size(), cap));
            for (std::size_t i = 0; i < cap; ++i) {
                expect(eq(in[i], static_cast<int>(i))) << "data corruption at index " << i;
            }
            expect(in.consume(cap));
        }

        expect(eq(writer.available(), cap)) << "should be fully free after both readers drained";
    };

    "reader removed mid-stream - producer must recover capacity"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer  = buf.new_writer();
        auto   reader1 = buf.new_reader();

        const std::size_t cap = buf.size();

        expect(writeAndPublish(writer, cap));

        // reader1 consumes half
        {
            auto in = reader1.get(cap / 2);
            expect(in.consume(cap / 2));
        }

        {
            // add reader2 at publish cursor (past all published data), then immediately remove
            auto reader2 = buf.new_reader();
            expect(eq(reader2.available(), 0UZ));
        }

        // capacity should reflect only reader1 (half consumed)
        expect(eq(writer.available(), cap / 2)) << "stale cache after reader removal";

        // reader1 consumes the rest
        {
            auto in = reader1.get(cap / 2);
            expect(in.consume(cap / 2));
        }

        expect(eq(writer.available(), cap)) << "full capacity not restored after drain";
    };

    "tryReserve with ProcessNone does not corrupt cache"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap = buf.size();

        expect(writeAndPublish(writer, cap / 2));

        // tryReserve with ProcessNone → reserves but publishes 0 on destruction
        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessNone>(cap / 4);
            expect(!span.empty());
        }

        // the "given back" slots must be visible to the writer again
        expect(eq(writer.available(), cap / 2)) << "capacity lost after ProcessNone drop";

        expect(writeAndPublish(writer, cap / 2)) << "cannot reserve after ProcessNone drop";
        expect(eq(writer.available(), 0UZ));
    };

    "interleaved small writes and partial consumes"_test = [] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap        = buf.size();
        std::size_t       produced   = 0;
        std::size_t       consumed   = 0;
        const std::size_t target     = cap * 100;
        std::size_t       stallCount = 0;

        while (produced < target) {
            // try to produce one sample
            bool wrote = false;
            {
                auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(1);
                if (!span.empty()) {
                    span[0] = static_cast<int>(produced);
                    span.publish(1);
                    ++produced;
                    stallCount = 0;
                    wrote      = true;
                } else {
                    ++stallCount;
                    if (stallCount > cap + 10) {
                        expect(false) << "producer stalled for " << stallCount << " iterations (livelock)";
                        break;
                    }
                }
            } // span destructed — publish committed

            // consume one sample: every 2nd successful write, or always when stalled
            const bool shouldConsume = !wrote || (produced % 2 == 0);
            if (shouldConsume && reader.available() > 0) {
                auto in = reader.get(1);
                expect(eq(in[0], static_cast<int>(consumed)));
                expect(in.consume(1));
                ++consumed;
            }
        }

        // final drain
        while (reader.available() > 0) {
            auto in = reader.get(reader.available());
            consumed += in.size();
            expect(in.consume(in.size()));
        }

        expect(eq(consumed, produced)) << "data lost or duplicated";
    };
};

const boost::ut::suite<"WrapAroundAndEdgeCases"> _wrapAroundTests = [] {
    using namespace boost::ut;
    using gr::CircularBuffer;
    using gr::ProducerType;
    using gr::SpanReleasePolicy;

    auto writeAndPublish = [](auto& writer, std::size_t n, int fillValue = 0) {
        auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(n);
        if (!span.empty()) {
            std::iota(span.begin(), span.end(), fillValue);
            span.publish(n);
        }
        return !span.empty();
    };

    auto consumeAll = [](auto& reader, std::size_t n) {
        auto in = reader.get(n);
        return in.consume(n);
    };

    "single producer - 100 full wrap-around cycles with data verification"_test = [] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap       = buf.size();
        const std::size_t nCycles   = 100;
        int               fillValue = 0;

        for (std::size_t cycle = 0; cycle < nCycles; ++cycle) {
            {
                auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(cap);
                expect(!span.empty()) << "write failed at cycle " << cycle;
                std::iota(span.begin(), span.end(), fillValue);
                span.publish(cap);
            }

            {
                auto in = reader.get(cap);
                expect(eq(in.size(), cap));
                for (std::size_t i = 0; i < cap; ++i) {
                    expect(eq(in[i], fillValue + static_cast<int>(i))) << "data mismatch at cycle " << cycle << " index " << i;
                }
                expect(in.consume(cap));
            }

            fillValue += static_cast<int>(cap);
        }

        expect(eq(writer.available(), cap)) << "capacity wrong after " << nCycles << " cycles";
        expect(eq(reader.available(), 0UZ));
    };

    "multi producer - 100 full wrap-around cycles with data verification"_test = [] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Multi>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap       = buf.size();
        const std::size_t nCycles   = 100;
        int               fillValue = 0;

        for (std::size_t cycle = 0; cycle < nCycles; ++cycle) {
            {
                auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(cap);
                expect(!span.empty()) << "write failed at cycle " << cycle;
                std::iota(span.begin(), span.end(), fillValue);
                span.publish(cap);
            }

            {
                auto in = reader.get(cap);
                expect(eq(in.size(), cap));
                for (std::size_t i = 0; i < cap; ++i) {
                    expect(eq(in[i], fillValue + static_cast<int>(i))) << "data mismatch at cycle " << cycle << " index " << i;
                }
                expect(in.consume(cap));
            }

            fillValue += static_cast<int>(cap);
        }

        expect(eq(writer.available(), cap));
    };

    "single producer - partial publish rolls back reserve cursor"_test = [] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap = buf.size();

        // reserve full buffer, publish only half
        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessNone>(cap);
            expect(!span.empty());
            std::iota(span.begin(), span.end(), 0);
            span.publish(cap / 2);
        }

        expect(eq(reader.available(), cap / 2)) << "reader should see only published half";
        expect(eq(writer.available(), cap / 2)) << "writer should reclaim unpublished half";

        // verify data integrity of published half
        {
            auto in = reader.get(cap / 2);
            for (std::size_t i = 0; i < cap / 2; ++i) {
                expect(eq(in[i], static_cast<int>(i)));
            }
            expect(in.consume(cap / 2));
        }

        // now reserve and publish full buffer again — proves rollback was clean
        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(cap);
            expect(!span.empty()) << "reserve failed after partial publish rollback";
            std::iota(span.begin(), span.end(), 1000);
            span.publish(cap);
        }

        {
            auto in = reader.get(cap);
            expect(eq(in[0], 1000)) << "data corruption after partial publish + re-reserve";
            expect(in.consume(cap));
        }
    };

    "single producer - publish 0 of N rolls back completely"_test = [] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap       = buf.size();
        const std::size_t capBefore = writer.available();
        const std::size_t posBefore = writer.position();

        // reserve then publish 0 (explicit)
        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessNone>(cap / 4);
            expect(!span.empty());
            span.publish(0);
        }

        expect(eq(writer.available(), capBefore)) << "capacity not restored after publish(0)";
        expect(eq(writer.position(), posBefore)) << "publish cursor moved despite publish(0)";
        expect(eq(reader.available(), 0UZ)) << "reader sees phantom data after publish(0)";
    };

    "single producer - repeated partial publishes across wrap boundary"_test = [] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap       = buf.size();
        const std::size_t chunkSize = cap / 3; // not a divisor of cap → forces wrap
        int               value     = 0;

        for (int cycle = 0; cycle < 50; ++cycle) {
            // reserve chunkSize, publish only half
            const std::size_t toPublish = chunkSize / 2;
            {
                auto span = writer.template tryReserve<SpanReleasePolicy::ProcessNone>(chunkSize);
                if (span.empty()) {
                    // buffer full — drain reader
                    auto in = reader.get(reader.available());
                    expect(in.consume(in.size()));
                    continue;
                }
                std::iota(span.begin(), span.end(), value);
                span.publish(toPublish);
            }

            value += static_cast<int>(toPublish);

            // consume what's available
            if (reader.available() >= toPublish) {
                auto in = reader.get(toPublish);
                expect(in.consume(toPublish));
            }
        }

        // final drain — verify no data corruption by checking monotonicity
        int lastValue = -1;
        while (reader.available() > 0) {
            auto in = reader.get(reader.available());
            for (std::size_t i = 0; i < in.size(); ++i) {
                expect(gt(in[i], lastValue)) << "non-monotonic data at value " << in[i];
                lastValue = in[i];
            }
            expect(in.consume(in.size()));
        }
    };

    "back-to-back tryReserve failures do not corrupt writer state"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap = buf.size();

        // fill buffer completely
        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(cap);
            expect(!span.empty());
            std::iota(span.begin(), span.end(), 0);
            span.publish(cap);
        }

        // multiple failed tryReserves
        for (int i = 0; i < 100; ++i) {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessNone>(1);
            expect(span.empty()) << "should fail on full buffer, attempt " << i;
        }

        // drain and verify writer recovers
        expect(consumeAll(reader, cap));
        expect(eq(writer.available(), cap)) << "writer state corrupted after repeated tryReserve failures";

        // verify we can still write
        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(cap);
            expect(!span.empty()) << "write failed after recovery from tryReserve failures";
            span.publish(cap);
        }
        expect(eq(reader.available(), cap));
    };

    "multi producer back-to-back tryReserve failures"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Multi>;
        Buffer buf(1024);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t cap = buf.size();

        // fill buffer
        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(cap);
            expect(!span.empty());
            std::iota(span.begin(), span.end(), 0);
            span.publish(cap);
        }

        // repeated failures
        for (int i = 0; i < 100; ++i) {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessNone>(1);
            expect(span.empty()) << "should fail on full buffer, attempt " << i;
        }

        // drain and verify recovery
        expect(consumeAll(reader, cap));
        expect(eq(writer.available(), cap)) << "multi writer state corrupted after repeated failures";

        {
            auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(cap);
            expect(!span.empty());
            std::iota(span.begin(), span.end(), 42);
            span.publish(cap);
        }

        {
            auto in = reader.get(cap);
            expect(eq(in[0], 42));
            expect(in.consume(cap));
        }
    };

    "non-power-of-2 buffer - writes crossing wrap boundary"_test = [] {
        // 384 is not power-of-2 → exercises modulo path in calculateIndex
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer                      buf(384);
        auto                        writer    = buf.new_writer();
        auto                        reader    = buf.new_reader();
        [[maybe_unused]] const auto actualCap = buf.size(); // may be rounded up

        const std::size_t chunkSize = 100; // doesn't divide actualCap evenly
        int               value     = 0;

        for (int cycle = 0; cycle < 200; ++cycle) {
            {
                auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(chunkSize);
                if (span.empty()) {
                    auto in = reader.get(reader.available());
                    expect(in.consume(in.size()));
                    continue;
                }
                std::iota(span.begin(), span.end(), value);
                span.publish(chunkSize);
                value += static_cast<int>(chunkSize);
            }

            if (reader.available() >= chunkSize) {
                auto in = reader.get(chunkSize);
                expect(in.consume(chunkSize));
            }
        }

        // drain and verify monotonicity
        int lastValue = -1;
        while (reader.available() > 0) {
            auto in = reader.get(reader.available());
            for (std::size_t i = 0; i < in.size(); ++i) {
                if (in[i] <= lastValue) {
                    expect(false) << "non-monotonic at value " << in[i] << " (prev " << lastValue << ")";
                    break;
                }
                lastValue = in[i];
            }
            expect(in.consume(in.size()));
        }
    };

    "non-power-of-2 buffer - multi producer wrap boundary"_test = [] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Multi>;
        Buffer buf(384);
        auto   writer = buf.new_writer();
        auto   reader = buf.new_reader();

        const std::size_t chunkSize = 100;
        int               value     = 0;

        for (int cycle = 0; cycle < 200; ++cycle) {
            {
                auto span = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(chunkSize);
                if (span.empty()) {
                    auto in = reader.get(reader.available());
                    expect(in.consume(in.size()));
                    continue;
                }
                std::iota(span.begin(), span.end(), value);
                span.publish(chunkSize);
                value += static_cast<int>(chunkSize);
            }

            if (reader.available() >= chunkSize) {
                auto in = reader.get(chunkSize);
                expect(in.consume(chunkSize));
            }
        }

        int lastValue = -1;
        while (reader.available() > 0) {
            auto in = reader.get(reader.available());
            for (std::size_t i = 0; i < in.size(); ++i) {
                if (in[i] <= lastValue) {
                    expect(false) << "non-monotonic at value " << in[i];
                    break;
                }
                lastValue = in[i];
            }
            expect(in.consume(in.size()));
        }
    };

    "single producer - reader added during active streaming does not lose data"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer  = buf.new_writer();
        auto   reader1 = buf.new_reader();

        const std::size_t cap = buf.size();

        // run 10 cycles with reader1 only
        for (int i = 0; i < 10; ++i) {
            expect(writeAndPublish(writer, cap, i * static_cast<int>(cap)));
            expect(consumeAll(reader1, cap));
        }

        // add reader2 mid-stream
        auto reader2 = buf.new_reader();

        // write another batch — both readers should see it
        expect(writeAndPublish(writer, cap, 9999));

        // reader1 consumes, reader2 does not → writer should be blocked
        expect(consumeAll(reader1, cap));
        expect(eq(writer.available(), 0UZ)) << "writer should be blocked by reader2";

        // now reader2 consumes
        {
            auto in = reader2.get(cap);
            expect(eq(in[0], 9999)) << "reader2 sees wrong data";
            expect(in.consume(cap));
        }

        expect(eq(writer.available(), cap)) << "writer not unblocked after both readers consumed";

        // continue streaming with 2 readers — 10 more cycles
        for (int i = 0; i < 10; ++i) {
            expect(writeAndPublish(writer, cap, i * 100));
            expect(consumeAll(reader1, cap));
            expect(consumeAll(reader2, cap));
        }

        expect(eq(writer.available(), cap));
    };

    "single producer - three readers at different consume rates"_test = [&] {
        using Buffer = CircularBuffer<int, std::dynamic_extent, ProducerType::Single>;
        Buffer buf(1024);
        auto   writer  = buf.new_writer();
        auto   reader1 = buf.new_reader();
        auto   reader2 = buf.new_reader();
        auto   reader3 = buf.new_reader();

        const std::size_t cap   = buf.size();
        const std::size_t chunk = cap / 4;

        // write one chunk
        expect(writeAndPublish(writer, chunk, 0));

        // reader1 consumes all, reader2 consumes half, reader3 consumes nothing
        expect(consumeAll(reader1, chunk));
        expect(consumeAll(reader2, chunk / 2));

        // writer available should be limited by reader3 (consumed 0)
        expect(eq(writer.available(), cap - chunk)) << "writer not blocked by slowest reader";

        // reader3 consumes its chunk
        expect(consumeAll(reader3, chunk));

        // writer available limited by reader2 (consumed only half)
        expect(eq(writer.available(), cap - chunk / 2)) << "writer not tracking reader2 correctly";

        // reader2 catches up
        expect(consumeAll(reader2, chunk / 2));
        expect(eq(writer.available(), cap)) << "capacity not restored after all readers caught up";
    };

    "housekeeping after more than a lap without it leaves the unread samples intact"_test = [] {
        constexpr std::size_t            kSize = 8UZ;
        CircularBuffer<std::vector<int>> buffer(kSize);
        auto                             writer = buffer.new_writer();
        auto                             reader = buffer.new_reader();
        for (int k = 0; k < 2 * static_cast<int>(kSize); ++k) { // each sample read at once: no writer pressure, so nothing is reclaimed yet
            {
                auto span = writer.reserve(1UZ);
                span[0]   = std::vector{k};
                span.publish(1UZ);
            }
            auto read = reader.get(1UZ);
            expect(read.consume(1UZ));
        }
        constexpr std::size_t kUnread = 4UZ;
        {
            auto span = writer.reserve(kUnread);
            for (std::size_t k = 0UZ; k < kUnread; ++k) {
                span[k] = std::vector{100 + static_cast<int>(k)};
            }
            span.publish(kUnread);
        }

        buffer.houseKeeping(gr::HouseKeepDepth::Deep);

        auto unread = reader.get(kUnread);
        expect(eq(unread.size(), kUnread)) << fatal;
        for (std::size_t k = 0UZ; k < kUnread; ++k) {
            expect(unread[k] == std::vector{100 + static_cast<int>(k)}) << std::format("unread sample {} reclaimed: their slots were read a lap earlier", k);
        }
        expect(unread.consume(kUnread));
    };
};

const boost::ut::suite<"CircularBuffer::Writer::resource"> writerResourceTests = [] {
    using namespace boost::ut;

    "Writer::resource returns non-null resource"_test = [] {
        gr::CircularBuffer<float> buffer(1024);
        auto                      writer = buffer.new_writer();
        expect(writer.resource() != nullptr);
    };

    "Writer::resource returns custom resource when provided"_test = [] {
        std::array<std::byte, 1 << 20>      arena{};
        std::pmr::monotonic_buffer_resource customResource(arena.data(), arena.size(), std::pmr::null_memory_resource());

        gr::CircularBuffer<float> buffer(1024, std::pmr::polymorphic_allocator<float>(&customResource));
        auto                      writer = buffer.new_writer();
        expect(eq(writer.resource(), static_cast<std::pmr::memory_resource*>(&customResource)));
    };
};

#if __cpp_exceptions
struct ThrowsOnNthConstruction {
    static inline std::size_t nConstructed = 0UZ;
    static inline std::size_t nLive        = 0UZ;
    static inline std::size_t throwAt      = 0UZ;

    ThrowsOnNthConstruction() {
        if (++nConstructed == throwAt) {
            throw std::runtime_error("element constructor refused");
        }
        ++nLive;
    }
    ThrowsOnNthConstruction(const ThrowsOnNthConstruction&) { ++nLive; }
    ThrowsOnNthConstruction& operator=(const ThrowsOnNthConstruction&) = default;
    ~ThrowsOnNthConstruction() { --nLive; }
};

const boost::ut::suite<"CircularBuffer construction rollback"> _circularBufferRollbackTests = [] {
    using namespace boost::ut;

    "a CircularBuffer whose element constructor throws destroys the elements it built and returns its memory"_test = [] {
        struct OutstandingBytes : std::pmr::memory_resource {
            std::size_t bytes{0UZ};
            void*       do_allocate(std::size_t n, std::size_t alignment) override {
                bytes += n;
                return std::pmr::new_delete_resource()->allocate(n, alignment);
            }
            void do_deallocate(void* p, std::size_t n, std::size_t alignment) override {
                bytes -= n;
                std::pmr::new_delete_resource()->deallocate(p, n, alignment);
            }
            bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
        };
        OutstandingBytes resource;
        ThrowsOnNthConstruction::nConstructed = 0UZ;
        ThrowsOnNthConstruction::nLive        = 0UZ;
        ThrowsOnNthConstruction::throwAt      = 5UZ;

        expect(throws<std::runtime_error>([&resource] { gr::CircularBuffer<ThrowsOnNthConstruction> buffer(64UZ, std::pmr::polymorphic_allocator<ThrowsOnNthConstruction>(&resource)); }));
        expect(eq(ThrowsOnNthConstruction::nLive, 0UZ)) << "the four elements built before the throw are destroyed";
        expect(eq(resource.bytes, 0UZ)) << "the element storage is returned";
    };
};
#endif

namespace span_concepts {
struct ViewOnlySpan {
    using value_type           = int;
    const int*           _data = nullptr;
    std::size_t          _size = 0UZ;
    constexpr const int* begin() const noexcept { return _data; }
    constexpr const int* end() const noexcept { return _data + _size; }
    constexpr            operator std::span<const int>() const noexcept { return {_data, _size}; }
};
struct ReaderSpan : ViewOnlySpan {
    constexpr void consume(std::size_t) const noexcept {}
};

template<gr::InputViewLike T>
auto subsumptionTier(T&) -> std::integral_constant<int, 1>;
template<gr::ReaderSpanLike T>
auto subsumptionTier(T&) -> std::integral_constant<int, 2>;

static_assert(gr::InputViewLike<ViewOnlySpan> && !gr::ReaderSpanLike<ViewOnlySpan>);
static_assert(gr::InputViewLike<ReaderSpan> && gr::ReaderSpanLike<ReaderSpan>);
static_assert(decltype(subsumptionTier(std::declval<ViewOnlySpan&>()))::value == 1);
// were subsumption to break, this call would be ambiguous rather than pick the refined overload
static_assert(decltype(subsumptionTier(std::declval<ReaderSpan&>()))::value == 2);
} // namespace span_concepts

const boost::ut::suite<"HistoryBuffer::allocator"> historyBufferAllocatorTests = [] {
    using namespace boost::ut;
    using DynamicPmr = gr::HistoryBuffer<float, std::dynamic_extent, std::pmr::polymorphic_allocator<float>>;

    // only the heap-backed form has anything for an allocator to place; a fixed-capacity buffer keeps its samples
    // inside the object, so it must NOT claim to be migratable
    static_assert(gr::PmrMigratable<DynamicPmr>);
    static_assert(!gr::PmrMigratable<gr::HistoryBuffer<float, 8UZ>>);

    "growing a buffer keeps the memory resource it was given"_test = [] {
        gr::allocator::pmr::CountingResource counting{};
        {
            DynamicPmr buffer(4UZ, std::pmr::polymorphic_allocator<float>{&counting});
            for (float value : {1.f, 2.f, 3.f}) {
                buffer.push_front(value);
            }

            buffer.resize(16UZ);

            expect(buffer.get_allocator().resource() == &counting) << "the grown buffer must still allocate where it was told to";
            expect(gt(counting.liveBytes, 0UZ)) << "the new storage must come from that resource, not the default one";
            expect(eq(buffer[0], 3.f)) << "and the samples must survive the move";
            expect(eq(buffer[1], 2.f));
            expect(eq(buffer[2], 1.f));
        }
        // a stateful allocator does not propagate on swap: getting this wrong frees one resource's memory through
        // another, which shows up here as a deallocation the resource never handed out
        expect(eq(counting.allocCount, counting.deallocCount)) << "every allocation must be returned to the resource that made it";
        expect(eq(counting.liveBytes, 0UZ)) << "and nothing may be freed through a resource that never allocated it";
    };
};

const boost::ut::suite<"CircularBuffer::WriterSpan::assignment"> _writerSpanAssignmentTests = [] {
    using namespace boost::ut;

    "assigning a span over one that shares its writer publishes exactly once"_test = [] {
        gr::CircularBuffer<int> buffer(32UZ);
        auto                    reader = buffer.new_reader();
        auto                    writer = buffer.new_writer();

        {
            auto span = writer.reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            auto copy = span;
            copy      = span;
            span[0]   = 42;
            span.publish(1UZ);
        }

        auto data = reader.get();
        expect(eq(data.size(), 1UZ)) << "an unbalanced instance count leaves the span unpublished for the life of the ring";
        if (!data.empty()) {
            expect(eq(data[0], 42));
        }
    };
};

const boost::ut::suite<"CircularBuffer::WriterSpan::partial publish"> _partialPublishTests = [] {
    using namespace boost::ut;

    "an uncontended claim gives its unwritten tail back"_test = [] {
        gr::CircularBuffer<int, std::dynamic_extent, gr::ProducerType::Multi> buffer(32UZ);
        auto                                                                  reader = buffer.new_reader();
        auto                                                                  writer = buffer.new_writer();

        {
            auto span = writer.reserve<gr::SpanReleasePolicy::ProcessNone>(4UZ);
            span[0]   = 7;
            span.publish(1UZ);
        }

        {
            auto data = reader.get();
            expect(eq(data.size(), 1UZ)) << "nobody claimed past it, so the three unwritten slots never reach the reader";
            if (!data.empty()) {
                expect(eq(data[0], 7));
            }
        }

        {
            auto span = writer.reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            span[0]   = 9;
            span.publish(1UZ);
        }
        auto next = reader.get();
        expect(eq(next.size(), 2UZ));
        if (next.size() == 2UZ) {
            expect(eq(next[1], 9)) << "and the returned slots are handed out again";
        }
    };

    "a claim another producer has already passed is padded instead"_test = [] {
        gr::CircularBuffer<int, std::dynamic_extent, gr::ProducerType::Multi> buffer(32UZ);
        auto                                                                  reader = buffer.new_reader();
        auto                                                                  first  = buffer.new_writer();
        auto                                                                  second = buffer.new_writer();

        {
            auto spanFirst  = first.reserve<gr::SpanReleasePolicy::ProcessNone>(4UZ);
            auto spanSecond = second.reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ); // claims past the first
            spanFirst[0]    = 7;
            spanFirst.publish(1UZ);
            spanSecond[0] = 9;
            spanSecond.publish(1UZ);
        }

        auto data = reader.get();
        expect(eq(data.size(), 5UZ)) << "the tail cannot be given back, so it is committed and the cursor keeps moving";
        if (data.size() == 5UZ) {
            expect(eq(data[0], 7));
            expect(eq(data[1], 0)) << "what the first producer never wrote reads as a default-constructed value";
            expect(eq(data[4], 9)) << "and the later claim is intact behind it";
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
