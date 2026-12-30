#include <boost/ut.hpp>

#include <cassert>
#include <format>
#include <memory_resource>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

#include <gnuradio-4.0/ChunkBuffer.hpp>
#include <gnuradio-4.0/MemoryAllocators.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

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

/**
 * std::ranges::equal does not work correctly in gcc < 14.2 because InputSpan::tags() contains references to the tag property maps, while in the expected vector we have values
 */
bool equalTags(auto tags, auto expected) {
    // deliberately not using std::ranges::equal (gcc bug)
    if (static_cast<std::size_t>(std::ranges::distance(tags)) != expected.size()) {
        return false;
    }
    for (const auto& [tag, expectedTag] : std::views::zip(tags, expected)) {
        if (tag.first != expectedTag.first) {
            return false;
        }
        if (tag.second.get() != static_cast<const gr::ValueMapView&>(expectedTag.second)) {
            return false;
        }
    }
    return true;
}

// rawTags() yields non-owning Tag views; compare against expected owning tags (OwningTag) by index + map view
bool equalRawTags(auto rawTags, auto expected) {
    if (static_cast<std::size_t>(std::ranges::distance(rawTags)) != expected.size()) {
        return false;
    }
    for (const auto& [tagView, expectedTag] : std::views::zip(rawTags, expected)) {
        if (tagView.index != expectedTag.index || tagView.map != static_cast<const gr::ValueMapView&>(expectedTag.map)) {
            return false;
        }
    }
    return true;
}

static inline gr::property_map propMap(std::initializer_list<std::pair<const std::string, gr::Value>> init) { return gr::property_map{init.begin(), init.end()}; }

using TagBufferVariants = std::tuple<std::type_identity<gr::ChunkBuffer<gr::Tag, gr::ProducerType::Single>>>;

template<typename TagSpan>
void writeRawTag(TagSpan& span, std::size_t i, std::size_t index, const gr::property_map& m) {
    if constexpr (requires { span.storeBlob(i, gr::tagPayloadBlob(m), gr::pmt::kBlobAlignment); }) {
        const std::span<const std::byte> blob   = gr::tagPayloadBlob(m);
        const std::span<std::byte>       stored = span.storeBlob(i, blob, gr::pmt::kBlobAlignment);
        assert(stored.size() == blob.size());
        span[i] = gr::makeStoredTag(index, stored);
    } else {
        span[i] = {index, m};
    }
}

void publishRawTags(auto& tagWriter, std::initializer_list<std::pair<std::size_t, gr::property_map>> tags) {
    auto        span = tagWriter.tryReserve(tags.size());
    std::size_t i    = 0UZ;
    for (const auto& [index, map] : tags) {
        writeRawTag(span, i++, index, map);
    }
    span.publish(tags.size());
}

bool equalAnyTags(auto tags, auto expected) {
    if (static_cast<std::size_t>(std::ranges::distance(tags)) != expected.size()) {
        return false;
    }
    for (const auto& [t, e] : std::views::zip(tags, expected)) {
        if (t.index != e.index || static_cast<const gr::ValueMapView&>(t.map) != static_cast<const gr::ValueMapView&>(e.map)) {
            return false;
        }
    }
    return true;
}

namespace emit_overloads {
using EventSpan  = gr::ChunkBuffer<gr::property_map_view, gr::ProducerType::Multi>::WriterSpan<gr::SpanReleasePolicy::ProcessNone>;
using TensorSpan = gr::ChunkBuffer<gr::TensorView<float>, gr::ProducerType::Single>::WriterSpan<gr::SpanReleasePolicy::ProcessNone>;
using Result     = std::expected<void, gr::EmitError>;
using Elements   = std::expected<std::span<float>, gr::EmitError>;
using Extents    = std::span<const std::size_t>;

static_assert(std::same_as<decltype(gr::emit(std::declval<gr::EventPortOut&>(), std::declval<gr::property_map_view>())), Result>, "port + event: any-thread emit");
static_assert(std::same_as<decltype(gr::emit(std::declval<EventSpan&>(), 0UZ, std::declval<gr::property_map_view>())), Result>, "event span + index + event");
static_assert(std::same_as<decltype(gr::emit(std::declval<EventSpan&>(), 0UZ, 2U, [](gr::property_map_view&) { return true; })), Result>, "event span + index + keys + builder");
static_assert(std::same_as<decltype(gr::emit(std::declval<TensorSpan&>(), 0UZ, std::declval<Extents>())), Elements>, "tensor span + index + extents: uninitialised elements");
static_assert(std::is_trivially_copyable_v<gr::EmitError>, "a kernel body tests and returns the event forms' refusal");
template<typename TSpan, typename TPayload>
concept CanEmit = requires(TSpan& span, TPayload payload) { gr::emit(span, 0UZ, payload); };
template<typename TSpan>
concept CanEmitExtents = requires(TSpan& span, Extents extents) { gr::emit(span, 0UZ, extents); };
template<typename TPort, typename TPayload>
concept CanEmitOnPort = requires(TPort& port, TPayload payload) { gr::emit(port, payload); };

static_assert(!CanEmit<EventSpan, gr::Tensor<float>>, "a tensor is no event");
static_assert(!CanEmit<TensorSpan, gr::property_map_view>, "an event is no tensor");
static_assert(!CanEmitExtents<EventSpan>, "events have no extents");
static_assert(!CanEmitOnPort<gr::MsgPortOut, gr::property_map_view>, "a message port takes the endpoint form");
static_assert(CanEmitOnPort<gr::EventPortOut, gr::property_map_view>);
} // namespace emit_overloads

const boost::ut::suite<"Port"> _portTests = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;

    "CustomSizePort"_test = [] {
        using T = int;
        PortOut<T, RequiredSamples<1, 16>, StreamBufferType<CircularBuffer<T, 32UZ>>> out;
        expect(out.resizeBuffer(32UZ).has_value());
#ifdef HAS_POSIX_MAP_INTERFACE
        expect(eq(out.buffer().streamBuffer.size(), static_cast<std::size_t>(getpagesize()) / sizeof(T)));
#else
        // 4096 (page-size) is the minimum buffer size
        // may be difficult to test across other architectures
#endif
    };

#if __cpp_exceptions // without exceptions a resource that cannot serve aborts (`gr::pmr::fail_allocation`)
    "an output buffer its memory resource cannot serve is refused with an error"_test = [] {
        PortOut<float>                           out;
        gr::pmr::OwnedStaticArenaResource<256UZ> arena;
        const std::expected<void, Error>         resized = out.resizeBuffer(4096UZ, &arena, &arena);
        expect(!resized.has_value());
        expect(resized.error().message.contains("4096")) << resized.error().message;
    };
#endif

    "ResizeBuffer is no-op for input"_test = [] {
        PortIn<int> in;
        auto        before = in.buffer().streamBuffer.size();
        expect(in.resizeBuffer(1234UZ).has_value());
        expect(eq(in.buffer().streamBuffer.size(), before));
    };

    "a port's default value is read and set as a pmt::Value of its sample type"_test = [] {
        PortOut<int> port;
        expect(eq(port.defaultValue().value_or<std::int32_t>(-1), 0));
        expect(port.setDefaultValue(gr::pmt::Value(42)));
        expect(eq(port.defaultValue().value_or<std::int32_t>(-1), 42));
        expect(eq(port.default_value, 42)) << "the default the port pads with";
        expect(!port.setDefaultValue(gr::pmt::Value(std::string{"oops"})));
        expect(!port.setDefaultValue(gr::pmt::Value(43.0))) << "a double is no int";
        expect(eq(port.default_value, 42));

        DynamicPort dynamicPort(port, DynamicPort::non_owned_reference_tag{});
        expect(dynamicPort.setDefaultValue(gr::pmt::Value(7))) << "the same through the type-erased port";
        expect(eq(port.default_value, 7));
    };

    "a port of a sample type pmt::Value does not hold as a scalar has no default value"_test = [] {
        PortOut<gr::DataSet<float>> port;
        expect(!port.defaultValue().has_value());
        expect(!port.setDefaultValue(gr::pmt::Value(1.f)));
    };

    "InputPort"_test = []<typename W>(W) { // NOSONAR (N.B. lambda size)
        using TagBuf = typename W::type;
        PortIn<int, TagBufferType<TagBuf>> in;
        expect(eq(in.buffer().streamBuffer.size(), 0UZ)) << "default-constructed input port is zero-capacity (allocation-free placeholder)";
        in.materialiseDefaultBuffer();
        expect(eq(in.buffer().streamBuffer.size(), 4096UZ));

        auto writer    = in.buffer().streamBuffer.new_writer();
        auto tagWriter = in.buffer().tagBuffer.new_writer();
        { // put testdata into buffer
            auto writeSpan = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(8UZ);
            auto tagSpan   = tagWriter.tryReserve(6UZ);
            expect(eq(writeSpan.size(), 8UZ));
            expect(eq(tagSpan.size(), 6UZ));
            writeRawTag(tagSpan, 0, 0, propMap({{"id", "tag@100"}, {"id0", true}}));
            writeRawTag(tagSpan, 1, 1, propMap({{"id", "tag@101"}, {"id1", true}}));
            writeRawTag(tagSpan, 2, 3, propMap({{"id", "tag@103"}, {"id3", true}}));
            writeRawTag(tagSpan, 3, 4, propMap({{"id", "tag@104"}, {"id4", true}}));
            writeRawTag(tagSpan, 4, 5, propMap({{"id", "tag@105"}, {"id5", true}}));
            writeRawTag(tagSpan, 5, 6, propMap({{"id", "tag@106"}, {"id6", true}}));
            std::iota(writeSpan.begin(), writeSpan.end(), 100);
            tagSpan.publish(6);   // this should not be necessary as the ProcessAll policy should publish automatically
            writeSpan.publish(8); // this should not be necessary as the ProcessAll policy should publish automatically
        }
        { // partial consume
            auto data = in.template get<SpanReleasePolicy::ProcessAll>(6UZ);
            expect(equalRawTags(data.rawTags(), std::vector<gr::testing::OwningTag>{{0UZ, {{"id", "tag@100"}, {"id0", true}}}, {1, {{"id", "tag@101"}, {"id1", true}}}, {3, {{"id", "tag@103"}, {"id3", true}}}, {4, {{"id", "tag@104"}, {"id4", true}}}, {5, {{"id", "tag@105"}, {"id5", true}}}}));
            expect(equalTags(data.tags(), std::vector{std::make_pair(0L,
                                                          property_map{//
                                                              {"id", "tag@100"}, {"id0", true}}),
                                              std::make_pair(1L, property_map{{"id", "tag@101"}, {"id1", true}}), std::make_pair(3L, property_map{{"id", "tag@103"}, {"id3", true}}), std::make_pair(4L, property_map{{"id", "tag@104"}, {"id4", true}}), std::make_pair(5L, property_map{{"id", "tag@105"}, {"id5", true}})}));
            expect(std::ranges::equal(data, std::views::iota(100) | std::views::take(6UZ)));
            expect(equalTags(data.tags(1), std::vector{std::make_pair(0L, property_map{{"id", "tag@100"}, {"id0", true}})}));
            expect(data.consume(3));
        }
        { // full consume
            auto data = in.template get<SpanReleasePolicy::ProcessAll>(2);
            expect(equalRawTags(data.rawTags(), std::vector<gr::testing::OwningTag>{{3UZ, {{"id", "tag@103"}, {"id3", true}}}, {4UZ, {{"id", "tag@104"}, {"id4", true}}}}));
            expect(equalTags(data.tags(), std::vector{std::make_pair(0L, property_map{{"id", "tag@103"}, {"id3", true}}), std::make_pair(1L, property_map{{"id", "tag@104"}, {"id4", true}})}));
            expect(std::ranges::equal(data, std::views::iota(100) | std::views::drop(3UZ) | std::views::take(2UZ)));
            expect(equalTags(data.tags(1), std::vector{std::make_pair(0L, property_map{{"id", "tag@103"}, {"id3", true}})}));
        }
        { // get empty range
            auto data = in.template get<SpanReleasePolicy::ProcessAll>(0UZ);
            expect(eq(data.rawTags().size(), 0UZ));
            expect(eq(data.tags().size(), 0UZ));
            expect(std::ranges::equal(data, std::ranges::empty_view<int>()));
            expect(eq(std::ranges::distance(data.tags(1)), 0L));
            // consuming nothing must not crash
        }
        { // get consume only first tag
            auto data = in.template get<SpanReleasePolicy::ProcessAll, true>(2UZ);
            expect(equalRawTags(data.rawTags(), std::vector<gr::testing::OwningTag>{{5UZ, {{"id", "tag@105"}, {"id5", true}}}, {6UZ, {{"id", "tag@106"}, {"id6", true}}}}));
            expect(equalTags(data.tags(), std::vector{std::make_pair(0L, property_map{{"id", "tag@105"}, {"id5", true}}), std::make_pair(1L, property_map{{"id", "tag@106"}, {"id6", true}})}));
            expect(std::ranges::equal(data, std::views::iota(100) | std::views::drop(5UZ) | std::views::take(2UZ)));
            expect(equalTags(data.tags(1), std::vector{std::make_pair(0L, property_map{{"id", "tag@105"}, {"id5", true}})}));
        }
        { // get last sample, last tag is still available
            auto data = in.template get<SpanReleasePolicy::ProcessAll>(1UZ);
            expect(equalRawTags(data.rawTags(), std::vector<gr::testing::OwningTag>{{6UZ, {{"id", "tag@106"}, {"id6", true}}}}));
            expect(equalTags(data.tags(), std::vector{std::make_pair(-1L, property_map{{"id", "tag@106"}, {"id6", true}})}));
            expect(std::ranges::equal(data, std::views::iota(100) | std::views::drop(7UZ) | std::views::take(1UZ)));
            expect(equalTags(data.tags(1), std::vector{std::make_pair(-1L, property_map{{"id", "tag@106"}, {"id6", true}})}));
        }
    } | TagBufferVariants{};

    "InputSpan tags(untilLocalIndex)"_test = []<typename W>(W) { // NOSONAR (N.B. lambda size)
        using TagBuf = typename W::type;
        PortIn<int, TagBufferType<TagBuf>> in2;
        in2.materialiseDefaultBuffer();
        auto w  = in2.buffer().streamBuffer.new_writer();
        auto tw = in2.buffer().tagBuffer.new_writer();
        {
            auto ws = w.template tryReserve<SpanReleasePolicy::ProcessAll>(4);
            auto ts = tw.tryReserve(3UZ);
            ws[0UZ] = 1;
            ws[1UZ] = 2;
            ws[2UZ] = 3;
            ws[3UZ] = 4;
            writeRawTag(ts, 0, 0, propMap({{"a", 1}}));
            writeRawTag(ts, 1, 1, propMap({{"b", 2}}));
            writeRawTag(ts, 2, 3, propMap({{"c", 3}}));
            ts.publish(3UZ);
            ws.publish(4UZ);
        }
        auto span    = in2.template get<SpanReleasePolicy::ProcessAll>(4);
        auto tagsAll = span.tags();
        auto tags    = span.tags(3UZ); // tags at indices 0 and 1
        expect(equalTags(tags, std::vector{std::make_pair(0L, property_map{{"a", 1}}), std::make_pair(1L, property_map{{"b", 2}})}));
        expect(equalTags(tagsAll, std::vector{std::make_pair(0L, property_map{{"a", 1}}), std::make_pair(1L, property_map{{"b", 2}}), std::make_pair(3L, property_map{{"c", 3}})}));
        span.consumeTags(2);
        expect(span.consume(3));
    } | TagBufferVariants{};

    "OutputPort"_test = []<typename W>(W) { // NOSONAR (N.B. lambda size)
        using TagBuf = typename W::type;
        PortOut<int, TagBufferType<TagBuf>> out;
        out.materialiseDefaultBuffer();
        auto reader    = out.buffer().streamBuffer.new_reader();
        auto tagReader = out.buffer().tagBuffer.new_reader();
        {
            auto data = out.template tryReserve<SpanReleasePolicy::ProcessAll>(5);
            expect(eq(data.size(), 5UZ));
            data.publishTag(property_map{{"id", "tag@0"}}, 0UZ);
            data.publishTag(property_map{{"id", "tag@101"}}, 1UZ);
            data.publishTag(property_map{{"id", "tag@104"}}, 4UZ);
            std::iota(data.begin(), data.end(), 100);
            data.publish(5); // should be automatic
        }
        {
            auto data = reader.template get<SpanReleasePolicy::ProcessAll>();
            auto tags = tagReader.template get<SpanReleasePolicy::ProcessAll>();
            expect(std::ranges::equal(data, std::views::iota(100) | std::views::take(5UZ)));
            expect(equalAnyTags(tags, std::vector<gr::testing::OwningTag>{{0UZ, {{"id", "tag@0"}}}, {1UZ, {{"id", "tag@101"}}}, {4UZ, {{"id", "tag@104"}}}}));
        }
        {
            auto data = out.template tryReserve<SpanReleasePolicy::ProcessAll>(5);
            expect(eq(data.size(), 5UZ));
            data.publishTag(property_map{{"id", "tag@0"}}, 0UZ);
            data.publishTag(property_map{{"id", "tag@106"}}, 1UZ);
            data.publishTag(property_map{{"id", "tag@109"}}, 4UZ);
            std::iota(data.begin(), data.end(), 105);
            data.publish(5); // should be automatic
        }
        {
            auto data = reader.get();
            auto tags = tagReader.get();
            expect(std::ranges::equal(data, std::views::iota(105) | std::views::take(5UZ)));
            expect(equalAnyTags(tags, std::vector<gr::testing::OwningTag>{{5UZ, {{"id", "tag@0"}}}, {6UZ, {{"id", "tag@106"}}}, {9UZ, {{"id", "tag@109"}}}}));
        }
    } | TagBufferVariants{};

    "publishPendingTags with the same indices"_test = []<typename W>(W) { // NOSONAR (N.B. lambda size)
        using TagBuf = typename W::type;
        PortOut<int, TagBufferType<TagBuf>> out;
        out.materialiseDefaultBuffer();
        auto reader    = out.buffer().streamBuffer.new_reader();
        auto tagReader = out.buffer().tagBuffer.new_reader();
        {
            auto s = out.template tryReserve<SpanReleasePolicy::ProcessAll>(2);
            s.publishTag(propMap({{"k1", 1}}), 0UZ);
            s.publishTag(propMap({{"k2", 2}}), 0UZ); // same index, but should not be merged
            s[0UZ] = 11;
            s[1UZ] = 22;
            s.publish(2UZ);
        }
        {
            auto data = reader.get();
            auto tags = tagReader.get();
            expect(eq(tags.size(), 2UZ));
            expect(eq(tags[0].map.size(), 1UZ));
            expect(static_cast<const gr::ValueMapView&>(tags[0].map) == static_cast<const gr::ValueMapView&>(propMap({{"k1", 1}}))) << "tag 0 carries k1=1";
            expect(eq(tags[1].map.size(), 1UZ));
            expect(static_cast<const gr::ValueMapView&>(tags[1].map) == static_cast<const gr::ValueMapView&>(propMap({{"k2", 2}}))) << "tag 1 carries k2=2";
            expect(std::ranges::equal(data, std::vector<int>{11, 22}));
        }
    } | TagBufferVariants{};

    "Async/Optional attribute flags"_test = [] {
        using OptionalPort = PortIn<int, gr::Optional>;
        using AsyncPort    = PortIn<int, gr::Async>;
        static_assert(OptionalPort::kIsOptional);
        static_assert(OptionalPort::kIsSynch);
        static_assert(!AsyncPort::kIsSynch);
        static_assert(!AsyncPort::kIsOptional);
    };

    "nSamplesUntilNextTag & samples_to_eos_tag"_test = []<typename W>(W) {
        using TagBuf = typename W::type;
        PortIn<int, TagBufferType<TagBuf>> in;
        in.materialiseDefaultBuffer();
        auto w  = in.buffer().streamBuffer.new_writer();
        auto tw = in.buffer().tagBuffer.new_writer();
        {
            auto ws = w.template tryReserve<SpanReleasePolicy::ProcessAll>(10UZ);
            auto ts = tw.tryReserve(2UZ);
            std::iota(ws.begin(), ws.end(), 0);
            writeRawTag(ts, 0, 3, propMap({{"id", "t0"}}));
            writeRawTag(ts, 1, 8, propMap({{"id", "eos"}, {gr::tag::kEndOfStream.key(), true}}));
            ts.publish(2UZ);
            ws.publish(10UZ);
        }
        auto dist1 = gr::nSamplesUntilNextTag(in, 0);
        expect(dist1.has_value());
        expect(eq(dist1.value(), 3UZ));

        auto dist2 = gr::samples_to_eos_tag(in, 0);
        expect(dist2.has_value());
        expect(eq(dist2.value(), 8UZ));
    } | TagBufferVariants{};

    "samples_to_eos_tag checks a backlog of tags once and still finds an end-of-stream tag behind it"_test = []<typename W>(W) {
        using TagBuf = typename W::type;
        PortIn<int, TagBufferType<TagBuf>> in;
        in.materialiseDefaultBuffer();
        auto w  = in.buffer().streamBuffer.new_writer();
        auto tw = in.buffer().tagBuffer.new_writer();
        {
            auto ws = w.template tryReserve<SpanReleasePolicy::ProcessAll>(10UZ);
            std::iota(ws.begin(), ws.end(), 0);
            ws.publish(10UZ);
        }
        publishRawTags(tw, {{2UZ, propMap({{"id", "a"}})}, {2UZ, propMap({{"id", "b"}})}, {2UZ, propMap({{gr::tag::kEndOfStream.key(), false}})}});
        expect(!gr::samples_to_eos_tag(in).has_value()) << "no tag ends the stream; one says so with false";
        expect(eq(in._endOfStreamScan.position, 3UZ)) << "the three checked tags are not checked again";

        publishRawTags(tw, {{7UZ, propMap({{"id", "eos"}, {gr::tag::kEndOfStream.key(), true}})}});
        expect(eq(gr::samples_to_eos_tag(in).value_or(0UZ), 7UZ)) << "the end-of-stream tag behind the checked ones";
        expect(!gr::samples_to_eos_tag(in, 8UZ).has_value()) << "none at or after sample 8";
        expect(eq(in._endOfStreamScan.position, 3UZ)) << "an end-of-stream tag is never skipped, so each call still finds it";
    } | TagBufferVariants{};

    "samples_to_eos_tag resumes at the first unread tag once tags past its scan are consumed"_test = []<typename W>(W) {
        using TagBuf = typename W::type;
        PortIn<int, TagBufferType<TagBuf>> in;
        in.materialiseDefaultBuffer();
        auto w  = in.buffer().streamBuffer.new_writer();
        auto tw = in.buffer().tagBuffer.new_writer();
        {
            auto ws = w.template tryReserve<SpanReleasePolicy::ProcessAll>(10UZ);
            std::iota(ws.begin(), ws.end(), 0);
            ws.publish(10UZ);
        }
        publishRawTags(tw, {{1UZ, propMap({{"id", "a"}})}, {2UZ, propMap({{"id", "b"}})}});
        expect(!gr::samples_to_eos_tag(in).has_value());
        expect(eq(in._endOfStreamScan.position, 2UZ));

        publishRawTags(tw, {{3UZ, propMap({{"id", "c"}})}, {4UZ, propMap({{"id", "d"}})}});
        {
            auto read = in.tagReader().get(3UZ);
            expect(read.consume(3UZ)) << "a, b and c, one past the scan";
        }
        publishRawTags(tw, {{6UZ, propMap({{"id", "eos"}, {gr::tag::kEndOfStream.key(), true}})}});
        expect(eq(gr::samples_to_eos_tag(in).value_or(0UZ), 6UZ)) << "the end-of-stream tag behind the unread d";
        expect(eq(in._endOfStreamScan.position, 4UZ)) << "restarted at d, the first unread tag, and passed it";
    } | TagBufferVariants{};

    "samples_to_eos_tag starts over on a new tag ring"_test = []<typename W>(W) {
        using TagBuf = typename W::type;
        using In     = PortIn<int, TagBufferType<TagBuf>>;
        In in;
        in.materialiseDefaultBuffer();
        auto ownStream = in.buffer().streamBuffer.new_writer(); // an input counts as connected while its ring has a writer
        auto ownWriter = in.buffer().tagBuffer.new_writer();
        publishRawTags(ownWriter, {{0UZ, propMap({{"id", "a"}})}, {0UZ, propMap({{"id", "b"}})}, {0UZ, propMap({{"id", "c"}})}});
        expect(!gr::samples_to_eos_tag(in).has_value());
        expect(eq(in._endOfStreamScan.position, 3UZ));

        In other;
        other.materialiseDefaultBuffer();
        auto rings       = other.buffer();
        auto otherStream = rings.streamBuffer.new_writer();
        auto otherWriter = rings.tagBuffer.new_writer();
        in.setBuffer(rings.streamBuffer, rings.tagBuffer);
        expect(eq(in._endOfStreamScan.position, 0UZ)) << "setBuffer forgets the old ring's scan, also when the new ring reuses its address";
        publishRawTags(otherWriter, {{0UZ, propMap({{gr::tag::kEndOfStream.key(), true}})}, {0UZ, propMap({{"id", "d"}})}, {0UZ, propMap({{"id", "e"}})}, {0UZ, propMap({{"id", "f"}})}});
        expect(eq(gr::samples_to_eos_tag(in).value_or(1UZ), 0UZ)) << "the first tag of the new ring ends the stream, though the old ring's scan had passed position 3";
    } | TagBufferVariants{};
};

const boost::ut::suite<"port::BitMask"> _bitmask = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;
    using enum gr::PortDirection;
    using enum gr::PortType;
    using port::BitMask;
    using port::BitPattern;

    "bitmask encode/decode"_test = [] {
        constexpr BitMask mask = port::encodeMask(INPUT, STREAM, true, false, false);
        using enum BitMask;
        expect(static_cast<bool>(mask & Input));
        expect(static_cast<bool>(mask & Stream));
        expect(static_cast<bool>(mask & Synchronous));
        expect(not static_cast<bool>(mask & Optional));
        expect(not static_cast<bool>(mask & Connected));
    };

    "bitmask match - exact sync"_test = [] {
        constexpr BitMask    mask    = port::encodeMask(INPUT, STREAM, true, false, false);
        constexpr BitPattern pattern = port::matchBits(PortSync::SYNCHRONOUS);
        expect(pattern.matches(mask)) << "Expected synchronous bit to match";
    };

    "bitmask match - async mismatch"_test = [] {
        constexpr BitMask    mask    = port::encodeMask(INPUT, STREAM, true, false, false);
        constexpr BitPattern pattern = port::matchBits(PortSync::ASYNCHRONOUS);
        expect(not pattern.matches(mask)) << "Expected mismatch for ASYNC vs SYNC";
    };

    "bitmask match - any port direction"_test = [] {
        constexpr BitMask    mask    = port::encodeMask(INPUT, STREAM, true, false, false);
        constexpr BitPattern pattern = port::pattern<PortDirection::INPUT, PortDirection::OUTPUT>();
        expect(pattern.matches(mask)) << "ANY direction must not filter";
    };

    "pattern composition with |"_test = [] {
        constexpr BitPattern pattern1 = port::matchBits(INPUT);
        constexpr BitPattern pattern2 = port::matchBits(PortSync::SYNCHRONOUS);
        constexpr BitPattern composed = pattern1 | pattern2;

        constexpr BitMask mask = port::encodeMask(INPUT, STREAM, true, false, false);
        expect(composed.matches(mask)) << "composed mask should match";
    };

    "pattern<...> NTTP matcher"_test = [] {
        constexpr BitPattern pattern = port::pattern<OUTPUT, PortSync::ASYNCHRONOUS>();
        constexpr BitMask    mask1   = port::encodeMask(OUTPUT, MESSAGE, false, false, false);
        constexpr BitMask    mask2   = port::encodeMask(INPUT, MESSAGE, false, false, false);

        expect(pattern.matches(mask1));
        expect(!pattern.matches(mask2));
    };

    "encodeMask OUTPUT/MESSAGE/optional/connected"_test = [] {
        constexpr BitMask mask = port::encodeMask(OUTPUT, MESSAGE, false, true, true);
        using enum BitMask;
        expect(not any(mask, Input));
        expect(not any(mask, Stream));
        expect(not any(mask, Synchronous));
        expect(any(mask, Optional));
        expect(any(mask, Connected));
    };

    "predicates & decoders"_test = [] {
        constexpr BitMask mask = port::encodeMask(INPUT, STREAM, true, true, true);
        expect(isInput(mask));
        expect(isStream(mask));
        expect(isSynchronous(mask));
        expect(isConnected(mask));
        expect(decodeDirection(mask) == INPUT);
        expect(decodePortType(mask) == STREAM);
    };

    "decode from None"_test = [] {
        constexpr BitMask mask = BitMask::None;
        expect(not isInput(mask));
        expect(not isStream(mask));
        expect(not isSynchronous(mask));
        expect(not isConnected(mask));
        expect(decodeDirection(mask) == OUTPUT); // default when Input-bit not set
        expect(decodePortType(mask) == MESSAGE); // default when Stream-bit not set
    };

    "enum comparison operators"_test = [] {
        constexpr BitMask mask = port::encodeMask(INPUT, STREAM, false, false, false);
        expect(mask == INPUT);
        expect(mask != OUTPUT);
        expect(STREAM == mask);
        expect(MESSAGE != mask);
    };

    "bitwise ops"_test = [] {
        using enum BitMask;
        constexpr BitMask a = Input | Stream;
        constexpr BitMask b = Stream | Synchronous;
        expect(any(a & Input, Input));
        expect(any(b & Stream, Stream));
        expect(not any(a & Synchronous, Synchronous));
    };

    "BitPattern::Any matches everything"_test = [] {
        constexpr BitPattern anyPattern = BitPattern::Any();
        constexpr BitMask    mask1      = port::encodeMask(INPUT, STREAM, true, false, false);
        constexpr BitMask    mask2      = port::encodeMask(OUTPUT, MESSAGE, false, true, true);
        expect(anyPattern.matches(mask1));
        expect(anyPattern.matches(mask2));
        expect(anyPattern.matches(BitMask::None));
    };

    "matchBits don't-care Optional/Connected"_test = [] {
        constexpr BitPattern pattern = port::matchBits(INPUT); // only masks 'Input'
        constexpr BitMask    mask    = port::encodeMask(INPUT, STREAM, true, true, true);
        expect(pattern.matches(mask)) << "Extra bits must not invalidate the match";
    };

    "matchBits OUTPUT/MESSAGE"_test = [] {
        constexpr BitPattern patternDirection = port::matchBits(OUTPUT);
        constexpr BitPattern patternType      = port::matchBits(MESSAGE);
        constexpr BitMask    mask             = port::encodeMask(OUTPUT, MESSAGE, false, false, false);
        expect(patternDirection.matches(mask));
        expect(patternType.matches(mask));
    };

    "pattern<> empty pack == Any"_test = [] {
        constexpr BitPattern pat  = port::pattern<>();
        constexpr BitMask    mask = port::encodeMask(INPUT, STREAM, true, false, true);
        expect(pat.matches(mask));
        expect(pat.matches(BitMask::None));
    };

    "pattern mismatch"_test = [] {
        constexpr BitPattern pattern = port::matchBits(INPUT) | port::matchBits(PortSync::ASYNCHRONOUS);
        constexpr BitMask    mask    = port::encodeMask(INPUT, STREAM, true, false, false); // SYNC
        expect(not pattern.matches(mask));
    };
};

const boost::ut::suite<"PortMetaInfo"> _pmi = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;
    using namespace std::string_literals;

    "default ctor"_test = [] {
        PortMetaInfo metaInfo;
        expect(eq(metaInfo.sample_rate.value, 1.f));
        expect(eq(metaInfo.signal_name.value, "<unnamed>"_spmr));
    };

    "datatype-ctor"_test = [] {
        PortMetaInfo metaInfo{"float32"};
        expect(eq(metaInfo.data_type.value, "float32"s));
    };

    "update from a property_map sets every field it names"_test = [] {
        const property_map metaInfo{{gr::tag::kSampleRate.shortKey(), 48000.f}, {gr::tag::kSignalName.shortKey(), "TestSignal"}, //
            {gr::tag::kSignalQuantity.shortKey(), "voltage"}, {gr::tag::kSignalUnit.shortKey(), "V"},                            //
            {gr::tag::kSignalMin.shortKey(), -1.f}, {gr::tag::kSignalMax.shortKey(), 1.f}};
        PortMetaInfo       portMetaInfo;
        expect(portMetaInfo.update(metaInfo).has_value());

        expect(eq(48000.f, portMetaInfo.sample_rate.value));
        expect(eq("TestSignal"_spmr, portMetaInfo.signal_name.value));
        expect(eq("voltage"_spmr, portMetaInfo.signal_quantity.value));
        expect(eq("V"_spmr, portMetaInfo.signal_unit.value));
        expect(eq(-1.f, portMetaInfo.signal_min.value));
        expect(eq(+1.f, portMetaInfo.signal_max.value));
    };

    "update refuses a value of the wrong type and keeps the field as it was"_test = [] {
        PortMetaInfo portMetaInfo;
        const float  defaultSampleRate = portMetaInfo.sample_rate.value;
        expect(!portMetaInfo.update(property_map{{gr::tag::kSampleRate.shortKey(), "WRONG TYPE STRING"s}}).has_value());
        expect(eq(portMetaInfo.sample_rate.value, defaultSampleRate));
    };

    "update & get roundtrip"_test = [] {
        PortMetaInfo metaInfo{"f32"};
        metaInfo.name = "TestPortName";
        property_map props;
        props["data_type"]                     = "f32_42";          // this field won't be updated, not in gr::tag::kDefaultTags
        props["name"]                          = "TestPortName_42"; // this field won't be updated, not in gr::tag::kDefaultTags
        props[tag::kSampleRate.shortKey()]     = 48000.f;
        props[tag::kSignalName.shortKey()]     = "IF";
        props[tag::kSignalQuantity.shortKey()] = "voltage";
        props[tag::kSignalUnit.shortKey()]     = "[V]";
        props[tag::kSignalMin.shortKey()]      = -1.f;
        props[tag::kSignalMax.shortKey()]      = 1.f;
        expect(metaInfo.update(props).has_value());
        expect(eq(metaInfo.sample_rate.value, 48000.f));
        expect(eq(metaInfo.signal_name.value, "IF"_spmr));
        expect(eq(metaInfo.signal_quantity.value, "voltage"_spmr));
        expect(eq(metaInfo.signal_unit.value, "[V]"_spmr));
        expect(eq(metaInfo.signal_min.value, -1.f));
        expect(eq(metaInfo.signal_max.value, +1.f));

        const property_map out = metaInfo.get();
        expect(eq(out.value_or<std::string>("data_type", std::string()), "f32"s));
        expect(eq(out.value_or<std::string>("name", std::string()), "TestPortName"s));
        expect(eq(out.find_value(tag::kSampleRate.shortKey()).value().value_or(0.0f), 48000.f));
        expect(eq(out.find_value(tag::kSignalName.shortKey()).value().value_or(std::string()), "IF"s));
        expect(eq(out.find_value(tag::kSignalQuantity.shortKey()).value().value_or(std::string()), "voltage"s));
        expect(eq(out.find_value(tag::kSignalUnit.shortKey()).value().value_or(std::string()), "[V]"s));
        expect(eq(out.find_value(tag::kSignalMin.shortKey()).value().value_or(0.0f), -1.f));
        expect(eq(out.find_value(tag::kSignalMax.shortKey()).value().value_or(0.0f), 1.f));
    };

    "update converts an integer losslessly and refuses a string"_test = [] {
        PortMetaInfo metaInfo;
        property_map integer;
        integer[tag::kSampleRate.shortKey()] = 123;
        expect(metaInfo.update(integer).has_value());
        expect(eq(metaInfo.sample_rate.value, 123.f));
        property_map wrong;
        wrong[tag::kSampleRate.shortKey()] = std::string("fast");
        expect(!metaInfo.update(wrong).has_value());
        expect(eq(metaInfo.sample_rate.value, 123.f));
    };

    "update applies every convertible key and reports the refused one"_test = [] {
        PortMetaInfo metaInfo;
        property_map p;
        p[gr::tag::kSampleRate.shortKey()] = 42.f;
        p[gr::tag::kSignalMin.shortKey()]  = std::string("wrong_type_string");
        p[gr::tag::kSignalMax.shortKey()]  = 42.;
        expect(!metaInfo.update(p).has_value());
        expect(eq(metaInfo.sample_rate.value, 42.f));
        expect(eq(metaInfo.signal_min.value, std::numeric_limits<float>::lowest()));
        expect(eq(metaInfo.signal_max.value, 42.f)) << "a double converts losslessly into the float field";
    };

    "port meta auto-updates canonical fields from gr:-prefixed and bare keys"_test = [] {
        PortMetaInfo metaInfo;
        property_map wireTag;
        wireTag[gr::tag::kSampleRate.key()] = 48000.f;
        expect(metaInfo.update(wireTag).has_value());
        expect(eq(metaInfo.sample_rate.value, 48000.f));

        property_map bareConfig;
        bareConfig[gr::tag::kSignalMin.shortKey()] = -1.f; // bare config form
        expect(metaInfo.update(bareConfig).has_value());
        expect(eq(metaInfo.signal_min.value, -1.f));
    };

    "port meta never auto-updates non-canonical fields data_type and name"_test = [] {
        PortMetaInfo metaInfo{"f32"};
        metaInfo.name = "orig"s;
        property_map p;
        p[gr::tag::kSampleRate.key()] = 1000.f;             // canonical → updated
        p["data_type"]                = std::string("f64"); // non-canonical → ignored
        p["gr:name"]                  = std::string("new"); // non-canonical even when gr:-prefixed → ignored
        expect(metaInfo.update(p).has_value());
        expect(eq(metaInfo.sample_rate.value, 1000.f));
        expect(eq(metaInfo.data_type.value, "f32"s));
        expect(eq(metaInfo.name.value, "orig"s));
    };

    "get() roundtrip after partial update"_test = [] {
        PortMetaInfo m{"f32"};
        property_map p;
        p[gr::tag::kSignalMin.shortKey()] = -0.5f;
        p[gr::tag::kSignalMax.shortKey()] = +0.5f;
        expect(m.update(p).has_value());

        auto out = m.get();
        expect(eq(out.find_value(gr::tag::kSignalMin.shortKey()).value().value_or(0.0f), -0.5f));
        expect(eq(out.find_value(gr::tag::kSignalMax.shortKey()).value().value_or(0.0f), +0.5f));
        expect(eq(out.find_value(gr::tag::kSignalName.shortKey()).value().value_or(std::string()), "<unnamed>"s)) << "untouched defaults still there";
    };
};

const boost::ut::suite<"DynamicPort"> _dyn = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;

    "construct & weakRef"_test = [] {
        PortOut<int>      src;
        const DynamicPort dynSrc(src, DynamicPort::non_owned_reference_tag{});
        const DynamicPort wearReference = dynSrc.weakRef();
        expect(dynSrc == wearReference);
        expect(port::decodeDirection(dynSrc.portMaskInfo()) == PortDirection::OUTPUT);
        expect(port::decodePortType(dynSrc.portMaskInfo()) == PortType::STREAM);
        expect(dynSrc.typeName() == std::string("int32"));
    };

    "connect/disconnect runtime"_test = [] {
        PortOut<int> src;
        PortIn<int>  dst;
        DynamicPort  dynSrc(src, DynamicPort::non_owned_reference_tag{});
        DynamicPort  dynDst(dst, DynamicPort::non_owned_reference_tag{});

        expect(!dynSrc.isConnected());
        expect(dynSrc.connect(dynDst).has_value());
        expect(dynSrc.isConnected());
        expect(dynDst.isConnected());
        expect(eq(dynSrc.nReaders(), 1UZ));
        expect(eq(dynDst.nWriters(), 1UZ));

        expect(dynDst.disconnect().has_value());
        expect(!dynSrc.isConnected());
    };

    "resizeBuffer via DynamicPort (only output)"_test = [] {
        PortIn<int>  in;
        PortOut<int> out;
        DynamicPort  dynIn(in, DynamicPort::non_owned_reference_tag{});
        DynamicPort  dynOut(out, DynamicPort::non_owned_reference_tag{});
        expect(!dynIn.resizeBuffer(2048UZ).has_value());
        expect(dynOut.resizeBuffer(8192UZ).has_value());
        expect(eq(out.buffer().streamBuffer.size(), 8192UZ));
    };

    "portInfo/mask/meta snapshot"_test = [] {
        PortOut<float>    src;
        const DynamicPort dynSrc(src, DynamicPort::non_owned_reference_tag{});
        expect(port::decodePortType(dynSrc.portMaskInfo()) == PortType::STREAM);
        expect(port::decodeDirection(dynSrc.portMaskInfo()) == PortDirection::OUTPUT);
        expect(dynSrc.isArithmeticLikeValueType());
        port::BitMask mask = dynSrc.portMaskInfo();
        expect(gr::port::decodeDirection(mask) == PortDirection::OUTPUT);
        expect(!gr::port::isConnected(mask));
        PortMetaInfo metaInfo = dynSrc.metaInfo;
        expect(eq(metaInfo.data_type.value, std::string("float32")));
    };
};

const boost::ut::suite<"DynamicPort edge/error"> _dyn_edges = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;

    "direction/type mismatch -> FAILED"_test = [] {
        PortIn<int> inA;
        PortIn<int> inB;
        DynamicPort dynInA(inA, DynamicPort::non_owned_reference_tag{});
        DynamicPort dynInB(inB, DynamicPort::non_owned_reference_tag{});
        // input -> input: should not connect
        expect(!dynInA.connect(dynInB).has_value());

        MsgPortOut  msgOut;
        PortIn<int> streamIn;
        DynamicPort dynMsgOut(msgOut, DynamicPort::non_owned_reference_tag{});
        DynamicPort dynStreamIn(streamIn, DynamicPort::non_owned_reference_tag{});
        // message -> stream (value_type mismatch): should fail
        expect(!dynMsgOut.connect(dynStreamIn).has_value());
    };

    "double-connect idempotence & counts"_test = [] {
        PortOut<int> src;
        PortIn<int>  dst;
        DynamicPort  dynSrc(src, DynamicPort::non_owned_reference_tag{});
        DynamicPort  dynDst(dst, DynamicPort::non_owned_reference_tag{});

        expect(dynSrc.connect(dynDst).has_value());
        expect(dynSrc.connect(dynDst).has_value()); // second time should be harmless
        expect(eq(dynSrc.nReaders(), 1UZ));
        expect(eq(dynDst.nWriters(), 1UZ));
    };

    "multiple readers/writers count"_test = [] {
        PortOut<int> src;
        PortIn<int>  a;
        PortIn<int>  b;
        DynamicPort  dynSrc(src, DynamicPort::non_owned_reference_tag{});
        DynamicPort  dA(a, DynamicPort::non_owned_reference_tag{});
        DynamicPort  dB(b, DynamicPort::non_owned_reference_tag{});

        expect(dynSrc.connect(dA).has_value());
        expect(dynSrc.connect(dB).has_value());
        expect(dynSrc.nReaders() == 2UZ);
        expect(dA.nWriters() == 1UZ);
        expect(dB.nWriters() == 1UZ);

        expect(dA.disconnect().has_value());
        expect(dynSrc.nReaders() == 1UZ);
        expect(dB.nWriters() == 1UZ);
    };

    "owned_value_tag move semantics"_test = [] {
        PortOut<int> src;
        src.materialiseDefaultBuffer();
        DynamicPort dynPort1(std::move(src), DynamicPort::owned_value_tag{});
        std::size_t id_before = dynPort1.bufferSize();

        DynamicPort dynPort2(std::move(dynPort1));
        expect(dynPort2.bufferSize() == id_before);
        // d1 is moved-from; no neat way to inspect, but at least ensure d2 still works:
        expect(!dynPort2.isConnected());
    };
};

const boost::ut::suite<"Buffer sizing & counts"> _buf = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;

    "resize output twice reallocates & grows"_test = [] {
        PortOut<int> out;
        expect(out.resizeBuffer(4096UZ).has_value());
        std::size_t midSize = out.buffer().streamBuffer.size();
        expect(eq(midSize, 4096UZ));
        expect(out.resizeBuffer(midSize * 2).has_value());
        expect(eq(out.buffer().streamBuffer.size(), midSize * 2UZ));
    };

    "resizing an output to the ring it has keeps that ring, any other size or memory replaces it"_test = [] {
        std::pmr::monotonic_buffer_resource otherMemory; // outlives `out`, whose last ring it backs
        PortOut<float>                      out;
        expect(out.resizeBuffer(4096UZ).has_value());
        const void* const firstRing = out.bufferIdentity();
        expect(out.resizeBuffer(out.buffer().streamBuffer.size()).has_value());
        expect(eq(out.bufferIdentity(), firstRing)) << "a scheduler restart asks again for the same size and memory";

        expect(out.resizeBuffer(8192UZ).has_value());
        const void* const largerRing = out.bufferIdentity();
        expect(neq(largerRing, firstRing)) << "another size";
        expect(eq(out.buffer().streamBuffer.size(), 8192UZ));

        expect(out.resizeBuffer(8192UZ, &otherMemory).has_value());
        expect(neq(out.bufferIdentity(), largerRing)) << "another memory resource";
    };

    "resize input after connect is still no-op"_test = [] {
        PortOut<int> out;
        PortIn<int>  in;
        DynamicPort  dynOut(out, DynamicPort::non_owned_reference_tag{});
        DynamicPort  dynIn(in, DynamicPort::non_owned_reference_tag{});
        expect(dynOut.connect(dynIn).has_value());

        std::size_t before = in.buffer().streamBuffer.size();
        expect(in.resizeBuffer(before + 1234UZ).has_value());
        expect(eq(in.buffer().streamBuffer.size(), before));
    };

    "an output may stop without readers until one joins, and again once one left as finished"_test = [] {
        PortOut<int> out;
        PortIn<int>  finishing;
        PortIn<int>  leaving;
        expect(out.mayStopWithoutReaders()) << "nobody ever read it";
        expect(out.connect(finishing).has_value());
        expect(out.connect(leaving).has_value());
        expect(!out.mayStopWithoutReaders()) << "a reader joined";
        expect(leaving.disconnect().has_value());
        expect(!out.mayStopWithoutReaders()) << "a reader that left without finishing may come back";
        expect(finishing.disconnectAsFinished().has_value());
        expect(out.mayStopWithoutReaders()) << "a reader left as finished";
        expect(eq(out.nReaders(), 0UZ));
    };
};

const boost::ut::suite<"Message ports"> _msg = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;

    "basic MsgPort roundtrip"_test = [] { // NOSONAR (N.B. lambda size)
        MsgPortOut  out;
        MsgPortIn   in;
        DynamicPort dynOut(out, DynamicPort::non_owned_reference_tag{});
        DynamicPort dynIn(in, DynamicPort::non_owned_reference_tag{});
        expect(dynOut.connect(dynIn).has_value());

        auto reader1 = in.buffer().streamBuffer.new_reader(); // reader1 needs to exist before writing (can read/add read barriers to the writer then)
        {
            // publish three default-constructed messages
            auto span = out.tryReserve<SpanReleasePolicy::ProcessAll>(3UZ);
            expect(eq(span.size(), 3UZ));
            // Leave default gr::Message{} if that's fine, otherwise assign trivial payloads
            span.publish(3);
        } // N.B. actually published when the span goes out-of-scope

        { // first reader
            auto data = reader1.get<SpanReleasePolicy::ProcessAll>();
            expect(eq(data.size(), 3UZ)) << "reader 1 needs to read samples";
        }

        {                                                         // second reader -> added after samples have been published -> should see only samples created after this
            auto reader2 = in.buffer().streamBuffer.new_reader(); // 2nd reader
            auto data    = reader2.get<SpanReleasePolicy::ProcessAll>();
            expect(eq(data.size(), 0UZ)) << "reader 2 (late-added) needs zero samples";
        }
    };

    "two MsgPortOut fan into one MsgPortIn"_test = [] {
        MsgPortOut  first;
        MsgPortOut  second;
        MsgPortIn   in;
        DynamicPort dFirst(first, DynamicPort::non_owned_reference_tag{});
        DynamicPort dSecond(second, DynamicPort::non_owned_reference_tag{});
        DynamicPort dIn(in, DynamicPort::non_owned_reference_tag{});

        expect(dFirst.connect(dIn).has_value());
        expect(dSecond.connect(dIn).has_value());

        expect(eq(in.buffer().streamBuffer.n_writers(), 2UZ)) << "the later source joins the ring rather than taking it from the first";
        expect(eq(in.buffer().tagBuffer.n_writers(), 2UZ)) << "its tag writer must join a multi-producer tag ring as well";

        for (MsgPortOut* source : {&first, &second}) {
            auto span = source->reserve<gr::SpanReleasePolicy::ProcessAll>(1UZ);
            span[0]   = gr::Message{};
            span.publishTag(property_map{{"source", source == &first ? 1 : 2}}, 0UZ);
            span.publish(1UZ);
        }
        expect(eq(in.streamReader().available(), 2UZ)) << "both producers reach the one consumer";
        expect(eq(in.tagReader().get().size(), 2UZ)) << "and neither producer loses its tag";
    };

    "a span reports the slot its producer claimed"_test = [] {
        struct SharedRing : gr::StreamBufferType<gr::CircularBuffer<int, std::dynamic_extent, gr::ProducerType::Multi>> {};
        using SharedOut = gr::Port<int, gr::PortType::STREAM, gr::PortDirection::OUTPUT, SharedRing>;

        gr::CircularBuffer<int, std::dynamic_extent, gr::ProducerType::Multi> ring(64UZ);
        typename SharedOut::TagBufferType                                     tagsFirst(64UZ);
        typename SharedOut::TagBufferType                                     tagsSecond(64UZ);
        auto                                                                  consumer        = ring.new_reader();
        auto                                                                  tagReaderSecond = tagsSecond.new_reader();

        SharedOut first;
        SharedOut second;
        first.setBuffer(ring, tagsFirst);
        second.setBuffer(ring, tagsSecond);

        {
            auto spanFirst  = first.reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            auto spanSecond = second.reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            expect(eq(spanFirst.streamIndex, 0UZ));
            expect(eq(spanSecond.streamIndex, 1UZ)) << "the second producer claimed slot 1, not the publish cursor, and its span must say so";

            gr::property_map mark;
            mark["marker"] = true;
            spanSecond.publishTag(mark, 0UZ);
            spanFirst[0]  = 1;
            spanSecond[0] = 2;
            spanFirst.publish(1UZ);
            spanSecond.publish(1UZ);
        }

        expect(eq(consumer.available(), 2UZ)) << "both claims reach the consumer";
        expect(eq(tagReaderSecond.get().size(), 1UZ)) << "a span knows its claim, so a tag it places on a shared ring has a position";
    };

    "MsgPort resize + connect counts"_test = [] {
        MsgPortOut  src;
        MsgPortIn   a;
        MsgPortIn   b;
        DynamicPort dynSrc(src, DynamicPort::non_owned_reference_tag{});
        DynamicPort dA(a, DynamicPort::non_owned_reference_tag{});
        DynamicPort dB(b, DynamicPort::non_owned_reference_tag{});

        expect(dynSrc.connect(dA).has_value());
        expect(dynSrc.connect(dB).has_value());
        expect(eq(dynSrc.nReaders(), 2UZ));

        auto before = src.buffer().streamBuffer.size();
        expect(dynSrc.resizeBuffer(before * 2UZ).has_value());
        expect(eq(src.buffer().streamBuffer.size(), before * 2UZ));
    };
};

struct TrackingResource : std::pmr::memory_resource {
    std::pmr::memory_resource* _upstream;
    std::atomic<std::size_t>   _allocCount{0};
    std::atomic<std::size_t>   _bytesAllocated{0};
    std::atomic<std::size_t>   _bytesOutstanding{0};

    explicit TrackingResource(std::pmr::memory_resource* upstream = std::pmr::get_default_resource()) : _upstream(upstream) {}

    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        ++_allocCount;
        _bytesAllocated += bytes;
        _bytesOutstanding += bytes;
        return _upstream->allocate(bytes, alignment);
    }

    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        _bytesOutstanding -= bytes;
        _upstream->deallocate(p, bytes, alignment);
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

const boost::ut::suite<"Port lists"> _portLists = [] {
    using namespace boost::ut;
    using namespace gr;

    "a connected input in a list keeps its samples, tags and end-of-stream scan when the list moves"_test = [] {
        PortOut<float>             out;
        std::vector<PortIn<float>> ins(1UZ);
        expect(fatal(out.connect(ins[0]).has_value()));
        {
            auto span = out.reserve<SpanReleasePolicy::ProcessAll>(4UZ);
            std::ranges::copy(std::array{1.f, 2.f, 3.f, 4.f}, span.begin());
            span.publishTag(property_map{{"id", "tag@1"}}, 1UZ);
            span.publishTag(property_map{{gr::tag::kEndOfStream.key(), true}}, 3UZ);
            span.publish(4UZ);
        }
        expect(eq(gr::samples_to_eos_tag(ins[0]).value_or(0UZ), 3UZ));
        const std::size_t          scannedBefore = ins[0]._endOfStreamScan.position;
        const PortIn<float>* const before        = ins.data();
        expect(gr::resizePorts(ins, ins.capacity() + 1UZ).has_value());
        expect(fatal(ins.data() != before)) << "the list reallocated, so the port moved";

        expect(ins[0].isConnected());
        expect(eq(ins[0]._endOfStreamScan.position, scannedBefore)) << "the tags already checked are not checked again";
        expect(eq(gr::samples_to_eos_tag(ins[0]).value_or(0UZ), 3UZ)) << "and the end-of-stream tag is still found";
        expect(eq(ins[0].tagReader().get().size(), 2UZ)) << "both tags in flight arrive";
        {
            auto span = out.reserve<SpanReleasePolicy::ProcessAll>(1UZ);
            span[0]   = 5.f;
            span.publish(1UZ);
        }
        expect(std::ranges::equal(ins[0].streamReader().get(5UZ), std::array{1.f, 2.f, 3.f, 4.f, 5.f})) << "what was in flight, then what the source published after the move";
    };

    "a connected output in a list keeps its default value and its reader when the list moves"_test = [] {
        std::vector<PortOut<float>> outs(1UZ);
        PortIn<float>               in;
        outs[0].default_value = 0.5f;
        expect(fatal(outs[0].connect(in).has_value()));
        const PortOut<float>* const before = outs.data();
        expect(gr::resizePorts(outs, outs.capacity() + 1UZ).has_value());
        expect(fatal(outs.data() != before));

        expect(eq(outs[0].default_value, 0.5f));
        {
            auto span = outs[0].reserve<SpanReleasePolicy::ProcessAll>(2UZ);
            std::ranges::copy(std::array{6.f, 7.f}, span.begin());
            span.publish(2UZ);
        }
        expect(std::ranges::equal(in.streamReader().get(2UZ), std::array{6.f, 7.f}));
    };

    "a port list refuses to drop a connected port, naming it, and stays as it was"_test = [] {
        PortOut<float>             out;
        std::vector<PortIn<float>> ins(3UZ);
        std::ranges::for_each(ins, [](PortIn<float>& port) { port.metaInfo.name = "in"; });
        expect(fatal(out.connect(ins[2]).has_value()));

        const std::expected<void, Error> shrunk = gr::resizePorts(ins, 1UZ);
        expect(fatal(!shrunk.has_value()));
        expect(shrunk.error().message.contains("in#2")) << shrunk.error().message;
        expect(eq(ins.size(), 3UZ));
        expect(ins[2].isConnected());

        expect(gr::resizePorts(ins, 4UZ).has_value()) << "growing keeps the connected port";
        expect(eq(ins.size(), 4UZ));
        expect(ins[2].isConnected());
    };
};

const boost::ut::suite<"PMR resource forwarding"> _pmr = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;

    "resizeBuffer with custom data resource"_test = [] {
        TrackingResource dataTracker;
        PortOut<float>   out;

        expect(out.resizeBuffer(4096UZ, &dataTracker, nullptr).has_value());
        expect(gt(dataTracker._allocCount.load(), 0UZ)) << "data resource should have been used";
        expect(gt(dataTracker._bytesAllocated.load(), 0UZ));
    };

    "resizeBuffer with custom tag resource"_test = [] {
        TrackingResource tagTracker;
        PortOut<float>   out;

        expect(out.resizeBuffer(4096UZ, nullptr, &tagTracker).has_value());
        expect(gt(tagTracker._allocCount.load(), 0UZ)) << "tag resource should have been used";
    };

    "resizeBuffer with both custom resources"_test = [] {
        TrackingResource dataTracker;
        TrackingResource tagTracker;
        PortOut<float>   out;

        expect(out.resizeBuffer(4096UZ, &dataTracker, &tagTracker).has_value());
        expect(gt(dataTracker._allocCount.load(), 0UZ)) << "data resource should have been used";
        expect(gt(tagTracker._allocCount.load(), 0UZ)) << "tag resource should have been used";
    };

    "resizeBuffer with nullptr uses default allocator"_test = [] {
        PortOut<float> out;
        expect(out.resizeBuffer(4096UZ).has_value());
        const auto sizeBefore = out.buffer().streamBuffer.size();

        expect(out.resizeBuffer(sizeBefore * 2, nullptr, nullptr).has_value());
        expect(eq(out.buffer().streamBuffer.size(), sizeBefore * 2));
    };

    "disconnect() of an input whose writer already left reports it and frees the ring"_test = [] {
        TrackingResource resource;
        {
            PortOut<float> out;
            PortIn<float>  in;
            expect(out.resizeBuffer(4096UZ, &resource, &resource).has_value());
            expect(out.connect(in).has_value());
            expect(gt(resource._bytesOutstanding.load(), 0UZ));

            expect(out.disconnect().has_value());
            expect(!in.isConnected()) << "no writer is left";
            expect(gt(resource._bytesOutstanding.load(), 0UZ)) << "the input still holds the ring";

            expect(!in.disconnect().has_value()) << "the input was not connected any more";
            expect(eq(resource._bytesOutstanding.load(), 0UZ)) << "the ring is freed although `in` and `out` live";
        }
        expect(eq(resource._bytesOutstanding.load(), 0UZ));
    };

    "DynamicPort resizeBuffer forwards PMR resources"_test = [] {
        TrackingResource dataTracker;
        PortOut<float>   out;
        DynamicPort      dynOut(out, DynamicPort::non_owned_reference_tag{});

        expect(dynOut.resizeBuffer(4096UZ, &dataTracker, nullptr).has_value());
        expect(gt(dataTracker._allocCount.load(), 0UZ)) << "data resource should have been forwarded through DynamicPort";
    };
};

const boost::ut::suite<"tag-distance helpers"> _tagdist = [] { // NOSONAR (N.B. lambda size)
    using namespace boost::ut;
    using namespace gr;

    "no tags -> nullopt"_test = [] {
        PortIn<int> in;
        expect(!nSamplesUntilNextTag(in, 0UZ).has_value());
    };

    "custom predicate"_test = []<typename W>(W) {
        using TagBuf = typename W::type;
        PortIn<int, TagBufferType<TagBuf>> in;
        in.materialiseDefaultBuffer();
        auto writer    = in.buffer().streamBuffer.new_writer();
        auto tagWriter = in.buffer().tagBuffer.new_writer();
        {
            auto span    = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(5UZ);
            auto tagSpan = tagWriter.tryReserve(1UZ);
            std::iota(span.begin(), span.end(), 0);
            writeRawTag(tagSpan, 0, 2, propMap({{"x", 1}}));
            tagSpan.publish(1UZ);
            span.publish(5UZ);
        }
        auto pred = [](const auto& t, std::size_t pos) { return t.index >= pos && t.map.contains("x"); };
        auto val  = gr::nSamplesToNextTagConditional(in, pred, 0UZ);
        expect(val.has_value());
        expect(eq(val.value(), 2UZ));
    } | TagBufferVariants{};
};

const boost::ut::suite<"Port PMR resource access"> portResourceTests = [] {
    using namespace boost::ut;
    using namespace gr;

    "output port exposes tagResource and dataResource"_test = [] {
        PortOut<float> out;
        expect(out.tagResource() != nullptr) << "tagResource returns non-null";
        expect(out.dataResource() != nullptr) << "dataResource returns non-null";
    };

    "output port exposes custom resources after resizeBuffer"_test = [] {
        constexpr std::size_t               kArenaSize = 99'968; // ~100 kB, cache-line aligned (1562 × 64)
        std::array<std::byte, kArenaSize>   tagArena{};
        std::array<std::byte, kArenaSize>   dataArena{};
        std::pmr::monotonic_buffer_resource tagMr(tagArena.data(), tagArena.size(), std::pmr::null_memory_resource());
        std::pmr::monotonic_buffer_resource dataMr(dataArena.data(), dataArena.size(), std::pmr::null_memory_resource());

        PortOut<float> out;
        expect(out.resizeBuffer(32, &dataMr, &tagMr).has_value());

        expect(eq(out.tagResource(), static_cast<std::pmr::memory_resource*>(&tagMr)));
        expect(eq(out.dataResource(), static_cast<std::pmr::memory_resource*>(&dataMr)));
    };

    "makeTagMap returns property_map using tag buffer resource"_test = [] {
        PortOut<float> out;
        auto           tagMap = out.makeTagMap();
        expect(eq(tagMap.resource(), out.tagResource()));
    };

    "tag::put uses map allocator for keys and values"_test = [] {
        PortOut<float> out;
        auto           tagMap = out.makeTagMap();

        tag::put(tagMap, "trigger_name", std::string("GPS_PPS"));
        tag::put(tagMap, "trigger_time", std::uint64_t{42});

        expect(tagMap.contains("trigger_name"));
        expect(tagMap.contains("trigger_time"));

        auto nameIt = tagMap.find("trigger_name");
        expect(nameIt != tagMap.end());
        expect(eq((*nameIt).second.value_or(std::string_view{}), std::string_view("GPS_PPS")));
    };

    "tag::put with DefaultTag uses the gr: wire key"_test = [] {
        PortOut<float> out;
        auto           tagMap = out.makeTagMap();

        tag::put(tagMap, tag::kTriggerName, std::string("GPS_PPS"));
        tag::put(tagMap, tag::kTriggerTime, std::uint64_t{123456789});
        tag::put(tagMap, tag::kTriggerOffset, 0.5f);

        expect(tagMap.contains("gr:trigger_name")) << "wire key used";
        expect(tagMap.contains("gr:trigger_time"));
        expect(tagMap.contains("gr:trigger_offset"));

        expect(eq(tagMap["gr:trigger_time"].value_or(std::uint64_t{0}), std::uint64_t{123456789}));
    };
};

const boost::ut::suite<"Zero-capacity placeholder + lazy materialisation"> _zeroCap = [] { // NOSONAR
    using namespace boost::ut;
    using namespace gr;

    "default-constructed Port is zero-capacity (no allocation)"_test = [] {
        PortIn<int>  in;
        PortOut<int> out;
        expect(eq(in.bufferSize(), 0UZ)) << "input default ctor is allocation-free placeholder";
        expect(eq(out.bufferSize(), 0UZ)) << "output default ctor is allocation-free placeholder";
        expect(!in.isConnected()) << "zero-capacity input has no upstream writer";
        expect(!out.isConnected()) << "zero-capacity output has no downstream reader";
        expect(eq(in.available(), 0UZ));
        expect(eq(out.available(), 0UZ));
    };

    "CircularBuffer(0) does not allocate through the supplied resource"_test = [] {
        gr::allocator::pmr::CountingResource counter;
        std::pmr::polymorphic_allocator<int> alloc(&counter);
        gr::CircularBuffer<int>              empty(0UZ, alloc);
        expect(eq(counter.allocCount, 0UZ)) << "size 0 must not consume the PMR";
        expect(eq(empty.size(), 0UZ));
        expect(eq(empty.n_writers(), 0UZ));
        expect(eq(empty.n_readers(), 0UZ));
        {
            auto w = empty.new_writer();
            auto r = empty.new_reader();
            expect(eq(counter.allocCount, 0UZ)) << "constructing writer/reader on an empty buffer stays allocation-free";
            expect(eq(w.available(), 0UZ));
            expect(eq(r.available(), 0UZ));
            auto span = w.tryReserve<SpanReleasePolicy::ProcessNone>(8UZ);
            expect(eq(span.size(), 0UZ)) << "zero-capacity buffer can never satisfy a reservation";
            auto rspan = r.get<SpanReleasePolicy::ProcessNone>(0UZ);
            expect(eq(rspan.size(), 0UZ));
        }
        expect(eq(counter.allocCount, 0UZ));
    };

    "Port::materialiseDefaultBuffer brings the buffer online once"_test = [] {
        PortOut<int> out;
        expect(eq(out.bufferSize(), 0UZ));
        out.materialiseDefaultBuffer();
        const auto firstSize = out.bufferSize();
        expect(gt(firstSize, 0UZ));
        out.materialiseDefaultBuffer();
        expect(eq(out.bufferSize(), firstSize)) << "materialise is idempotent";
    };

    "connect() lazily materialises an unwired output port"_test = [] {
        PortOut<int> out;
        PortIn<int>  in;
        expect(eq(out.bufferSize(), 0UZ));
        expect(out.connect(in).has_value());
        expect(gt(out.bufferSize(), 0UZ)) << "writerHandlerInternal must allocate on first connect";
        expect(out.isConnected());
        expect(in.isConnected());

        { // scope so the WriterSpan's destructor publishes before the read below
            auto span = out.tryReserve<SpanReleasePolicy::ProcessAll>(3UZ);
            expect(eq(span.size(), 3UZ));
            span[0] = 10;
            span[1] = 20;
            span[2] = 30;
            span.publish(3UZ);
        }
        auto inSpan = in.streamReader().get<SpanReleasePolicy::ProcessAll>(3UZ);
        expect(eq(inSpan.size(), 3UZ));
        expect(eq(inSpan[0], 10));
        expect(eq(inSpan[1], 20));
        expect(eq(inSpan[2], 30));
    };

    "emitting a message on an unconnected msgOut is a no-op (does not block)"_test = [] {
        MsgPortOut msgOut;
        expect(!msgOut.isConnected());
        expect(eq(msgOut.bufferSize(), 0UZ));
        // Would block forever on a zero-capacity buffer's reserve() without the isConnected guard
        gr::emit(msgOut, gr::property_map{{"k", 1}}, {.endpoint = "ep", .serviceName = "svc"});
        expect(eq(msgOut.bufferSize(), 0UZ)) << "no message sent: port stays placeholder";
    };

    "disconnect() returns the port to a zero-capacity placeholder"_test = [] {
        PortOut<int> out;
        PortIn<int>  in;
        expect(out.connect(in).has_value());
        expect(gt(out.bufferSize(), 0UZ));
        expect(out.disconnect().has_value());
        expect(eq(out.bufferSize(), 0UZ)) << "post-disconnect: output reverts to allocation-free placeholder";
        expect(!out.isConnected());
    };
};

namespace {
constexpr std::uint32_t kEventKeys    = 2U;
constexpr std::uint32_t kEventPayload = 64U;
constexpr std::size_t   kEventSlot    = ((gr::pmt::blobBytesForKeys(kEventKeys, kEventPayload) + gr::pmt::kBlobAlignment - 1UZ) / gr::pmt::kBlobAlignment) * gr::pmt::kBlobAlignment;

[[nodiscard]] gr::property_map_view stageEvent(std::span<std::byte> slot) noexcept { return gr::property_map_view::formatAt(slot, kEventPayload, gr::pmt::entryCapacityForKeys(kEventKeys)); }

} // namespace

const boost::ut::suite<"EventPort"> _eventPort = [] {
    using namespace boost::ut;

    "an event published on EventPortOut arrives intact on EventPortIn"_test = [] {
        gr::EventPortOut out;
        gr::EventPortIn  in;
        expect(out.connect(in).has_value());

        alignas(gr::pmt::kBlobAlignment) std::array<std::byte, kEventSlot> scratch{};
        gr::property_map_view                                              staged = stageEvent(scratch);
        expect(staged.try_emplace(std::string_view{"seq"}, std::int64_t{42}));
        expect(staged.try_emplace(std::string_view{"name"}, std::string_view{"beam"}));

        { // the writer span publishes on destruction
            auto w = out.streamWriter().reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            expect(gr::emit(w, 0UZ, staged).has_value());
            expect(eq(w[0].blob().size(), staged.blob().size())) << "the buffer must own a copy of the payload";
            w.publish(1UZ);
        }

        std::ranges::fill(scratch, std::byte{0xAB}); // the staging slot is dead once published

        auto r = in.streamReader().get<gr::SpanReleasePolicy::ProcessAll>(1UZ);
        expect(eq(r.size(), 1UZ));
        const std::int64_t* seq = r[0].get_if<std::int64_t>(std::string_view{"seq"});
        expect(seq != nullptr);
        if (seq != nullptr) {
            expect(eq(*seq, std::int64_t{42}));
        }
        const auto name = r[0].get_if<std::string_view>(std::string_view{"name"});
        expect(name.has_value());
        if (name.has_value()) {
            expect(eq(*name, std::string_view{"beam"}));
        }
    };

    "two EventPortOut fan into one EventPortIn"_test = [] {
        gr::EventPortOut first;
        gr::EventPortOut second;
        gr::EventPortIn  in;

        expect(first.connect(in).has_value());
        expect(second.connect(in).has_value()) << "an event input accepts more than one source";
        expect(eq(in.streamReader().buffer().n_writers(), 2UZ));
        expect(first.isConnected() && second.isConnected() && in.isConnected());

        const auto publish = [&](gr::EventPortOut& port, std::int64_t source) {
            alignas(gr::pmt::kBlobAlignment) std::array<std::byte, kEventSlot> scratch{};
            gr::property_map_view                                              staged = stageEvent(scratch);
            expect(staged.try_emplace(std::string_view{"source"}, source));
            auto w = port.streamWriter().reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            expect(gr::emit(w, 0UZ, staged).has_value());
            w.publish(1UZ);
        };
        publish(first, 1);
        publish(second, 2);

        auto r = in.streamReader().get<gr::SpanReleasePolicy::ProcessAll>(2UZ);
        expect(eq(r.size(), 2UZ)) << "both sources must reach the single reader";
        std::vector<std::int64_t> sources;
        for (const gr::property_map_view& event : r) {
            const std::int64_t* source = event.get_if<std::int64_t>(std::string_view{"source"});
            expect(source != nullptr);
            if (source != nullptr) {
                sources.push_back(*source);
            }
        }
        std::ranges::sort(sources);
        expect(std::ranges::equal(sources, std::array<std::int64_t, 2>{1, 2}));
    };

    "a second PortOut cannot take over a connected PortIn"_test = [] {
        gr::PortOut<float> first;
        gr::PortOut<float> second;
        gr::PortIn<float>  in;

        expect(first.connect(in).has_value());
        expect(eq(first.streamWriter().buffer().n_readers(), 1UZ));

        expect(!second.connect(in).has_value()) << "an ordinary stream input takes one source only";
        expect(eq(first.streamWriter().buffer().n_readers(), 1UZ)) << "the first edge must survive the refusal";
        expect(eq(second.streamWriter().buffer().n_readers(), 0UZ));
    };

    "a port pins its buffer sizes at construction"_test = [] {
        gr::EventPortOut sized{{.streamBufferSize = 128UZ, .tagBufferSize = 16UZ}};
        gr::EventPortIn  in;
        expect(sized.connect(in).has_value());

        expect(eq(sized.streamWriter().buffer().size(), 128UZ));
        expect(eq(sized.tagWriter().buffer().size(), 16UZ));
    };

    "a tag ring several sources share is never claimed"_test = [] {
        expect(eq(gr::kDefaultSlotsPerPublish<gr::Tag>, 1UZ));
        expect(eq(gr::EventPortOut{}.tagSlotsPerPublish(), 1UZ)) << "a producer sharing a tag ring claims one slot per publish, not the whole ring";
        expect(eq(gr::EventPortOut{{.tagSlotsPerPublish = 4UZ}}.tagSlotsPerPublish(), 4UZ));
        expect(eq(gr::PortOut<float>{}.tagSlotsPerPublish(), std::numeric_limits<std::size_t>::max())) << "a sole producer may claim the whole tag ring";
        expect(eq(gr::PortOut<float>{}.streamSlotsPerPublish(), std::numeric_limits<std::size_t>::max())) << "an explicit reserve(n) is never truncated";
        expect(eq(gr::EventPortOut{{.streamSlotsPerPublish = 4UZ}}.streamSlotsPerPublish(), 4UZ));
    };

    "a port pins priority and sample limits at construction"_test = [] {
        gr::EventPortOut configured{{.priority = 3, .minSamples = 2UZ, .maxSamples = 64UZ}};
        expect(eq(configured.priority, std::int16_t{3}));
        expect(eq(configured.min_samples, 2UZ));
        expect(eq(configured.max_samples, 64UZ));
    };

    "an unconnected event input yields nothing and does not stall"_test = [] {
        gr::EventPortIn in;
        expect(!in.isConnected());
        expect(gr::EventPortIn::kIsOptional);
        expect(eq(in.streamReader().available(), 0UZ));
    };
};

namespace {
struct RecordingBlock {
    std::vector<std::string> errorMessages;
    bool                     stopRequested = false;

    void emitErrorMessage(std::string_view, std::string_view message) noexcept { errorMessages.emplace_back(message); }
    void requestStop() noexcept { stopRequested = true; }
};

constexpr std::size_t kTensorChunkBytes = 256UZ;
} // namespace

const boost::ut::suite<"TensorEmit"> _tensorEmit = [] {
    using namespace boost::ut;
    using TensorRing = gr::ChunkBuffer<gr::TensorView<float>, gr::ProducerType::Single>;

    "a tensor item larger than the chunk slot is refused by gr::emit and stops the block with a message naming the item"_test = [] {
        TensorRing ring(8UZ, 0UZ, kTensorChunkBytes, 1UZ); // a pool of one chunk
        auto       writer = ring.new_writer();
        auto       span   = writer.reserve<gr::SpanReleasePolicy::ProcessNone>(2UZ);

        const std::array<std::size_t, 1> small{4UZ};
        const std::array<std::size_t, 1> larger{kTensorChunkBytes};
        const auto                       fits    = gr::emit(span, 0UZ, std::span<const std::size_t>(small));
        const auto                       refused = gr::emit(span, 1UZ, std::span<const std::size_t>(larger));
        expect(fits.has_value());
        expect(!refused.has_value());
        expect(refused.error() == gr::EmitError::tooLarge) << "the pool holds one chunk, which the first item already claimed";

        RecordingBlock block;
        const auto     stopped = gr::emit(block, span, 1UZ, std::span<const std::size_t>(larger));
        expect(!stopped.has_value());
        expect(block.stopRequested);
        expect(eq(block.errorMessages.size(), 1UZ));
        expect(block.errorMessages.front() == "output item 1 refused: tooLarge") << block.errorMessages.front();
        span.publish(0UZ);
    };

    "a tensor emitted to a slot at or beyond the reservation is refused as beyondReservation"_test = [] {
        TensorRing ring(8UZ);
        auto       writer = ring.new_writer();
        auto       span   = writer.reserve<gr::SpanReleasePolicy::ProcessNone>(2UZ);

        const std::array<std::size_t, 1> extents{4UZ};
        const auto                       refused = gr::emit(span, span.size(), std::span<const std::size_t>(extents));
        expect(!refused.has_value());
        expect(refused.error() == gr::EmitError::beyondReservation);

        RecordingBlock block;
        expect(!gr::emit(block, span, span.size(), std::span<const std::size_t>(extents)).has_value());
        expect(block.stopRequested);
        expect(block.errorMessages.front() == std::format("output item {} refused: beyondReservation", span.size())) << block.errorMessages.front();
        span.publish(0UZ);
    };
};

const boost::ut::suite<"Port without buffers"> _portWithoutBuffers = [] {
    using namespace boost::ut;

    "constructing and disconnecting ports allocates nothing from the default resource"_test = [] {
        CountingDefaultResource          counting;
        std::pmr::memory_resource* const previous = std::pmr::set_default_resource(&counting);
        {
            gr::PortIn<float>  in;
            gr::PortOut<float> out;
            expect(!in.disconnect().has_value());
            expect(!out.disconnect().has_value());
        }
        std::pmr::set_default_resource(previous);
        expect(eq(counting.nAllocated, 0UZ)) << "allocations from the default resource";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
