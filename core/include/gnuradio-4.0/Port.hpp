#ifndef GNURADIO_PORT_HPP
#define GNURADIO_PORT_HPP

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstdint>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <variant>
#include <vector>

#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>
#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/meta/InlineHints.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#include "ByteRingBuffer.hpp"
#include "ChunkBuffer.hpp"
#include "CircularBuffer.hpp"
#include "DataSet.hpp"
#include "Message.hpp"
#include "Tag.hpp"
#include "annotated.hpp"

namespace gr {

using gr::meta::fixed_string;

enum class PortDirection { INPUT, OUTPUT };

enum class PortType {
    STREAM,  /*!< used for single-producer-only ond usually synchronous one-to-one or one-to-many communications */
    MESSAGE, /*!< used for multiple-producer one-to-one, one-to-many, many-to-one, or many-to-many communications */
    ANY      // 'ANY' only for querying and not to be used for port declarations
};

enum class PortSync { SYNCHRONOUS, ASYNCHRONOUS };

using PairRelIndexMapRef = std::pair<std::ptrdiff_t, std::reference_wrapper<const ValueMapView>>;

struct ToPairRelIndexMapRef {
    std::size_t streamIndex{};
    template<typename TTag> // tag-like storage or non-owning Tag — both expose .index and a ValueMapView-convertible .map
    PairRelIndexMapRef operator()(const TTag& tag) const noexcept {
        return {relIndex(tag.index, streamIndex), std::cref(static_cast<const ValueMapView&>(tag.map))};
    }

    [[nodiscard]] static constexpr std::ptrdiff_t relIndex(std::size_t abs, std::size_t base) noexcept { return abs >= base ? static_cast<std::ptrdiff_t>(abs - base) : -static_cast<std::ptrdiff_t>(base - abs); }
};

// rate-limited diagnostic for best-effort tag drops (descriptor ring / chunk-pool cap); a silently
// dropped gr:end_of_stream would otherwise leave the receiver running forever with no signal in Release
inline void warnDroppedTag(std::string_view reason, log::CallSite loc = {}) noexcept {
    static std::atomic<std::uint64_t> nDropped{0};
    if (const std::uint64_t n = nDropped.fetch_add(1, std::memory_order_relaxed) + 1; (n & (n - 1)) == 0) { // first, then powers of two
        gr::log::warning(gr::log::runtime("output tag dropped ({}); total dropped so far: {}", loc), reason, n);
    }
}

namespace port {
enum class BitMask : uint8_t {
    None        = 0U,
    Input       = 1U << 0U,
    Stream      = 1U << 1U,
    Synchronous = 1U << 2U,
    Optional    = 1U << 3U,
    Connected   = 1U << 4U,
};

constexpr BitMask operator|(BitMask a, BitMask b) { return static_cast<BitMask>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b)); }
constexpr BitMask operator&(BitMask a, BitMask b) { return static_cast<BitMask>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b)); }
constexpr bool    any(BitMask mask, BitMask test) { return static_cast<uint8_t>(mask & test) != 0; }

[[nodiscard]] inline constexpr BitMask encodeMask(PortDirection dir, PortType type, bool synchronous, bool optional, bool connected) noexcept {
    assert(type != PortType::ANY && "ANY is not encodable");

    using enum BitMask;
    BitMask mask = None;
    if (dir == PortDirection::INPUT) {
        mask = mask | Input;
    }
    if (type == PortType::STREAM) {
        mask = mask | Stream;
    }
    if (synchronous) {
        mask = mask | Synchronous;
    }
    if (optional) {
        mask = mask | Optional;
    }
    if (connected) {
        mask = mask | Connected;
    }
    return mask;
}

struct BitPattern {
    std::uint8_t mask;
    std::uint8_t value;

    constexpr BitPattern(BitMask m, BitMask v) : mask(static_cast<std::uint8_t>(m)), value(static_cast<std::uint8_t>(v)) {}
    constexpr BitPattern(BitMask m, std::uint8_t v) : mask(static_cast<std::uint8_t>(m)), value(v) {}
    constexpr BitPattern(std::uint8_t m, std::uint8_t v) : mask(m), value(v) {}

    [[nodiscard]] constexpr bool matches(std::uint8_t bits) const { return (bits & mask) == value; }
    [[nodiscard]] constexpr bool matches(BitMask b) const { return matches(static_cast<std::uint8_t>(b)); }
    constexpr BitPattern         operator|(const BitPattern& other) const { return BitPattern(static_cast<uint8_t>(mask | other.mask), static_cast<uint8_t>(value | other.value)); }
    static constexpr BitPattern  Any() { return BitPattern{0U, 0U}; }
};

[[nodiscard]] inline constexpr bool isConnected(BitMask m) { return any(m, BitMask::Connected); }
[[nodiscard]] inline constexpr bool isInput(BitMask m) { return any(m, BitMask::Input); }
[[nodiscard]] inline constexpr bool isStream(BitMask m) { return any(m, BitMask::Stream); }
[[nodiscard]] inline constexpr bool isSynchronous(BitMask m) { return any(m, BitMask::Synchronous); }

[[nodiscard]] inline constexpr PortDirection decodeDirection(BitMask m) { return isInput(m) ? PortDirection::INPUT : PortDirection::OUTPUT; }
[[nodiscard]] inline constexpr PortType      decodePortType(BitMask m) { return isStream(m) ? PortType::STREAM : PortType::MESSAGE; }

// comparison operators
[[nodiscard]] inline constexpr bool operator==(BitMask mask, PortDirection dir) { return decodeDirection(mask) == dir; }
[[nodiscard]] inline constexpr bool operator!=(BitMask mask, PortDirection dir) { return !(mask == dir); }
[[nodiscard]] inline constexpr bool operator==(BitMask mask, PortType type) { return decodePortType(mask) == type; }
[[nodiscard]] inline constexpr bool operator!=(BitMask mask, PortType type) { return !(mask == type); }
[[nodiscard]] inline constexpr bool operator==(PortDirection dir, BitMask mask) { return mask == dir; }
[[nodiscard]] inline constexpr bool operator!=(PortDirection dir, BitMask mask) { return !(mask == dir); }
[[nodiscard]] inline constexpr bool operator==(PortType type, BitMask mask) { return mask == type; }
[[nodiscard]] inline constexpr bool operator!=(PortType type, BitMask mask) { return !(mask == type); }

[[nodiscard]] inline constexpr BitPattern matchBits(PortDirection d) {
    using enum BitMask;
    switch (d) {
    case PortDirection::INPUT: return {Input, Input};
    case PortDirection::OUTPUT: return {Input, 0UZ};
    default: return BitPattern::Any();
    }
}

[[nodiscard]] inline constexpr BitPattern matchBits(PortType t) {
    using enum BitMask;
    switch (t) {
    case PortType::STREAM: return {Stream, Stream};
    case PortType::MESSAGE: return {Stream, 0UZ};
    case PortType::ANY: return BitPattern::Any();
    }
    return BitPattern::Any();
}

[[nodiscard]] inline constexpr BitPattern matchBits(PortSync s) {
    using enum BitMask;
    switch (s) {
    case PortSync::SYNCHRONOUS: return {Synchronous, Synchronous};
    case PortSync::ASYNCHRONOUS: return {Synchronous, 0UZ};
    }
    return BitPattern::Any();
}

template<auto... Enums>
[[nodiscard]] consteval BitPattern pattern() {
    BitPattern combined = BitPattern::Any();
    ((combined = combined | matchBits(Enums)), ...);
    return combined;
}
} // namespace port

/**
 * @brief optional port annotation argument to described whether the port can be handled within the same scheduling domain.
 *
 * @tparam PortDomainName the unique name of the domain, name shouldn't clash with other existing definitions (e.g. 'CPU' and 'GPU')
 */
template<fixed_string PortDomainName>
struct PortDomain {
    static constexpr fixed_string Name = PortDomainName;
};

template<typename T>
concept PortDomainLike = requires { T::Name; } && std::is_base_of_v<PortDomain<T::Name>, T>;

template<typename T>
using is_port_domain = std::bool_constant<PortDomainLike<T>>;

struct CPU : PortDomain<"CPU"> {};

struct GPU : PortDomain<"GPU"> {};

static_assert(is_port_domain<CPU>::value);
static_assert(is_port_domain<GPU>::value);
static_assert(!is_port_domain<int>::value);

struct PortMetaInfo {
    using description = Doc<R"*(@brief Port meta-information for increased type and physical-unit safety. Uses ISO 80000-1:2022 conventions.

**Some example usages:**
  * prevents to accidentally connect ports with incompatible sampling rates, quantity- and unit-types.
  * used to condition graphs/charts (notably the min/max range),
  * detect saturation/LNA non-linearities,
  * detect computation errors
  * ...

Follows the ISO 80000-1:2022 Quantities and Units conventions:
  * https://www.iso.org/standard/76921.html
  * https://en.wikipedia.org/wiki/ISO/IEC_80000
  * https://blog.ansi.org/iso-80000-1-2022-quantities-and-units/
)*">; // long-term goal: enable compile-time checks based on https://github.com/mpusz/mp-units (N.B. will become part of C++26)

    Annotated<std::string, "data type name", Visible, Doc<"portable port data type name">> data_type = "<unknown>";
    Annotated<std::string, "port name", Visible, Doc<"port name">>                         name;
    gr::SampleRate                                                                         sample_rate = 1.f;
    gr::SignalName                                                                         signal_name = "<unnamed>";
    gr::SignalQuantity                                                                     signal_quantity{};
    gr::SignalUnit                                                                         signal_unit{};
    gr::SignalMin                                                                          signal_min = std::numeric_limits<float>::lowest();
    gr::SignalMax                                                                          signal_max = std::numeric_limits<float>::max();

    GR_MAKE_REFLECTABLE(PortMetaInfo, data_type, name, sample_rate, signal_name, signal_quantity, signal_unit, signal_min, signal_max);

    constexpr PortMetaInfo() noexcept = default;
    explicit PortMetaInfo(std::string_view dataTypeName) noexcept : data_type(dataTypeName) {};

    [[nodiscard]] std::expected<void, Error> update(const property_map_view& metaInfo, log::CallSite location = {}) noexcept {
        static constexpr auto kMetaKeyIds = pmt::keys::idFlagsWhere([](std::string_view fieldKey) {
            bool namesMember = false;
            refl::for_each_data_member_index<PortMetaInfo>([&](auto kIdx) { namesMember = namesMember || refl::data_member_name<PortMetaInfo, kIdx>.view() == fieldKey; });
            return namesMember;
        });
        const auto            keys        = metaInfo.keys();
        bool                  any         = false;
        for (auto it = keys.begin(); it != keys.end() && !any; ++it) {
            const std::uint16_t id = it.keyId();
            any                    = kMetaKeyIds[id < kMetaKeyIds.size() ? id : pmt::keys::lookupShortId(gr::tag::settingsKey(*it))];
        }
        if (!any) {
            return {};
        }
        std::expected<void, Error> maybeError = {};
        for (const auto& [key, value] : metaInfo) {
            const std::string_view fieldKey = gr::tag::settingsKey(std::string_view{key});
            if (pmt::keys::lookupShortId(fieldKey) == pmt::keys::kIdUnknown) {
                continue;
            }
            refl::for_each_data_member_index<PortMetaInfo>([&key, &value, &fieldKey, &maybeError, &location, this](auto kIdx) {
                using MemberType = refl::data_member_type<PortMetaInfo, kIdx>;
                using Type       = unwrap_if_wrapped_t<std::remove_cvref_t<MemberType>>;

                const auto fieldName = refl::data_member_name<PortMetaInfo, kIdx>.view();
                if (fieldName == fieldKey) {
                    auto& member = refl::data_member<kIdx>(*this);
                    if constexpr (std::is_same_v<Type, std::string> || std::is_same_v<Type, std::pmr::string>) {
                        const auto str = value.value_or(std::string_view{});
                        if (str.data()) {
                            std::ignore = member.validate_and_set(str); // string_view overload — reuses buffer if cap sufficient
                        } else {
                            maybeError = std::unexpected(Error{gr::format("PortMetaInfo invalid-argument: incorrect type for key")});
                        }
                    } else {
                        const auto converted = pmt::convert_safely<Type, false>(value);
                        if (converted) {
                            std::ignore = member.validate_and_set(*converted);
                        } else {
                            maybeError = std::unexpected(Error{gr::format("PortMetaInfo invalid-argument: incorrect type for key {} (expected:{}, got:{} {}, value:{})", //
                                                                   std::string_view(key), gr::meta::type_name<Type>(), value.value_type(), value.container_type(), value),
                                location});
                        }
                    }
                }
            });
        }

        if (!maybeError.has_value()) {
            return maybeError;
        }
        return {};
    }

    [[nodiscard]] property_map get() const noexcept {
        property_map metaInfo;
        refl::for_each_data_member_index<PortMetaInfo>([&metaInfo, this](auto kIdx) { //
            metaInfo.insert_or_assign(std::pmr::string(refl::data_member_name<PortMetaInfo, kIdx>.view()), refl::data_member<kIdx>(*this).value);
        });

        return metaInfo;
    }
};

template<class T>
concept PortLike = requires(T t, const std::size_t nItems, const pmt::Value& newDefault, std::pmr::memory_resource* resource) { // dynamic definitions
    typename T::value_type;
    { t.defaultValue() } -> std::same_as<pmt::Value>;
    { t.setDefaultValue(newDefault) } -> std::same_as<bool>;
    { t.priority } -> std::convertible_to<std::int32_t>;
    { t.min_samples } -> std::convertible_to<std::size_t>;
    { t.max_samples } -> std::convertible_to<std::size_t>;
    { t.metaInfo } -> std::convertible_to<gr::PortMetaInfo>;
    { t.domain() } -> std::same_as<std::string_view>;
    { t.resizeBuffer(nItems, resource, resource) } -> std::same_as<std::expected<void, Error>>;
    { t.isConnected() } -> std::same_as<bool>;
    { t.disconnect() } -> std::same_as<std::expected<void, Error>>;
    { t.isSynchronous() } -> std::same_as<bool>;
    { t.isOptional() } -> std::same_as<bool>;
};

/**
 * @brief internal port buffer handler
 *
 * N.B. void* needed for type-erasure/Python compatibility/wrapping
 */
struct InternalPortBuffers {
    void* streamHandler;
    void* tagHandler;
};

/**
 * @brief optional port annotation argument to describe the min/max number of samples required from this port before invoking the blocks work function.
 *
 * @tparam minSamples (>0) specifies the minimum number of samples the port/block requires for processing in one scheduler iteration
 * @tparam maxSamples specifies the maximum number of samples the port/block can process in one scheduler iteration
 * @tparam isConst specifies if the range is constant or can be modified during run-time.
 */
template<std::size_t minSamples = std::dynamic_extent, std::size_t maxSamples = std::dynamic_extent, bool isConst = false>
struct RequiredSamples {
    static_assert(minSamples > 0, "Port<T, ..., RequiredSamples::MIN_SAMPLES, ...>, ..> must be >= 0");
    static constexpr std::size_t kMinSamples = minSamples == std::dynamic_extent ? 1UZ : minSamples;
    static constexpr std::size_t kMaxSamples = maxSamples == std::dynamic_extent ? std::numeric_limits<std::size_t>::max() : maxSamples;
    static constexpr bool        kIsConst    = isConst;
};

template<typename T>
concept IsRequiredSamples = requires {
    T::kMinSamples;
    T::kMaxSamples;
    T::kIsConst;
} && std::is_base_of_v<RequiredSamples<T::kMinSamples, T::kMaxSamples, T::kIsConst>, T>;

template<typename T>
using is_required_samples = std::bool_constant<IsRequiredSamples<T>>;

static_assert(is_required_samples<RequiredSamples<1, 1024>>::value);
static_assert(!is_required_samples<int>::value);

/**
 * @brief optional port annotation argument informing the graph/scheduler that a given port does not require to be connected
 */
struct Optional {};

/**
 * @brief optional port annotation argument to define the buffer implementation to be used for streaming data
 *
 * @tparam BufferType user-extendable buffer implementation for the streaming data
 */
template<gr::BufferLike BufferType>
struct StreamBufferType {
    using type = BufferType;
};

/**
 * @brief optional port annotation argument to define the buffer implementation to be used for tag data
 *
 * @tparam BufferType user-extendable buffer implementation for the tag data
 */
template<gr::BufferLike BufferType>
struct TagBufferType {
    using type = BufferType;
};

template<typename T>
concept IsStreamBufferAttribute = requires { typename T::type; } && gr::BufferLike<typename T::type> && std::is_base_of_v<StreamBufferType<typename T::type>, T>;

template<typename T>
concept IsTagBufferAttribute = requires { typename T::type; } && gr::BufferLike<typename T::type> && std::is_base_of_v<TagBufferType<typename T::type>, T>;

template<typename T>
using is_stream_buffer_attribute = std::bool_constant<IsStreamBufferAttribute<T>>;

template<typename T>
using is_tag_buffer_attribute = std::bool_constant<IsTagBufferAttribute<T>>;

template<typename T>
struct DefaultStreamBuffer : StreamBufferType<gr::CircularBuffer<T>> {};

struct DefaultMessageBuffer : StreamBufferType<gr::CircularBuffer<Message, std::dynamic_extent, gr::ProducerType::Multi>> {};

struct DefaultTagBuffer : TagBufferType<gr::ChunkBuffer<Tag, ProducerType::Single>> {};
struct MultiProducerTagBuffer : TagBufferType<gr::ChunkBuffer<Tag, ProducerType::Multi>> {};

template<typename T>
inline constexpr std::size_t kDefaultSlotsPerPublish = 4096UZ;
template<>
inline constexpr std::size_t kDefaultSlotsPerPublish<Tag> = 1UZ;

template<gr::BufferLike TBuffer>
inline constexpr bool kIsMultiProducerBuffer = std::remove_cvref_t<decltype(std::declval<TBuffer&>().new_writer().template reserve<SpanReleasePolicy::ProcessNone>(1UZ))>::isMultiProducerStrategy();

template<gr::BufferLike TStreamBuffer>
using MatchingTagBuffer = std::conditional_t<kIsMultiProducerBuffer<TStreamBuffer>, MultiProducerTagBuffer, DefaultTagBuffer>;

/// 0 = per-type default; an edge still overrides the buffer sizes
struct PortConfig {
    std::int16_t priority              = 0;
    std::size_t  minSamples            = 0UZ;
    std::size_t  maxSamples            = 0UZ;
    std::size_t  streamBufferSize      = 0UZ;
    std::size_t  tagBufferSize         = 0UZ;
    std::size_t  streamSlotsPerPublish = 0UZ;
    std::size_t  tagSlotsPerPublish    = 0UZ;
};

static_assert(is_stream_buffer_attribute<DefaultStreamBuffer<int>>::value);
static_assert(is_stream_buffer_attribute<DefaultMessageBuffer>::value);
static_assert(!is_stream_buffer_attribute<DefaultTagBuffer>::value);
static_assert(!is_tag_buffer_attribute<DefaultStreamBuffer<int>>::value);
static_assert(is_tag_buffer_attribute<DefaultTagBuffer>::value);
static_assert(is_tag_buffer_attribute<MultiProducerTagBuffer>::value);

} // namespace gr

namespace gr {

/**
 * @brief Annotation for making a port asynchronous in a signal flow-graph block.
 *
 * In a standard block, the processing function is invoked based on the least common number of samples
 * available across all input and output ports. When a port is annotated with `Async`, it is excluded from this
 * least common number calculation.
 *
 * Applying `Async` as an optional template argument of the Port class essentially marks the port as "optional" for the
 * synchronization mechanism. The block's processing function will be invoked regardless of the number of samples
 * available at this specific port, relying solely on the state of other ports that are not marked as asynchronous.
 *
 * Use this annotation to create ports that do not constrain the block's ability to process data, making it
 * asynchronous relative to the other ports in the block.
 */
struct Async {};

enum class ConnectAction : std::uint8_t { alreadyWired, conflictingRings, refuseSecondSource, sourceJoinsDestination, destinationTakesSource };

struct EdgeWiringState {
    bool sourceConnected;
    bool destinationConnected;
    bool shareOneRing;
    bool ringAdmitsSeveralSources;
};

/// a single-producer ring admits one source, so a second is refused rather than silently replacing the first
[[nodiscard]] constexpr ConnectAction decideConnect(EdgeWiringState state) noexcept {
    if (state.sourceConnected && state.destinationConnected) {
        return state.shareOneRing ? ConnectAction::alreadyWired : ConnectAction::conflictingRings;
    }
    if (state.destinationConnected) {
        return state.ringAdmitsSeveralSources ? ConnectAction::sourceJoinsDestination : ConnectAction::refuseSecondSource;
    }
    return ConnectAction::destinationTakesSource;
}

/**
 * @brief Provides an interface for accessing input samples and their associated tags within the `processBulk` function.
 *
 * The `InputSpanLike` concept is used as the type for input parameters in the `processBulk` function:`work::Status processBulk(InputSpanLike auto& in, OutputSpan auto& out);`
 * **Features:**
 * - Access to Samples: Allows direct access to samples via array indexing (via conversion to `std::span`): `auto value = in[0];  // Access the first sample`
 * - Consuming Samples: Provides a `consume(nSamplesToConsume)` method to indicate how many samples to consume.
 *   - Default Behavior:
 *     - For `Synch` ports, all samples are published by default.
 *     - For `Async` ports, no samples are published by default.
 * - Access to Tags:
 *   - Using `tags()`: Returns a `range::view` of all input tags. Indices are relative to the first sample in the span and can be negative for unconsumed tags.
 *   - Using `tags(untilLocalIndex)`: Returns a `range::view` of input tags up to `untilLocalIndex` (exclusively). Indices are relative to the first sample in the span and can be negative for unconsumed tags.
 *   - Using `rawTags()`: Returns a `range::view` of non-owning `Tag` views over the raw ring slots, for forwarding/device consumers. Valid only within this span.
 * - Consuming Tags: By default, tags associated with samples up to and including the first sample are consumed. One can manually consume tags up to a specific sample index using `consumeTags(streamSampleIndex)`.
 */
template<typename T>
concept InputSpanLike = std::ranges::contiguous_range<T> && ConstSpanLike<T> && requires(T& span, std::size_t n) {
    { span.consume(0) };
    { span.isConnected } -> std::convertible_to<bool>;
    { span.isSync } -> std::convertible_to<bool>;
    { span.rawTags() } -> std::ranges::range;
    requires std::same_as<gr::Tag, std::ranges::range_value_t<decltype(span.rawTags())>>; // tags are non-owning, span-lifetime-coupled views
    { span.tags() } -> std::ranges::range;
    { span.tags(n) } -> std::ranges::range;
    { span.consumeTags(n) };
};

/**
 * @brief Provides an interface for writing output samples and publishing tags within the `processBulk` function.
 *
 * The `OutputSpan` concept is used as the type for output parameters in the `processBulk` function: `work::Status processBulk(InputSpanLike auto& in, OutputSpan auto& out);`
 * **Features:**
 * - Writing Output Samples: Allows writing to output samples via array indexing (via conversion to `std::span`): `out[0] = 4.2;  // Write a value to the first output sample`
 * - Publishing Samples: Provides a `publish(nSamplesToPublish)` method to indicate how many samples are to be published.
 *   - Default Behavior:
 *     - For `Synch` ports, all samples are published by default.
 *     - For `Async` ports, no samples are published by default.
 * - Publishing Tags: Use `publishTag(tagData, tagOffset)` to publish tags. `tagOffset` is relative to the first sample.
 */
template<typename T>
concept OutputSpanLike = std::ranges::contiguous_range<T> && std::ranges::output_range<T, std::remove_cvref_t<typename T::value_type>> && SpanLike<T> && requires(T& span, property_map& tagData, std::size_t tagOffset) {
    span.publish(0UZ);
    { span.isConnected } -> std::convertible_to<bool>;
    { span.isSync } -> std::convertible_to<bool>;
    requires WriterSpanLike<std::remove_cvref_t<decltype(span.tags)>>;
    { (*span.tags.begin()).index } -> std::convertible_to<std::size_t>; // tag-like storage or non-owning Tag slot
    { span.publishTag(tagData, tagOffset) } -> std::same_as<void>;
};

namespace detail {
enum PortOrCollectionKind { SinglePort, DynamicPortCollection, StaticPortCollection, TupleOfPorts };

// int KindExtraData -- tuple index for ports in tuples, array size for arrays of ports, unused otherwise
template<typename T, meta::fixed_string portName, PortType portType, PortDirection portDirection, PortOrCollectionKind Kind, std::size_t KindExtraData, std::size_t MemberIdx, typename... Attributes>
struct PortDescriptor {
    static_assert(not portName.empty());
    static_assert(MemberIdx != size_t(-1));

    // descriptor for a std::vector<Port> (or similar dynamically sized container)
    static constexpr bool kIsDynamicCollection = Kind == DynamicPortCollection;
    static constexpr bool kIsStaticCollection  = Kind == StaticPortCollection;

    static constexpr std::size_t kPortCount = Kind == DynamicPortCollection ? 0UZ : (Kind == StaticPortCollection ? KindExtraData : 1UZ); // 1: one port, N: a fixed array of N, 0: a list sized at run time

    // tuple-like
    static constexpr bool kPartOfTuple = Kind == TupleOfPorts;

    static constexpr PortDirection kDirection                 = portDirection;
    static constexpr PortType      kPortType                  = portType;
    static constexpr bool          kIsInput                   = portDirection == PortDirection::INPUT;
    static constexpr bool          kIsOutput                  = portDirection == PortDirection::OUTPUT;
    static constexpr bool          kIsArithmeticLikeValueType = gr::arithmetic_or_complex_like<T> || gr::UncertainValueLike<T>;
    static constexpr bool          kIsSynch                   = !std::disjunction_v<std::is_same<Async, Attributes>...>;
    static constexpr bool          kIsOptional                = std::disjunction_v<std::is_same<Optional, Attributes>...>;

    using Domain   = meta::typelist<Attributes...>::template find_or_default<is_port_domain, CPU>;
    using Required = meta::typelist<Attributes...>::template find_or_default<is_required_samples, RequiredSamples<std::dynamic_extent, std::dynamic_extent>>;

    // directly used as the return type of processOne (if there are multiple PortDescriptors a tuple of all value_types)
    using value_type =                                                            //
        std::conditional_t<kIsDynamicCollection, std::vector<T>,                  //
            std::conditional_t<kIsStaticCollection, std::array<T, KindExtraData>, //
                T>>;
    using inner_value_type = T;

    template<typename TBlock>
    requires std::same_as<std::remove_cvref_t<TBlock>, typename std::remove_cvref_t<TBlock>::derived_t>
    static constexpr decltype(auto) getPortObject(TBlock&& obj) {
        if constexpr (kPartOfTuple) {
            return std::get<KindExtraData>(refl::data_member<MemberIdx>(obj));
        } else {
            return refl::data_member<MemberIdx>(obj);
        }
    }

    using NameT = meta::constexpr_string<portName>;

    static constexpr NameT Name{};

    PortDescriptor()  = delete;
    ~PortDescriptor() = delete;
};

template<typename T>
concept PortDescription = requires {
    typename T::value_type;
    typename T::NameT;
    typename T::Required;
    { auto(T::kIsDynamicCollection) } -> std::same_as<bool>;
    { auto(T::kIsStaticCollection) } -> std::same_as<bool>;
    { auto(T::kPartOfTuple) } -> std::same_as<bool>;
    { auto(T::kIsInput) } -> std::same_as<bool>;
    { auto(T::kIsOutput) } -> std::same_as<bool>;
};
} // namespace detail

namespace detail {
template<typename T>
concept TagPredicate = requires(const T& t, const Tag& tag, std::size_t readPosition) {
    { t(tag, readPosition) } -> std::convertible_to<bool>;
};
inline constexpr TagPredicate auto defaultTagMatcher = [](const auto& tag, std::size_t readPosition) noexcept { return tag.index >= readPosition; };
inline constexpr auto              endsStream        = [](const auto& tag) noexcept {
    const auto     keys  = tag.map.keys();
    std::ptrdiff_t index = 0;
    for (auto it = keys.begin(); it != keys.end(); ++it, ++index) {
        const std::uint16_t id          = it.keyId();
        const bool          isStringKey = id == pmt::keys::kInlineKeyId || id == pmt::keys::kSpilledKeyId;
        if (id == pmt::keys::idOf<"gr:end_of_stream"> || (isStringKey && *it == std::string_view{gr::tag::kEndOfStream})) {
            return (*(tag.map.begin() + index)).second == true;
        }
    }
    return false;
};
inline constexpr TagPredicate auto defaultEOSTagMatcher = [](const auto& tag, std::size_t readPosition) noexcept { return tag.index >= readPosition && endsStream(tag); };
} // namespace detail

/**
 * @brief 'ports' are interfaces that allows data to flow between blocks in a graph, similar to RF connectors.
 * Each block can have zero or more input/output ports. When connecting ports, either a single-step or a two-step
 * connection method can be used. Ports belong to a computing domain, such as CPU, GPU, or FPGA, and transitions
 * between domains require explicit data conversion.
 * Each port consists of a synchronous performance-optimised streaming and asynchronous tag communication component:
 *                                                                                      ┌───────────────────────
 *         ───────────────────┐                                       ┌─────────────────┤  <node/block definition>
 *             output-port    │                                       │    input-port   │  ...
 *          stream-buffer<T>  │>───────┬─────────────────┬───────────>│                 │
 *          tag-buffer<Tag>   │      tag#0             tag#1          │                 │
 *                            │                                       │                 │
 *         ───────────────────┘                                       └─────────────────┤
 *
 * Tags contain the index ID of the sending/receiving stream sample <T> they are attached to. Block implementations
 * may choose to chunk the data based on the MIN_SAMPLES/MAX_SAMPLES criteria only, or in addition break-up the stream
 * so that there is only one tag per scheduler iteration. Multiple tags on the same sample shall be merged to one.
 *
 * @tparam T the data type of the port. It can be any copyable preferably cache-aligned (i.e. 64 byte-sized) type.
 * @tparam portType STREAM  or MESSAGE
 * @tparam portDirection either input or output
 * @tparam Attributes optional: default to 'DefaultStreamBuffer' and DefaultTagBuffer' based on 'gr::circular_buffer', and CPU domain
 */
template<typename T, PortType portType, PortDirection portDirection, typename... Attributes>
struct Port {
    template<meta::fixed_string newName, detail::PortOrCollectionKind Kind, std::size_t KindExtraData, size_t MemberIdx>
    using make_port_descriptor = detail::PortDescriptor<T, newName, portType, portDirection, Kind, KindExtraData, MemberIdx, Attributes...>;

    static_assert(portType != PortType::ANY, "ANY reserved for queries and not port type declarations");
    static_assert(portType == PortType::STREAM || std::is_same_v<T, gr::Message>, "If a port type is MESSAGE, the value type needs to be gr::Message");

    using value_type        = T;
    using AttributeTypeList = gr::meta::typelist<Attributes...>;
    using Domain            = AttributeTypeList::template find_or_default<is_port_domain, CPU>;
    using Required          = AttributeTypeList::template find_or_default<is_required_samples, RequiredSamples<std::dynamic_extent, std::dynamic_extent>>;
    using BufferType        = AttributeTypeList::template find_or_default<is_stream_buffer_attribute, DefaultStreamBuffer<T>>::type;
    using TagBufferType     = AttributeTypeList::template find_or_default<is_tag_buffer_attribute, MatchingTagBuffer<BufferType>>::type;

    static constexpr bool        kIsArithmeticLikeValueType = (gr::arithmetic_or_complex_like<T> || gr::UncertainValueLike<T>) && sizeof(T) <= 16UZ;
    static constexpr std::size_t kDefaultBufferSize         = 4096UZ; // TODO: limit initial max buffer size based on kIsArithmeticLikeValueType

    // constexpr members:
    static constexpr PortDirection kDirection = portDirection;
    static constexpr PortType      kPortType  = portType;
    static constexpr bool          kIsInput   = portDirection == PortDirection::INPUT;
    static constexpr bool          kIsOutput  = portDirection == PortDirection::OUTPUT;

    // dependent types
    using ReaderType        = decltype(std::declval<BufferType>().new_reader());
    using WriterType        = decltype(std::declval<BufferType>().new_writer());
    using IoType            = std::conditional_t<kIsInput, ReaderType, WriterType>;
    using TagReaderType     = decltype(std::declval<TagBufferType>().new_reader());
    using TagWriterType     = decltype(std::declval<TagBufferType>().new_writer());
    using TagIoType         = std::conditional_t<kIsInput, TagReaderType, TagWriterType>;
    using TagReaderSpanType = decltype(std::declval<TagReaderType>().get());
    using TagWriterSpanType = decltype(std::declval<TagWriterType>().reserve(0UZ));

    // public properties
    // kIsSynch:
    //   true  -> port participates in synchronous scheduling with other sync ports
    //   false -> port is asynchronous (does not gate scheduling)
    constexpr static bool kIsSynch                  = !std::disjunction_v<std::is_same<Async, Attributes>...>;
    constexpr static bool kIsOptional               = std::disjunction_v<std::is_same<Optional, Attributes>...>; // port may be left unconnected
    constexpr static bool kIsMultiProducer          = decltype(std::declval<WriterType>().template reserve<SpanReleasePolicy::ProcessNone>(1UZ))::isMultiProducerStrategy();
    constexpr static bool kIsMultiProducerTagBuffer = decltype(std::declval<TagWriterType>().template reserve<SpanReleasePolicy::ProcessNone>(1UZ))::isMultiProducerStrategy();
    static_assert(!kIsMultiProducer || kIsMultiProducerTagBuffer, "a multi-producer stream port also requires a multi-producer tag buffer");

    std::int16_t priority      = 0; // → dependents of a higher-prio port should be scheduled first (Q: make this by order of ports?)
    T            default_value = T{};

    //
    std::conditional_t<Required::kIsConst, const std::size_t, std::size_t> min_samples = Required::kMinSamples;
    std::conditional_t<Required::kIsConst, const std::size_t, std::size_t> max_samples = Required::kMaxSamples;

    // Port meta-information for increased type and physical-unit safety. Uses ISO 80000-1:2022 conventions.
    PortMetaInfo metaInfo{portType == PortType::MESSAGE ? std::string_view("gr::Message") : std::string_view(gr::meta::type_name<T>())}; // a message port reports "gr::Message", the wire name of its data type

    GR_MAKE_REFLECTABLE(Port, kDirection, kPortType, kIsInput, kIsOutput, kIsSynch, kIsOptional, priority, min_samples, max_samples, metaInfo);

    // the tags of ring `ring` before tag position `position` do not end the stream, so `samples_to_eos_tag` resumes there instead of rescanning a backlog
    struct {
        const void* ring     = nullptr;
        std::size_t position = 0UZ;
    } _endOfStreamScan;

    template<SpanReleasePolicy spanReleasePolicy>
    using ReaderSpanType = decltype(std::declval<ReaderType>().template get<spanReleasePolicy>());

    template<SpanReleasePolicy spanReleasePolicy, bool consumeOnlyFirstTag = false>
    struct InputSpan : public ReaderSpanType<spanReleasePolicy> {
        TagReaderSpanType _rawTags;
        std::size_t       streamIndex;
        bool              isConnected = true; // true if Port is connected
        bool              isSync      = true; // true if  Port is Sync

        InputSpan(std::size_t nSamples_, ReaderType& reader, TagReaderType& tagReader, bool connected, bool sync) //
            : ReaderSpanType<spanReleasePolicy>(reader.template get<spanReleasePolicy>(nSamples_)),               //
              _rawTags(getTagsInRange(nSamples_, tagReader, reader.position())),                                  //
              streamIndex{reader.position()}, isConnected(connected), isSync(sync) {}

        InputSpan(const InputSpan&)                = delete;
        InputSpan& operator=(const InputSpan&)     = delete;
        InputSpan(InputSpan&&) noexcept            = default;
        InputSpan& operator=(InputSpan&&) noexcept = default;

        ~InputSpan() {
            if (ReaderSpanType<spanReleasePolicy>::instanceCount() == 1UZ) { // has to be one, because the parent destructor which decrements it to zero is only called afterward
                if (_rawTags.isConsumeRequested()) {                         // the user has already manually consumed tags
                    return;
                }

                if (this->empty() //
                    || (ReaderSpanType<spanReleasePolicy>::isConsumeRequested() && ReaderSpanType<spanReleasePolicy>::nRequestedSamplesToConsume() == 0)) {
                    return;
                }

                if constexpr (consumeOnlyFirstTag) {
                    consumeTags(1UZ);
                } else {
                    if (ReaderSpanType<spanReleasePolicy>::isConsumeRequested()) {
                        consumeTags(ReaderSpanType<spanReleasePolicy>::nRequestedSamplesToConsume());
                    } else {
                        if (ReaderSpanType<spanReleasePolicy>::spanReleasePolicy() == SpanReleasePolicy::ProcessAll) {
                            consumeTags(ReaderSpanType<spanReleasePolicy>::size());
                        }
                    }
                }
            }
        }

        // non-owning Tag view projection of the raw tags: trivially-copyable, device-shippable views
        // aliasing the ring slot bytes. A tag's lifetime is coupled to its sample stream — valid only within this
        // reader span; materialise the .map to owning (via the ValueMap(view) ctor / assignFrom) only to outlive it.
        [[nodiscard]] auto rawTags() const {
            return std::views::transform(_rawTags, [](const auto& t) {
                if constexpr (requires { t.asView(); }) {
                    return t.asView(); // owning tag-like storage → non-owning Tag view
                } else {
                    return t; // already a Tag view (e.g. chunked tag buffer)
                }
            });
        }

        // explicit tag consume (the public consume relocated off the former rawTags member; consumes nTags tags).
        [[maybe_unused]] bool consumeRawTags(std::size_t nTags) { return _rawTags.consume(nTags); }

        // projected ValueMapViews alias ring bytes, valid only within this reader span; materialise via assignFrom to outlive it
        [[nodiscard]] auto tags() { return std::views::transform(_rawTags, ToPairRelIndexMapRef{streamIndex}); }

        [[nodiscard]] auto tags(std::size_t untilLocalIndex) {
            const std::size_t untilIndex = streamIndex + untilLocalIndex;
            // Note: Use lower_bound + subrange over take_while
            // take_while downgrades to input_range, but AdjacentDeduplicateView (and chunk_by) needs a forward_range.
            auto last        = std::ranges::lower_bound(_rawTags, untilIndex, std::ranges::less{}, &std::ranges::range_value_t<TagReaderSpanType>::index); // First element with index >= untilIndex
            auto prefixRange = std::ranges::subrange(std::ranges::begin(_rawTags), last);
            return prefixRange | std::views::transform(ToPairRelIndexMapRef{streamIndex});
        }

        void consumeTags(std::size_t untilLocalIndex) {
            std::size_t tagsToConsume = static_cast<std::size_t>(std::ranges::distance(_rawTags | std::views::take_while([untilLocalIndex, this](const auto& t) { return t.index < streamIndex + untilLocalIndex; })));
            std::ignore               = _rawTags.tryConsume(tagsToConsume);
        }

    private:
        [[nodiscard]] static constexpr std::ptrdiff_t relIndex(std::size_t abs, std::size_t base) noexcept { return abs >= base ? static_cast<std::ptrdiff_t>(abs - base) : -static_cast<std::ptrdiff_t>(base - abs); }

        auto getTagsInRange(std::size_t nSamples, TagReaderType& reader, std::size_t currentStreamOffset) {
            const auto tags = reader.get(reader.available());
            const auto it   = std::ranges::find_if_not(tags, [nSamples, currentStreamOffset](const auto& tag) { return tag.index < currentStreamOffset + nSamples; });
            const auto n    = static_cast<std::size_t>(std::distance(tags.begin(), it));
            return reader.get(n);
        }
    }; // end of InputSpan
    static_assert(ReaderSpanLike<InputSpan<gr::SpanReleasePolicy::ProcessAll, false>>);
    static_assert(InputSpanLike<InputSpan<gr::SpanReleasePolicy::ProcessAll, false>>);

    template<SpanReleasePolicy spanReleasePolicy>
    using WriterSpanType = decltype(std::declval<WriterType>().template reserve<spanReleasePolicy>(1UZ));

    template<SpanReleasePolicy spanReleasePolicy, WriterSpanReservePolicy spanReservePolicy>
    struct OutputSpan : public WriterSpanType<spanReleasePolicy> {
        TagWriterSpanType          tags;
        std::pmr::memory_resource* tagResource = nullptr; // tag-ring PMR backing each slot's wire blob
        std::size_t                streamIndex;
        std::size_t                tagsPublished{0UZ};
        bool                       isConnected = true; // true if Port is connected
        bool                       isSync      = true; // true if  Port is Sync

        constexpr OutputSpan(std::size_t nSamples, WriterType& streamWriter, TagWriterType& tagsWriter, bool connected, bool sync, std::size_t maxTagSlots) noexcept //
        requires(spanReservePolicy == WriterSpanReservePolicy::Reserve)
            : WriterSpanType<spanReleasePolicy>(streamWriter.template reserve<spanReleasePolicy>(nSamples)),                    //
              tags(tagsWriter.template reserve<SpanReleasePolicy::ProcessNone>(std::min(tagsWriter.available(), maxTagSlots))), //
              tagResource(tagsWriter.resource()),                                                                               //
              streamIndex{this->claimedPosition()}, isConnected(connected), isSync(sync) {}

        constexpr OutputSpan(std::size_t nSamples_, WriterType& streamWriter, TagWriterType& tagsWriter, bool connected, bool sync, std::size_t maxTagSlots) noexcept //
        requires(spanReservePolicy == WriterSpanReservePolicy::TryReserve)
            : WriterSpanType<spanReleasePolicy>(streamWriter.template tryReserve<spanReleasePolicy>(nSamples_)),                   //
              tags(tagsWriter.template tryReserve<SpanReleasePolicy::ProcessNone>(std::min(tagsWriter.available(), maxTagSlots))), //
              tagResource(tagsWriter.resource()),                                                                                  //
              streamIndex{this->claimedPosition()}, isConnected(connected), isSync(sync) {}

        OutputSpan(const OutputSpan&)                = delete;
        OutputSpan& operator=(const OutputSpan&)     = delete;
        OutputSpan(OutputSpan&&) noexcept            = default;
        OutputSpan& operator=(OutputSpan&&) noexcept = default;

        ~OutputSpan() {
            if (WriterSpanType<spanReleasePolicy>::instanceCount() == 1UZ) { // has to be one, because the parent destructor which decrements it to zero is only called afterward
                tags.publish(tagsPublished);
            }
        }

        constexpr void publishTag(const property_map_view& tagData, std::size_t tagOffset = 0UZ) noexcept {
            // Do not publish tags if port is not connected, as it can lead to a tag buffer overflow.
            if (!isConnected) {
                return;
            }

            if (tagsPublished >= tags.size()) {
                // best-effort drop (descriptor ring full); surfaced rate-limited so a lost gr:end_of_stream is not silent
                warnDroppedTag("descriptor ring full");
                return;
            }
            const auto index = streamIndex + tagOffset;

#ifndef NDEBUG
            if (tagsPublished > 0) {
                auto& lastTag = tags[tagsPublished - 1];
                if (lastTag.index > index) { // check the order of published Tags.index
                    gr::println(stderr, "Tag indices are not in the correct order, tagsPublished:{}, lastTag.index:{}, index:{}", tagsPublished, lastTag.index, index);
                    std::abort();
                }
            }
#endif
            if constexpr (requires { tags.storeBlob(tagsPublished, tagPayloadBlob(tagData), pmt::kBlobAlignment); }) {
                const std::span<const std::byte> blob   = tagPayloadBlob(tagData);
                const std::span<std::byte>       stored = tags.storeBlob(tagsPublished, blob, pmt::kBlobAlignment); // chunked tag buffer: serialise straight into a pool chunk
                if (stored.size() != blob.size()) {
                    warnDroppedTag("chunk pool cap");
                    return;
                }
                tags[tagsPublished++] = makeStoredTag(index, stored);
            } else {
                static_assert(gr::meta::always_false<T>, "non-owning Tag requires a blob-owning tag buffer providing storeBlob(...)");
            }
        }
    }; // end of PortOutputSpan
    static_assert(WriterSpanLike<OutputSpan<gr::SpanReleasePolicy::ProcessAll, WriterSpanReservePolicy::Reserve>>);
    static_assert(OutputSpanLike<OutputSpan<gr::SpanReleasePolicy::ProcessAll, WriterSpanReservePolicy::Reserve>>);

private:
    PortConfig _config{};
    IoType     _ioHandler    = newIoHandler();
    TagIoType  _tagIoHandler = newTagIoHandler();

    [[nodiscard]] constexpr std::size_t configuredStreamBufferSize() const noexcept { return _config.streamBufferSize != 0UZ ? _config.streamBufferSize : kDefaultBufferSize; }
    [[nodiscard]] constexpr std::size_t configuredTagBufferSize() const noexcept { return _config.tagBufferSize != 0UZ ? _config.tagBufferSize : kDefaultBufferSize; }

public:
    [[nodiscard]] constexpr std::size_t streamSlotsPerPublish() const noexcept {
        if (_config.streamSlotsPerPublish != 0UZ) {
            return _config.streamSlotsPerPublish;
        }
        return kIsMultiProducer ? 1UZ : std::numeric_limits<std::size_t>::max();
    }

    [[nodiscard]] constexpr std::size_t tagSlotsPerPublish() const noexcept {
        if (_config.tagSlotsPerPublish != 0UZ) {
            return _config.tagSlotsPerPublish;
        }
        if constexpr (kIsMultiProducerBuffer<TagBufferType>) {
            return kDefaultSlotsPerPublish<Tag>;
        } else {
            return std::numeric_limits<std::size_t>::max();
        }
    }

private:
    // default is 0 (allocation-free zero-capacity placeholder); the Graph/Block wiring path materialises a real buffer
    // via resizeBuffer() before connect, and the merge/Port-only path materialises lazily in writerHandlerInternal().
    [[nodiscard]] constexpr auto newIoHandler(std::size_t bufferSize = 0UZ) const noexcept {
        if constexpr (kIsInput) {
            return BufferType(bufferSize).new_reader();
        } else {
            return BufferType(bufferSize).new_writer();
        }
    }

    [[nodiscard]] constexpr auto newTagIoHandler(std::size_t bufferSize = 0UZ) const noexcept {
        if constexpr (kIsInput) {
            return TagBufferType(bufferSize).new_reader();
        } else {
            return TagBufferType(bufferSize).new_writer();
        }
    }

public:
    constexpr Port() noexcept = default;
    explicit constexpr Port(PortConfig config) noexcept //
        : priority(config.priority), min_samples(config.minSamples != 0UZ ? config.minSamples : Required::kMinSamples), max_samples(config.maxSamples != 0UZ ? config.maxSamples : Required::kMaxSamples), _config(config) {}
    constexpr Port(Port&& other) noexcept : priority{other.priority}, default_value(std::move(other.default_value)), min_samples(other.min_samples), max_samples(other.max_samples), metaInfo(std::move(other.metaInfo)), _endOfStreamScan(other._endOfStreamScan), _config(other._config), _ioHandler(std::move(other._ioHandler)), _tagIoHandler(std::move(other._tagIoHandler)) {}
    Port(const Port&)                                = delete;
    auto            operator=(const Port&)           = delete;
    constexpr Port& operator=(Port&& other) noexcept = delete;

    ~Port() = default;

    [[nodiscard]] constexpr bool initBuffer(std::size_t nSamples = 0) noexcept {
        if constexpr (kIsOutput) {
            // write one default value into output -- needed for cyclic graph initialisation
            return _ioHandler.try_publish([val = default_value](std::span<T>& out) { std::ranges::fill(out, val); }, nSamples);
        }
        return true;
    }

    // Binds the resource owning the real buffer; it must outlive this port — buffers (and the CircularBuffer read
    // cursor, which draws the live std::pmr default) free through it at teardown, per the standard PMR lifetime rule.
    // nullptr → the buffer's own default allocator. Idempotent: a non-empty buffer is left untouched.
    void materialiseDefaultBuffer(std::pmr::memory_resource* dataResource = nullptr, std::pmr::memory_resource* tagResource = nullptr) noexcept {
        if (_ioHandler.buffer().size() == 0UZ) {
            if (dataResource != nullptr) {
                if constexpr (kIsInput) {
                    _ioHandler = BufferType(configuredStreamBufferSize(), std::pmr::polymorphic_allocator<typename BufferType::value_type>(dataResource)).new_reader();
                } else {
                    _ioHandler = BufferType(configuredStreamBufferSize(), std::pmr::polymorphic_allocator<typename BufferType::value_type>(dataResource)).new_writer();
                }
            } else {
                _ioHandler = newIoHandler(configuredStreamBufferSize());
            }
        }
        if (_tagIoHandler.buffer().size() == 0UZ) {
            if (tagResource != nullptr) {
                if constexpr (kIsInput) {
                    _tagIoHandler = TagBufferType(configuredTagBufferSize(), std::pmr::polymorphic_allocator<typename TagBufferType::value_type>(tagResource)).new_reader();
                } else {
                    _tagIoHandler = TagBufferType(configuredTagBufferSize(), std::pmr::polymorphic_allocator<typename TagBufferType::value_type>(tagResource)).new_writer();
                }
            } else {
                _tagIoHandler = newTagIoHandler(configuredTagBufferSize());
            }
        }
    }

    [[nodiscard]] InternalPortBuffers writerHandlerInternal() noexcept
    requires(kIsOutput)
    {
        materialiseDefaultBuffer(); // single hook all connect paths funnel through; merge-API allocates only when wiring up
        return {static_cast<void*>(std::addressof(_ioHandler)), static_cast<void*>(std::addressof(_tagIoHandler))};
    }

    [[nodiscard]] bool updateReaderInternal(InternalPortBuffers buffer_writer_handler_other) noexcept
    requires(kIsInput)
    {
        if (buffer_writer_handler_other.streamHandler == nullptr) {
            return false;
        }
        if (buffer_writer_handler_other.tagHandler == nullptr) {
            return false;
        }

        // TODO: If we want to allow ports with different buffer types to be mixed
        //       this will fail. We need to add a check that two ports that
        //       connect to each other use the same buffer type
        //       (std::any could be a viable approach)
        auto typed_buffer_writer     = static_cast<WriterType*>(buffer_writer_handler_other.streamHandler);
        auto typed_tag_buffer_writer = static_cast<TagWriterType*>(buffer_writer_handler_other.tagHandler);
        setBuffer(typed_buffer_writer->buffer(), typed_tag_buffer_writer->buffer());
        return true;
    }

    [[nodiscard]] InternalPortBuffers readerHandlerInternal() noexcept
    requires(kIsInput)
    {
        materialiseDefaultBuffer();
        return {static_cast<void*>(std::addressof(_ioHandler)), static_cast<void*>(std::addressof(_tagIoHandler))};
    }

    [[nodiscard]] bool updateWriterInternal(InternalPortBuffers buffer_reader_handler_other) noexcept
    requires(kIsOutput)
    {
        if (buffer_reader_handler_other.streamHandler == nullptr || buffer_reader_handler_other.tagHandler == nullptr) {
            return false;
        }
        auto typed_buffer_reader     = static_cast<ReaderType*>(buffer_reader_handler_other.streamHandler);
        auto typed_tag_buffer_reader = static_cast<TagReaderType*>(buffer_reader_handler_other.tagHandler);
        setBuffer(typed_buffer_reader->buffer(), typed_tag_buffer_reader->buffer());
        return true;
    }

    [[nodiscard]] const void* bufferIdentity() const noexcept { return _ioHandler.bufferIdentity(); }

    /** `ownWriters`: the reading block's own outputs that write into this input's ring; they cannot keep it open */
    [[nodiscard]] bool pollEndOfStream(std::size_t ownWriters = 0UZ) noexcept
    requires(kIsInput)
    {
        if constexpr (!kIsMultiProducer) {
            return isConnected() && samples_to_eos_tag(*this).transform([this](std::size_t n) { return n < min_samples; }).value_or(false);
        } else { // a never-connected input still holds the zero-capacity placeholder, so it has no ring to have finished
            return bufferSize() != 0UZ && _ioHandler.nWriters() <= ownWriters && _ioHandler.available() == 0UZ;
        }
    }

    [[nodiscard]] constexpr bool isConnected() const noexcept {
        if constexpr (kIsInput) {
            return _ioHandler.nWriters() > 0;
        } else {
            return _ioHandler.nReaders() > 0;
        }
    }

    [[nodiscard]] constexpr static PortType type() noexcept { return portType; }

    [[nodiscard]] constexpr static PortDirection direction() noexcept { return portDirection; }

    [[nodiscard]] constexpr static std::string_view domain() noexcept { return std::string_view(Domain::Name); }

    [[nodiscard]] constexpr static bool isSynchronous() noexcept { return kIsSynch; }

    [[nodiscard]] constexpr static bool isOptional() noexcept { return kIsOptional; }

    [[nodiscard]] constexpr std::size_t nReaders() const noexcept {
        if constexpr (kIsInput) {
            return -1UZ;
        } else {
            return _ioHandler.nReaders();
        }
    }

    [[nodiscard]] constexpr std::size_t nWriters() const noexcept {
        if constexpr (kIsInput) {
            return _ioHandler.nWriters();
        } else {
            return -1UZ;
        }
    }

    [[nodiscard]] constexpr std::size_t bufferSize() const noexcept { return _ioHandler.bufferCapacity(); }

    /// empty unless `T` is a scalar that `pmt::Value` holds: a number, a complex number or a bool
    [[nodiscard]] pmt::Value defaultValue() const noexcept {
        if constexpr (pmt::detail::ValueScalarType<T>) {
            return pmt::Value(default_value);
        } else {
            return {};
        }
    }

    /// false unless `newDefault` holds a `T`
    [[nodiscard]] bool setDefaultValue(const pmt::Value& newDefault) {
        if constexpr (pmt::detail::ValueScalarType<T>) {
            if (const T* typed = newDefault.get_if<T>(); typed != nullptr) {
                default_value = *typed;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] constexpr std::size_t available() const noexcept {
        if constexpr (kIsInput) {
            return streamReader().available();
        } else {
            return streamWriter().available();
        }
    }

    [[nodiscard]] constexpr std::size_t min_buffer_size() const noexcept {
        if constexpr (Required::kIsConst) {
            return Required::kMinSamples;
        } else {
            return min_samples;
        }
    }

    [[nodiscard]] constexpr std::size_t max_buffer_size() const noexcept {
        if constexpr (Required::kIsConst) {
            return Required::kMaxSamples;
        } else {
            return max_samples;
        }
    }

    [[nodiscard]] std::expected<void, Error> resizeBuffer(std::size_t min_size, std::pmr::memory_resource* dataResource = nullptr, std::pmr::memory_resource* tagResource = nullptr) {
        if constexpr (kIsInput) {
            return {};
        } else {
            auto materialise = [&] {
                // a scheduler (re)start reconnects every edge: an unchanged ring is kept, so its double-mapped pages are not mapped and faulted again
                const bool keepsRing = [&] {
                    if constexpr (requires(const BufferType& ring) { ring.sameAsNew(min_size, dataResource); }) {
                        return _ioHandler.buffer().sameAsNew(min_size, dataResource);
                    }
                    return false;
                }();
                if (!keepsRing) {
                    if (dataResource) {
                        _ioHandler = BufferType(min_size, std::pmr::polymorphic_allocator<typename BufferType::value_type>(dataResource)).new_writer();
                    } else {
                        _ioHandler = BufferType(min_size).new_writer();
                    }
                }
                // tag ring decoupled from the (large) stream buffer: it holds only in-flight (unconsumed) tags,
                // not a slot per sample. Capping it keeps the alloc-free (Shallow-housekeeping) steady state's
                // memory bounded — a slot-per-sample tag ring would cost ring_size * tag_size on every tag-bearing edge.
                const std::size_t tagSize = std::min(min_size, kDefaultBufferSize);
                if (tagResource) {
                    _tagIoHandler = TagBufferType(tagSize, std::pmr::polymorphic_allocator<typename TagBufferType::value_type>(tagResource)).new_writer();
                } else {
                    _tagIoHandler = TagBufferType(tagSize).new_writer();
                }
            };
#if __cpp_exceptions
            try {
                materialise();
            } catch (const std::exception& e) {
                return std::unexpected(Error(gr::format("failed to resize buffer to {}: {}", min_size, e.what())));
            } catch (...) {
                return std::unexpected(Error(gr::format("failed to resize buffer to {}", min_size)));
            }
#else
            materialise(); // -fno-exceptions: arena allocation faults hard rather than recovering
#endif
        }
        return {};
    }

    [[nodiscard]] auto buffer() {
        struct port_buffers {
            BufferType    streamBuffer;
            TagBufferType tagBuffer;
        };

        return port_buffers{_ioHandler.buffer(), TagBufferType(_tagIoHandler.buffer())};
    }

    void setBuffer(gr::BufferLike auto streamBuffer, gr::BufferLike auto tagBuffer) noexcept {
        _endOfStreamScan = {}; // a new ring may reuse a freed one's address
        if constexpr (kIsInput) {
            _ioHandler    = streamBuffer.new_reader();
            _tagIoHandler = tagBuffer.new_reader();
        } else {
            _ioHandler    = streamBuffer.new_writer();
            _tagIoHandler = tagBuffer.new_writer();
        }
    }

    [[nodiscard]] constexpr const ReaderType& streamReader() const noexcept {
        static_assert(!kIsOutput, "streamReader() not applicable for outputs (yet)");
        return _ioHandler;
    }

    [[nodiscard]] constexpr ReaderType& streamReader() noexcept {
        static_assert(!kIsOutput, "streamReader() not applicable for outputs (yet)");
        return _ioHandler;
    }

    [[nodiscard]] constexpr const WriterType& streamWriter() const noexcept {
        static_assert(!kIsInput, "streamWriter() not applicable for inputs (yet)");
        return _ioHandler;
    }

    [[nodiscard]] constexpr WriterType& streamWriter() noexcept {
        static_assert(!kIsInput, "streamWriter() not applicable for inputs (yet)");
        return _ioHandler;
    }

    [[nodiscard]] constexpr const TagReaderType& tagReader() const noexcept {
        static_assert(!kIsOutput, "tagReader() not applicable for outputs (yet)");
        return _tagIoHandler;
    }

    [[nodiscard]] constexpr TagReaderType& tagReader() noexcept {
        static_assert(!kIsOutput, "tagReader() not applicable for outputs (yet)");
        return _tagIoHandler;
    }

    [[nodiscard]] constexpr const TagWriterType& tagWriter() const noexcept {
        static_assert(!kIsInput, "tagWriter() not applicable for inputs (yet)");
        return _tagIoHandler;
    }

    [[nodiscard]] constexpr TagWriterType& tagWriter() noexcept {
        static_assert(!kIsInput, "tagWriter() not applicable for inputs (yet)");
        return _tagIoHandler;
    }

    [[nodiscard]] constexpr std::pmr::memory_resource* tagResource() const noexcept {
        static_assert(!kIsInput, "tagResource() not applicable for inputs (yet)");
        return _tagIoHandler.resource();
    }

    [[nodiscard]] constexpr std::pmr::memory_resource* dataResource() const noexcept {
        static_assert(!kIsInput, "dataResource() not applicable for inputs (yet)");
        return _ioHandler.resource();
    }

    [[nodiscard]] property_map makeTagMap() const noexcept {
        static_assert(!kIsInput, "makeTagMap() not applicable for inputs (yet)");
        return property_map(tagResource());
    }

    /** an output may stop without readers until one joins, and again once one left as finished (`disconnectAsFinished`) */
    [[nodiscard]] bool mayStopWithoutReaders() const noexcept
    requires(kIsOutput)
    {
        return _ioHandler.mayStopWithoutReaders();
    }

    [[nodiscard]] std::expected<void, Error> disconnectAsFinished()
    requires(kIsInput)
    {
        _ioHandler.markFinished();
        return disconnect();
    }

    [[nodiscard]] std::expected<void, Error> disconnect() {
        const bool wasConnected = isConnected();
        _ioHandler              = newIoHandler();
        _tagIoHandler           = newTagIoHandler();
        _endOfStreamScan        = {};
        return wasConnected ? std::expected<void, Error>{} : std::unexpected(Error("port not connected"));
    }

    template<typename Other>
    [[nodiscard]] std::expected<void, Error> connect(Other&& other) {
        static_assert(kIsOutput && std::remove_cvref_t<Other>::kIsInput);
        static_assert(std::is_same_v<value_type, typename std::remove_cvref_t<Other>::value_type>);
        switch (decideConnect({isConnected(), other.isConnected(), bufferIdentity() == other.bufferIdentity(), kIsMultiProducer})) {
        case ConnectAction::alreadyWired: return {};
        case ConnectAction::conflictingRings: return std::unexpected(Error("both ports already carry an edge, and two rings cannot be merged"));
        case ConnectAction::refuseSecondSource: return std::unexpected(Error("the destination input already has a source and its ring admits only one"));
        case ConnectAction::sourceJoinsDestination: return updateWriterInternal(std::forward<Other>(other).readerHandlerInternal()) ? std::expected<void, Error>{} : std::unexpected(Error("failed to join the destination's ring"));
        case ConnectAction::destinationTakesSource: auto src_buffer = writerHandlerInternal(); return std::forward<Other>(other).updateReaderInternal(src_buffer) ? std::expected<void, Error>{} : std::unexpected(Error("failed to connect ports"));
        }
        std::unreachable();
    }

    template<SpanReleasePolicy spanReleasePolicy, bool consumeOnlyFirstTag = false>
    InputSpan<spanReleasePolicy, consumeOnlyFirstTag> get(std::size_t nSamples)
    requires(kIsInput)
    {
        return InputSpan<spanReleasePolicy, consumeOnlyFirstTag>(nSamples, streamReader(), tagReader(), this->isConnected(), this->isSynchronous());
    }

    template<SpanReleasePolicy spanReleasePolicy>
    auto reserve(std::size_t nSamples)
    requires(kIsOutput)
    {
        return OutputSpan<spanReleasePolicy, WriterSpanReservePolicy::Reserve>(nSamples, streamWriter(), tagWriter(), this->isConnected(), this->isSynchronous(), tagSlotsPerPublish());
    }

    template<SpanReleasePolicy spanReleasePolicy>
    auto tryReserve(std::size_t nSamples)
    requires(kIsOutput)
    {
        return OutputSpan<spanReleasePolicy, WriterSpanReservePolicy::TryReserve>(nSamples, streamWriter(), tagWriter(), this->isConnected(), this->isSynchronous(), tagSlotsPerPublish());
    }

    /// the offset is taken from the publish cursor, which only names the next sample this writer will produce while
    /// it is the ring's sole producer -- on a shared ring a tag belongs to a claim, so publish it through a span
    constexpr void publishTag(const property_map_view& tagData, std::size_t tagOffset = 0UZ) noexcept
    requires(kIsOutput && !kIsMultiProducer)
    {
        if (isConnected()) {
            WriterSpanLike auto outTags = tagWriter().tryReserve(1UZ);
            if (outTags.size() > 0UZ) {
                const std::size_t index = streamWriter().position() + tagOffset;
                if constexpr (requires { outTags.storeBlob(0UZ, tagPayloadBlob(tagData), pmt::kBlobAlignment); }) {
                    const std::span<const std::byte> blob   = tagPayloadBlob(tagData);
                    const std::span<std::byte>       stored = outTags.storeBlob(0UZ, blob, pmt::kBlobAlignment);
                    if (stored.size() != blob.size()) {
                        warnDroppedTag("chunk pool cap");
                        return;
                    }
                    outTags[0UZ] = makeStoredTag(index, stored);
                } else {
                    static_assert(gr::meta::always_false<T>, "non-owning Tag requires a blob-owning tag buffer providing storeBlob(...)");
                }
                outTags.publish(1UZ);
            } else {
                warnDroppedTag("descriptor ring full");
            }
        }
    }

private:
    friend class DynamicPort;
};

template<typename T, typename... Attributes>
using PortIn = Port<T, PortType::STREAM, PortDirection::INPUT, Attributes...>;
template<typename T, typename... Attributes>
using PortOut = Port<T, PortType::STREAM, PortDirection::OUTPUT, Attributes...>;

namespace port {
inline constexpr std::size_t kMaxPorts = 64UZ; // per port list, as a client or a connection may size it; a block may size its own lists beyond
}

/// grows or shrinks a port list, new ports configured by `config`; its ports keep their connections, samples and tags in flight when the list moves,
/// and a request that would drop a connected port is refused, leaving the list as it was
template<typename TPort>
[[nodiscard]] std::expected<void, Error> resizePorts(std::vector<TPort>& ports, std::size_t n, PortConfig config = {}) {
    const auto dropped   = ports | std::views::drop(n);
    const auto connected = std::ranges::find_if(dropped, [](const TPort& port) { return port.isConnected(); });
    if (connected != dropped.end()) {
        const std::size_t index = n + static_cast<std::size_t>(std::ranges::distance(dropped.begin(), connected));
        return std::unexpected(Error(std::format("port {}#{} is connected: remove its edge before the list shrinks to {} ports", connected->metaInfo.name, index, n)));
    }
    while (ports.size() > n) { // not erase(): a port moves, but cannot be assigned
        ports.pop_back();
    }
    ports.reserve(n);
    while (ports.size() < n) {
        ports.emplace_back(config);
    }
    return {};
}

/// sizes two port lists that hold one port each per channel alike, to the one `newSettings` names; a request that names both with different sizes is refused
template<typename TPortA, typename TPortB>
[[nodiscard]] std::expected<void, Error> resizePairedPorts(std::vector<TPortA>& a, std::string_view aName, std::vector<TPortB>& b, std::string_view bName, const property_map& newSettings) {
    const bool aChanged = newSettings.contains(aName);
    const bool bChanged = newSettings.contains(bName);
    if (aChanged && bChanged && a.size() != b.size()) {
        return std::unexpected(Error(std::format("{} ({}) and {} ({}) hold one port each per channel", aName, a.size(), bName, b.size())));
    }
    if (aChanged) {
        return resizePorts(b, a.size());
    }
    return bChanged ? resizePorts(a, b.size()) : std::expected<void, Error>{};
}

using MsgPortIn  = Port<Message, PortType::MESSAGE, PortDirection::INPUT, DefaultMessageBuffer>;
using MsgPortOut = Port<Message, PortType::MESSAGE, PortDirection::OUTPUT, DefaultMessageBuffer>;

struct BuiltinTag {};
using MsgPortInBuiltin  = Port<Message, PortType::MESSAGE, PortDirection::INPUT, DefaultMessageBuffer, BuiltinTag>;
using MsgPortOutBuiltin = Port<Message, PortType::MESSAGE, PortDirection::OUTPUT, DefaultMessageBuffer, BuiltinTag>;

struct FromChildrenTag {};
using MsgPortInFromChildren = Port<Message, PortType::MESSAGE, PortDirection::INPUT, DefaultMessageBuffer, FromChildrenTag>;

struct ForChildrenTag {};
using MsgPortOutForChildren = Port<Message, PortType::MESSAGE, PortDirection::OUTPUT, DefaultMessageBuffer, ForChildrenTag>;

struct EventBuffer : StreamBufferType<gr::ChunkBuffer<property_map_view, ProducerType::Multi>> {};
using EventPortIn  = Port<property_map_view, PortType::STREAM, PortDirection::INPUT, Async, Optional, EventBuffer>;
using EventPortOut = Port<property_map_view, PortType::STREAM, PortDirection::OUTPUT, Async, EventBuffer>;

/** tensor ports: each item is a `TensorView<T>` whose elements live in the buffer's chunk pool until every reader has released them; a view is valid only within the span that delivered it -- a block keeping the data copies it. Writer: `gr::emit()`. */
template<typename T>
struct TensorBuffer : StreamBufferType<gr::ChunkBuffer<TensorView<T>, ProducerType::Single>> {};
template<typename T, typename... Attributes>
using TensorPortIn = Port<TensorView<T>, PortType::STREAM, PortDirection::INPUT, TensorBuffer<T>, Attributes...>;
template<typename T, typename... Attributes>
using TensorPortOut = Port<TensorView<T>, PortType::STREAM, PortDirection::OUTPUT, TensorBuffer<T>, Attributes...>;

static_assert(PortLike<PortIn<float>>);
static_assert(PortLike<decltype(PortIn<float>())>);
static_assert(PortLike<PortOut<float>>);
static_assert(PortLike<MsgPortIn>);
static_assert(PortLike<MsgPortOut>);

static_assert(std::is_same_v<MsgPortIn::BufferType, gr::CircularBuffer<Message, std::dynamic_extent, gr::ProducerType::Multi>>);

/** why `gr::emit` refused an item; trivially copyable, so a kernel body can test and return it, and `gr::meta::enumName` names it */
enum class EmitError : std::uint8_t { notConnected, full, beyondReservation, tooLarge };

namespace detail {
template<typename TBlock>
neverinline void stopOnError(TBlock& block, std::size_t index, EmitError error) noexcept {
    block.emitErrorMessage("processBulk()", gr::format("output item {} refused: {}", index, gr::meta::enumName(error).value_or("refused")));
    block.requestStop();
}
} // namespace detail

template<typename TSpan>
concept EventSpanLike = std::same_as<typename TSpan::value_type, property_map_view> && requires(TSpan& span, std::span<const std::byte> blob) {
    { span.size() } -> std::convertible_to<std::size_t>;
    { span.storeBlob(0UZ, blob, pmt::kBlobAlignment) } -> std::same_as<std::span<std::byte>>;
};

template<typename TSpan>
concept TensorSpanLike = requires { typename TSpan::value_type::value_type; } && std::same_as<typename TSpan::value_type, TensorView<typename TSpan::value_type::value_type>> && requires(TSpan& span) {
    { span.size() } -> std::convertible_to<std::size_t>;
    { span.reserveBlob(0UZ, 0UZ, 1UZ) } -> std::same_as<std::span<std::byte>>;
};

template<typename TPort>
concept EventPortLike = std::same_as<typename std::remove_cvref_t<TPort>::value_type, property_map_view>;

/** an empty event of up to `nKeys` keys over caller-provided storage, which a kernel body can fill as well as the host */
[[nodiscard]] constexpr property_map_view formatEvent(std::span<std::byte> blob, std::uint32_t nKeys) noexcept { return property_map_view::formatAt(blob, static_cast<std::uint32_t>(blob.size() - pmt::blobBytesForKeys(nKeys, 0U)), pmt::entryCapacityForKeys(nKeys)); }

/** puts an event into slot `index` of an event port's `outSpan`, its payload into the span's own slot; a slot beyond the reservation would corrupt the ring, so it is refused; allocation-free, so a kernel body can call it */
template<EventSpanLike TOutSpan>
[[nodiscard]] constexpr std::expected<void, EmitError> emit(TOutSpan& outSpan, std::size_t index, const property_map_view& event) noexcept {
    if (index >= outSpan.size()) [[unlikely]] {
        return std::unexpected(EmitError::beyondReservation);
    }
    const std::span<const std::byte> image  = event.blob();
    const std::span<std::byte>       stored = outSpan.storeBlob(index, image, pmt::kBlobAlignment);
    if (stored.size() != image.size()) [[unlikely]] {
        return std::unexpected(EmitError::tooLarge);
    }
    outSpan[index] = pmt::ValueMapView::viewOf(stored);
    return {};
}

/** builds an event of up to `nKeys` keys in place, `build(event)` filling it (false: a field did not fit), and puts it into slot `index`; allocation-free like the above */
template<EventSpanLike TOutSpan, typename TBuild>
requires std::predicate<TBuild&&, property_map_view&>
[[nodiscard]] constexpr std::expected<void, EmitError> emit(TOutSpan& outSpan, std::size_t index, std::uint32_t nKeys, TBuild&& build) noexcept {
    alignas(pmt::kBlobAlignment) std::array<std::byte, kDeviceEventSlotBytes> blob{};
    property_map_view                                                         event = formatEvent(blob, nKeys);
    if (!build(event)) {
        return std::unexpected(EmitError::tooLarge);
    }
    return emit(outSpan, index, event);
}

/** puts one event on a multi-producer event port, from any thread; never blocks: a full or unconnected port refuses the event, and the caller decides whether to count it */
[[nodiscard]] std::expected<void, EmitError> emit(EventPortLike auto& port, const property_map_view& event) noexcept {
    using TPort = std::remove_cvref_t<decltype(port)>;
    static_assert(TPort::kIsOutput && TPort::kIsMultiProducer, "emit() requires a multi-producer event output port");
    if (!port.isConnected()) {
        return std::unexpected(EmitError::notConnected);
    }
    BufferWriterLike auto writer = port.streamWriter().buffer().new_writer(); // one writer per call: the port's own writer belongs to the block's thread
    auto                  span   = writer.template tryReserve<SpanReleasePolicy::ProcessNone>(1UZ);
    if (span.size() == 0UZ) {
        return std::unexpected(EmitError::full);
    }
    return emit(span, 0UZ, event).transform([&span] { span.publish(1UZ); });
}

/** puts a tensor of `extents` into slot `index` of a tensor port's `outSpan` and returns its elements, uninitialised, aligned for their type, valid until the span is published */
template<TensorSpanLike TOutSpan>
[[nodiscard]] auto emit(TOutSpan& outSpan, std::size_t index, std::span<const std::size_t> extents) noexcept -> std::expected<std::span<typename TOutSpan::value_type::value_type>, EmitError> {
    using T = typename TOutSpan::value_type::value_type;
    if (index >= outSpan.size()) [[unlikely]] {
        return std::unexpected(EmitError::beyondReservation);
    }
    const std::size_t          nElements = std::ranges::fold_left(extents, 1UZ, std::multiplies{});
    const std::span<std::byte> stored    = outSpan.reserveBlob(index, nElements * sizeof(T), alignof(T));
    if (stored.size() != nElements * sizeof(T)) [[unlikely]] {
        return std::unexpected(EmitError::tooLarge);
    }
    T* const elements = reinterpret_cast<T*>(stored.data());
    std::construct_at(&outSpan[index], elements, extents);
    return std::span<T>(elements, nElements);
}

/** the above for a block's `processBulk`: on a refusal the block reports it and is asked to stop, and none is returned */
template<typename TBlock, TensorSpanLike TOutSpan>
[[nodiscard]] auto emit(TBlock& block, TOutSpan& outSpan, std::size_t index, std::span<const std::size_t> extents) noexcept -> std::optional<std::span<typename TOutSpan::value_type::value_type>> {
    auto elements = emit(outSpan, index, extents);
    if (!elements) [[unlikely]] {
        detail::stopOnError(block, index, elements.error());
        return std::nullopt;
    }
    return *elements;
}

static_assert(PortLike<EventPortIn>);
static_assert(PortLike<EventPortOut>);
static_assert(std::is_trivially_copyable_v<property_map_view>, "an event descriptor crosses to a device by value");
static_assert(std::is_same_v<EventPortIn::BufferType, gr::ChunkBuffer<property_map_view, gr::ProducerType::Multi>>);
static_assert(std::is_same_v<EventPortIn::BufferType, EventPortOut::BufferType>);
static_assert(!EventPortIn::kIsSynch && !EventPortOut::kIsSynch);
static_assert(EventPortIn::kIsOptional);
static_assert(EventPortIn::kPortType == PortType::STREAM);
static_assert(EventPortIn::kIsMultiProducer && EventPortOut::kIsMultiProducer);
static_assert(!PortIn<float>::kIsMultiProducer, "an ordinary stream input takes exactly one source");
static_assert(MsgPortIn::kIsMultiProducer);

static_assert(PortIn<float, RequiredSamples<1, 2>>::Required::kMinSamples == 1);
static_assert(PortIn<float, RequiredSamples<1, 2>>::Required::kMaxSamples == 2);
static_assert(std::same_as<PortIn<float, RequiredSamples<1, 2>>::Domain, CPU>);
static_assert(std::same_as<PortIn<float, RequiredSamples<1, 2>, GPU>::Domain, GPU>);

static_assert(PortIn<float>::kPortType == PortType::STREAM);
static_assert(PortIn<Message>::kPortType == PortType::STREAM);
static_assert(MsgPortIn::kPortType == PortType::MESSAGE);

static_assert(std::is_default_constructible_v<PortIn<float>>);
static_assert(std::is_default_constructible_v<PortOut<float>>);

/**
 *  Runtime capable wrapper to be used within a block. It's primary purpose is to allow the runtime
 *  initialisation/connections between blocks that are not in the same compilation unit.
 *  Ownership is defined by if the strongly-typed port P is either passed
 *  a) as an lvalue (i.e. P& -> keep reference), or
 *  b) as an rvalue (P&& -> being moved into dyn_port).
 *
 *  N.B. the intended use is within the node/block interface where there is -- once initialised --
 *  always a strong-reference between the strongly-typed port and it's dyn_port wrapper. I.e no ports
 *  are added or removed after the initialisation and the port life-time is coupled to that of it's
 *  parent block/node.
 */
struct Graph;

class DynamicPort {
public:
    std::int16_t priority; // → dependents of a higher-prio port should be scheduled first (Q: make this by order of ports?)
    std::size_t  min_samples;
    std::size_t  max_samples;
    PortMetaInfo metaInfo;

private:
    struct model { // intentionally class-private definition to limit interface exposure and enhance composition
        virtual ~model() = default;

        [[nodiscard]] virtual DynamicPort weakRef() const noexcept = 0;

        [[nodiscard]] virtual std::intptr_t    internalId() const noexcept                     = 0;
        [[nodiscard]] virtual pmt::Value       defaultValue() const noexcept                   = 0;
        [[nodiscard]] virtual bool             setDefaultValue(const pmt::Value& val) noexcept = 0;
        [[nodiscard]] virtual std::string_view domain() const noexcept                         = 0;
        [[nodiscard]] virtual bool             isSynchronous() noexcept                        = 0;
        [[nodiscard]] virtual bool             isOptional() noexcept                           = 0;

        [[nodiscard]] virtual std::expected<void, Error> resizeBuffer(std::size_t min_size, std::pmr::memory_resource* dataResource = nullptr, std::pmr::memory_resource* tagResource = nullptr) = 0;
        [[nodiscard]] virtual bool                       isConnected() const noexcept                                                                                                            = 0;
        [[nodiscard]] virtual std::expected<void, Error> disconnect()                                                                                                                            = 0;
        [[nodiscard]] virtual std::expected<void, Error> connect(DynamicPort& dst_port)                                                                                                          = 0;

        // internal runtime polymorphism access
        [[nodiscard]] virtual bool updateReaderInternal(InternalPortBuffers buffer_other) noexcept = 0;

        [[nodiscard]] virtual std::size_t nReaders() const   = 0;
        [[nodiscard]] virtual std::size_t nWriters() const   = 0;
        [[nodiscard]] virtual std::size_t bufferSize() const = 0;

        [[nodiscard]] virtual std::string typeName() const = 0;

        [[nodiscard]] virtual port::BitMask portMaskInfo() const noexcept              = 0;
        [[nodiscard]] virtual bool          isValueTypeArithmeticLike() const noexcept = 0;

        // appended to keep vtable indices of pre-existing pure virtuals stable (Port.hpp is included
        // by shared libraries, e.g. libgnuradio-blocklib-core)
        virtual void materialiseDefaultBuffer(std::pmr::memory_resource* dataResource, std::pmr::memory_resource* tagResource) noexcept = 0;

        [[nodiscard]] virtual InternalPortBuffers readerHandlerInternal() noexcept                                = 0;
        [[nodiscard]] virtual bool                updateWriterInternal(InternalPortBuffers buffer_other) noexcept = 0;
        [[nodiscard]] virtual const void*         bufferIdentity() const noexcept                                 = 0;
        [[nodiscard]] virtual bool                admitsSeveralSources() const noexcept                           = 0;
        [[nodiscard]] virtual bool                hasTriviallyCopyableSamples() const noexcept                    = 0;
    };

    std::unique_ptr<model> _accessor;

    template<PortLike T, bool owning>
    class PortWrapper final : public model {
        using TPortType = std::decay_t<T>;
        std::conditional_t<owning, TPortType, TPortType&> _value;

        [[nodiscard]] InternalPortBuffers writerHandlerInternal() noexcept { return _value.writerHandlerInternal(); };

        [[nodiscard]] bool updateReaderInternal(InternalPortBuffers buffer_other) noexcept override {
            if constexpr (T::kIsInput) {
                return _value.updateReaderInternal(buffer_other);
            } else {
                assert(false && "This works only on input ports");
                return false;
            }
        }

        [[nodiscard]] InternalPortBuffers readerHandlerInternal() noexcept override {
            if constexpr (T::kIsInput) {
                return _value.readerHandlerInternal();
            } else {
                assert(false && "This works only on input ports");
                return {nullptr, nullptr};
            }
        }

        [[nodiscard]] bool updateWriterInternal(InternalPortBuffers buffer_other) noexcept override {
            if constexpr (T::kIsOutput) {
                return _value.updateWriterInternal(buffer_other);
            } else {
                assert(false && "This works only on output ports");
                return false;
            }
        }

        [[nodiscard]] const void* bufferIdentity() const noexcept override { return _value.bufferIdentity(); }
        [[nodiscard]] bool        admitsSeveralSources() const noexcept override { return T::kIsMultiProducer; }
        [[nodiscard]] bool        hasTriviallyCopyableSamples() const noexcept override {
            using V = typename TPortType::value_type;
            return std::is_trivially_copyable_v<V> || !DataSetLike<V>; // for now also a tensor, which kernels read in place; a DataSet never is
        }

    public:
        PortWrapper() = delete;

        PortWrapper(const PortWrapper&) = delete;
        PortWrapper(PortWrapper&&)      = delete;

        auto& operator=(const PortWrapper&) = delete;
        auto& operator=(PortWrapper&&)      = delete;

        explicit constexpr PortWrapper(T& arg) noexcept : _value{arg} {
            if constexpr (T::kIsInput) {
                static_assert(requires { arg.updateReaderInternal(std::declval<InternalPortBuffers>()); }, "'private bool updateReaderInternal(void* buffer)' not implemented");
            } else {
                static_assert(requires { arg.writerHandlerInternal(); }, "'private void* writerHandlerInternal()' not implemented");
            }
        }

        explicit constexpr PortWrapper(T&& arg) noexcept : _value{std::move(arg)} {
            if constexpr (T::kIsInput) {
                static_assert(requires { arg.updateReaderInternal(std::declval<InternalPortBuffers>()); }, "'private bool updateReaderInternal(void* buffer)' not implemented");
            } else {
                static_assert(requires { arg.writerHandlerInternal(); }, "'private void* writerHandlerInternal()' not implemented");
            }
        }

        ~PortWrapper() override = default;

        [[nodiscard]] DynamicPort weakRef() const noexcept override;

        [[nodiscard]] std::intptr_t internalId() const noexcept override { return reinterpret_cast<std::intptr_t>(std::addressof(_value)); }

        [[nodiscard]] pmt::Value defaultValue() const noexcept override { return _value.defaultValue(); }
        [[nodiscard]] bool       setDefaultValue(const pmt::Value& val) noexcept override { return _value.setDefaultValue(val); }

        [[nodiscard]] constexpr std::string_view domain() const noexcept override { return _value.domain(); }
        [[nodiscard]] bool                       isSynchronous() noexcept override { return _value.isSynchronous(); }
        [[nodiscard]] bool                       isOptional() noexcept override { return _value.isOptional(); }

        [[nodiscard]] std::expected<void, Error> resizeBuffer(std::size_t min_size, std::pmr::memory_resource* dataResource = nullptr, std::pmr::memory_resource* tagResource = nullptr) override { return _value.resizeBuffer(min_size, dataResource, tagResource); }
        [[nodiscard]] std::size_t                nReaders() const override { return _value.nReaders(); }
        [[nodiscard]] std::size_t                nWriters() const override { return _value.nWriters(); }
        [[nodiscard]] std::size_t                bufferSize() const override { return _value.bufferSize(); }
        [[nodiscard]] bool                       isConnected() const noexcept override { return _value.isConnected(); }
        [[nodiscard]] std::expected<void, Error> disconnect() override { return _value.disconnect(); }

        [[nodiscard]] std::expected<void, Error> connect(DynamicPort& dst_port) override {
            port::BitMask thisMask = portMaskInfo();
            port::BitMask other    = dst_port.portMaskInfo();
            if (port::decodePortType(thisMask) != port::decodePortType(other)) {
                return std::unexpected(Error(gr::format("port type mismatch: {}::{} != {}::{}", _value.metaInfo.name, port::decodePortType(thisMask), dst_port.metaInfo.name, port::decodePortType(other))));
            }
            if (_value.metaInfo.data_type != dst_port.metaInfo.data_type) {
                return std::unexpected(Error(gr::format("port data type mismatch: {}::{} != {}::{}", _value.metaInfo.name, _value.metaInfo.data_type, dst_port.metaInfo.name, dst_port.metaInfo.data_type)));
            }
            if constexpr (T::kIsOutput) {
                const auto refuseConnect = [&](std::string_view why) { return std::unexpected(Error(gr::format("cannot connect {}::{} to {}: {}", _value.metaInfo.name, _value.metaInfo.data_type, dst_port.metaInfo.name, why))); };
                switch (decideConnect({_value.isConnected(), dst_port.isConnected(), _value.bufferIdentity() == dst_port.bufferIdentity(), T::kIsMultiProducer})) {
                case ConnectAction::alreadyWired: return {};
                case ConnectAction::conflictingRings: return refuseConnect("both ports already carry an edge, and two rings cannot be merged");
                case ConnectAction::refuseSecondSource: return refuseConnect("the destination already has a source and its ring admits only one");
                case ConnectAction::sourceJoinsDestination: return _value.updateWriterInternal(dst_port.readerHandlerInternal()) ? std::expected<void, Error>{} : refuseConnect("failed to join the destination's ring");
                case ConnectAction::destinationTakesSource: {
                    auto src_buffer = _value.writerHandlerInternal();
                    return dst_port.updateReaderInternal(src_buffer) ? std::expected<void, Error>{} : refuseConnect("failed to hand the source's ring over");
                }
                }
                std::unreachable();
            } else {
                return std::unexpected(Error("connect() works only on output ports"));
            }
        }

        [[nodiscard]] std::string typeName() const override { return std::string(meta::type_name<typename T::value_type>()); }

        [[nodiscard]] port::BitMask portMaskInfo() const noexcept override { return port::encodeMask(T::kDirection, T::kPortType, T::kIsSynch, T::kIsOptional, _value.isConnected()); }
        [[nodiscard]] bool          isValueTypeArithmeticLike() const noexcept override { return T::kIsArithmeticLikeValueType; }

        void materialiseDefaultBuffer(std::pmr::memory_resource* dataResource, std::pmr::memory_resource* tagResource) noexcept override { _value.materialiseDefaultBuffer(dataResource, tagResource); }
    };

    friend struct Graph; // only the graph decides which ring an edge joins

    [[nodiscard]] bool                admitsSeveralSources() const noexcept { return _accessor->admitsSeveralSources(); }
    [[nodiscard]] bool                hasTriviallyCopyableSamples() const noexcept { return _accessor->hasTriviallyCopyableSamples(); }
    [[nodiscard]] bool                updateReaderInternal(InternalPortBuffers buffer_other) noexcept { return _accessor->updateReaderInternal(buffer_other); }
    [[nodiscard]] InternalPortBuffers readerHandlerInternal() noexcept { return _accessor->readerHandlerInternal(); }
    [[nodiscard]] const void*         bufferIdentity() const noexcept { return _accessor->bufferIdentity(); }
    [[nodiscard]] bool                updateWriterInternal(InternalPortBuffers buffer_other) noexcept { return _accessor->updateWriterInternal(buffer_other); }

public:
    using value_type = void; // a sterile port

    struct owned_value_tag {};

    struct non_owned_reference_tag {};

    constexpr DynamicPort() = delete;

    DynamicPort(const DynamicPort& arg)            = delete;
    DynamicPort& operator=(const DynamicPort& arg) = delete;
    ~DynamicPort()                                 = default;

    DynamicPort(DynamicPort&& other) noexcept : priority(other.priority), min_samples(other.min_samples), max_samples(other.max_samples), metaInfo(other.metaInfo), _accessor(std::move(other._accessor)) {}
    auto& operator=(DynamicPort&& other) noexcept {
        auto tmp = std::move(other);
        std::swap(_accessor, tmp._accessor);
        std::swap(metaInfo, tmp.metaInfo);
        std::swap(priority, tmp.priority);
        std::swap(min_samples, tmp.min_samples);
        std::swap(max_samples, tmp.max_samples);
        return *this;
    }

    template<class T>
    explicit constexpr DynamicPort(const T& arg, non_owned_reference_tag) noexcept            // TODO: remove const-cast (super dangerous, and only a temporary fix) -> Ivan volunteerd to fix in follor-up PR
    requires PortLike<std::remove_const_t<T>>                                                 //
        : priority(arg.priority), min_samples(arg.min_samples), max_samples(arg.max_samples), //
          metaInfo(arg.metaInfo), _accessor{std::make_unique<PortWrapper<std::remove_const_t<T>, false>>(const_cast<std::remove_const_t<T>&>(arg))} {}

    bool operator==(const DynamicPort& other) const noexcept { return _accessor->internalId() == other._accessor->internalId(); }
    bool operator!=(const DynamicPort& other) const noexcept { return _accessor->internalId() != other._accessor->internalId(); }

    // TODO: The lifetime of ports is a problem here, if we keep a reference to the port in DynamicPort, the port object/ can not be reallocated
    template<PortLike T>
    explicit constexpr DynamicPort(T& arg, non_owned_reference_tag) noexcept : priority(arg.priority), min_samples(arg.min_samples), max_samples(arg.max_samples), metaInfo(arg.metaInfo), _accessor{std::make_unique<PortWrapper<T, false>>(arg)} {}

    template<PortLike T>
    explicit constexpr DynamicPort(T&& arg, owned_value_tag) noexcept : priority(arg.priority), min_samples(arg.min_samples), max_samples(arg.max_samples), metaInfo(arg.metaInfo), _accessor{std::make_unique<PortWrapper<T, true>>(std::forward<T>(arg))} {}

    [[nodiscard]] DynamicPort weakRef() const noexcept { return _accessor->weakRef(); }
    [[nodiscard]] pmt::Value  defaultValue() const noexcept { return _accessor->defaultValue(); }

    [[nodiscard]] bool             setDefaultValue(const pmt::Value& val) noexcept { return _accessor->setDefaultValue(val); }
    [[nodiscard]] std::string_view domain() const noexcept { return _accessor->domain(); }
    [[nodiscard]] std::string      typeName() const noexcept { return _accessor->typeName(); }
    [[nodiscard]] port::BitMask    portMaskInfo() const noexcept { return _accessor->portMaskInfo(); }
    [[nodiscard]] bool             isArithmeticLikeValueType() const noexcept { return _accessor->isValueTypeArithmeticLike(); }

    [[nodiscard]] bool isSynchronous() noexcept { return _accessor->isSynchronous(); }

    [[nodiscard]] bool isOptional() noexcept { return _accessor->isOptional(); }

    [[nodiscard]] std::expected<void, Error> resizeBuffer(std::size_t min_size, std::pmr::memory_resource* dataResource = nullptr, std::pmr::memory_resource* tagResource = nullptr) {
        if (port::decodeDirection(portMaskInfo()) == PortDirection::OUTPUT) {
            return _accessor->resizeBuffer(min_size, dataResource, tagResource);
        }
        return std::unexpected(Error("resizeBuffer() only applicable for output ports"));
    }

    void materialiseDefaultBuffer(std::pmr::memory_resource* dataResource = nullptr, std::pmr::memory_resource* tagResource = nullptr) noexcept { _accessor->materialiseDefaultBuffer(dataResource, tagResource); }

    [[nodiscard]] bool isConnected() const noexcept { return _accessor->isConnected(); }

    [[nodiscard]] std::size_t nReaders() const { return _accessor->nReaders(); }
    [[nodiscard]] std::size_t nWriters() const { return _accessor->nWriters(); }
    [[nodiscard]] std::size_t bufferSize() const { return _accessor->bufferSize(); }

    [[nodiscard]] std::expected<void, Error> disconnect() { return _accessor->disconnect(); }

    [[nodiscard]] std::expected<void, Error> connect(DynamicPort& dst_port) { return _accessor->connect(dst_port); }
};

template<PortLike T, bool owning>
[[nodiscard]] DynamicPort DynamicPort::PortWrapper<T, owning>::weakRef() const noexcept {
    return DynamicPort(_value, DynamicPort::non_owned_reference_tag{});
}

static_assert(PortLike<DynamicPort>);

inline constexpr std::optional<std::size_t> nSamplesToNextTagConditional(PortLike auto& port, detail::TagPredicate auto& predicate, std::size_t readOffset) {
    ReaderSpanLike auto tagData = port.tagReader().get();
    if (!port.isConnected() || tagData.empty()) [[likely]] {
        return std::nullopt; // default: no tags in sight
    }
    const std::size_t readPosition = port.streamReader().position();

    // at least one tag is present -> if tag is not on the first tag position read up to the tag position
    /** no consume(0): the request would be shared with a live InputSpan and hold back its tags */
    const auto firstMatchingTag = std::ranges::find_if(tagData, [&](const auto& tag) { return predicate(tag, readPosition + readOffset); });
    if (firstMatchingTag != tagData.end()) {
        return static_cast<std::size_t>(std::max(firstMatchingTag->index - readPosition, std::size_t(0))); // Tags in the past will have a negative distance -> deliberately map them to '0'
    } else {
        return std::nullopt;
    }
}

inline constexpr std::optional<std::size_t> nSamplesUntilNextTag(PortLike auto& port, std::size_t offset = 0) { return nSamplesToNextTagConditional(port, detail::defaultTagMatcher, offset); }

/** samples from the read position to the first pending tag at or after `offset` that ends the stream */
inline constexpr std::optional<std::size_t> samples_to_eos_tag(PortLike auto& port, std::size_t offset = 0) { // gr:ignore public API
    ReaderSpanLike auto tagData = port.tagReader().get();
    if (!port.isConnected() || tagData.empty()) [[likely]] {
        return std::nullopt;
    }
    const std::size_t firstTag = port.tagReader().position();
    const void* const ring     = port.tagReader().bufferIdentity();
    auto&             scan     = port._endOfStreamScan;
    if (scan.ring != ring || scan.position < firstTag || scan.position > firstTag + tagData.size()) {
        scan = {ring, firstTag};
    }
    const std::size_t readPosition = port.streamReader().position();
    for (std::size_t i = scan.position - firstTag; i < tagData.size(); ++i) {
        const auto& tag = tagData[i];
        if (detail::endsStream(tag)) {
            if (tag.index >= readPosition + offset) {
                return tag.index - readPosition;
            }
        } else if (scan.position == firstTag + i) {
            ++scan.position; // only an unbroken run of checked tags is skipped later, so an end-of-stream tag still in the past is checked again
        }
    }
    return std::nullopt;
}

/** whether the end-of-stream tag sits at stream index `at`; reads without consuming, so a work call may ask while it holds the port's spans, which `samples_to_eos_tag` must not */
[[nodiscard]] inline bool endsStreamAt(PortLike auto& port, std::size_t at) {
    const auto pending = port.tagReader().template get<SpanReleasePolicy::ProcessNone>();
    return std::ranges::any_of(pending, [at](const auto& tag) { return tag.index == at && detail::defaultEOSTagMatcher(tag, at); });
}

} // namespace gr

#endif // GNURADIO_PORT_HPP
