#ifndef GNURADIO_MODULE_DESCRIPTOR_HPP
#define GNURADIO_MODULE_DESCRIPTOR_HPP

#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include <gnuradio-4.0/BlockModel.hpp>
#include <gnuradio-4.0/config.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#if defined(__EMSCRIPTEN__)
#include <emscripten/version.h>
#endif

namespace gr {
struct BlockRegistry;
} // namespace gr

/// The fingerprint constants are namespace-scope, not inline: each describes the translation unit it is compiled into.
namespace gr::module {

struct CreateContext;

constexpr std::uint32_t kDescriptorMagic         = 0x4d345247U; // "GR4M"
constexpr std::uint32_t kDescriptorLayoutVersion = 1U;

using CreateBlockFn = std::expected<BlockModel*, Error> (*)(const CreateContext&, const property_map&) noexcept;

/// one port, or one port list, of a type
struct PortFacts {
    std::string_view name;
    std::string_view valueType; // portable type name of one port's value
    port::BitMask    mask;      // direction, stream or message, synchronous, optional; never `Connected`
    std::size_t      count;     // 1: a single port, N: a fixed array of N, 0: a list sized at run time
};

enum class GraphRole { Example, Test, Benchmark };

/// one flow graph a block's header attaches with `GR_BLOCK_GRAPH`
struct GraphFacts {
    GraphRole                  role;
    std::string_view           name;    // the file's stem
    std::span<const std::byte> gzipped; // the file's bytes as one gzip member
};

[[nodiscard]] std::expected<std::string, Error> graphYaml(const GraphFacts& graph) noexcept;

/// what a type states about itself: constant, so a client reads it once per type from its registry entry, never from a block's data
struct TypeFacts {
    std::string_view                        description; // empty without `GR_ENABLE_BLOCK_DOCS`
    UICategory                              drawableCategory = UICategory::None;
    std::string_view                        drawableToolkit;
    std::span<const settings::SettingFacts> settings; // those the type declares itself; those of `gr::Block` are `inheritedSettingFacts()`
    std::span<const PortFacts>              ports;
    std::span<const GraphFacts>             graphs{};
};

/// the facts of the public settings every block inherits from `gr::Block`, stated once rather than per type
[[nodiscard]] std::span<const settings::SettingFacts> inheritedSettingFacts() noexcept;

struct InstanceEntry {
    std::string_view name;     // the registered (alias) name: portable form, or an override name
    std::string_view typeName; // gr::meta::type_name<TBlock>() as spelled where registered, so not portable; equals BlockModel::typeName() of a created block
    CreateBlockFn    create;
    std::string_view glyph{}; // SVG, empty: none
    BlockShape       shape = BlockShape::rectangle;
    std::string_view outline{};       // SVG replacing `shape`, empty: none
    const TypeFacts* facts = nullptr; // null only in an entry made by hand, which `BlockRegistry::attach` refuses
};

struct Tables {
    std::span<const std::span<const InstanceEntry>> units;
    std::span<const InstanceEntry>                  schedulers; // `create` makes a SchedulerWrapper, returned as BlockModel*
    std::span<const InstanceEntry>                  subgraphs;  // `create` makes a GraphWrapper, returned as BlockModel*
};

/// the name a registry holds for `alias`: empty stays empty, a leading '=' is taken verbatim without it, else the portable form of `alias[<aliasParameters>]`
[[nodiscard]] constexpr std::string registeredName(std::string_view alias, std::string_view aliasParameters = {}) {
    if (alias.empty()) {
        return {};
    }
    if (alias[0] == '=') {
        return std::string(alias.substr(1));
    }
    if (aliasParameters.empty()) {
        return meta::detail::makePortableTypeName(alias);
    }
    return meta::detail::makePortableTypeName(std::string{alias} + "<" + std::string{aliasParameters} + ">");
}

template<typename TBlock>
std::expected<BlockModel*, Error> createBlock(const CreateContext&, const property_map& parameters) noexcept {
    return new BlockWrapper<TBlock>(parameters);
}

/// a block that schedules its own members: a scheduler, which runs them on a thread of its own, or a DeviceGroup, which runs them from work()
template<typename T>
concept SchedulerLike = BlockLike<T> && T::blockCategory == block::Category::ScheduledBlockGroup;

template<typename T>
concept SubGraphLike = std::same_as<T, Graph>;

} // namespace gr::module

namespace gr {
template<BlockLike TScheduler>
class SchedulerWrapper; // SchedulerModel.hpp, which a scheduler's translation unit includes
template<typename TSelf, typename TSubGraph>
class GraphWrapper; // Graph.hpp, which a sub-graph's translation unit includes
} // namespace gr

namespace gr::module {

template<SchedulerLike TScheduler>
std::expected<BlockModel*, Error> createScheduler(const CreateContext&, const property_map& parameters) noexcept {
    return new SchedulerWrapper<TScheduler>(parameters);
}

template<SubGraphLike TGraph>
std::expected<BlockModel*, Error> createGraph(const CreateContext&, const property_map& parameters) noexcept {
    return new GraphWrapper<TGraph, TGraph>(parameters);
}

namespace detail {

// same materialisation as meta::detail::portableTypeNameStorage: a fixed buffer plus the used length, no heap at run time
template<typename TBlock, gr::meta::fixed_string OverrideName>
inline constexpr auto instanceNameStorage = []() consteval {
    constexpr std::size_t       kCapacity = 2UZ * OverrideName.size() + 8UZ;
    const std::string           str       = registeredName(OverrideName.view());
    std::array<char, kCapacity> buf{};
    for (std::size_t i = 0UZ; i < str.size(); ++i) {
        buf[i] = str[i];
    }
    return std::pair<std::array<char, kCapacity>, std::size_t>{buf, str.size()};
}();

} // namespace detail

template<typename TBlock, gr::meta::fixed_string OverrideName = "">
[[nodiscard]] constexpr std::string_view instanceName() noexcept {
    if constexpr (OverrideName == "") {
        return meta::type_name<TBlock>();
    } else {
        const auto& storage = detail::instanceNameStorage<TBlock, OverrideName>;
        return {storage.first.data(), storage.second};
    }
}

/// the defaults when `TBlock` declares no `Icon`; needs no creatable `TBlock`
template<typename TBlock>
constexpr InstanceEntry iconEntry() noexcept {
    InstanceEntry entry{};
    if constexpr (requires { typename TBlock::Icon; }) {
        using TIcon = typename TBlock::Icon;
        if constexpr (GR_ENABLE_BLOCK_DOCS) {
            entry.glyph = TIcon::kGlyph.view();
        }
        if constexpr (std::same_as<std::remove_cvref_t<decltype(TIcon::kOutline)>, BlockShape>) {
            entry.shape = TIcon::kOutline;
        } else if constexpr (GR_ENABLE_BLOCK_DOCS) {
            entry.outline = TIcon::kOutline.view();
        }
    }
    return entry;
}

template<typename TBlock>
inline constexpr auto kPortFacts = [] {
    if constexpr (PortReflectable<TBlock>) {
        return []<typename... TPorts>(meta::typelist<TPorts...>) { return std::array<PortFacts, sizeof...(TPorts)>{PortFacts{.name = TPorts::NameT::value.view(), .valueType = settings::portableTypeName<typename TPorts::inner_value_type>(), .mask = port::encodeMask(TPorts::kDirection, TPorts::kPortType, TPorts::kIsSynch, TPorts::kIsOptional, false), .count = TPorts::kPortCount}...}; }(traits::block::all_port_descriptors<TBlock>{});
    } else {
        return std::array<PortFacts, 0UZ>{};
    }
}();

inline constexpr std::array<GraphFacts, 0UZ> kNoGraphs{};

template<typename TBlock, const auto& kGraphs = kNoGraphs>
inline constexpr TypeFacts kTypeFacts{
    .description      = GR_ENABLE_BLOCK_DOCS ? std::string_view(TBlock::description) : std::string_view{},
    .drawableCategory = TBlock::DrawableControl::kCategory,
    .drawableToolkit  = TBlock::DrawableControl::kToolkit.view(),
    .settings         = CtxSettings<TBlock>::template kSettingFacts<false>,
    .ports            = kPortFacts<TBlock>,
    .graphs           = kGraphs,
};

template<typename TBlock, gr::meta::fixed_string OverrideName = "">
constexpr InstanceEntry instanceEntry(const TypeFacts& facts = kTypeFacts<TBlock>) noexcept {
    if constexpr (SchedulerLike<TBlock>) {
        return InstanceEntry{.name = instanceName<TBlock, OverrideName>(), .typeName = meta::type_name<TBlock>(), .create = &createScheduler<TBlock>, .facts = &facts};
    } else if constexpr (SubGraphLike<TBlock>) {
        return InstanceEntry{.name = instanceName<TBlock, OverrideName>(), .typeName = meta::type_name<TBlock>(), .create = &createGraph<TBlock>, .facts = &facts};
    } else {
        constexpr InstanceEntry kIcon = iconEntry<TBlock>();
        return InstanceEntry{.name = instanceName<TBlock, OverrideName>(), .typeName = meta::type_name<TBlock>(), .create = &createBlock<TBlock>, .glyph = kIcon.glyph, .shape = kIcon.shape, .outline = kIcon.outline, .facts = &facts};
    }
}

struct Descriptor {
    std::uint32_t magic;
    std::uint32_t layoutVersion;
    const char*   abiFingerprint;
    const char*   moduleId;
    const char*   version;
    const char*   spdxLicense;
    const char*   buildInfo;
    const void*   tables; // gr::module::Tables, read only after checkAbi() accepted the descriptor
};

static_assert(std::is_standard_layout_v<Descriptor> && std::is_trivially_copyable_v<Descriptor>);

/// what `InstanceEntry::create` is called for: the registry creating, the module attached there and the entry of that module
struct CreateContext {
    const BlockRegistry& registry;
    const Descriptor&    module;
    const InstanceEntry& entry;
};

} // namespace gr::module

namespace gr {

enum class ModuleOrigin : std::uint8_t { builtin, file, yamlBundle };

/// a module as listed by `BlockRegistry::Snapshot::modules()`; `descriptor` is valid while that snapshot lives
struct ModuleRecord {
    const module::Descriptor* descriptor     = nullptr;
    std::uint32_t             attachSequence = 0U;
    ModuleOrigin              origin         = ModuleOrigin::builtin;
    bool                      pinned         = false;
    std::string_view          sourceUri; // empty if the attach named none; valid as long as `descriptor`
};

#if defined(EMBEDDED)
inline constexpr std::size_t kMaxModules = 16UZ;
#else
inline constexpr std::size_t kMaxModules = 256UZ;
#endif

} // namespace gr

namespace gr::module {

namespace detail {

using gr::meta::fixed_string;
using gr::meta::fixed_string_from_number;

#if defined(__linux__) && defined(__x86_64__)
constexpr auto kPlatformBase = fixed_string{"linux-x86_64"};
#if defined(__SSE4_2__) && defined(__POPCNT__) && defined(__SSSE3__)
#if defined(__AVX2__) && defined(__FMA__) && defined(__BMI2__) && defined(__LZCNT__) && defined(__MOVBE__) && defined(__F16C__)
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512CD__) && defined(__AVX512DQ__) && defined(__AVX512VL__)
constexpr auto kIsaSuffix = fixed_string{"-v4"};
#else
constexpr auto kIsaSuffix = fixed_string{"-v3"};
#endif
#else
constexpr auto kIsaSuffix = fixed_string{"-v2"};
#endif
#else
constexpr auto kIsaSuffix = fixed_string<0>{};
#endif
#elif defined(__linux__) && defined(__aarch64__)
constexpr auto kPlatformBase = fixed_string{"linux-aarch64"};
constexpr auto kIsaSuffix    = fixed_string<0>{};
#elif defined(__EMSCRIPTEN__)
constexpr auto kPlatformBase = fixed_string{"wasm32-emscripten"};
constexpr auto kIsaSuffix    = fixed_string<0>{};
#else
constexpr auto kPlatformBase = fixed_string{"unknown"};
constexpr auto kIsaSuffix    = fixed_string<0>{};
#endif

#if defined(__clang__)
constexpr auto kCompiler = fixed_string{"clang-"} + fixed_string_from_number<__clang_major__>;
#elif defined(__GNUC__)
constexpr auto kCompiler = fixed_string{"gcc-"} + fixed_string_from_number<__GNUC__>;
#else
constexpr auto kCompiler = fixed_string{"unknown"};
#endif

#if defined(_LIBCPP_VERSION)
constexpr auto kStdlib = fixed_string{"libc++-"} + fixed_string_from_number<_LIBCPP_VERSION / 10000> + "-abi" + fixed_string_from_number<_LIBCPP_ABI_VERSION>;
#elif defined(_GLIBCXX_RELEASE)
constexpr auto kStdlib = fixed_string{"libstdc++-"} + fixed_string_from_number<_GLIBCXX_RELEASE>;
#else
constexpr auto kStdlib = fixed_string{"unknown"};
#endif

#if defined(EMBEDDED)
constexpr auto kEmbedded = fixed_string{"1"};
#else
constexpr auto kEmbedded = fixed_string{"0"};
#endif

#if defined(_GLIBCXX_DEBUG)
constexpr auto kGlibcxxDebug = fixed_string{"1"};
#else
constexpr auto kGlibcxxDebug = fixed_string{"0"};
#endif

template<typename T>
consteval auto sizeAndAlign() {
    return fixed_string_from_number<sizeof(T)> + '/' + fixed_string_from_number<alignof(T)>;
}

template<typename T, typename... Ts>
consteval auto layoutOf() {
    return (sizeAndAlign<T>() + ... + (',' + sizeAndAlign<Ts>()));
}

constexpr auto kLayout = layoutOf<BlockModel, Tag, property_map, pmt::Value, Error, Message, PortMetaInfo, DynamicPort, Edge, work::Result, Sequence, Tables, InstanceEntry, CreateContext, ModuleRecord>();

#if defined(__EMSCRIPTEN__)
#if defined(__WASM_EXCEPTIONS__)
constexpr auto kExceptionModel = fixed_string{"wasm"};
#else
constexpr auto kExceptionModel = fixed_string{"js"};
#endif
constexpr auto kEmscriptenFields = fixed_string{";emscripten="} + fixed_string_from_number<__EMSCRIPTEN_MAJOR__> + '.' + fixed_string_from_number<__EMSCRIPTEN_MINOR__> + '.' + fixed_string_from_number<__EMSCRIPTEN_TINY__> + ";eh=" + kExceptionModel;
#else
constexpr auto kEmscriptenFields = fixed_string<0>{};
#endif

constexpr auto kLayoutPart    = fixed_string{";descriptor="} + fixed_string_from_number<kDescriptorLayoutVersion> + ";modules=" + fixed_string_from_number<kMaxModules> + ";layout=" + kLayout;
constexpr auto kVersionPart   = fixed_string{"gr4="} + fixed_string{GR4_ABI_VERSION};
constexpr auto kToolchainPart = fixed_string{";compiler="} + kCompiler + ";stdlib=" + kStdlib;
constexpr auto kTargetPart    = fixed_string{";target="} + kPlatformBase + ";embedded=" + kEmbedded + ";glibcxx-debug=" + kGlibcxxDebug;
} // namespace detail

constexpr auto kPlatformKey = detail::kPlatformBase + detail::kIsaSuffix;

constexpr auto kAbiFingerprint = detail::kVersionPart + detail::kToolchainPart + detail::kTargetPart + detail::kLayoutPart + detail::kEmscriptenFields;

/// a descriptor with this build's magic, layout and fingerprint; `tables` must have static storage duration
[[nodiscard]] constexpr Descriptor makeDescriptor(const char* moduleId, const char* version, const char* spdxLicense, const Tables& tables) noexcept { return Descriptor{kDescriptorMagic, kDescriptorLayoutVersion, kAbiFingerprint.c_str(), moduleId, version, spdxLicense, nullptr, &tables}; }

namespace detail {
// the module of BlockRegistry::insert<T, Name>(): one entry, empty module id, so it is never shadowed
template<typename T, gr::meta::fixed_string Name>
struct SingleEntryModule {
    static constexpr std::array<InstanceEntry, 1>                  kEntries{instanceEntry<T, Name>()};
    static constexpr std::array<std::span<const InstanceEntry>, 1> kUnits{std::span<const InstanceEntry>{kEntries}};
    static constexpr Tables                                        kTables = [] {
        if constexpr (SchedulerLike<T>) {
            return Tables{{}, kEntries, {}};
        } else if constexpr (SubGraphLike<T>) {
            return Tables{{}, {}, kEntries};
        } else {
            return Tables{kUnits, {}, {}};
        }
    }();
    static constexpr Descriptor kDescriptor = makeDescriptor("", "0", "", kTables);
};
} // namespace detail

/// kAbiFingerprint as compiled into gnuradio-core, plus its `;headers=` field (a hash of the public headers) unless that is empty
[[nodiscard]] std::string_view hostAbiFingerprint() noexcept;

/// whether `version` is `[v]N[.N[.N]][-pre-release][+build]`: one to three numeric fields that fit 64 bits, then dot-separated non-empty identifiers of letters, digits and '-';
/// anything else, such as `1.x`, `1.2.3abc` or `1.2.3.4`, is an `Error` naming the text. `compareVersions` and `compatibleRange` expect a version this accepts
[[nodiscard]] std::expected<void, Error> checkVersion(std::string_view version) noexcept;

/// semantic-versioning 2.0.0 precedence (§11) of `a` against `b`, ignoring build metadata and a leading 'v';
/// a pre-release identifier of letters and digits compares its letters in ASCII, then its digits numerically: 4.0.0-RC3 < 4.0.0-RC10 < 4.0.0
[[nodiscard]] std::strong_ordering compareVersions(std::string_view a, std::string_view b) noexcept;

/// whether `version` meets every space- or tab-separated comparator of `range` (`>=`, `<=`, `>`, `<`, `=` or none, then a version; a partial version is zero-padded), in `compareVersions` order;
/// `<V` with a release `V` also excludes the pre-releases of `V`, so `<5` refuses 5.0.0-RC1; an empty range or a malformed comparator is an `Error`
[[nodiscard]] std::expected<bool, Error> satisfies(std::string_view version, std::string_view range) noexcept;

/// `version` as given, without a leading 'v' and build metadata, up to the next major: 4.2.1 -> ">=4.2.1 <5"
[[nodiscard]] std::string compatibleRange(std::string_view version) noexcept;

/// names the first field of `moduleAbi` that differs from `hostAbi`; an equal fingerprint is accepted without allocating
[[nodiscard]] std::expected<void, Error> checkAbiFingerprint(std::string_view moduleName, std::string_view moduleAbi, std::string_view hostAbi = hostAbiFingerprint()) noexcept;

/// refuses a wrong magic or layoutVersion before reading `abiFingerprint`, then `checkAbiFingerprint`
[[nodiscard]] std::expected<void, Error> checkAbi(const Descriptor& module, std::string_view hostAbi = hostAbiFingerprint()) noexcept;

} // namespace gr::module

#endif // GNURADIO_MODULE_DESCRIPTOR_HPP
