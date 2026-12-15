#ifndef GNURADIO_MODULE_DESCRIPTOR_HPP
#define GNURADIO_MODULE_DESCRIPTOR_HPP

#include <array>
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

/// The fingerprint constants are namespace-scope, not inline: each describes the translation unit it is compiled into.
namespace gr::module {

constexpr std::uint32_t kDescriptorMagic         = 0x4d345247U; // "GR4M"
constexpr std::uint32_t kDescriptorLayoutVersion = 1U;

using CreateBlockFn = std::expected<BlockModel*, Error> (*)(const property_map&) noexcept;

struct InstanceEntry {
    std::string_view name;     // the registered (alias) name: portable form, or an override name
    std::string_view typeName; // gr::meta::type_name<TBlock>() as spelled where registered, so not portable; equals BlockModel::typeName() of a created block
    CreateBlockFn    create;
};

struct Tables {
    std::span<const std::span<const InstanceEntry>> units;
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
std::expected<BlockModel*, Error> createBlock(const property_map& parameters) noexcept {
    return new BlockWrapper<TBlock>(parameters);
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

template<typename TBlock, gr::meta::fixed_string OverrideName = "">
constexpr InstanceEntry instanceEntry() noexcept {
    return InstanceEntry{instanceName<TBlock, OverrideName>(), meta::type_name<TBlock>(), &createBlock<TBlock>};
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

constexpr auto kLayout = layoutOf<BlockModel, Tag, property_map, pmt::Value, Error, Message, PortMetaInfo, DynamicPort, Edge, work::Result, Sequence, Tables, InstanceEntry>();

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

constexpr auto kLayoutPart    = fixed_string{";descriptor="} + fixed_string_from_number<kDescriptorLayoutVersion> + ";layout=" + kLayout;
constexpr auto kVersionPart   = fixed_string{"gr4="} + fixed_string{GR4_ABI_VERSION};
constexpr auto kToolchainPart = fixed_string{";compiler="} + kCompiler + ";stdlib=" + kStdlib;
constexpr auto kTargetPart    = fixed_string{";target="} + kPlatformBase + ";embedded=" + kEmbedded + ";glibcxx-debug=" + kGlibcxxDebug;
} // namespace detail

constexpr auto kPlatformKey = detail::kPlatformBase + detail::kIsaSuffix;

constexpr auto kAbiFingerprint = detail::kVersionPart + detail::kToolchainPart + detail::kTargetPart + detail::kLayoutPart + detail::kEmscriptenFields;

/// kAbiFingerprint as compiled into gnuradio-core, plus its `;headers=` field (a hash of the public headers) unless that is empty
[[nodiscard]] std::string_view hostAbiFingerprint() noexcept;

/// refuses a wrong magic or layoutVersion before reading `abiFingerprint`, then names the first fingerprint field that differs
[[nodiscard]] std::expected<void, Error> checkAbi(const Descriptor& module, std::string_view hostAbi = hostAbiFingerprint()) noexcept;

} // namespace gr::module

#endif // GNURADIO_MODULE_DESCRIPTOR_HPP
