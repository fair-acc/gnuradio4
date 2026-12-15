#ifndef GNURADIO_MODULE_METADATA_HPP
#define GNURADIO_MODULE_METADATA_HPP

#include <array>
#include <charconv>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory_resource>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/annotated.hpp>

/// the `.gr4meta` section of a plugin file: one header frame and any number of fragment frames, which the reader joins without loading the file (`readModuleMetadata`, `ModuleSources.hpp`)
namespace gr::module {

inline constexpr std::array<char, 7> kMetadataMagic{'\x7f', 'G', 'R', '4', 'M', 'D', '\n'};           // the module header frame of a plugin file, one per file
inline constexpr std::array<char, 7> kFactsMagic{'\x7f', 'G', 'R', '4', 'M', 'F', '\n'};              // a fragment: the block facts of one instantiation unit, joined to the header by the reader
inline constexpr std::array<char, 7> kMetadataCompressedMagic{'\x7f', 'G', 'R', '4', 'M', 'Z', '\n'}; // as kMetadataMagic, the payload one gzip member (`GR4_COMPRESS_MODULE_METADATA`)
inline constexpr std::array<char, 7> kFactsCompressedMagic{'\x7f', 'G', 'R', '4', 'F', 'Z', '\n'};    // as kFactsMagic, the payload one gzip member
inline constexpr std::size_t         kMaxMetadataSize = 1024UZ * 1024UZ;                              // cap of the section and of the sum of the frames' payloads

/// a record of `.gr4meta`: magic (one of the four above), stored payload size (little endian), payload; alignment 1, no padding
template<std::size_t N>
struct MetadataFrame {
    std::array<char, 7>      magic = kMetadataMagic;
    std::array<std::byte, 4> size{std::byte(N & 0xffU), std::byte((N >> 8U) & 0xffU), std::byte((N >> 16U) & 0xffU), std::byte((N >> 24U) & 0xffU)};
    std::array<std::byte, N> payload;
};
static_assert(alignof(MetadataFrame<1UZ>) == 1UZ && sizeof(MetadataFrame<1UZ>) == kMetadataMagic.size() + 4UZ + 1UZ);

template<std::size_t N>
[[nodiscard]] constexpr std::array<std::byte, N> payloadBytes(std::string_view text) noexcept {
    std::array<std::byte, N> bytes{};
    for (std::size_t i = 0UZ; i < N; ++i) {
        bytes[i] = static_cast<std::byte>(text[i]);
    }
    return bytes;
}

/// double-quoted YAML scalar: escapes `"`, `\`, newline and tab, drops `\r`
constexpr void appendYamlString(std::string& out, std::string_view text) {
    out += '"';
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c != '\r') {
            out += c;
        }
    }
    out += '"';
}

namespace detail {

template<typename T, std::size_t kIdx>
using SettingType = unwrap_if_wrapped_t<std::remove_cvref_t<refl::data_member_type<T, kIdx>>>;

/// the portable name of a type, with `std::string` and `std::pmr::string` both written `string`
template<typename T>
constexpr std::string_view portableName() {
    if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::pmr::string>) {
        return "string";
    } else {
        return meta::type_name<T>();
    }
}

constexpr void appendInteger(std::string& out, std::integral auto value) {
    std::array<char, std::numeric_limits<decltype(value)>::digits10 + 2> text{}; // the digits and a sign
    const std::to_chars_result                                           written = std::to_chars(text.data(), text.data() + text.size(), value);
    out.append(text.data(), written.ptr);
}

/// writes `key: value` for a limit that is integral in value; a fractional or huge one is left out, as no constexpr floating-point formatter exists
template<typename TValue>
constexpr void appendIntegralLimit(std::string& out, std::string_view key, TValue value) {
    if constexpr (std::integral<TValue>) {
        out += key;
        appendInteger(out, value);
        out += '\n';
    } else if (const auto asDouble = static_cast<double>(value); asDouble > -1e18 && asDouble < 1e18 && static_cast<double>(static_cast<long long>(asDouble)) == asDouble) {
        out += key;
        appendInteger(out, static_cast<long long>(asDouble));
        out += '\n';
    }
}

/// the same condition as `settings::publishLimits`: a range that is neither empty nor the whole type
template<typename TLimits>
constexpr void appendLimits(std::string& out) {
    using Value = typename TLimits::ValueType;
    if constexpr (std::is_arithmetic_v<Value> && !std::is_same_v<Value, bool>) {
        constexpr bool kSpansType = TLimits::MinRange == std::numeric_limits<Value>::lowest() && TLimits::MaxRange == std::numeric_limits<Value>::max();
        if constexpr (TLimits::MinRange != TLimits::MaxRange && !kSpansType) {
            appendIntegralLimit(out, "        min: ", TLimits::MinRange);
            appendIntegralLimit(out, "        max: ", TLimits::MaxRange);
        }
    }
}

template<typename TPort>
constexpr void appendPortSuffix(std::string& out) {
    if constexpr (TPort::kIsDynamicCollection) {
        out += "[]";
    } else if constexpr (TPort::kIsStaticCollection) {
        out += '[';
        appendInteger(out, std::tuple_size_v<typename TPort::value_type>);
        out += ']';
    }
}

/// `["in", "out[]", "sel[4]"]`: names of the declared ports, `[]` for a dynamic and `[N]` for a fixed-size collection
template<typename... TPorts>
constexpr void appendPortNames(std::string& out, meta::typelist<TPorts...>) {
    [[maybe_unused]] bool first = true;
    out += '[';
    (
        [&] {
            out += first ? "" : ", ";
            first = false;
            std::string name{TPorts::NameT::value.view()};
            appendPortSuffix<TPorts>(name);
            appendYamlString(out, name);
        }(),
        ...);
    out += ']';
}

template<typename... TPorts>
constexpr void appendPortTypes(std::string& out, meta::typelist<TPorts...>) {
    [[maybe_unused]] bool first = true;
    (
        [&] {
            out += first ? "" : ", ";
            first = false;
            out += portableName<typename TPorts::inner_value_type>();
            appendPortSuffix<TPorts>(out);
        }(),
        ...);
}

/// `float32, float32[] -> float32`: the data types of the declared inputs, `->`, those of the outputs
template<typename TBlock>
constexpr void appendSignature(std::string& out) {
    using Inputs  = traits::block::all_input_ports<TBlock>;
    using Outputs = traits::block::all_output_ports<TBlock>;
    out += '"';
    appendPortTypes(out, Inputs{});
    out += Inputs::size() == 0UZ ? "->" : " ->";
    out += Outputs::size() == 0UZ ? "" : " ";
    appendPortTypes(out, Outputs{});
    out += '"';
}

/// calls `visit(std::integral_constant<std::size_t, k>)` for each public setting member `k` the block declares itself, not the ones of `gr::Block`
template<typename TBlock>
constexpr void forEachOwnSetting(auto&& visit) {
    refl::for_each_data_member_index<TBlock>([&visit](auto kIdx) {
        constexpr std::size_t kI = decltype(kIdx)::value;
        if constexpr (kI >= refl::data_member_count<typename TBlock::base_t> && CtxSettings<TBlock>::template kIsSettingMember<kI>) {
            visit(kIdx);
        }
    });
}

/// one `settings:` item of a public setting of `TBlock`, with the type of this block
template<typename TBlock, std::size_t kIdx>
constexpr void appendSetting(std::string& out) {
    using RawType         = std::remove_cvref_t<refl::data_member_type<TBlock, kIdx>>;
    using Type            = SettingType<TBlock, kIdx>;
    const auto& published = CtxSettings<TBlock>::template kPublished<kIdx>;

    out += "      - name: ";
    appendYamlString(out, published.name);
    out += '\n';
    const auto appendText = [&out](std::string_view key, std::string_view text) {
        if (!text.empty()) {
            out += key;
            appendYamlString(out, text);
            out += '\n';
        }
    };
    if constexpr (std::is_enum_v<Type>) {
        out += "        type: \"enum\"\n";
        appendText("        enum_type: ", published.enumType);
        out += "        enum_values: [";
        for (std::size_t i = 0UZ; i < published.enumValues.size(); ++i) {
            out += i == 0UZ ? "" : ", ";
            appendYamlString(out, published.enumValues[i]);
        }
        out += "]\n";
    } else {
        out += "        type: ";
        appendYamlString(out, portableName<Type>());
        out += '\n';
    }
    if constexpr (AnnotatedType<RawType>) {
        appendText("        description: ", published.description);
        appendText("        documentation: ", published.documentation);
        appendText("        unit: ", published.unit);
        out += published.visible ? "        visible: true\n" : "";
        appendLimits<typename RawType::LimitType>(out);
    }
}

/// the family name of a registered name: `family` for `family<instance>`
[[nodiscard]] constexpr std::string_view familyOf(std::string_view registeredName) noexcept { return registeredName.substr(0UZ, registeredName.find('<')); }

/// the instance name of a registered name: `instance` for `family<instance>`, empty for a family without instances
[[nodiscard]] constexpr std::string_view instanceOf(std::string_view registeredName) noexcept {
    const std::size_t family = familyOf(registeredName).size();
    return registeredName.size() > family ? registeredName.substr(family + 1UZ, registeredName.size() - family - 2UZ) : std::string_view{};
}

} // namespace detail

/**
 * the `blocks:` item of a registration macro: its family name, `first` (the name of its first instance), description, icon, shape, ports and settings, all of `TFirst`, that first instance;
 * a scheduler or sub-graph family carries its name only; written once per registration macro, by the unit that compiles its first instance, so one family name may have several items
 * (`family` plus `first` identify one and are the key of its `instances_of` items)
 */
template<typename TFirst>
constexpr void appendFamilyFacts(std::string& out, std::string_view firstRegisteredName) {
    out += "  - family: ";
    appendYamlString(out, detail::familyOf(firstRegisteredName));
    out += "\n    first: ";
    appendYamlString(out, detail::instanceOf(firstRegisteredName));
    out += '\n';
    if constexpr (!SchedulerLike<TFirst> && !SubGraphLike<TFirst>) {
        if constexpr (requires { typename TFirst::Description; }) {
            out += "    description: ";
            appendYamlString(out, TFirst::Description::value.view());
            out += '\n';
        }
        if constexpr (requires { typename TFirst::Icon; }) {
            using TIcon = typename TFirst::Icon;
            if constexpr (!TIcon::kGlyph.view().empty()) {
                out += "    glyph: ";
                appendYamlString(out, TIcon::kGlyph.view());
                out += '\n';
            }
            if constexpr (!std::same_as<std::remove_cvref_t<decltype(TIcon::kOutline)>, BlockShape>) {
                out += "    outline: ";
                appendYamlString(out, TIcon::kOutline.view());
                out += '\n';
            } else if constexpr (TIcon::kOutline != BlockShape::rectangle) {
                out += "    shape: ";
                out += meta::enumName(TIcon::kOutline).value_or("");
                out += '\n';
            }
        }
        out += "    inputs: ";
        detail::appendPortNames(out, traits::block::all_input_ports<TFirst>{});
        out += "\n    outputs: ";
        detail::appendPortNames(out, traits::block::all_output_ports<TFirst>{});
        out += '\n';
        bool hasSettings = false;
        detail::forEachOwnSetting<TFirst>([&](auto kIdx) {
            out += hasSettings ? "" : "    settings:\n";
            hasSettings = true;
            detail::appendSetting<TFirst, decltype(kIdx)::value>(out);
        });
    }
}

/**
 * the `blocks:` item of the instances one unit compiles: for each its name (`family<name>` without the family), signature,
 * and the settings whose type differs from `TFamilyFirst`, the first instance of its registration macro, named `firstRegisteredName`;
 * `registeredNames` are in the order of `TInstances`; `family` plus `first` select the `family:` item of the same macro
 */
template<typename TFamilyFirst, typename... TInstances>
constexpr void appendInstanceFacts(std::string& out, std::span<const std::string_view> registeredNames, std::string_view firstRegisteredName) {
    static_assert(((refl::data_member_count<TInstances> == refl::data_member_count<TFamilyFirst>) && ...), "the instances of a family declare the same members");
    const std::string_view family = detail::familyOf(registeredNames.front());
    out += "  - instances_of: ";
    appendYamlString(out, family);
    out += "\n    first: ";
    appendYamlString(out, detail::instanceOf(firstRegisteredName));
    out += "\n    instances:\n";
    std::size_t i = 0UZ;
    (
        [&] {
            const std::string_view name = registeredNames[i++];
            out += "      - name: ";
            appendYamlString(out, detail::instanceOf(name));
            out += '\n';
            if constexpr (!SchedulerLike<TInstances> && !SubGraphLike<TInstances>) {
                out += "        signature: ";
                detail::appendSignature<TInstances>(out);
                out += '\n';
                bool hasTypes = false;
                detail::forEachOwnSetting<TFamilyFirst>([&](auto kIdx) {
                    constexpr std::size_t kI = decltype(kIdx)::value;
                    if constexpr (!std::is_same_v<detail::SettingType<TInstances, kI>, detail::SettingType<TFamilyFirst, kI>> && !std::is_enum_v<detail::SettingType<TInstances, kI>>) {
                        out += hasTypes ? ", " : "        types: {";
                        hasTypes = true;
                        out += CtxSettings<TFamilyFirst>::template kPublished<kI>.name;
                        out += ": ";
                        appendYamlString(out, detail::portableName<detail::SettingType<TInstances, kI>>());
                    }
                });
                out += hasTypes ? "}\n" : "";
            }
        }(),
        ...);
}

} // namespace gr::module

#endif // GNURADIO_MODULE_METADATA_HPP
