#ifndef GNURADIO_ANNOTATED_HPP
#define GNURADIO_ANNOTATED_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <memory_resource>
#include <ostream>
#include <string_view>
#include <type_traits>
#include <utility>

#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

namespace gr {

/**
 * @brief a template wrapping structure, which holds a static documentation (e.g. mark down) string as its value.
 * It's used as a trait class to annotate other template classes (e.g. blocks or fields).
 */
template<gr::meta::fixed_string doc_string>
struct Doc {
    static constexpr gr::meta::fixed_string value = doc_string;
};

using EmptyDoc = Doc<"">; // nomen-est-omen

template<typename T>
struct is_doc : std::false_type {};

template<gr::meta::fixed_string N>
struct is_doc<Doc<N>> : std::true_type {};

template<typename T>
concept Documentation = is_doc<T>::value;

/**
 * @brief Unit is a template structure, which holds a static physical-unit (i.e. SI unit) string as its value.
 * It's used as a trait class to annotate other template classes (e.g. blocks or fields).
 */
template<gr::meta::fixed_string doc_string>
struct Unit {
    static constexpr gr::meta::fixed_string value = doc_string;
};

using EmptyUnit = Unit<"">; // nomen-est-omen

template<typename T>
struct is_unit : std::false_type {};

template<gr::meta::fixed_string N>
struct is_unit<Unit<N>> : std::true_type {};

template<typename T>
concept UnitType = is_unit<T>::value;

static_assert(Documentation<EmptyDoc>);
static_assert(UnitType<EmptyUnit>);
static_assert(!UnitType<EmptyDoc>);
static_assert(!Documentation<EmptyUnit>);

/**
 * @brief Annotates field etc. that the entity is visible from a UI perspective.
 */
struct Visible {};

/**
 * Disables default tag forwarding (every input tag goes out whole, on the sample it marks): the block forwards in its
 * `processBulk` through `forwardDelayedTags()`, `forwardedTag()` or `forwardInputTags()`.
 */
struct NoTagPropagation {};

/**
 * @brief For a block that packs samples into frames or unpacks them (a stream into tensors, tensors back into a stream):
 * the signal is not resampled, so a forwarded `gr:sample_rate` stays as it is, and `gr:frame_rate` -- frames per second on
 * the edge -- follows the chunk ratio instead; a frame rate equal to the sample rate (a stream again) is dropped.
 * Without it a block with `Resampling<>` rescales `gr:sample_rate`, and `gr:frame_rate` with it.
 */
struct Framing {};

/**
 * @brief For a block whose output tensors have a shape of their own (pairs from elements, lags from samples, peaks from a map):
 * forwarding drops the incoming `gr:axis_*`, which describe the input's dimensions, and a tag left empty by that is not forwarded;
 * the block publishes its output's axes itself, or none.
 */
struct Reshaping {};

/**
 * @brief For fixed-chunk blocks: tags NOT at position 0 are delayed to the next chunk’s start.
 * Tags at position 0 are forwarded immediately. Chunk size is NOT broken by tag positions.
 * Use for blocks like FFT where the chunk size must remain fixed.
 */
struct ForwardTagPropagation {};

/**
 * @brief For fixed-chunk blocks: ALL tags within the chunk are mapped to output position 0.
 * All tags are consumed per chunk. Use for decimation blocks where multiple input samples
 * map to one output sample.
 */
struct BackwardTagPropagation {};

/**
 * @brief Merges all forwarded input tags into a single output tag per chunk.
 * This mimics the legacy forwarding behaviour. Tags at the same position are merged
 * (last key wins). By default, tags are forwarded individually with cross-port dedup.
 */
struct MergeTagPropagation {};

/**
 * @brief Annotates block, indicating to perform resampling based on the provided `inputChunkSize` and `outputChunkSize`.
 * For each `inputChunkSize` input samples, `outputChunkSize` output samples are published.
 * Thus the total number of input/output samples can be calculated as `nInput = k * inputChunkSize` and `nOutput = k * outputChunkSize`.
 * They also act as constraints for the minimum number of input samples (`inputChunkSize`)  and output samples (`outputChunkSize`).
 *
 * │inputChunkSize│...│inputChunkSize│ ───► │outputChunkSize│...│outputChunkSize│
 * └──────────────┘   └──────────────┘      └───────────────┘   └───────────────┘
 *    nInputs = k * inputChunkSize              nOutputs = k * outputChunkSize
 *
 * The comparison between `inputChunkSize` and `outputChunkSize` determines whether to perform interpolation or decimation.
 * - If `inputChunkSize` > `outputChunkSize`, decimation occurs.
 * - If `inputChunkSize` < `outputChunkSize`, interpolation occurs.
 * - If `inputChunkSize` == `outputChunkSize`, there is no effect on the sampling rate.
 *
 * @tparam inputChunkSize input chunk size.
 * @tparam outputChunkSize output chunk size.
 * @tparam isConst Specifies if the resampling is constant or can be modified during run-time.
 */
template<gr::Size_t inputChunkSize = 1U, gr::Size_t outputChunkSize = 1U, bool isConst = false>
struct Resampling {
    static_assert(outputChunkSize > 0, "outputChunkSize in ResamplingRatio must be >= 0");
    static constexpr gr::Size_t kInputChunkSize  = inputChunkSize;
    static constexpr gr::Size_t kOutputChunkSize = outputChunkSize;
    static constexpr bool       kIsConst         = isConst;
    static constexpr bool       kEnabled         = !isConst || (kOutputChunkSize != 1LU) || (kInputChunkSize != 1LU);
};

template<typename T>
concept IsResampling = requires {
    T::kInputChunkSize;
    T::kOutputChunkSize;
    T::kIsConst;
    T::kEnabled;
} && std::is_base_of_v<Resampling<T::kInputChunkSize, T::kOutputChunkSize, T::kIsConst>, T>;

template<typename T>
using is_resampling = std::bool_constant<IsResampling<T>>;

static_assert(is_resampling<Resampling<1024, 1>>::value);
static_assert(!is_resampling<int>::value);

/**
 * @brief Annotates block, indicating the stride control for data processing.
 *
 * Stride determines the number of samples between consecutive data processing events:
 * - If stride is less than N, it indicates overlap.
 * - If stride is greater than N, it indicates skipped samples.
 * - If stride is equal to 0, it indicates back-to-back processing without skipping.
 *
 * @tparam stride The number of samples between data processing events.
 * @tparam isConst Specifies if the stride is constant or can be modified during run-time.
 */
template<std::uint64_t stride = 0U, bool isConst = false>
struct Stride {
    static_assert(stride >= 0U, "Stride must be >= 0");

    static constexpr gr::Size_t kStride  = stride;
    static constexpr bool       kIsConst = isConst;
    static constexpr bool       kEnabled = !isConst || (stride > 0U);
};

template<typename T>
concept IsStride = requires {
    T::kStride;
    T::kIsConst;
    T::kEnabled;
} && std::is_base_of_v<Stride<T::kStride, T::kIsConst>, T>;

template<typename T>
using is_stride = std::bool_constant<IsStride<T>>;

static_assert(is_stride<Stride<10, true>>::value);
static_assert(!is_stride<int>::value);

enum class IncompleteFinalUpdateEnum { DROP, PULL_FORWARD, PUSH_BACKWARD };

template<IncompleteFinalUpdateEnum updatePolicy>
struct IncompleteFinalUpdatePolicy {
    static constexpr IncompleteFinalUpdateEnum kIncompleteFinalUpdatePolicy = updatePolicy;
};

template<typename T>
concept IsIncompleteFinalUpdatePolicy = requires { T::kIncompleteFinalUpdatePolicy; } && std::is_base_of_v<IncompleteFinalUpdatePolicy<T::kIncompleteFinalUpdatePolicy>, T>;

template<typename T>
using is_incompleteFinalUpdatePolicy = std::bool_constant<IsIncompleteFinalUpdatePolicy<T>>;

static_assert(is_incompleteFinalUpdatePolicy<IncompleteFinalUpdatePolicy<IncompleteFinalUpdateEnum::DROP>>::value);

enum class UICategory {
    None,        /// No UI contribution (default).
    MenuBar,     /// Global app menu bar items (File/Edit/View…).
    Toolbar,     /// Compact, frequently used actions/toggles.
    StatusBar,   /// Always-visible, low-interaction status readouts.
    Content,     /// Primary viewport output (plots/canvases/dashboards).
    Panel,       /// Secondary panels (inspectors, settings, lists, logs).
    Overlay,     /// Layered HUD over Content (cursors/markers/annotations).
    ContextMenu, /// Right-click / long-press contextual popup menus.
    Dialog,      /// Modal/semi-modal short workflows (export/config/confirm).
    Notification /// Transient non-modal feedback (toast/banner).
};

} // namespace gr

// Compile-time performance override; phased out with C++26 reflection.
namespace gr::meta::detail {
template<>
struct EnumTraits<gr::UICategory> {
    static constexpr std::array<std::pair<gr::UICategory, std::string_view>, 10> entries = {{
        {gr::UICategory::None, "None"},
        {gr::UICategory::MenuBar, "MenuBar"},
        {gr::UICategory::Toolbar, "Toolbar"},
        {gr::UICategory::StatusBar, "StatusBar"},
        {gr::UICategory::Content, "Content"},
        {gr::UICategory::Panel, "Panel"},
        {gr::UICategory::Overlay, "Overlay"},
        {gr::UICategory::ContextMenu, "ContextMenu"},
        {gr::UICategory::Dialog, "Dialog"},
        {gr::UICategory::Notification, "Notification"},
    }};
};
} // namespace gr::meta::detail

namespace gr {

/**
 * @brief Annotates block, indicating that it is drawable and provides a  mandatory `void draw()` method.
 *
 * @tparam category_ ui category where it
 * @tparam toolkit_ specifies the applicable UI toolkit (e.g. 'console', 'ImGui', 'Qt', etc.)
 */
template<UICategory category_, gr::meta::fixed_string toolkit_ = "">
struct Drawable {
    static constexpr UICategory             kCategory = category_;
    static constexpr gr::meta::fixed_string kToolkit  = toolkit_;
};

template<typename T>
concept IsDrawable = requires {
    T::kCategory;
    T::kToolkit;
} && std::is_base_of_v<Drawable<T::kCategory, T::kToolkit>, T>;

template<typename T>
using is_drawable = std::bool_constant<IsDrawable<T>>;

using NotDrawable = Drawable<UICategory::None, "">; // nomen-est-omen
static_assert(is_drawable<NotDrawable>::value);
static_assert(is_drawable<Drawable<UICategory::Content, "console">>::value);
static_assert(!is_drawable<int>::value);

/// the common block outlines, drawn by the application
enum class BlockShape : std::uint8_t { rectangle, circle, triangle, merging, splitting, pill, cylinder, diamond, source, sink };

inline constexpr std::size_t kMaxIconSvgBytes = 4096UZ;

/**
 * one `<svg>` element of the icon allowlist, or empty: the elements svg, g, path, circle, ellipse, rect, line, polyline and polygon;
 * attribute values that are numbers, coordinate lists, keywords, `none`, `currentColor` or the theme placeholders `#1a73e8` and `#d9480f`;
 * the SVG namespace and `gr-` ids; nothing else (no text, style, script, link or external resource), at most kMaxIconSvgBytes;
 * each element closed by its own name, nested at most 16 deep
 */
[[nodiscard]] constexpr bool isInertSvg(std::string_view svg) noexcept {
    using namespace std::string_view_literals;
    using Attribute = std::pair<std::string_view, std::string_view>;
    constexpr std::array       kElements{"svg"sv, "g"sv, "path"sv, "circle"sv, "ellipse"sv, "rect"sv, "line"sv, "polyline"sv, "polygon"sv};
    constexpr std::array       kNumbers{"width"sv, "height"sv, "cx"sv, "cy"sv, "r"sv, "rx"sv, "ry"sv, "x"sv, "y"sv, "x1"sv, "y1"sv, "x2"sv, "y2"sv, "stroke-width"sv, "stroke-miterlimit"sv};
    constexpr std::array       kCoordinateLists{"viewBox"sv, "points"sv, "stroke-dasharray"sv, "d"sv};
    constexpr std::array       kColours{"none"sv, "currentColor"sv, "#1a73e8"sv, "#d9480f"sv};
    constexpr std::array       kKeywords{Attribute{"stroke-linecap", "butt"}, Attribute{"stroke-linecap", "round"}, Attribute{"stroke-linecap", "square"}, Attribute{"stroke-linejoin", "miter"}, Attribute{"stroke-linejoin", "round"}, Attribute{"stroke-linejoin", "bevel"}, Attribute{"fill-rule", "nonzero"}, Attribute{"fill-rule", "evenodd"}, Attribute{"visibility", "hidden"}, Attribute{"visibility", "visible"}};
    constexpr std::string_view kSpace = " \t\r\n";

    const auto consistsOf         = [](std::string_view value, std::string_view allowed) { return value.find_first_not_of(allowed) == std::string_view::npos; };
    const auto isAllowedAttribute = [&](std::string_view key, std::string_view value) {
        if (key == "xmlns") {
            return value == "http://www.w3.org/2000/svg";
        }
        if (key == "id") {
            return value.starts_with("gr-") && value.size() > 3UZ && consistsOf(value.substr(3UZ), "abcdefghijklmnopqrstuvwxyz");
        }
        if (key == "fill" || key == "stroke") {
            return std::ranges::contains(kColours, value);
        }
        if (std::ranges::contains(kNumbers, key)) {
            return !value.empty() && consistsOf(value, "0123456789.-e");
        }
        if (std::ranges::contains(kCoordinateLists, key)) {
            return consistsOf(value, "0123456789.eE,+- MmLlHhVvCcSsQqTtAaZz");
        }
        return std::ranges::contains(kKeywords, Attribute{key, value});
    };

    if (svg.empty()) {
        return true;
    }
    if (svg.size() > kMaxIconSvgBytes || !svg.starts_with("<svg") || !svg.ends_with("</svg>")) {
        return false;
    }
    std::array<std::string_view, 16UZ> openElements{};
    std::size_t                        depth = 0UZ;
    std::string_view                   rest  = svg;
    while (!rest.empty()) {
        const std::size_t open  = rest.find('<');
        const std::size_t close = rest.find('>', open);
        if (open == std::string_view::npos || close == std::string_view::npos || !consistsOf(rest.substr(0UZ, open), kSpace) || (depth == 0UZ && rest.size() != svg.size())) {
            return false;
        }
        std::string_view tag = rest.substr(open + 1UZ, close - open - 1UZ);
        rest.remove_prefix(close + 1UZ);
        const bool isClosing        = tag.starts_with('/');
        const bool isSelfClosing    = tag.ends_with('/');
        tag                         = tag.substr(isClosing ? 1UZ : 0UZ, tag.size() - (isClosing ? 1UZ : 0UZ) - (isSelfClosing ? 1UZ : 0UZ));
        const std::string_view name = tag.substr(0UZ, tag.find_first_of(kSpace));
        if (!std::ranges::contains(kElements, name)) {
            return false;
        }
        tag.remove_prefix(name.size());
        if (isClosing) {
            if (depth == 0UZ || openElements[depth - 1UZ] != name || !consistsOf(tag, kSpace)) {
                return false;
            }
            --depth;
            continue;
        }
        for (std::size_t start = tag.find_first_not_of(kSpace); start != std::string_view::npos; start = tag.find_first_not_of(kSpace)) {
            const std::size_t equals = tag.find("=\"", start);
            const std::size_t end    = equals == std::string_view::npos ? std::string_view::npos : tag.find('"', equals + 2UZ);
            if (start == 0UZ || end == std::string_view::npos || !isAllowedAttribute(tag.substr(start, equals - start), tag.substr(equals + 2UZ, end - equals - 2UZ))) {
                return false;
            }
            tag.remove_prefix(end + 1UZ);
        }
        if (!isSelfClosing) {
            if (depth == openElements.size()) {
                return false;
            }
            openElements[depth++] = name;
        }
    }
    return depth == 0UZ;
}

[[nodiscard]] constexpr bool isSquareGlyph(std::string_view svg) noexcept { return svg.empty() || svg.substr(0UZ, svg.find('>')).contains(R"(viewBox="6 6 36 36")"); }

[[nodiscard]] constexpr bool isBlockOutline(BlockShape) noexcept { return true; }

template<std::size_t N>
[[nodiscard]] constexpr bool isBlockOutline(const gr::meta::fixed_string<N>& svg) noexcept {
    return N > 0UZ && isInertSvg(svg.view());
}

/**
 * the default icon of a block in a graph editor, carried by the registry entry of the block's type, its plugin metadata and its serialised block data:
 * `glyph` an SVG the application centres in the outline's symbol box (empty: none);
 * `outline` a common `BlockShape`, or the block's own SVG carrying the outline and its port layout (`gr-layout`);
 * `using Icon = gr::BlockIcon<gr::glyph::kSum, gr::BlockShape::circle>;`
 */
template<gr::meta::fixed_string glyph = "", auto outline = BlockShape::rectangle>
struct BlockIcon {
    static_assert(isInertSvg(glyph.view()), "a glyph is one inert <svg> element (see gr::isInertSvg), or empty");
    static_assert(isSquareGlyph(glyph.view()), R"(a glyph has viewBox="6 6 36 36", the square inside the 48 × 48 outline frame)");
    static_assert(isBlockOutline(outline), "an outline is a gr::BlockShape or one inert <svg> element (see gr::isInertSvg)");
    static constexpr gr::meta::fixed_string kGlyph   = glyph;
    static constexpr auto                   kOutline = outline;
};

/**
 * @brief Annotates templated block, indicating which port data types are supported.
 */
template<typename... Ts>
struct SupportedTypes {};

template<typename T>
struct is_supported_types : std::false_type {};

template<typename... Ts>
struct is_supported_types<SupportedTypes<Ts...>> : std::true_type {};

using DefaultSupportedTypes = SupportedTypes<>;

static_assert(gr::meta::is_instantiation_of<DefaultSupportedTypes, SupportedTypes>);
static_assert(gr::meta::is_instantiation_of<SupportedTypes<float, double>, SupportedTypes>);

/**
 * @brief Represents limits and optional validation for an Annotated<..> type.
 *
 * The `Limits` structure defines lower and upper bounds for a value of type `T`.
 * Additionally, it allows for an optional custom validation function to be provided.
 * This function should take a value of type `T` and return a `bool`, indicating
 * whether the value passes the custom validation or not.
 *
 * Example:
 * ```
 * Annotated<float, "example float", Visible, Limits<0.f, 1024.f>>             exampleVar1;
 * // or:
 * constexpr auto isPowerOfTwo = [](const int &val) { return val > 0 && (val & (val - 1)) == 0; };
 * Annotated<float, "example float", Visible, Limits<0.f, 1024.f, isPowerOfTwo>> exampleVar2;
 * // or:
 * Annotated<float, "example float", Visible, Limits<0.f, 1024.f, [](const int &val) { return val > 0 && (val & (val - 1)) == 0; }>> exampleVar2;
 * ```
 */
template<auto LowerLimit, decltype(LowerLimit) UpperLimit, auto Validator = nullptr>
requires(requires(decltype(Validator) f, decltype(LowerLimit) v) {
    { f(v) } -> std::same_as<bool>;
} || Validator == nullptr)
struct Limits {
    using ValueType                                    = decltype(LowerLimit);
    static constexpr ValueType           MinRange      = LowerLimit;
    static constexpr ValueType           MaxRange      = UpperLimit;
    static constexpr decltype(Validator) ValidatorFunc = Validator;

    static constexpr bool validate(const ValueType& value) noexcept {
        if constexpr (LowerLimit == UpperLimit) { // ignore range checks
            if constexpr (Validator != nullptr) {
#if __cpp_exceptions
                try {
                    return Validator(value);
                } catch (...) {
                    return false;
                }
#else
                return Validator(value);
#endif
            } else {
                return true; // if no validator and limits are same, return true by default
            }
        }
        if constexpr (Validator != nullptr) {
#if __cpp_exceptions
            try {
                return value >= LowerLimit && value <= UpperLimit && Validator(value);
            } catch (...) {
                return false;
            }
#else
            return value >= LowerLimit && value <= UpperLimit && Validator(value);
#endif
        } else {
            return value >= LowerLimit && value <= UpperLimit;
        }
        return true;
    }
};

template<typename T>
struct is_limits : std::false_type {};

template<auto LowerLimit, decltype(LowerLimit) UpperLimit, auto Validator>
struct is_limits<Limits<LowerLimit, UpperLimit, Validator>> : std::true_type {};

template<typename T>
concept Limit = is_limits<T>::value;

using EmptyLimit = Limits<0, 0>; // nomen-est-omen

static_assert(Limit<EmptyLimit>);

/**
 * A value of type T that carries its description, documentation, unit, limits and visibility as template parameters;
 * converts to and from T, and `validate_and_set` rejects a value outside its `Limits`.
 * A setting that carries a DefaultTag is declared through its alias: `gr::SampleRate sample_rate;`.
 */
template<typename T, gr::meta::fixed_string description_ = "", typename... Arguments>
struct Annotated {
    using value_type = T;
    using LimitType  = typename gr::meta::typelist<Arguments...>::template find_or_default<is_limits, EmptyLimit>;
    T value;

    Annotated() = default;

    template<typename U>
    requires std::constructible_from<T, U> && (!std::same_as<std::remove_cvref_t<U>, Annotated>)
    explicit(false) Annotated(U&& input) noexcept(std::is_nothrow_constructible_v<T, U>) : value(static_cast<T>(std::forward<U>(input))) {}

    template<typename U>
    requires std::assignable_from<T&, U>
    Annotated& operator=(U&& input) noexcept(std::is_nothrow_assignable_v<T, U>) {
        value = static_cast<T>(std::forward<U>(input));
        return *this;
    }

    inline explicit(false) constexpr operator T&() noexcept { return value; }

    inline explicit(false) constexpr operator const T&() const noexcept { return value; }

    constexpr bool operator==(const Annotated& other) const noexcept { return value == other.value; }

    template<typename U>
    constexpr bool operator==(const U& other) const noexcept {
        if constexpr (requires { other.value; }) {
            return value == other.value;
        } else if constexpr (std::is_convertible_v<const T&, std::string_view> && std::is_convertible_v<const U&, std::string_view>) {
            return std::string_view(value) == std::string_view(other);
        } else {
            return value == other;
        }
    }

    template<typename U>
    requires std::is_same_v<std::remove_cvref_t<U>, T>
    [[nodiscard]] constexpr bool validate_and_set(U&& value_) {
        if constexpr (std::is_same_v<LimitType, EmptyLimit>) {
            value = std::forward<U>(value_);
            return true;
        } else {
            if (LimitType::validate(static_cast<typename LimitType::ValueType>(value_))) { // N.B. implicit casting needed until clang supports floats as NTTPs
                value = std::forward<U>(value_);
                return true;
            } else {
                return false;
            }
        }
    }

    [[nodiscard]] constexpr bool validate_and_set(std::string_view sv)
    requires(std::is_same_v<T, std::string> || std::is_same_v<T, std::pmr::string>)
    {
        if constexpr (std::is_same_v<LimitType, EmptyLimit>) {
            value.assign(sv);
            return true;
        } else {
            if (LimitType::validate(static_cast<typename LimitType::ValueType>(T{sv}))) {
                value.assign(sv);
                return true;
            } else {
                return false;
            }
        }
    }

    operator std::string_view() const noexcept
    requires(std::is_same_v<T, std::string> || std::is_same_v<T, std::pmr::string>)
    {
        return std::string_view(value);
    }

    // meta-information
    inline static constexpr std::string_view description() noexcept { return std::string_view{description_}; }

    inline static constexpr std::string_view documentation() noexcept {
        using Documentation = typename gr::meta::typelist<Arguments...>::template find_or_default<is_doc, EmptyDoc>;
        return std::string_view{Documentation::value};
    }

    inline static constexpr std::string_view unit() noexcept {
        using PhysicalUnit = typename gr::meta::typelist<Arguments...>::template find_or_default<is_unit, EmptyUnit>;
        return std::string_view{PhysicalUnit::value};
    }

    inline static constexpr bool visible() noexcept { return gr::meta::typelist<Arguments...>::template contains<Visible>; }

    // forwarding member functions
    template<typename... Args>
    constexpr auto operator()(Args&&... args) -> decltype(auto) {
        return value(std::forward<Args>(args)...);
    }

    template<typename... Args>
    constexpr auto operator()(Args&&... args) const -> decltype(auto) {
        return value(std::forward<Args>(args)...);
    }

    template<typename Arg>
    constexpr auto operator[](Arg&& arg) -> decltype(auto) {
        return value[std::forward<Arg>(arg)];
    }

    template<typename Arg>
    constexpr auto operator[](Arg&& arg) const -> decltype(auto) {
        return value[std::forward<Arg>(arg)];
    }

    template<typename Arg>
    constexpr auto operator->*(Arg&& arg) -> decltype(auto) {
        return value.*std::forward<Arg>(arg);
    }

    template<typename Arg>
    constexpr auto operator->*(Arg&& arg) const -> decltype(auto) {
        return value.*std::forward<Arg>(arg);
    }

    constexpr T*       operator->() noexcept { return &value; }
    constexpr const T* operator->() const noexcept { return &value; }
};

template<typename T, gr::meta::fixed_string description = "", typename... Arguments>
using A = Annotated<T, description, Arguments...>;

template<typename T>
struct is_annotated : std::false_type {};

template<typename T, gr::meta::fixed_string str, typename... Args>
struct is_annotated<gr::Annotated<T, str, Args...>> : std::true_type {};

template<typename T>
concept AnnotatedType = is_annotated<T>::value;

template<typename T>
struct unwrap_if_wrapped {
    using type = T;
};

template<typename U, gr::meta::fixed_string str, typename... Args>
struct unwrap_if_wrapped<gr::Annotated<U, str, Args...>> {
    using type = U;
};

/**
 * @brief A type trait class that extracts the underlying type `T` from an `Annotated` instance.
 * If the given type is not an `Annotated`, it returns the type itself.
 */
template<typename T>
using unwrap_if_wrapped_t = typename unwrap_if_wrapped<T>::type;

} // namespace gr

template<typename... Ts>
struct gr::meta::typelist<gr::SupportedTypes<Ts...>> : gr::meta::typelist<Ts...> {};

template<typename T, gr::meta::fixed_string description, typename... Arguments>
struct std::formatter<gr::Annotated<T, description, Arguments...>> {
    using Type = std::remove_const_t<T>;
    std::formatter<Type> value_formatter;

    template<typename FormatContext>
    constexpr auto parse(FormatContext& ctx) {
        return value_formatter.parse(ctx);
    }

    template<typename FormatContext>
    constexpr auto format(const gr::Annotated<T, description, Arguments...>& annotated, FormatContext& ctx) const {
        return value_formatter.format(annotated.value, ctx);
    }
};

namespace gr {
template<typename T, gr::meta::fixed_string description, typename... Arguments>
void appendText(std::string& out, const Annotated<T, description, Arguments...>& annotated) {
    using gr::appendText;
    appendText(out, annotated.value);
}

template<typename T, gr::meta::fixed_string description, typename... Arguments>
inline std::ostream& operator<<(std::ostream& os, const gr::Annotated<T, description, Arguments...>& v) {
    // TODO: add switch for printing only brief and/or meta-information
    return os << std::format("{}", v.value);
}
} // namespace gr

#endif // GNURADIO_ANNOTATED_HPP
