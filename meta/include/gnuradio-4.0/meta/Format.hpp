#ifndef GNURADIO_META_FORMAT_HPP
#define GNURADIO_META_FORMAT_HPP

#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <format>
#include <iterator>
#include <memory>
#include <print>
#include <ranges>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <gnuradio-4.0/meta/reflection.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

namespace gr {

// The formatting front of library code: `std::format` syntax, checked at compile time in every build.
// Hosted builds forward to `std::vformat_to` and `std::print`; `EMBEDDED` builds render each `{…}` in order through
// `appendText`, ignore format specifiers, and so link neither the `std::format` machinery nor `std::locale`.
// A custom type prints under `EMBEDDED` through `void appendText(std::string&, const T&)`, found by argument-dependent lookup.
//   gr::formatTo(text, "{} of {}", count, name);

// the text `std::format("{}", value)` gives, for the kinds the standard formats and GR4's ranges, pairs and enums
inline void appendText(std::string& out, std::string_view text) { out.append(text); }
inline void appendText(std::string& out, const char* text) { out.append(text); }
inline void appendText(std::string& out, bool value) { out.append(value ? "true" : "false"); }
inline void appendText(std::string& out, char value) { out.push_back(value); }

namespace detail {
// 64 characters hold the longest shortest round-trip form (a negative long double near its minimum is under 50)
template<typename TString, typename T, typename... TForm> // TForm: an integer base, or a chars_format and a precision
void appendChars(TString& out, T value, TForm... form) {
    std::array<char, 64UZ> digits;
    out.append(digits.data(), std::to_chars(digits.data(), digits.data() + digits.size(), value, form...).ptr);
}
} // namespace detail

inline void appendText(std::string& out, const void* pointer) {
    out.append("0x");
    detail::appendChars(out, reinterpret_cast<std::uintptr_t>(pointer), 16);
}

template<typename T>
requires std::integral<T> || std::floating_point<T>
void appendText(std::string& out, T value) {
    detail::appendChars(out, value);
}

// the text of GR4's `std::formatter<std::complex<T>>` default form: `{:g}`, or `({:g}{:+g}i)` with an imaginary part
template<std::floating_point T>
void appendText(std::string& out, const std::complex<T>& value) {
    constexpr int kGeneralPrecision = 6; // `{:g}`'s default
    auto          appendGeneral     = [&out](T part) { detail::appendChars(out, part, std::chars_format::general, kGeneralPrecision); };
    if (value.imag() == T{0}) {
        appendGeneral(value.real());
        return;
    }
    out.push_back('(');
    appendGeneral(value.real());
    if (!std::signbit(value.imag())) {
        out.push_back('+');
    }
    appendGeneral(value.imag());
    out.append("i)");
}

template<typename E>
requires std::is_enum_v<E>
void appendText(std::string& out, E value) {
    if (const std::optional<std::string_view> name = meta::enumName(value)) {
        out.append(*name);
    } else {
        appendText(out, std::to_underlying(value));
    }
}

inline void appendText(std::string& out, const std::source_location& location) { out.append(location.file_name()); }

// declared ahead, as the elements of std types reach them by ordinary lookup only (a map of vectors: pair, then range)
template<typename TFirst, typename TSecond>
void appendText(std::string& out, const std::pair<TFirst, TSecond>& pair);
template<typename T, typename E>
requires(!std::is_void_v<T>)
void appendText(std::string& out, const std::expected<T, E>& result);
template<std::ranges::input_range R>
requires(!meta::string_like<std::remove_cvref_t<R>>)
void appendText(std::string& out, const R& range);

template<typename TFirst, typename TSecond>
void appendText(std::string& out, const std::pair<TFirst, TSecond>& pair) {
    out.push_back('(');
    appendText(out, pair.first);
    out.append(", ");
    appendText(out, pair.second);
    out.push_back(')');
}

// the text of GR4's `std::formatter<std::expected<T, E>>`
template<typename T, typename E>
requires(!std::is_void_v<T>)
void appendText(std::string& out, const std::expected<T, E>& result) {
    if (result.has_value()) {
        out.append("<std::expected-value: ");
        appendText(out, result.value());
    } else {
        out.append("<std::unexpected: ");
        appendText(out, result.error());
    }
    out.push_back('>');
}

template<std::ranges::input_range R>
requires(!meta::string_like<std::remove_cvref_t<R>>)
void appendText(std::string& out, const R& range) {
    out.push_back('[');
    std::string_view separator;
    for (const auto& element : range) {
        out.append(separator);
        appendText(out, element);
        separator = ", ";
    }
    out.push_back(']');
}

namespace detail {
template<typename T>
concept TextAppendable = requires(std::string& out, const T& value) { appendText(out, value); };

struct FormatArg {
    const void* object;
    void (*append)(std::string& out, const void* object);
};

template<typename T>
void appendErased(std::string& out, const void* object) {
    static_assert(TextAppendable<T>, "no `void appendText(std::string&, const T&)` for this argument type: declare one beside the type, so `EMBEDDED` builds can print it");
    appendText(out, *static_cast<const T*>(object));
}

// appends `fmt` with its `{…}` fields replaced by `appendArg(out, index)`, in order or by an explicit index (`{1}`),
// specifiers ignored; a nested `{}` (a dynamic width or precision) consumes its argument unprinted; `{{` and `}}` are
// literal braces; a field without an argument prints `<missing>`
template<typename TString, typename TAppendArg>
void renderFields(TString& out, std::string_view fmt, std::size_t nArgs, TAppendArg appendArg) {
    std::size_t nextArg = 0UZ;
    while (!fmt.empty()) {
        const std::size_t brace = fmt.find_first_of("{}");
        out.append(fmt.substr(0UZ, brace));
        if (brace == std::string_view::npos) {
            return;
        }
        if (const bool doubled = brace + 1UZ < fmt.size() && fmt[brace + 1UZ] == fmt[brace]; doubled || fmt[brace] == '}') {
            out.push_back(fmt[brace]);
            fmt.remove_prefix(brace + (doubled ? 2UZ : 1UZ));
            continue;
        }
        std::size_t close  = brace + 1UZ;
        std::size_t depth  = 0UZ; // of nested fields
        std::size_t nested = 0UZ;
        for (; close < fmt.size() && (fmt[close] != '}' || depth > 0UZ); ++close) {
            if (fmt[close] == '{') {
                ++depth;
                ++nested;
            } else if (fmt[close] == '}') {
                --depth;
            }
        }
        std::size_t index   = nextArg;
        const auto  parsed  = std::from_chars(fmt.data() + brace + 1UZ, fmt.data() + close, index);
        const bool  indexed = parsed.ptr != fmt.data() + brace + 1UZ;
        if (index < nArgs) {
            appendArg(out, index);
        } else {
            out.append("<missing>");
        }
        if (!indexed) {
            nextArg += 1UZ + nested;
        }
        fmt.remove_prefix(std::min(close + 1UZ, fmt.size()));
    }
}

inline void renderFields(std::string& out, std::string_view fmt, std::span<const FormatArg> args) {
    renderFields(out, fmt, args.size(), [args](std::string& text, std::size_t index) { args[index].append(text, args[index].object); });
}

// the argument `index` of `args`, appended to a string with its own allocator (a `std::pmr::string` block name) without a
// temporary: strings and numbers only
template<typename TString, typename... Args>
void appendPlainArg(TString& out, std::size_t index, const Args&... args) {
    std::size_t argIndex       = 0UZ;
    auto        appendSelected = [&out, index, &argIndex]<typename T>(const T& value) {
        if (argIndex++ != index) {
            return;
        }
        if constexpr (std::convertible_to<const T&, std::string_view>) {
            out.append(std::string_view(value));
        } else {
            static_assert(std::integral<T> || std::floating_point<T>, "a string with its own allocator takes only strings and numbers");
            appendChars(out, value);
        }
    };
    (appendSelected(args), ...);
}
} // namespace detail

#if defined(EMBEDDED)
using FormatArgs = std::span<const detail::FormatArg>;
#else
using FormatArgs = std::format_args;
#endif

/// the arguments of one formatting call; the result refers to `args` and must not outlive the full expression
template<typename... Args>
[[nodiscard]] auto makeFormatArgs(Args&... args) {
#if defined(EMBEDDED)
    return std::array<detail::FormatArg, sizeof...(Args)>{detail::FormatArg{std::addressof(args), &detail::appendErased<std::remove_cvref_t<Args>>}...};
#else
    return std::make_format_args(args...); // NOSONAR(cpp:S6493): `Args&` binds lvalues only, and every caller passes the result into one call
#endif
}

/// appends `fmt` rendered with `args`; hosted builds throw `std::format_error` on an argument that does not fit its field
inline void vformatTo(std::string& out, std::string_view fmt, FormatArgs args) {
#if defined(EMBEDDED)
    detail::renderFields(out, fmt, args);
#else
    std::vformat_to(std::back_inserter(out), fmt, args);
#endif
}

template<typename TAllocator, typename... Args>
void formatTo(std::basic_string<char, std::char_traits<char>, TAllocator>& out, std::format_string<Args...> fmt, Args&&... args) {
    if constexpr (std::same_as<TAllocator, std::allocator<char>>) {
        vformatTo(out, fmt.get(), makeFormatArgs(args...));
    } else { // e.g. a `std::pmr::string` block name, which allocates through its own resource only
#if defined(EMBEDDED)
        detail::renderFields(out, fmt.get(), sizeof...(Args), [&args...](auto& text, std::size_t index) { detail::appendPlainArg(text, index, args...); });
#else
        std::vformat_to(std::back_inserter(out), fmt.get(), std::make_format_args(args...));
#endif
    }
}

template<typename... Args>
[[nodiscard]] std::string format(std::format_string<Args...> fmt, Args&&... args) {
    std::string out;
    vformatTo(out, fmt.get(), makeFormatArgs(args...));
    return out;
}

#if defined(EMBEDDED)
namespace detail {
inline void writeRendered(std::FILE* stream, std::string_view fmt, FormatArgs args, std::string_view lineEnd) {
    std::string text;
    vformatTo(text, fmt, args);
    text.append(lineEnd);
    std::fwrite(text.data(), 1UZ, text.size(), stream);
}
} // namespace detail
#endif

template<typename... Args>
void print(std::FILE* stream, std::format_string<Args...> fmt, Args&&... args) {
#if defined(EMBEDDED)
    detail::writeRendered(stream, fmt.get(), makeFormatArgs(args...), "");
#else
    std::print(stream, fmt, std::forward<Args>(args)...);
#endif
}

template<typename... Args>
void println(std::FILE* stream, std::format_string<Args...> fmt, Args&&... args) {
#if defined(EMBEDDED)
    detail::writeRendered(stream, fmt.get(), makeFormatArgs(args...), "\n");
#else
    std::println(stream, fmt, std::forward<Args>(args)...);
#endif
}

template<typename... Args>
void print(std::format_string<Args...> fmt, Args&&... args) {
    gr::print(stdout, fmt, std::forward<Args>(args)...);
}

template<typename... Args>
void println(std::format_string<Args...> fmt, Args&&... args) {
    gr::println(stdout, fmt, std::forward<Args>(args)...);
}

} // namespace gr

#endif // GNURADIO_META_FORMAT_HPP
