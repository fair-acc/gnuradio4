#ifndef GNURADIO_YAML_PMT_HPP
#define GNURADIO_YAML_PMT_HPP

#include <algorithm>
#include <cassert>
#include <cctype>
#include <charconv>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <format>
#include <iomanip>
#include <list>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/Value.hpp>
#include <gnuradio-4.0/ValueHelper.hpp>

namespace gr::pmt::yaml {

enum class TypeTagMode {
    None, /// do not set !!<type>
    Auto  /// set !!<type> type-tags explicitely
};

struct ParseError {
    std::size_t line   = std::numeric_limits<std::size_t>::max();
    std::size_t column = std::numeric_limits<std::size_t>::max();
    std::string message;
};

namespace detail {

inline constexpr auto value_construct = [](const auto& value) { return pmt::Value(value); };

template<typename T>
struct is_complex : std::false_type {};

template<typename T>
struct is_complex<std::complex<T>> : std::true_type {};

template<typename T>
constexpr bool is_complex_v = is_complex<T>::value;

// serialization

inline std::string escapeString(std::string_view str, bool escapeForQuotedString) {
    std::string result;
    result.reserve(2 * str.size());
    for (char c : str) {
        if (c == '"' && escapeForQuotedString) {
            result.append("\\\"");
        } else if (c == '\n' && escapeForQuotedString) {
            result.append("\\n");
        } else if (c == '\\' && escapeForQuotedString) {
            result.append("\\\\");
        } else if (c == '\t' && escapeForQuotedString) {
            result.append("\\t");
        } else if (c == '\r' && escapeForQuotedString) {
            result.append("\\r");
        } else if (c == '\b') {
            result.append("\\b");
        } else if (std::iscntrl(static_cast<unsigned char>(c)) && c != '\n') {
            result.append(std::format("\\x{:02x}", static_cast<unsigned char>(c)));
        } else {
            result.push_back(c);
        }
    }
    return result;
}

inline constexpr bool isIgnorableLine(std::string_view line) {
    if (line.empty()) {
        return true; // empty line
    }
    auto it = std::ranges::find_if_not(line, [](char c) { // skip leading whitespace
        return std::isspace(static_cast<unsigned char>(c)) || std::iscntrl(static_cast<unsigned char>(c));
    });
    return it == line.end() || *it == '#'; // nothing remains or the first non-space char is '#'
}

inline constexpr std::string_view trim(std::string_view sv) {
    auto first = std::ranges::find_if_not(sv, isspace);
    auto last  = std::ranges::find_if_not(sv | std::views::reverse, isspace).base();
    return sv.substr(static_cast<std::size_t>(first - sv.begin()), static_cast<std::size_t>(last - first));
}

inline constexpr std::string_view stripComment(std::string_view sv) {
    if (std::size_t hash = sv.find('#'); hash != std::string_view::npos) {
        return sv.substr(0, hash);
    }
    return sv;
}

inline constexpr std::string_view trimAndStripComment(std::string_view sv) { return trim(stripComment(sv)); }

inline void indent(std::ostream& os, int level) { os << std::setw(level * 2) << std::setfill(' ') << ""; }

template<TypeTagMode tagMode = TypeTagMode::Auto>
void serialize(std::ostream& os, const pmt::ValueView& value, int level = 0);

template<TypeTagMode tagMode>
inline void serializeString(std::ostream& os, std::string_view value, int level, bool useMultiline = false) noexcept {
    if (useMultiline) {
        const bool endsWithNewline = value.ends_with('\n');
        os << "|";
        if (!endsWithNewline) {
            os << "-";
        }
        os << "\n";
        std::istringstream stream(std::string(value.data(), value.size()));

        std::string line;
        while (std::getline(stream, line)) {
            indent(os, level + 1); // increase indentation for multi-line content
            os << escapeString(line, false) << "\n";
        }
    } else {
        if constexpr (tagMode == TypeTagMode::Auto) {
            os << std::format("\"{}\"\n", escapeString(value, true));
        } else {
            auto       isSpace      = [](char c) { return std::isspace(static_cast<unsigned char>(c)); };
            const bool quotesNeeded = !value.empty() && (isSpace(value.front()) || isSpace(value.back()));
            if (quotesNeeded) {
                os << std::format("\"{}\"\n", escapeString(value, true));
            } else {
                os << std::format("{}\n", escapeString(value, true));
            }
        }
    }
}

template<typename T>
constexpr std::string_view tag_for_type() noexcept {
    if constexpr (std::is_same_v<T, std::monostate>) {
        return "!!null";
    } else if constexpr (std::is_same_v<T, bool>) {
        return "!!bool";
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        return "!!uint8";
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
        return "!!uint16";
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        return "!!uint32";
    } else if constexpr (std::is_same_v<T, std::uint64_t>) {
        return "!!uint64";
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        return "!!int8";
    } else if constexpr (std::is_same_v<T, std::int16_t>) {
        return "!!int16";
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return "!!int32";
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
        return "!!int64";
    } else if constexpr (std::is_same_v<T, float>) {
        return "!!float32";
    } else if constexpr (std::is_same_v<T, double>) {
        return "!!float64";
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return "!!complex32";
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        return "!!complex64";
    } else if constexpr (std::is_same_v<T, std::string>) {
        return "!!str";
    } else {
        return "";
    }
}

template<TypeTagMode tagMode>
void serialize(std::ostream& os, const pmt::ValueView& var, int level) {
    gr::pmt::ValueVisitor([&os, level]<typename T>(const T& value) {
        if constexpr (tagMode == TypeTagMode::Auto && !std::is_same_v<T, pmt::ValueMap>) {
            if constexpr (!std::is_same_v<T, std::string> && !std::is_same_v<T, std::string_view> && !std::is_same_v<T, std::pmr::string> && std::ranges::random_access_range<T>) {
                os << tag_for_type<typename T::value_type>();
            } else {
                os << tag_for_type<T>() << " ";
            }
        }
        if constexpr (std::same_as<T, std::monostate>) {
            os << "null\n";
        } else if constexpr (std::same_as<T, bool>) {
            os << (value ? "true" : "false") << "\n";
        } else if constexpr (std::is_integral_v<T>) {
            if constexpr (sizeof(T) == 1) {
                // write uint8_t and int8_t as integer, not char
                os << static_cast<int>(value) << "\n";
            } else {
                os << value << "\n";
            }
        } else if constexpr (std::is_floating_point_v<T>) {
            if (std::isnan(value)) {
                os << ".nan\n";
            } else if (std::isinf(value)) {
                os << (value < 0 ? "-.inf" : ".inf") << "\n";
            } else {
                os << value << "\n";
            }
        } else if constexpr (is_complex_v<T>) {
            os << "(" << value.real() << "," << value.imag() << ")\n";
        } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view> || std::is_same_v<T, std::pmr::string>) {
            // Use multiline for strings containing newlines and printable characters only
            bool multiline = value.contains('\n') && std::ranges::all_of(value, [](unsigned char c) { return std::isprint(c) || c == '\n'; });
            serializeString<tagMode>(os, value, level, multiline);
        } else if constexpr (std::same_as<T, pmt::ValueMap>) {
            // flow-style formatting
            if (value.empty()) {
                os << " {}\n";
                return;
            }
            // block-style formatting
            os << "\n";
            for (const auto& [key, val] : value) {
                // Iter yields key as `const char*` for ValueMap (NUL-terminated alloc-free pointer
                // into the blob); for std::pmr::unordered_map etc. keys are pmr::string. Bind to a
                // string_view to handle both shapes uniformly.
                const std::string_view keySv{key};
                indent(os, level + 1);
                if (keySv.contains(':') || !std::ranges::all_of(keySv, ::isprint)) {
                    os << std::format("\"{}\": ", escapeString(keySv, true));
                } else {
                    os << keySv << ": ";
                }
                serialize<tagMode>(os, val, level + 1);
            }
        } else if constexpr (std::ranges::random_access_range<T>) {
            // flow-style formatting
            if (value.empty()) {
                os << " []\n";
                return;
            }
            if constexpr (gr::is_tensor<T> && !std::is_same_v<typename T::value_type, bool>) {
                if (value.rank() > 1UZ) { // one nested block list per leading index, the element tag on the outer list only
                    os << "\n";
                    const std::size_t              rowSize = value.size() / value.extent(0UZ);
                    const std::vector<std::size_t> rowExtents(value.extents().begin() + 1, value.extents().end());
                    for (std::size_t i = 0UZ; i < value.extent(0UZ); ++i) {
                        Tensor<typename T::value_type> row(gr::extents_from, rowExtents);
                        std::copy_n(value.data() + i * rowSize, rowSize, row.data());
                        indent(os, level + 1);
                        os << "- ";
                        serialize<TypeTagMode::None>(os, pmt::Value(row), level + 1);
                    }
                    return;
                }
            }
            constexpr TypeTagMode childTagMode = tagMode == TypeTagMode::Auto ? std::is_same_v<typename T::value_type, pmt::Value> ? TypeTagMode::Auto : TypeTagMode::None : tagMode;
            const auto            oneLine      = [&value, level] -> std::optional<std::string> {
                constexpr std::size_t kMaxOneLineListCharacters = 120UZ;
                std::string           line                      = "[";
                for (const auto& item : value) {
                    const pmt::Value element(item);
                    if (element.is_map()) {
                        return std::nullopt;
                    }
                    std::ostringstream itemStream;
                    serialize<childTagMode>(itemStream, element, level + 1);
                    const std::string_view itemText     = trim(itemStream.view());
                    const bool             alwaysQuoted = childTagMode == TypeTagMode::Auto && element.is_string();
                    const bool             safeInFlow   = element.is_tensor() || alwaysQuoted || itemText.find_first_of(",[]{}\"'") == std::string_view::npos; // YAML 1.2 §7.4: flow indicators end a plain scalar
                    if (itemText.empty() || itemText.contains('\n') || !safeInFlow) {
                        return std::nullopt;
                    }
                    line.append(line.size() > 1UZ ? ", " : "").append(itemText);
                    if (line.size() >= kMaxOneLineListCharacters) {
                        return std::nullopt;
                    }
                }
                return line.append("]");
            };
            if (const std::optional<std::string> line = oneLine()) {
                const bool tagged = tagMode == TypeTagMode::Auto && !tag_for_type<typename T::value_type>().empty();
                os << (tagged ? " " : "") << *line << "\n";
                return;
            }
            os << "\n";
            for (const auto& item : value) {
                indent(os, level + 1);
                os << "- ";
                serialize<childTagMode>(os, pmt::Value(item), level + 1);
            }
        }
    }).visit(var);
}

// deserialization

struct ValueParseError {
    std::size_t offset;
    std::string message;
};

struct ParseContext {
    std::span<const std::string_view> lines;
    std::size_t                       lineIdx   = 0;
    std::size_t                       columnIdx = 0;

    std::string_view currentLine() { return lineIdx < lines.size() ? lines[lineIdx] : std::string_view{}; }

    bool documentStart() const { return lineIdx == 0 && columnIdx == 0; }

    bool startsWith(std::string_view sv) const {
        if (atEndOfLine()) {
            return false;
        }
        return lines[lineIdx].substr(columnIdx).starts_with(sv);
    }

    bool startsWithToken(std::string_view sv) const {
        if (atEndOfLine()) {
            return false;
        }
        if (columnIdx + sv.size() < lines[lineIdx].size() && !std::isspace(static_cast<unsigned char>(lines[lineIdx][columnIdx + sv.size()]))) {
            return false;
        }
        return lines[lineIdx].substr(columnIdx).starts_with(sv);
    }

    bool startsWith(char c) const {
        if (atEndOfLine()) {
            return false;
        }
        return lines[lineIdx][columnIdx] == c;
    }

    bool consumeIfStartsWith(std::string_view sv) {
        if (startsWith(sv)) {
            consume(sv.size());
            return true;
        }
        return false;
    }

    bool consumeIfStartsWith(char c) {
        if (startsWith(c)) {
            consume(1);
            return true;
        }
        return false;
    }

    bool consumeIfStartsWithToken(std::string_view sv) {
        if (startsWithToken(sv)) {
            consume(sv.size());
            return true;
        }
        return false;
    }

    char front() const {
        assert(lineIdx < lines.size());
        assert(columnIdx < lines[lineIdx].size());
        return lines[lineIdx][columnIdx];
    }

    void skipToNextLine() {
        if (lineIdx < lines.size()) {
            ++lineIdx;
            columnIdx = 0;
        }
    }

    void consume(std::size_t n) {
        columnIdx += n;
        assert(columnIdx <= lines[lineIdx].size());
    }

    void consumeSpaces() {
        if (atEndOfDocument() || atEndOfLine()) {
            return;
        }
        const std::size_t nextNonSpace = lines[lineIdx].find_first_not_of(' ', columnIdx);
        if (nextNonSpace != std::string_view::npos) {
            columnIdx = nextNonSpace;
        } else {
            columnIdx = lines[lineIdx].size();
        }
    }

    void consumeWhitespaceAndComments() {
        while (!atEndOfDocument()) {
            consumeSpaces();
            if (!atEndOfLine() && front() != '#') {
                break;
            }
            skipToNextLine();
        }
    }

    std::string_view remainingLine() const { return atEndOfLine() ? std::string_view{} : lines[lineIdx].substr(columnIdx); }

    bool atEndOfLine() const { return atEndOfDocument() || columnIdx == lines[lineIdx].size(); }

    bool atEndOfDocument() const { return lineIdx == lines.size(); }

    std::size_t currentIndent(std::string_view indentChars = " ") const { return lines[lineIdx].find_first_not_of(indentChars); }

    ParseError makeError(std::string message) const { return {.line = lineIdx + 1, .column = columnIdx + 1, .message = std::move(message)}; }

    ParseError makeErrorAtColumn(std::string message, std::size_t colIdx) const { return {.line = lineIdx + 1, .column = colIdx + 1, .message = std::move(message)}; }

    ParseError makeError(ValueParseError error) const { return {.line = lineIdx + 1, .column = columnIdx + 1 + error.offset, .message = std::move(error.message)}; }
};

inline std::vector<std::string_view> split(std::string_view str, std::string_view separator = "\n") {
    std::vector<std::string_view> lines;

    std::size_t start = 0;
    while (start < str.size()) {
        std::size_t end = str.find(separator, start);
        if (end == std::string_view::npos) {
            end = str.size();
        }
        std::string_view line = str.substr(start, end - start);
        lines.emplace_back(line);
        start = end + separator.size();
    }
    return lines;
}

template<typename R, template<typename> class Fnc, typename... Args>
R applyTag(std::string_view tag, Args&&... args) {
    if (tag == "!!bool") {
        return Fnc<bool>{}(std::forward<Args>(args)...);
    } else if (tag == "!!int8") {
        return Fnc<int8_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!int16") {
        return Fnc<int16_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!int32") {
        return Fnc<int32_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!int64") {
        return Fnc<int64_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!uint8") {
        return Fnc<uint8_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!uint16") {
        return Fnc<uint16_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!uint32") {
        return Fnc<uint32_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!uint64") {
        return Fnc<uint64_t>{}(std::forward<Args>(args)...);
    } else if (tag == "!!float32") {
        return Fnc<float>{}(std::forward<Args>(args)...);
    } else if (tag == "!!float64") {
        return Fnc<double>{}(std::forward<Args>(args)...);
    } else if (tag == "!!complex32") {
        return Fnc<std::complex<float>>{}(std::forward<Args>(args)...);
    } else if (tag == "!!complex64") {
        return Fnc<std::complex<double>>{}(std::forward<Args>(args)...);
    } else if (tag == "!!str") {
        return Fnc<std::string>{}(std::forward<Args>(args)...);
    } else {
        return Fnc<std::monostate>{}(std::forward<Args>(args)...);
    }
}

inline std::optional<std::string> parseBytesFromHex(std::string_view sv) {
    std::string result;
    if (sv.size() % 2 != 0) {
        return std::nullopt;
    }
    result.reserve(sv.size() / 2);
    for (std::size_t i = 0; i < sv.size(); i += 2) {
        std::string_view byte = sv.substr(i, 2);
        unsigned         u8;
        if (auto [_, ec] = std::from_chars(byte.data(), byte.data() + byte.size(), u8, 16); ec == std::errc{}) {
            result.push_back(static_cast<char>(u8));
        } else {
            return std::nullopt;
        }
    }
    return result;
}

inline std::expected<std::string, ValueParseError> resolveYamlEscapes_multiline(ParseContext& ctx) {
    std::string_view str = ctx.remainingLine();
    std::string      result;
    result.reserve(str.size());

    for (std::size_t i = 0UZ; i < str.size(); ++i) {
        if (str[i] == '\\' && i + 1 < str.size()) {
            ++i;
            switch (str[i]) {
            case '0': result.push_back('\0'); break;
            case 'x': {
                if (i + 2 >= str.size()) {
                    result.push_back('\\');
                    result.push_back(str[i]);
                    break;
                }
                const std::optional<std::string> byte = parseBytesFromHex(str.substr(i + 1, 2));
                if (!byte) {
                    result.push_back('\\');
                    result.push_back(str[i]);
                    break;
                }
                result.append(*byte);
                i += 2;
                break;
            }
            case 'u': {
                return std::unexpected(ValueParseError{i, "Parser limitation: Unicode escape sequences are not supported"});
            }
            default:
                result.push_back('\\');
                result.push_back(str[i]);
                break;
            }
        } else {
            result.push_back(str[i]);
        }
    }
    ctx.consume(str.size());
    return result;
};

inline std::expected<std::string, ValueParseError> resolveYamlEscapes_quoted(std::string_view str) {
    std::string result;
    result.reserve(str.size());
    for (std::size_t i = 0UZ; i < str.size(); ++i) {
        if (str[i] == '\\' && i + 1 < str.size()) {
            ++i;
            switch (str[i]) {
            case '\\': result.push_back('\\'); break;
            case 'b': result.push_back('\b'); break;
            case 'n': result.push_back('\n'); break;
            case 't': result.push_back('\t'); break;
            case 'r': result.push_back('\r'); break;
            case '"': result.push_back('"'); break;
            case '0': result.push_back('\0'); break;
            case 'x': {
                if (i + 2 >= str.size()) {
                    result.push_back('\\');
                    result.push_back(str[i]);
                    break;
                }
                const std::optional<std::string> byte = parseBytesFromHex(str.substr(i + 1, 2));
                if (!byte) {
                    result.push_back('\\');
                    result.push_back(str[i]);
                    break;
                }
                result.append(*byte);
                i += 2;
                break;
            }
            case 'u': {
                return std::unexpected(ValueParseError{i, "Parser limitation: Unicode escape sequences are not supported"});
            }
            default:
                result.push_back('\\');
                result.push_back(str[i]);
                break;
            }
        } else {
            result.push_back(str[i]);
        }
    }
    return result;
};

template<typename T>
std::expected<T, ValueParseError> parseAs(std::string_view sv) {
    if constexpr (std::is_same_v<T, std::monostate>) {
        return std::monostate{};
    } else if constexpr (std::is_same_v<T, bool>) {
        sv = trimAndStripComment(sv); // trim leading and trailing whitespace
        if (sv == "true" || sv == "True" || sv == "TRUE") {
            return true;
        }
        if (sv == "false" || sv == "False" || sv == "FALSE") {
            return false;
        }
        return std::unexpected(ValueParseError{0UZ, "Invalid value for bool-type"});
    } else if constexpr (std::is_floating_point_v<T>) {
        sv = trimAndStripComment(sv); // trim leading and trailing whitespace
        if (sv == ".inf" || sv == ".Inf" || sv == ".INF") {
            return std::numeric_limits<T>::infinity();
        } else if (sv == "-.inf" || sv == "-.Inf" || sv == "-.INF") {
            return -std::numeric_limits<T>::infinity();
        } else if (sv == ".nan" || sv == ".NaN" || sv == ".NAN") {
            return std::numeric_limits<T>::quiet_NaN();
        }
        T value;
        const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), value);
        if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
            return std::unexpected(ValueParseError{0UZ, std::format("invalid floating-point value '{}' (error: {})", sv, std::make_error_code(ec).message())});
        }
        return value;
    } else if constexpr (std::is_integral_v<T>) {
        sv                 = trim(sv); // trim leading and trailing whitespace
        auto parseWithBase = [](std::string_view s, int base) -> std::expected<T, ValueParseError> {
            T value;
            const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), value, base);
            if (ec != std::errc{} || ptr != s.data() + s.size()) {
                return std::unexpected(ValueParseError{0UZ, std::format("Invalid integral-type value '{}' (error: {})", s, std::make_error_code(ec).message())});
            }
            return value;
        };
        if (sv.starts_with("0x")) {
            return parseWithBase(sv.substr(2), 16);
        } else if (sv.starts_with("0o")) {
            return parseWithBase(sv.substr(2), 8);
        } else if (sv.starts_with("0b")) {
            return parseWithBase(sv.substr(2), 2);
        }
        return parseWithBase(sv, 10);
    } else if constexpr (is_complex_v<T>) {
        sv = trimAndStripComment(sv);
        if (!sv.starts_with('(') || !sv.ends_with(')')) {
            return std::unexpected(ValueParseError{0UZ, "Invalid value for complex<>-type"});
        }
        sv.remove_prefix(1UZ);
        sv.remove_suffix(1UZ);
        const std::vector<std::string_view> segments = split(sv, ",");
        if (segments.size() != 2UZ) {
            return std::unexpected(ValueParseError{0UZ, "Invalid value for complex<>-type"});
        }
        using value_type = typename T::value_type;
        auto real        = parseAs<value_type>(trim(segments[0UZ]));
        if (!real) {
            return real;
        }
        auto imag = parseAs<value_type>(trim(segments[1]));
        if (!imag) {
            return imag;
        }
        return T{*real, *imag};
    } else if constexpr (std::is_same_v<T, std::string>) {
        // present default behaviour: no trimming for strings i.e. keep spaces if any
        return resolveYamlEscapes_quoted(sv);
    } else {
        meta::print_types<meta::message_type<"Type not supported">, T>{};
        static_assert(false, "Unsupported type");
    }
}

template<typename T>
struct ParseAs {
    std::expected<T, ValueParseError> operator()(std::string_view sv) { return parseAs<T>(sv); }
};
template<typename T>
struct ParseAsValue {
    std::expected<pmt::Value, ValueParseError> operator()(std::string_view sv) { return parseAs<T>(sv).transform(value_construct); }
};

inline bool isKnownTag(std::string_view tag) { return tag == "!!null" || tag == "!!bool" || tag == "!!uint8" || tag == "!!uint16" || tag == "!!uint32" || tag == "!!uint64" || tag == "!!int8" || tag == "!!int16" || tag == "!!int32" || tag == "!!int64" || tag == "!!float32" || tag == "!!float64" || tag == "!!complex32" || tag == "!!complex64" || tag == "!!str"; }

inline std::expected<std::string_view, ParseError> parseTag(ParseContext& ctx) {
    std::string_view tag;
    if (ctx.startsWith("!!")) {
        std::string_view line    = ctx.remainingLine();
        std::size_t      tag_end = line.find(' ');
        if (tag_end != std::string_view::npos) {
            tag = line.substr(0, tag_end);
            if (!isKnownTag(tag)) {
                return std::unexpected(ctx.makeError("Unsupported type"));
            }
            ctx.consume(tag_end + 1);
        } else {
            tag = line;
            if (!isKnownTag(tag)) {
                return std::unexpected(ctx.makeError("Unsupported type"));
            }
            ctx.consume(line.size());
        }
    }
    return tag;
}

std::expected<pmt::ValueMap, ParseError> parseMap(ParseContext& ctx, int parent_indent_level);
std::expected<pmt::Value, ParseError>    parseList(ParseContext& ctx, std::string_view type_tag, int parent_indent_level);

inline size_t findClosingQuote(std::string_view sv, char quoteChar) {
    bool inEscape = false;
    for (size_t i = 1; i < sv.size(); ++i) {
        if (inEscape) {
            inEscape = false;
            continue;
        }
        if (sv[i] == '\\') {
            inEscape = true;
            continue;
        }
        if (sv[i] == quoteChar) {
            return i;
        }
    }
    return std::string_view::npos;
}

inline std::pair<std::size_t, std::size_t> findString(std::string_view sv, std::string_view extraDelimiters = {}) {
    if (sv.empty()) {
        return {0, 0};
    }
    const char firstChar = sv.front();
    const bool quoted    = firstChar == '"' || firstChar == '\'';
    if (!quoted) {
        // Check for extra delimiter first (',' for flow, ':' for keys)
        std::size_t delimPos = sv.find_first_of(extraDelimiters);
        if (delimPos != std::string_view::npos) {
            return {0, delimPos};
        }
        // Ignore trailing comments
        std::size_t commentPos = sv.find('#');
        if (commentPos != std::string_view::npos) {
            return {0, commentPos};
        }
        return {0, sv.size()};
    }

    std::size_t closePos = findClosingQuote(sv, firstChar);
    if (closePos != std::string_view::npos) {
        return {1, closePos - 1};
    }
    return {std::string_view::npos, std::string_view::npos}; // Unterminated quote
}

template<typename Fnc>
std::expected<pmt::Value, ParseError> parseNextString(ParseContext& ctx, std::string_view extraDelimiters, Fnc fnc) {
    auto [offset, length] = findString(ctx.remainingLine(), extraDelimiters);
    if (offset == std::string_view::npos) {
        return std::unexpected(ctx.makeError("Unterminated quote"));
    }
    ctx.consume(offset);
    const auto fncResult = fnc(offset, ctx.remainingLine().substr(0, length));
    if (!fncResult) {
        return std::unexpected(ctx.makeError(fncResult.error()));
    }
    // Only move cursor in the good case, to not lose the error location (column)
    ctx.consume(offset + length);
    return *fncResult;
}

inline std::expected<pmt::Value, ParseError> parsePlainScalar(ParseContext& ctx, std::string_view typeTag, std::string_view extraDelimiters = {}) {
    // if we have a type tag, enforce the type
    if (!typeTag.empty()) {
        return parseNextString(ctx, extraDelimiters, [typeTag](std::size_t quoteOffset, std::string_view sv) -> std::expected<pmt::Value, ValueParseError> {
            // string without quotes -> trim
            if (typeTag == "!!str" && quoteOffset == 0) {
                sv = trimAndStripComment(sv);
            }

            return applyTag<std::expected<pmt::Value, ValueParseError>, ParseAsValue>(typeTag, sv);
        });
    }

    // fallback for parsing without a YAML tag
    return parseNextString(ctx, extraDelimiters, [](std::size_t quoteOffset, std::string_view sv) -> std::expected<pmt::Value, ValueParseError> {
        if (quoteOffset > 0) { // quoted, treat as string
            return resolveYamlEscapes_quoted(sv).transform(value_construct);
        }
        sv = trimAndStripComment(sv); // unquoted string -> trim & strip comments

        // null
        if (sv.empty() || sv == "null" || sv == "Null" || sv == "NULL" || sv == "~") {
            return pmt::Value{};
        }

        // boolean
        if (sv == "true" || sv == "True" || sv == "TRUE") {
            return pmt::Value(true);
        }
        if (sv == "false" || sv == "False" || sv == "FALSE") {
            return pmt::Value(false);
        }

        // try numbers
        if (const std::expected<std::int64_t, ValueParseError> asInt = parseAs<std::int64_t>(sv)) {
            return pmt::Value(*asInt);
        }
        if (const std::expected<double, ValueParseError> asDouble = parseAs<double>(sv)) {
            return pmt::Value(*asDouble);
        }

        // Anything else: string
        return parseAs<std::string>(sv).transform_error([quoteOffset](ValueParseError error) { return ValueParseError{quoteOffset + error.offset, error.message}; }).transform(value_construct);
    });
}

inline std::expected<pmt::Value, ParseError> parseScalar(ParseContext& ctx, std::string_view typeTag, int currentIndentLevel) {
    const std::size_t initialLine = ctx.lineIdx;
    ctx.consumeWhitespaceAndComments();

    if (ctx.atEndOfDocument()) {
        return pmt::Value();
    }
    const bool skippedLines = ctx.lineIdx > initialLine;
    if (skippedLines && currentIndentLevel >= 0 && ctx.currentIndent() <= static_cast<std::size_t>(currentIndentLevel)) {
        return pmt::Value();
    }
    // handle multi-line indicators '|', '|-', '>', '>-'
    if ((typeTag == "!!str" || typeTag.empty()) && (!ctx.atEndOfLine() && (ctx.front() == '|' || ctx.front() == '>'))) {
        char indicator = ctx.front();
        ctx.consume(1);

        const bool trailingNewline = !ctx.consumeIfStartsWith('-');

        ctx.consumeSpaces();
        const auto [offset, length] = findString(ctx.remainingLine());
        if (length > 0) {
            return std::unexpected(ctx.makeError("Unexpected characters after multi-line indicator"));
        }
        std::ostringstream oss;
        const std::size_t  expectedIndent = static_cast<std::size_t>(currentIndentLevel + 2);

        bool firstLine = true;
        ctx.skipToNextLine();

        for (; !ctx.atEndOfDocument(); ctx.skipToNextLine()) {
            std::size_t lineIndent = ctx.currentIndent();
            if (lineIndent == std::string_view::npos) {
                // empty or whitespace-only line
                // folded style ('|'): empty line becomes newline
                // literal style ('>'): retain empty line
                oss << '\n';
                continue;
            }

            if (lineIndent < expectedIndent) {
                // indentation decreased; end of multi-line string
                break;
            }

            ctx.consume(expectedIndent);
            if (indicator == '>' && !firstLine) {
                oss << ' ';
            }
            std::expected<std::string, ValueParseError> resolved = resolveYamlEscapes_multiline(ctx);
            if (!resolved) {
                return std::unexpected(ctx.makeError(resolved.error()));
            }
            oss << *resolved;
            if (indicator == '|') {
                oss << '\n';
            }
            firstLine = false;
        }

        std::string result = oss.str();
        if (indicator == '|' && !trailingNewline) {
            // trim trailing newlines for literal block style '|-'
            while (!result.empty() && result.back() == '\n') {
                result.pop_back();
            }
        } else if (indicator == '>') {
            if (!trailingNewline) {
                // trim trailing spaces for folded block style '>-'
                while (!result.empty() && std::isspace(static_cast<unsigned char>(result.back()))) {
                    result.pop_back();
                }
            } else {
                // add trailing newline for folded block style '>'
                result.push_back('\n');
            }
        }
        ctx.consumeSpaces();
        return pmt::Value(result);
    }

    std::expected<pmt::Value, ParseError> result = parsePlainScalar(ctx, typeTag);

    if (!result) {
        return std::unexpected(result.error());
    }

    ctx.consumeSpaces();
    if (!ctx.atEndOfLine()) {
        const auto [offset, length] = findString(ctx.remainingLine());
        if (offset > 0 || length > 0) {
            return std::unexpected(ctx.makeError("Unexpected characters after scalar value"));
        }
    }

    ctx.skipToNextLine();

    return result;
}

enum class ValueType { List, Map, Scalar };

inline std::expected<std::string, ParseError> parseKey(ParseContext& ctx, std::string_view extraDelimiters = {}) {
    ctx.consumeSpaces();

    if (ctx.startsWith("-")) {
        return std::unexpected(ctx.makeError("Unexpected list item in map"));
    }

    const auto& [quoteOffset, length] = findString(ctx.remainingLine(), extraDelimiters);
    if (quoteOffset == std::string_view::npos) {
        return std::unexpected(ctx.makeError("Unterminated quote"));
    }
    if (quoteOffset > 0) {
        // quoted
        auto maybeKey = resolveYamlEscapes_quoted(ctx.remainingLine().substr(quoteOffset, length));
        if (!maybeKey) {
            return std::unexpected(ctx.makeError(maybeKey.error()));
        }
        ctx.consume(2 * quoteOffset + length);
        ctx.consumeSpaces();
        if (!ctx.consumeIfStartsWithToken(":")) {
            return std::unexpected(ctx.makeError("Could not find key/value separator ':'"));
        }
        return *maybeKey;
    }

    // not quoted
    std::size_t colonPos = [](auto sv) {
        for (std::size_t pos = 0UZ; pos < sv.size(); ++pos) {
            pos = sv.find(':', pos);
            if (pos == std::string_view::npos) {
                return pos;
            }
            if (pos == sv.size() - 1 || std::isspace(static_cast<unsigned char>(sv[pos + 1]))) {
                return pos;
            }
        }
        return std::string_view::npos;
    }(ctx.remainingLine());

    std::size_t commentPos = ctx.remainingLine().find('#');
    if (colonPos == std::string_view::npos || (commentPos != std::string_view::npos && commentPos < colonPos)) {
        return std::unexpected(ctx.makeError("Could not find key/value separator ':'"));
    }
    std::string key(ctx.remainingLine().substr(0, colonPos));
    ctx.consume(colonPos + 1);
    key = std::string(trim(key));

    return key;
}

inline ValueType peekToFindValueType(ParseContext ctx, int previousIndent) {
    const std::size_t initialLine = ctx.lineIdx;
    ctx.consumeWhitespaceAndComments();

    if (ctx.atEndOfDocument()) {
        return ValueType::Scalar;
    }

    const bool skippedLines = ctx.lineIdx > initialLine;
    if (skippedLines && previousIndent >= 0 && ctx.currentIndent() <= static_cast<std::size_t>(previousIndent)) {
        return ValueType::Scalar;
    }
    if (ctx.startsWith("[") || (ctx.startsWith("- ") || ctx.remainingLine() == "-")) {
        return ValueType::List;
    }

    if (ctx.startsWith("{")) {
        return ValueType::Map;
    }

    const std::expected<std::string, ParseError> key = parseKey(ctx);
    return key.has_value() ? ValueType::Map : ValueType::Scalar;
}

template<typename T>
struct ConvertList {
    pmt::Value operator()(const Tensor<pmt::Value>& list) {
        if constexpr (std::is_same_v<T, std::monostate>) {
            return pmt::Value();
        } else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view> || std::is_same_v<T, std::pmr::string>) {
            auto resultView = list | std::views::transform([](const auto& item) { return pmt::Value(item.value_or(std::string{})); });
            return pmt::Value(Tensor<pmt::Value>(resultView.begin(), resultView.end()));
        } else {
            if constexpr (!std::is_same_v<T, bool>) { // nested lists of one element type and equal extents stack into a tensor of one rank more
                if (!list.empty() && std::ranges::all_of(list, [](const auto& item) { return item.template holds<Tensor<T>>(); })) {
                    const Tensor<T> first = list[0UZ].template value_or<Tensor<T>>(Tensor<T>{});
                    if (first.rank() >= pmt::kMaxTensorRank) {
                        return pmt::Value(list); // one rank more than a tensor holds: kept as a list of tensors
                    }
                    std::vector<std::size_t> extents{list.size()};
                    extents.insert(extents.end(), first.extents().begin(), first.extents().end());
                    Tensor<T> stacked(gr::extents_from, extents);
                    for (std::size_t i = 0UZ; i < list.size(); ++i) {
                        const Tensor<T> row = list[i].template value_or<Tensor<T>>(Tensor<T>{});
                        if (!std::ranges::equal(row.extents(), first.extents())) {
                            return pmt::Value(Tensor<T>{});
                        }
                        std::copy_n(row.data(), row.size(), stacked.data() + i * first.size());
                    }
                    return pmt::Value(std::move(stacked));
                }
            }
            auto resultView = list | std::views::filter([](const auto& item) { return item.template holds<T>(); }) | //
                              std::views::transform([](const auto& item) { return item.template value_or<T>(T{}); });
            return pmt::Value(Tensor<T>(resultView.begin(), resultView.end()));
        }
    }
};

inline pmt::Value stackNumericRows(const Tensor<pmt::Value>& list) {
    if (list.empty() || !std::ranges::all_of(list, [](const pmt::Value& item) { return item.is_tensor(); })) {
        return pmt::Value(list);
    }
    const auto stackAs = [&list]<typename T, pmt::ConversionPolicy policy>() -> std::optional<pmt::Value> {
        Tensor<pmt::Value>       rows(gr::extents_from, {list.size()});
        std::vector<std::size_t> rowExtents;
        for (std::size_t i = 0UZ; i < list.size(); ++i) {
            std::expected<Tensor<T>, pmt::ConversionError> row = pmt::convertTo<Tensor<T>, policy>(list[i]);
            if (!row || row->empty() || (i > 0UZ && !std::ranges::equal(row->extents(), rowExtents))) {
                return std::nullopt;
            }
            rowExtents.assign(row->extents().begin(), row->extents().end());
            rows[i] = pmt::Value(std::move(*row));
        }
        return ConvertList<T>{}(rows);
    };
    if (std::optional<pmt::Value> integers = stackAs.template operator()<std::int64_t, pmt::ConversionPolicy::Safe>()) {
        return *std::move(integers);
    }
    return stackAs.template operator()<double, pmt::ConversionPolicy::Widening>().value_or(pmt::Value(list));
}

enum class FlowType { List, Map };
template<FlowType Type>
std::expected<pmt::Value, ParseError> parseFlow(ParseContext& ctx, std::string_view typeTag, int parentIndentLevel) {
    using ResultType          = std::conditional_t<Type == FlowType::List, pmt::Value, pmt::ValueMap>;
    using TemporaryResultType = std::conditional_t<Type == FlowType::List, Tensor<pmt::Value>, pmt::ValueMap>;
    using ReturnType          = std::expected<ResultType, ParseError>;

    auto              makeError    = [&](std::string message) -> ReturnType { return std::unexpected(ctx.makeError(std::move(message))); };
    const std::size_t startLineIdx = ctx.lineIdx;

    constexpr char closingChar = Type == FlowType::List ? ']' : '}';

    TemporaryResultType result;

    while (!ctx.atEndOfDocument()) {
        ctx.consumeWhitespaceAndComments();

        if (ctx.atEndOfDocument()) {
            return makeError("Unexpected end of document");
        }
        if (ctx.consumeIfStartsWith(closingChar)) {
            // end of flow sequence
            break;
        }
        if (ctx.lineIdx > startLineIdx && parentIndentLevel >= 0 && ctx.currentIndent() <= static_cast<std::size_t>(parentIndentLevel)) {
            return makeError("Flow sequence insufficiently indented");
        }

        auto parseElementValue = [&] -> std::expected<pmt::Value, ParseError> {
            const std::expected<std::string_view, ParseError> maybeTag = parseTag(ctx);
            if (!maybeTag.has_value()) {
                return ReturnType{std::unexpected(maybeTag.error())};
            }
            std::string_view nestedTag = maybeTag.value();

            if (!typeTag.empty() && !nestedTag.empty()) {
                return makeError("Cannot have type tag for both list and list item");
            }

            const std::string_view localTag = !nestedTag.empty() ? nestedTag : typeTag;

            ctx.consumeWhitespaceAndComments();

            if (ctx.consumeIfStartsWith('[')) {
                return parseFlow<FlowType::List>(ctx, localTag, parentIndentLevel);
            }
            if (ctx.consumeIfStartsWith('{')) {
                return parseFlow<FlowType::Map>(ctx, localTag, parentIndentLevel);
            }

            constexpr std::string_view extraDelimiters = Type == FlowType::List ? ",]" : ",}";
            return parsePlainScalar(ctx, localTag, extraDelimiters);
        };

        if constexpr (Type == FlowType::List) {
            std::expected<pmt::Value, ParseError> value = parseElementValue();
            if (!value.has_value()) {
                return ReturnType{std::unexpected(value.error())};
            }
            result.emplace_back(value.value());
        } else {
            std::expected<std::string, ParseError> key = parseKey(ctx, ",");
            if (!key.has_value()) {
                return ReturnType{std::unexpected(key.error())};
            }
            ctx.consumeWhitespaceAndComments();
            std::expected<pmt::Value, ParseError> value = parseElementValue();
            if (!value.has_value()) {
                return ReturnType{std::unexpected(value.error())};
            }
            // result is a std::map<std::string, pmt, ...>
            result.insert_or_assign(convert_string_domain(key.value()), value.value());
        }
        ctx.consumeWhitespaceAndComments();
        if (ctx.consumeIfStartsWith(",")) {
            // continue to next value
        } else if (ctx.consumeIfStartsWith(closingChar)) {
            // end of flow sequence
            break;
        } else {
            if constexpr (Type == FlowType::List) {
                return makeError("Expected ',' or ']'");
            } else {
                return makeError("Expected ',' or '}'");
            }
        }
    }
    if constexpr (Type == FlowType::List) {
        if (typeTag.empty()) {
            return stackNumericRows(result);
        }
        return ReturnType{applyTag<pmt::Value, ConvertList>(typeTag, result)};
    } else {
        return ReturnType{result};
    }
}

inline std::expected<pmt::ValueMap, ParseError> parseMap(ParseContext& ctx, int parentIndentLevel) {
    ctx.consumeWhitespaceAndComments();
    if (ctx.consumeIfStartsWith("{")) {
        auto result = parseFlow<FlowType::Map>(ctx, "", parentIndentLevel);
        ctx.skipToNextLine();

        if (!result) {
            return std::unexpected(result.error());
        }

        auto ptr = result->get_if<pmt::ValueMap>();
        if (!ptr) {
            return std::unexpected(ctx.makeError("Expected map in flow-style map"));
        }

        // get_if<ValueMap>() yields a view-mode ValueMap aliasing `result`'s bytes; materialise
        // into an owning copy before returning so it survives `result` going out of scope.
        return ptr->owned();
    }

    pmt::ValueMap map;
    bool          firstLine = true;

    while (!ctx.atEndOfDocument()) {
        if (ctx.startsWith("---")) {
            return std::unexpected(ctx.makeError("Parser limitation: Multiple documents not supported"));
        }
        ctx.consumeWhitespaceAndComments();
        if (ctx.atEndOfDocument()) {
            break;
        }
        if (isIgnorableLine(ctx.currentLine())) {
            ctx.skipToNextLine();
            continue;
        }

        const std::size_t line_indent = firstLine ? ctx.currentIndent(" -") : ctx.currentIndent(); // Ignore "-" if map is in a list
        if (line_indent == std::string_view::npos) {
            ctx.skipToNextLine(); // skip blank/whitespace-only lines
            continue;
        }

        if (parentIndentLevel >= 0 && line_indent <= static_cast<std::size_t>(parentIndentLevel)) {
            // indentation decreased; end of current map
            break;
        }

        firstLine = false;

        const std::expected<std::string, ParseError> maybeKey = parseKey(ctx);
        if (!maybeKey.has_value()) {
            return std::unexpected(maybeKey.error());
        }

        std::string key = maybeKey.value();

        ctx.consumeSpaces();
        std::size_t                                       tagPos   = ctx.columnIdx;
        const std::expected<std::string_view, ParseError> maybeTag = parseTag(ctx);
        if (!maybeTag.has_value()) {
            return std::unexpected(maybeTag.error());
        }
        std::string_view typeTag = maybeTag.value();
        ctx.consumeSpaces();

        const auto peekedType = peekToFindValueType(ctx, static_cast<int>(line_indent));

        switch (peekedType) {
        case ValueType::List: {
            std::expected<pmt::Value, ParseError> parsedValue = parseList(ctx, typeTag, static_cast<int>(line_indent));
            if (!parsedValue.has_value()) {
                return std::unexpected(parsedValue.error());
            }
            map.insert_or_assign(convert_string_domain(key), parsedValue.value());
            break;
        }
        case ValueType::Map: {
            if (!typeTag.empty()) {
                return std::unexpected(ctx.makeErrorAtColumn("Cannot have type tag for maps", tagPos));
            }
            std::expected<pmt::ValueMap, ParseError> parsedValue = parseMap(ctx, static_cast<int>(line_indent));
            if (!parsedValue.has_value()) {
                return std::unexpected(parsedValue.error());
            }
            map.insert_or_assign(convert_string_domain(key), parsedValue.value());
            break;
        }
        case ValueType::Scalar: {
            std::expected<pmt::Value, ParseError> parsedValue = parseScalar(ctx, typeTag, static_cast<int>(line_indent));
            if (!parsedValue.has_value()) {
                return std::unexpected(parsedValue.error());
            }
            map.insert_or_assign(convert_string_domain(key), parsedValue.value());
            break;
        }
        }
    }
    return map;
}

/** a typed list of lists is the rows of a numeric tensor; strings, bools and null have no rows */
inline bool isTensorRowTag(std::string_view tag) { return isKnownTag(tag) && tag != "!!str" && tag != "!!bool" && tag != "!!null"; }

/** the extents of the tensor `value` holds, empty for a scalar */
inline std::vector<std::size_t> tensorExtentsOf(const pmt::Value& value) {
    std::vector<std::size_t> extents;
    gr::pmt::ValueVisitor([&extents]<typename T>(const T& held) {
        if constexpr (gr::is_tensor<T>) {
            extents.assign(held.extents().begin(), held.extents().end());
        }
    }).visit(value);
    return extents;
}

inline std::expected<pmt::Value, ParseError> parseList(ParseContext& ctx, std::string_view typeTag, int parentIndentLevel) {
    ctx.consumeWhitespaceAndComments();
    if (ctx.consumeIfStartsWith("[")) {
        auto l = parseFlow<FlowType::List>(ctx, typeTag, parentIndentLevel);
        ctx.skipToNextLine();
        return l;
    }

    // Use std::list instead of std::vector as a workaround to the ASAN problem with emscripten 4.0.8 due to vector reallocation.
    // A list never relocates its nodes, so references and iterators remain valid for the lifetime of the container.
    // Once parsing ends, we copy to std::vector.
    std::list<pmt::Value> list;

    while (!ctx.atEndOfDocument()) {
        ctx.consumeWhitespaceAndComments();

        if (ctx.atEndOfDocument()) {
            break;
        }

        // skip completely blank/whitespace-only lines
        if (isIgnorableLine(ctx.currentLine())) {
            ctx.skipToNextLine();
            continue;
        }

        const std::size_t line_indent = ctx.currentIndent();
        if (line_indent == std::string_view::npos) {
            // whitespace-only or blank line
            ctx.skipToNextLine();
            continue;
        }

        if (parentIndentLevel >= 0 && line_indent <= static_cast<size_t>(parentIndentLevel)) {
            // indentation decreased; end of current list
            break;
        }

        if (!ctx.consumeIfStartsWith("-")) {
            // not a list item
            return std::unexpected(ctx.makeError("Expected list item"));
        }

        ctx.consumeSpaces();

        const std::size_t itemIndent = ctx.columnIdx;
        const std::size_t itemLine   = ctx.lineIdx;

        const std::expected<std::string_view, ParseError> maybeLocalTag = parseTag(ctx);
        if (!maybeLocalTag.has_value()) {
            return std::unexpected(maybeLocalTag.error());
        }
        std::string_view localTag = maybeLocalTag.value();
        if (!typeTag.empty() && !localTag.empty()) {
            return std::unexpected(ctx.makeError("Cannot have type tag for both list and list item"));
        }

        const std::string_view tag = !typeTag.empty() ? typeTag : localTag;

        ctx.consumeSpaces();

        const ValueType peekedType = peekToFindValueType(ctx, static_cast<int>(line_indent));
        switch (peekedType) {
        case ValueType::List: {
            if (!typeTag.empty() && !isTensorRowTag(typeTag)) {
                return std::unexpected(ctx.makeErrorAtColumn("Cannot have type tag for list containing lists", itemIndent));
            }
            std::expected<pmt::Value, ParseError> parsedValue = parseList(ctx, tag, static_cast<int>(line_indent));
            if (!parsedValue.has_value()) {
                return std::unexpected(parsedValue.error());
            }
            if (!typeTag.empty() && !list.empty() && !std::ranges::equal(tensorExtentsOf(list.back()), tensorExtentsOf(parsedValue.value()))) {
                return std::unexpected(ParseError{.line = itemLine + 1, .column = itemIndent + 1, .message = "the rows of a typed tensor must have equal extents"});
            }
            list.push_back(parsedValue.value());
            break;
        }
        case ValueType::Map: {
            if (!localTag.empty()) {
                return std::unexpected(ctx.makeErrorAtColumn("Cannot have type tag for maps", itemIndent));
            }
            std::expected<pmt::ValueMap, ParseError> parsedValue = parseMap(ctx, static_cast<int>(line_indent));
            if (!parsedValue.has_value()) {
                return std::unexpected(parsedValue.error());
            }
            list.emplace_back(parsedValue.value());
            break;
        }
        case ValueType::Scalar: {
            std::expected<pmt::Value, ParseError> parsedValue = parseScalar(ctx, tag, static_cast<int>(line_indent));
            if (!parsedValue.has_value()) {
                return std::unexpected(parsedValue.error());
            }
            list.emplace_back(parsedValue.value());
            break;
        }
        }
    }
    Tensor<pmt::Value> vec(list.begin(), list.end());
    if (typeTag.empty()) {
        return stackNumericRows(vec);
    }
    return applyTag<pmt::Value, ConvertList>(typeTag, vec);
}

} // namespace detail

template<TypeTagMode tagMode = TypeTagMode::Auto>
std::string serialize(const pmt::ValueMap& map) {
    std::ostringstream oss;
    if (!map.empty()) {
        // detail::serialize takes a ValueView; bridge once per top-level call so the is_map() path dispatches.
        const pmt::Value bridge{map};
        detail::serialize<tagMode>(oss, bridge, -1); // start at level -1 to avoid indenting top-level keys
    }
    return oss.str();
}

inline std::expected<pmt::ValueMap, ParseError> deserialize(std::string_view yaml_str) {
    std::vector<std::string_view> lines = detail::split(yaml_str, "\n");
    detail::ParseContext          ctx{.lines = lines};
    ctx.consumeWhitespaceAndComments();
    ctx.consumeIfStartsWith("---");
    return detail::parseMap(ctx, -1);
}

namespace detail {
template<std::size_t N>
struct fixed_string {
    char data[N]{};
    constexpr fixed_string(const char (&arr)[N]) {
        for (std::size_t i = 0; i < N; ++i) {
            data[i] = arr[i];
        }
    }
};
} // namespace detail

template<detail::fixed_string lineEndMarker = "⏎", detail::fixed_string lineStartMarker = "│", detail::fixed_string chevron = "^">
std::string formatAsLines(std::string_view input, std::size_t line = std::numeric_limits<std::size_t>::max(), std::size_t column = std::numeric_limits<std::size_t>::max(), std::string_view errorMsg = {}) {
    std::size_t total = input.empty() ? 0UZ : 1UZ + static_cast<std::size_t>(std::ranges::count(input, '\n'));
    if (!total) {
        return std::string(input);
    }

    std::size_t width = std::to_string(total - 1UZ).size();
    std::string out;
    out.reserve(input.size() + total * 10UZ);

    std::size_t start = 0UZ;
    for (std::size_t i = 0UZ; i < total; ++i) {
        auto pos = input.find('\n', start);
        if (pos == std::string_view::npos) {
            pos = input.size();
        }
        auto lineView = input.substr(start, pos - start);

        std::format_to(std::back_inserter(out), "{:>{}}:{}{}{}\n", i, width, lineStartMarker.data, lineView, lineEndMarker.data);

        if (i == line) {
            std::size_t col = std::min(column, lineView.size());
            std::format_to(std::back_inserter(out), "{:>{}}", "", width + 2UZ);
            if (errorMsg.empty()) {
                std::format_to(std::back_inserter(out), "{:>{}}{}\n", ' ', col, chevron.data);
            } else if (errorMsg.size() < col + 1UZ) {
                if (col - errorMsg.length() == 0UZ) {
                    std::format_to(std::back_inserter(out), "{}{}\n", errorMsg, chevron.data);
                } else {
                    std::format_to(std::back_inserter(out), "{:>{}}{}{}\n", ' ', col - errorMsg.length(), errorMsg, chevron.data);
                }
            } else {
                if (col == 0UZ) {
                    std::format_to(std::back_inserter(out), "{}{}\n", chevron.data, errorMsg);
                } else {
                    std::format_to(std::back_inserter(out), "{:>{}}{}{}\n", ' ', col, chevron.data, errorMsg);
                }
            }
            std::format_to(std::back_inserter(out), "{:>{}}\n", "", width + 2UZ);
        }
        start = (pos == input.size()) ? pos : pos + 1;
    }
    return out;
}

template<detail::fixed_string lineEndMarker = "⏎", detail::fixed_string lineStartMarker = "│", detail::fixed_string chevron = "^">
constexpr std::string formatAsLines(std::string_view input, ParseError error = {}) {
    return formatAsLines<lineEndMarker, lineStartMarker, chevron>(input, error.line, error.column, error.message);
}

} // namespace gr::pmt::yaml

#endif // GNURADIO_YAML_PMT_HPP
