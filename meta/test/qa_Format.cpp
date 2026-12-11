#include <boost/ut.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>

namespace {

enum class Colour { red, green };

// what an `EMBEDDED` build renders, whichever build runs the test
template<typename... Args>
std::string renderedEmbedded(std::string_view fmt, const Args&... args) {
    const std::array<gr::detail::FormatArg, sizeof...(Args)> erased{gr::detail::FormatArg{&args, &gr::detail::appendErased<Args>}...};
    std::string                                              out;
    gr::detail::renderFields(out, fmt, erased);
    return out;
}

template<typename T>
bool rendersAsStdFormat(const T& value) {
    return renderedEmbedded("{}", value) == std::format("{}", value);
}

} // namespace

const boost::ut::suite<"gr::format"> formatTests = [] {
    using namespace boost::ut;
    using namespace std::string_literals;

    "the embedded renderer prints every built-in kind as std::format does"_test = [] {
        expect(rendersAsStdFormat(0));
        expect(rendersAsStdFormat(-1));
        expect(rendersAsStdFormat(std::numeric_limits<std::int64_t>::min()));
        expect(rendersAsStdFormat(std::numeric_limits<std::uint64_t>::max()));
        expect(rendersAsStdFormat(static_cast<unsigned char>(65))) << "a byte prints as a number";
        expect(rendersAsStdFormat(3.5));
        expect(rendersAsStdFormat(0.1)) << "shortest round-trip form";
        expect(rendersAsStdFormat(1e20));
        expect(rendersAsStdFormat(-0.0));
        expect(rendersAsStdFormat(0.1f));
        expect(rendersAsStdFormat(std::numeric_limits<double>::infinity()));
        expect(rendersAsStdFormat(std::numeric_limits<double>::quiet_NaN()));
        expect(rendersAsStdFormat(true));
        expect(rendersAsStdFormat('x'));
        expect(rendersAsStdFormat("text"));
        expect(rendersAsStdFormat("text"s));
        expect(rendersAsStdFormat(std::string_view{"view"}));
        expect(rendersAsStdFormat(static_cast<const void*>(nullptr)));
        expect(rendersAsStdFormat(reinterpret_cast<const void*>(std::uintptr_t{0x1234abcd})));
    };

    "the embedded renderer prints enums, pairs and ranges as GR4's formatters do"_test = [] {
        expect(rendersAsStdFormat(Colour::green)) << "an enumerator by its name";
        expect(rendersAsStdFormat(static_cast<Colour>(7))) << "a value without an enumerator by its number";
        expect(rendersAsStdFormat(std::pair{1, "one"s}));
        expect(rendersAsStdFormat(std::vector{1, 2, 3}));
        expect(rendersAsStdFormat(std::vector<int>{}));
        expect(rendersAsStdFormat(std::vector{"a"s, "b"s}));
        expect(rendersAsStdFormat(std::vector{std::vector{1}, std::vector{2, 3}}));
        expect(rendersAsStdFormat(std::pair{1, std::vector{2, 3}})) << "a pair of a range";
        expect(rendersAsStdFormat(std::vector{std::pair{1, std::vector{2, 3}}})) << "a range of pairs of ranges";
    };

    "the embedded renderer prints complex numbers in the shortest round-trip form of each part"_test = [] {
        auto shortestForm    = []<typename T>(const std::complex<T>& value) { return value.imag() == T{0} ? std::format("{}", value.real()) : std::format("({}{:+}i)", value.real(), value.imag()); };
        auto rendersShortest = [&shortestForm](const auto& value) { return renderedEmbedded("{}", value) == shortestForm(value); };
        expect(rendersShortest(std::complex<double>{1.5, 0.0})) << "a real value without its imaginary part";
        expect(rendersShortest(std::complex<double>{1.5, -0.0})) << "a negative zero imaginary part counts as zero";
        expect(rendersShortest(std::complex<double>{1.0, 2.0}));
        expect(rendersShortest(std::complex<double>{-1.0, -2.5}));
        expect(eq(renderedEmbedded("{}", std::complex<double>{1.0 / 3.0, 1e-7}), "(0.3333333333333333+1e-07i)"s)) << "every digit a round trip needs, not `{:g}`'s six";
        expect(rendersShortest(std::complex<float>{1e20f, 3.0f}));
        expect(rendersShortest(std::complex<double>{0.0, std::numeric_limits<double>::quiet_NaN()})) << "an explicit sign on NaN, as `{:+}`";
        expect(rendersShortest(std::complex<double>{0.0, -std::numeric_limits<double>::infinity()}));
    };

    "the embedded renderer fills fields in order, ignores specifiers and keeps doubled braces literal"_test = [] {
        expect(eq(renderedEmbedded("{{{}}} {:>8}|{:.3f}|{}", 1, 2, 3.14159, "end"), "{1} 2|3.14159|end"s));
        expect(eq(renderedEmbedded("no fields, }} and {{"), "no fields, } and {"s));
    };

    "an explicit index picks its argument, as std::format does"_test = [] { expect(eq(renderedEmbedded("{1} {0} {1}", "a"s, "b"s), std::format("{1} {0} {1}", "a"s, "b"s))); };

    "a nested width consumes its argument without printing it"_test = [] { expect(eq(renderedEmbedded("{:>{}}|{}", 7, 5, 9), "7|9"s)); };

    "a field without an argument prints <missing> instead of failing"_test = [] { expect(eq(renderedEmbedded("{} and {}", 1), "1 and <missing>"s)); };

    "the front gives std::format's text, specifiers included in hosted builds"_test = [] {
#if !defined(EMBEDDED)
        expect(eq(gr::format("{:>4}|{:.2f}|{}", 7, 3.14159, "x"), std::format("{:>4}|{:.2f}|{}", 7, 3.14159, "x")));
#endif
        std::string text = "start ";
        gr::formatTo(text, "{} of {}", 3, "four");
        expect(eq(text, "start 3 of four"s)) << "formatTo appends";
        expect(eq(gr::format("{}", std::vector{1, 2}), "[1, 2]"s));
        gr::print("{} and ", "print");
        gr::println("{} write to the standard output", "println"s);
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
