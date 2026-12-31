#include <gnuradio-4.0/basic/FormatText.hpp>

#include <boost/ut.hpp>

#include <array>
#include <string_view>

using namespace boost::ut;
using namespace gr::basic;

const boost::ut::suite<"FormatText"> formatTextTests = [] {
    "each {name} takes the entry name, any other brace stays as written"_test = [] {
        struct Row {
            std::string_view pattern;
            std::string_view expected;
            std::string_view why;
        };
        const gr::property_map entries{{"log_level", std::string("warning")}, {"log_message", std::string("disk *full*")}, {"log_location_line", std::uint32_t{42U}}, {"ratio", 0.5}};
        constexpr std::array   kRows{
            Row{"{log_level}: {log_message}", "warning: disk *full*", "strings as written, Markdown left to the chart"},
            Row{"line {log_location_line}", "line 42", "a number through the value formatter"},
            Row{"{ratio}", "0.5", "a double in its shortest round-trip form"},
            Row{"{missing} stays", "{missing} stays", "an unknown name stays as written"},
            Row{"$x^{y^{z^{2}}}$", "$x^{y^{z^{2}}}$", "LaTeX groups around no entry name stay"},
            Row{"$10^{{ratio}}$", "$10^{0.5}$", "an entry inside a LaTeX group"},
            Row{"open {log_level", "open {log_level", "an unclosed brace stays"},
            Row{"a } alone", "a } alone", "a lone closing brace stays"},
            Row{"", "", "an empty pattern"},
            Row{"plain", "plain", "no braces"},
        };
        for (const Row& row : kRows) {
            expect(eq(FormatText::formatted(row.pattern, entries), std::string{row.expected})) << row.why;
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
