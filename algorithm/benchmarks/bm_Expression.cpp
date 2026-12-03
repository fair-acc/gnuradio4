#include <benchmark.hpp>

#include <cstddef>
#include <format>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <exprtk.hpp>

#include <gnuradio-4.0/algorithm/Expression.hpp>

namespace {
constexpr std::size_t kSamples = 1024UZ;

// gr::algorithm::Expression against ExprTk called in place, one sample per call
void benchmarkSource(std::string_view source) {
    std::vector<float> samples(kSamples);
    for (std::size_t i = 0UZ; i < kSamples; ++i) {
        samples[i] = static_cast<float>(i) / static_cast<float>(kSamples);
    }
    float x   = 0.f;
    float sum = 0.f;

    exprtk::symbol_table<float> table;
    table.add_variable("x", x);
    table.add_constants();
    exprtk::expression<float> direct;
    direct.register_symbol_table(table);
    exprtk::parser<float> parser;
    std::ignore = parser.compile(std::string(source), direct);

    gr::algorithm::Expression<float> wrapped;
    wrapped.bindVariable("x", x);
    std::ignore = wrapped.compile(source);

    ::benchmark::benchmark<1000>(std::format("ExprTk in place      {}", source), kSamples) = [&] {
        for (const float sample : samples) {
            x = sample;
            sum += direct.value();
        }
        benchmark::force_to_memory(sum);
    };
    ::benchmark::benchmark<1000>(std::format("Expression::evaluate()  {}", source), kSamples) = [&] {
        for (const float sample : samples) {
            x = sample;
            sum += wrapped.evaluate();
        }
        benchmark::force_to_memory(sum);
    };
}
} // namespace

inline const boost::ut::suite<"expression benchmarks"> _expressionBm = [] {
    benchmarkSource("2 * x + 1");
    benchmarkSource("clamp(-1.0, sin(2 * pi * x) + cos(x / 2 * pi), +1.0)"); // ExpressionSISO's default
};

int main() { /* not needed by the UT framework */ }
