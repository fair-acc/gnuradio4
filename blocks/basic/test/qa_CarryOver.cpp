#include <gnuradio-4.0/basic/CarryOver.hpp>

#include <boost/ut.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <vector>

using namespace boost::ut;
using namespace gr::basic;

namespace {

struct FivePassRegion : gr::Block<FivePassRegion> { // stands in for a Loop region of five passes: adds a quarter, which no difference of counted inputs can equal, and reports its passes as Loop's `result` does
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(FivePassRegion, in, out);

    [[nodiscard]] float processOne(float value) {
        this->publishTag(gr::property_map{{std::string(gr::basic::kPassesKey), gr::Size_t{5U}}}, 0UZ);
        return value + .25f;
    }
};

} // namespace

const suite<"CarryOver"> carryOverTests = [] {
    struct Row {
        gr::Size_t  maxPasses;
        std::size_t resultsPerStart; // ceil(max_passes / 5)
    };
    // ground truth by construction: the inputs count 0, 1, 2, …, one taken per result sent; a start sends its input, each carry a quarter more
    "results come back into the region until their passes reach max_passes, then an input starts over"_test = [](const Row& row) {
        using enum gr::testing::ProcessFunction;
        gr::testing::GraphFixture<> graph;
        auto&                       source  = graph.emplace<gr::testing::TagSource<float, USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{60U}}, {"mark_tag", false}});
        auto&                       carry   = graph.emplace<CarryOver<float>>({{"max_passes", row.maxPasses}});
        auto&                       region  = graph.emplace<FivePassRegion>();
        auto&                       results = graph.emplace<gr::testing::TagSink<float, USE_PROCESS_BULK>>({{"log_tags", false}});
        expect(graph.connect<"out", "in">(source, carry).has_value());
        expect(graph.connect<"out", "in">(carry, region).has_value());
        expect(graph.connect<"out", "back">(region, carry).has_value());
        expect(graph.connect<"out", "in">(region, results).has_value());
        expect(graph.run().has_value() >> fatal);

        expect(ge(results._samples.size(), 1UZ + 3UZ * row.resultsPerStart) >> fatal);
        expect(eq(results._samples[0], 0.f)) << "the default value the scheduler primes the feedback loop with, which the carry skips";
        const std::vector<float> values(results._samples.begin() + 1, results._samples.end());
        for (std::size_t index = 0UZ; index < values.size(); ++index) {
            const std::size_t start    = index / row.resultsPerStart * row.resultsPerStart; // the input a start takes: one input per result sent
            const float       expected = static_cast<float>(start) + .25f * static_cast<float>(index % row.resultsPerStart + 1UZ);
            expect(eq(values[index], expected)) << "result" << index;
        }
    } | std::vector<Row>{{15U, 3UZ}, {12U, 3UZ}, {3U, 1UZ}};
};

int main() { return boost::ut::cfg<boost::ut::override>.run({.report_errors = true}) ? 1 : 0; }
