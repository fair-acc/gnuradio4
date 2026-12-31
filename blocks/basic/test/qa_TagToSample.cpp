#include <boost/ut.hpp>

#include <string>
#include <vector>

#include <gnuradio-4.0/basic/TagToSample.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

using namespace boost::ut;
using namespace gr::basic;

const suite<"TagToSample"> tagToSampleTests = [] {
    struct Row {
        std::string                         keyFilter;
        std::vector<gr::testing::OwningTag> tags;
        std::vector<float>                  expected;
    };
    "the newest value of the key_filter entry is on every sample until the next one"_test =
        [](const Row& row) {
            using enum gr::testing::ProcessFunction;
            gr::testing::GraphFixture<> graph;
            auto&                       source = graph.emplace<gr::testing::TagSource<float, USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{8U}}, {"mark_tag", false}});
            source._tags                       = row.tags;
            auto& converter                    = graph.emplace<TagToSample<float>>({{"key_filter", row.keyFilter}});
            auto& sink                         = graph.emplace<gr::testing::TagSink<float, USE_PROCESS_BULK>>({{"log_tags", false}});
            expect(graph.connect<"out", "in">(source, converter).has_value());
            expect(graph.connect<"out", "in">(converter, sink).has_value());
            expect(graph.run().has_value() >> fatal);
            const std::vector<float> samples(sink._samples.begin(), sink._samples.end());
            expect(samples == row.expected);
        } |
        std::vector<Row>{
            {"tag_id", {{2UZ, {{"tag_id", 1.5f}}}, {5UZ, {{"tag_id", std::string("2")}}}}, {0.f, 0.f, 1.5f, 1.5f, 1.5f, 2.f, 2.f, 2.f}},                                                // a number, then a numeric string
            {"tag_id", {{1UZ, {{"tag_id", 3.f}}}, {3UZ, {{"other", 4.f}}}, {6UZ, {{"tag_id", std::string("none")}}}}, {0.f, 3.f, 3.f, 3.f, 3.f, 3.f, 3.f, 3.f}},                        // another key, a non-numeric string
            {"gr:context", {{0UZ, {{"gr:context", std::string("1")}}}, {4UZ, {{"tag_id", 7.f}}}, {6UZ, {{"gr:context", std::string("4")}}}}, {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 4.f, 4.f}}, // a key_filter of its own
        };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
