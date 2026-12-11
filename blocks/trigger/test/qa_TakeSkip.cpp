#include <boost/ut.hpp>

#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/test/EventMarbles.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>
#include <gnuradio-4.0/trigger/TakeSkip.hpp>

#include "Marble.hpp"
#include "TriggerTest.hpp"

namespace qa_take_skip {
using namespace gr::blocks::trigger;
using gr::trigger_test::completed;

const boost::ut::suite<"TakeN and SkipN"> _takeSkip = [] {
    using namespace boost::ut;

    const gr::property_map values{{"a", 1.0f}, {"b", 2.0f}, {"c", 3.0f}, {"d", 4.0f}, {"e", 5.0f}, {"f", 6.0f}};
    const gr::property_map tags{{"T", gr::property_map{{std::string(gr::tag::kTriggerName.key()), std::string("start")}, {std::string(gr::tag::kTriggerTime.key()), std::uint64_t{1U}}, {std::string(gr::tag::kTriggerOffset.key()), 0.f}}}};

    auto play = [&]<typename TBlock>(std::string_view script, std::string_view emitted, gr::property_map settings) {
        gr::testing::GraphFixture fixture;
        settings[std::string("filter")] = std::string("start");
        auto& source                    = fixture.emplace<MarbleSource<float>>({{"script", std::string(script)}, {"sample_values", values}, {"sample_tags", tags}});
        auto& block                     = fixture.emplace<TBlock>(std::move(settings));
        auto& sink                      = fixture.emplace<MarbleSink<float>>({{"sample_values", values}, {"sample_tags", tags}});
        expect(fixture.connect<"out", "in">(source, block).has_value());
        expect(fixture.connect<"out", "in">(block, sink).has_value());
        expect(fixture.run().has_value());
        expect(eq(sink.script(), completed(emitted)));
        gr::trigger_test::drawSubset("TakeN/SkipN: what the settings let through", std::format("the run the trigger asked for"), script, sink.script());
    };

    "TakeN forwards n samples from the matching tag"_test = [&] { //
        play.template operator()<TakeN<float>>("a b T:c d e f |", "T:c d", {{"n", 2U}});
    };

    "SkipN suppresses n samples from the matching tag"_test = [&] { //
        play.template operator()<SkipN<float>>("a b T:c d e f |", "a b e f", {{"n", 2U}});
    };

    "a retrigger restarts the run by default"_test = [&] { //
        play.template operator()<TakeN<float>>("a T:b c T:d e f |", "T:b c T:d e", {{"n", 2U}});
    };

    "extend adds to the run instead of restarting it"_test = [&] { //
        play.template operator()<TakeN<float>>("a T:b T:c d e f |", "T:b T:c d e", {{"n", 2U}, {"retrigger", std::string("extend")}});
    };

    "the counters are lifetime statistics: only the transition to INITIALISED zeroes them"_test = [&] {
        gr::testing::GraphFixture fixture;
        auto&                     source = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b T:c d e f |")}, {"sample_values", values}, {"sample_tags", tags}});
        auto&                     block  = fixture.emplace<TakeN<float>>({{"filter", std::string("start")}, {"n", 2U}});
        auto&                     sink   = fixture.emplace<MarbleSink<float>>({{"sample_values", values}, {"sample_tags", tags}});
        expect(fixture.connect<"out", "in">(source, block).has_value());
        expect(fixture.connect<"out", "in">(block, sink).has_value());
        expect(fixture.run().has_value());
        expect(gt(block.n_passed.value, 0U)) << "the run forwarded samples";
        expect(gt(block.n_suppressed.value, 0U)) << "and suppressed the rest";
        expect(block.changeStateTo(gr::lifecycle::State::INITIALISED).has_value());
        expect(eq(block.n_passed.value, 0U)) << "reset() zeroes the lifetime counters";
        expect(eq(block.n_suppressed.value, 0U));
    };

    "hold is refused where no asynchronous input could release a held sample"_test = [&] {
        gr::testing::GraphFixture fixture;
        auto&                     takeN = fixture.emplace<TakeN<float>>({{"filter", std::string("start")}, {"n", 2U}, {"policy", std::string("hold")}});
        /** not `skip`, which is a boost::ut name */
        auto& skipN = fixture.emplace<SkipN<float>>({{"filter", std::string("start")}, {"n", 2U}, {"policy", std::string("hold")}});
        expect(eq(std::string_view{takeN.policy.value}, std::string_view("drop")));
        expect(eq(std::string_view{skipN.policy.value}, std::string_view("drop")));
    };
};
} // namespace qa_take_skip

namespace qa_element_at {
using namespace gr::blocks::trigger;
using gr::testing::ProcessFunction;
using gr::testing::TagSink;
using gr::trigger_test::through;

[[nodiscard]] const gr::property_map& values() {
    static const gr::property_map map{{"1", 1.f}, {"2", 2.f}, {"3", 3.f}, {"7", 7.f}, {"8", 8.f}};
    return map;
}

[[nodiscard]] const gr::property_map& tags() {
    static const gr::property_map map{{"S", gr::property_map{{std::string(gr::tag::kTriggerName.key()), std::string("start")}}}};
    return map;
}

const boost::ut::suite<"ElementAt"> _elementAt = [] {
    using namespace boost::ut;

    "the nth sample of the stream, counting from zero"_test = [] {
        expect(through<ElementAt<float>>({1.f, 2.f, 3.f, 7.f}, {{"n", 2U}}) == std::vector<float>{3.f});
        expect(through<ElementAt<float>>({1.f, 2.f, 3.f}, {{"n", 0U}}) == std::vector<float>{1.f}) << "zero is the first sample, not a disabled setting";
    };

    "a stream shorter than n emits nothing"_test = [] { expect(through<ElementAt<float>>({1.f, 2.f}, {{"n", 9U}}).empty()); };

    "with a segment filter it emits the nth of every segment"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     source = fixture.emplace<MarbleSource<float>>({{"script", std::string("S:1 2 3 S:7 8 1 |")}, {"sample_values", values()}, {"sample_tags", tags()}});
        auto&                     block  = fixture.emplace<ElementAt<float>>({{"n", 1U}, {"segment_filter", std::string("start")}});
        auto&                     sink   = fixture.emplace<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();
        expect(fixture.connect<"out", "in">(source, block).has_value());
        expect(fixture.connect<"out", "in">(block, sink).has_value());
        expect(fixture.run().has_value());

        const std::vector<float> found(sink._samples.begin(), sink._samples.end());
        expect(found == std::vector<float>{2.f, 8.f}) << "the second sample of each segment";
        expect(eq(block.n_emitted.value, 2U));
    };
};
} // namespace qa_element_at

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
