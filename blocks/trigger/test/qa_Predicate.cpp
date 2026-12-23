#include <boost/ut.hpp>

#include <cstdint>
#include <string>

#include <gnuradio-4.0/test/ApplySettings.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/trigger/Predicate.hpp>
#include <gnuradio-4.0/trigger/SamplePredicate.hpp>

#include "Marble.hpp"
#include "TriggerTest.hpp"

namespace qa_sample_predicate {
using namespace gr::blocks::trigger;
namespace primitives = gr::blocks::trigger::detail;

const boost::ut::suite<"SamplePredicate"> _samplePredicate = [] {
    using namespace boost::ut;

    "a predicate without an expression is the comparison against the threshold"_test = [] {
        primitives::SamplePredicate<float> predicate;
        expect(!predicate.configure(Comparison::less, "", 0.5f).has_value());
        expect(predicate(0.2f));
        expect(!predicate(0.7f));
        expect(predicate.hostOnlyReason().empty()) << "a comparison runs anywhere";
    };

    "an expression decides on the host, the comparison in a kernel"_test = [] {
        primitives::SamplePredicate<float> predicate;
        expect(!predicate.configure(Comparison::greater, "x * x > threshold", 0.25f).has_value()) << fatal;
        expect(predicate(-0.6f)) << "0.36 > 0.25, which the comparison 'greater' alone would refuse";
        expect(!predicate(0.4f)) << "0.16 <= 0.25";
        expect(!predicate.hostOnlyReason().empty());
        expect(primitives::passes<true>(predicate, Comparison::greater, -0.6f, 0.25f));
        expect(!primitives::passes<false>(predicate, Comparison::greater, -0.6f, 0.25f)) << "a kernel tests -0.6 > 0.25";
    };

    "an expression that does not compile is refused and the comparison kept"_test = [] {
        primitives::SamplePredicate<float> predicate;
        expect(predicate.configure(Comparison::greater, "x >", 0.5f).has_value());
        expect(predicate(0.7f));
        expect(!predicate(0.3f));
        expect(predicate.hostOnlyReason().empty());
    };

    "an expression on integer samples is refused and the comparison kept"_test = [] {
        primitives::SamplePredicate<int> predicate;
        expect(predicate.configure(Comparison::greater, "x > 3", 3).has_value());
        expect(predicate(4));
        expect(!predicate(3));
    };
};
} // namespace qa_sample_predicate

namespace qa_sample_filter {
using namespace gr::blocks::trigger;
using gr::trigger_test::completed;

[[nodiscard]] const gr::property_map& values() {
    static const gr::property_map map{{"a", 2.f}, {"b", 30.f}, {"c", 22.f}, {"d", 5.f}, {"e", 60.f}, {"f", 1.f}};
    return map;
}

[[nodiscard]] const gr::property_map& tags() {
    static const gr::property_map map{{"T", gr::property_map{{std::string(gr::tag::kTriggerName.key()), std::string("mark")}, {std::string(gr::tag::kTriggerTime.key()), std::uint64_t{1U}}, {std::string(gr::tag::kTriggerOffset.key()), 0.f}}}};
    return map;
}

[[nodiscard]] std::string filtered(std::string script, gr::property_map settings) {
    gr::testing::GraphFixture fixture;
    auto&                     source = fixture.emplace<MarbleSource<float>>({{"script", std::move(script)}, {"sample_values", values()}, {"sample_tags", tags()}});
    auto&                     block  = fixture.emplace<SampleFilter<float>>(std::move(settings));
    auto&                     sink   = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});
    boost::ut::expect(fixture.connect<"out", "in">(source, block).has_value());
    boost::ut::expect(fixture.connect<"out", "in">(block, sink).has_value());
    boost::ut::expect(fixture.run().has_value());
    return sink.script();
}

const boost::ut::suite<"SampleFilter"> _sampleFilter = [] {
    using namespace boost::ut;

    "a sample above the threshold passes and one below it does not"_test = [] { //
        expect(eq(filtered("a b c d e f |", {{"predicate", std::string("greater")}, {"threshold", 10.}}), completed("b c e")));
    };

    "every comparison the family spells is honoured"_test = [] {
        expect(eq(filtered("a b c d e f |", {{"predicate", std::string("less")}, {"threshold", 10.}}), completed("a d f"))) << "less keeps what greater dropped";
        expect(eq(filtered("a b c d e f |", {{"predicate", std::string("equal")}, {"threshold", 22.}}), completed("c")));
        expect(eq(filtered("a b c d e f |", {{"predicate", std::string("notEqual")}, {"threshold", 22.}}), completed("a b d e f")));
        expect(eq(filtered("a b c d e f |", {{"predicate", std::string("greaterEqual")}, {"threshold", 22.}}), completed("b c e")));
        expect(eq(filtered("a b c d e f |", {{"predicate", std::string("lessEqual")}, {"threshold", 2.}}), completed("a f")));
    };

    "an expression replaces the comparison where the test is not one"_test = [] { //
        expect(eq(filtered("a b c d e f |", {{"expression", std::string("x > 10 and x < 40")}}), completed("b c"))) << "a band, which no single comparison expresses";
    };

    "a tag on a passed sample travels with it, one on a dropped sample does not"_test = [] {
        expect(eq(filtered("a T:b c d |", {{"predicate", std::string("greater")}, {"threshold", 10.}}), completed("T:b c"))) << "the tag kept its sample";
        expect(eq(filtered("T:a b c d |", {{"predicate", std::string("greater")}, {"threshold", 10.}}), completed("b c"))) << "a suppressed sample takes its tags with it, as everywhere in this family";
    };

    "a stream where nothing passes still ends"_test = [] { //
        expect(eq(filtered("a d f |", {{"predicate", std::string("greater")}, {"threshold", 100.}}), std::string("|")));
    };

    "the counters add up to what arrived"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     source = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b c d e f |")}, {"sample_values", values()}});
        auto&                     block  = fixture.emplace<SampleFilter<float>>({{"predicate", std::string("greater")}, {"threshold", 10.}});
        auto&                     sink   = fixture.emplace<gr::trigger_test::CollectingSink<float>>();
        expect(fixture.connect<"out", "in">(source, block).has_value());
        expect(fixture.connect<"out", "in">(block, sink).has_value());
        expect(fixture.run().has_value());

        expect(eq(block.n_passed.value, gr::Size_t{3}));
        expect(eq(block.n_dropped.value, gr::Size_t{3}));
        expect(eq(sink._collected.size(), 3UZ));
        expect(eq(sink._collected[0], 30.f));
    };

    "a single sample is enough"_test = [] { //
        expect(eq(filtered("e |", {{"predicate", std::string("greater")}, {"threshold", 10.}}), completed("e")));
    };
};

const boost::ut::suite<"SampleFilter refusals"> _sampleFilterRefusal = [] {
    using namespace boost::ut;

    "an unknown predicate is refused with an error message"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     source = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b |")}, {"sample_values", values()}, {"sample_tags", tags()}});
        auto&                     block  = fixture.emplace<SampleFilter<float>>({{"predicate", std::string("sideways")}, {"threshold", 5.}});
        auto&                     sink   = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});
        expect(fixture.connect<"out", "in">(source, block).has_value());
        expect(fixture.connect<"out", "in">(block, sink).has_value());
        gr::trigger_test::ErrorMessages sent{fixture.scheduler()};
        expect(fixture.run().has_value());
        expect(eq(sent.countContaining("sideways"), 1UZ));
    };

    "an unknown predicate is refused and the previous one kept"_test = [] {
        SampleFilter<float> block({{"predicate", std::string("less")}, {"threshold", 5.}});
        expect(block.settings().init().empty());
        std::ignore = block.settings().applyStagedParameters();
        expect(gr::testing::applySettings(block, {{"predicate", std::string("sideways")}}).contains("predicate"));
        expect(block.predicate.value == Comparison::less);
    };
};
} // namespace qa_sample_filter

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
