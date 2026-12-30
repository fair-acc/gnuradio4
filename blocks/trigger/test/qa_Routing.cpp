#include <boost/ut.hpp>

#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <vector>

#include <gnuradio-4.0/basic/Mux.hpp>
#include <gnuradio-4.0/basic/StreamToDataSet.hpp>
#include <gnuradio-4.0/filter/MovingAverage.hpp>
#include <gnuradio-4.0/test/EventMarbles.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/EventScript.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>
#include <gnuradio-4.0/trigger/PredicateSwitch.hpp>

#include "Marble.hpp"
#include "TriggerTest.hpp"

namespace qa_demux {
using namespace gr::blocks::trigger;
using gr::basic::Demux;
using gr::basic::Routing;
using gr::trigger_test::EventScript;

[[nodiscard]] const gr::property_map& values() {
    static const gr::property_map map{{"a", 1.f}, {"b", 2.f}};
    return map;
}
/** R names the ramp, F the flat top, Z a state no output claims */
[[nodiscard]] const gr::property_map& tags() {
    static const gr::property_map map{{"R", gr::property_map{{std::string(gr::tag::kContext.key()), std::string("RAMP")}}}, //
        {"F", gr::property_map{{std::string(gr::tag::kContext.key()), std::string("FLATTOP")}}},                            //
        {"Z", gr::property_map{{std::string(gr::tag::kContext.key()), std::string("UNKNOWN")}}}};
    return map;
}

/** R and F as above, Z no output claims, X breaks the FAIR grammar, E (empty) ends the context; A, B and C are FAIR contexts; S describes the stream, T marks a trigger;
 * Y expires every context not seen since the end of time, W only UNKNOWN */
[[nodiscard]] const gr::property_map& partitionTags() {
    const std::string             contextKey{gr::tag::kContext.key()};
    const auto                    context = [&contextKey](std::string_view name) { return gr::property_map{{contextKey, std::string(name)}}; };
    const gr::property_map        rate{{std::string(gr::tag::kSampleRate.key()), 100.f}};
    const gr::property_map        trigger{{std::string(gr::tag::kTriggerName.key()), std::string("kick")}};
    const gr::property_map        expiry{gr::tag::kContextExpire(std::numeric_limits<std::uint64_t>::max())};
    const gr::property_map        targetedExpiry{gr::tag::kContext(std::string("UNKNOWN")), gr::tag::kContextExpire(std::numeric_limits<std::uint64_t>::max())};
    static const gr::property_map map{{"R", context("RAMP")}, {"F", context("FLATTOP")}, {"Z", context("UNKNOWN")}, {"X", context("FAIR.SELECTOR.C=x")}, {"E", context("")}, //
        {"A", context("FAIR.SELECTOR.C=1:S=1:P=1")}, {"B", context("FAIR.SELECTOR.C=1:S=2:P=1")}, {"C", context("FAIR.SELECTOR.C=2:S=1:P=1")},                               //
        {"S", rate}, {"T", trigger}, {"Y", expiry}, {"W", targetedExpiry}};
    return map;
}

/** routes `script` through a context Demux whose first two outputs and `unmatched` each feed a sink, then hands all four to `check`; `chunk` > 0 cuts the Demux input into pieces that long */
void partition(std::string script, std::vector<std::string> contexts, auto&& check, std::size_t chunk = 0UZ, gr::Size_t nSpareOutputs = 0U) {
    gr::testing::GraphFixture fixture;
    const gr::property_map    sourceSettings{{"script", std::move(script)}, {"sample_values", values()}, {"sample_tags", partitionTags()}};
    auto&                     source = fixture.emplace<MarbleSource<float>>(sourceSettings);
    auto&                     split  = fixture.emplace<Demux<float, 0UZ, Routing::context>>({{"contexts", std::move(contexts)}, {"n_spare_outputs", nSpareOutputs}});
    if (chunk > 0UZ) {
        split.in.max_samples = chunk;
    }
    std::array<MarbleSink<float>*, 3UZ> sinks{};
    for (MarbleSink<float>*& sink : sinks) {
        sink = &fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", partitionTags()}});
    }
    boost::ut::expect(fixture.connect<"out", "in">(source, split).has_value());
    boost::ut::expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#0")}, *sinks[0], gr::PortDefinition{std::string("in")}).has_value());
    boost::ut::expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#1")}, *sinks[1], gr::PortDefinition{std::string("in")}).has_value());
    boost::ut::expect(fixture.graph.connect(split, gr::PortDefinition{std::string("unmatched")}, *sinks[2], gr::PortDefinition{std::string("in")}).has_value());
    boost::ut::expect(fixture.run().has_value());
    check(split, *sinks[0], *sinks[1], *sinks[2]);
}

[[nodiscard]] std::ptrdiff_t tagsCarrying(const MarbleSink<float>& sink, std::string_view key) {
    return std::ranges::count_if(sink._tags, [key](const auto& tag) { return tag.second.contains(key); });
}

[[nodiscard]] std::string valueAt(const MarbleSink<float>& sink, std::size_t index, std::string_view key) {
    for (const auto& [at, map] : sink._tags) {
        if (at == index && map.contains(key)) {
            return map.template value_or<std::string>(key, std::string{});
        }
    }
    return "<none>";
}

struct RunningSum : gr::Block<RunningSum> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(RunningSum, in, out);
    float _sum = 0.f;

    [[nodiscard]] float processOne(float x) noexcept {
        _sum += x;
        return _sum;
    }

    void reset() { _sum = 0.f; }
};

struct Collect : gr::Block<Collect> {
    gr::PortIn<float> in;
    GR_MAKE_REFLECTABLE(Collect, in);
    std::vector<float> _samples;

    void processOne(float x) { _samples.push_back(x); }
};

struct Outcome {
    std::size_t ramp      = 0UZ;
    std::size_t flatTop   = 0UZ;
    gr::Size_t  unmatched = 0U;
    gr::Size_t  switches  = 0U;
    std::size_t rampTags  = 0UZ;
};

[[nodiscard]] Outcome route(std::string script, const gr::property_map& sampleTags = tags(), std::string selectKey = std::string(gr::tag::kContext.key())) {
    gr::testing::GraphFixture fixture;
    auto&                     source  = fixture.emplace<MarbleSource<float>>({{"script", std::move(script)}, {"sample_values", values()}, {"sample_tags", sampleTags}});
    auto&                     split   = fixture.emplace<Demux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}, {"select_key", std::move(selectKey)}});
    auto&                     ramp    = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", sampleTags}});
    auto&                     flatTop = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", sampleTags}});

    boost::ut::expect(fixture.connect<"out", "in">(source, split).has_value());
    boost::ut::expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#0")}, ramp, gr::PortDefinition{std::string("in")}).has_value());
    boost::ut::expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#1")}, flatTop, gr::PortDefinition{std::string("in")}).has_value());
    boost::ut::expect(fixture.run().has_value());

    return Outcome{.ramp = ramp._samples.size(), .flatTop = flatTop._samples.size(), .unmatched = split.n_unmatched.value, .switches = split.n_switches.value, .rampTags = ramp._tags.size()};
}

const boost::ut::suite<"Demux"> _demux = [] {
    using namespace boost::ut;

    "any tag key selects the output when select_key names it"_test = [] {
        const gr::property_map modeTags{{"R", gr::property_map{{std::string("mode"), std::string("RAMP")}}}, //
            {"F", gr::property_map{{std::string("mode"), std::string("FLATTOP")}}}};
        const auto             found = route("R:a a a F:b b |", modeTags, "mode");

        expect(eq(found.ramp, 3UZ));
        expect(eq(found.flatTop, 2UZ));
        expect(eq(found.switches, 2U));

        const auto ignored = route("R:a a a F:b b |", modeTags);
        expect(eq(ignored.unmatched, 5U)) << "with the default key, a 'mode' tag selects nothing";
    };

    "each context's samples go to its own output"_test = [] {
        const auto found = route("R:a a a F:b b |");

        expect(eq(found.ramp, 3UZ)) << "the ramp's tag and the two samples after it";
        expect(eq(found.flatTop, 2UZ));
        expect(eq(found.unmatched, 0U));
        expect(eq(found.switches, 2U));
    };

    "the samples before the first context are counted, not guessed at"_test = [] {
        const auto found = route("a a R:a a |");

        expect(eq(found.unmatched, 2U)) << "a stream whose state is unknown is not a stream in the first state";
        expect(eq(found.ramp, 2UZ));
        expect(eq(found.flatTop, 0UZ));
    };

    "a context no output claims drops its samples and says how many"_test = [] {
        const auto found = route("R:a a Z:a a a F:b |");

        expect(eq(found.ramp, 2UZ));
        expect(eq(found.unmatched, 3U)) << "the unknown state's samples";
        expect(eq(found.flatTop, 1UZ));
    };

    "the switching tag travels with the samples it switched"_test = [] {
        const auto found = route("R:a a F:b b |");

        expect(eq(found.rampTags, 1UZ)) << "so a branch still knows which state it is in";
    };

    "switching back and forth keeps every sample in order"_test = [] {
        const auto found = route("R:a F:b R:a F:b R:a |");

        expect(eq(found.ramp, 3UZ));
        expect(eq(found.flatTop, 2UZ));
        expect(eq(found.switches, 5U));
        expect(eq(found.unmatched, 0U));
    };

    "an injected event switches the context of a stream that carries no tags"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     source = fixture.emplace<MarbleSource<float>>({{"script", std::string("a a a a a a a a |")}, {"sample_values", values()}, {"sample_tags", tags()}});
        auto&                     script = fixture.emplace<EventScript>();
        script._events                   = {gr::property_map{{std::string(gr::tag::kContext.key()), std::string("FLATTOP")}}};
        script._stopWhenDone             = false;
        auto& split                      = fixture.emplace<Demux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        auto& ramp                       = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});
        auto& flatTop                    = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});

        expect(fixture.connect<"out", "in">(source, split).has_value());
        expect(fixture.graph.connect(script, gr::PortDefinition{std::string("evtOut")}, split, gr::PortDefinition{std::string("evtIn")}).has_value());
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#0")}, ramp, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#1")}, flatTop, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value());

        expect(ge(flatTop._samples.size(), 1UZ)) << "the injected context routed the samples that followed it";
        expect(eq(ramp._samples.size(), 0UZ)) << "and nothing reached the output the stream never named";
    };

    "a FAIR selector claims every context it matches, the most specific one winning"_test = [] {
        const std::vector<std::string> nested{"FAIR.SELECTOR.C=1", "FAIR.SELECTOR.C=1:S=2"};
        partition("A:a a B:b b b C:a a |", nested, [](const auto& split, const auto& first, const auto& second, const auto& rest) {
            expect(eq(first._samples.size(), 2UZ)) << "C=1:S=1:P=1 matches C=1 only";
            expect(eq(second._samples.size(), 3UZ)) << "C=1:S=2:P=1 matches both, C=1:S=2 is the more specific";
            expect(eq(rest._samples.size(), 2UZ)) << "C=2 matches neither";
            expect(eq(split.n_unknown_context_runs.value, 1U));
        });
    };

    "every sample arrives once, and each unmatched run opens with a tag naming its context and reason"_test = [] {
        partition("a a R:a a Z:a a a F:b X:b b |", {"RAMP", "FLATTOP"}, [](const auto& split, const auto& ramp, const auto& flatTop, const auto& rest) {
            expect(eq(ramp._samples.size() + flatTop._samples.size() + rest._samples.size(), 10UZ)) << "no sample lost or doubled";
            expect(eq(rest._samples.size(), 7UZ)) << "two before the first context, three unknown, two invalid";
            expect(eq(split.n_unmatched.value, 7U));

            const std::string reasonKey{gr::basic::kUnmatchedReasonKey};
            const std::string contextKey{gr::tag::kContext.key()};
            expect(eq(valueAt(rest, 0UZ, reasonKey), std::string("beforeFirstContext")));
            expect(eq(valueAt(rest, 2UZ, reasonKey), std::string("unknownContext")));
            expect(eq(valueAt(rest, 2UZ, contextKey), std::string("UNKNOWN")));
            expect(eq(valueAt(rest, 5UZ, reasonKey), std::string("invalidSelector")));
            expect(eq(valueAt(rest, 5UZ, contextKey), std::string("FAIR.SELECTOR.C=x")));
            expect(eq(split.n_before_first_context_runs.value, 1U));
            expect(eq(split.n_unknown_context_runs.value, 1U));
            expect(eq(split.n_invalid_selector_runs.value, 1U));
        });
    };

    "an empty context ends the one before it: its run goes to unmatched as noActiveContext, never extending the last context"_test = [] {
        partition("R:a a E:a a a F:b b |", {"RAMP", "FLATTOP"}, [](const auto& split, const auto& ramp, const auto& flatTop, const auto& rest) {
            expect(eq(ramp._samples.size(), 2UZ)) << "RAMP holds only until the empty context";
            expect(eq(flatTop._samples.size(), 2UZ));
            expect(eq(rest._samples.size(), 3UZ)) << "the gap between RAMP and FLATTOP";
            expect(eq(valueAt(rest, 0UZ, std::string{gr::basic::kUnmatchedReasonKey}), std::string("noActiveContext")));
            expect(eq(split.n_no_active_context_runs.value, 1U));
            expect(eq(split.n_unknown_context_runs.value, 0U)) << "an empty context is no unknown one";
        });
    };

    "where the Demux input is cut, mid-run or at a switch, changes neither the routing nor the unmatched runs"_test = [] {
        const std::string              script = "a R:a a F:b Z:a R:a b F:b b E:a a |";
        const std::vector<std::string> contexts{"RAMP", "FLATTOP"};
        std::array<std::string, 3UZ>   whole{};
        partition(script, contexts, [&](const auto&, const auto& ramp, const auto& flatTop, const auto& rest) { whole = {ramp.script(), flatTop.script(), rest.script()}; });
        for (const std::size_t chunk : {1UZ, 2UZ, 3UZ, 5UZ}) {
            partition(
                script, contexts,
                [&](const auto&, const auto& ramp, const auto& flatTop, const auto& rest) {
                    expect(eq(ramp.script(), whole[0UZ])) << chunk;
                    expect(eq(flatTop.script(), whole[1UZ])) << chunk;
                    expect(eq(rest.script(), whole[2UZ])) << chunk;
                },
                chunk);
        }
    };

    "a stateful block on a context's output sees only that context, its state carried from one occurrence to the next"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     source     = fixture.emplace<MarbleSource<float>>({{"script", std::string("R:a a F:b R:a F:b b |")}, {"sample_values", values()}, {"sample_tags", partitionTags()}});
        auto&                     split      = fixture.emplace<Demux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        auto&                     sumRamp    = fixture.emplace<RunningSum>();
        auto&                     sumFlatTop = fixture.emplace<RunningSum>();
        auto&                     ramp       = fixture.emplace<Collect>();
        auto&                     flatTop    = fixture.emplace<Collect>();
        expect(fixture.connect<"out", "in">(source, split).has_value());
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#0")}, sumRamp, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#1")}, sumFlatTop, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.connect<"out", "in">(sumRamp, ramp).has_value());
        expect(fixture.connect<"out", "in">(sumFlatTop, flatTop).has_value());
        expect(fixture.run().has_value());
        expect(ramp._samples == std::vector{1.f, 2.f, 3.f}) << std::format("RAMP's a = 1 summed over its two occurrences: {}", ramp._samples);
        expect(flatTop._samples == std::vector{2.f, 4.f, 6.f}) << std::format("FLATTOP's b = 2 summed over its two occurrences: {}", flatTop._samples);
    };

    "an output drained one sample per call holds nothing back for good: every sample arrives, in order, on its own output"_test = [] {
        std::string script;
        for (std::size_t play = 0UZ; play < 5UZ; ++play) {
            script += "R:a";
            for (std::size_t sample = 1UZ; sample < 50UZ; ++sample) {
                script += " a";
            }
            script += " F:b";
            for (std::size_t sample = 1UZ; sample < 60UZ; ++sample) {
                script += " b";
            }
            script += " ";
        }
        script += "|";
        gr::testing::GraphFixture fixture;
        auto&                     source  = fixture.emplace<MarbleSource<float>>({{"script", script}, {"sample_values", values()}, {"sample_tags", partitionTags()}});
        auto&                     split   = fixture.emplace<Demux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        auto&                     ramp    = fixture.emplace<Collect>();
        auto&                     flatTop = fixture.emplace<Collect>();
        ramp.in.max_samples               = 1UZ;
        expect(fixture.connect<"out", "in">(source, split).has_value());
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#0")}, ramp, gr::PortDefinition{std::string("in")}, gr::EdgeParameters{.minBufferSize = 8UZ}).has_value()) << "a buffer the five plays fill many times over";
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#1")}, flatTop, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value());
        expect(eq(ramp._samples.size(), 250UZ)) << "50 a per play, five plays";
        expect(eq(flatTop._samples.size(), 300UZ)) << "60 b per play";
        expect(std::ranges::all_of(ramp._samples, [](float x) { return x == 1.f; }) && std::ranges::all_of(flatTop._samples, [](float x) { return x == 2.f; }));
    };

    "a context switching onto a full output waits there, and its context tag goes out once"_test = [] {
        Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        split.init(split.progress);
        gr::PortOut<float> source;
        gr::PortIn<float>  ramp;
        gr::PortIn<float>  flatTop;
        expect(source.connect(split.in).has_value()) << fatal;
        expect(split.out[0].connect(ramp).has_value()) << fatal;
        expect(split.out[1].connect(flatTop).has_value()) << fatal;
        expect(split.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
        const std::size_t room = split.out[0].buffer().streamBuffer.size();
        expect(fatal(ge(split.in.buffer().streamBuffer.size(), room))) << "the input holds a full output's worth";

        const auto play = [&source](std::string_view context, std::size_t nSamples, float value) {
            auto span = source.reserve<gr::SpanReleasePolicy::ProcessAll>(nSamples);
            span.publishTag(gr::property_map{{std::string(gr::tag::kContext.key()), std::string(context)}}, 0UZ);
            std::ranges::fill(span, value);
            span.publish(nSamples);
        };
        const auto drain = [](gr::PortIn<float>& sink) {
            auto                     span = sink.get<gr::SpanReleasePolicy::ProcessAll>(sink.streamReader().available());
            std::vector<std::size_t> contextTagsAt;
            for (const auto& tag : span.rawTags()) {
                if (tag.map.contains(gr::tag::kContext.key())) {
                    contextTagsAt.push_back(tag.index);
                }
            }
            return std::pair{span.size(), contextTagsAt};
        };

        play("RAMP", room, 1.f);
        std::ignore = split.work(room);
        play("FLATTOP", 1UZ, 2.f);
        play("RAMP", 1UZ, 1.f);
        std::ignore = split.work(2UZ);
        std::ignore = split.work(2UZ); // out#0 still full: the second RAMP waits on its first sample
        expect(eq(drain(flatTop).first, 1UZ));
        const auto [heldBack, firstTags] = drain(ramp);
        expect(eq(heldBack, room));
        std::ignore                      = split.work(1UZ);
        const auto [released, laterTags] = drain(ramp);
        expect(eq(released, 1UZ)) << "the waiting sample goes out once out#0 has space";
        std::vector<std::size_t> rampTags = firstTags;
        rampTags.insert(rampTags.end(), laterTags.begin(), laterTags.end());
        expect(rampTags == std::vector<std::size_t>{0UZ, room}) << std::format("one context tag per RAMP run, on its first sample: {}", rampTags);
    };

    "contexts changed while a switch waits for space route the waiting run by the new contexts"_test = [] {
        Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        split.init(split.progress);
        gr::PortOut<float> source;
        gr::PortIn<float>  first;
        gr::PortIn<float>  second;
        expect(source.connect(split.in).has_value()) << fatal;
        expect(split.out[0].connect(first).has_value()) << fatal;
        expect(split.out[1].connect(second).has_value()) << fatal;
        expect(split.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
        const std::size_t room = split.out[0].buffer().streamBuffer.size();
        expect(fatal(ge(split.in.buffer().streamBuffer.size(), room)));

        const auto play = [&source](std::string_view context, std::size_t nSamples, float value) {
            auto span = source.reserve<gr::SpanReleasePolicy::ProcessAll>(nSamples);
            span.publishTag(gr::property_map{{std::string(gr::tag::kContext.key()), std::string(context)}}, 0UZ);
            std::ranges::fill(span, value);
            span.publish(nSamples);
        };
        play("RAMP", room, 1.f);
        std::ignore = split.work(room);
        play("RAMP", 1UZ, 1.f);
        std::ignore = split.work(1UZ);
        std::ignore = split.settings().set({{"contexts", std::vector<std::string>{"FLATTOP", "RAMP"}}});
        std::ignore = split.settings().applyStagedParameters();
        std::ignore = split.work(1UZ);

        auto received = second.get<gr::SpanReleasePolicy::ProcessAll>(second.streamReader().available());
        expect(eq(received.size(), 1UZ)) << "the waiting RAMP sample on RAMP's new output";
        const auto tagged = std::ranges::count_if(received.rawTags(), [](const auto& tag) { return tag.map.contains(gr::tag::kContext.key()); });
        expect(eq(tagged, 1L)) << "opened by its context tag";
    };

    "contexts changed while a switch waits for space leave no context tag on the output the waiting run left"_test = [] {
        Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        split.init(split.progress);
        gr::PortOut<float> source;
        gr::PortIn<float>  first;
        gr::PortIn<float>  second;
        expect(source.connect(split.in).has_value()) << fatal;
        expect(split.out[0].connect(first).has_value()) << fatal;
        expect(split.out[1].connect(second).has_value()) << fatal;
        expect(split.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
        const std::size_t room = split.out[0].buffer().streamBuffer.size();
        expect(fatal(ge(split.in.buffer().streamBuffer.size(), room)));

        const auto play = [&source](std::string_view context, std::size_t nSamples, float value) {
            auto span = source.reserve<gr::SpanReleasePolicy::ProcessAll>(nSamples);
            span.publishTag(gr::property_map{{std::string(gr::tag::kContext.key()), std::string(context)}}, 0UZ);
            std::ranges::fill(span, value);
            span.publish(nSamples);
        };
        const auto contextsAt = [](gr::PortIn<float>& sink) {
            auto                     span = sink.get<gr::SpanReleasePolicy::ProcessAll>(sink.streamReader().available());
            std::vector<std::string> contexts;
            for (const auto& tag : span.rawTags()) {
                if (tag.map.contains(gr::tag::kContext.key())) {
                    contexts.push_back(std::format("{}@{}", tag.map.value_or<std::string_view>(gr::tag::kContext.key(), ""), tag.index));
                }
            }
            return std::pair{span.size(), contexts};
        };
        play("RAMP", room, 1.f);
        std::ignore = split.work(room);
        play("RAMP", 1UZ, 1.f);
        std::ignore = split.work(1UZ);
        std::ignore = split.settings().set({{"contexts", std::vector<std::string>{"FLATTOP", "RAMP"}}});
        std::ignore = split.settings().applyStagedParameters();
        std::ignore = split.work(1UZ);
        expect(eq(contextsAt(second).first, 1UZ)) << "the waiting RAMP sample on RAMP's new output";
        const auto [drained, drainedContexts] = contextsAt(first);
        expect(eq(drained, room));
        expect(drainedContexts == std::vector<std::string>{"RAMP@0"}) << std::format("the first RAMP run's own tag only: {}", drainedContexts);

        play("FLATTOP", 1UZ, 2.f);
        std::ignore                           = split.work(1UZ);
        const auto [flatTop, flatTopContexts] = contextsAt(first);
        expect(eq(flatTop, 1UZ)) << "FLATTOP now on out#0";
        expect(flatTopContexts == std::vector<std::string>{std::format("FLATTOP@{}", room)}) << std::format("its first sample carries only its own context: {}", flatTopContexts);
    };

    "contexts changed after a run's context tag was acted on route the rest of the run by the new contexts, opened as any run is"_test = [] {
        Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        split.init(split.progress);
        gr::PortOut<float> source;
        gr::PortIn<float>  first;
        gr::PortIn<float>  second;
        gr::PortIn<float>  rest;
        expect(source.connect(split.in).has_value()) << fatal;
        expect(split.out[0].connect(first).has_value()) << fatal;
        expect(split.out[1].connect(second).has_value()) << fatal;
        expect(split.unmatched.connect(rest).has_value()) << fatal;
        expect(split.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;

        const auto play = [&source](std::optional<std::string_view> context, std::size_t nSamples) {
            auto span = source.reserve<gr::SpanReleasePolicy::ProcessAll>(nSamples);
            if (context) {
                span.publishTag(gr::property_map{{std::string(gr::tag::kContext.key()), std::string(*context)}}, 0UZ);
            }
            std::ranges::fill(span, 1.f);
            span.publish(nSamples);
        };
        const auto tagsAt = [](gr::PortIn<float>& sink) {
            auto                     span = sink.get<gr::SpanReleasePolicy::ProcessAll>(sink.streamReader().available());
            std::vector<std::string> tags;
            for (const auto& tag : span.rawTags()) {
                const std::string_view reason = tag.map.value_or<std::string_view>(gr::basic::kUnmatchedReasonKey, "");
                tags.push_back(std::format("{}{}{}@{}", tag.map.value_or<std::string_view>(gr::tag::kContext.key(), ""), reason.empty() ? "" : "/", reason, tag.index));
            }
            return std::pair{span.size(), tags};
        };
        const auto changeContexts = [&split](std::vector<std::string> contexts) { std::ignore = split.settings().setStaged({{"contexts", std::move(contexts)}}); }; // applied by the next work()

        play("RAMP", 2UZ);
        std::ignore = split.work(2UZ);
        expect(eq(tagsAt(first).first, 2UZ));

        changeContexts({"FLATTOP", "RAMP"});
        play(std::nullopt, 2UZ);
        std::ignore                   = split.work(2UZ);
        const auto [moved, movedTags] = tagsAt(second);
        expect(eq(moved, 2UZ)) << "the rest of the RAMP run on RAMP's new output";
        expect(movedTags == std::vector<std::string>{"RAMP@0"}) << std::format("opened by its context tag: {}", movedTags);
        expect(eq(split.n_switches.value, gr::Size_t{1U})) << "a change of contexts is not a context switch";

        expect(split.out[1].disconnect().has_value()) << fatal << "a list keeps a connected port";
        changeContexts({"FLATTOP"});
        play(std::nullopt, 2UZ);
        std::ignore                           = split.work(2UZ);
        const auto [unclaimed, unclaimedTags] = tagsAt(rest);
        expect(eq(unclaimed, 2UZ)) << "the rest of the RAMP run, which no output claims now, on unmatched";
        expect(unclaimedTags == std::vector<std::string>{"RAMP/unknownContext@0"}) << std::format("opened with its context and reason: {}", unclaimedTags);
        expect(eq(split.n_unknown_context_runs.value, gr::Size_t{1U}));
        expect(eq(split.n_unmatched.value, gr::Size_t{2U}));
    };

    "a tag describing the stream reaches every output, a trigger tag only the run it marks"_test = [] {
        partition("S:a a R:a T:a F:b b |", {"RAMP", "FLATTOP"}, [](const auto&, const auto& ramp, const auto& flatTop, const auto& rest) {
            const std::string rateKey{gr::tag::kSampleRate.key()};
            const std::string triggerKey{gr::tag::kTriggerName.key()};
            for (const MarbleSink<float>* branch : {&ramp, &flatTop, &rest}) {
                expect(eq(tagsCarrying(*branch, rateKey), 1L)) << "the rate set before the first context describes every branch";
            }
            expect(eq(tagsCarrying(ramp, triggerKey), 1L) && eq(tagsCarrying(flatTop, triggerKey), 0L) && eq(tagsCarrying(rest, triggerKey), 0L));
            expect(eq(valueAt(ramp, 1UZ, triggerKey), std::string("kick"))) << "on the sample it marks";
        });
    };

    "contexts that claim one context twice are refused and the previous ones kept"_test = [] {
        const std::vector<std::string> twice{"RAMP", "RAMP"};
        const std::vector<std::string> equallySpecific{"FAIR.SELECTOR.S=2", "FAIR.SELECTOR.C=1:S=2"};
        for (const std::vector<std::string>& ambiguous : {twice, equallySpecific}) {
            Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
            split.init(split.progress);
            std::ignore = split.settings().set({{"contexts", ambiguous}});
            std::ignore = split.settings().applyStagedParameters();
            expect(std::ranges::equal(split.contexts.value, std::vector<std::string>{"RAMP", "FLATTOP"})) << ambiguous[1];
        }
        Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{"FAIR.SELECTOR.S=2", "FAIR.SELECTOR.S=2:T=5"}}});
        split.init(split.progress);
        expect(eq(split.out.size(), 2UZ)) << "a set timing group tells them apart";
    };

    "where each sample went, drawn"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     source  = fixture.emplace<MarbleSource<float>>({{"script", std::string("a a R:a a a F:b b Z:b b F:b |")}, {"sample_values", values()}, {"sample_tags", tags()}});
        auto&                     split   = fixture.emplace<Demux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        auto&                     ramp    = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});
        auto&                     flatTop = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});
        expect(fixture.connect<"out", "in">(source, split).has_value());
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#0")}, ramp, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#1")}, flatTop, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value());

        gr::testing::MarbleDiagram diagram{"Demux: one stream, three machine states, two branches"};
        diagram.unit = "sample";
        diagram.row("in").at(2U, "RAMP").at(5U, "FLATTOP").at(7U, "UNKNOWN").at(9U, "FLATTOP").completes();
        diagram.condition(std::format("Demux(contexts = RAMP, FLATTOP), {} unmatched", split.n_unmatched.value));
        diagram.row("out#0").at(2U, "RAMP").completes();
        diagram.row("out#1").at(5U, "FLATTOP").at(9U, "FLATTOP").completes();
        diagram.print();

        expect(eq(ramp._samples.size(), 3UZ));
        expect(eq(flatTop._samples.size(), 3UZ));
        expect(eq(split.n_unmatched.value, 4U)) << "two before the first context, two in the unknown one";
    };
};
const boost::ut::suite<"Demux spare outputs"> _demuxSpareOutputs = [] {
    using namespace boost::ut;

    "a context no entry claims takes a spare output and keeps it, its first run opening with gr:ctx_reset"_test = [] {
        partition(
            "R:a Z:a a R:a Z:b |", {"RAMP"},
            [](const auto& split, const auto& ramp, const auto& spare, const auto& rest) {
                expect(eq(ramp._samples.size(), 2UZ)) << "an entry of contexts wins over a spare output";
                expect(eq(spare._samples.size(), 3UZ));
                expect(eq(rest._samples.size(), 0UZ));
                expect(eq(tagsCarrying(spare, gr::tag::kContextReset.key()), 1)) << "only the run that claimed it";
                expect(eq(valueAt(spare, 0UZ, std::string(gr::tag::kContext.key())), std::string("UNKNOWN")));
                expect(eq(split.n_switches.value, 4U));
            },
            0UZ, 1U);
    };

    "with every spare output taken, a new context goes to unmatched as noFreeOutput; an empty or invalid one never claims"_test = [] {
        partition(
            "X:a E:a Z:a F:b b |", {"RAMP"},
            [](const auto& split, const auto&, const auto& spare, const auto& rest) {
                expect(eq(spare._samples.size(), 1UZ)) << "Z claims the only spare output";
                expect(eq(rest._samples.size(), 4UZ));
                expect(eq(valueAt(rest, 0UZ, std::string{gr::basic::kUnmatchedReasonKey}), std::string("invalidSelector")));
                expect(eq(valueAt(rest, 1UZ, std::string{gr::basic::kUnmatchedReasonKey}), std::string("noActiveContext")));
                expect(eq(valueAt(rest, 2UZ, std::string{gr::basic::kUnmatchedReasonKey}), std::string("noFreeOutput")));
                expect(eq(split.n_no_free_output_runs.value, 1U));
                expect(eq(split.n_unknown_context_runs.value, 0U));
            },
            0UZ, 1U);
    };

    "an expiry frees a spare output for the next new context, and reaches an idle output only with its next run, once"_test = [] {
        partition(
            "R:a Z:a a Y:a Y:a Y:a F:b b R:a |", {"RAMP"},
            [](const auto&, const auto& ramp, const auto& spare, const auto& rest) {
                expect(eq(spare._samples.size(), 7UZ)) << "Z's run, then F's on the output the expiry freed";
                expect(eq(rest._samples.size(), 0UZ));
                expect(eq(tagsCarrying(spare, gr::tag::kContextReset.key()), 2)) << "Z's claim and F's";
                expect(eq(valueAt(spare, 5UZ, std::string(gr::tag::kContext.key())), std::string("FLATTOP")));
                expect(eq(tagsCarrying(ramp, gr::tag::kContextExpire.key()), 1)) << "three expiries held for the idle RAMP output arrive as one";
                expect(eq(valueAt(ramp, 1UZ, std::string(gr::tag::kContext.key())), std::string("RAMP")));
            },
            0UZ, 1U);
    };

    "an expiry naming a context frees only that context's output and switches nothing"_test = [] {
        partition(
            "Z:a F:b W:b Z:a |", {},
            [](const auto& split, const auto& first, const auto& second, const auto& rest) {
                expect(eq(first._samples.size(), 2UZ)) << "Z comes back to the output the expiry freed";
                expect(eq(second._samples.size(), 2UZ)) << "F's run goes on through the expiry";
                expect(eq(rest._samples.size(), 0UZ));
                expect(eq(tagsCarrying(first, gr::tag::kContextReset.key()), 2)) << "Z starts over";
                expect(eq(split.n_switches.value, 3U));
            },
            0UZ, 2U);
    };

    "a contexts change keeps each spare output's context unless an entry now claims it; a port that changes hands opens with gr:ctx_reset"_test = [] {
        Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{"RAMP"}}, {"n_spare_outputs", gr::Size_t{2U}}});
        split.init(split.progress);
        gr::PortOut<float>               source;
        std::array<gr::PortIn<float>, 3> sinks;
        gr::PortIn<float>                rest;
        expect(source.connect(split.in).has_value()) << fatal;
        for (std::size_t port = 0UZ; port < sinks.size(); ++port) {
            expect(split.out[port].connect(sinks[port]).has_value()) << fatal;
        }
        expect(split.unmatched.connect(rest).has_value()) << fatal;
        expect(split.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
        const auto play = [&source, &split](std::string_view context) {
            {
                auto span = source.reserve<gr::SpanReleasePolicy::ProcessAll>(2UZ);
                span.publishTag(gr::property_map{gr::tag::kContext(std::string(context))}, 0UZ);
                std::ranges::fill(span, 1.f);
                span.publish(2UZ);
            }
            std::ignore = split.work(2UZ);
        };
        const auto opening = [](gr::PortIn<float>& sink) { // the context and gr:ctx_reset of each run opened since the last call
            auto                     span = sink.get<gr::SpanReleasePolicy::ProcessAll>(sink.streamReader().available());
            std::vector<std::string> runs;
            for (const auto& tag : span.rawTags()) {
                if (tag.map.contains(gr::tag::kContext.key())) {
                    runs.push_back(std::format("{}{}", tag.map.value_or<std::string_view>(gr::tag::kContext.key(), ""), tag.map.contains(gr::tag::kContextReset.key()) ? "+reset" : ""));
                }
            }
            return runs;
        };
        const auto changeTo = [&split](std::vector<std::string> contexts, gr::Size_t nSpare) {
            std::ignore = split.settings().set({{"contexts", std::move(contexts)}, {"n_spare_outputs", nSpare}});
            std::ignore = split.settings().applyStagedParameters();
        };

        play("FLATTOP");
        play("OTHER");
        expect(opening(sinks[1]) == std::vector<std::string>{"FLATTOP+reset"});
        expect(opening(sinks[2]) == std::vector<std::string>{"OTHER+reset"});

        changeTo({"MOVED"}, 2U);
        play("FLATTOP");
        expect(opening(sinks[1]) == std::vector<std::string>{"FLATTOP"}) << "an unrelated change of the same length keeps the spare and its state";

        changeTo({"MOVED", "OTHER"}, 1U);
        play("OTHER");
        play("FLATTOP");
        expect(opening(sinks[1]) == std::vector<std::string>{"OTHER+reset"}) << "OTHER's new entry takes the port FLATTOP's state is in";
        expect(opening(sinks[2]) == std::vector<std::string>{"FLATTOP+reset"}) << "FLATTOP keeps its spare, now on the port OTHER's state is in";
        expect(eq(split.n_no_free_output_runs.value, 0U));
    };

    "a claim of a spare output another context left full waits there, and opens with gr:ctx_reset once"_test = [] {
        Demux<float, 0UZ, Routing::context> split({{"contexts", std::vector<std::string>{}}, {"n_spare_outputs", gr::Size_t{1U}}});
        split.init(split.progress);
        gr::PortOut<float> source;
        gr::PortIn<float>  sink;
        gr::PortIn<float>  rest;
        expect(source.connect(split.in).has_value()) << fatal;
        expect(split.out[0].connect(sink).has_value()) << fatal;
        expect(split.unmatched.connect(rest).has_value()) << fatal;
        expect(split.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
        const std::size_t room = split.out[0].buffer().streamBuffer.size();
        expect(fatal(ge(split.in.buffer().streamBuffer.size(), room)));
        const auto play = [&source](gr::property_map opening, std::size_t nSamples) {
            auto span = source.reserve<gr::SpanReleasePolicy::ProcessAll>(nSamples);
            span.publishTag(std::move(opening), 0UZ);
            std::ranges::fill(span, 1.f);
            span.publish(nSamples);
        };
        const auto resetsAt = [&sink] {
            auto                     span = sink.get<gr::SpanReleasePolicy::ProcessAll>(sink.streamReader().available());
            std::vector<std::size_t> at;
            for (const auto& tag : span.rawTags()) {
                if (tag.map.contains(gr::tag::kContextReset.key())) {
                    at.push_back(tag.index);
                }
            }
            return std::pair{span.size(), at};
        };

        play({gr::tag::kContext(std::string("A"))}, room);
        std::ignore = split.work(room);
        play({gr::tag::kContext(std::string("B")), gr::tag::kContextTime(std::uint64_t{1U}), gr::tag::kContextExpire(std::numeric_limits<std::uint64_t>::max())}, 1UZ);
        std::ignore                    = split.work(1UZ);
        std::ignore                    = split.work(1UZ); // the output A left full: B waits
        const auto [heldBack, firstAt] = resetsAt();
        std::ignore                    = split.work(1UZ);
        const auto [released, laterAt] = resetsAt();
        expect(eq(heldBack, room));
        expect(eq(released, 1UZ)) << "B's sample once the output has space";
        std::vector<std::size_t> resets = firstAt;
        resets.insert(resets.end(), laterAt.begin(), laterAt.end());
        expect(resets == std::vector<std::size_t>{0UZ, room}) << std::format("A's claim and B's, each once: {}", resets);
        expect(eq(rest.streamReader().available(), 0UZ)) << "the claim waits on its output, not on unmatched";
        expect(eq(split.n_no_free_output_runs.value, 0U));
    };
};

enum class Expiry : std::uint8_t { withNewContext, targeted, none };

struct PoolOutcome {
    std::array<std::vector<float>, 3UZ>              sums;           // per spare output, a running sum of its samples
    std::array<std::vector<gr::DataSet<float>>, 3UZ> averages;       // per spare output, its captures averaged
    std::array<std::vector<std::string>, 3UZ>        storedContexts; // per spare output, those its capture block holds settings for
    std::size_t                                      unmatched        = 0UZ;
    gr::Size_t                                       noFreeOutputRuns = 0U;
};

constexpr std::size_t   kOccurrence = 10UZ; // samples per occurrence of a context
constexpr std::uint64_t kMs         = 1'000'000U;
constexpr std::uint64_t kAnchorNs   = 1'700'000'000'000'000'000U;

/** occurrence k of `pattern` starts at sample 10 k and 10 k ms in the context of its letter, over a ramp (sample s is s), into a context Demux of three spare outputs;
 * each output feeds a running sum, and a capture (2 samples before each occurrence, 5 from it) holding a `signal_name` per context, averaged */
[[nodiscard]] PoolOutcome runPool(std::string_view pattern, Expiry expiry) {
    using namespace boost::ut;
    gr::testing::GraphFixture fixture;
    const auto                nSamples = static_cast<gr::Size_t>((pattern.size() + 1UZ) * kOccurrence);
    auto&                     source   = fixture.emplace<gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", 1'000.f}, {"n_samples_max", nSamples}, {"mark_tag", false}});
    const std::uint64_t       before   = kAnchorNs + 85U * kMs; // after the last B (70 ms) and the C (80 ms), before the As that follow
    bool                      firstD   = true;
    for (std::size_t k = 0UZ; k < pattern.size(); ++k) {
        const std::uint64_t at   = kAnchorNs + k * kOccurrence * kMs;
        const bool          newD = pattern[k] == 'D' && std::exchange(firstD, false);
        if (newD && expiry == Expiry::targeted) {
            source._tags.push_back({k * kOccurrence - 5UZ, {gr::tag::kContext(std::string("B")), gr::tag::kContextExpire(before)}});
        }
        gr::property_map tag{gr::tag::kTriggerName(std::string("bpc")), gr::tag::kTriggerTime(at), gr::tag::kContext(std::string(1UZ, pattern[k])), gr::tag::kContextTime(at)};
        if (newD && expiry == Expiry::withNewContext) {
            tag.insert_or_assign(std::string_view{gr::tag::kContextExpire.key()}, before);
        }
        source._tags.push_back({k * kOccurrence, std::move(tag)});
    }
    auto& split = fixture.emplace<Demux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{}}, {"n_spare_outputs", gr::Size_t{3U}}});
    auto& rest  = fixture.emplace<Collect>();
    expect(fixture.connect<"out", "in">(source, split).has_value());
    expect(fixture.graph.connect(split, gr::PortDefinition{std::string("unmatched")}, rest, gr::PortDefinition{std::string("in")}).has_value());

    std::array<Collect*, 3UZ>                              sums{};
    std::array<gr::basic::StreamToDataSet<float>*, 3UZ>    captures{};
    std::array<gr::testing::DataSetCollector<float>*, 3UZ> averages{};
    for (std::size_t output = 0UZ; output < 3UZ; ++output) {
        auto& sum        = fixture.emplace<RunningSum>();
        sums[output]     = &fixture.emplace<Collect>();
        captures[output] = &fixture.emplace<gr::basic::StreamToDataSet<float>>({{"filter", std::string("bpc")}, {"n_pre", gr::Size_t{2U}}, {"n_post", gr::Size_t{5U}}});
        auto& average    = fixture.emplace<gr::filter::DataSetAverage<float>>({{"n_frames", gr::Size_t{4U}}});
        averages[output] = &fixture.emplace<gr::testing::DataSetCollector<float>>();
        for (const std::string context : {"A", "B", "C", "D"}) {
            expect(captures[output]->settings().set({{"signal_name", context}}, gr::SettingsCtx(kAnchorNs - 1000U * kMs, context)).empty());
        }
        const gr::PortDefinition port{std::format("out#{}", output)};
        expect(fixture.graph.connect(split, port, sum, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.graph.connect(split, port, *captures[output], gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.connect<"out", "in">(sum, *sums[output]).has_value());
        expect(fixture.connect<"out", "in">(*captures[output], average).has_value());
        expect(fixture.connect<"out", "in">(average, *averages[output]).has_value());
    }
    expect(fixture.run().has_value()) << "the graph finishes";

    PoolOutcome outcome;
    outcome.unmatched        = rest._samples.size();
    outcome.noFreeOutputRuns = split.n_no_free_output_runs.value;
    for (std::size_t output = 0UZ; output < 3UZ; ++output) {
        outcome.sums[output]           = sums[output]->_samples;
        outcome.averages[output]       = averages[output]->_sets;
        outcome.storedContexts[output] = std::ranges::to<std::vector<std::string>>(captures[output]->settings().getStoredAll() | std::views::keys);
    }
    return outcome;
}

/** the running sum restarted at the first sample of the last `n` samples */
[[nodiscard]] bool restartedFor(const std::vector<float>& sums, std::size_t n, float firstSample) { return sums.size() >= n && sums[sums.size() - n] == firstSample; }

/** the newest average holds one capture, of the context of `name`, of samples from `firstSample` on only */
[[nodiscard]] bool averagesOnlyFrom(const std::vector<gr::DataSet<float>>& averages, std::string_view name, float firstSample) {
    if (averages.empty()) {
        return false;
    }
    const gr::DataSet<float>& newest = averages.back();
    const std::size_t         length = newest.signal_values.size() / 2UZ;
    const bool                fresh  = newest.meta_information[0].value_or<gr::Size_t>(gr::kDataSetCountKey, 0U) == 1U;
    const bool                own    = std::ranges::all_of(std::span(newest.signal_values).first(length), [firstSample](float mean) { return mean >= firstSample; });
    return fresh && own && std::string_view{newest.signal_names[0]} == std::format("{} mean", name);
}

const boost::ut::suite<"Demux spare outputs, end to end"> _demuxSpareOutputsEndToEnd = [] {
    using namespace boost::ut;

    "ABABBAABCAAAAAA, then D with an expiry after the last B and C: D takes B's output and starts over, A keeps its own and its settings"_test = [] {
        const PoolOutcome found = runPool("ABABBAABCAAAAAADDAB", Expiry::withNewContext);
        expect(eq(found.unmatched, 0UZ));
        expect(eq(found.noFreeOutputRuns, 0U));
        expect(restartedFor(found.sums[1], 2UZ * kOccurrence, 150.f)) << std::format("D's sum starts at its first sample, 150: {}", found.sums[1]);
        expect(eq(found.sums[1].back(), 3190.f)) << "the samples 150 to 169, none of B";
        expect(averagesOnlyFrom(found.averages[1], "D", 150.f)) << "D's average, under D's pre-stored signal name, holds no capture of B";
        expect(found.storedContexts[1] == std::vector<std::string>{"", "D"}) << "on B's former branch only D's settings survive";
        expect(found.storedContexts[0] == std::vector<std::string>{"", "A"}) << "A, seen after the expiry time, keeps its settings";
        expect(!found.averages[0].empty() && found.averages[0].back().signal_names[0] == "A mean") << "A's captures still carry A's settings";
        expect(restartedFor(found.sums[2], 2UZ * kOccurrence, 180.f)) << std::format("a returning B takes C's freed output and starts over: {}", found.sums[2]);
    };

    "ABABBAABCAAAAAA, an expiry of B alone, then D: D takes B's output and starts over, C keeps its own"_test = [] {
        const PoolOutcome found = runPool("ABABBAABCAAAAAADDAB", Expiry::targeted);
        expect(restartedFor(found.sums[1], 2UZ * kOccurrence, 150.f)) << std::format("{}", found.sums[1]);
        expect(eq(found.sums[1].back(), 3190.f));
        expect(averagesOnlyFrom(found.averages[1], "D", 150.f));
        expect(found.storedContexts[1] == std::vector<std::string>{"", "A", "C", "D"}) << "only B's settings expire";
        expect(found.storedContexts[0] == std::vector<std::string>{"", "A", "C", "D"});
        expect(eq(found.noFreeOutputRuns, 1U)) << "the returning B finds A, D and C holding the three outputs";
        expect(eq(found.unmatched, 2UZ * kOccurrence));
    };

    "ABABBAABCAAAAAA, then D without an expiry: D finds no free output and B's branch keeps its state"_test = [] {
        const PoolOutcome found = runPool("ABABBAABCAAAAAADDAB", Expiry::none);
        expect(eq(found.noFreeOutputRuns, 2U)) << "both runs of D";
        expect(eq(found.unmatched, 2UZ * kOccurrence));
        expect(restartedFor(found.sums[1], 2UZ * kOccurrence, 1860.f)) << std::format("B's sum goes on from 1680, its earlier samples: {}", found.sums[1]);
        for (const std::vector<std::string>& stored : found.storedContexts) {
            expect(stored == std::vector<std::string>{"", "A", "B", "C", "D"});
        }
    };
};

} // namespace qa_demux

namespace qa_mux {
using namespace gr::blocks::trigger;
using gr::basic::Mux;
using gr::basic::Routing;
using gr::trigger_test::EventScript;

[[nodiscard]] const gr::property_map& low() {
    static const gr::property_map map{{"a", 1.f}, {"b", 2.f}, {"c", 3.f}, {"d", 4.f}};
    return map;
}

[[nodiscard]] const gr::property_map& high() {
    static const gr::property_map map{{"a", 11.f}, {"b", 12.f}, {"c", 13.f}, {"d", 14.f}};
    return map;
}

[[nodiscard]] gr::property_map contextNamed(std::string context) { //
    return gr::property_map{{std::string(gr::tag::kContext.key()), std::move(context)}, {std::string(gr::tag::kTriggerName.key()), std::string("switch")}};
}

const boost::ut::suite<"Mux"> _mux = [] {
    using namespace boost::ut;

    "the selected input reaches the output and the other does not"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     ramp    = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b c d |")}, {"sample_values", low()}});
        auto&                     flatTop = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b c d |")}, {"sample_values", high()}});
        auto&                     control = fixture.emplace<EventScript>();
        auto&                     mux     = fixture.emplace<Mux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        auto&                     sink    = fixture.emplace<gr::trigger_test::CollectingSink<float>>();
        control._events.push_back(contextNamed("RAMP"));
        control._stopWhenDone = false;

        expect(fixture.graph.connect(control, gr::PortDefinition{std::string("evtOut")}, mux, gr::PortDefinition{std::string("evtIn")}).has_value());
        expect(fixture.graph.connect(ramp, gr::PortDefinition{std::string("out")}, mux, gr::PortDefinition{std::string("in#0")}).has_value());
        expect(fixture.graph.connect(flatTop, gr::PortDefinition{std::string("out")}, mux, gr::PortDefinition{std::string("in#1")}).has_value());
        expect(fixture.graph.connect(mux, gr::PortDefinition{std::string("out")}, sink, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value());

        expect(!sink._collected.empty()) << "the selected input was forwarded";
        expect(std::ranges::all_of(sink._collected, [](float sample) { return sample < 10.f; })) << "every sample came from the low source, which is the one RAMP names";
        expect(eq(mux.n_switches.value, gr::Size_t{1}));
        expect(gt(mux.n_dropped.value, gr::Size_t{0})) << "the un-selected input was read and dropped, as Demux does with an unclaimed context";
    };

    "a FAIR context selects the input of the most specific selector it matches"_test = [] {
        gr::testing::GraphFixture      fixture;
        auto&                          chain    = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b c d |")}, {"sample_values", low()}});
        auto&                          sequence = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b c d |")}, {"sample_values", high()}});
        auto&                          control  = fixture.emplace<EventScript>();
        const std::vector<std::string> nested{"FAIR.SELECTOR.C=1", "FAIR.SELECTOR.C=1:S=2"};
        auto&                          mux  = fixture.emplace<Mux<float, 0UZ, Routing::context>>({{"contexts", nested}});
        auto&                          sink = fixture.emplace<gr::trigger_test::CollectingSink<float>>();
        control._events.push_back(contextNamed("FAIR.SELECTOR.C=1:S=2:P=7"));
        control._stopWhenDone = false;

        expect(fixture.graph.connect(control, gr::PortDefinition{std::string("evtOut")}, mux, gr::PortDefinition{std::string("evtIn")}).has_value());
        expect(fixture.graph.connect(chain, gr::PortDefinition{std::string("out")}, mux, gr::PortDefinition{std::string("in#0")}).has_value());
        expect(fixture.graph.connect(sequence, gr::PortDefinition{std::string("out")}, mux, gr::PortDefinition{std::string("in#1")}).has_value());
        expect(fixture.graph.connect(mux, gr::PortDefinition{std::string("out")}, sink, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value());

        expect(!sink._collected.empty());
        expect(std::ranges::all_of(sink._collected, [](float sample) { return sample > 10.f; })) << "C=1:S=2 is more specific than C=1";
        expect(eq(mux.n_unmatched.value, gr::Size_t{0}));
    };

    "contexts that claim one context twice are refused and the previous ones kept"_test = [] {
        Mux<float, 0UZ, Routing::context> mux({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        mux.init(mux.progress);
        std::ignore = mux.settings().set({{"contexts", std::vector<std::string>{"FAIR.SELECTOR.C=1:S=2", "FAIR.SELECTOR.S=2:C=1"}}});
        std::ignore = mux.settings().applyStagedParameters();
        expect(std::ranges::equal(mux.contexts.value, std::vector<std::string>{"RAMP", "FLATTOP"}));
    };

    "a context naming no input is counted and changes nothing"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     ramp    = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b |")}, {"sample_values", low()}});
        auto&                     control = fixture.emplace<EventScript>();
        auto&                     mux     = fixture.emplace<Mux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP"}}});
        auto&                     sink    = fixture.emplace<gr::trigger_test::CollectingSink<float>>();
        control._events.push_back(contextNamed("CALIBRATION"));
        control._stopWhenDone = false;

        expect(fixture.graph.connect(control, gr::PortDefinition{std::string("evtOut")}, mux, gr::PortDefinition{std::string("evtIn")}).has_value());
        expect(fixture.graph.connect(ramp, gr::PortDefinition{std::string("out")}, mux, gr::PortDefinition{std::string("in#0")}).has_value());
        expect(fixture.graph.connect(mux, gr::PortDefinition{std::string("out")}, sink, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value());

        expect(eq(mux.n_unmatched.value, gr::Size_t{1}));
        expect(eq(mux.n_switches.value, gr::Size_t{0}));
        expect(sink._collected.empty()) << "nothing is selected, so nothing is forwarded";
    };

    "with no context yet nothing is forwarded"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     ramp = fixture.emplace<MarbleSource<float>>({{"script", std::string("a b |")}, {"sample_values", low()}});
        auto&                     mux  = fixture.emplace<Mux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP"}}});
        auto&                     sink = fixture.emplace<gr::trigger_test::CollectingSink<float>>();

        expect(fixture.graph.connect(ramp, gr::PortDefinition{std::string("out")}, mux, gr::PortDefinition{std::string("in#0")}).has_value());
        expect(fixture.graph.connect(mux, gr::PortDefinition{std::string("out")}, sink, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value());

        expect(sink._collected.empty()) << "a stream whose state is unknown is not a stream in the first state";
    };

    "inputs one ahead of the other move on together, so a switch keeps each output sample on its input index"_test = [] {
        Mux<float, 0UZ, Routing::context> mux({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP"}}});
        mux.init(mux.progress);
        std::array<gr::PortOut<float>, 2UZ> sources;
        gr::EventPortOut                    control;
        gr::PortIn<float>                   sink;
        for (std::size_t k = 0UZ; k < sources.size(); ++k) {
            expect(sources[k].connect(mux.in[k]).has_value()) << fatal;
        }
        expect(control.connect(mux.evtIn).has_value()) << fatal;
        expect(mux.out.connect(sink).has_value()) << fatal;
        expect(mux.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;

        std::array<std::size_t, 2UZ> written{};
        const auto                   publish = [&](std::size_t k, std::size_t n) { // input k carries 1000 * k + its index
            auto span = sources[k].streamWriter().reserve<gr::SpanReleasePolicy::ProcessAll>(n);
            for (std::size_t i = 0UZ; i < n; ++i) {
                span[i] = 1000.f * static_cast<float>(k) + static_cast<float>(written[k] + i);
            }
            span.publish(n);
            written[k] += n;
        };
        const auto select = [&](std::string context) {
            auto span = control.reserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            expect(gr::emit(span, 0UZ, gr::property_map_view{contextNamed(std::move(context))}).has_value()) << fatal;
            span.publish(1UZ);
        };

        select("RAMP");
        publish(0UZ, 64UZ);
        publish(1UZ, 32UZ); // one source, its second channel not yet all written
        std::ignore = mux.work();
        select("FLATTOP");
        publish(1UZ, 32UZ);
        std::ignore = mux.work();

        auto received = sink.streamReader().get<gr::SpanReleasePolicy::ProcessAll>(sink.streamReader().available());
        expect(eq(received.size(), 64UZ)) << fatal;
        for (std::size_t i = 0UZ; i < received.size(); ++i) {
            const float input = i < 32UZ ? 0.f : 1000.f;
            expect(eq(received[i], input + static_cast<float>(i))) << "output sample" << i << "is its input's sample" << i;
        }
    };

    "the input list follows the context list"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     mux = fixture.emplace<Mux<float, 0UZ, Routing::context>>({{"contexts", std::vector<std::string>{"RAMP", "FLATTOP", "CALIBRATION"}}});
        expect(eq(mux.in.size(), 3UZ));
    };
};
} // namespace qa_mux

namespace qa_predicate_switch {
using namespace gr::blocks::trigger;

[[nodiscard]] const gr::property_map& values() {
    static const gr::property_map map{{"a", 1.f}, {"b", 5.f}, {"c", -1.f}};
    return map;
}
/** L carries a level the predicates may read, H a higher one */
[[nodiscard]] const gr::property_map& tags() {
    static const gr::property_map map{{"L", gr::property_map{{"level", 0.5f}}}, {"H", gr::property_map{{"level", 2.f}}}};
    return map;
}

struct Routed {
    std::string first;
    std::string second;
    gr::Size_t  unmatched;
};

[[nodiscard]] Routed route(std::string script, std::vector<std::string> predicates, std::size_t chunk = 0UZ) {
    gr::testing::GraphFixture fixture;
    auto&                     source = fixture.emplace<MarbleSource<float>>({{"script", std::move(script)}, {"sample_values", values()}, {"sample_tags", tags()}});
    auto&                     split  = fixture.emplace<PredicateSwitch<float>>({{"predicates", std::move(predicates)}});
    auto&                     first  = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});
    auto&                     second = fixture.emplace<MarbleSink<float>>({{"sample_values", values()}, {"sample_tags", tags()}});
    if (chunk > 0UZ) {
        split.in.max_samples = chunk;
    }
    boost::ut::expect(fixture.connect<"out", "in">(source, split).has_value());
    boost::ut::expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#0")}, first, gr::PortDefinition{std::string("in")}).has_value());
    boost::ut::expect(fixture.graph.connect(split, gr::PortDefinition{std::string("out#1")}, second, gr::PortDefinition{std::string("in")}).has_value());
    boost::ut::expect(fixture.run().has_value());
    return {first.script(), second.script(), split.n_unmatched.value};
}

const boost::ut::suite<"PredicateSwitch"> _predicateSwitch = [] {
    using namespace boost::ut;

    "each sample goes to the first predicate that holds for it"_test = [] {
        const auto found = route("a b c b a |", {"x > 4", "x > 0"});
        expect(eq(found.first, std::string("b b |")));
        expect(eq(found.second, std::string("a a |")));
        expect(eq(found.unmatched, 1U)) << "the negative sample matches neither";
    };

    "a predicate reads a field of the tags seen so far"_test = [] {
        const auto found = route("L:a a H:a a |", {"x > level", "x <= level"});
        expect(eq(found.first, std::string("L:a a |"))) << "the tag travels with the sample it marks";
        expect(eq(found.second, std::string("H:a a |")));
        expect(eq(found.unmatched, 0U));
    };

    "a field no tag has carried yet matches nothing"_test = [] {
        const auto found = route("a a L:a |", {"x > level", "x > 10"});
        expect(eq(found.first, std::string("L:a |")));
        expect(eq(found.second, std::string("|")));
        expect(eq(found.unmatched, 2U));
    };

    "a predicate that does not compile never matches, and the others still route"_test = [] {
        const auto found = route("a b |", {"x >", "x > 0"});
        expect(eq(found.first, std::string("|")));
        expect(eq(found.second, std::string("a b |")));
    };

    "the routing does not depend on where the stream is cut"_test = [] {
        const auto whole = route("L:a b c H:a b a |", {"x > level", "x > 0"});
        for (const std::size_t chunk : {1UZ, 2UZ, 3UZ}) {
            const auto cut = route("L:a b c H:a b a |", {"x > level", "x > 0"}, chunk);
            expect(eq(cut.first, whole.first)) << chunk;
            expect(eq(cut.second, whole.second)) << chunk;
            expect(eq(cut.unmatched, whole.unmatched)) << chunk;
        }
    };
};
} // namespace qa_predicate_switch

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
