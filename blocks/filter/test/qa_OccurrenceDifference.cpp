#include <boost/ut.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/algorithm/dataset/DataSetHelper.hpp>
#include <gnuradio-4.0/basic/StreamToDataSet.hpp>
#include <gnuradio-4.0/filter/MovingAverage.hpp>
#include <gnuradio-4.0/filter/OccurrenceDifference.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/EventScript.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace {

using namespace boost::ut;
using gr::filter::OccurrenceDifference;

constexpr std::uint64_t kMs        = 1'000'000U;
constexpr float         kTolerance = 1e-6f; // relative above 1

struct Aggregate {
    std::uint64_t ctxTimeMs   = 0U;
    float         mean        = 0.f;
    float         variance    = 0.f;
    gr::Size_t    nDataSets   = 4U;
    float         firstSample = 0.f; // relative to the occurrence's trigger, at 1 kHz
    std::size_t   nSamples    = 4UZ;
};

/** a `DataSetAverage` output: a constant mean and variance on a 1 kHz relative-time axis, rounded as `StreamToDataSet` rounds it */
[[nodiscard]] gr::DataSet<float> averageOf(const Aggregate& aggregate) {
    gr::DataSet<float> dataSet;
    dataSet.signal_names      = {"current mean", "current variance"};
    dataSet.signal_quantities = {"current", "current"};
    dataSet.signal_units      = {"A", "(A)²"};
    dataSet.extents           = {static_cast<std::int32_t>(aggregate.nSamples)};
    dataSet.axis_names        = {"time"};
    dataSet.axis_units        = {"s"};
    dataSet.axis_values.resize(1UZ);
    for (std::size_t i = 0UZ; i < aggregate.nSamples; ++i) {
        dataSet.axis_values[0].push_back((aggregate.firstSample + static_cast<float>(i)) / 1'000.f);
    }
    dataSet.signal_values.assign(aggregate.nSamples, aggregate.mean);
    dataSet.signal_values.insert(dataSet.signal_values.end(), aggregate.nSamples, aggregate.variance);
    dataSet.signal_ranges.resize(2UZ);
    gr::property_map meta;
    meta.insert_or_assign(gr::tag::kContextTime.key(), aggregate.ctxTimeMs * kMs);
    meta.insert_or_assign(gr::kDataSetCountKey, aggregate.nDataSets);
    dataSet.meta_information.assign(2UZ, meta);
    dataSet.timing_events.resize(2UZ);
    return dataSet;
}

[[nodiscard]] std::uint64_t ctxTimeMsOf(const gr::DataSet<float>& dataSet, std::string_view key) {
    const std::uint64_t ns = dataSet.meta_information[0].value_or<std::uint64_t>(key, 0U);
    return ns / kMs;
}

[[nodiscard]] bool allNear(std::span<const float> values, float expected) {
    const float tolerance = kTolerance * std::max(1.f, std::abs(expected));
    return std::ranges::all_of(values, [&](float value) { return std::abs(value - expected) <= tolerance; });
}

[[nodiscard]] bool flagged(const gr::DataSet<float>& dataSet, std::string_view flag) {
    const gr::property_map_view meta{dataSet.meta_information.front()};
    const auto                  details = meta.get_if<gr::property_map_view>(gr::tag::kTriggerMetaInfo.key());
    if (!details) {
        return false;
    }
    const auto flags = details->get_if<gr::property_map_view>(gr::tag::kAcquisitionFlags.key());
    return flags && flags->contains(flag);
}

using Pairs = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

/** a running `OccurrenceDifference`, its inputs written by the test and its work calls stepped by it */
struct DifferenceRig {
    gr::property_map                settings;
    OccurrenceDifference<float>     block;
    gr::PortOut<gr::DataSet<float>> sourceA;
    gr::PortOut<gr::DataSet<float>> sourceB;
    gr::PortIn<gr::DataSet<float>>  sink;
    std::vector<gr::DataSet<float>> received;

    explicit DifferenceRig(gr::property_map settings_) : settings(settings_), block(std::move(settings_)) {
        expect(sourceA.connect(block.a).has_value()) << fatal;
        expect(sourceB.connect(block.b).has_value()) << fatal;
        expect(block.out.connect(sink).has_value()) << fatal;
        block.init(block.progress);
        expect(block.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
    }

    void write(gr::PortOut<gr::DataSet<float>>& port, const gr::DataSet<float>& dataSet) {
        auto span = port.streamWriter().reserve<gr::SpanReleasePolicy::ProcessAll>(1UZ);
        span[0]   = dataSet;
        span.publish(1UZ);
    }

    void writeEnd(gr::PortOut<gr::DataSet<float>>& port) { port.publishTag(gr::property_map{{std::string(gr::tag::kEndOfStream.key()), true}}, 0UZ); }

    void step() {
        std::ignore = block.work(std::numeric_limits<std::size_t>::max());
        auto out    = sink.streamReader().get<gr::SpanReleasePolicy::ProcessAll>(sink.streamReader().available());
        received.insert(received.end(), out.begin(), out.end());
    }

    /** "A10" sends A at ctx_time 10 ms, "B20" B at 20 ms, "endA" and "endB" end an input */
    void writeArrival(std::string_view arrival) {
        gr::PortOut<gr::DataSet<float>>& port = arrival.front() == 'A' || arrival.back() == 'A' ? sourceA : sourceB;
        if (arrival.starts_with("end")) {
            writeEnd(port);
            return;
        }
        std::uint64_t ms = 0U;
        std::ignore      = std::from_chars(arrival.data() + 1, arrival.data() + arrival.size(), ms);
        write(port, averageOf({.ctxTimeMs = ms}));
    }

    /** plays a whole run, one work call per arrival, and expects a second block given all of it in one work call to end with the same pairs and counters */
    void play(const std::vector<std::string_view>& arrivals) {
        for (const std::string_view arrival : arrivals) {
            writeArrival(arrival);
            step();
        }
        DifferenceRig atOnce(settings);
        for (const std::string_view arrival : arrivals) {
            atOnce.writeArrival(arrival);
        }
        atOnce.step();
        const Pairs inOneCall = atOnce.pairs();
        expect(std::ranges::equal(pairs(), inOneCall)) << std::format("arrivals {}: {} vs {} in one work call", arrivals, pairs(), inOneCall);
        const std::array<gr::Size_t, 7> countedAtOnce = atOnce.counters();
        expect(std::ranges::equal(counters(), countedAtOnce)) << std::format("arrivals {}: counters {} vs {} at once", arrivals, counters(), countedAtOnce);
    }

    /** (B's ctx_time, its A's ctx_time) in ms, in output order */
    [[nodiscard]] Pairs pairs() const {
        Pairs found;
        for (const gr::DataSet<float>& difference : received) {
            found.emplace_back(ctxTimeMsOf(difference, gr::tag::kContextTime.key()), ctxTimeMsOf(difference, "a_ctx_time"));
        }
        return found;
    }

    [[nodiscard]] std::array<gr::Size_t, 7> counters() const {
        const OccurrenceDifference<float>& counted = block;
        return {counted.n_pairs, counted.n_unpaired, counted.n_late, counted.n_undated, counted.n_overflow, counted.n_mismatched, counted.n_single_dataset};
    }
};

/** emits its DataSets, then ends its stream */
struct ScriptedDataSets : gr::Block<ScriptedDataSets> {
    gr::PortOut<gr::DataSet<float>> out;

    GR_MAKE_REFLECTABLE(ScriptedDataSets, out);

    std::vector<gr::DataSet<float>> _sets;
    std::size_t                     _next = 0UZ;

    gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        const std::size_t n = std::min(outSpan.size(), _sets.size() - _next);
        std::ranges::copy(_sets.begin() + static_cast<std::ptrdiff_t>(_next), _sets.begin() + static_cast<std::ptrdiff_t>(_next + n), outSpan.begin());
        outSpan.publish(n);
        _next += n;
        if (_next == _sets.size()) {
            this->requestStop();
            return gr::work::Status::DONE;
        }
        return gr::work::Status::OK;
    }
};

constexpr std::uint64_t kAnchorNs = 1'800'000'000'000'000'000U;
constexpr std::size_t   kBpc      = 10UZ; // samples at 1 kHz, 10 ms per beam process

using Counts = std::array<gr::Size_t, 5>; // n_pairs, n_unpaired, n_undated, n_single_dataset, A's n_incomplete

struct Chain {
    std::vector<gr::DataSet<float>> capturesA;
    std::vector<gr::DataSet<float>> differences;
    Counts                          counts{};
};

/** beam process k of `pattern` starts at sample 10 k and 10 k ms in the context of its letter, over a ramp (sample s is s);
 * each occurrence of A and of B is captured from 2 samples before it to `nPost` after, averaged over two per context, then B minus A */
[[nodiscard]] Chain captureAverageDifference(std::string_view pattern, gr::Size_t nPost) {
    gr::testing::GraphFixture fixture;
    const auto                nSamples = static_cast<gr::Size_t>((pattern.size() + 1UZ) * kBpc);
    const gr::property_map    sourceSettings{{"sample_rate", 1'000.f}, {"n_samples_max", nSamples}, {"mark_tag", false}};
    auto&                     source = fixture.emplace<gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>(sourceSettings);
    for (std::size_t k = 0UZ; k < pattern.size(); ++k) {
        const std::uint64_t startNs = kAnchorNs + k * kBpc * kMs;
        const std::string   context(1UZ, pattern[k]);
        const auto          name = gr::tag::kTriggerName(std::string("bpc"));
        source._tags.push_back({k * kBpc, {name, gr::tag::kTriggerTime(startNs), gr::tag::kContext(context), gr::tag::kContextTime(startNs)}});
    }
    const gr::property_map window{{"n_pre", gr::Size_t{2U}}, {"n_post", nPost}};
    gr::property_map       captureA = window;
    captureA.insert_or_assign(std::string_view{"filter"}, std::string("bpc/A"));
    gr::property_map captureB = window;
    captureB.insert_or_assign(std::string_view{"filter"}, std::string("bpc/B"));
    auto& toDataSetA = fixture.emplace<gr::basic::StreamToDataSet<float>>(captureA);
    auto& toDataSetB = fixture.emplace<gr::basic::StreamToDataSet<float>>(captureB);
    auto& capturedA  = fixture.emplace<gr::testing::DataSetCollector<float>>();
    auto& averageA   = fixture.emplace<gr::filter::DataSetAverage<float>>({{"n_frames", gr::Size_t{2U}}});
    auto& averageB   = fixture.emplace<gr::filter::DataSetAverage<float>>({{"n_frames", gr::Size_t{2U}}});
    auto& difference = fixture.emplace<OccurrenceDifference<float>>();
    auto& sink       = fixture.emplace<gr::testing::DataSetCollector<float>>();
    expect(fixture.connect<"out", "in">(source, toDataSetA).has_value());
    expect(fixture.connect<"out", "in">(source, toDataSetB).has_value());
    expect(fixture.connect<"out", "in">(toDataSetA, capturedA).has_value());
    expect(fixture.connect<"out", "in">(toDataSetA, averageA).has_value());
    expect(fixture.connect<"out", "in">(toDataSetB, averageB).has_value());
    expect(fixture.connect<"out", "a">(averageA, difference).has_value());
    expect(fixture.connect<"out", "b">(averageB, difference).has_value());
    expect(fixture.connect<"out", "in">(difference, sink).has_value());
    expect(fixture.run().has_value()) << "the graph finishes";
    const Counts counts{difference.n_pairs, difference.n_unpaired, difference.n_undated, difference.n_single_dataset, averageA.n_incomplete};
    return Chain{.capturesA = capturedA._sets, .differences = sink._sets, .counts = counts};
}

struct Expected {
    std::uint64_t bMs        = 0U; // ctx_time after the anchor
    std::uint64_t aMs        = 0U;
    float         difference = 0.f;
    float         variance   = 0.f;
    gr::Size_t    nA         = 2U;
    std::size_t   nSamples   = 7UZ;
};

void expectDifference(const gr::DataSet<float>& set, const Expected& expected) {
    const std::size_t n = set.axis_values[0].size();
    expect(eq(n, expected.nSamples));
    expect(eq(ctxTimeMsOf(set, gr::tag::kContextTime.key()), kAnchorNs / kMs + expected.bMs));
    expect(eq(ctxTimeMsOf(set, "a_ctx_time"), kAnchorNs / kMs + expected.aMs));
    expect(allNear(std::span(set.signal_values).first(n), expected.difference)) << std::format("B{}: {}", expected.bMs, set.signal_values);
    expect(allNear(std::span(set.signal_values).last(n), expected.variance)) << std::format("B{}: {}", expected.bMs, set.signal_values);
    expect(eq(set.meta_information[0].value_or<gr::Size_t>("n_a", 0U), expected.nA));
    expect(eq(set.meta_information[0].value_or<gr::Size_t>("n_b", 0U), 2U));
    expect(eq(flagged(set, "single_dataset"), expected.nA == 1U));
    expect(gr::dataset::checkConsistency(set, "difference").has_value());
}

const auto pairing = [] {
    const gr::property_map withinFifty{{"max_age", 0.05}};
    const gr::property_map lateBy30{{"max_age", 0.05}, {"max_lateness", 0.03}};
    const gr::property_map pendingTwo{{"max_pending", gr::Size_t(2)}};
    const Pairs            kTimeline{{20U, 10U}, {50U, 40U}, {80U, 70U}};

    "each B pairs with the A before it, whatever the order the two inputs arrive in"_test = [&] {
        for (const auto& arrivals : std::vector<std::vector<std::string_view>>{
                 {"A10", "B20", "A40", "B50", "A70", "B80", "endA", "endB"}, // interleaved
                 {"B20", "B50", "B80", "A10", "A40", "A70", "endA", "endB"}, // all B first: A late by any amount
                 {"A10", "A40", "A70", "B20", "B50", "B80", "endA", "endB"}, // all A first
                 {"A10", "A40", "A70", "endA", "B20", "B50", "B80", "endB"}, // A ended before any B
             }) {
            DifferenceRig rig(withinFifty);
            rig.play(arrivals);
            expect(rig.pairs() == kTimeline) << std::format("arrivals {}: {}", arrivals, rig.pairs());
            expect(eq(rig.block.n_pairs.value, 3U));
        }
    };

    "an A arriving out of order within max_lateness still pairs; without it, it is late and the B takes the A before"_test = [&] {
        DifferenceRig within(lateBy30);
        within.play({"A10", "B20", "A70", "A40", "B50", "B80", "endA", "endB"});
        expect(within.pairs() == kTimeline) << std::format("{}", within.pairs());
        expect(eq(within.block.n_late.value, 0U)) << "A40 sits exactly at 70 − 30: not late";

        DifferenceRig without(withinFifty);
        without.play({"A10", "B20", "A70", "A40", "B50", "B80", "endA", "endB"});
        expect(std::ranges::equal(without.pairs(), Pairs{{20U, 10U}, {50U, 10U}, {80U, 70U}})) << std::format("{}", without.pairs());
        expect(eq(without.block.n_late.value, 1U));
    };

    "a DataSet flagged ctx_reset drops what its input holds undecided, a mere context change nothing"_test = [&] {
        const auto resetting = [](std::uint64_t ms) {
            gr::DataSet<float> dataSet = averageOf({.ctxTimeMs = ms});
            gr::tag::setAcquisitionFlag(dataSet.meta_information[0], gr::tag::kContextReset.shortKey());
            return dataSet;
        };
        DifferenceRig afterA(withinFifty);
        afterA.writeArrival("A10");
        afterA.step();
        afterA.write(afterA.sourceA, resetting(40U));
        afterA.step();
        for (const std::string_view arrival : {"B20", "B50", "endA", "endB"}) {
            afterA.writeArrival(arrival);
            afterA.step();
        }
        expect(std::ranges::equal(afterA.pairs(), Pairs{{50U, 40U}})) << std::format("A10 is gone, so B20 finds no A: {}", afterA.pairs());
        expect(eq(afterA.block.n_unpaired.value, 1U));

        DifferenceRig afterB(withinFifty);
        for (const std::string_view arrival : {"A10", "B20"}) {
            afterB.writeArrival(arrival);
            afterB.step();
        }
        afterB.write(afterB.sourceB, resetting(30U));
        afterB.step();
        for (const std::string_view arrival : {"A40", "endA", "endB"}) {
            afterB.writeArrival(arrival);
            afterB.step();
        }
        expect(std::ranges::equal(afterB.pairs(), Pairs{{30U, 10U}})) << std::format("the waiting B20 is dropped: {}", afterB.pairs());
    };

    "an A exactly max_lateness behind is not late, so a B at its ctx_time waits for it"_test = [&] {
        DifferenceRig rig(lateBy30);
        rig.play({"A10", "B20", "A50", "A20", "endA", "endB"});
        expect(std::ranges::equal(rig.pairs(), Pairs{{20U, 20U}})) << std::format("{}", rig.pairs());
        expect(eq(rig.block.n_late.value, 0U));
    };

    "Bs arriving out of order within max_lateness leave in ctx_time order"_test = [&] {
        DifferenceRig rig(lateBy30);
        rig.play({"A10", "A40", "A70", "B20", "B80", "B50", "endA", "endB"});
        expect(rig.pairs() == kTimeline) << std::format("{}", rig.pairs());

        DifferenceRig decidedOnArrival(lateBy30);
        decidedOnArrival.play({"A10", "A40", "A70", "A100", "A120", "B20", "B80", "B50", "endA", "endB"});
        expect(decidedOnArrival.pairs() == kTimeline) << std::format("{}", decidedOnArrival.pairs());
    };

    "a waiting B keeps its A, however far the Bs after it have run"_test = [&] {
        DifferenceRig waiting(lateBy30);
        waiting.play({"B20", "A10", "A40", "B80", "A70", "endA", "endB"});
        DifferenceRig ordered(lateBy30);
        ordered.play({"A10", "A40", "A70", "B20", "B80", "endA", "endB"});
        expect(std::ranges::equal(waiting.pairs(), Pairs{{20U, 10U}, {80U, 70U}})) << std::format("{}", waiting.pairs());
        expect(std::ranges::equal(waiting.pairs(), ordered.pairs())) << std::format("{} vs {}", waiting.pairs(), ordered.pairs());
    };

    "an A is let go once a later A is no later than any B still to be decided"_test = [&] {
        DifferenceRig rig({});
        rig.play({"A10", "B20", "A40", "B50", "A70"});
        expect(eq(rig.block._as.size(), 2UZ));
        expect(eq(rig.block._as.front().at, 40U * kMs));
    };

    "an A at exactly a B's ctx_time pairs with that B"_test = [&] {
        for (const auto& arrivals : std::vector<std::vector<std::string_view>>{{"A20", "B20", "A50", "endA", "endB"}, {"B20", "A20", "A50", "endA", "endB"}}) {
            DifferenceRig rig(withinFifty);
            rig.play(arrivals);
            expect(std::ranges::equal(rig.pairs(), Pairs{{20U, 20U}})) << std::format("arrivals {}: {}", arrivals, rig.pairs());
        }
    };

    "with A40 missing B50 takes A10 within max_age, and none beyond it"_test = [&] {
        DifferenceRig within(withinFifty);
        within.play({"A10", "B20", "B50", "A70", "B80", "endA", "endB"});
        expect(std::ranges::equal(within.pairs(), Pairs{{20U, 10U}, {50U, 10U}, {80U, 70U}})) << std::format("{}", within.pairs());

        DifferenceRig beyond({{"max_age", 0.035}});
        beyond.play({"A10", "B20", "B50", "A70", "B80", "endA", "endB"});
        expect(std::ranges::equal(beyond.pairs(), Pairs{{20U, 10U}, {80U, 70U}})) << std::format("{}", beyond.pairs());
        expect(eq(beyond.block.n_unpaired.value, 1U));
    };

    "a stalled input holds at most max_pending, the rest judged without waiting and counted"_test = [&] {
        DifferenceRig stalledA(pendingTwo);
        stalledA.play({"A10", "B20", "B50", "B80", "B110"});
        expect(eq(stalledA.block.n_overflow.value, 2U)) << "B20 and B50 decided with what A has shown";
        expect(eq(stalledA.block._waiting.size(), 2UZ));

        DifferenceRig stalledB(pendingTwo);
        stalledB.play({"B20", "A10", "A40", "A70", "A100"});
        expect(eq(stalledB.block.n_overflow.value, 2U)) << "A10 and A40 dropped";
        expect(std::ranges::equal(stalledB.pairs(), Pairs{{20U, 10U}})) << std::format("{}", stalledB.pairs());
    };

    "an A a waiting B still needs is decided on before max_pending drops it"_test = [&] {
        DifferenceRig rig(pendingTwo);
        rig.play({"B20", "A10", "A40", "A70"});
        expect(std::ranges::equal(rig.pairs(), Pairs{{20U, 10U}})) << std::format("{}", rig.pairs());
        expect(eq(rig.block.n_overflow.value, 1U));
    };

    "As no B can take any more are let go before max_pending counts them"_test = [&] {
        DifferenceRig rig(pendingTwo);
        rig.play({"B100", "A10", "A20", "A30"});
        expect(eq(rig.block.n_overflow.value, 0U));
        expect(eq(rig.block._as.size(), 1UZ));
    };

    "a DataSet without ctx_time is left out and counted"_test = [&] {
        DifferenceRig      rig(withinFifty);
        gr::DataSet<float> undated = averageOf({.ctxTimeMs = 10U});
        undated.meta_information.assign(2UZ, gr::property_map{});
        rig.write(rig.sourceA, undated);
        rig.step();
        expect(eq(rig.block.n_undated.value, 1U));
    };
};

const auto values = [] {
    const auto playPair = [](DifferenceRig& rig, const gr::DataSet<float>& before, const gr::DataSet<float>& occurrence) {
        rig.write(rig.sourceA, before);
        rig.write(rig.sourceB, occurrence);
        rig.writeEnd(rig.sourceA);
        rig.writeEnd(rig.sourceB);
        rig.step();
    };

    "(2.5, 1.25, n 4) after (1, 0, n 2) differ by 1.5 with variance 1.25/3 + 0/1"_test = [&] {
        const gr::DataSet<float> before     = averageOf({.ctxTimeMs = 10U, .mean = 1.f, .variance = 0.f, .nDataSets = 2U});
        const gr::DataSet<float> occurrence = averageOf({.ctxTimeMs = 20U, .mean = 2.5f, .variance = 1.25f, .nDataSets = 4U});
        DifferenceRig            rig({});
        playPair(rig, before, occurrence);
        expect(fatal(eq(rig.received.size(), 1UZ)));
        const gr::DataSet<float>& difference = rig.received.front();
        expect(allNear(std::span(difference.signal_values).first(4UZ), 1.5f));
        expect(allNear(std::span(difference.signal_values).last(4UZ), 1.25f / 3.f));
        expect(gr::dataset::checkConsistency(difference, "difference").has_value());
        expect(eq(difference.meta_information[0].value_or<gr::Size_t>("n_a", 0U), 2U));
        expect(eq(difference.meta_information[0].value_or<gr::Size_t>("n_b", 0U), 4U));
        expect(eq(rig.block.n_single_dataset.value, 0U));
        expect(!flagged(difference, "single_dataset"));
    };

    "an A axis from −2 ms and a B axis from 0 ms, 10 samples each, overlap on 0 to 7 ms: coverage 0.8"_test = [&] {
        const gr::DataSet<float> before     = averageOf({.ctxTimeMs = 10U, .firstSample = -2.f, .nSamples = 10UZ});
        const gr::DataSet<float> occurrence = averageOf({.ctxTimeMs = 20U, .firstSample = 0.f, .nSamples = 10UZ});
        DifferenceRig            rig({});
        playPair(rig, before, occurrence);
        expect(fatal(eq(rig.received.size(), 1UZ)));
        const gr::DataSet<float>& difference = rig.received.front();
        expect(eq(difference.axis_values[0].size(), 8UZ));
        expect(std::abs(difference.axis_values[0].back() - 7e-3f) < kTolerance);
        expect(std::abs(difference.meta_information[0].value_or<float>("coverage", 0.f) - 0.8f) < kTolerance);
    };

    "axes half a sample apart share no grid: the pair is left out and counted"_test = [&] {
        DifferenceRig rig({});
        playPair(rig, averageOf({.ctxTimeMs = 10U, .firstSample = 0.5f}), averageOf({.ctxTimeMs = 20U, .firstSample = 0.f}));
        expect(rig.received.empty());
        expect(eq(rig.block.n_mismatched.value, 1U));
    };

    "aligned float axes from −1 s and −0.998 s at 1 kHz, their spacings rounded apart by 6e-5, still pair two samples apart"_test = [&] {
        const gr::DataSet<float> before     = averageOf({.ctxTimeMs = 10U, .firstSample = -1'000.f, .nSamples = 10UZ});
        const gr::DataSet<float> occurrence = averageOf({.ctxTimeMs = 20U, .firstSample = -998.f, .nSamples = 10UZ});
        DifferenceRig            rig({});
        playPair(rig, before, occurrence);
        expect(fatal(eq(rig.received.size(), 1UZ))) << "n_mismatched " << rig.block.n_mismatched.value;
        expect(std::abs(rig.received.front().meta_information[0].value_or<float>("coverage", 0.f) - 0.8f) < kTolerance);
    };

    "a side of one DataSet adds no variance and flags the pair, keeping the flags B carried"_test = [&] {
        const gr::property_map   forced{{"forced", true}};
        const gr::property_map   details{{std::string(gr::tag::kAcquisitionFlags.key()), forced}};
        const gr::DataSet<float> before     = averageOf({.ctxTimeMs = 10U, .mean = 1.f, .variance = 0.f, .nDataSets = 1U});
        gr::DataSet<float>       occurrence = averageOf({.ctxTimeMs = 20U, .mean = 2.5f, .variance = 1.25f, .nDataSets = 4U});
        occurrence.meta_information[0].insert_or_assign(gr::tag::kTriggerMetaInfo.key(), details);
        DifferenceRig rig({});
        playPair(rig, before, occurrence);
        expect(fatal(eq(rig.received.size(), 1UZ)));
        expect(allNear(std::span(rig.received.front().signal_values).last(4UZ), 1.25f / 3.f));
        expect(eq(rig.block.n_single_dataset.value, 1U));
        expect(flagged(rig.received.front(), "single_dataset"));
        expect(flagged(rig.received.front(), "forced"));
    };
};

const auto scheduled = [] {
    "under the scheduler, an A input that ends before its Bs arrive still pairs every B, and the graph finishes"_test = [] {
        gr::testing::GraphFixture fixture;
        auto&                     as = fixture.emplace<ScriptedDataSets>();
        auto&                     bs = fixture.emplace<ScriptedDataSets>();
        as._sets                     = {averageOf({.ctxTimeMs = 10U}), averageOf({.ctxTimeMs = 40U}), averageOf({.ctxTimeMs = 70U})};
        bs._sets                     = {averageOf({.ctxTimeMs = 20U}), averageOf({.ctxTimeMs = 50U}), averageOf({.ctxTimeMs = 80U})};
        auto& difference             = fixture.emplace<OccurrenceDifference<float>>({{"max_age", 0.05}});
        auto& sink                   = fixture.emplace<gr::testing::DataSetCollector<float>>();
        expect(fixture.connect<"out", "a">(as, difference).has_value());
        expect(fixture.connect<"out", "b">(bs, difference).has_value());
        expect(fixture.connect<"out", "in">(difference, sink).has_value());
        expect(fixture.run().has_value()) << "the graph finishes";
        Pairs found;
        for (const gr::DataSet<float>& set : sink._sets) {
            found.emplace_back(ctxTimeMsOf(set, gr::tag::kContextTime.key()), ctxTimeMsOf(set, "a_ctx_time"));
        }
        expect(std::ranges::equal(found, Pairs{{20U, 10U}, {50U, 40U}, {80U, 70U}})) << std::format("{}", found);
    };

    "beam processes ABABAB captured, averaged over two and differenced per context: B10 finds no A, the cut A0 is left out"_test = [] {
        const Chain chain = captureAverageDifference("ABABAB", 5U);
        expect(std::ranges::equal(chain.counts, Counts{2U, 1U, 0U, 1U, 1U})) << std::format("{}", chain.counts);
        expect(fatal(eq(chain.differences.size(), 2UZ)));
        // ramp sample s is s; A20 holds 18..24, A40 38..44, B10 8..14, B30 28..34, B50 48..54
        expectDifference(chain.differences[0], {.bMs = 30U, .aMs = 20U, .difference = 0.f, .variance = 100.f, .nA = 1U});
        expectDifference(chain.differences[1], {.bMs = 50U, .aMs = 40U, .difference = 10.f, .variance = 200.f, .nA = 2U});

        const Chain replay = captureAverageDifference("ABABAB", 5U);
        expect(std::ranges::equal(replay.counts, chain.counts)) << "a replay gives the same counts";
        expect(fatal(eq(replay.differences.size(), chain.differences.size())));
        for (std::size_t i = 0UZ; i < chain.differences.size(); ++i) {
            expect(std::ranges::equal(replay.differences[i].signal_values, chain.differences[i].signal_values)) << "a replay gives the same differences";
            expect(std::ranges::equal(replay.differences[i].axis_values[0], chain.differences[i].axis_values[0]));
        }
    };

    "ABAABBABCBAAB, windows longer than a beam process: each A a DataSet of its own, overlapping the next; each B against the latest A"_test = [] {
        const Chain                chain = captureAverageDifference("ABAABBABCBAAB", 12U);
        std::vector<std::uint64_t> capturedAt;
        std::vector<float>         firstValues;
        for (const gr::DataSet<float>& capture : chain.capturesA) {
            capturedAt.push_back(ctxTimeMsOf(capture, gr::tag::kContextTime.key()) - kAnchorNs / kMs);
            firstValues.push_back(capture.signal_values.front());
        }
        expect(std::ranges::equal(capturedAt, std::vector<std::uint64_t>{0U, 20U, 30U, 60U, 100U, 110U})) << std::format("{}", capturedAt);
        expect(std::ranges::equal(std::span(firstValues).subspan(1UZ), std::vector<float>{18.f, 28.f, 58.f, 98.f, 108.f})) << std::format("{}", firstValues);
        expect(std::ranges::equal(chain.counts, Counts{5U, 1U, 0U, 0U, 1U})) << std::format("{}", chain.counts);
        expect(fatal(eq(chain.differences.size(), 5UZ)));
        // averages over two: A 23 (A20, A30) var 25, 43 (A30, A60) var 225, 103 (A100, A110) var 25;
        // B 23 (B10, B40) var 225, 43 var 25, 58 var 100, 78 var 100, 103 var 225
        expectDifference(chain.differences[0], {.bMs = 40U, .aMs = 30U, .difference = 0.f, .variance = 250.f, .nA = 2U, .nSamples = 14UZ});
        expectDifference(chain.differences[1], {.bMs = 50U, .aMs = 30U, .difference = 20.f, .variance = 50.f, .nA = 2U, .nSamples = 14UZ});
        expectDifference(chain.differences[2], {.bMs = 70U, .aMs = 60U, .difference = 15.f, .variance = 325.f, .nA = 2U, .nSamples = 14UZ});
        expectDifference(chain.differences[3], {.bMs = 90U, .aMs = 60U, .difference = 35.f, .variance = 325.f, .nA = 2U, .nSamples = 14UZ});
        expectDifference(chain.differences[4], {.bMs = 120U, .aMs = 110U, .difference = 0.f, .variance = 250.f, .nA = 2U, .nSamples = 14UZ});
    };

    "an unconnected input is refused when the block starts"_test = [] {
        OccurrenceDifference<float>     block;
        gr::PortOut<gr::DataSet<float>> sourceA;
        expect(sourceA.connect(block.a).has_value()) << fatal;
        block.init(block.progress);
        expect(!block.start().has_value());
    };
};

} // namespace

int main() {
    "OccurrenceDifference pairing in carried time"_test = pairing;
    "OccurrenceDifference values and alignment"_test    = values;
    "OccurrenceDifference under a scheduler"_test       = scheduled;
    return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0;
}
