/**
 * A machine cycle as a repeating sequence of contexts: beam processes A B A A B B A B C B A A B, each 10 samples, tagged with its `context` and `ctx_time`.
 * Three things follow the contexts, each checked against what the sequence implies:
 *  - settings per context: a gain stores 1 for A and 10 for B, and applies the one stored for the context of each sample (C has none and keeps the default);
 *  - a partition: the context `Demux` sends each beam process to the output of its context, C to `unmatched`;
 *  - a transition: `Then` arms on A and fires on the next B, so `StreamToDataSet` captures each B that directly follows an A.
 * Usage: ex_context_cycle
 */

#include <cstdint>
#include <cstdlib>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Mux.hpp>
#include <gnuradio-4.0/basic/StreamToDataSet.hpp>
#include <gnuradio-4.0/math/Math.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>
#include <gnuradio-4.0/trigger/EventReduce.hpp>
#include <gnuradio-4.0/trigger/TagToEvent.hpp>

namespace {

constexpr std::string_view kCycle       = "ABAABBABCBAAB";
constexpr std::size_t      kBpcSamples  = 10UZ;
constexpr std::uint64_t    kCycleStart  = 1'800'000'000'000'000'000U; // ns
constexpr std::uint64_t    kBpcDuration = 10'000'000U;                // ns, 10 samples at 1 kHz
constexpr float            kGainB       = 10.f;

[[nodiscard]] std::vector<gr::testing::OwningTag> beamProcesses() {
    std::vector<gr::testing::OwningTag> tags;
    for (std::size_t k = 0UZ; k < kCycle.size(); ++k) {
        const std::uint64_t startNs = kCycleStart + k * kBpcDuration;
        tags.push_back(gr::testing::OwningTag{k * kBpcSamples, {gr::tag::kTriggerName(std::string("bpc")), gr::tag::kTriggerTime(startNs), gr::tag::kTriggerOffset(0.f), gr::tag::kContext(std::string(1UZ, kCycle[k])), gr::tag::kContextTime(startNs)}});
    }
    tags.front().map.insert_or_assign(gr::tag::kSampleRate.key(), 1'000.f);
    return tags;
}

/** sample i of the ramp, as the gain stored for its beam process's context scales it */
[[nodiscard]] float expectedAt(std::size_t i) { return kCycle[i / kBpcSamples] == 'B' ? kGainB * static_cast<float>(i) : static_cast<float>(i); }

} // namespace

int main() {
    using Source = gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
    using Sink   = gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

    gr::Graph graph;
    auto&     source = graph.emplaceBlock<Source>({{"sample_rate", 1'000.f}, {"n_samples_max", static_cast<gr::Size_t>(kCycle.size() * kBpcSamples)}, {"mark_tag", false}});
    source._tags     = beamProcesses();
    auto& gain       = graph.emplaceBlock<gr::blocks::math::MultiplyConst<float>>({{"value", 1.f}});
    std::ignore      = gain.settings().set({{"value", 1.f}}, gr::SettingsCtx{.time = 1U, .context = "A"});
    std::ignore      = gain.settings().set({{"value", kGainB}}, gr::SettingsCtx{.time = 1U, .context = "B"});
    auto& partition  = graph.emplaceBlock<gr::basic::Demux<float, 0UZ, gr::basic::Routing::context>>({{"contexts", std::vector<std::string>{"A", "B"}}});
    auto& sinkA      = graph.emplaceBlock<Sink>({{"log_samples", true}});
    auto& sinkB      = graph.emplaceBlock<Sink>({{"log_samples", true}});
    auto& unmatched  = graph.emplaceBlock<Sink>({{"log_samples", true}, {"log_tags", true}});
    auto& bridge     = graph.emplaceBlock<gr::blocks::trigger::TagToEvent<float>>({{"filter", std::string("bpc")}});
    auto& then       = graph.emplaceBlock<gr::blocks::trigger::Then>({{"arm_filter", std::string("bpc/A")}, {"trigger_filter", std::string("bpc/B")}, {"on_other", std::string("disarm")}, {"on_repeat", std::string("restart")}, {"trigger_name", std::string("transition")}});
    auto& capture    = graph.emplaceBlock<gr::basic::StreamToDataSet<float>>({{"filter", std::string("transition")}, {"n_pre", gr::Size_t{2U}}, {"n_post", gr::Size_t{3U}}});
    auto& captures   = graph.emplaceBlock<gr::testing::TagSink<gr::DataSet<float>, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"log_samples", true}});

    std::ignore = graph.connect<"out", "in">(source, gain);
    std::ignore = graph.connect<"out", "in">(gain, partition);
    std::ignore = graph.connect(partition, gr::PortDefinition{"out#0"}, sinkA, gr::PortDefinition{"in"});
    std::ignore = graph.connect(partition, gr::PortDefinition{"out#1"}, sinkB, gr::PortDefinition{"in"});
    std::ignore = graph.connect(partition, gr::PortDefinition{"unmatched"}, unmatched, gr::PortDefinition{"in"});
    std::ignore = graph.connect<"out", "in">(source, bridge);
    std::ignore = graph.connect<"out", "in">(bridge, capture);
    std::ignore = graph.connect<"evtOut", "evtIn">(bridge, then);
    std::ignore = graph.connect<"evtOut", "evtIn">(then, capture);
    std::ignore = graph.connect<"out", "in">(capture, captures);

    gr::scheduler::Simple<> scheduler;
    if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) {
        std::println(stderr, "graph: {}", exchanged.error().message);
        return EXIT_FAILURE;
    }
    if (auto ran = scheduler.runAndWait(); !ran) {
        std::println(stderr, "run: {}", ran.error().message);
        return EXIT_FAILURE;
    }

    bool       matches      = true;
    const auto checkContext = [&](const Sink& sink, char context, std::string_view label) {
        std::vector<float> expected;
        for (std::size_t i = 0UZ; i < kCycle.size() * kBpcSamples; ++i) {
            if (kCycle[i / kBpcSamples] == context) {
                expected.push_back(expectedAt(i));
            }
        }
        const std::vector<float> received(sink._samples.begin(), sink._samples.end());
        const bool               same = received == expected;
        matches                       = matches && same;
        std::println("{:<10} {:>3} samples, first {:>6.1f}, last {:>6.1f}  {}", label, received.size(), received.empty() ? 0.f : received.front(), received.empty() ? 0.f : received.back(), same ? "as expected" : "MISMATCH");
    };
    checkContext(sinkA, 'A', "context A");
    checkContext(sinkB, 'B', "context B");
    checkContext(unmatched, 'C', "unmatched");
    for (const auto& tag : unmatched._tags) {
        if (const std::string_view reason = tag.map.value_or<std::string_view>(gr::basic::kUnmatchedReasonKey, ""); !reason.empty()) {
            std::println("           unmatched run opens with context '{}', reason {}", tag.map.value_or<std::string_view>(gr::tag::kContext.key(), ""), reason);
        }
    }

    std::vector<std::uint64_t> capturedProcesses;
    for (const gr::DataSet<float>& range : captures._samples) {
        const gr::property_map& meta    = range.meta_information[0];
        const std::uint64_t     ctxTime = meta.value_or<std::uint64_t>(gr::tag::kContextTime.key(), kCycleStart);
        capturedProcesses.push_back((ctxTime - kCycleStart) / kBpcDuration);
        std::println("transition A -> B captured: beam process {:>2}, context {}, first sample {:.0f}", capturedProcesses.back(), meta.value_or<std::string_view>(gr::tag::kContext.key(), ""), range.signal_values.empty() ? -1.f : range.signal_values.front());
    }
    std::vector<std::uint64_t> expectedProcesses;
    for (std::size_t k = 1UZ; k < kCycle.size(); ++k) {
        if (kCycle[k] == 'B' && kCycle[k - 1UZ] == 'A') {
            expectedProcesses.push_back(k);
        }
    }
    matches = matches && capturedProcesses == expectedProcesses;
    std::println("{}", matches ? "every output as the cycle implies" : "MISMATCH");
    return matches ? EXIT_SUCCESS : EXIT_FAILURE;
}
