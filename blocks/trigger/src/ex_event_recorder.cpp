/**
 * An event recorder: interlocks tagged on a monitored channel become dated events, and each one cuts the same window, `n_pre` samples before and `n_post` from it, out of two channels into one DataSet; nothing is recorded between events.
 * Each recording keeps the `trigger_time`, `context` (mode) and `ctx_time` of the interlock that cut it, so recordings can be stored and processed per mode and occurrence.
 * The channels are ramps of known offset, so every window is checked against the samples it must hold.
 * Usage: ex_event_recorder
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>
#include <gnuradio-4.0/trigger/MultiChannelRecorder.hpp>
#include <gnuradio-4.0/trigger/TagToEvent.hpp>

namespace {

constexpr float         kSampleRate    = 1'000.f;
constexpr std::uint64_t kStreamStart   = 1'800'000'000'000'000'000U; // ns
constexpr std::uint64_t kSamplePeriod  = 1'000'000U;                 // ns at 1 kHz
constexpr std::size_t   kSamples       = 200UZ;
constexpr gr::Size_t    kPre           = 5U;
constexpr gr::Size_t    kPost          = 10U;
constexpr float         kSecondChannel = 1'000.f; // the second channel's offset from the first

struct Interlock {
    std::size_t      sample;
    std::string_view mode;
};
constexpr std::array<Interlock, 3UZ> kInterlocks{{{40UZ, "A"}, {95UZ, "B"}, {150UZ, "A"}}};

[[nodiscard]] gr::property_map streamStart() { return {gr::tag::kTriggerName(std::string("start")), gr::tag::kTriggerTime(kStreamStart), gr::tag::kTriggerOffset(0.f), gr::tag::kSampleRate(kSampleRate)}; }

} // namespace

int main() {
    using Source = gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

    std::vector<gr::testing::OwningTag> monitoredTags{{0UZ, streamStart()}};
    for (const Interlock& interlock : kInterlocks) {
        const std::uint64_t at = kStreamStart + interlock.sample * kSamplePeriod;
        monitoredTags.push_back({interlock.sample, {gr::tag::kTriggerName(std::string("interlock")), gr::tag::kTriggerTime(at), gr::tag::kTriggerOffset(0.f), gr::tag::kContext(std::string(interlock.mode)), gr::tag::kContextTime(at)}});
    }
    std::vector<float> secondValues(kSamples);
    for (std::size_t i = 0UZ; i < kSamples; ++i) {
        secondValues[i] = kSecondChannel + static_cast<float>(i);
    }

    gr::Graph graph;
    auto&     monitored = graph.emplaceBlock<Source>({{"n_samples_max", static_cast<gr::Size_t>(kSamples)}, {"mark_tag", false}});
    monitored._tags     = monitoredTags;
    auto& second        = graph.emplaceBlock<Source>({{"n_samples_max", static_cast<gr::Size_t>(kSamples)}, {"values", gr::Tensor<float>(gr::data_from, secondValues)}, {"mark_tag", false}});
    second._tags        = {{0UZ, streamStart()}};
    auto& bridge        = graph.emplaceBlock<gr::blocks::trigger::TagToEvent<float>>({{"filter", std::string("interlock")}});
    auto& recorder      = graph.emplaceBlock<gr::blocks::trigger::MultiChannelRecorder<float>>({{"n_inputs", gr::Size_t{2U}}, {"n_pre", kPre}, {"n_post", kPost}, {"sample_rate", kSampleRate}});
    auto& recordings    = graph.emplaceBlock<gr::testing::TagSink<gr::DataSet<float>, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"log_samples", true}});
    std::ignore         = graph.connect<"out", "in">(monitored, bridge);
    std::ignore         = graph.connect(bridge, gr::PortDefinition{"out"}, recorder, gr::PortDefinition{"in#0"});
    std::ignore         = graph.connect(second, gr::PortDefinition{"out"}, recorder, gr::PortDefinition{"in#1"});
    std::ignore         = graph.connect(bridge, gr::PortDefinition{"evtOut"}, recorder, gr::PortDefinition{"evtIn"});
    std::ignore         = graph.connect<"out", "in">(recorder, recordings);

    gr::scheduler::Simple<> scheduler;
    if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) {
        std::println(stderr, "graph: {}", exchanged.error().message);
        return EXIT_FAILURE;
    }
    if (auto ran = scheduler.runAndWait(); !ran) {
        std::println(stderr, "run: {}", ran.error().message);
        return EXIT_FAILURE;
    }

    bool matches = recordings._samples.size() == kInterlocks.size();
    std::println("interlock  sample  mode  recorded mode  trigger_time from start  window       check");
    for (std::size_t k = 0UZ; k < std::min(recordings._samples.size(), kInterlocks.size()); ++k) {
        const gr::DataSet<float>& recording = recordings._samples[k];
        const std::size_t         length    = kPre + kPost;
        bool                      same      = recording.signal_values.size() == 2UZ * length;
        for (std::size_t i = 0UZ; same && i < length; ++i) {
            const float expected = static_cast<float>(kInterlocks[k].sample - kPre + i);
            same                 = recording.signal_values[i] == expected && recording.signal_values[length + i] == kSecondChannel + expected;
        }
        const gr::property_map  noInfo;
        const gr::property_map& info         = recording.meta_information.empty() ? noInfo : recording.meta_information[0];
        const std::uint64_t     recordedAt   = info.value_or<std::uint64_t>(gr::tag::kTriggerTime.key(), 0U);
        const std::string_view  recordedMode = info.value_or<std::string_view>(gr::tag::kContext.key(), "");
        same                                 = same && recordedAt == kStreamStart + kInterlocks[k].sample * kSamplePeriod && recordedMode == kInterlocks[k].mode;
        matches                              = matches && same;
        std::println("{:>9}  {:>6}  {:>4}  {:>13}  {:>20} ms  [{:>3}, {:>3})   {}", k, kInterlocks[k].sample, kInterlocks[k].mode, recordedMode, (recordedAt - kStreamStart) / kSamplePeriod, kInterlocks[k].sample - kPre, kInterlocks[k].sample + kPost, same ? "as expected" : "MISMATCH");
    }
    std::println("{} recordings of {} interlocks", recordings._samples.size(), kInterlocks.size());
    return matches ? EXIT_SUCCESS : EXIT_FAILURE;
}
