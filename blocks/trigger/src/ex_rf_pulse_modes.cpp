/**
 * RF pulses of two modes, interleaved: each pulse is tagged with its mode as `context` and as a `pulse` trigger, and its return differs per mode in amplitude.
 * The context `Demux` keeps the modes apart, `StreamToDataSet` cuts one DataSet per pulse of its mode, and `DataSetAverage` integrates the returns of each mode over its pulses.
 * The noise added to each return alternates its sign from one pulse of a mode to the next, so the integrated return of a mode equals its clean echo, which is what it is checked against.
 * Usage: ex_rf_pulse_modes
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Mux.hpp>
#include <gnuradio-4.0/basic/StreamToDataSet.hpp>
#include <gnuradio-4.0/filter/MovingAverage.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace {

constexpr std::string_view       kPulseModes   = "12112212";
constexpr std::size_t            kEchoSamples  = 16UZ;
constexpr std::size_t            kPulseSamples = 20UZ; // the echo and a quiet tail
constexpr std::array<float, 2UZ> kAmplitude{1.f, 0.5f};
constexpr float                  kNoise         = 0.1f;
constexpr gr::Size_t             kPulsesPerMode = 4U;

[[nodiscard]] std::string modeName(char mode) { return std::string("M") + mode; }
[[nodiscard]] float       echo(std::size_t mode, std::size_t j) {
    const float offset = (static_cast<float>(j) - 8.f) / 3.f;
    return kAmplitude[mode] * std::exp(-offset * offset);
}

} // namespace

int main() {
    using Source  = gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
    using DataSet = gr::DataSet<float>;
    using Sink    = gr::testing::TagSink<DataSet, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

    std::vector<float>                  samples;
    std::vector<gr::testing::OwningTag> tags;
    std::array<std::size_t, 2UZ>        seen{};
    for (std::size_t p = 0UZ; p < kPulseModes.size(); ++p) {
        const std::size_t mode = kPulseModes[p] == '1' ? 0UZ : 1UZ;
        const float       sign = seen[mode]++ % 2UZ == 0UZ ? 1.f : -1.f;
        tags.push_back(gr::testing::OwningTag{samples.size(), {gr::tag::kTriggerName(std::string("pulse")), gr::tag::kContext(modeName(kPulseModes[p]))}});
        for (std::size_t j = 0UZ; j < kPulseSamples; ++j) {
            samples.push_back(j < kEchoSamples ? echo(mode, j) + sign * kNoise * (j % 2UZ == 0UZ ? 1.f : -1.f) : 0.f);
        }
    }

    gr::Graph graph;
    auto&     source = graph.emplaceBlock<Source>({{"n_samples_max", static_cast<gr::Size_t>(samples.size())}, {"values", gr::Tensor<float>(gr::data_from, samples)}, {"mark_tag", false}});
    source._tags     = tags;
    auto& modes      = graph.emplaceBlock<gr::basic::Demux<float, 0UZ, gr::basic::Routing::context>>({{"contexts", std::vector<std::string>{"M1", "M2"}}});
    std::ignore      = graph.connect<"out", "in">(source, modes);
    std::array<Sink*, 2UZ> integrated{};
    for (std::size_t mode = 0UZ; mode < 2UZ; ++mode) {
        auto& cut        = graph.emplaceBlock<gr::basic::StreamToDataSet<float>>({{"filter", std::string("pulse")}, {"n_pre", gr::Size_t{0U}}, {"n_post", static_cast<gr::Size_t>(kEchoSamples)}});
        auto& average    = graph.emplaceBlock<gr::filter::DataSetAverage<float>>({{"n_frames", kPulsesPerMode}});
        integrated[mode] = &graph.emplaceBlock<Sink>({{"log_samples", true}});
        std::ignore      = graph.connect(modes, gr::PortDefinition{std::format("out#{}", mode)}, cut, gr::PortDefinition{"in"});
        std::ignore      = graph.connect<"out", "in">(cut, average);
        std::ignore      = graph.connect<"out", "in">(average, *integrated[mode]);
    }

    gr::scheduler::Simple<> scheduler;
    if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) {
        std::println(stderr, "graph: {}", exchanged.error().message);
        return EXIT_FAILURE;
    }
    if (auto ran = scheduler.runAndWait(); !ran) {
        std::println(stderr, "run: {}", ran.error().message);
        return EXIT_FAILURE;
    }

    bool matches = true;
    for (std::size_t mode = 0UZ; mode < 2UZ; ++mode) {
        const auto& averages = integrated[mode]->_samples;
        if (averages.empty()) {
            std::println("mode M{}: no integrated return", mode + 1UZ);
            matches = false;
            continue;
        }
        const DataSet& last  = averages.back();
        float          worst = 0.f;
        for (std::size_t j = 0UZ; j < kEchoSamples && j < last.signal_values.size(); ++j) {
            worst = std::max(worst, std::abs(last.signal_values[j] - echo(mode, j)));
        }
        const bool same = last.signal_values.size() >= kEchoSamples && worst < 1e-5f;
        matches         = matches && same && averages.size() == kPulsesPerMode;
        std::println("mode M{}: {} pulses integrated, peak {:.4f} (clean echo {:.4f}), largest deviation {:.2e}  {}", mode + 1UZ, averages.size(), last.signal_values.empty() ? 0.f : last.signal_values[8], echo(mode, 8), worst, same ? "as expected" : "MISMATCH");
    }
    return matches ? EXIT_SUCCESS : EXIT_FAILURE;
}
