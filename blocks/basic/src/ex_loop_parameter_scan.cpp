/**
 * A parameter scan as a Repeat region: a `Loop` runs its body once per frequency step, the body reads the step number on `index`, measures a resonance there and keeps the better of its measurement and the best so far.
 * The resonance is synthetic (a Lorentzian at a known frequency), so the scan's answer is checked against the grid frequency nearest to it.
 * Usage: ex_loop_parameter_scan
 */

#include <cmath>
#include <cstdlib>
#include <format>
#include <print>
#include <string>
#include <string_view>

#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Loop.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace {

constexpr float      kStartHz     = 100e6f;
constexpr float      kStepHz      = 0.25e6f;
constexpr gr::Size_t kSteps       = 40U;
constexpr float      kResonanceHz = 104.6e6f;
constexpr float      kHalfWidthHz = 0.8e6f;

[[nodiscard]] float responseAt(float frequencyHz) {
    const float detuning = (frequencyHz - kResonanceHz) / kHalfWidthHz;
    return 1.f / (1.f + detuning * detuning);
}

/** one step of the scan: tunes to the frequency of step `pass`, measures, and passes on the better of that frequency and the best one so far */
struct MeasureStep : gr::Block<MeasureStep> {
    using Description = gr::Doc<"tunes to the step's frequency, measures the response, keeps the best frequency">;

    gr::PortIn<float>      in;
    gr::PortIn<gr::Size_t> pass;
    gr::PortOut<float>     out;
    GR_MAKE_REFLECTABLE(MeasureStep, in, pass, out);

    [[nodiscard]] float processOne(float bestHz, gr::Size_t step) const {
        const float tunedHz = kStartHz + static_cast<float>(step) * kStepHz;
        std::println("{:>4}  {:>9.3f} MHz  {:.4f}", step, tunedHz * 1e-6f, responseAt(tunedHz));
        return responseAt(tunedHz) > responseAt(bestHz) ? tunedHz : bestHz;
    }
};

} // namespace

int main() {
    using Sink = gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

    gr::Graph body;
    auto&     loop = body.emplaceBlock<gr::basic::Loop<float>>({{"name", std::string("scan")}, {"max_iterations", kSteps}});
    auto&     step = body.emplaceBlock<MeasureStep>({{"name", std::string("measure")}});
    std::ignore    = body.connect<"out", "in">(loop, step);
    std::ignore    = body.connect<"index", "pass">(loop, step);
    std::ignore    = body.connect<"out", "next">(step, loop);
    auto region    = gr::makeDeviceGroup(std::move(body), {"scan:more", "scan:test"});
    if (!region) {
        std::println(stderr, "region: {}", region.error().message);
        return EXIT_FAILURE;
    }

    gr::Graph         graph;
    auto&             start      = graph.emplaceBlock<gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {kStartHz})}, {"mark_tag", false}});
    auto&             sink       = graph.emplaceBlock<Sink>({{"log_samples", true}, {"log_tags", true}});
    const std::string regionName = std::string(graph.addBlock(std::move(region->block))->uniqueName());
    std::ignore                  = graph.emplaceEdge(start.unique_name, "out", regionName, "scan:in", gr::undefined_size, 0, "initial frequency");
    std::ignore                  = graph.emplaceEdge(regionName, "scan:result", sink.unique_name, "in", gr::undefined_size, 0, "best frequency");

    std::println("step  frequency      response");
    gr::scheduler::Simple<> scheduler;
    if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) {
        std::println(stderr, "graph: {}", exchanged.error().message);
        return EXIT_FAILURE;
    }
    if (auto ran = scheduler.runAndWait(); !ran) {
        std::println(stderr, "run: {}", ran.error().message);
        return EXIT_FAILURE;
    }

    const float nearestStep = std::round((kResonanceHz - kStartHz) / kStepHz);
    const float expectedHz  = kStartHz + nearestStep * kStepHz;
    const float foundHz     = sink._samples.empty() ? 0.f : sink._samples.front();
    for (const auto& tag : sink._tags) {
        if (tag.map.contains(gr::basic::kStopReasonKey)) {
            std::println("stop_reason {}, n_passes {}", tag.map.value_or<std::string_view>(gr::basic::kStopReasonKey, ""), tag.map.value_or<gr::Size_t>(gr::basic::kPassesKey, 0U));
        }
    }
    std::println("best {:.3f} MHz, nearest grid point to the resonance {:.3f} MHz", foundHz * 1e-6f, expectedHz * 1e-6f);
    return std::abs(foundHz - expectedHz) < 0.5f * kStepHz ? EXIT_SUCCESS : EXIT_FAILURE;
}
