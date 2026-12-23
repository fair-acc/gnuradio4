/**
 * An if/else as a Case region: a detector names, per sample, whether beam is present; `Case` sends the sample to the beam branch (calibrated with a gain) or to the noise branch (the running mean of the noise floor), and publishes the branch's answer in sample order.
 * The input is a synthetic noise floor with a beam pulse in it, so each answer is checked against the gain or the noise mean computed here.
 * Usage: ex_case_beam_present
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <print>
#include <string>
#include <vector>

#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Loop.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace {

constexpr float      kThreshold = 1.f;
constexpr float      kGain      = 2.f;
constexpr gr::Size_t kNoise     = 0U;
constexpr gr::Size_t kBeam      = 1U;

[[nodiscard]] std::vector<float> beamPulseInNoise() {
    std::vector<float> samples;
    for (std::size_t i = 0UZ; i < 30UZ; ++i) {
        const bool beam = i >= 12UZ && i < 20UZ;
        samples.push_back(beam ? 5.f : 0.1f + 0.01f * static_cast<float>(static_cast<int>(i % 3UZ) - 1));
    }
    return samples;
}

struct BeamDetector : gr::Block<BeamDetector> {
    using Description = gr::Doc<"names the branch for each sample: 1 with beam present, else 0">;

    gr::PortIn<float>       in;
    gr::PortOut<gr::Size_t> out;
    GR_MAKE_REFLECTABLE(BeamDetector, in, out);

    [[nodiscard]] gr::Size_t processOne(float sample) const noexcept { return sample > kThreshold ? kBeam : kNoise; }
};

struct Calibrate : gr::Block<Calibrate> {
    using Description = gr::Doc<"the beam branch: the sample times the calibration gain">;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(Calibrate, in, out);

    [[nodiscard]] float processOne(float sample) const noexcept { return kGain * sample; }
};

struct NoiseFloor : gr::Block<NoiseFloor> {
    using Description = gr::Doc<"the noise branch: the mean of every noise sample seen so far">;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(NoiseFloor, in, out);

    double      _sum = 0.;
    std::size_t _n   = 0UZ;

    [[nodiscard]] float processOne(float sample) noexcept {
        _sum += static_cast<double>(sample);
        ++_n;
        return static_cast<float>(_sum / static_cast<double>(_n));
    }
};

} // namespace

int main() {
    using Source = gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
    using Sink   = gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

    gr::Graph branches;
    auto&     head  = branches.emplaceBlock<gr::basic::Case<float>>({{"name", std::string("case")}, {"n_branches", gr::Size_t{2U}}});
    auto&     noise = branches.emplaceBlock<NoiseFloor>({{"name", std::string("noise floor")}});
    auto&     beam  = branches.emplaceBlock<Calibrate>({{"name", std::string("calibrate")}});
    std::ignore     = branches.connect(head, gr::PortDefinition{"out#0"}, noise, gr::PortDefinition{"in"});
    std::ignore     = branches.connect(noise, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#0"});
    std::ignore     = branches.connect(head, gr::PortDefinition{"out#1"}, beam, gr::PortDefinition{"in"});
    std::ignore     = branches.connect(beam, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#1"});
    auto region     = gr::makeDeviceGroup(std::move(branches));
    if (!region) {
        std::println(stderr, "region: {}", region.error().message);
        return EXIT_FAILURE;
    }

    const std::vector<float> input = beamPulseInNoise();
    gr::Graph                graph;
    auto&                    source     = graph.emplaceBlock<Source>({{"n_samples_max", static_cast<gr::Size_t>(input.size())}, {"values", gr::Tensor<float>(gr::data_from, input)}, {"mark_tag", false}});
    auto&                    detector   = graph.emplaceBlock<BeamDetector>();
    auto&                    sink       = graph.emplaceBlock<Sink>({{"log_samples", true}});
    const std::string        regionName = std::string(graph.addBlock(std::move(region->block))->uniqueName());
    std::ignore                         = graph.connect<"out", "in">(source, detector);
    std::ignore                         = graph.emplaceEdge(source.unique_name, "out", regionName, "case:in", gr::undefined_size, 0, "samples");
    std::ignore                         = graph.emplaceEdge(detector.unique_name, "out", regionName, "case:select", gr::undefined_size, 0, "branch");
    std::ignore                         = graph.emplaceEdge(regionName, "case:result", sink.unique_name, "in", gr::undefined_size, 0, "answers");

    gr::scheduler::Simple<> scheduler;
    if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) {
        std::println(stderr, "graph: {}", exchanged.error().message);
        return EXIT_FAILURE;
    }
    if (auto ran = scheduler.runAndWait(); !ran) {
        std::println(stderr, "run: {}", ran.error().message);
        return EXIT_FAILURE;
    }

    const std::vector<float> answers(sink._samples.begin(), sink._samples.end());
    bool                     matches   = answers.size() == input.size();
    double                   noiseSum  = 0.;
    std::size_t              noiseSeen = 0UZ;
    std::println("   i   input  branch      answer    expected");
    for (std::size_t i = 0UZ; i < std::min(answers.size(), input.size()); ++i) {
        const bool isBeam = input[i] > kThreshold;
        if (!isBeam) {
            noiseSum += static_cast<double>(input[i]);
            ++noiseSeen;
        }
        const float expected = isBeam ? kGain * input[i] : static_cast<float>(noiseSum / static_cast<double>(noiseSeen));
        matches              = matches && std::abs(answers[i] - expected) < 1e-6f;
        std::println("{:>4}  {:>6.3f}  {:>6}  {:>10.5f}  {:>10.5f}", i, input[i], isBeam ? "beam" : "noise", answers[i], expected);
    }
    std::println("{}", matches ? "every answer as expected" : "MISMATCH");
    return matches ? EXIT_SUCCESS : EXIT_FAILURE;
}
