/**
 * A model fit as an Until region: a `Loop` repeats one Gauss-Newton step of the decay rate λ of y(t) = exp(-λ t) until the step it would take next falls below a tolerance.
 * The condition is a framework `Comparator` on the size of that step, answering on `more`; the data are noise-free, so the fit is checked against the λ that generated them.
 * Usage: ex_loop_model_fit
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <string>
#include <string_view>

#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Loop.hpp>
#include <gnuradio-4.0/math/Comparator.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace {

constexpr double      kTrueRate      = 0.7;
constexpr double      kInitialRate   = 0.2;
constexpr double      kSampleSeconds = 0.1;
constexpr std::size_t kSamples       = 50UZ;
constexpr double      kTolerance     = 1e-10;

/** the Gauss-Newton step for λ on the residuals r_i = exp(-λ t_i) - y_i, with y_i = exp(-λ_true t_i) */
[[nodiscard]] double gaussNewtonStep(double rate) {
    double gradient  = 0.;
    double curvature = 0.;
    for (std::size_t i = 0UZ; i < kSamples; ++i) {
        const double t        = static_cast<double>(i) * kSampleSeconds;
        const double model    = std::exp(-rate * t);
        const double residual = model - std::exp(-kTrueRate * t);
        const double jacobian = -t * model;
        gradient += jacobian * residual;
        curvature += jacobian * jacobian;
    }
    return -gradient / curvature;
}

struct FitStep : gr::Block<FitStep> {
    using Description = gr::Doc<"one Gauss-Newton step of the decay rate">;

    gr::PortIn<double>  in;
    gr::PortOut<double> out;
    GR_MAKE_REFLECTABLE(FitStep, in, out);

    [[nodiscard]] double processOne(double rate) const { return rate + gaussNewtonStep(rate); }
};

struct NextStepSize : gr::Block<NextStepSize> {
    using Description = gr::Doc<"the size of the step the fit would take from this rate">;

    gr::PortIn<double>  in;
    gr::PortOut<double> out;
    GR_MAKE_REFLECTABLE(NextStepSize, in, out);

    [[nodiscard]] double processOne(double rate) const {
        const double size = std::abs(gaussNewtonStep(rate));
        std::println("λ = {:.12f}  next step {:.3e}", rate, size);
        return size;
    }
};

} // namespace

int main() {
    using Sink = gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

    gr::Graph body;
    auto&     fit       = body.emplaceBlock<gr::basic::Loop<double>>({{"name", std::string("fit")}, {"max_iterations", gr::Size_t{50U}}, {"test_first", false}});
    auto&     step      = body.emplaceBlock<FitStep>({{"name", std::string("step")}});
    auto&     stepSize  = body.emplaceBlock<NextStepSize>({{"name", std::string("next step")}});
    auto&     condition = body.emplaceBlock<gr::blocks::math::Comparator<double, std::uint8_t>>({{"name", std::string("above tolerance")}, {"low", kTolerance}, {"high", kTolerance}});
    std::ignore         = body.connect<"out", "in">(fit, step);
    std::ignore         = body.connect<"out", "next">(step, fit);
    std::ignore         = body.connect<"test", "in">(fit, stepSize);
    std::ignore         = body.connect<"out", "in">(stepSize, condition);
    std::ignore         = body.connect<"out", "more">(condition, fit);
    auto region         = gr::makeDeviceGroup(std::move(body), {"fit:index"});
    if (!region) {
        std::println(stderr, "region: {}", region.error().message);
        return EXIT_FAILURE;
    }

    gr::Graph         graph;
    auto&             start      = graph.emplaceBlock<gr::testing::TagSource<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<double>(gr::data_from, {kInitialRate})}, {"mark_tag", false}});
    auto&             sink       = graph.emplaceBlock<Sink>({{"log_samples", true}, {"log_tags", true}});
    const std::string regionName = std::string(graph.addBlock(std::move(region->block))->uniqueName());
    std::ignore                  = graph.emplaceEdge(start.unique_name, "out", regionName, "fit:in", gr::undefined_size, 0, "initial rate");
    std::ignore                  = graph.emplaceEdge(regionName, "fit:result", sink.unique_name, "in", gr::undefined_size, 0, "fitted rate");

    gr::scheduler::Simple<> scheduler;
    if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) {
        std::println(stderr, "graph: {}", exchanged.error().message);
        return EXIT_FAILURE;
    }
    if (auto ran = scheduler.runAndWait(); !ran) {
        std::println(stderr, "run: {}", ran.error().message);
        return EXIT_FAILURE;
    }

    std::string_view stopReason;
    for (const auto& tag : sink._tags) {
        if (tag.map.contains(gr::basic::kStopReasonKey)) {
            stopReason = tag.map.value_or<std::string_view>(gr::basic::kStopReasonKey, "");
            std::println("stop_reason {}, n_passes {}", stopReason, tag.map.value_or<gr::Size_t>(gr::basic::kPassesKey, 0U));
        }
    }
    const double fitted = sink._samples.empty() ? 0. : sink._samples.front();
    std::println("fitted λ = {:.12f}, generating λ = {}", fitted, kTrueRate);
    return stopReason == "converged" && std::abs(fitted - kTrueRate) < 1e-9 ? EXIT_SUCCESS : EXIT_FAILURE;
}
