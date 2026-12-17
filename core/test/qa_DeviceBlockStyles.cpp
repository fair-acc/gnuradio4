#include <boost/ut.hpp>

#include <algorithm>
#include <format>
#include <memory_resource>
#include <string>
#include <vector>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/device/DeviceContextRegistry.hpp>
#include <gnuradio-4.0/device/SyclRuntime.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/test/DeviceExpectation.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include "device_test_helpers.hpp"
#include "message_utils.hpp"

/*
 * The three ways to write a block that runs on an accelerator; see docs/USER_API_GPU_Blocks.md.
 * Each style is exercised through a real graph, on whichever backends this build actually has.
 */

namespace gr::styles {

/// style 1 — nothing here is device-specific
struct Gain : Block<Gain> {
    PortIn<float>  in;
    PortOut<float> out;

    Annotated<float, "gain"> gain = 3.f;
    GR_MAKE_REFLECTABLE(Gain, in, out, gain);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x * gain; }
};

/// style 1b — a pmr container the framework re-seats onto device memory at init()
struct Biquad : Block<Biquad> {
    PortIn<float>  in;
    PortOut<float> out;

    std::pmr::vector<float> taps;
    GR_MAKE_REFLECTABLE(Biquad, in, out, taps);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return taps.size() < 2UZ ? x : x * taps[0] + taps[1]; }
};

/// style 2 — runs on the host, owns the queue, submits its own work
struct SyclGain : Block<SyclGain> {
    PortIn<float>  in;
    PortOut<float> out;

    Annotated<float, "gain"> gain = 3.f;
    GR_MAKE_REFLECTABLE(SyclGain, in, out, gain);

    [[nodiscard]] gr::work::Status processBulk(InputSpanLike auto& input, OutputSpanLike auto& output) {
        const std::size_t count = std::min(input.size(), output.size());
        for (std::size_t i = 0UZ; i < count; ++i) {
            output[i] = input[i] * gain;
        }
        std::ignore = input.consume(count);
        output.publish(count);
        return gr::work::Status::OK;
    }

    [[nodiscard]] gr::work::Status processBulk(gr::device::DeviceContext& ctx, InputSpanLike auto& input, OutputSpanLike auto& output) {
        const std::size_t count = std::min(input.size(), output.size());
        ctx.copy(output.data(), input.data(), count * sizeof(float));
        for (std::size_t i = 0UZ; i < count; ++i) { // a real block would submit a kernel here
            output[i] *= gain;
        }
        std::ignore = input.consume(count);
        output.publish(count);
        return gr::work::Status::OK;
    }
};

/// a scalar, an integral and a pmr collection read from the SAME kernel, as a real DSP block would
struct Mixer : Block<Mixer> {
    PortIn<float>  in;
    PortOut<float> out;

    Annotated<float, "gain">     gain = 2.f;
    Annotated<gr::Size_t, "tap"> tap  = 1U;
    std::pmr::vector<float>      taps{};

    GR_MAKE_REFLECTABLE(Mixer, in, out, gain, tap, taps);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return tap < taps.size() ? x * gain + taps[tap] : x * gain; }
};

/// the same three settings from the `processBulk` tier
struct MixerBulk : Block<MixerBulk> {
    PortIn<float>  in;
    PortOut<float> out;

    Annotated<float, "gain">     gain = 2.f;
    Annotated<gr::Size_t, "tap"> tap  = 1U;
    std::pmr::vector<float>      taps{};

    GR_MAKE_REFLECTABLE(MixerBulk, in, out, gain, tap, taps);

    [[nodiscard]] gr::work::Status processBulk(gr::InputViewLike auto& input, gr::OutputViewLike auto& output) const noexcept {
        const float       bias  = tap < taps.size() ? taps[tap] : 0.f;
        const std::size_t count = std::min(input.size(), output.size());
        for (std::size_t i = 0UZ; i < count; ++i) {
            output[i] = input[i] * gain + bias;
        }
        return gr::work::Status::OK;
    }
};

/// style 1c — `const` because it shares the device mirror; constrained on the view concepts, so one
/// definition serves host and device
struct SpanSum : Block<SpanSum> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(SpanSum, in, out);

    [[nodiscard]] gr::work::Status processBulk(gr::InputViewLike auto& input, gr::OutputViewLike auto& output) const noexcept {
        float sum = 0.f;
        for (std::size_t i = 0UZ; i < input.size(); ++i) {
            sum += input[i];
        }
        for (std::size_t i = 0UZ; i < output.size(); ++i) {
            output[i] = sum; // every sample carries the span's sum
        }
        return gr::work::Status::OK;
    }
};

/// `a - 2b` is asymmetric, so crossed ports cannot produce the expected stream
struct WeightedDifferenceBulk : Block<WeightedDifferenceBulk> {
    PortIn<float>  in0;
    PortIn<float>  in1;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(WeightedDifferenceBulk, in0, in1, out);

    [[nodiscard]] gr::work::Status processBulk(gr::InputViewLike auto& a, gr::InputViewLike auto& b, gr::OutputViewLike auto& output) const noexcept {
        const std::size_t count = std::min({a.size(), b.size(), output.size()});
        for (std::size_t i = 0UZ; i < count; ++i) {
            output[i] = a[i] - 2.f * b[i];
        }
        return gr::work::Status::OK;
    }
};

/// a setting that cannot travel: must still run on the CPU rather than fail the graph
struct TwoInputNonRelocatable : Block<TwoInputNonRelocatable> {
    PortIn<float>  in0;
    PortIn<float>  in1;
    PortOut<float> out;

    Annotated<std::string, "label"> label = "held on the host"; // SSO storage lives inside the object

    GR_MAKE_REFLECTABLE(TwoInputNonRelocatable, in0, in1, out, label);

    [[nodiscard]] constexpr float processOne(float a, float b) const noexcept { return a - 2.f * b; }
};

} // namespace gr::styles

namespace {

struct ChainResult {
    std::vector<float>                  samples;
    std::vector<gr::testing::OwningTag> tags;
    std::vector<gr::property_map>       fallbacks; // the dut's `ComputeDomainFallback` messages
};

/// run `source -> dut -> sink` on `domain`, optionally publishing `sourceTags`
template<typename TBlock, typename TConfigure>
[[nodiscard]] ChainResult runChainFull(std::string_view domain, gr::Size_t nSamples, TConfigure configure, std::vector<gr::testing::OwningTag> sourceTags = {}) {
    using namespace gr::testing;

    gr::Graph flow;
    auto&     source = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", nSamples}, {"mark_tag", false}});
    auto&     dut    = flow.emplaceBlock<TBlock>({{"gr:compute_domain", std::string(domain)}});
    auto&     sink   = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_expected", nSamples}, {"log_samples", true}, {"log_tags", true}});
    configure(dut);
    source._tags = std::move(sourceTags);

    std::ignore = flow.connect<"out", "in">(source, dut);
    std::ignore = flow.connect<"out", "in">(dut, sink);

    gr::scheduler::Simple<> sched;
    gr::MsgPortIn           fromScheduler;
    std::ignore = sched.exchange(std::move(flow));
    std::ignore = sched.msgOut.connect(fromScheduler);
    std::ignore = sched.runAndWait();

    ChainResult result;
    for (const gr::Message& message : consumeAllReplyMessages(fromScheduler)) {
        if (gr::message::endpoint(message) == gr::block::property::kComputeDomainFallback && gr::message::data(message).has_value()) {
            result.fallbacks.push_back(*gr::message::data(message));
        }
    }
    result.samples.resize(sink._samples.size());
    for (std::size_t i = 0UZ; i < result.samples.size(); ++i) {
        result.samples[i] = sink._samples[i];
    }
    result.tags = sink._tags;
    return result;
}

template<typename TBlock, typename TConfigure>
[[nodiscard]] std::vector<float> runChain(std::string_view domain, gr::Size_t nSamples, TConfigure configure) {
    return runChainFull<TBlock>(domain, nSamples, std::move(configure)).samples;
}

[[nodiscard]] bool sameSamples(const std::vector<float>& lhs, const std::vector<float>& rhs) { return lhs.size() == rhs.size() && std::ranges::equal(lhs, rhs); }

} // namespace

namespace gr::styles {

/// a mutable processOne cannot be handed to a kernel, so this type offers no device path
struct HostOnlyGain : Block<HostOnlyGain> {
    PortIn<float>  in;
    PortOut<float> out;
    GR_MAKE_REFLECTABLE(HostOnlyGain, in, out);

    [[nodiscard]] float processOne(float x) { return 2.f * x; }
};

struct OnePole : Block<OnePole> {
    PortIn<float>  in;
    PortOut<float> out;

    Annotated<float, "alpha"> alpha = 0.2f;

    GR_MAKE_REFLECTABLE(OnePole, in, out, alpha);

    mutable float _previous = 0.f;

    [[nodiscard]] gr::work::Status processBulk(gr::InputSpanLike auto& in_, gr::OutputSpanLike auto& out_) const {
        const std::size_t n = std::min(in_.size(), out_.size());
        for (std::size_t i = 0UZ; i < n; ++i) {
            _previous = alpha * in_[i] + (1.f - alpha) * _previous;
            out_[i]   = _previous;
        }
        std::ignore = in_.consume(n);
        out_.publish(n);
        return gr::work::Status::OK;
    }
};

} // namespace gr::styles

namespace gr::styles {

struct MutatingProcessOne : Block<MutatingProcessOne> {
    PortIn<float>  in;
    PortOut<float> out;

    float _runningSum = 0.f;

    GR_MAKE_REFLECTABLE(MutatingProcessOne, in, out);

    [[nodiscard]] float processOne(float sample) noexcept {
        _runningSum += sample;
        return _runningSum;
    }
};

} // namespace gr::styles

int main() {
    using namespace boost::ut;

    using gr::testing::operator""_domain_test;

    const bool syclAvailable = gr::device::registerSyclRuntime();
    std::ignore              = gr::test::requireHostSycl();

    "a multi-port block that cannot be relocated refuses its device rather than running on the CPU"_test = [syclAvailable] {
        if (!syclAvailable) {
            return;
        }
        const auto servedDomain = gr::test::firstServedSyclDomain();
        if (!servedDomain) {
            return;
        }
        using namespace gr::testing;
        constexpr gr::Size_t kN = 64U;

        gr::Graph flow;
        auto&     sourceA = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kN}, {"mark_tag", false}});
        auto&     sourceB = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kN}, {"mark_tag", false}});
        auto&     scaleB  = flow.emplaceBlock<gr::styles::Gain>({{"gain", 10.f}});
        auto&     dut     = flow.emplaceBlock<gr::styles::TwoInputNonRelocatable>({{"gr:compute_domain", std::string(*servedDomain)}});
        auto&     sink    = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_expected", kN}, {"log_samples", true}});
        expect(flow.connect<"out", "in0">(sourceA, dut).has_value());
        expect(flow.connect<"out", "in">(sourceB, scaleB).has_value());
        expect(flow.connect<"out", "in1">(scaleB, dut).has_value());
        expect(flow.connect<"out", "in">(dut, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        const std::size_t refusals = gr::test::deviceRefusalsDuring([&sched] { gr::test::runAbsorbingRefusal(sched); });

        expect(gt(refusals, 0UZ)) << "a member that cannot be relocated must be named, not worked around";
        expect(eq(sched.state(), gr::lifecycle::State::ERROR)) << "and it must stop the graph: the same body on the CPU returns the same numbers, which hides the misconfiguration";
    };

    "style 1s with state: the documented one-pole gives the same answer on every domain"_domain_test = [](auto& ctx) {
        const std::string_view domain = ctx.domain();
        using namespace gr::testing;
        constexpr gr::Size_t kN = 512U;

        const auto runOn = [kN](std::string_view onDomain) {
            gr::Graph flow;
            auto&     source = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kN}, {"mark_tag", false}});
            auto&     dut    = flow.emplaceBlock<gr::styles::OnePole>({{"gr:compute_domain", std::string(onDomain)}, {"alpha", 0.2f}});
            auto&     sink   = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_expected", kN}, {"log_samples", true}});
            expect(flow.connect<"out", "in">(source, dut, {.minBufferSize = 32UZ}).has_value());
            expect(flow.connect<"out", "in">(dut, sink, {.minBufferSize = 32UZ}).has_value());
            gr::scheduler::Simple<> sched;
            expect(sched.exchange(std::move(flow)).has_value());
            gr::test::runAbsorbingRefusal(sched);
            return std::vector<float>(sink._samples.begin(), sink._samples.end());
        };

        const std::vector<float> onHost = runOn("host");
        expect(eq(onHost.size(), static_cast<std::size_t>(kN))) << "the host oracle must be a complete run";
        expect(std::ranges::is_sorted(onHost)) << "a one-pole low-pass of a ramp rises monotonically";

        std::vector<float> onDevice;
        const std::size_t  refusals = gr::testing::expectRanOnAdapter(domain, [&] { return gr::test::deviceRefusalsDuring([&] { onDevice = runOn(domain); }); });
        expect(eq(refusals, 0UZ)) << std::format("'{}' must reach the kernel", domain);
        expect(std::ranges::equal(onDevice, onHost, [](float lhs, float rhs) { return std::abs(lhs - rhs) <= 1e-4f * std::max(1.f, std::abs(rhs)); })) //
            << std::format("the same source on '{}' must give the same answer as on the host", domain);
    } | gr::testing::kOffloadDomains;

    "a block whose type no tier can take refuses the served domain instead of running somewhere else"_test = [syclAvailable] {
        if (!syclAvailable) {
            return;
        }
        const auto servedDomain = gr::test::firstServedSyclDomain();
        if (!servedDomain) {
            return;
        }
        using namespace gr::testing;
        constexpr gr::Size_t kN = 64U;

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kN}, {"mark_tag", false}});
        // '!' is what turns "this block's type cannot reach the device" from a warning into a stop; without it the
        // settled policy is to fall back to the host, which is what the neighbouring case asserts
        auto& dut  = flow.emplaceBlock<gr::styles::MutatingProcessOne>({{"gr:compute_domain", std::string(*servedDomain) + "!"}});
        auto& sink = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_expected", kN}, {"log_samples", true}});
        expect(flow.connect<"out", "in">(source, dut).has_value());
        expect(flow.connect<"out", "in">(dut, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        std::ignore = sched.runAndWait();
        expect(eq(dut.state(), gr::lifecycle::State::ERROR)) << "a served device the block's own type cannot reach must refuse, not run somewhere else";
        expect(eq(sched.state(), gr::lifecycle::State::ERROR)) << "and the refusal must reach the scheduler rather than being logged and stepped over";
        expect(lt(sink._samples.size(), static_cast<std::size_t>(kN))) << "a refused block must not have processed the stream";
    };

    "a domain no machine here serves runs anyway, on the fallback the warning named"_test = [syclAvailable] {
        if (!syclAvailable) {
            return;
        }
        using namespace gr::testing;
        constexpr gr::Size_t kN = 64U;

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kN}, {"mark_tag", false}});
        auto&     dut    = flow.emplaceBlock<gr::styles::Gain>({{"gain", 2.f}, {"gr:compute_domain", std::string("gpu:cuda")}});
        auto&     sink   = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_expected", kN}, {"log_samples", true}});
        expect(flow.connect<"out", "in">(source, dut).has_value());
        expect(flow.connect<"out", "in">(dut, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value()) << "an unavailable domain is a deployment fact, not a wiring error: the graph must still run";
        expect(eq(sink._samples.size(), static_cast<std::size_t>(kN))) << "and it must produce the same answers the declared domain would have";
    };

    "style 1c with two inputs: the view tier serves every declared port"_test = [syclAvailable] {
        if (!syclAvailable) {
            return;
        }
        const auto servedDomain = gr::test::firstServedSyclDomain();
        if (!servedDomain) {
            return;
        }
        using namespace gr::testing;
        const std::string    computeDomain(*servedDomain);
        constexpr gr::Size_t kN = 256U;

        const auto runIt = [&computeDomain, kN](std::vector<float>& samples) {
            gr::Graph flow;
            auto&     sourceA = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kN}, {"mark_tag", false}});
            auto&     sourceB = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kN}, {"mark_tag", false}});
            auto&     scaleB  = flow.emplaceBlock<gr::styles::Gain>({{"gr:compute_domain", computeDomain}, {"gain", 10.f}});
            auto&     combine = flow.emplaceBlock<gr::styles::WeightedDifferenceBulk>({{"gr:compute_domain", computeDomain}});
            auto&     sink    = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_expected", kN}, {"log_samples", true}});

            expect(flow.connect<"out", "in0">(sourceA, combine).has_value());
            expect(flow.connect<"out", "in">(sourceB, scaleB).has_value());
            expect(flow.connect<"out", "in1">(scaleB, combine).has_value());
            expect(flow.connect<"out", "in">(combine, sink).has_value());

            gr::scheduler::Simple<> sched;
            expect(sched.exchange(std::move(flow)).has_value());
            expect(sched.runAndWait().has_value());
            samples.assign(sink._samples.begin(), sink._samples.end());
        };

        std::vector<float> samples;
        expect(eq(gr::test::deviceRefusalsDuring([&] { runIt(samples); }), 0UZ)) << "a two-input view body that fell back would return these same numbers";

        bool valuesOk = samples.size() == static_cast<std::size_t>(kN);
        for (std::size_t i = 0UZ; valuesOk && i < samples.size(); ++i) {
            valuesOk = samples[i] == static_cast<float>(i) - 2.f * (static_cast<float>(i) * 10.f);
        }
        expect(valuesOk) << "both input views reached the kernel, in the order the block declares them";
    };

    "style 1: an ordinary processOne runs unchanged on every backend"_test = [] {
        constexpr gr::Size_t kN     = 32U;
        const auto           onHost = runChain<gr::styles::Gain>("host", kN, [](auto&) {});
        expect(eq(onHost.size(), static_cast<std::size_t>(kN)));
        expect(eq(onHost[4], 12.f)) << "4 * gain(3)";

        for (const std::string_view domain : gr::testing::servedDomains()) {
            if (domain == gr::testing::kHostDomain) {
                continue;
            }
            const auto onDevice = gr::testing::expectRanOnAdapter(domain, [&] { return runChain<gr::styles::Gain>(domain, kN, [](auto&) {}); });
            expect(sameSamples(onDevice, onHost)) << "the same block, the same answer, on " << domain;
            expect(eq(gr::test::deviceRefusalsDuring([&] { std::ignore = runChain<gr::styles::Gain>(domain, kN, [](auto&) {}); }), 0UZ)) << "matching answers alone would also hold if the block had quietly fallen back";
        }
    };

    "a kernel without a WebGPU pipeline runs on the host with a warning, and stops where the domain is required"_test = [] {
        constexpr gr::Size_t kN     = 32U;
        const auto           onHost = runChain<gr::testing::GainInDouble>("host", kN, [](auto&) {});
        expect(eq(onHost.size(), static_cast<std::size_t>(kN)));
        for (const std::string_view domain : gr::testing::kWebGpuDomainNames) {
            if (!gr::testing::isServedForTest(domain)) {
                continue;
            }
            const std::uint64_t dispatchedBefore = gr::testing::gpuDispatchesOn(domain);
            expect(sameSamples(runChain<gr::testing::GainInDouble>(domain, kN, [](auto&) {}), onHost)) << "the f64 kernel falls back to the CPU on " << domain;
            expect(eq(gr::testing::gpuDispatchesOn(domain), dispatchedBefore)) << "a fallback is not a GPU dispatch";
            const ChainResult reported = runChainFull<gr::testing::GainInDouble>(domain, kN, [](auto&) {});
            expect(eq(reported.fallbacks.size(), 1UZ)) << "one ComputeDomainFallback message per run on " << domain;
            expect(!reported.fallbacks.empty() && reported.fallbacks[0].value_or<std::string>("compute_domain", std::string{}) == domain);
            expect(!reported.fallbacks.empty() && !reported.fallbacks[0].value_or<std::string>(gr::message::key::kWarning, std::string{}).empty()) << "it names why";
            const auto required = runChain<gr::testing::GainInDouble>(std::string(domain) + "!", kN, [](auto&) {});
            expect(lt(required.size(), static_cast<std::size_t>(kN))) << "'!' turns the fallback into a stop on " << domain;
        }
    };

    "a block type without a device path, placed on a device, runs on the host and says so in a message"_domain_test = [](auto& ctx) {
        const std::string_view domain = ctx.domain();
        constexpr gr::Size_t   kN     = 32U;
        const ChainResult      fallen = runChainFull<gr::styles::HostOnlyGain>(domain, kN, [](auto&) {});
        expect(sameSamples(fallen.samples, runChain<gr::styles::HostOnlyGain>("host", kN, [](auto&) {}))) << "the host answer on " << domain;
        expect(eq(fallen.fallbacks.size(), 1UZ)) << "one ComputeDomainFallback message on " << domain;
        expect(!fallen.fallbacks.empty() && fallen.fallbacks[0].value_or<std::string>(gr::message::key::kWarning, std::string{}).contains("offers no device path"));
    } | gr::testing::kOffloadDomains;

    "style 1b: pmr array settings are re-seated onto device memory and read by the kernel"_test = [syclAvailable] {
        constexpr gr::Size_t kN      = 32U;
        const auto           setTaps = [](gr::styles::Biquad& b) { b.taps = std::pmr::vector<float>{2.f, 1.f}; };

        const auto onHost = runChain<gr::styles::Biquad>("host", kN, setTaps);
        expect(eq(onHost[3], 7.f)) << "3 * taps[0](2) + taps[1](1)";

        if (syclAvailable && gr::testing::isServedForTest("gpu:sycl")) {
            expect(sameSamples(runChain<gr::styles::Biquad>("gpu:sycl", kN, setTaps), onHost)) << "the kernel indexes the migrated taps";
        }
        if (syclAvailable && gr::testing::isServedForTest("host:sycl")) {
            expect(sameSamples(runChain<gr::styles::Biquad>("host:sycl", kN, setTaps), onHost)) << "host memory, SYCL execution";
        }
        for (const std::string_view domain : gr::testing::kWebGpuDomainNames) {
            if (gr::testing::isServedForTest(domain)) {
                const auto onDevice = gr::testing::expectRanOnAdapter(domain, [&] { return runChain<gr::styles::Biquad>(domain, kN, setTaps); });
                expect(sameSamples(onDevice, onHost)) << "the kernel follows the mirror's pointer to the migrated taps on " << domain;
            }
        }
    };

    "style 1c: a const processBulk is moved to the device and computes what the CPU computes"_test = [] {
        constexpr gr::Size_t kN = 32U;

        const auto onHost = runChain<gr::styles::SpanSum>("host", kN, [](auto&) {});
        expect(eq(onHost.size(), static_cast<std::size_t>(kN)));

        if (const auto domain = gr::test::firstServedSyclDomain()) {
            expect(sameSamples(runChain<gr::styles::SpanSum>(*domain, kN, [](auto&) {}), onHost)) << "the device path must not change what the block computes";
        }
    };

    "a plain-C++ block reads a scalar, an integral and a pmr collection from one kernel"_test = [syclAvailable] {
        // nothing in Mixer mentions a device, yet the same source computes the same answer either way
        constexpr gr::Size_t kN        = 32U;
        const auto           configure = [](auto& block) {
            block.gain = 4.f;
            block.tap  = 2U;
            block.taps = std::pmr::vector<float>{0.f, 10.f, 100.f};
        };

        const auto onHost = runChain<gr::styles::Mixer>("host", kN, configure);
        expect(eq(onHost.size(), static_cast<std::size_t>(kN)));
        expect(eq(onHost[3], 112.f)) << "3 * gain(4) + taps[tap(2)](100) -- all three settings reached the body";

        for (std::string_view domain : {"gpu:sycl", "host:sycl"}) {
            if (!syclAvailable || !gr::testing::isServedForTest(domain)) {
                continue;
            }
            expect(sameSamples(runChain<gr::styles::Mixer>(domain, kN, configure), onHost)) //
                << std::format("scalar, integral and pmr settings all read identically on {}", domain);
        }
    };

    "the same mixed settings read from the framework-managed processBulk tier"_test = [syclAvailable] {
        constexpr gr::Size_t kN        = 32U;
        const auto           configure = [](auto& block) {
            block.gain = 4.f;
            block.tap  = 2U;
            block.taps = std::pmr::vector<float>{0.f, 10.f, 100.f};
        };

        const auto onHost = runChain<gr::styles::MixerBulk>("host", kN, configure);
        expect(eq(onHost.size(), static_cast<std::size_t>(kN)));
        expect(eq(onHost[3], 112.f)) << "the bulk tier reads the same three settings as processOne";

        for (std::string_view domain : {"gpu:sycl", "host:sycl"}) {
            if (!syclAvailable || !gr::testing::isServedForTest(domain)) {
                continue;
            }
            expect(sameSamples(runChain<gr::styles::MixerBulk>(domain, kN, configure), onHost)) //
                << std::format("a const processBulk reads its settings on {} exactly as it does on the host", domain);
        }
    };

    "style 3: processBulk(ctx, ...) owns the queue and runs on the host thread"_test = [] {
        constexpr gr::Size_t kN     = 32U;
        const auto           domain = gr::test::firstServedSyclDomain();
        if (!domain) {
            return;
        }
        const auto samples = runChain<gr::styles::SyclGain>(*domain, kN, [](auto&) {});
        expect(eq(samples.size(), static_cast<std::size_t>(kN)));
        expect(eq(samples[5], 15.f)) << "5 * gain(3), computed through the user's own submission";
    };

    "tags flow through a device block on every served tier"_test = [] {
        // forwardInputTags() only forwards `gr:`-prefixed or registered keys, so a bare "kind" is dropped
        // on every tier, host included
        constexpr gr::Size_t  kN      = 32U;
        constexpr std::size_t kTagIdx = 5UZ;
        gr::property_map      payload;
        gr::tag::put(payload, "gr:kind", gr::pmt::Value("device-tag"));
        const std::vector<gr::testing::OwningTag> tags{gr::testing::OwningTag{kTagIdx, payload}};

        const auto expectTagPreserved = [kTagIdx]<typename TBlock>(std::string_view domain, const std::vector<gr::testing::OwningTag>& sourceTags, std::string_view label) {
            const auto onHost   = runChainFull<TBlock>("host", kN, [](auto&) {}, sourceTags);
            const auto onDevice = runChainFull<TBlock>(domain, kN, [](auto&) {}, sourceTags);
            expect(eq(onHost.tags.size(), 1UZ)) << label;
            expect(eq(onDevice.tags.size(), 1UZ)) << label;
            if (onHost.tags.size() != 1UZ || onDevice.tags.size() != 1UZ) {
                return;
            }
            expect(eq(onHost.tags[0].index, kTagIdx)) << label;
            expect(eq(onDevice.tags[0].index, onHost.tags[0].index)) << label << ": tag must arrive at the same sample index as on the host";
            expect(onDevice.tags[0].map == onHost.tags[0].map) << label << ": tag payload must be unchanged";
        };

        if (const auto domain = gr::test::firstServedSyclDomain()) {
            expectTagPreserved.operator()<gr::styles::Gain>(*domain, tags, "style 1 (processOne, tier: auto-parallel) on SYCL");
            expectTagPreserved.operator()<gr::styles::SpanSum>(*domain, tags, "style 1c (processBulk, tier: framework device-bulk) on SYCL");
        }
    };

    "a settings change mid-stream reaches the device mirror"_test = [] {
        // the mirror refreshes only when the settings epoch moves, so a tag-borne change must still land
        constexpr gr::Size_t  kN           = 32U;
        constexpr std::size_t kChangeAt    = 16UZ;
        constexpr float       kInitialGain = 3.f; // gr::styles::Gain's default
        constexpr float       kUpdatedGain = 5.f;

        const std::vector<gr::testing::OwningTag> tags{gr::testing::OwningTag{kChangeAt, gr::property_map{{"gain", kUpdatedGain}}}};

        const auto onHost = runChainFull<gr::styles::Gain>("host", kN, [](auto&) {}, tags);
        expect(eq(onHost.samples.size(), static_cast<std::size_t>(kN)));
        for (std::size_t i = 0UZ; i < kChangeAt && i < onHost.samples.size(); ++i) {
            expect(eq(onHost.samples[i], static_cast<float>(i) * kInitialGain)) << std::format("host sample {} runs with the initial gain", i);
        }
        for (std::size_t i = kChangeAt; i < onHost.samples.size(); ++i) {
            expect(eq(onHost.samples[i], static_cast<float>(i) * kUpdatedGain)) << std::format("host sample {} runs with the updated gain", i);
        }

        if (const auto domain = gr::test::firstServedSyclDomain()) {
            const auto onDevice = runChainFull<gr::styles::Gain>(*domain, kN, [](auto&) {}, tags);
            expect(sameSamples(onDevice.samples, onHost.samples)) << "the device mirror must observe the mid-stream gain change identically to the host";
        }
    };

    return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0;
}
