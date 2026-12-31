#include <gnuradio-4.0/filter/LowPassFilter.hpp>

#include <boost/ut.hpp>
#include <gnuradio-4.0/algorithm/Measurement.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

using namespace boost::ut;
using namespace gr::filter;

namespace {

template<typename TBlock>
[[nodiscard]] gr::property_map applyAndReturnRefusedParameters(TBlock& block, const gr::property_map& settings) {
    expect(block.settings().set(settings).empty()) << fatal << "every key is a known setting";
    expect(block.settings().activateContext() != std::nullopt) << fatal;
    return block.settings().applyStagedParameters().refusedParameters;
}

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

[[nodiscard]] std::size_t numSamplesDuringTime(double seconds, float sampleRate) { return static_cast<std::size_t>(std::lround(seconds * static_cast<double>(sampleRate))); }

// from the RMS, not the peak, which depends on where the samples fall; exact for whole periods; `phase` keeps the input continuous across calls
[[nodiscard]] double outputAmplitude(LowPassFilter<float>& filter, double frequency, double seconds, double& phase) {
    std::vector<float> outputs(numSamplesDuringTime(seconds, filter.sample_rate));
    for (float& output : outputs) {
        output = filter.processOne(static_cast<float>(std::sin(phase)));
        phase += 2. * std::numbers::pi * frequency / static_cast<double>(filter.sample_rate);
    }
    return std::numbers::sqrt2 * gr::algorithm::measurement::rms(std::span<const float>(outputs)).value_or(std::numeric_limits<double>::quiet_NaN());
}

} // namespace

const suite<"LowPassFilter"> lowPassFilterTests = [] {
    constexpr float  kTestingSampleRate             = 48000.f;
    constexpr double kTestingTransientLengthSeconds = .1; // amount to discard from sampling to ignore frequency variation after lowpass changes
    constexpr double kTestingMeasureSeconds         = .05;
    const auto       makeFilter                     = [=](float cutoff, float smoothing = 0.f) {
        auto filter = std::make_unique<LowPassFilter<float>>(gr::property_map{{"sample_rate", kTestingSampleRate}, {"cutoff", cutoff}, {"cutoff_smoothing_time", smoothing}});
        filter->init(filter->progress);
        filter->start();
        return filter;
    };
    const auto amplitudeOfFrequencyWithFilterApplied = [](LowPassFilter<float>& filter, double frequency) {
        double phase = 0.;
        std::ignore  = outputAmplitude(filter, frequency, kTestingTransientLengthSeconds, phase);
        return outputAmplitude(filter, frequency, kTestingMeasureSeconds, phase);
    };

    "passes frequencies below the cutoff, -3 dB at the cutoff, and attenuates above it"_test = [&] {
        for (const float cutoff : {200.f, 1000.f, 4000.f}) {
            const auto   context             = std::format("cutoff {} Hz", cutoff);
            const double frequencyAtPassband = amplitudeOfFrequencyWithFilterApplied(*makeFilter(cutoff), static_cast<double>(cutoff) / 10.);
            const double frequencyAtCutoff   = amplitudeOfFrequencyWithFilterApplied(*makeFilter(cutoff), static_cast<double>(cutoff));
            const double frequencyAtStopBand = amplitudeOfFrequencyWithFilterApplied(*makeFilter(cutoff), static_cast<double>(cutoff) * 4.);
            expect(approx(frequencyAtPassband, 1., .01)) << context << ": passband";
            expect(approx(frequencyAtCutoff, 1. / std::numbers::sqrt2, .02)) << context << ": half power at the cutoff";
            expect(lt(frequencyAtStopBand, std::pow(4., -4.) * 1.1)) << context << ": 4th order rolloff, at least 24 dB per octave";
        }
    };

    "DC passes unchanged"_test = [&] {
        auto            filter = makeFilter(100.f);
        float           output = 0.f;
        constexpr float kDC    = .75f;
        for (std::size_t i = 0UZ; i < numSamplesDuringTime(kTestingTransientLengthSeconds, kTestingSampleRate); ++i) {
            output = filter->processOne(kDC);
        }
        expect(approx(output, kDC, 1e-4f));
    };

    "out of range cutoffs behave like the nearest valid cutoff"_test = [&] {
        const auto sameOutput = [](LowPassFilter<float>& a, LowPassFilter<float>& b) {
            for (std::size_t i = 0UZ; i < 1000UZ; ++i) {
                const float input = static_cast<float>(std::sin(.3 * static_cast<double>(i)) + std::sin(2.9 * static_cast<double>(i)));
                if (a.processOne(input) != b.processOne(input)) {
                    return false;
                }
            }
            return true;
        };
        constexpr float kTestingMaxCutoff = .49f * kTestingSampleRate;
        expect(sameOutput(*makeFilter(kTestingMaxCutoff), *makeFilter(10.f * kTestingSampleRate))) << "above 0.49 * sample_rate";
        expect(sameOutput(*makeFilter(1.f), *makeFilter(0.f))) << "zero";
        expect(sameOutput(*makeFilter(1.f), *makeFilter(-100.f))) << "negative";
    };
};

const suite<"LowPassFilterInvalidSettings"> lowPassFilterInvalidSettingsTests = [] {
    constexpr float kTestingSampleRate        = 48000.f;
    const auto      areAllOutputsInValidRange = [](LowPassFilter<float>& filter) {
        std::vector<float> outputs(1000UZ);
        for (std::size_t i = 0UZ; i < outputs.size(); ++i) {
            outputs[i] = filter.processOne(static_cast<float>(std::sin(.3 * static_cast<double>(i)) + std::sin(2.9 * static_cast<double>(i))));
        }
        return std::ranges::all_of(outputs, [](float v) { return std::isfinite(v) && std::abs(v) < 10.f; });
    };

    "for any positive sample rate, bounded input gives bounded output"_test = [&] {
        for (const float lowSampleRate : {1.f, 1.5f, 2.f}) { // 0.49 * sample_rate is below the 1 Hz cutoff floor
            for (const float cutoff : {.25f, 1.f, 1000.f}) {
                LowPassFilter<float> filter({{"sample_rate", lowSampleRate}, {"cutoff", cutoff}});
                filter.init(filter.progress);
                filter.start();
                expect(areAllOutputsInValidRange(filter)) << std::format("sample_rate {}, cutoff {}", lowSampleRate, cutoff);
            }
        }
    };

    "a sample rate of zero or below is refused and filtering continues"_test = [&] {
        for (const float badSampleRate : {0.f, -kTestingSampleRate, kNaN}) {
            LowPassFilter<float> filter({{"sample_rate", kTestingSampleRate}, {"cutoff", 1000.f}});
            filter.init(filter.progress);
            filter.start();
            expect(applyAndReturnRefusedParameters(filter, {{"sample_rate", badSampleRate}}).contains("sample_rate")) << std::format("sample_rate {} refused", badSampleRate);
            expect(areAllOutputsInValidRange(filter)) << std::format("sample_rate {}", badSampleRate);
        }
    };

    "a NaN cutoff is refused and filtering continues"_test = [&] {
        LowPassFilter<float> filter({{"sample_rate", kTestingSampleRate}, {"cutoff", 1000.f}});
        filter.init(filter.progress);
        filter.start();
        expect(applyAndReturnRefusedParameters(filter, {{"cutoff", kNaN}}).contains("cutoff")) << "refused";
        expect(areAllOutputsInValidRange(filter)) << "while the NaN was sent";
        std::ignore = applyAndReturnRefusedParameters(filter, {{"cutoff", 1000.f}});
        expect(areAllOutputsInValidRange(filter)) << "after a valid cutoff is set again";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
