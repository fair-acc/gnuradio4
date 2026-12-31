#include <gnuradio-4.0/audio/SineOscillator.hpp>

#include <boost/ut.hpp>
#include <gnuradio-4.0/algorithm/Measurement.hpp>
#include <gnuradio-4.0/device/DeviceSpans.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <span>
#include <vector>

using namespace boost::ut;
using namespace gr::audio;

namespace {

template<typename TBlock>
[[nodiscard]] gr::property_map applyAndReturnRefusedParameters(TBlock& block, const gr::property_map& settings) {
    expect(block.settings().set(settings).empty()) << fatal << "every key is a known setting";
    expect(block.settings().activateContext() != std::nullopt) << fatal;
    return block.settings().applyStagedParameters().refusedParameters;
}

template<typename TBlock>
void applySettings(TBlock& block, const gr::property_map& settings) {
    expect(applyAndReturnRefusedParameters(block, settings).empty()) << fatal << "every value is accepted";
}

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

[[nodiscard]] bool isAllFinite(const auto& samples) {
    return std::ranges::all_of(samples, [](auto sample) { return std::isfinite(static_cast<double>(sample)); });
}

// SineOscillator releases samples by wall-clock time: polls processBulk() until `nSamples` are published; the values do not depend on how they split across calls
std::vector<float> runOscillator(SineOscillator<float>& oscillator, std::size_t nSamples) {
    std::vector<float> result(nSamples);
    std::size_t        produced = 0UZ;
    while (produced < nSamples) {
        gr::device::DeviceSpanAccounting    accounting;
        gr::device::DeviceOutputSpan<float> span{._data = result.data() + produced, ._size = nSamples - produced, ._acct = &accounting};
        std::ignore = oscillator.processBulk(span);
        produced += accounting.published;
    }
    return result;
}

[[nodiscard]] double pitchOfAudioHz(std::span<const float> samples, double sampleRate) {
    const auto cyclesPerSample = gr::algorithm::measurement::frequency(samples);
    expect(cyclesPerSample.has_value()) << fatal << "window must contain a full period";
    return *cyclesPerSample * sampleRate;
}

[[nodiscard]] std::size_t numSamplesDuringTime(double seconds, float sampleRate) { return static_cast<std::size_t>(std::lround(seconds * static_cast<double>(sampleRate))); }

} // namespace

const suite<"SineOscillator"> sineOscillatorTests = [] {
    constexpr double kTestingSampleRate = 48000.;
    const auto       makeSineOscillator = [=](double frequency, float portamento = 0.f, float amplitude = 1.f) {
        auto oscillator = std::make_unique<SineOscillator<float>>(gr::property_map{{"sample_rate", kTestingSampleRate}, {"frequency", frequency}, {"portamento", portamento}, {"amplitude", amplitude}});
        oscillator->init(oscillator->progress);
        oscillator->start();
        return oscillator;
    };

    "produces a sine with the set frequency and amplitude, starting at zero phase"_test = [&] {
        constexpr double kEpsilon = 1e-4;
        for (const double frequency : {50., 440., 5000.}) {
            for (const float amplitude : {.25f, 1.f}) {
                auto        oscillator = makeSineOscillator(frequency, 0.f, amplitude);
                const auto  samples    = runOscillator(*oscillator, 2000UZ);
                std::size_t mismatches = 0UZ;
                for (std::size_t i = 0UZ; i < samples.size(); ++i) {
                    const double expected = static_cast<double>(amplitude) * std::sin(2. * std::numbers::pi * frequency * static_cast<double>(i) / static_cast<double>(kTestingSampleRate));
                    mismatches += std::abs(static_cast<double>(samples[i]) - expected) > kEpsilon ? 1UZ : 0UZ;
                }
                expect(eq(mismatches, 0UZ)) << std::format("{} Hz, amplitude {}", frequency, amplitude);
                oscillator->stop();
            }
        }
    };

    "publishes nothing and reports insufficient items when there is no room for output"_test = [&] {
        auto                                oscillator = makeSineOscillator(440.);
        gr::device::DeviceSpanAccounting    accounting;
        gr::device::DeviceOutputSpan<float> empty{._acct = &accounting};
        expect(oscillator->processBulk(empty) == gr::work::Status::INSUFFICIENT_INPUT_ITEMS);
        expect(eq(accounting.published, 0UZ));
        oscillator->stop();
    };

    constexpr double      kLowFrequency  = 440.;
    constexpr double      kHighFrequency = 880.;
    const double          midFrequency   = std::sqrt(kLowFrequency * kHighFrequency); // halfway in pitch
    constexpr std::size_t kSampleWindow  = 480UZ;                                     // 10 ms, several periods at these frequencies

    "without portamento, a frequency change applies immediately"_test = [&] {
        auto oscillator = makeSineOscillator(kLowFrequency);
        std::ignore     = runOscillator(*oscillator, kSampleWindow);
        applySettings(*oscillator, {{"frequency", kHighFrequency}});
        expect(approx(pitchOfAudioHz(runOscillator(*oscillator, kSampleWindow), kTestingSampleRate), kHighFrequency, .01 * kHighFrequency));
        oscillator->stop();
    };

    constexpr float   kTestingPortamento = .05f;
    const std::size_t glideSamples       = numSamplesDuringTime(static_cast<double>(kTestingPortamento), kTestingSampleRate);

    "with portamento, the pitch glides evenly to the new frequency over the portamento time"_test = [&] {
        auto oscillator = makeSineOscillator(kLowFrequency, kTestingPortamento);
        std::ignore     = runOscillator(*oscillator, kSampleWindow);
        applySettings(*oscillator, {{"frequency", kHighFrequency}});
        const auto glide = runOscillator(*oscillator, glideSamples + 2UZ * kSampleWindow);
        const auto span  = std::span<const float>(glide);

        const double start     = pitchOfAudioHz(span.first(kSampleWindow), kTestingSampleRate);
        const auto   midPeriod = static_cast<std::size_t>(kTestingSampleRate / midFrequency); // the measured period starts at the first rising crossing, so starting one period early makes it straddle the midpoint
        const double midpoint  = pitchOfAudioHz(span.subspan(glideSamples / 2UZ - midPeriod, kSampleWindow), kTestingSampleRate);
        const double end       = pitchOfAudioHz(span.subspan(glideSamples, kSampleWindow), kTestingSampleRate);
        expect(start > kLowFrequency && start < midFrequency) << std::format("starts near the old frequency: {}", start);
        expect(approx(midpoint, midFrequency, .02 * midFrequency)) << std::format("halfway in pitch at half the portamento time: {}", midpoint);
        expect(approx(end, kHighFrequency, .01 * kHighFrequency)) << std::format("reaches the new frequency: {}", end);
        oscillator->stop();
    };

    "a frequency change during a glide starts the new glide from the current pitch"_test = [&] {
        auto oscillator = makeSineOscillator(kLowFrequency, kTestingPortamento);
        applySettings(*oscillator, {{"frequency", kHighFrequency}});
        const auto   firstHalf   = runOscillator(*oscillator, glideSamples / 2UZ);
        const double pitchBefore = pitchOfAudioHz(std::span<const float>(firstHalf).last(kSampleWindow / 3UZ), kTestingSampleRate);

        applySettings(*oscillator, {{"frequency", kLowFrequency}});
        const auto   reversed   = runOscillator(*oscillator, glideSamples + kSampleWindow);
        const double pitchAfter = pitchOfAudioHz(std::span<const float>(reversed).first(kSampleWindow / 2UZ), kTestingSampleRate);
        expect(approx(pitchBefore, midFrequency, .05 * midFrequency)) << std::format("before the change: {}", pitchBefore);
        expect(approx(pitchAfter, midFrequency, .05 * midFrequency)) << std::format("no jump to either end of the glide after the change: {}", pitchAfter);
        expect(approx(pitchOfAudioHz(std::span<const float>(reversed).last(kSampleWindow), kTestingSampleRate), kLowFrequency, .01 * kLowFrequency)) << "reaches the new target";
        oscillator->stop();
    };

    "changing an unrelated setting during a glide does not restart the glide"_test = [&] {
        auto oscillator = makeSineOscillator(kLowFrequency, kTestingPortamento);
        applySettings(*oscillator, {{"frequency", kHighFrequency}});
        std::ignore = runOscillator(*oscillator, glideSamples / 2UZ);
        applySettings(*oscillator, {{"amplitude", .5f}});
        std::ignore     = runOscillator(*oscillator, glideSamples / 2UZ);
        const auto tail = runOscillator(*oscillator, kSampleWindow);
        expect(approx(pitchOfAudioHz(tail, kTestingSampleRate), kHighFrequency, .01 * kHighFrequency)) << "the glide ends one portamento time after the frequency change";
        expect(approx(*std::ranges::max_element(tail), .5f, .01f)) << "the amplitude change applies";
        oscillator->stop();
    };

    "a frequency of zero or below is refused, and the oscillator keeps working"_test = [&] {
        for (const float glide : {0.f, kTestingPortamento}) {
            for (const double badFrequency : {0., -100., static_cast<double>(kNaN)}) {
                const auto context    = std::format("portamento {}, frequency {}", glide, badFrequency);
                auto       oscillator = makeSineOscillator(kLowFrequency, glide);
                std::ignore           = runOscillator(*oscillator, kSampleWindow);

                expect(applyAndReturnRefusedParameters(*oscillator, {{"frequency", badFrequency}}).contains("frequency")) << context << ": refused";
                expect(isAllFinite(runOscillator(*oscillator, kSampleWindow))) << context << ": while the bad frequency was sent";

                std::ignore      = applyAndReturnRefusedParameters(*oscillator, {{"frequency", kHighFrequency}});
                const auto after = runOscillator(*oscillator, glideSamples + kSampleWindow);
                expect(isAllFinite(after)) << context << ": after a valid frequency is set again";
                if (isAllFinite(after)) {
                    expect(approx(pitchOfAudioHz(std::span<const float>(after).last(kSampleWindow), kTestingSampleRate), kHighFrequency, .01 * kHighFrequency)) << context << ": plays the valid frequency";
                }
                oscillator->stop();
            }
        }
    };

    "a sample rate of zero or below is refused"_test = [&] {
        for (const float badSampleRate : std::array{0.f, -static_cast<float>(kTestingSampleRate), kNaN}) {
            auto oscillator = makeSineOscillator(kLowFrequency);
            // generating with an accepted sample rate of zero would wait forever for wall-clock samples, so a non-refusal ends this test case
            expect(applyAndReturnRefusedParameters(*oscillator, {{"sample_rate", badSampleRate}}).contains("sample_rate")) << fatal << std::format("sample_rate {} refused", badSampleRate);
            expect(isAllFinite(runOscillator(*oscillator, kSampleWindow))) << std::format("sample_rate {}", badSampleRate);
            oscillator->stop();
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
