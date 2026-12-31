#include <gnuradio-4.0/audio/GainEnvelope.hpp>

#include <boost/ut.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <ranges>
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

[[nodiscard]] std::size_t numSamplesDuringTime(double seconds, float sampleRate) { return static_cast<std::size_t>(std::lround(seconds * static_cast<double>(sampleRate))); }

template<typename T>
[[nodiscard]] std::vector<double> runEnvelope(GainEnvelope<T>& envelope, std::size_t nSamples, T input) {
    std::vector<double> volumes(nSamples);
    for (double& volume : volumes) {
        volume = static_cast<double>(envelope.processOne(input)) / static_cast<double>(input);
    }
    return volumes;
}

// volumes are read back from float samples, so they match a double level only to float precision
constexpr double   kVolumeTolerance = 1e-6;
[[nodiscard]] bool isVolumeEqual(double volume, double level) { return std::abs(volume - level) < kVolumeTolerance; }

[[nodiscard]] std::size_t indexOfFirstSampleAtVolume(const std::vector<double>& volumes, double level) {
    return static_cast<std::size_t>(std::ranges::distance(volumes.begin(), std::ranges::find_if(volumes, [level](double v) { return isVolumeEqual(v, level); })));
}

} // namespace

const suite<"GainEnvelope"> gainEnvelopeTests = [] {
    "while pressed, the attack ramps linearly to full volume in the attack time"_test = [] {
        for (const float sampleRate : {8000.f, 48000.f}) {
            for (const double attack : {.001, .01, .1}) {
                GainEnvelope<float> envelope({{"sample_rate", sampleRate}, {"attack", attack}, {"pressed", true}});
                envelope.init(envelope.progress);
                const std::size_t attackSamples = numSamplesDuringTime(attack, sampleRate);
                const auto        volumes       = runEnvelope(envelope, 2UZ * attackSamples, 1.f);
                const std::size_t peakIndex     = indexOfFirstSampleAtVolume(volumes, 1.);
                const auto        context       = std::format("attack {} s at {} Hz", attack, sampleRate);

                expect(peakIndex + 1UZ >= attackSamples && peakIndex <= attackSamples) << context << std::format(": full volume after {} samples", peakIndex + 1UZ);
                expect(std::ranges::is_sorted(volumes)) << context << ": volume never decreases during attack with no decay";
                expect(std::ranges::all_of(volumes | std::views::drop(peakIndex), [](double v) { return isVolumeEqual(v, 1.); })) << context << ": stays at full volume once reached";
            }
        }
    };

    "zero attack reaches full volume on the first sample"_test = [] {
        GainEnvelope<float> envelope({{"attack", 0.}, {"pressed", true}});
        envelope.init(envelope.progress);
        expect(eq(envelope.processOne(1.f), 1.f));
    };

    "unpressed envelope is silent"_test = [] {
        GainEnvelope<float> envelope({{"pressed", false}});
        envelope.init(envelope.progress);
        const auto volumes = runEnvelope(envelope, 100UZ, 1.f);
        expect(std::ranges::all_of(volumes, [](double v) { return isVolumeEqual(v, 0.); }));
    };

    "after the attack, the decay falls to the sustain level in the decay time and holds it"_test = [] {
        constexpr float  kTestingSampleRate = 8000.f;
        constexpr double kTestingDecay      = .05;
        for (const double sustain : {0., .3, .9}) {
            GainEnvelope<float> envelope({{"sample_rate", kTestingSampleRate}, {"attack", 0.}, {"decay", kTestingDecay}, {"sustain_fraction", sustain}, {"pressed", true}});
            envelope.init(envelope.progress);
            expect(eq(envelope.processOne(1.f), 1.f)) << fatal << "zero attack";
            const std::size_t decaySamples = numSamplesDuringTime(kTestingDecay, kTestingSampleRate);
            const auto        volumes      = runEnvelope(envelope, 2UZ * decaySamples, 1.f);
            const std::size_t sustainIndex = indexOfFirstSampleAtVolume(volumes, sustain);

            expect(sustainIndex + 1UZ >= decaySamples && sustainIndex <= decaySamples) << std::format("sustain {}: reached after {} samples", sustain, sustainIndex + 1UZ);
            expect(std::ranges::is_sorted(volumes, std::greater{})) << "volume never rises during decay";
            expect(std::ranges::all_of(volumes | std::views::drop(sustainIndex), [sustain](double v) { return isVolumeEqual(v, sustain); })) << "holds the sustain level while pressed";
        }
    };

    "raising the sustain level while held raises the volume to the new level"_test = [] {
        constexpr float     kTestingSampleRate = 8000.f;
        GainEnvelope<float> envelope({{"sample_rate", kTestingSampleRate}, {"attack", 0.}, {"decay", .01}, {"sustain_fraction", .2}, {"pressed", true}});
        envelope.init(envelope.progress);
        const auto settled = runEnvelope(envelope, numSamplesDuringTime(.1, kTestingSampleRate), 1.f);
        expect(isVolumeEqual(settled.back(), .2)) << fatal << "settled at the initial sustain level";

        constexpr double kTestingRaisedSustain = .7;
        applySettings(envelope, {{"sustain_fraction", kTestingRaisedSustain}});
        const auto volumes = runEnvelope(envelope, numSamplesDuringTime(.1, kTestingSampleRate), 1.f);
        expect(volumes.front() > settled.back()) << "starts rising immediately";
        expect(std::ranges::is_sorted(volumes));
        expect(isVolumeEqual(volumes.back(), kTestingRaisedSustain)) << "settles at the new sustain level without overshooting";
    };

    "after release, the volume falls from the sustain level to silence in the release time"_test = [] {
        constexpr float  kTestingSampleRate = 8000.f;
        constexpr double kTestingRelease    = .05;
        constexpr double kTestingSustain    = .6;
        for (const double attack : {0., .01}) { // the release should start from the same point regardless of how the sustain level was reached
            GainEnvelope<float> envelope({{"sample_rate", kTestingSampleRate}, {"attack", attack}, {"sustain_fraction", kTestingSustain}, {"decay", .01}, {"release", kTestingRelease}, {"pressed", true}});
            envelope.init(envelope.progress);
            expect(isVolumeEqual(runEnvelope(envelope, numSamplesDuringTime(.1, kTestingSampleRate), 1.f).back(), kTestingSustain)) << fatal;

            applySettings(envelope, {{"pressed", false}});
            const std::size_t releaseSamples = numSamplesDuringTime(kTestingRelease, kTestingSampleRate);
            const auto        volumes        = runEnvelope(envelope, 2UZ * releaseSamples, 1.f);
            const std::size_t silenceIndex   = indexOfFirstSampleAtVolume(volumes, 0.);
            expect(silenceIndex + 1UZ >= releaseSamples && silenceIndex <= releaseSamples) << std::format("attack {}: silent after {} samples", attack, silenceIndex + 1UZ);
            expect(std::ranges::is_sorted(volumes, std::greater{}));
        }
    };

    "releasing during the attack fades out sooner, and pressing again resumes from the current volume"_test = [] {
        constexpr float     kTestingSampleRate = 8000.f;
        constexpr double    kTestingAttack     = .1;
        constexpr double    kTestingRelease    = .1;
        GainEnvelope<float> envelope({{"sample_rate", kTestingSampleRate}, {"attack", kTestingAttack}, {"release", kTestingRelease}, {"pressed", true}});
        envelope.init(envelope.progress);
        const std::size_t numAttackSamples = numSamplesDuringTime(kTestingAttack, kTestingSampleRate);
        const double      releasedAt       = runEnvelope(envelope, numAttackSamples / 4UZ, 1.f).back();
        expect(releasedAt > 0. && releasedAt < 1.) << fatal << "released mid-attack";

        applySettings(envelope, {{"pressed", false}});
        const auto        fadeOut                  = runEnvelope(envelope, numAttackSamples / 16UZ, 1.f);
        const std::size_t numSamplesForFullRelease = numSamplesDuringTime(kTestingRelease, kTestingSampleRate);
        const double      volumeBefore             = fadeOut.back();
        expect(volumeBefore < releasedAt && volumeBefore > 0.) << fatal << "partially faded";
        expect(lt(static_cast<double>(indexOfFirstSampleAtVolume(runEnvelope(envelope, numSamplesForFullRelease, 1.f), 0.)), static_cast<double>(numSamplesForFullRelease))) << "reaches silence before a full-volume release would";

        GainEnvelope<float> second({{"sample_rate", kTestingSampleRate}, {"attack", kTestingAttack}, {"release", kTestingRelease}, {"pressed", true}});
        second.init(second.progress);
        std::ignore = runEnvelope(second, numAttackSamples / 2UZ, 1.f);
        applySettings(second, {{"pressed", false}});
        const double volumeAtRepress = runEnvelope(second, numAttackSamples / 16UZ, 1.f).back();
        applySettings(second, {{"pressed", true}});
        const auto reattack = runEnvelope(second, numAttackSamples, 1.f);
        expect(reattack.front() > volumeAtRepress) << "attack continues upward from the current volume instead of restarting from silence";
        expect(lt(static_cast<double>(indexOfFirstSampleAtVolume(reattack, 1.)), static_cast<double>(numAttackSamples))) << "reaches full volume sooner than a full attack";
    };

    "a sample rate of zero or below is refused"_test = [] {
        constexpr float kTestingSampleRate = 8000.f;
        for (const float badSampleRate : {0.f, -kTestingSampleRate, kNaN}) {
            const auto          context = std::format("sample_rate {}", badSampleRate);
            GainEnvelope<float> envelope({{"sample_rate", kTestingSampleRate}, {"attack", .01}, {"release", .01}, {"pressed", true}});
            envelope.init(envelope.progress);

            expect(applyAndReturnRefusedParameters(envelope, {{"sample_rate", badSampleRate}}).contains("sample_rate")) << context << ": refused";
            const auto allValuesAreUnitValues = [](const std::vector<double>& volumes) { return std::ranges::all_of(volumes, [](double v) { return v >= 0. && v <= 1.; }); };
            expect(allValuesAreUnitValues(runEnvelope(envelope, numSamplesDuringTime(.1, kTestingSampleRate), 1.f))) << context << ": attack";
            std::ignore = applyAndReturnRefusedParameters(envelope, {{"pressed", false}});
            expect(allValuesAreUnitValues(runEnvelope(envelope, numSamplesDuringTime(.1, kTestingSampleRate), 1.f))) << context << ": release";
        }
    };

    "int16 samples"_test = [] {
        constexpr float            kTestingSampleRate  = 8000.f;
        constexpr std::int16_t     kTestingInputSample = 10000;
        constexpr double           kTestingSustain     = .5;
        GainEnvelope<std::int16_t> envelope({{"sample_rate", kTestingSampleRate}, {"attack", 0.}, {"sustain_fraction", kTestingSustain}, {"decay", 0.}, {"pressed", true}});
        envelope.init(envelope.progress);
        expect(eq(envelope.processOne(kTestingInputSample), kTestingInputSample)) << "full volume after zero attack";
        expect(eq(envelope.processOne(kTestingInputSample), static_cast<std::int16_t>(kTestingSustain * kTestingInputSample))) << "sustain level after zero decay";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
