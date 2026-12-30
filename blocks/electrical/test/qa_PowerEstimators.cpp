#include <boost/ut.hpp>

#include <cmath>
#include <complex>
#include <numbers>
#include <random>

#include <gnuradio-4.0/basic/StreamToTensor.hpp>
#include <gnuradio-4.0/electrical/PowerEstimators.hpp>
#include <gnuradio-4.0/meta/UncertainValue.hpp>
#include <gnuradio-4.0/test/ApplySettings.hpp>
#include <gnuradio-4.0/test/DeviceTestHelper.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>
#include <gnuradio-4.0/testing/TensorSource.hpp>

namespace {

using gr::electrical::PhasorOf;
using gr::electrical::PowerMetrics;
using gr::electrical::SystemUnbalance;

constexpr double kTwoPi = 2. * std::numbers::pi;

template<typename T>
using Frames = std::vector<typename gr::testing::TensorSource<T>::Frame>;

/** K phases of `voltageAt(phase, n)` and `currentAt(phase, n)`, cut into tensors of the given widths; an uncertain sample has `sigmaU`, `sigmaI` */
template<typename T>
std::pair<Frames<T>, Frames<T>> waveforms(std::size_t nPhases, const std::vector<std::size_t>& widths, auto&& voltageAt, auto&& currentAt, double sigmaU = 0., double sigmaI = 0.) {
    using TValue      = gr::meta::fundamental_base_value_type_t<T>;
    const auto sample = [](double value, double sigma) {
        if constexpr (gr::UncertainValueLike<T>) {
            return T{static_cast<TValue>(value), static_cast<TValue>(sigma)};
        } else {
            return static_cast<T>(value);
        }
    };
    std::pair<Frames<T>, Frames<T>> frames;
    std::size_t                     first = 0UZ;
    for (const std::size_t width : widths) {
        auto& u = frames.first.emplace_back(std::vector<std::size_t>{nPhases, width}, std::vector<T>(nPhases * width));
        auto& i = frames.second.emplace_back(std::vector<std::size_t>{nPhases, width}, std::vector<T>(nPhases * width));
        for (std::size_t phase = 0UZ; phase < nPhases; ++phase) {
            for (std::size_t n = 0UZ; n < width; ++n) {
                u.elements[phase * width + n] = sample(voltageAt(phase, first + n), sigmaU);
                i.elements[phase * width + n] = sample(currentAt(phase, first + n), sigmaI);
            }
        }
        first += width;
    }
    return frames;
}

[[nodiscard]] std::vector<std::size_t> evenWidths(std::size_t total, std::size_t width) { return std::vector<std::size_t>(total / width, width); }

template<typename T>
struct Results {
    std::vector<std::vector<T>>                           rmsVoltage, rmsCurrent, activePower, reactivePower, apparentPower, powerFactor;
    std::vector<std::vector<PhasorOf<T>>>                 voltagePhasor, currentPhasor;
    std::vector<std::pair<std::size_t, gr::property_map>> tags; // of activePower
    bool                                                  ran = false;
};

template<typename T>
Results<T> measure(auto& fixture, std::pair<Frames<T>, Frames<T>> input, gr::property_map settings, std::vector<std::pair<std::size_t, gr::property_map>> frameTags = {}) {
    auto& voltage       = fixture.template emplace<gr::testing::TensorSource<T>>();
    auto& current       = fixture.template emplace<gr::testing::TensorSource<T>>();
    voltage._frames     = std::move(input.first);
    current._frames     = std::move(input.second);
    voltage._sampleRate = settings.value_or<float>("sample_rate", 0.f);
    current._frameTags  = frameTags;
    voltage._frameTags  = std::move(frameTags);
    auto& meter         = fixture.template emplace<PowerMetrics<T>>(std::move(settings));
    using boost::ut::expect;
    expect(fixture.template connect<"out", "voltage">(voltage, meter).has_value());
    expect(fixture.template connect<"out", "current">(current, meter).has_value());
    auto& rmsU = fixture.template emplace<gr::testing::TensorCollector<T>>();
    auto& rmsI = fixture.template emplace<gr::testing::TensorCollector<T>>();
    auto& p    = fixture.template emplace<gr::testing::TensorCollector<T>>();
    auto& q    = fixture.template emplace<gr::testing::TensorCollector<T>>();
    auto& s    = fixture.template emplace<gr::testing::TensorCollector<T>>();
    auto& pf   = fixture.template emplace<gr::testing::TensorCollector<T>>();
    auto& u1   = fixture.template emplace<gr::testing::TensorCollector<PhasorOf<T>>>();
    auto& i1   = fixture.template emplace<gr::testing::TensorCollector<PhasorOf<T>>>();
    expect(fixture.template connect<"rmsVoltage", "in">(meter, rmsU).has_value());
    expect(fixture.template connect<"rmsCurrent", "in">(meter, rmsI).has_value());
    expect(fixture.template connect<"activePower", "in">(meter, p).has_value());
    expect(fixture.template connect<"reactivePower", "in">(meter, q).has_value());
    expect(fixture.template connect<"apparentPower", "in">(meter, s).has_value());
    expect(fixture.template connect<"powerFactor", "in">(meter, pf).has_value());
    expect(fixture.template connect<"voltagePhasor", "in">(meter, u1).has_value());
    expect(fixture.template connect<"currentPhasor", "in">(meter, i1).has_value());
    Results<T> results;
    results.ran           = fixture.run().has_value();
    results.rmsVoltage    = rmsU._elements;
    results.rmsCurrent    = rmsI._elements;
    results.activePower   = p._elements;
    results.reactivePower = q._elements;
    results.apparentPower = s._elements;
    results.powerFactor   = pf._elements;
    results.voltagePhasor = u1._elements;
    results.currentPhasor = i1._elements;
    results.tags          = p._tags;
    return results;
}

template<typename T>
Results<T> measure(std::pair<Frames<T>, Frames<T>> input, gr::property_map settings, std::vector<std::pair<std::size_t, gr::property_map>> frameTags = {}) {
    gr::testing::GraphFixture fixture;
    return measure<T>(fixture, std::move(input), std::move(settings), std::move(frameTags));
}

/** u = √2 U sin(ωn/fs + θ_k), i = √2 I sin(ωn/fs + θ_k − φ): the current lags by φ */
struct Sine {
    double voltageRms = 230.;
    double currentRms = 10.;
    double lag        = 0.;
    double frequency  = 50.;
    double sampleRate = 10'000.;
    double phaseStep  = 0.; // between phases

    [[nodiscard]] double angle(std::size_t phase, std::size_t n) const { return kTwoPi * frequency * static_cast<double>(n) / sampleRate - phaseStep * static_cast<double>(phase); }
    [[nodiscard]] double voltage(std::size_t phase, std::size_t n) const { return std::numbers::sqrt2 * voltageRms * std::sin(angle(phase, n)); }
    [[nodiscard]] double current(std::size_t phase, std::size_t n) const { return std::numbers::sqrt2 * currentRms * std::sin(angle(phase, n) - lag); }
};

template<typename T>
[[nodiscard]] double valueOf(const T& x) {
    return static_cast<double>(gr::value(x));
}

template<typename T>
[[nodiscard]] std::complex<double> phasorValue(const PhasorOf<T>& x) {
    const auto z = gr::value(x);
    return {static_cast<double>(z.real()), static_cast<double>(z.imag())};
}

template<typename T>
gr::TensorView<T> viewOf(std::vector<T>& data) {
    return gr::TensorView<T>(data.data(), std::array<std::size_t, 1UZ>{data.size()});
}

} // namespace

const auto powerEstimatorTests = [] {
    using namespace boost::ut;
    using gr::testing::operator""_domain_test;

    const auto analyticSine = []<typename T>(auto& /*fixture*/, std::string_view domain, double tolerance) {
        for (const double lag : {0., 0.5, -0.5, std::numbers::pi / 2.}) {
            const Sine                sine{.lag = lag};
            gr::testing::GraphFixture fixture; // one graph per lag
            const auto                results = measure<T>(fixture,
                               waveforms<T>(
                    1UZ, evenWidths(6000UZ, 1000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); }), //
                               {{"sample_rate", 10'000.f}, {"gr:compute_domain", domain == "host" ? std::string(domain) : std::string(domain) + "!"}});
            expect(results.ran) << domain;
            expect(fatal(eq(results.activePower.size(), 3UZ))) << "three 10-period windows of 2000 samples on" << domain;
            const double apparent = 230. * 10.;
            for (std::size_t window = 0UZ; window < 3UZ; ++window) {
                expect(approx(valueOf(results.rmsVoltage[window][0]), 230., 230. * tolerance)) << domain << lag;
                expect(approx(valueOf(results.rmsCurrent[window][0]), 10., 10. * tolerance)) << domain << lag;
                expect(approx(valueOf(results.activePower[window][0]), apparent * std::cos(lag), apparent * tolerance)) << domain << lag;
                expect(approx(valueOf(results.reactivePower[window][0]), apparent * std::sin(lag), apparent * tolerance)) << domain << lag << ": Q₁ > 0 when the current lags";
                expect(approx(valueOf(results.apparentPower[window][0]), apparent, apparent * tolerance)) << domain << lag;
                expect(approx(valueOf(results.powerFactor[window][0]), std::cos(lag), tolerance)) << domain << lag;
            }
        }
    };

    "a sine pair over whole periods gives the analytic RMS values, powers and power factor, in double, on every served domain"_domain_test = [analyticSine](auto& fixture, std::string_view domain) { analyticSine.template operator()<double>(fixture, domain, 1e-9); } | gr::testing::overGraphs(gr::testing::kF64Domains);
    "a sine pair over whole periods gives the analytic RMS values, powers and power factor, in float, on every served domain"_domain_test  = [analyticSine](auto& fixture, std::string_view domain) { analyticSine.template operator()<float>(fixture, domain, 1e-5); } | gr::testing::overGraphs(gr::testing::kF64Domains);

    "the phasors carry the fundamental's RMS amplitude and the 120° between three phases"_test = [] {
        const Sine sine{.lag = 0.3, .phaseStep = kTwoPi / 3.};
        const auto results = measure<double>(waveforms<double>(3UZ, evenWidths(2000UZ, 2000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); }), {{"sample_rate", 10'000.f}});
        expect(fatal(eq(results.voltagePhasor.size(), 1UZ)));
        const std::vector<std::complex<double>>& u1 = results.voltagePhasor[0];
        const std::vector<std::complex<double>>& i1 = results.currentPhasor[0];
        for (std::size_t phase = 0UZ; phase < 3UZ; ++phase) {
            expect(approx(std::abs(u1[phase]), 230., 1e-9));
            expect(approx(std::abs(i1[phase]), 10., 1e-10));
            expect(approx(std::arg(u1[phase] * std::conj(i1[phase])), 0.3, 1e-12)) << "the lag of phase" << phase;
        }
        expect(approx(std::arg(u1[1] / u1[0]), -kTwoPi / 3., 1e-12)) << "phase b lags a by 120°";
        expect(approx(std::arg(u1[2] / u1[0]), kTwoPi / 3., 1e-12));
    };

    "with ac_coupling an offset is removed; without it the DC share counts, as a magnet's R·I²"_test = [] {
        const Sine sine;
        const auto offsetSine = [&](bool acCoupling) { return measure<double>(waveforms<double>(1UZ, evenWidths(2000UZ, 2000UZ), [&](auto k, auto n) { return 100. + sine.voltage(k, n); }, [&](auto k, auto n) { return -5. + sine.current(k, n); }), {{"sample_rate", 10'000.f}, {"ac_coupling", acCoupling}}); };
        const auto coupled    = offsetSine(true);
        expect(fatal(eq(coupled.activePower.size(), 1UZ)));
        expect(approx(coupled.rmsVoltage[0][0], 230., 1e-9));
        expect(approx(coupled.rmsCurrent[0][0], 10., 1e-10));
        expect(approx(coupled.activePower[0][0], 2300., 1e-8));

        const auto direct = offsetSine(false);
        expect(fatal(eq(direct.activePower.size(), 1UZ)));
        expect(approx(direct.rmsVoltage[0][0], std::hypot(230., 100.), 1e-9));
        expect(approx(direct.rmsCurrent[0][0], std::hypot(10., 5.), 1e-10));
        expect(approx(direct.activePower[0][0], 2300. - 100. * 5., 1e-8));

        constexpr double kVoltage = 100.;
        constexpr double kCurrent = 20.;
        const auto       magnet   = measure<double>(waveforms<double>(1UZ, evenWidths(2000UZ, 2000UZ), [&](auto, auto) { return kVoltage; }, [&](auto, auto) { return kCurrent; }), {{"sample_rate", 10'000.f}, {"ac_coupling", false}});
        expect(fatal(eq(magnet.activePower.size(), 1UZ)));
        constexpr double kResistance = kVoltage / kCurrent;
        expect(approx(magnet.activePower[0][0], kResistance * kCurrent * kCurrent, 1e-9)) << "P = R·I² on the flat top";
        expect(approx(magnet.reactivePower[0][0], 0., 1e-9)) << "no fundamental";
        expect(approx(magnet.powerFactor[0][0], 1., 1e-12));
    };

    "a third harmonic in the current enters S and the non-active power, not Q₁"_test = [] {
        const Sine sine{.lag = 0.3};
        const auto results = measure<double>(waveforms<double>(
                                                 1UZ, evenWidths(2000UZ, 2000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, //
                                                 [&](auto k, auto n) { return sine.current(k, n) + std::numbers::sqrt2 * 3. * std::sin(3. * sine.angle(k, n)); }),
            {{"sample_rate", 10'000.f}});
        expect(fatal(eq(results.activePower.size(), 1UZ)));
        const double apparent = 230. * std::hypot(10., 3.);
        const double active   = 2300. * std::cos(0.3);
        expect(approx(results.activePower[0][0], active, 1e-8)) << "a harmonic the voltage lacks carries no active power";
        expect(approx(results.reactivePower[0][0], 2300. * std::sin(0.3), 1e-8)) << "Q₁ is the fundamental's";
        expect(approx(results.apparentPower[0][0], apparent, 1e-8));
        expect(approx(results.powerFactor[0][0], active / apparent, 1e-12));
        expect(approx(std::sqrt(apparent * apparent - active * active), std::hypot(2300. * std::sin(0.3), 230. * 3.), 1e-6)) << "the non-active power holds Q₁ and the distortion power U·I₃";
    };

    "float samples at 500 kS/s give the analytic power, where low-pass filtering once read 0 W"_test = [] {
        const Sine sine{.lag = 0.1, .sampleRate = 500'000.};
        const auto results = measure<float>(waveforms<float>(1UZ, evenWidths(200'000UZ, 50'000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); }), {{"sample_rate", 500'000.f}});
        expect(fatal(eq(results.activePower.size(), 2UZ))) << "windows of 100000 samples";
        for (const auto& window : results.activePower) {
            expect(approx(static_cast<double>(window[0]), 2300. * std::cos(0.1), 2300. * 1e-5));
        }
    };

    "any split of the samples into tensors gives the same results"_test = [] {
        const Sine sine{.lag = 0.4, .phaseStep = kTwoPi / 3.};
        const auto run   = [&](std::vector<std::size_t> widths) { return measure<double>(waveforms<double>(3UZ, widths, [&](auto k, auto n) { return 3. + sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); }), {{"sample_rate", 10'000.f}}); };
        const auto whole = run({6000UZ});
        const auto split = run({1UZ, 7UZ, 1992UZ, 1UZ, 2999UZ, 1000UZ});
        expect(fatal(eq(whole.activePower.size(), 3UZ) && eq(split.activePower.size(), 3UZ)));
        for (std::size_t window = 0UZ; window < 3UZ; ++window) {
            for (std::size_t phase = 0UZ; phase < 3UZ; ++phase) {
                expect(eq(split.activePower[window][phase], whole.activePower[window][phase])) << "the sums run in one order";
                expect(eq(split.rmsVoltage[window][phase], whole.rmsVoltage[window][phase]));
                expect(approx(split.reactivePower[window][phase], whole.reactivePower[window][phase], 1e-9)) << "the rotation restarts at each part";
            }
        }
    };

    "a fundamental off nominal stays within the leakage bound UI/(ωT) of a window of length T"_test = [] {
        const Sine sine{.lag = 0.2, .frequency = 49.5};
        const auto results = measure<double>(waveforms<double>(1UZ, evenWidths(20'000UZ, 2000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); }), {{"sample_rate", 10'000.f}, {"fundamental_frequency", 50.f}});
        expect(fatal(eq(results.activePower.size(), 10UZ)));
        const double bound = 2300. / (kTwoPi * 49.5 * 0.2);
        for (const auto& window : results.activePower) {
            expect(le(std::abs(window[0] - 2300. * std::cos(0.2)), bound));
        }
    };

    "off nominal, Q₁ reads low and a balanced system shows unbalance by the window's Dirichlet kernel at the offset and at its mirror frequency"_test = [] {
        constexpr double kSampleRate = 10'000.;
        constexpr double kWindow     = 2000.;
        const auto       dirichlet   = [&](double frequency) {
            const double x = kTwoPi * frequency / kSampleRate;
            return std::abs(std::sin(kWindow * x / 2.) / (kWindow * std::sin(x / 2.)));
        };
        for (const double frequency : {50.1, 49.5}) {
            const Sine                sine{.lag = 0.2, .frequency = frequency, .phaseStep = kTwoPi / 3.};
            const double              near   = dirichlet(frequency - 50.);
            const double              mirror = dirichlet(frequency + 50.);
            gr::testing::GraphFixture fixture;
            auto&                     voltage = fixture.emplace<gr::testing::TensorSource<double>>();
            auto&                     current = fixture.emplace<gr::testing::TensorSource<double>>();
            auto                      input   = waveforms<double>(3UZ, evenWidths(2000UZ, 2000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); });
            voltage._frames                   = std::move(input.first);
            current._frames                   = std::move(input.second);
            auto& meter                       = fixture.emplace<PowerMetrics<double>>({{"sample_rate", 10'000.f}});
            auto& unbalance                   = fixture.emplace<SystemUnbalance<double>>();
            auto& q                           = fixture.emplace<gr::testing::TensorCollector<double>>();
            using Sink                        = gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
            auto& voltageUnbalance            = fixture.emplace<Sink>();
            auto& currentUnbalance            = fixture.emplace<Sink>();
            auto& totalPower                  = fixture.emplace<Sink>();
            expect(fixture.connect<"out", "voltage">(voltage, meter).has_value());
            expect(fixture.connect<"out", "current">(current, meter).has_value());
            expect(fixture.connect<"reactivePower", "in">(meter, q).has_value());
            expect(fixture.connect<"voltagePhasor", "voltagePhasor">(meter, unbalance).has_value());
            expect(fixture.connect<"currentPhasor", "currentPhasor">(meter, unbalance).has_value());
            expect(fixture.connect<"activePower", "activePower">(meter, unbalance).has_value());
            expect(fixture.connect<"voltageUnbalance", "in">(unbalance, voltageUnbalance).has_value());
            expect(fixture.connect<"currentUnbalance", "in">(unbalance, currentUnbalance).has_value());
            expect(fixture.connect<"totalActivePower", "in">(unbalance, totalPower).has_value());
            expect(fixture.run().has_value());
            expect(fatal(eq(q._elements.size(), 1UZ) && eq(voltageUnbalance._samples.size(), 1UZ)));
            expect(approx(q._elements[0][0], 2300. * std::sin(0.2) * (near * near - mirror * mirror), 1e-6 * 2300.)) << frequency << "Hz: Q₁ is the image-free product less the mirror's";
            expect(approx(static_cast<double>(voltageUnbalance._samples[0]), 100. * mirror / near, 1e-6)) << frequency << "Hz: the mirror of the positive sequence reads as negative sequence";
        }
    };

    "a tag on both inputs goes once onto the result of the window holding its tensor's first sample, dated at the window's first sample, and the results carry the window rate"_test = [] {
        constexpr std::uint64_t kTriggerNs = 1'700'000'000'000'000'000ULL;
        const Sine              sine;
        const auto              results = measure<double>(waveforms<double>(
                                                 1UZ, evenWidths(6000UZ, 500UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); }),
                         {{"sample_rate", 10'000.f}}, //
                         {{5UZ, gr::property_map{{"marker", std::string("second window")}, {std::string(gr::tag::kTriggerTime.key()), kTriggerNs}, {std::string(gr::tag::kAxisStep.key()), gr::Tensor<double>(gr::data_from, {1e-4})}}}});
        expect(fatal(eq(results.activePower.size(), 3UZ)));
        const auto tagAt = [&](std::size_t index, std::string_view key) { return std::ranges::count_if(results.tags, [&](const auto& entry) { return entry.first == index && entry.second.contains(key); }); };
        expect(eq(tagAt(1UZ, "marker"), 1)) << "samples 2500 to 2999 lie in window 1; both inputs carry the tag, it goes out once";
        expect(eq(tagAt(0UZ, "marker") + tagAt(2UZ, "marker"), 0));
        const auto marked = std::ranges::find_if(results.tags, [](const auto& entry) { return entry.second.contains("marker"); });
        expect(fatal(marked != results.tags.end()));
        expect(eq(marked->second.template value_or<std::uint64_t>(gr::tag::kTriggerTime.key(), 0ULL), kTriggerNs - 50'000'000ULL)) << "window 1 starts 500 samples, 50 ms, before the tagged tensor";
        expect(!marked->second.contains(gr::tag::kAxisStep.key())) << "the input's axes are not the result's";
        const auto rate = std::ranges::find_if(results.tags, [](const auto& entry) { return entry.second.contains(gr::tag::kSampleRate.key()); });
        expect(fatal(rate != results.tags.end()));
        expect(eq(rate->first, 0UZ));
        expect(approx(rate->second.template value_or<float>(gr::tag::kSampleRate.key(), 0.f), 5.f, 1e-6f)) << "10 kS/s over 2000 samples";
    };

    "only the connected outputs need a reader"_test = [] {
        const Sine                sine;
        auto                      input = waveforms<double>(1UZ, evenWidths(4000UZ, 1000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); });
        gr::testing::GraphFixture fixture;
        auto&                     voltage = fixture.emplace<gr::testing::TensorSource<double>>();
        auto&                     current = fixture.emplace<gr::testing::TensorSource<double>>();
        voltage._frames                   = std::move(input.first);
        current._frames                   = std::move(input.second);
        auto& meter                       = fixture.emplace<PowerMetrics<double>>({{"sample_rate", 10'000.f}});
        auto& p                           = fixture.emplace<gr::testing::TensorCollector<double>>();
        expect(fixture.connect<"out", "voltage">(voltage, meter).has_value());
        expect(fixture.connect<"out", "current">(current, meter).has_value());
        expect(fixture.connect<"activePower", "in">(meter, p).has_value());
        expect(fixture.run().has_value());
        expect(eq(p._elements.size(), 2UZ));
    };

    "uncertain samples give each result the first-order uncertainty a Monte Carlo run of the same noise shows"_test = [] {
        constexpr double      kSigmaU  = 2.;
        constexpr double      kSigmaI  = 0.1;
        constexpr std::size_t kWindows = 400UZ;
        const Sine            sine{.lag = 0.3};
        const auto            propagated = measure<gr::UncertainValue<double>>(waveforms<gr::UncertainValue<double>>(1UZ, evenWidths(2000UZ, 2000UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); }, kSigmaU, kSigmaI), {{"sample_rate", 10'000.f}});
        expect(fatal(eq(propagated.activePower.size(), 1UZ)));

        std::mt19937                     rng(42);
        std::normal_distribution<double> noiseU(0., kSigmaU);
        std::normal_distribution<double> noiseI(0., kSigmaI);
        std::vector<double>              noiseOfU(kWindows * 2000UZ);
        std::vector<double>              noiseOfI(kWindows * 2000UZ);
        std::ranges::generate(noiseOfU, [&] { return noiseU(rng); });
        std::ranges::generate(noiseOfI, [&] { return noiseI(rng); });
        const auto noisy = measure<double>(waveforms<double>(1UZ, evenWidths(kWindows * 2000UZ, 2000UZ), [&](auto k, auto n) { return sine.voltage(k, n) + noiseOfU[n]; }, [&](auto k, auto n) { return sine.current(k, n) + noiseOfI[n]; }), {{"sample_rate", 10'000.f}});
        expect(fatal(eq(noisy.activePower.size(), kWindows)));
        const auto spread = [](const std::vector<std::vector<double>>& series) {
            double mean = 0.;
            for (const auto& window : series) {
                mean += window[0] / static_cast<double>(series.size());
            }
            double variance = 0.;
            for (const auto& window : series) {
                variance += (window[0] - mean) * (window[0] - mean) / static_cast<double>(series.size() - 1UZ);
            }
            return std::sqrt(variance);
        };
        // 400 windows estimate a standard deviation to about 3.5 %; 15 % leaves room for the first-order approximation
        expect(approx(gr::uncertainty(propagated.rmsVoltage[0][0]), spread(noisy.rmsVoltage), 0.15 * spread(noisy.rmsVoltage)));
        expect(approx(gr::uncertainty(propagated.activePower[0][0]), spread(noisy.activePower), 0.15 * spread(noisy.activePower)));
        expect(approx(gr::uncertainty(propagated.reactivePower[0][0]), spread(noisy.reactivePower), 0.15 * spread(noisy.reactivePower)));
        expect(approx(gr::uncertainty(propagated.apparentPower[0][0]), spread(noisy.apparentPower), 0.15 * spread(noisy.apparentPower)));
        expect(approx(gr::uncertainty(propagated.powerFactor[0][0]), spread(noisy.powerFactor), 0.15 * spread(noisy.powerFactor))) << "P and S share their samples: correlated";
        expect(approx(gr::value(propagated.activePower[0][0]), 2300. * std::cos(0.3), 1e-8)) << "the values are those of the exact samples";
    };

    "addSamples and resultsOf give a sine's analytic results and first-order uncertainties, summed in one part or two"_test = [] {
        using TUncertain                = gr::UncertainValue<double>;
        constexpr std::size_t   kN      = 2000UZ;
        constexpr double        kSigmaU = 2.;
        constexpr double        kSigmaI = 0.1;
        constexpr double        kLag    = 0.3;
        const Sine              sine{.lag = kLag};
        std::vector<TUncertain> u(kN);
        std::vector<TUncertain> i(kN);
        for (std::size_t n = 0UZ; n < kN; ++n) {
            u[n] = TUncertain{sine.voltage(0UZ, n), kSigmaU};
            i[n] = TUncertain{sine.current(0UZ, n), kSigmaI};
        }
        constexpr double          kStep  = kTwoPi * 50. / 10'000.;
        constexpr std::size_t     kSplit = 700UZ;
        gr::electrical::PhaseSums whole;
        gr::electrical::PhaseSums parts;
        gr::electrical::addSamples(whole, u.data(), i.data(), kN, 0., kStep);
        gr::electrical::addSamples(parts, u.data(), i.data(), kSplit, 0., kStep);
        gr::electrical::addSamples(parts, u.data() + kSplit, i.data() + kSplit, kN - kSplit, kStep * static_cast<double>(kSplit), kStep);
        expect(approx(parts.products, whole.products, 1e-9));
        expect(approx(std::abs(parts.voltageFundamental - whole.voltageFundamental), 0., 1e-8)) << "the second part's rotation starts where the first ended";

        const auto   result = gr::electrical::resultsOf<TUncertain>(whole, static_cast<double>(kN), true);
        const double rootN  = std::sqrt(static_cast<double>(kN));
        expect(approx(result.rmsVoltage.value, 230., 1e-9));
        expect(approx(result.activePower.value, 2300. * std::cos(kLag), 1e-8));
        expect(approx(result.reactivePower.value, 2300. * std::sin(kLag), 1e-8));
        expect(approx(result.powerFactor.value, std::cos(kLag), 1e-12));
        expect(approx(std::arg(result.voltagePhasor.value * std::conj(result.currentPhasor.value)), kLag, 1e-12));
        const double powerSigma = std::hypot(kSigmaU * 10., kSigmaI * 230.) / rootN;
        expect(approx(result.rmsVoltage.uncertainty, kSigmaU / rootN, 1e-12)) << "σ_u/√N";
        expect(approx(result.activePower.uncertainty, powerSigma, 1e-9)) << "√(σ_u² I² + σ_i² U²)/√N";
        expect(approx(result.apparentPower.uncertainty, powerSigma, 1e-9));
        expect(approx(result.reactivePower.uncertainty, powerSigma, 1e-9)) << "|U₁| = U, |I₁| = I for a sine";
        expect(approx(result.powerFactor.uncertainty, std::sin(kLag) * std::hypot(kSigmaU / 230., kSigmaI / 10.) / rootN, 1e-12)) << "√(1 − PF²)·√(σ_u²/U² + σ_i²/I²)/√N";
        expect(approx(result.voltagePhasor.uncertainty.real(), kSigmaU / rootN, 1e-12));

        const auto silent = gr::electrical::resultsOf<double>(gr::electrical::PhaseSums{}, static_cast<double>(kN), true);
        expect(eq(silent.activePower, 0.) && eq(silent.apparentPower, 0.));
        expect(std::isnan(silent.powerFactor)) << "P/S is undefined without voltage or current";
    };

    "a restart discards the open window, the phase count and the tags of the previous run, and announces the window rate once"_test = [] {
        PowerMetrics<double> meter;
        meter.settings().init();
        std::ignore = meter.settings().applyStagedParameters();
        expect(gr::testing::applySettings(meter, {{"sample_rate", 10'000.f}, {"window_periods", gr::Size_t{1}}}).empty());
        const auto rateTags = [&] { return std::ranges::count_if(meter._windowTags, [](const gr::property_map& pending) { return pending.contains(gr::tag::kSampleRate.key()); }); };
        expect(eq(rateTags(), 1)) << "a later window rate replaces the pending one";
        meter._sums.resize(3UZ);
        meter._summedSamples  = 17UZ;
        meter._summedOfTensor = 5UZ;
        meter._windowTags.push_back(gr::property_map{{"marker", std::string("previous run")}});
        expect(meter.start().has_value());
        expect(meter._sums.empty()) << "the next run may have another number of phases";
        expect(eq(meter._summedSamples, 0UZ) && eq(meter._summedOfTensor, 0UZ));
        expect(fatal(eq(meter._windowTags.size(), 1UZ)));
        expect(approx(meter._windowTags[0].value_or<float>(gr::tag::kSampleRate.key(), 0.f), 50.f, 1e-4f)) << "one period at 50 Hz";
    };

    "a sample rate and a fundamental changed in proportion keep the window of 200 samples and announce its new rate"_test = [] {
        PowerMetrics<double> meter;
        meter.settings().init();
        std::ignore = meter.settings().applyStagedParameters();
        expect(gr::testing::applySettings(meter, {{"sample_rate", 1'000.f}, {"fundamental_frequency", 50.f}, {"window_periods", gr::Size_t{10}}}).empty());
        expect(gr::testing::applySettings(meter, {{"sample_rate", 2'000.f}, {"fundamental_frequency", 100.f}}).empty());
        expect(eq(meter._windowSamples, 200UZ));
        expect(fatal(eq(meter._windowTags.size(), 1UZ)));
        expect(approx(meter._windowTags[0].value_or<float>(gr::tag::kSampleRate.key(), 0.f), 10.f, 1e-4f)) << "2 kS/s over 200 samples, no longer 5 Hz";
    };

    "the sample rate may arrive by tag only, through StreamsToTensor from scalar streams, as in a flow graph"_test = [] {
        const Sine          sine{.lag = 0.3};
        std::vector<double> voltagePeriod(200UZ);
        std::vector<double> currentPeriod(200UZ);
        for (std::size_t n = 0UZ; n < 200UZ; ++n) {
            voltagePeriod[n] = sine.voltage(0UZ, n);
            currentPeriod[n] = sine.current(0UZ, n);
        }
        gr::testing::GraphFixture fixture;
        const auto                streamOf = [&](const std::vector<double>& samplesOfPeriod) -> auto& {
            auto& source   = fixture.emplace<gr::testing::TagSource<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{6000U}}, {"values", samplesOfPeriod}, {"mark_tag", false}});
            source._tags   = {{0UZ, {{std::string(gr::tag::kSampleRate.key()), 10'000.f}}}};
            auto& toTensor = fixture.emplace<gr::basic::StreamsToTensor<double, 1UZ>>({{"size", gr::Size_t{500U}}});
            expect(fixture.graph.connect(source, "out", toTensor, "in#0").has_value());
            return toTensor;
        };
        auto& voltage = streamOf(voltagePeriod);
        auto& current = streamOf(currentPeriod);
        auto& meter   = fixture.emplace<PowerMetrics<double>>();
        auto& p       = fixture.emplace<gr::testing::TensorCollector<double>>();
        expect(fixture.connect<"out", "voltage">(voltage, meter).has_value());
        expect(fixture.connect<"out", "current">(current, meter).has_value());
        expect(fixture.connect<"activePower", "in">(meter, p).has_value());
        expect(fixture.run().has_value());
        expect(fatal(eq(p._elements.size(), 3UZ))) << "windows of 2000 samples at the tagged 10 kS/s, not the default rate's 200";
        for (const auto& window : p._elements) {
            expect(approx(window[0], 2300. * std::cos(0.3), 1e-8));
        }
    };

    "a meter on its default rate, or whose first rate is refused, measures windows of 200 samples at 1 kS/s and ends"_test = [] {
        for (const gr::property_map& settings : {gr::property_map{}, gr::property_map{{"sample_rate", 100.f}}}) {
            const Sine                sine{.lag = 0.3, .sampleRate = 1000.};
            auto                      input = waveforms<double>(1UZ, evenWidths(600UZ, 100UZ), [&](auto k, auto n) { return sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); });
            gr::testing::GraphFixture fixture;
            auto&                     voltage = fixture.emplace<gr::testing::TensorSource<double>>();
            auto&                     current = fixture.emplace<gr::testing::TensorSource<double>>();
            voltage._frames                   = std::move(input.first);
            current._frames                   = std::move(input.second);
            auto& meter                       = fixture.emplace<PowerMetrics<double>>(settings);
            auto& p                           = fixture.emplace<gr::testing::TensorCollector<double>>();
            expect(fixture.connect<"out", "voltage">(voltage, meter).has_value());
            expect(fixture.connect<"out", "current">(current, meter).has_value());
            expect(fixture.connect<"activePower", "in">(meter, p).has_value());
            expect(fixture.run().has_value());
            expect(fatal(eq(p._elements.size(), 3UZ))) << settings.size() << "settings: 10 periods of 20 samples";
            for (const auto& window : p._elements) {
                expect(approx(window[0], 2300. * std::cos(0.3), 1e-8));
            }
        }
    };

    "a sample rate at or below twice the fundamental is refused and the window kept"_test = [] {
        PowerMetrics<double> meter;
        gr::MsgPortIn        errors;
        expect(meter.msgOut.connect(errors).has_value());
        meter.settings().init();
        std::ignore = meter.settings().applyStagedParameters();
        expect(gr::testing::applySettings(meter, {{"sample_rate", 10'000.f}}).empty());
        expect(eq(meter._windowSamples, 2000UZ));
        std::ignore = gr::testing::applySettings(meter, {{"sample_rate", 100.f}});
        expect(eq(meter._windowSamples, 2000UZ));
        expect(eq(static_cast<float>(meter.sample_rate), 10'000.f));
        expect(eq(errors.streamReader().available(), 1UZ));
    };

    "balanced phasors have no unbalance, and the active powers sum"_test = [] {
        SystemUnbalance<double>           unbalance;
        const std::complex<double>        a = std::polar(1., kTwoPi / 3.);
        std::vector<std::complex<double>> voltages{230., 230. * a * a, 230. * a};
        std::vector<std::complex<double>> currents{10., 10. * a * a, 10. * a};
        std::vector<double>               powers{2300., 2000., 1700.};
        const auto [total, voltageUnbalance, currentUnbalance] = unbalance.processOne(viewOf(voltages), viewOf(currents), viewOf(powers));
        expect(approx(total, 6000., 1e-9));
        expect(approx(voltageUnbalance, 0., 1e-12));
        expect(approx(currentUnbalance, 0., 1e-12));
    };

    "unbalance is the negative over the positive sequence, also for equal magnitudes at a wrong angle"_test = [] {
        struct Row {
            double      magnitudeB;
            double      angleErrorB;
            double      expectedPercent;
            std::string scenario;
        };
        constexpr double kDelta   = 0.1;
        const double     kEpsilon = 10. * std::numbers::pi / 180.;
        for (const Row& row : {Row{1. + kDelta, 0., 100. * kDelta / (3. + kDelta), "phase b 10 % high: δ/(3+δ)"}, //
                 Row{1., kEpsilon, 100. * 2. * std::sin(kEpsilon / 2.) / std::sqrt(5. + 4. * std::cos(kEpsilon)), "phase b 10° early: 2 sin(ε/2)/√(5+4 cos ε)"}}) {
            const std::complex<double>        a = std::polar(1., kTwoPi / 3.);
            std::vector<std::complex<double>> voltages{1., row.magnitudeB * a * a * std::polar(1., row.angleErrorB), a};
            std::vector<double>               powers{0., 0., 0.};
            SystemUnbalance<double>           unbalance;
            const auto [total, voltageUnbalance, currentUnbalance] = unbalance.processOne(viewOf(voltages), viewOf(voltages), viewOf(powers));
            expect(approx(voltageUnbalance, row.expectedPercent, 1e-12)) << row.scenario;
        }
    };

    "a reversed phase sequence reads far above 100 % and no voltage as undefined"_test = [] {
        SystemUnbalance<double>           unbalance;
        const std::complex<double>        a = std::polar(1., kTwoPi / 3.);
        std::vector<std::complex<double>> reversed{230., 230. * a, 230. * a * a};
        std::vector<std::complex<double>> none{0., 0., 0.};
        std::vector<double>               powers{0., 0., 0.};
        const auto [total, voltageUnbalance, currentUnbalance] = unbalance.processOne(viewOf(reversed), viewOf(none), viewOf(powers));
        expect(gt(voltageUnbalance, 1e6)) << "|X₁| is rounding noise";
        expect(std::isnan(currentUnbalance));
    };

    "uncertain phasors give the unbalance an uncertainty"_test = [] {
        using U = gr::UncertainValue<double>;
        SystemUnbalance<U>                                    unbalance;
        const std::complex<double>                            a = std::polar(1., kTwoPi / 3.);
        const std::complex<double>                            sigma(1., 1.);
        std::vector<gr::UncertainValue<std::complex<double>>> voltages{{230., sigma}, {253. * a * a, sigma}, {230. * a, sigma}};
        std::vector<U>                                        powers{U{1., 0.1}, U{1., 0.1}, U{1., 0.1}};
        const auto [total, voltageUnbalance, currentUnbalance] = unbalance.processOne(viewOf(voltages), viewOf(voltages), viewOf(powers));
        expect(approx(gr::value(voltageUnbalance), 100. * 0.1 / 3.1, 1e-9));
        expect(gt(gr::uncertainty(voltageUnbalance), 0.));
        expect(approx(gr::uncertainty(total), std::sqrt(3.) * 0.1, 1e-12));
    };

    "unbalance needs three phases: two stop the graph with an error"_test = [] {
        SystemUnbalance<double> unbalance;
        gr::MsgPortIn           errors;
        expect(unbalance.msgOut.connect(errors).has_value());
        std::vector<std::complex<double>> two{230., -230.};
        std::vector<double>               powers{0., 0.};
        const auto [total, voltageUnbalance, currentUnbalance] = unbalance.processOne(viewOf(two), viewOf(two), viewOf(powers));
        expect(std::isnan(voltageUnbalance));
        expect(eq(errors.streamReader().available(), 1UZ));
    };

    "PowerMetrics feeds SystemUnbalance directly: phase b 10 % high reads δ/(3+δ)"_test = [] {
        Sine                      sine{.phaseStep = kTwoPi / 3.};
        auto                      input = waveforms<double>(3UZ, evenWidths(4000UZ, 1000UZ), [&](auto k, auto n) { return (k == 1UZ ? 1.1 : 1.) * sine.voltage(k, n); }, [&](auto k, auto n) { return sine.current(k, n); });
        gr::testing::GraphFixture fixture;
        auto&                     voltage = fixture.emplace<gr::testing::TensorSource<double>>();
        auto&                     current = fixture.emplace<gr::testing::TensorSource<double>>();
        voltage._frames                   = std::move(input.first);
        current._frames                   = std::move(input.second);
        auto& meter                       = fixture.emplace<PowerMetrics<double>>({{"sample_rate", 10'000.f}});
        auto& unbalance                   = fixture.emplace<SystemUnbalance<double>>();
        using Sink                        = gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
        auto& sink                        = fixture.emplace<Sink>({{"log_samples", true}});
        auto& total                       = fixture.emplace<Sink>();
        auto& currents                    = fixture.emplace<Sink>();
        expect(fixture.connect<"out", "voltage">(voltage, meter).has_value());
        expect(fixture.connect<"out", "current">(current, meter).has_value());
        expect(fixture.connect<"voltagePhasor", "voltagePhasor">(meter, unbalance).has_value());
        expect(fixture.connect<"currentPhasor", "currentPhasor">(meter, unbalance).has_value());
        expect(fixture.connect<"activePower", "activePower">(meter, unbalance).has_value());
        expect(fixture.connect<"voltageUnbalance", "in">(unbalance, sink).has_value());
        expect(fixture.connect<"totalActivePower", "in">(unbalance, total).has_value());
        expect(fixture.connect<"currentUnbalance", "in">(unbalance, currents).has_value());
        expect(fixture.run().has_value());
        expect(fatal(eq(sink._samples.size(), 2UZ)));
        expect(approx(sink._samples[0], 100. * 0.1 / 3.1, 1e-9));
    };
};

int main() {
    using boost::ut::operator""_test;
    "PowerEstimators"_test = powerEstimatorTests;
    return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0;
}
