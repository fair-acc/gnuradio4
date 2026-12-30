#ifndef POWERESTIMATORS_HPP
#define POWERESTIMATORS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <format>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <tuple>
#include <vector>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/device/ParallelFor.hpp>
#include <gnuradio-4.0/meta/DeviceAnnotations.hpp>
#include <gnuradio-4.0/meta/UncertainValue.hpp>

namespace gr::electrical {

/** one phase's sums over the part of a measurement window summed so far; `fundamental` is Σ x·e^{-jωn}, n counted from the window's first sample, `variance` Σ of the samples' squared uncertainties */
struct PhaseSums {
    double               voltage = 0., current = 0., voltageSquares = 0., currentSquares = 0., products = 0.;
    double               voltageVariance = 0., currentVariance = 0.;
    std::complex<double> voltageFundamental{}, currentFundamental{};
};

template<typename T>
using PhasorOf = std::conditional_t<UncertainValueLike<T>, UncertainValue<std::complex<meta::fundamental_base_value_type_t<T>>>, std::complex<meta::fundamental_base_value_type_t<T>>>;

/** adds `count` samples of one phase, the first `firstAngle` and each next `step` further into the fundamental's period [rad] */
template<typename T>
GR_DEVICE_FN void addSamples(PhaseSums& sums, const T* voltage, const T* current, std::size_t count, double firstAngle, double step) noexcept {
    const std::complex<double> stepRotation(std::cos(step), -std::sin(step));
    std::complex<double>       rotation(std::cos(firstAngle), -std::sin(firstAngle));
    for (std::size_t n = 0UZ; n < count; ++n) {
        const double u = static_cast<double>(gr::value(voltage[n]));
        const double i = static_cast<double>(gr::value(current[n]));
        sums.voltage += u;
        sums.current += i;
        sums.voltageSquares += u * u;
        sums.currentSquares += i * i;
        sums.products += u * i;
        sums.voltageFundamental += u * rotation;
        sums.currentFundamental += i * rotation;
        if constexpr (UncertainValueLike<T>) {
            const double sigmaU = static_cast<double>(gr::uncertainty(voltage[n]));
            const double sigmaI = static_cast<double>(gr::uncertainty(current[n]));
            sums.voltageVariance += sigmaU * sigmaU;
            sums.currentVariance += sigmaI * sigmaI;
        }
        rotation *= stepRotation;
    }
}

template<typename T>
struct PhaseResults {
    T           rmsVoltage, rmsCurrent, activePower, reactivePower, apparentPower, powerFactor;
    PhasorOf<T> voltagePhasor, currentPhasor;
};

/**
 * one phase's results from the sums of a window of `windowLength` samples; `acCoupling` removes the window's means first.
 * an uncertainty constant over the window propagates exactly to first order, σ_u, σ_i per sample:
 * σ(U_rms) = σ_u/√N, σ(P) = σ(S) = √((σ_u² I² + σ_i² U²)/N), σ(PF) = √((1 − PF²)(σ_u²/U² + σ_i²/I²)/N), σ(Q₁) = √((σ_u² |I₁|² + σ_i² |U₁|²)/N), σ of a phasor's real and imaginary part σ/√N
 */
template<typename T>
GR_DEVICE_FN PhaseResults<T> resultsOf(const PhaseSums& sums, double windowLength, bool acCoupling) noexcept {
    using TValue                                = meta::fundamental_base_value_type_t<T>;
    const double               dcShare          = acCoupling ? 1. : 0.;
    const double               meanU            = sums.voltage / windowLength;
    const double               meanI            = sums.current / windowLength;
    const double               squareU          = std::max(0., sums.voltageSquares / windowLength - dcShare * meanU * meanU);
    const double               squareI          = std::max(0., sums.currentSquares / windowLength - dcShare * meanI * meanI);
    const double               power            = sums.products / windowLength - dcShare * meanU * meanI;
    const double               rmsU             = std::sqrt(squareU);
    const double               rmsI             = std::sqrt(squareI);
    const double               factor           = power / (rmsU * rmsI);
    const std::complex<double> phasorU          = std::numbers::sqrt2 / windowLength * sums.voltageFundamental;
    const std::complex<double> phasorI          = std::numbers::sqrt2 / windowLength * sums.currentFundamental;
    const double               varianceU        = sums.voltageVariance / (windowLength * windowLength); // σ_u²/N
    const double               varianceI        = sums.currentVariance / (windowLength * windowLength);
    const double               powerUncertainty = std::sqrt(varianceU * squareI + varianceI * squareU);
    const auto                 withUncertainty  = [](double value, double uncertainty) {
        if constexpr (UncertainValueLike<T>) {
            return T{static_cast<TValue>(value), static_cast<TValue>(uncertainty)};
        } else {
            return static_cast<T>(value);
        }
    };
    const auto phasorWithUncertainty = [](std::complex<double> value, double uncertainty) {
        const std::complex<TValue> narrowed(static_cast<TValue>(value.real()), static_cast<TValue>(value.imag()));
        if constexpr (UncertainValueLike<T>) {
            return PhasorOf<T>{narrowed, std::complex<TValue>(static_cast<TValue>(uncertainty), static_cast<TValue>(uncertainty))};
        } else {
            return narrowed;
        }
    };
    return PhaseResults<T>{
        .rmsVoltage    = withUncertainty(rmsU, std::sqrt(varianceU)),
        .rmsCurrent    = withUncertainty(rmsI, std::sqrt(varianceI)),
        .activePower   = withUncertainty(power, powerUncertainty),
        .reactivePower = withUncertainty(phasorU.imag() * phasorI.real() - phasorU.real() * phasorI.imag(), std::sqrt(varianceU * std::norm(phasorI) + varianceI * std::norm(phasorU))),
        .apparentPower = withUncertainty(rmsU * rmsI, powerUncertainty),
        .powerFactor   = withUncertainty(factor, std::sqrt(std::max(0., 1. - factor * factor) * (varianceU / squareU + varianceI / squareI))),
        .voltagePhasor = phasorWithUncertainty(phasorU, std::sqrt(varianceU)),
        .currentPhasor = phasorWithUncertainty(phasorI, std::sqrt(varianceI)),
    };
}

GR_REGISTER_BLOCK(gr::electrical::PowerMetrics, [T], [ float, double, gr::UncertainValue<float>, gr::UncertainValue<double> ])

template<typename T>
requires std::floating_point<meta::fundamental_base_value_type_t<T>>
struct PowerMetrics : Block<PowerMetrics<T>, NoTagPropagation, Reshaping> {
    using Description = Doc<R""(@brief measures per-phase RMS voltage and current, active, reactive and apparent power, power factor and fundamental phasors, one result per window of whole periods.

The inputs carry tensors of shape [K phases, N samples], N varying from tensor to tensor; each closed window gives one tensor of shape [K] on every output, at `sample_rate` / window samples.

- **window**: `window_periods` periods of `fundamental_frequency`, rounded to whole samples, contiguous and not overlapping, as the IEC 61000-4-30 measurement interval (10 periods at 50 Hz, 12 at 60 Hz) but at the set frequency, not the measured one: off it, Q₁ reads low and a balanced system shows unbalance, at 10 periods 0.13 % and 0.1 % for 0.1 Hz off, 3.2 % and 0.5 % for 0.5 Hz;
- **`ac_coupling`**: removes each window's mean from voltage and current, e.g. an ADC offset; without it a DC share counts, as a magnet's R·I²;
- **active power** P is the mean of u·i, **apparent power** S = U_rms·I_rms, **power factor** P/S, NaN where S is 0; **reactive power** Q₁ = Im(U₁·I₁\*) of the fundamental phasors, positive when the current lags (IEEE Std 1459); the non-active power is √(S² − P²);
- **phasors** U₁, I₁: the fundamental's RMS amplitude and phase, relative to the window's first sample, so phases compare within one window;
- an uncertain sample's uncertainty reaches each result to first order, from the window's mean input variance;
- a tag goes onto the result of the window holding its tensor's first sample, once if both inputs carry it, its `gr:trigger_time` moved to the window's first sample; a setting that changes the window, or a restart, discards the open one.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kPowerMetrics>;

    using TPhasor = PhasorOf<T>;

    TensorPortIn<T>                  voltage;
    TensorPortIn<T>                  current;
    TensorPortOut<T, Optional>       rmsVoltage;
    TensorPortOut<T, Optional>       rmsCurrent;
    TensorPortOut<T, Optional>       activePower;
    TensorPortOut<T, Optional>       reactivePower;
    TensorPortOut<T, Optional>       apparentPower;
    TensorPortOut<T, Optional>       powerFactor;
    TensorPortOut<TPhasor, Optional> voltagePhasor;
    TensorPortOut<TPhasor, Optional> currentPhasor;

    gr::SampleRate                                                                                                                                                                                      sample_rate{1000.f};
    Annotated<float, "fundamental frequency", Unit<"Hz">, Doc<"nominal frequency of the fundamental">, Limits<0.f, std::numeric_limits<float>::max(), [](float frequency) { return 0.f < frequency; }>> fundamental_frequency = 50.f;
    Annotated<gr::Size_t, "window periods", Doc<"whole periods of the fundamental per result">, Limits<gr::Size_t{1}, std::numeric_limits<gr::Size_t>::max()>>                                          window_periods        = 10U;
    Annotated<bool, "AC coupling", Doc<"removes each window's mean (DC) from voltage and current">>                                                                                                     ac_coupling           = true;

    GR_MAKE_REFLECTABLE(PowerMetrics, voltage, current, rmsVoltage, rmsCurrent, activePower, reactivePower, apparentPower, powerFactor, voltagePhasor, currentPhasor, sample_rate, fundamental_frequency, window_periods, ac_coupling);

    std::size_t               _windowSamples    = 0UZ;
    double                    _radiansPerSample = 0.;
    std::size_t               _summedSamples    = 0UZ; // of the open window
    std::size_t               _summedOfTensor   = 0UZ; // of the front input tensor, which a full output left unfinished
    std::vector<PhaseSums>    _sums;                   // one per phase; K is set by the first tensor
    std::vector<property_map> _windowTags;             // published with the open window's result

    std::expected<void, gr::Error> start() {
        _summedOfTensor = 0UZ;
        _sums.clear();
        _windowTags.clear();
        _windowSamples = 0UZ;
        return settingsChanged({}, {});
    }

    work::Status processBulk(InputSpanLike auto& voltages, InputSpanLike auto& currents, OutputSpanLike auto&... outputs) { return processBulk(gr::device::hostBackend(), voltages, currents, outputs...); }

    work::Status processBulk(gr::device::DeviceContext& ctx, InputSpanLike auto& voltages, InputSpanLike auto& currents, OutputSpanLike auto&... outputs) {
        static_assert(sizeof...(outputs) == 8UZ);
        const std::size_t capacity = std::min({static_cast<std::size_t>(outputs.size())...});
        const auto        refuse   = [this](std::string_view reason) {
            this->emitErrorMessage("processBulk()", reason);
            this->requestStop();
        };
        std::size_t             consumed = 0UZ;
        std::size_t             emitted  = 0UZ;
        bool                    failed   = false;
        device::DeviceBuffer    scratch{};
        PhaseSums*              sums = nullptr;
        const gr::on_scope_exit release{[&] {
            if (sums != nullptr && !ctx.peekDeviceError()) {
                ctx.deallocate(scratch);
            }
        }};
        for (; consumed < voltages.size() && !failed; ++consumed) {
            const auto& voltageTensor = voltages[consumed];
            const auto& currentTensor = currents[consumed];
            if (voltageTensor.rank() != 2UZ || !std::ranges::equal(voltageTensor.extents(), currentTensor.extents()) || voltageTensor.extent(0UZ) == 0UZ) [[unlikely]] {
                refuse("voltage and current must be tensors of one shape [K phases, N samples], K > 0");
                break;
            }
            const std::size_t nPhases  = voltageTensor.extent(0UZ);
            const std::size_t nSamples = voltageTensor.extent(1UZ);
            if (_sums.empty()) {
                _sums.resize(nPhases);
            } else if (_sums.size() != nPhases) [[unlikely]] {
                refuse(std::format("the number of phases changed from {} to {}", _sums.size(), nPhases));
                break;
            }
            if (sums == nullptr) {
                scratch = ctx.allocateShared<PhaseSums>(nPhases);
                sums    = scratch.template devicePointer<PhaseSums>();
                if (sums == nullptr) [[unlikely]] {
                    refuse("could not allocate the window sums");
                    break;
                }
                std::ranges::copy(_sums, sums);
            }
            if (_summedOfTensor == 0UZ) {
                collectTags(voltages, consumed);
                collectTags(currents, consumed);
            }

            while (_summedOfTensor < nSamples) {
                const std::size_t part   = std::min(nSamples - _summedOfTensor, _windowSamples - _summedSamples);
                const bool        closes = _summedSamples + part == _windowSamples;
                if (closes && emitted == capacity) {
                    break;
                }
                const T* const voltageData = voltageTensor.data() + _summedOfTensor;
                const T* const currentData = currentTensor.data() + _summedOfTensor;
                const double   firstAngle  = _radiansPerSample * static_cast<double>(_summedSamples);
                const double   step        = _radiansPerSample;
                gr::device::parallelFor(ctx, nPhases, [=] GR_DEVICE_LAMBDA(std::size_t phase) { addSamples(sums[phase], voltageData + phase * nSamples, currentData + phase * nSamples, part, firstAngle, step); });
                if (ctx.pollDeviceError()) {
                    failed = true;
                    break;
                }
                _summedOfTensor += part;
                _summedSamples += part;
                if (!closes) {
                    continue;
                }

                const std::array<std::size_t, 1UZ> shape{nPhases};
                auto                               results = std::tuple{gr::emit(*this, outputs, emitted, shape)...};
                if (!std::apply([](const auto&... result) { return (result.has_value() && ...); }, results)) {
                    failed = true;
                    break;
                }
                const auto [rmsU, rmsI, p, q, s, pf, u1, i1] = std::apply([](auto&... result) { return std::tuple{result->data()...}; }, results);
                const double windowLength                    = static_cast<double>(_windowSamples);
                const bool   acCoupling                      = ac_coupling;
                gr::device::parallelFor(ctx, nPhases, [=] GR_DEVICE_LAMBDA(std::size_t phase) {
                    const PhaseResults<T> result = resultsOf<T>(sums[phase], windowLength, acCoupling);
                    rmsU[phase]                  = result.rmsVoltage;
                    rmsI[phase]                  = result.rmsCurrent;
                    p[phase]                     = result.activePower;
                    q[phase]                     = result.reactivePower;
                    s[phase]                     = result.apparentPower;
                    pf[phase]                    = result.powerFactor;
                    u1[phase]                    = result.voltagePhasor;
                    i1[phase]                    = result.currentPhasor;
                    sums[phase]                  = PhaseSums{};
                });
                if (ctx.pollDeviceError()) {
                    failed = true;
                    break;
                }
                for (const property_map& tag : _windowTags) {
                    (outputs.publishTag(tag, emitted), ...);
                }
                _windowTags.clear();
                _summedSamples = 0UZ;
                ++emitted;
            }
            std::ranges::copy(std::span<const PhaseSums>(sums, nPhases), _sums.begin());
            if (_summedOfTensor < nSamples) {
                break; // the outputs are full; this tensor is finished by a later call
            }
            _summedOfTensor = 0UZ;
        }
        std::ignore = voltages.consume(consumed);
        std::ignore = currents.consume(consumed);
        (outputs.publish(emitted), ...);
        return failed ? work::Status::ERROR : work::Status::OK;
    }

    std::expected<void, gr::Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& newSettings) {
        const double samplesPerPeriod = static_cast<double>(sample_rate) / static_cast<double>(fundamental_frequency);
        if (!(samplesPerPeriod > 2.)) {
            return std::unexpected(gr::Error(std::format("sample_rate {} Hz must exceed twice the fundamental_frequency {} Hz", static_cast<float>(sample_rate), fundamental_frequency.value)));
        }
        const auto   windowSamples    = static_cast<std::size_t>(std::llround(samplesPerPeriod * static_cast<double>(window_periods)));
        const double radiansPerSample = 2. * std::numbers::pi / samplesPerPeriod;
        const bool   windowChanged    = windowSamples != _windowSamples || radiansPerSample != _radiansPerSample;
        if (windowChanged) {
            _windowSamples    = windowSamples;
            _radiansPerSample = radiansPerSample;
            _summedSamples    = 0UZ;
            std::ranges::fill(_sums, PhaseSums{});
        }
        if (windowChanged || newSettings.contains("sample_rate")) { // a rate and a fundamental changed in proportion keep the window, not its rate
            announceWindowRate();
        }
        return {};
    }

    // the tags of input tensor `index` as forwarding filters them, rates dropped and a trigger time moved to the open window's first sample, each once
    void collectTags(InputSpanLike auto& input, std::size_t index) {
        for (const auto& [relativeIndex, tagMap] : input.tags()) {
            if (static_cast<std::size_t>(relativeIndex) != index) {
                continue;
            }
            this->forwardedTag(tagMap.get(), [&](const auto& forwarded) {
                property_map tag(forwarded);
                std::ignore = tag.erase(gr::tag::kSampleRate.key());
                std::ignore = tag.erase(gr::tag::kFrameRate.key());
                if (const std::uint64_t* triggerTime = tag.get_if<std::uint64_t>(gr::tag::kTriggerTime.key())) {
                    tag.insert_or_assign(gr::tag::kTriggerTime.key(), gr::tag::timeOfFrameStart(*triggerTime, static_cast<std::ptrdiff_t>(_summedSamples), static_cast<float>(sample_rate)));
                }
                if (!tag.empty() && !std::ranges::contains(_windowTags, tag)) {
                    _windowTags.push_back(std::move(tag));
                }
            });
        }
    }

    void announceWindowRate() {
        std::erase_if(_windowTags, [](const property_map& tag) { return tag.contains(gr::tag::kSampleRate.key()); });
        _windowTags.push_back(property_map{{std::string(gr::tag::kSampleRate.key()), static_cast<float>(static_cast<double>(sample_rate) / static_cast<double>(_windowSamples))}});
    }
};

GR_REGISTER_BLOCK(gr::electrical::SystemUnbalance, [T], [ float, double, gr::UncertainValue<float>, gr::UncertainValue<double> ])

template<typename T>
requires std::floating_point<meta::fundamental_base_value_type_t<T>>
struct SystemUnbalance : Block<SystemUnbalance<T>> {
    using Description = Doc<R""(@brief computes the total active power and the voltage and current unbalance of a three-phase system, from the per-window phasors and active powers of `PowerMetrics`.

- **unbalance**: negative- over positive-sequence magnitude of the fundamental, |X₂| / |X₁| · 100 % [1], the IEC 61000-4-30 supply voltage unbalance; rows 0, 1, 2 are phases a, b, c, b lagging a by 120°: a reversed sequence reads far above 100 %, no voltage as NaN;
- **total active power**: the sum of `activePower` over its K phases, any K.

- [1] C. L. Fortescue, "Method of symmetrical co-ordinates applied to the solution of polyphase networks," Trans. AIEE, vol. 37, pt. II, pp. 1027–1140, 1918.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kSystemUnbalance>;

    using TValue  = meta::fundamental_base_value_type_t<T>;
    using TPhasor = PhasorOf<T>;

    TensorPortIn<TPhasor> voltagePhasor;
    TensorPortIn<TPhasor> currentPhasor;
    TensorPortIn<T>       activePower;
    PortOut<T>            totalActivePower;
    PortOut<T>            voltageUnbalance;
    PortOut<T>            currentUnbalance;

    GR_MAKE_REFLECTABLE(SystemUnbalance, voltagePhasor, currentPhasor, activePower, totalActivePower, voltageUnbalance, currentUnbalance);

    [[nodiscard]] std::tuple<T, T, T> processOne(const TensorView<TPhasor>& voltages, const TensorView<TPhasor>& currents, const TensorView<T>& powers) {
        if (voltages.size() != 3UZ || currents.size() != 3UZ) [[unlikely]] {
            this->emitErrorMessage("processOne()", std::format("unbalance needs the phasors of 3 phases, got {} and {}", voltages.size(), currents.size()));
            this->requestStop();
            const T undefined(std::numeric_limits<TValue>::quiet_NaN());
            return {undefined, undefined, undefined};
        }
        const T total = std::accumulate(powers.data(), powers.data() + powers.size(), T{});
        return {total, unbalancePercent(voltages.data()), unbalancePercent(currents.data())};
    }

    // |X₂| / |X₁| · 100 of phases a, b, c with a = e^{j2π/3}: X₁ ∝ Xa + a Xb + a² Xc, X₂ ∝ Xa + a² Xb + a Xc
    [[nodiscard]] static constexpr T unbalancePercent(const TPhasor* x) noexcept {
        const auto real = [](const TPhasor& z) {
            if constexpr (UncertainValueLike<T>) {
                return T{z.value.real(), z.uncertainty.real()};
            } else {
                return z.real();
            }
        };
        const auto imag = [](const TPhasor& z) {
            if constexpr (UncertainValueLike<T>) {
                return T{z.value.imag(), z.uncertainty.imag()};
            } else {
                return z.imag();
            }
        };
        constexpr TValue c                 = TValue(-0.5);
        constexpr TValue s                 = std::numbers::sqrt3_v<TValue> / TValue(2);
        const T          positiveReal      = real(x[0]) + (c * real(x[1]) - s * imag(x[1])) + (c * real(x[2]) + s * imag(x[2]));
        const T          positiveImaginary = imag(x[0]) + (s * real(x[1]) + c * imag(x[1])) + (c * imag(x[2]) - s * real(x[2]));
        const T          negativeReal      = real(x[0]) + (c * real(x[1]) + s * imag(x[1])) + (c * real(x[2]) - s * imag(x[2]));
        const T          negativeImaginary = imag(x[0]) + (c * imag(x[1]) - s * real(x[1])) + (s * real(x[2]) + c * imag(x[2]));
        const T          negativeSquared   = gr::math::pow(negativeReal, TValue(2)) + gr::math::pow(negativeImaginary, TValue(2));
        const T          positiveSquared   = gr::math::pow(positiveReal, TValue(2)) + gr::math::pow(positiveImaginary, TValue(2));
        return TValue(100) * gr::math::sqrt(negativeSquared / positiveSquared);
    }
};

} // namespace gr::electrical

#endif // POWERESTIMATORS_HPP
