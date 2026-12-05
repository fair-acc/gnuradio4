#ifndef GNURADIO_LOCALISATION_PHASE_SLOPE_DELAY_HPP
#define GNURADIO_LOCALISATION_PHASE_SLOPE_DELAY_HPP

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/localisation/PairCrossSpectra.hpp>

namespace gr::localisation {

template<std::floating_point T>
struct PhaseSlopeEstimate {
    T delaySeconds           = std::numeric_limits<T>::quiet_NaN();
    T fitErrorRad            = std::numeric_limits<T>::infinity();
    T bandwidthHz            = T{};
    T ambiguityPeriodSeconds = T{}; // 0 unless the estimate rests on one bin
};

// cross-phase follows phase(f) = -2*pi*f*delay + intercept over the bins of `spectrum`, bin k at k * binHz;
// each usable bin's phase is unwrapped against the previous usable bin's. Two passes, so `T = float` loses no digits to
// cancellation and a float kernel needs no f64: the weighted least-squares fit in West's incremental form (centred sums;
// D. H. D. West, "Updating mean and variance estimates: an improved method", Commun. ACM 22(9), 1979), then the residual
template<std::floating_point T>
[[nodiscard]] GR_DEVICE_FN PhaseSlopeEstimate<T> estimatePhaseSlope(std::span<const std::complex<T>> spectrum, T binHz, T fMin, T fMax) noexcept {
    constexpr T kTwoPi           = T{2} * std::numbers::pi_v<T>;
    const auto  forEachUsableBin = [&](auto&& visit) { // visit(frequency, unwrapped phase, weight); returns the count
        T           previousRaw = T{};
        T           phase       = T{};
        std::size_t used        = 0UZ;
        for (std::size_t bin = 0UZ; bin < spectrum.size(); ++bin) {
            const T frequency = static_cast<T>(bin) * binHz;
            const T re        = spectrum[bin].real();
            const T im        = spectrum[bin].imag();
            const T weight    = re * re + im * im;
            if (frequency < fMin || frequency > fMax || !(weight > T{}) || !std::isfinite(weight)) {
                continue;
            }
            const T raw         = std::atan2(im, re);
            const T step        = raw - previousRaw;
            const T wrappedStep = step - kTwoPi * std::floor(step / kTwoPi + T{0.5}); // in [-pi, pi)
            phase               = used == 0UZ ? raw : phase + wrappedStep;
            previousRaw         = raw;
            ++used;
            visit(frequency, phase, weight);
        }
        return used;
    };
    T                     weightSum = T{}, meanFrequency = T{}, meanPhase = T{}, S_ff = T{}, S_fphi = T{};
    T                     first = T{}, last = T{}, lastPhase = T{};
    const std::size_t     used = forEachUsableBin([&](T frequency, T phase, T weight) {
        if (weightSum == T{}) {
            first = frequency;
        }
        last      = frequency;
        lastPhase = phase;
        weightSum += weight;
        const T share           = weight / weightSum;
        const T frequencyOffset = frequency - meanFrequency;
        meanFrequency += share * frequencyOffset;
        meanPhase += share * (phase - meanPhase);
        S_ff += weight * frequencyOffset * (frequency - meanFrequency);
        S_fphi += weight * frequencyOffset * (phase - meanPhase);
    });
    PhaseSlopeEstimate<T> result;
    if (used == 1UZ && first > T{}) {
        result.delaySeconds           = -lastPhase / (kTwoPi * first); // the bin's own phase: WGSL bounds `weight / weightSum` loosely, so `meanPhase` may miss it
        result.fitErrorRad            = T{};
        result.ambiguityPeriodSeconds = T{1} / first;
    } else if (used >= 2UZ && S_ff > T{}) {
        const T slope    = S_fphi / S_ff;
        T       residual = T{};
        forEachUsableBin([&](T frequency, T phase, T weight) {
            const T miss = phase - meanPhase - slope * (frequency - meanFrequency);
            residual += weight * miss * miss;
        });
        result.delaySeconds = -slope / kTwoPi;
        result.fitErrorRad  = std::sqrt(residual / weightSum);
        result.bandwidthHz  = last - first;
    }
    return result;
}

GR_REGISTER_BLOCK(gr::localisation::PhaseSlopeDelay, [T], [ float, double, std::complex<float>, std::complex<double> ])

template<typename TSample>
requires std::floating_point<gr::meta::fundamental_base_value_type_t<TSample>>
struct PhaseSlopeDelay : Block<PhaseSlopeDelay<TSample>, Reshaping> {
    using Description = Doc<R""(Delay per pair from the weighted cross-phase slope: [pairs,3] {seconds, RMS fit error rad, bandwidth Hz}.
A one-bin estimate tags its ambiguity period.

`TSample` is the sample type the spectra came from, as for `STFT` and `PairCrossSpectra`: real samples give one-sided spectra of N/2 + 1 bins
(DC to Nyquist, N = 2 (bins - 1)), complex ones two-sided spectra of N bins, of which DC to Nyquist are used.)"">;

    using T = gr::meta::fundamental_base_value_type_t<TSample>;

    static constexpr std::size_t kEstimateColumns = 3UZ;

    TensorPortIn<std::complex<T>> in;
    TensorPortOut<T>              out;

    Annotated<float, "f_min", Unit<"Hz">, Doc<"lowest frequency used">, Limits<0.f, std::numeric_limits<float>::max()>>                                                                 f_min       = 0.f;
    Annotated<float, "f_max", Unit<"Hz">, Doc<"highest frequency used, at most Nyquist">, Limits<0.f, std::numeric_limits<float>::max()>>                                               f_max       = std::numeric_limits<float>::max();
    Annotated<float, "sample_rate", Unit<"Hz">, Doc<"places the band; forwarded from upstream">, Limits<0.f, std::numeric_limits<float>::max(), [](float rate) { return 0.f < rate; }>> sample_rate = 1.f;

    GR_MAKE_REFLECTABLE(PhaseSlopeDelay, in, out, f_min, f_max, sample_rate);

    work::Status processBulk(InputSpanLike auto& input, OutputSpanLike auto& output) { return processBulk(gr::device::hostBackend(), input, output); }

    work::Status processBulk(gr::device::DeviceContext& ctx, InputSpanLike auto& input, OutputSpanLike auto& output) {
        const std::size_t count   = std::min(input.size(), output.size());
        std::size_t       emitted = 0UZ;
        for (; emitted < count; ++emitted) {
            const auto& frame = input[emitted];
            if (frame.rank() != 2UZ || frame.extent(0UZ) == 0UZ || frame.extent(1UZ) == 0UZ) {
                this->emitErrorMessage("processBulk()", "expected a nonempty [pairs,bins] cross-spectrum");
                this->requestStop();
                break;
            }
            const std::size_t pairs = frame.extent(0UZ);
            const std::size_t bins  = frame.extent(1UZ);
            auto              rows  = gr::emit(*this, output, emitted, std::array<std::size_t, 2UZ>{pairs, kEstimateColumns});
            if (!rows) {
                break;
            }
            auto                    ambiguityStorage = ctx.allocateShared<T>(pairs);
            const gr::on_scope_exit release{[&] {
                if (!ctx.peekDeviceError()) {
                    ctx.deallocate(ambiguityStorage);
                }
            }};
            T*                      ambiguityPeriods = ambiguityStorage.template devicePointer<T>();
            if (ambiguityPeriods == nullptr) {
                this->emitErrorMessage("processBulk()", "could not allocate ambiguity periods");
                this->requestStop();
                break;
            }
            const std::complex<T>* spectra   = frame.data();
            T*                     estimates = rows->data();
            constexpr bool         oneSided  = !gr::meta::complex_like<TSample>;
            const std::size_t      samplesN  = oneSided ? 2UZ * (bins - 1UZ) : bins;
            const std::size_t      usedBins  = oneSided ? bins : bins / 2UZ + 1UZ;
            const T                binHz     = static_cast<T>(sample_rate) / static_cast<T>(std::max<std::size_t>(1UZ, samplesN));
            const T                low       = static_cast<T>(f_min);
            const T                high      = std::min(static_cast<T>(f_max), static_cast<T>(sample_rate) / T{2});
            gr::device::parallelFor(ctx, pairs, [=] GR_DEVICE_LAMBDA(std::size_t pair) {
                const auto estimate                      = estimatePhaseSlope<T>({spectra + pair * bins, usedBins}, binHz, low, high);
                estimates[kEstimateColumns * pair]       = estimate.delaySeconds;
                estimates[kEstimateColumns * pair + 1UZ] = estimate.fitErrorRad;
                estimates[kEstimateColumns * pair + 2UZ] = estimate.bandwidthHz;
                ambiguityPeriods[pair]                   = estimate.ambiguityPeriodSeconds;
            });
            if (ctx.pollDeviceError()) {
                break;
            }
            const std::span<const T> periods(ambiguityPeriods, pairs);
            if (std::ranges::any_of(periods, [](T period) { return period > T{}; })) {
                output.publishTag(property_map{{"delay_ambiguity_period", Tensor<T>(std::vector<T>(periods.begin(), periods.end()))}}, emitted);
            }
        }
        std::ignore = input.consume(emitted);
        output.publish(emitted);
        return work::Status::OK;
    }

    void settingsChanged(const property_map& oldSettings, const property_map& /*newSettings*/) {
        if (f_min > f_max) {
            this->emitErrorMessage("settingsChanged()", std::format("band [{}, {}] Hz is inverted: keeps the previous band", f_min.value, f_max.value));
            f_min = oldSettings.value_or<float>("f_min", 0.f);
            f_max = oldSettings.value_or<float>("f_max", std::numeric_limits<float>::max());
        }
    }
};

} // namespace gr::localisation
#endif // GNURADIO_LOCALISATION_PHASE_SLOPE_DELAY_HPP
