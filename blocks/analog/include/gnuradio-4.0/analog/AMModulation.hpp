#ifndef GNURADIO_ANALOG_AMMODULATION_HPP
#define GNURADIO_ANALOG_AMMODULATION_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <format>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>

namespace gr::analog {

GR_REGISTER_BLOCK(gr::analog::AMModulator, [T], [ float, double ])

template<std::floating_point T>
struct AMModulator : Block<AMModulator<T>> {
    using Description = Doc<R""(@brief Amplitude modulator: turns a real message into complex baseband whose envelope follows the message.

The output is y[n] = 1 + modulation_index x[n], a carrier of amplitude 1 at 0 Hz plus the message.
AMDemodulator recovers the message while modulation_index x[n] stays above -1.
Below -1 the envelope folds over and the message is distorted (overmodulation).)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kAmModulator>;

    PortIn<T>                in;
    PortOut<std::complex<T>> out;

    Annotated<float, "modulation index", Visible, Doc<"relative envelope change produced by an input of 1">> modulation_index = 1.f;

    GR_MAKE_REFLECTABLE(AMModulator, in, out, modulation_index);

    [[nodiscard]] constexpr std::complex<T> processOne(T sample) const noexcept { return {T{1} + static_cast<T>(modulation_index.value) * sample, T{0}}; }

    std::expected<void, gr::Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& /*newSettings*/) {
        const bool validModulationIndex = std::isfinite(modulation_index.value) && modulation_index.value > 0.f;
        if (!validModulationIndex) {
            return std::unexpected(gr::Error(std::format("modulation_index {} must be finite and positive", modulation_index.value)));
        }
        return {};
    }
};

GR_REGISTER_BLOCK(gr::analog::AMDemodulator, [T], [ float, double ])

template<std::floating_point T>
struct AMDemodulator : Block<AMDemodulator<T>> {
    using Description = Doc<R""(@brief Amplitude demodulator: recovers the message from the envelope of complex baseband.

The output is y[n] = (|x[n]| / c - 1) / modulation_index, where the carrier level c is the mean envelope over carrier_time_constant.
Carrier phase, frequency offset and input amplitude do not matter, so no carrier recovery is needed.
Level changes slower than carrier_time_constant, such as fading, count as carrier changes and do not reach the output.
While the input is zero, for example behind a closed PowerSquelch, c keeps its value.
It undoes AMModulator with the same modulation_index.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kAmDemodulator>;

    PortIn<std::complex<T>> in;
    PortOut<T>              out;

    gr::SampleRate                                                                                            sample_rate           = 240'000.f;
    Annotated<float, "modulation index", Visible, Doc<"relative envelope change that gives an output of 1">>  modulation_index      = 1.f;
    Annotated<float, "carrier time constant", Unit<"s">, Visible, Doc<"averaging time of the carrier level">> carrier_time_constant = 0.1f;

    GR_MAKE_REFLECTABLE(AMDemodulator, in, out, sample_rate, modulation_index, carrier_time_constant);

    double _smoothingFactor{};
    double _carrierLevel{};

    void start() noexcept {
        updateSmoothingFactor();
        reset();
    }

    void reset() noexcept { _carrierLevel = 0.; }

    [[nodiscard]] gr::work::Status processBulk(InputViewLike auto& input, OutputViewLike auto& output) noexcept {
        double carrierLevel = _carrierLevel;
        std::ranges::transform(input, output.begin(), [this, &carrierLevel](std::complex<T> sample) {
            const double envelope = static_cast<double>(std::abs(sample));
            if (!std::isfinite(envelope)) [[unlikely]] {
                return T{0};
            }
            if (carrierLevel == 0.) {
                carrierLevel = envelope;
                return T{0};
            }
            const double relativeEnvelopeChange = envelope / carrierLevel - 1.;
            if (envelope > 0.) {
                carrierLevel += _smoothingFactor * (envelope - carrierLevel);
            }
            return static_cast<T>(relativeEnvelopeChange / static_cast<double>(modulation_index.value));
        });
        _carrierLevel = carrierLevel;
        return gr::work::Status::OK;
    }

    std::expected<void, gr::Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& /*newSettings*/) {
        const bool validSampleRate          = std::isfinite(sample_rate.value) && sample_rate.value > 0.f;
        const bool validModulationIndex     = std::isfinite(modulation_index.value) && modulation_index.value > 0.f;
        const bool validCarrierTimeConstant = std::isfinite(carrier_time_constant.value) && carrier_time_constant.value > 0.f;
        if (!validSampleRate || !validModulationIndex || !validCarrierTimeConstant) {
            return std::unexpected(gr::Error(std::format("sample_rate {} Hz, modulation_index {} and carrier_time_constant {} s must be finite and positive", sample_rate.value, modulation_index.value, carrier_time_constant.value)));
        }
        updateSmoothingFactor();
        return {};
    }

    void updateSmoothingFactor() noexcept { _smoothingFactor = -std::expm1(-1. / (static_cast<double>(sample_rate.value) * static_cast<double>(carrier_time_constant.value))); }
};

} // namespace gr::analog

#endif // GNURADIO_ANALOG_AMMODULATION_HPP
