#ifndef GNURADIO_FILTER_LOW_PASS_FILTER_HPP
#define GNURADIO_FILTER_LOW_PASS_FILTER_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/annotated.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>

namespace gr::filter {

GR_REGISTER_BLOCK(gr::filter::LowPassFilter, [T], [float])

template<typename T>
struct LowPassFilter : gr::Block<LowPassFilter<T>> {
    using Description = gr::Doc<"4th-order Butterworth lowpass filter whose cutoff glides to a new setting without reconfiguring, unlike gr::filter::BasicFilter, for live cutoff changes; float only, without decimation.">;
    using Icon        = gr::BlockIcon<gr::glyph::kLowPass>;

    using NonNegative   = gr::Limits<0.f, std::numeric_limits<float>::max()>;
    using PositiveFloat = gr::Limits<std::numeric_limits<float>::min(), std::numeric_limits<float>::max()>;
    using FiniteFloat   = gr::Limits<std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max()>;

    struct SectionState {
        double ic1eq = 0.;
        double ic2eq = 0.;
    };

    // Q of the two second-order sections of a 4th-order Butterworth filter: 1 / (2 cos(pi/8)) and 1 / (2 cos(3 pi/8))
    static constexpr std::array<double, 2> kSectionQ{0.54119610014619698, 1.3065629648763766};

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    gr::Annotated<float, "sample_rate", gr::Visible, gr::Unit<"Hz">, gr::Doc<"sample rate of the input">, PositiveFloat>                                sample_rate           = 48000.f;
    gr::Annotated<float, "cutoff", gr::Visible, gr::Unit<"Hz">, gr::Doc<"-3 dB frequency. Clamped to [1 Hz, 0.49 sample_rate]">, FiniteFloat>           cutoff                = 1000.f;
    gr::Annotated<float, "cutoff_smoothing_time", gr::Visible, gr::Unit<"s">, gr::Doc<"time to reach new cutoff after a settings change">, NonNegative> cutoff_smoothing_time = .02f;

    GR_MAKE_REFLECTABLE(LowPassFilter, in, out, sample_rate, cutoff, cutoff_smoothing_time);

    std::array<SectionState, 2> _sections{};
    double                      _cutoffFrequencyLn = 0.;

    void start() { _cutoffFrequencyLn = std::log(clampedCutoff()); }

    [[nodiscard]] T processOne(T input) noexcept {
        _cutoffFrequencyLn += glideFractionPerSample() * (std::log(clampedCutoff()) - _cutoffFrequencyLn);
        const double g = std::tan(std::numbers::pi * std::exp(_cutoffFrequencyLn) / static_cast<double>(sample_rate));

        double signal = static_cast<double>(input);
        for (std::size_t i = 0UZ; i < _sections.size(); ++i) {
            signal = lowPassSection(signal, g, 1. / kSectionQ[i], _sections[i]);
        }
        return static_cast<T>(signal);
    }

    [[nodiscard]] double clampedCutoff() const noexcept { return std::min(std::max(static_cast<double>(cutoff), 1.), .49 * static_cast<double>(sample_rate)); }

    [[nodiscard]] double glideFractionPerSample() const noexcept {
        if (cutoff_smoothing_time <= 0.f) {
            return 1.;
        }
        return 1. - std::exp(-1. / (static_cast<double>(cutoff_smoothing_time) * static_cast<double>(sample_rate)));
    }

    // trapezoidal state-variable filter, g = tan(pi cutoff / sample_rate), k = 1 / Q; A. Simper, "Solving the continuous SVF equations using trapezoidal integration and equivalent currents", Cytomic, 2013
    [[nodiscard]] static double lowPassSection(double input, double g, double k, SectionState& state) noexcept {
        const double a1 = 1. / (1. + g * (g + k));
        const double a2 = g * a1;
        const double a3 = g * a2;
        const double v3 = input - state.ic2eq;
        const double v1 = a1 * state.ic1eq + a2 * v3;
        const double v2 = state.ic2eq + a2 * state.ic1eq + a3 * v3;
        state.ic1eq     = 2. * v1 - state.ic1eq;
        state.ic2eq     = 2. * v2 - state.ic2eq;
        return v2;
    }
};

} // namespace gr::filter

#endif // GNURADIO_FILTER_LOW_PASS_FILTER_HPP
