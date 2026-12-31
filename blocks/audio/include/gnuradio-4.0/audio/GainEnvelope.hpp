#ifndef GNURADIO_AUDIO_GAIN_ENVELOPE_HPP
#define GNURADIO_AUDIO_GAIN_ENVELOPE_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/annotated.hpp>
#include <gnuradio-4.0/audio/AudioBackends.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace gr::audio {

GR_REGISTER_BLOCK(gr::audio::GainEnvelope, [T], [ float, int16_t ])

template<detail::AudioSample T>
struct GainEnvelope : gr::Block<GainEnvelope<T>> {
    using Description = gr::Doc<"Scales input values by an attack/decay/sustain/release envelope, according to the \"pressed\" trigger setting">;
    using Icon        = gr::BlockIcon<"", gr::BlockShape::triangle>;

    using Fraction          = gr::Limits<0., 1.>;
    using NonNegativeDouble = gr::Limits<0., std::numeric_limits<double>::max()>;
    using PositiveFloat     = gr::Limits<std::numeric_limits<float>::min(), std::numeric_limits<float>::max()>;
    using Seconds           = gr::Unit<"s">;

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    gr::Annotated<bool, "pressed", gr::Visible, gr::Doc<"whether the key is considered pressed">> pressed = false;

    gr::Annotated<float, "sample_rate", gr::Visible, gr::Unit<"Hz">, gr::Doc<"sample rate of the input signal">, PositiveFloat>                                                                                   sample_rate      = 48000.f;
    gr::Annotated<double, "attack", gr::Visible, gr::Doc<"time in seconds to reach max amplitude (1) from zero">, NonNegativeDouble, Seconds>                                                                     attack           = .1;
    gr::Annotated<double, "decay", gr::Visible, gr::Doc<"time to decrease to sustain amplitude after reaching the max amplitude">, NonNegativeDouble, Seconds>                                                    decay            = 0.;
    gr::Annotated<double, "sustain_fraction", gr::Visible, gr::Doc<"portion of amplitude at which the signal remains when held toggled on">, Fraction>                                                            sustain_fraction = 1.;
    gr::Annotated<double, "release", gr::Visible, gr::Doc<"time to fade out from sustain volume. If the trigger is released early, at a lower volume, then release will be shorter">, NonNegativeDouble, Seconds> release          = 0.;

    GR_MAKE_REFLECTABLE(GainEnvelope, in, out, pressed, sample_rate, attack, decay, sustain_fraction, release);

    double _currentVolumeFraction           = 0.;
    bool   _hasSeenMaxAmplitudeSincePressed = false;

    [[nodiscard]] constexpr T processOne(T input) noexcept {
        if (pressed) {
            if (!_hasSeenMaxAmplitudeSincePressed) {
                _currentVolumeFraction           = std::min(1., _currentVolumeFraction + changeNeededInVolumeFractionPerSample(1., attack));
                _hasSeenMaxAmplitudeSincePressed = _currentVolumeFraction == 1.;
            } else {
                const double decayDelta = changeNeededInVolumeFractionPerSample(1. - sustain_fraction, decay);
                if (_currentVolumeFraction > sustain_fraction) {
                    _currentVolumeFraction = std::max(static_cast<double>(sustain_fraction), _currentVolumeFraction - decayDelta);
                } else {
                    _currentVolumeFraction = std::min(static_cast<double>(sustain_fraction), _currentVolumeFraction + decayDelta);
                }
            }
        } else {
            _hasSeenMaxAmplitudeSincePressed = false;
            _currentVolumeFraction           = std::max(0., _currentVolumeFraction - changeNeededInVolumeFractionPerSample(sustain_fraction, release));
        }

        return static_cast<T>(_currentVolumeFraction * static_cast<double>(input));
    }

    [[nodiscard]] constexpr double changeNeededInVolumeFractionPerSample(double distance, double seconds) const noexcept {
        if (seconds <= 0.) {
            return 1.;
        }
        return (distance > 0. ? distance : 1.) / (seconds * static_cast<double>(sample_rate));
    }
};

} // namespace gr::audio

#endif // GNURADIO_AUDIO_GAIN_ENVELOPE_HPP
