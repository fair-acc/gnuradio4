#ifndef GNURADIO_SIGNAL_GENERATOR_HPP
#define GNURADIO_SIGNAL_GENERATOR_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/BlockingSync.hpp>

#include <gnuradio-4.0/algorithm/signal/SignalGeneratorCore.hpp>
#include <gnuradio-4.0/basic/GenerateDeviceSamples.hpp>

namespace gr::basic {

using namespace gr;

namespace signal_generator {
using Type = gr::signal::SignalType; // same enum, reused from algorithm core
using enum Type;
inline static constexpr gr::meta::fixed_string kTypeNames = "[Const, Sin, Cos, Square, Saw, Triangle, FastSin, FastCos, UniformNoise, TriangularNoise, GaussianNoise, LinearChirp, ExponentialChirp]";

} // namespace signal_generator

GR_REGISTER_BLOCK(gr::basic::SignalGenerator, [T], [ uint8_t, uint16_t, uint32_t, uint64_t, int8_t, int16_t, int32_t, int64_t, float, double, std::complex<float>, std::complex<double> ])

template<typename T>
struct SignalGenerator : Block<SignalGenerator<T>>, BlockingSync<SignalGenerator<T>> {
    using Description = Doc<R""(@brief generates a waveform: sine, cosine, square, saw, triangle, constant, noise or a chirp.

- `clk` connected: one sample per clock sample;
- `clk` unconnected: free-running, paced by the wall clock.

With A = `amplitude`, f = `frequency`, P = `phase`, O = `offset`:

| `signal_type`        | sample                                                                            |
| -------------------- | --------------------------------------------------------------------------------- |
| `Sin`, `Cos`         | A·sin(2π·f·t + P) + O, A·cos(2π·f·t + P) + O, by `std::sin` and `std::cos`        |
| `FastSin`, `FastCos` | as `Sin` and `Cos`, by a recursive phasor (about ten times faster)                |
| `Const`              | A + O                                                                             |
| `Square`             | +A for the first half of each period, −A for the second, + O                      |
| `Saw`                | rising from −A to +A each period, + O                                             |
| `Triangle`           | between −A and +A, + O                                                            |
| `UniformNoise`       | uniform in [−A, +A) + O                                                           |
| `TriangularNoise`    | triangular in [−A, +A) + O                                                        |
| `GaussianNoise`      | N(0, A²) + O                                                                      |
| `LinearChirp`        | A·sin(2π·∫f(t)dt + P) + O, f(t) linear from `f_start` to `f_stop` over `duration` |
| `ExponentialChirp`   | as `LinearChirp`, f(t) = `f_start`·(`f_stop`/`f_start`)^(t/`duration`)            |

With `repeat`, a chirp restarts every `period` (0: back to back) and holds O in between, without it O follows the one sweep; `taper` gives each sweep Tukey edges.
A non-empty `trigger_name` tags each sweep's first sample, its `gr:trigger_time` the sweep's start on the system clock, counted from the generator's start, also when `clk` drives it.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kSignalGenerator, gr::BlockShape::source>;

    PortIn<std::uint8_t, Optional> clk;
    PortOut<T>                     out;

    gr::SampleRate                                                                                             sample_rate = 1000.f;
    Annotated<gr::Size_t, "chunk_size", Doc<"samples per update in free-running mode">>                        chunk_size  = 100;
    Annotated<signal_generator::Type, "signal_type", Visible, Doc<"see signal_generator::Type">>               signal_type = signal_generator::Type::Sin;
    gr::Frequency                                                                                              frequency   = 1.f;
    Annotated<double, "f_start", Unit<"Hz">, Doc<"chirp start frequency">>                                     f_start     = gr::signal::ChirpParameters{}.startHz;
    Annotated<double, "f_stop", Unit<"Hz">, Doc<"chirp stop frequency">>                                       f_stop      = gr::signal::ChirpParameters{}.stopHz;
    Annotated<double, "duration", Unit<"s">, Doc<"chirp duration">>                                            duration    = gr::signal::ChirpParameters{}.durationSeconds;
    Annotated<bool, "repeat", Doc<"repeat chirps; otherwise emit offset after duration">>                      repeat      = gr::signal::ChirpParameters{}.repeat;
    Annotated<float, "amplitude">                                                                              amplitude   = 1.f;
    Annotated<float, "offset">                                                                                 offset      = 0.f;
    Annotated<float, "phase", Doc<"in rad">>                                                                   phase       = 0.f;
    Annotated<std::uint64_t, "seed", Doc<"PRNG seed for noise types (0 = fixed default for reproducibility)">> seed        = 0ULL;

    Annotated<double, "period", Unit<"s">, Doc<"chirp start to start; 0: back to back">>   period = gr::signal::ChirpParameters{}.periodSeconds;
    Annotated<double, "taper", Doc<"Tukey fraction of a sweep, 0 to 1">, Limits<0.0, 1.0>> taper  = gr::signal::ChirpParameters{}.tukeyFraction;
    gr::TriggerName                                                                        trigger_name;

    GR_MAKE_REFLECTABLE(SignalGenerator, clk, out, sample_rate, chunk_size, signal_type, frequency, amplitude, offset, phase, seed, f_start, f_stop, duration, repeat, period, taper, trigger_name);

    gr::signal::SignalGeneratorCore<T> _core;

    void start() {
        _core.configure(signal_type.value, frequency, sample_rate, phase, amplitude, offset, seed);
        configureChirp();
        _core.reset();
        this->blockingSyncStart();
    }

    void stop() { this->blockingSyncStop(); }

    void settingsChanged(const property_map&, const property_map&) {
        _core.configure(signal_type.value, frequency, sample_rate, phase, amplitude, offset, seed);
        configureChirp();
    }

    work::Status processBulk(InputSpanLike auto& input, OutputSpanLike auto& output) {
        const auto nSamples = this->syncSamples(input, output);
        if (nSamples == 0) {
            std::ignore = input.consume(0);
            output.publish(0);
            return work::Status::INSUFFICIENT_INPUT_ITEMS;
        }

        const std::uint64_t firstSample = _core.nextChirpSample;
        for (std::size_t i = 0; i < nSamples; ++i) {
            output[i] = _core.generateSample();
        }
        publishChirpStarts(output, firstSample, nSamples);

        std::ignore = input.consume(this->isFreeRunning() ? 0 : nSamples);
        output.publish(nSamples);
        return work::Status::OK;
    }

    work::Status processBulk(gr::device::DeviceContext& ctx, InputSpanLike auto& input, OutputSpanLike auto& output) {
        const std::size_t count = this->syncSamples(input, output);
        if (count == 0UZ) {
            std::ignore = input.consume(0UZ);
            output.publish(0UZ);
            return work::Status::INSUFFICIENT_INPUT_ITEMS;
        }
        const std::uint64_t firstSample = _core.nextChirpSample;

        const auto        generate  = [] GR_DEVICE_LAMBDA(auto& state) { return state.generateSample(); };
        const bool        generated = detail::generateSamples(*this, ctx, _core, std::span<T>{output.data(), count}, generate);
        const std::size_t produced  = generated ? count : 0UZ;
        std::ignore                 = input.consume(this->isFreeRunning() ? 0UZ : produced);
        publishChirpStarts(output, firstSample, produced);
        output.publish(produced);
        return generated ? work::Status::OK : work::Status::ERROR;
    }

    [[nodiscard]] T generateSample() noexcept { return _core.generateSample(); }

private:
    void publishChirpStarts(auto& output, std::uint64_t firstSample, std::size_t count) {
        const bool chirping = signal_type == signal_generator::Type::LinearChirp || signal_type == signal_generator::Type::ExponentialChirp;
        if (!chirping || trigger_name.value.empty()) {
            return;
        }
        const std::uint64_t startNs = settings::convertTimePointToUint64Ns(this->blockingSyncStartTime());
        for (std::size_t i = 0UZ; i < count; ++i) {
            if (const auto sweepStart = _core.secondsOfSweepStartingAt(firstSample + i)) {
                const std::uint64_t triggerTime = startNs + static_cast<std::uint64_t>(std::llround(*sweepStart * 1e9));
                const property_map  startTag{{std::string(tag::kTriggerName.key()), trigger_name.value}, //
                     {std::string(tag::kTriggerTime.key()), triggerTime}, {std::string(tag::kTriggerOffset.key()), 0.f}};
                output.publishTag(startTag, i);
            }
        }
    }

    neverinline void configureChirp() {
        if (signal_type != signal_generator::Type::LinearChirp && signal_type != signal_generator::Type::ExponentialChirp) {
            return;
        }
        if (!(duration > 0.0) || !(sample_rate > 0.f) || (signal_type == signal_generator::Type::ExponentialChirp && (!(f_start > 0.0) || !(f_stop > 0.0)))) {
            this->emitErrorMessage("SignalGenerator::configureChirp", "chirps require positive duration and sample rate, and exponential chirps require positive frequencies");
            this->requestStop();
            return;
        }
        if (period != 0.0 && period < duration) {
            this->emitErrorMessage("SignalGenerator::configureChirp", "a chirp period must be 0 or at least its duration");
            this->requestStop();
            return;
        }
        _core.chirp = {.startHz = f_start, .stopHz = f_stop, .durationSeconds = duration, .repeat = repeat, .periodSeconds = period, .tukeyFraction = taper};
    }
};

} // namespace gr::basic

#endif // GNURADIO_SIGNAL_GENERATOR_HPP
