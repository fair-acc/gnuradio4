#ifndef GNURADIO_RATIONAL_RESAMPLER_HPP
#define GNURADIO_RATIONAL_RESAMPLER_HPP

#include <memory_resource>
#include <span>

#include <complex>
#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>

#include <gnuradio-4.0/algorithm/filter/PolyphaseResampler.hpp>

namespace gr::filter {

GR_REGISTER_BLOCK(gr::filter::RationalResampler, [T], [ float, double, std::complex<float>, std::complex<double> ])

/// rational L/M sample-rate conversion. The block states its window through `Resampling<>`/`Stride<>` -- one
/// hop of `decimation` input samples yields `interpolation` outputs -- so the framework may run any number of
/// those windows at once, on the host or on a device, without the body knowing which.
template<typename T>
requires(std::floating_point<T> || gr::meta::complex_like<T>)
struct RationalResampler : Block<RationalResampler<T>, Resampling<>, Stride<>> {
    /// the prototype and its phases are real whatever the samples are
    using Real        = gr::meta::fundamental_base_value_type_t<T>;
    using Algorithm   = gr::algorithm::filter::PolyphaseResampler<Real>;
    using Description = Doc<R""(resamples by the rational factor `interpolation`/`decimation` using one polyphase low-pass.

Every output lands exactly on an arm, so no interpolation between arms is needed and the ratio is met exactly.
`PolyphaseArbitraryResampler` takes any fixed ratio, interpolating between arms; `DriftResampler` takes one that moves
while the stream runs.

 * R. E. Crochiere and L. R. Rabiner, "Interpolation and decimation of digital signals - a tutorial review",
   Proc. IEEE, vol. 69, no. 3, pp. 300-331, 1981.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kResampleRational>;

    PortIn<T>  in;
    PortOut<T> out;

    Annotated<gr::Size_t, "interpolation", Limits<1UZ, 1024UZ>>                                                                                    interpolation = 1U;
    Annotated<gr::Size_t, "decimation", Limits<1UZ, 1024UZ>>                                                                                       decimation    = 1U;
    Annotated<gr::Size_t, "n_taps", Limits<1UZ, 8192UZ>>                                                                                           n_taps        = 32U;
    Annotated<Tensor<Real>, "taps", Doc<"custom prototype, split into phases as given (no per-phase normalisation); empty: designed from n_taps">> taps{};
    Annotated<Real, "gain", Doc<"scales the prototype, designed or given">>                                                                        gain = Real{1};

    std::pmr::vector<Real> phases{}; // phase-major prototype, re-seated onto device memory when the block runs there

    GR_MAKE_REFLECTABLE(RationalResampler, in, out, interpolation, decimation, n_taps, taps, gain, phases);

    /// phases is phase-major with `interpolation` phases, so the phase length follows from two reflected members
    /// and is never stored: a cache derived in settingsChanged would not travel to a device mirror on a retune
    [[nodiscard]] constexpr std::size_t phaseLength() const noexcept { return phases.size() / std::max(std::size_t{1}, static_cast<std::size_t>(interpolation)); }

    void settingsChanged(const property_map& /*oldSettings*/, const property_map& /*newSettings*/) {
        const std::size_t L      = std::max(std::size_t{1}, static_cast<std::size_t>(interpolation));
        const std::size_t M      = std::max(std::size_t{1}, static_cast<std::size_t>(decimation));
        const Real        cutoff = Real{0.5} / static_cast<Real>(std::max(L, M)); // the narrower of the two Nyquist limits
        // at least two taps per phase, or `decompose` normalises each phase to a single unit tap and the bank
        // degenerates into a zero-order hold -- an unfiltered rate change, with the whole imaging spectrum and a
        // DC gain of one to hide it. Reachable at the default n_taps for any interpolation above it.
        const std::size_t nTaps      = std::max(static_cast<std::size_t>(n_taps), 2UZ * L);
        const auto        prototype  = taps.value.empty() ? Algorithm::designPrototype(nTaps, cutoff) : std::vector<Real>(taps.value.begin(), taps.value.end());
        const auto        decomposed = taps.value.empty() ? Algorithm::decompose(prototype, L) : Algorithm::splitPhases(prototype, L);

        phases.assign(decomposed.begin(), decomposed.end());
        std::ranges::for_each(phases, [factor = gain.value](Real& coefficient) { coefficient *= factor; });
        const std::size_t phaseLen = Algorithm::phaseLength(prototype.size(), L);

        this->output_chunk_size = static_cast<gr::Size_t>(L);
        this->input_chunk_size  = static_cast<gr::Size_t>(Algorithm::windowLength(L, L, M, phaseLen));
        this->stride            = static_cast<gr::Size_t>(M);
    }

    [[nodiscard]] gr::work::Status processBulk(InputViewLike auto& input, OutputViewLike auto& output) const noexcept {
        const std::span<const T>    window{input.data(), input.size()};
        const std::span<const Real> bank{phases.data(), phases.size()};
        for (std::size_t n = 0UZ; n < output.size(); ++n) { // n is global to the span, and the phase formula is too
            output[n] = Algorithm::template sampleAt<T>(window, bank, phaseLength(), static_cast<std::size_t>(interpolation), static_cast<std::size_t>(decimation), n);
        }
        return gr::work::Status::OK;
    }
};

} // namespace gr::filter

#endif // GNURADIO_RATIONAL_RESAMPLER_HPP
