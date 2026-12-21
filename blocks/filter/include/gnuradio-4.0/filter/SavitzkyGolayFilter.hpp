#ifndef GNURADIO_SAVITZKY_GOLAY_FILTER_HPP
#define GNURADIO_SAVITZKY_GOLAY_FILTER_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/DataSet.hpp>
#include <gnuradio-4.0/algorithm/filter/SavitzkyGolay.hpp>

namespace gr::filter {

using namespace gr;

GR_REGISTER_BLOCK(gr::filter::SavitzkyGolayFilter, [T], [ float, double ])

/// applies local polynomial smoothing/differentiation to streaming scalar data via SVD-based least-squares
/// fitted coefficients. `alignment` trades group delay for phase: `Centred` is symmetric with a delay of
/// (window_size-1)/2 samples, `Causal` is past-only with zero latency but non-linear phase.
template<typename T>
struct SavitzkyGolayFilter : Block<SavitzkyGolayFilter<T>> {
    using Block<SavitzkyGolayFilter<T>>::Block;
    static_assert(std::floating_point<T>, "T must be floating_point");

    using Description = Doc<R""(local polynomial smoothing/differentiation filter for streaming scalar data.

Fits a polynomial of `poly_order` over a `window_size` window by least squares and evaluates it, or its
`deriv_order`-th derivative, at one point. `SavitzkyGolayDataSetFilter` below is the zero-phase form over a whole
`DataSet`; this one streams, so `alignment` decides between a centred window (linear phase, group delay) and a
causal one (no latency, non-linear phase).

 * A. Savitzky and M. J. E. Golay, "Smoothing and differentiation of data by simplified least squares
   procedures", Analytical Chemistry, vol. 36, no. 8, pp. 1627-1639, 1964.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kFir>;

    PortIn<T>  in;
    PortOut<T> out;

    Annotated<gr::Size_t, "window size", Doc<"filter window size (samples, must be >= poly_order+1)">>                                                          window_size = 11U;
    Annotated<gr::Size_t, "polynomial order", Doc<"order of fitting polynomial">>                                                                               poly_order  = 4U;
    Annotated<gr::Size_t, "derivative order", Doc<"derivative order (0=smooth, 1=1st deriv, ...)">>                                                             deriv_order = 0U;
    gr::SampleRate                                                                                                                                              sample_rate = 1.0f;
    Annotated<algorithm::savitzky_golay::Alignment, "alignment", Doc<"Centred: symmetric, linear-phase, group delay (W-1)/2; Causal: past-only, zero-latency">> alignment   = algorithm::savitzky_golay::Alignment::Centred;

    GR_MAKE_REFLECTABLE(SavitzkyGolayFilter, in, out, window_size, poly_order, deriv_order, sample_rate, alignment);

private:
    algorithm::savitzky_golay::SavitzkyGolayFilter<T> _state;

    [[nodiscard]] algorithm::savitzky_golay::Config<T> buildConfig() const {
        const T sampleRateT = static_cast<T>(sample_rate.value);
        return {.derivOrder = static_cast<std::size_t>(deriv_order), .delta = (sampleRateT > T{0}) ? T{1} / sampleRateT : T{1}, .alignment = alignment};
    }

public:
    void start() { _state = algorithm::savitzky_golay::SavitzkyGolayFilter<T>(static_cast<std::size_t>(window_size), static_cast<std::size_t>(poly_order), buildConfig()); }

    void settingsChanged(const property_map& oldSettings, const property_map& newSettings) {
        if (gr::settings::changesValue(oldSettings, newSettings, "window_size") || gr::settings::changesValue(oldSettings, newSettings, "poly_order") || gr::settings::changesValue(oldSettings, newSettings, "deriv_order") || gr::settings::changesValue(oldSettings, newSettings, "sample_rate") || gr::settings::changesValue(oldSettings, newSettings, "alignment")) {
            _state.setParameters(static_cast<std::size_t>(window_size), static_cast<std::size_t>(poly_order), buildConfig());
        }
    }

    void reset() { _state.reset(); }

    [[nodiscard]] constexpr T processOne(T input) noexcept { return _state.processOne(input); }
};

GR_REGISTER_BLOCK(gr::filter::SavitzkyGolayDataSetFilter, [T], [ float, double ])

/// applies zero-phase Savitzky-Golay filtering to a DataSet's `signal_values` by forward-backward filtering,
/// eliminating phase distortion and preserving peak positions. `boundary_policy` fills the history a window
/// needs at a record's edges: `Reflect` mirrors indices there (default), `Replicate` extends the edge value.
template<typename T>
struct SavitzkyGolayDataSetFilter : Block<SavitzkyGolayDataSetFilter<T>> {
    using Block<SavitzkyGolayDataSetFilter<T>>::Block;
    static_assert(std::floating_point<T>, "T must be floating_point");

    using Description = Doc<R""(zero-phase Savitzky-Golay filter over a `DataSet`'s `signal_values`.

The whole record is present, so the window is always centred and the result has no group delay -- which a streaming
filter cannot offer. `SavitzkyGolayFilter` above is the streaming form.

 * A. Savitzky and M. J. E. Golay, "Smoothing and differentiation of data by simplified least squares
   procedures", Analytical Chemistry, vol. 36, no. 8, pp. 1627-1639, 1964.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kFir>;

    PortIn<DataSet<T>>  in;
    PortOut<DataSet<T>> out;

    Annotated<gr::Size_t, "window size", Doc<"filter window size (samples, must be >= poly_order+1)">>                                                                                 window_size     = 11U;
    Annotated<gr::Size_t, "polynomial order", Doc<"order of fitting polynomial">>                                                                                                      poly_order      = 4U;
    Annotated<gr::Size_t, "derivative order", Doc<"derivative order (0=smooth, 1=1st deriv, ...)">>                                                                                    deriv_order     = 0U;
    Annotated<algorithm::savitzky_golay::BoundaryPolicy, "boundary policy", Doc<"how a record's edges are extended: Reflect mirrors them, every other value repeats the edge sample">> boundary_policy = algorithm::savitzky_golay::BoundaryPolicy::Reflect;

    GR_MAKE_REFLECTABLE(SavitzkyGolayDataSetFilter, in, out, window_size, poly_order, deriv_order, boundary_policy);

private:
    std::vector<T> _coeffs;

    [[nodiscard]] algorithm::savitzky_golay::Config<T> buildConfig() const { return {.derivOrder = static_cast<std::size_t>(deriv_order), .delta = T{1}, .alignment = algorithm::savitzky_golay::Alignment::Centred, .boundaryPolicy = boundary_policy}; }

    void updateCoefficients() { _coeffs = algorithm::savitzky_golay::computeCoefficients<T>(static_cast<std::size_t>(window_size), static_cast<std::size_t>(poly_order), buildConfig()); }

public:
    void start() { updateCoefficients(); }

    void settingsChanged(const property_map& oldSettings, const property_map& newSettings) {
        if (gr::settings::changesValue(oldSettings, newSettings, "window_size") || gr::settings::changesValue(oldSettings, newSettings, "poly_order") || gr::settings::changesValue(oldSettings, newSettings, "deriv_order") || gr::settings::changesValue(oldSettings, newSettings, "boundary_policy")) {
            updateCoefficients();
        }
    }

    [[nodiscard]] DataSet<T> processOne(DataSet<T> input) {
        if (input.signal_values.empty() || _coeffs.empty()) {
            return input;
        }

        std::pmr::vector<T> filtered(input.signal_values.size(), input.get_allocator());
        algorithm::savitzky_golay::applyZeroPhase<T>(std::span<const T>(input.signal_values), std::span<T>(filtered), std::span<const T>(_coeffs), buildConfig());

        input.signal_values = std::move(filtered);
        return input;
    }
};

} // namespace gr::filter

#endif // GNURADIO_SAVITZKY_GOLAY_FILTER_HPP
