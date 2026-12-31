#ifndef GNURADIO_BASIC_STRIDED_WINDOW_HPP
#define GNURADIO_BASIC_STRIDED_WINDOW_HPP

#include <algorithm>
#include <span>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::StridedWindow, [T], [float])

template<typename T>
struct StridedWindow : gr::Block<StridedWindow<T>, gr::Resampling<1U, 1U, false>, gr::Stride<0U, false>, gr::Framing> {
    using Description = gr::Doc<"Forwards a contiguous window of input_chunk_size samples every stride samples, for the FFT block, which has no Stride. An FFT behind it whose fft_size is not set takes the window's size, and a new size, at the first sample of a window. Skipped samples are consumed incrementally, so a fast stream drains cheaply.">;
    using Icon        = gr::BlockIcon<gr::glyph::kDownsample>;

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(StridedWindow, in, out);

    void settingsChanged(const gr::property_map& oldSettings, const gr::property_map& newSettings, gr::property_map& forwardSettings) {
        if (gr::settings::changesValue(oldSettings, newSettings, "input_chunk_size")) {
            this->output_chunk_size = this->input_chunk_size;
            forwardSettings.insert_or_assign(std::pmr::string("fft_size"), static_cast<gr::Size_t>(this->input_chunk_size));
        }
    }

    [[nodiscard]] gr::work::Status processBulk(std::span<const T> input, std::span<T> output) const noexcept {
        std::copy_n(input.begin(), std::min(input.size(), output.size()), output.begin());
        return gr::work::Status::OK;
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_STRIDED_WINDOW_HPP
