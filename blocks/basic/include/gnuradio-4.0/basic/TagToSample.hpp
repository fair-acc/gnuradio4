#ifndef GNURADIO_BASIC_TAG_TO_SAMPLE_HPP
#define GNURADIO_BASIC_TAG_TO_SAMPLE_HPP

#include <string>
#include <string_view>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::TagToSample, [T], [float])

template<typename T>
struct TagToSample : gr::Block<TagToSample<T>> {
    using Description = gr::Doc<"Outputs the value of the latest input tag entry named by key_filter, a number or numeric string, on every sample until the next such tag.">;
    using Icon        = gr::BlockIcon<gr::glyph::kTag>;

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    std::string key_filter = "tag_id";

    GR_MAKE_REFLECTABLE(TagToSample, in, out, key_filter);

    T _currentValue = T(0);

    T processOne(T) noexcept {
        if (this->inputTagsPresent()) {
            const gr::property_map& tagMap = this->mergedInputTag().map;
            if (const auto it = tagMap.find(key_filter); it != tagMap.end()) {
                const gr::pmt::Value& value  = it->second;
                const auto            parsed = value.is_string() ? gr::pmt::convert_safely<T>(std::string(value.value_or(std::string_view{}))) : gr::pmt::convert_safely<T>(value);
                _currentValue                = parsed.value_or(_currentValue);
            }
        }
        return _currentValue;
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_TAG_TO_SAMPLE_HPP
