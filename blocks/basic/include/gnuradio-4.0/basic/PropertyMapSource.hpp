#ifndef GNURADIO_BASIC_PROPERTY_MAP_SOURCE_HPP
#define GNURADIO_BASIC_PROPERTY_MAP_SOURCE_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Port.hpp>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::PropertyMapSource)

struct PropertyMapSource : gr::Block<PropertyMapSource> {
    using Description = gr::Doc<"Publishes its `values` map as one event each time it is set, e.g. `{user_data: {text: ...}}`, a chart's caption.">;
    using Icon        = gr::BlockIcon<gr::glyph::kConstant, gr::BlockShape::source>;

    gr::EventPortOut out;

    gr::Annotated<gr::property_map, "values", gr::Doc<"the map published; each Set publishes it">> values;

    GR_MAKE_REFLECTABLE(PropertyMapSource, out, values);

    bool _isPending = false;

    gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        if (!_isPending || outSpan.empty()) {
            outSpan.publish(0UZ);
            return gr::work::Status::INSUFFICIENT_INPUT_ITEMS; // nothing set: lets the scheduler idle, as ValueSource does
        }
        const auto emitted = gr::emit(outSpan, 0UZ, gr::property_map_view{values.value});
        outSpan.publish(emitted ? 1UZ : 0UZ);
        _isPending = !emitted; // the output's payload pool is spent: published on a later call
        return emitted ? gr::work::Status::OK : gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS;
    }

    void settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& newSettings) { _isPending = _isPending || newSettings.contains("values"); }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_PROPERTY_MAP_SOURCE_HPP
