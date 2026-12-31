#ifndef GNURADIO_BASIC_VALUE_SOURCE_HPP
#define GNURADIO_BASIC_VALUE_SOURCE_HPP

#include <chrono>
#include <optional>
#include <string>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Tag.hpp>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::ValueSource, [T], [ float, double ])

template<typename T>
struct ValueSource : gr::Block<ValueSource<T>> {
    using Description = gr::Doc<"Publishes its `value` setting as one asynchronous sample each time it is set, dated by the wall clock at publication, e.g. a chart's dragged range sent by message">;
    using Icon        = gr::BlockIcon<gr::glyph::kConstant, gr::BlockShape::source>;

    gr::PortOut<T, gr::Async> out;

    gr::Annotated<T, "value", gr::Doc<"the last value set; each Set publishes it">> value = T{};

    GR_MAKE_REFLECTABLE(ValueSource, out, value);

    std::optional<T> _pending;

    gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        if (!_pending || outSpan.empty()) {
            outSpan.publish(0UZ);
            return gr::work::Status::INSUFFICIENT_INPUT_ITEMS; // nothing set: lets the scheduler idle, as ClockSource does
        }
        const auto nowNs = gr::settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
        outSpan[0UZ]     = *_pending;
        outSpan.publishTag(gr::property_map{{std::string(gr::tag::kTriggerName.key()), std::string(this->name.value)}, {std::string(gr::tag::kTriggerTime.key()), nowNs}, {std::string(gr::tag::kTriggerOffset.key()), 0.f}}, 0UZ);
        outSpan.publish(1UZ);
        _pending.reset();
        return gr::work::Status::OK;
    }

    void settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& newSettings) {
        if (newSettings.contains("value")) {
            _pending = value.value;
        }
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_VALUE_SOURCE_HPP
