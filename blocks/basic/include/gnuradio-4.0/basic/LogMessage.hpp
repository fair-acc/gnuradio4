#ifndef GNURADIO_BASIC_LOG_MESSAGE_HPP
#define GNURADIO_BASIC_LOG_MESSAGE_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Logger.hpp>

#include <chrono>
#include <cstdint>
#include <source_location>
#include <string>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::LogMessage)

struct LogMessage : gr::Block<LogMessage> {
    using Description = gr::Doc<R""(Logs `message` at `level` each time `emit` is set true, e.g. by a toolbar trigger.

- it logs in every build type;
- a fatal level logs as a failure, so a button never aborts the application.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kSinglePulse, gr::BlockShape::sink>;

    gr::PortIn<std::uint8_t> clk;

    gr::Annotated<gr::log::Level, "level", gr::Visible>                                 level   = gr::log::Level::info;
    gr::Annotated<std::string, "message", gr::Visible>                                  message = "a message";
    gr::Annotated<bool, "emit", gr::Doc<"true logs once; saved true, it logs at load">> emit    = false;

    GR_MAKE_REFLECTABLE(LogMessage, clk, level, message, emit);

    gr::work::Status processBulk(gr::InputSpanLike auto& ticks) {
        std::ignore = ticks.consume(ticks.size());
        return gr::work::Status::OK;
    }

    void settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& newSettings) {
        if (!newSettings.contains("emit") || !emit.value) {
            return;
        }
        emit = false;
        // gr::log::info and less severe calls compile out of release builds, but a record an operator asks for must arrive in every build
        const std::source_location here        = std::source_location::current();
        const gr::log::Level       recordLevel = level.value == gr::log::Level::fatal ? gr::log::Level::failure : level.value;
        const auto                 sinceEpoch  = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch());
        gr::log::LogRecord         record{.level = recordLevel, .line = here.line(), .timestampNanos = static_cast<std::uint64_t>(sinceEpoch.count())};
        record.textTruncated     = gr::log::storeBounded(record.text, record.textLength, message.value);
        record.locationTruncated = gr::log::storeBounded(record.location, record.locationLength, here.file_name());
        std::ignore              = gr::log::activeBackend().publish(record);
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_LOG_MESSAGE_HPP
