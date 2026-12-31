#ifndef GNURADIO_BASIC_LOG_SOURCE_HPP
#define GNURADIO_BASIC_LOG_SOURCE_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>

#include <cstdint>
#include <ranges>
#include <string>
#include <vector>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::LogSource)

struct LogSource : gr::Block<LogSource> {
    using Description = gr::Doc<R""(Publishes the log records written since the last clock tick as events.

| `user_data` entry   | value                      |
| ------------------- | -------------------------- |
| `log_level`         | the record's level         |
| `log_message`       | its text                   |
| `log_location`      | the source file it is from |
| `log_location_line` | the line there             |

It reads `gr::log::history()`, the latest 256 records since its first use, at the latest when the first LogSource starts.
At most 64 records go out per tick, so a block that logs per event cannot run away.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kConstant, gr::BlockShape::source>;

    static constexpr std::size_t kMaxRecordsPerTick = 64UZ;

    gr::PortIn<std::uint8_t> clk;
    gr::EventPortOut         out;

    gr::Annotated<gr::log::Level, "min level", gr::Visible, gr::Doc<"the least severe level published">> min_level = gr::log::Level::info;

    GR_MAKE_REFLECTABLE(LogSource, clk, out, min_level);

    std::uint64_t                   _position = 0U; // records of the history already read
    std::vector<gr::log::LogRecord> _fresh;         // of one tick

    void start() {
        std::ignore = gr::log::history(); // in front of the active backend before this graph writes a record
        _fresh.reserve(kMaxRecordsPerTick);
    }

    gr::work::Status processBulk(gr::InputSpanLike auto& ticks, gr::OutputSpanLike auto& events) {
        std::ignore = ticks.consume(ticks.size());
        _fresh.clear();
        const std::uint64_t stored    = gr::log::history().recordsAfter(_position, std::min(kMaxRecordsPerTick, events.size()), [](const gr::log::LogRecord& record, void* fresh) noexcept { static_cast<std::vector<gr::log::LogRecord>*>(fresh)->push_back(record); }, &_fresh);
        std::size_t         published = 0UZ;
        _position                     = stored;
        for (const auto& [index, record] : std::views::zip(std::views::iota(0UZ), _fresh)) {
            if (record.level > min_level.value) {
                continue;
            }
            const gr::property_map userData{{"log_level", std::string{gr::meta::enumName(record.level).value_or("")}}, {"log_message", std::string{record.text, record.textLength}}, //
                {"log_location", std::string{record.location, record.locationLength}}, {"log_location_line", record.line}};
            if (!gr::emit(events, published, gr::property_map_view{gr::property_map{{std::string{gr::tag::kUserData.shortKey()}, userData}}})) {
                _position = stored - (_fresh.size() - index); // the output's payload pool is spent: read again at the next tick
                break;
            }
            ++published;
        }
        events.publish(published);
        return gr::work::Status::OK;
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_LOG_SOURCE_HPP
