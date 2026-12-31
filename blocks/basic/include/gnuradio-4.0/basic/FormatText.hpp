#ifndef GNURADIO_BASIC_FORMAT_TEXT_HPP
#define GNURADIO_BASIC_FORMAT_TEXT_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Port.hpp>

#include <format>
#include <optional>
#include <string>
#include <string_view>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::FormatText)

/// a string as written, a floating-point number in its shortest round-trip form, any other value through gr::pmt's formatter
[[nodiscard]] inline std::string writtenText(const gr::pmt::ValueView& value) {
    if (const std::optional<std::string_view> written = value.get_if<std::string_view>()) {
        return std::string{*written};
    }
    if (const double* number = value.get_if<double>()) {
        return std::format("{}", *number);
    }
    if (const float* number = value.get_if<float>()) {
        return std::format("{}", *number);
    }
    return std::format("{}", value);
}

struct FormatText : gr::Block<FormatText> {
    using Description = gr::Doc<R""(Writes `format` into the entry `text` of an event's `user_data`, e.g. a log record as a TextChart's caption.

- `{name}` takes the entry `name`; any other brace stays, so LaTeX needs no escaping;
- the event's other entries are kept.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kConstant, gr::BlockShape::rectangle>;

    gr::EventPortIn  in;
    gr::EventPortOut out;

    gr::Annotated<std::string, "format", gr::Visible, gr::Doc<"Markdown; `{name}` takes the entry `name`, any other brace stays, so LaTeX needs no escaping">> format = "{text}";

    GR_MAKE_REFLECTABLE(FormatText, in, out, format);

    gr::work::Status processBulk(gr::InputSpanLike auto& events, gr::OutputSpanLike auto& results) {
        const std::size_t nEvents   = std::min(events.size(), results.size());
        std::size_t       published = 0UZ;
        for (const gr::property_map_view& event : events | std::views::take(nEvents)) {
            gr::property_map                      formattedEvent{event};
            const auto                            userData = formattedEvent.find(gr::tag::kUserData.shortKey());
            const std::optional<gr::property_map> entries  = userData == formattedEvent.end() ? std::nullopt : userData->second.get_if<gr::property_map>();
            gr::property_map                      written  = entries ? gr::property_map{*entries} : gr::property_map{};
            written.insert_or_assign("text", formatted(format.value, written));
            formattedEvent.insert_or_assign(gr::tag::kUserData.shortKey(), std::move(written));
            if (!gr::emit(results, published, gr::property_map_view{formattedEvent})) {
                break; // the output's payload pool is spent: the rest waits for the next call
            }
            ++published;
        }
        std::ignore = events.consume(published);
        results.publish(published);
        return published < nEvents ? gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS : gr::work::Status::OK;
    }

    /// `pattern` with each `{name}` replaced by the entry `name`, as writtenText() writes it
    [[nodiscard]] static std::string formatted(std::string_view pattern, const gr::property_map& entries) {
        std::string text;
        std::size_t at = 0UZ;
        while (at < pattern.size()) {
            const std::size_t brace = pattern.find('{', at);
            text.append(pattern.substr(at, brace - at));
            if (brace == std::string_view::npos) {
                break;
            }
            const std::size_t close = pattern.find('}', brace);
            const auto        entry = close == std::string_view::npos ? entries.end() : entries.find(pattern.substr(brace + 1UZ, close - brace - 1UZ));
            if (entry == entries.end()) {
                text.push_back('{');
                at = brace + 1UZ;
                continue;
            }
            text.append(writtenText(entry->second));
            at = close + 1UZ;
        }
        return text;
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_FORMAT_TEXT_HPP
