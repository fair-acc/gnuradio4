#include "EventCollector.hpp"

#include <boost/ut.hpp>

#include <gnuradio-4.0/basic/ClockSource.hpp>
#include <gnuradio-4.0/basic/LogMessage.hpp>
#include <gnuradio-4.0/basic/LogSource.hpp>

#include <algorithm>
#include <format>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

using namespace boost::ut;
using namespace gr::basic;
using namespace gr::basic::test;

const suite<"LogSource"> tests = [] {
    std::ignore = gr::log::history(); // as an application does, before any graph logs

    "a LogMessage set to emit logs once, and a LogSource publishes that record, but none below its min_level"_test = [] {
        gr::Graph graph;
        auto&     clock     = graph.emplaceBlock<gr::basic::DefaultClockSource>({{"sample_rate", 50.f}, {"chunk_size", gr::Size_t{1U}}});
        auto&     message   = graph.emplaceBlock<LogMessage>({{"level", std::string("warning")}, {"message", std::string("coolant low")}, {"emit", true}});
        auto&     records   = graph.emplaceBlock<LogSource>({{"min_level", std::string("warning")}});
        auto&     collector = graph.emplaceBlock<EventCollector>();
        expect(fatal(graph.connect<"out", "clk">(clock, message).has_value()));
        expect(fatal(graph.connect<"out", "clk">(clock, records).has_value()));
        expect(fatal(graph.connect<"out", "in">(records, collector).has_value()));
        gr::log::info("below the min_level");
        gr::log::warning("the last record");
        const auto count     = [](const auto& events, std::string_view text) { return std::ranges::count_if(events, [text](const gr::property_map& event) { return userText(event, "log_message") == text; }); };
        const auto published = eventsOnce(std::move(graph), collector, [&](const auto& events) { return count(events, "the last record") > 0 && count(events, "coolant low") > 0; });
        expect(eq(count(published, "coolant low"), 1)) << "emit logs once";
        expect(eq(count(published, "below the min_level"), 0));
        const auto warned = std::ranges::find_if(published, [](const gr::property_map& event) { return userText(event, "log_message") == "coolant low"; });
        expect((warned != published.end()) >> fatal) << "published within 10 s";
        expect(eq(userText(*warned, "log_level"), std::string("warning")));
    };

    "more records than one tick publishes follow with the next ticks, each once and in order"_test = [] {
        constexpr std::size_t kRecords = 2UZ * LogSource::kMaxRecordsPerTick + 10UZ;
        for (std::size_t k = 0UZ; k < kRecords; ++k) {
            gr::log::warning("record {}", k);
        }
        gr::Graph graph;
        auto&     clock     = graph.emplaceBlock<gr::basic::DefaultClockSource>({{"sample_rate", 50.f}, {"chunk_size", gr::Size_t{1U}}});
        auto&     records   = graph.emplaceBlock<LogSource>({{"min_level", std::string("warning")}});
        auto&     collector = graph.emplaceBlock<EventCollector>();
        expect(fatal(graph.connect<"out", "clk">(clock, records).has_value()));
        expect(fatal(graph.connect<"out", "in">(records, collector).has_value()));
        const auto numbered  = [](const auto& events) { return events | std::views::transform([](const gr::property_map& event) { return userText(event, "log_message"); }) | std::views::filter([](const std::string& text) { return text.starts_with("record "); }) | std::ranges::to<std::vector>(); };
        const auto published = eventsOnce(std::move(graph), collector, [&](const auto& events) { return numbered(events).size() >= kRecords; });
        const auto expected  = std::views::iota(0UZ, kRecords) | std::views::transform([](std::size_t k) { return std::format("record {}", k); }) | std::ranges::to<std::vector>();
        expect(numbered(published) == expected);
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
