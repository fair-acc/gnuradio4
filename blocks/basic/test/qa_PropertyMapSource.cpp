#include <boost/ut.hpp>

#include <optional>
#include <string>

#include <gnuradio-4.0/basic/PropertyMapSource.hpp>

#include "EventCollector.hpp"

using namespace boost::ut;
using namespace gr::basic;
using namespace gr::basic::test;

namespace {

[[nodiscard]] gr::property_map caption(std::string text) { return {{std::string{gr::tag::kUserData.shortKey()}, gr::property_map{{"text", std::move(text)}}}}; }

} // namespace

const suite<"PropertyMapSource"> tests = [] {
    "the map set before the start is published once, and again each time it is set"_test = [] {
        gr::Graph graph;
        auto&     source    = graph.emplaceBlock<PropertyMapSource>({{"values", caption("first")}});
        auto&     collector = graph.emplaceBlock<EventCollector>();
        expect(fatal(graph.connect<"out", "in">(source, collector).has_value()));
        const auto published = eventsOnce(std::move(graph), collector, [&source, isSetAgain = false](const auto& events) mutable {
            if (events.size() == 1UZ && !isSetAgain) {
                isSetAgain  = true;
                std::ignore = source.settings().setStaged({{"values", caption("second")}});
            }
            return events.size() >= 2UZ;
        });
        expect(eq(published.size(), 2UZ) >> fatal) << "within 10 s";
        expect(eq(userText(published[0], "text"), std::string("first")));
        expect(eq(userText(published[1], "text"), std::string("second")));
    };

    "a map set while the output's payload pool is spent is published once the pool has room again"_test = [] {
        constexpr std::size_t        kChunkBytes = 64UZ; // smaller than any event, so each payload needs a chunk of its own
        gr::EventPortOut::BufferType ring(8UZ, 0UZ, kChunkBytes, 1UZ);
        PropertyMapSource            source;
        source.out.setBuffer(ring, source.out.buffer().tagBuffer);
        auto reader = ring.new_reader();

        const auto setAndWork = [&source](std::optional<std::string> text) {
            if (text) {
                source.values = caption(*text);
                source.settingsChanged({}, {{"values", source.values.value}});
            }
            auto span = source.out.tryReserve<gr::SpanReleasePolicy::ProcessNone>(1UZ);
            return source.processBulk(span);
        };

        expect(setAndWork("first") == gr::work::Status::OK);
        expect(setAndWork("other") == gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS) << "the first event holds the only chunk";
        {
            auto arrived = reader.get();
            expect(eq(arrived.size(), 1UZ) >> fatal);
            expect(eq(userText(gr::property_map(arrived[0]), "text"), std::string("first")));
            expect(arrived.consume(arrived.size()));
        }
        ring.houseKeeping(gr::HouseKeepDepth::Shallow);

        expect(setAndWork(std::nullopt) == gr::work::Status::OK);
        auto arrived = reader.get();
        expect(eq(arrived.size(), 1UZ) >> fatal);
        expect(eq(userText(gr::property_map(arrived[0]), "text"), std::string("other")));
        expect(arrived.consume(arrived.size()));
        expect(setAndWork(std::nullopt) == gr::work::Status::INSUFFICIENT_INPUT_ITEMS) << "published once";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
