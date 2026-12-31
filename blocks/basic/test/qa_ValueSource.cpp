#include <boost/ut.hpp>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/ValueSource.hpp>

using namespace boost::ut;
using namespace gr::basic;

namespace {

struct SampleCollector : gr::Block<SampleCollector> {
    gr::PortIn<float, gr::Async> in;

    GR_MAKE_REFLECTABLE(SampleCollector, in);

    std::mutex                    guard; // the test's thread reads while the scheduler runs
    std::vector<float>            samples;
    std::vector<gr::property_map> tags;

    gr::work::Status processBulk(gr::InputSpanLike auto& arrived) {
        const std::scoped_lock lock(guard);
        for (const auto& tag : arrived.rawTags()) {
            tags.emplace_back(gr::Tag(tag).map);
        }
        samples.insert(samples.end(), arrived.begin(), arrived.end());
        std::ignore = arrived.consume(arrived.size());
        return gr::work::Status::OK;
    }

    [[nodiscard]] bool holds(std::size_t nSamples) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                const std::scoped_lock lock(guard);
                if (samples.size() >= nSamples) {
                    return true;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return false;
    }
};

[[nodiscard]] std::uint64_t wallClockNs() { return gr::settings::convertTimePointToUint64Ns(std::chrono::system_clock::now()); }

} // namespace

const suite<"ValueSource"> valueSourceTests = [] {
    "each Set publishes one dated sample with the value, and no Set publishes none"_test = [] {
        gr::Graph graph;
        auto&     source = graph.emplaceBlock<ValueSource<float>>({{"name", "range"}});
        auto&     unset  = graph.emplaceBlock<ValueSource<float>>();
        auto&     sink   = graph.emplaceBlock<SampleCollector>();
        auto&     empty  = graph.emplaceBlock<SampleCollector>();
        expect(fatal(graph.connect<"out", "in">(source, sink).has_value()));
        expect(fatal(graph.connect<"out", "in">(unset, empty).has_value()));

        gr::scheduler::Simple<> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value() >> fatal);
        std::thread         running([&scheduler] { std::ignore = scheduler.runAndWait(); });
        const std::uint64_t before    = wallClockNs();
        const auto          setValues = std::vector<float>{1.5f, 2.5f, 2.5f};
        for (std::size_t i = 0UZ; i < setValues.size(); ++i) {
            expect(source.settings().setStaged({{"value", setValues[i]}}).empty());
            expect(sink.holds(i + 1UZ)) << "sample" << i;
        }
        const std::uint64_t after = wallClockNs();
        scheduler.requestStop();
        running.join();

        expect(sink.samples == setValues);
        expect(empty.samples.empty()) << "never set";
        expect(eq(sink.tags.size(), setValues.size()) >> fatal);
        for (const gr::property_map& tagMap : sink.tags) {
            expect(eq(tagMap.value_or<std::string>(std::string(gr::tag::kTriggerName.key()), std::string{}), std::string("range")));
            const auto time = tagMap.value_or<std::uint64_t>(std::string(gr::tag::kTriggerTime.key()), 0UZ);
            expect(ge(time, before) and le(time, after));
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
