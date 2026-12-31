#ifndef GNURADIO_BASIC_TEST_EVENT_COLLECTOR_HPP
#define GNURADIO_BASIC_TEST_EVENT_COLLECTOR_HPP

#include <boost/ut.hpp>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace gr::basic::test {

struct EventCollector : gr::Block<EventCollector> {
    gr::EventPortIn in;

    GR_MAKE_REFLECTABLE(EventCollector, in);

    std::mutex                    guard; // the test's thread reads while the scheduler runs
    std::vector<gr::property_map> events;

    gr::work::Status processBulk(gr::InputSpanLike auto& arrived) {
        const std::scoped_lock lock(guard);
        for (const gr::property_map_view& event : arrived) {
            events.emplace_back(event);
        }
        std::ignore = arrived.consume(arrived.size());
        return gr::work::Status::OK;
    }
};

/// `key` in the event's `user_data`, empty when it holds none
[[nodiscard]] inline std::string userText(const gr::property_map& event, std::string_view key) {
    const auto userData = event.find(gr::tag::kUserData.shortKey());
    const auto entries  = userData == event.end() ? std::nullopt : userData->second.get_if<gr::property_map>();
    return entries ? entries->value_or<std::string>(std::string(key), std::string{}) : std::string{};
}

/// what `collector` in `graph` has once `done` holds on it, or after 10 s; the graph is gone then
template<typename Done>
[[nodiscard]] std::vector<gr::property_map> eventsOnce(gr::Graph graph, EventCollector& collector, Done done) {
    using namespace boost::ut;
    gr::scheduler::Simple<> scheduler;
    expect(scheduler.exchange(std::move(graph)).has_value() >> fatal);
    std::thread running([&scheduler] { std::ignore = scheduler.runAndWait(); });
    const auto  isDone = [&] {
        const std::scoped_lock lock(collector.guard);
        return done(collector.events);
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!isDone() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    scheduler.requestStop();
    running.join();
    return std::move(collector.events);
}

} // namespace gr::basic::test

#endif // GNURADIO_BASIC_TEST_EVENT_COLLECTOR_HPP
