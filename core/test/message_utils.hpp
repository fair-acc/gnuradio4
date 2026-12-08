#ifndef CORE_TEST_MESSAGE_UTILS_HPP
#define CORE_TEST_MESSAGE_UTILS_HPP

#include <chrono>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include <boost/ut.hpp>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

namespace gr::testing {

using namespace boost::ut;
using namespace gr;

using namespace std::chrono_literals;

inline constexpr std::size_t               kDefaultMaxStallRounds = 5000UZ; // ~5 s of consecutive stalled 1 ms polls
inline constexpr std::chrono::milliseconds kDefaultWallClockCap   = 120s;

// how a blocking scheduler winds down to park; replies and notifications must arrive under every profile
enum class ParkProfile { standard, eager, late };

[[nodiscard]] inline property_map parkProfileSettings(ParkProfile profile) {
    constexpr gr::Size_t kWatchdogBeyondAnyWait = 600'000U; // ms: a watchdog bump must not rescue a lost wake-up within a test's wait
    switch (profile) {
    case ParkProfile::standard: return {{"watchdog_timeout", kWatchdogBeyondAnyWait}};
    case ParkProfile::eager: return {{"watchdog_timeout", kWatchdogBeyondAnyWait}, {"timeout_inactivity_count", gr::Size_t(0)}};
    case ParkProfile::late: return {{"watchdog_timeout", kWatchdogBeyondAnyWait}, {"timeout_inactivity_count", gr::Size_t(1'000)}, {"process_stream_to_message_ratio", gr::Size_t(4'096)}};
    }
    std::unreachable();
}

template<gr::scheduler::ExecutionPolicy policy, ParkProfile profile = ParkProfile::standard>
struct SchedulerSetup {
    static constexpr gr::scheduler::ExecutionPolicy value = policy;

    [[nodiscard]] static property_map settings() { return parkProfileSettings(profile); }
};

using BlockingSchedulerSetups = std::tuple<                                                        //
    SchedulerSetup<gr::scheduler::ExecutionPolicy::singleThreadedBlocking, ParkProfile::standard>, //
    SchedulerSetup<gr::scheduler::ExecutionPolicy::singleThreadedBlocking, ParkProfile::eager>,    //
    SchedulerSetup<gr::scheduler::ExecutionPolicy::singleThreadedBlocking, ParkProfile::late>,     //
    SchedulerSetup<gr::scheduler::ExecutionPolicy::multiThreadedBlocking, ParkProfile::standard>,  //
    SchedulerSetup<gr::scheduler::ExecutionPolicy::multiThreadedBlocking, ParkProfile::eager>,     //
    SchedulerSetup<gr::scheduler::ExecutionPolicy::multiThreadedBlocking, ParkProfile::late>>;

using SchedulerSetups = decltype(std::tuple_cat(std::tuple<SchedulerSetup<gr::scheduler::ExecutionPolicy::singleThreaded>, SchedulerSetup<gr::scheduler::ExecutionPolicy::multiThreaded>>{}, BlockingSchedulerSetups{}));

/// Sleeps the current thread until condition() is true or timeout
template<typename Condition>
bool awaitCondition(std::chrono::milliseconds timeout, Condition condition) {
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < timeout) {
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return false;
}

// Progress-aware: stalling of Graph::progress() (not wall-clock) is the give-up signal
// — immune to CPU starvation; `safetyCap` catches genuine deadlocks.
template<typename Scheduler, typename Condition>
bool awaitCondition(Scheduler& scheduler, Condition condition, //
    std::size_t maxStallRounds = kDefaultMaxStallRounds, std::chrono::milliseconds safetyCap = kDefaultWallClockCap) {
    const auto& progress    = scheduler.graph().progress();
    const auto  deadline    = std::chrono::steady_clock::now() + safetyCap;
    std::size_t lastSeen    = progress.value();
    std::size_t stallRounds = 0UZ;
    while (std::chrono::steady_clock::now() < deadline) {
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto current = progress.value();
        if (current == lastSeen) {
            if (++stallRounds >= maxStallRounds) {
                return false;
            }
        } else {
            lastSeen    = current;
            stallRounds = 0UZ;
        }
    }
    return false;
}

inline Message consumeFirstReply(gr::MsgPortIn& port) {
    ReaderSpanLike auto span = port.streamReader().get<SpanReleasePolicy::ProcessAll>(1UZ);
    Message             msg  = span[0];
    expect(span.consume(span.size()));
    return msg;
};

inline std::size_t getNReplyMessages(gr::MsgPortIn& port) { return port.streamReader().available(); };

inline std::vector<Message> consumeAllReplyMessages(gr::MsgPortIn& port, std::source_location sourceLocation = std::source_location::current()) {
    std::vector<Message> msgs;

    {
        ReaderSpanLike auto messages = port.streamReader().get();
        msgs                         = std::vector<Message>(messages.begin(), messages.end());
        const bool isConsumed        = messages.consume(messages.size());
        expect(isConsumed) << std::format("Can not consume reply messages. Requested at:{}:{}\n", sourceLocation.file_name(), sourceLocation.line());
    }
    return msgs;
};

template<typename Condition>
inline std::optional<Message> waitForReply(gr::MsgPortIn& fromGraph, Condition condition, std::chrono::milliseconds maxWaitTime = kDefaultWallClockCap) {
    auto startedAt = std::chrono::steady_clock::now();
    while (true) {
        auto messages = fromGraph.streamReader().get();
        auto it       = std::find_if(messages.begin(), messages.end(), condition);
        if (it != messages.end()) {
            return *it;
        }

        std::this_thread::sleep_for(1ms);
        if (std::chrono::steady_clock::now() - startedAt > maxWaitTime) {
            gr::log::error("msg dump for failed test (message count {}):", messages.size());
            for (auto& msg : messages) {
                gr::log::error("msg: .endpoint={} .hasData={}", gr::message::endpoint(msg), gr::message::data(msg).has_value());
            }
            return std::nullopt;
        }
    }
};

inline void expectReplyClientRequestID(const Message& reply, std::string_view expectedClientRequestID, std::source_location sourceLocation = std::source_location::current()) {
    const std::string_view actual = gr::message::clientRequestID(reply);
    expect(actual == expectedClientRequestID) << std::format("reply to '{}' (service '{}', endpoint '{}') carries clientRequestID '{}' instead of '{}' at {}:{}\n", expectedClientRequestID, gr::message::serviceName(reply), gr::message::endpoint(reply), actual, expectedClientRequestID, sourceLocation.file_name(), sourceLocation.line());
}

/// Sends a message, waits for its reply and validates it
///
/// A non-empty `clientRequestID` is also verified on the selected reply.
////// This is the preferred way to send a message in a test, as it handles steps
/// that can be either forgotten (like waiting) or that are just verbose boiler-plate
/// Condition can be a lambda, such as [] (const Message &reply) { return gr::message::endpoint(reply) == myendpoint; }
/// or pass a functor for convenience, like:  ReplyChecker{.expectedEndpoint = block::property::kSetting}
template<message::Command Cmd, typename Condition>
inline std::optional<Message> sendAndWaitForReply(auto& toPort, auto& fromPort, std::string_view serviceName, std::string_view endpoint, //
    property_map data, Condition condition, std::string_view clientRequestID = "", std::source_location sourceLocation = std::source_location::current()) {
    gr::emit<Cmd>(toPort, std::move(data), {.endpoint = endpoint, .serviceName = serviceName, .clientRequestID = clientRequestID});
    auto reply = waitForReply(fromPort, condition);
    expect(reply.has_value()) << std::format("Reply message not received. at {}:{}\n", sourceLocation.file_name(), sourceLocation.line());
    if (reply.has_value() && !clientRequestID.empty()) {
        expectReplyClientRequestID(*reply, clientRequestID, sourceLocation);
    }

    // consume every message so they dont' leak into the next test. The next test is resilient
    // but it makes debugging harder if we have old messages
    consumeAllReplyMessages(fromPort);

    return reply;
}

struct ReplyChecker {
    bool operator()(const Message& reply) const { return gr::message::endpoint(reply) == expectedEndpoint && gr::message::data(reply).has_value() == expectedHasData; }

    std::string_view expectedEndpoint;
    bool             expectedHasData = true;
};

inline std::string sendAndWaitMessageEmplaceBlock(gr::MsgPortOut& toGraph, gr::MsgPortIn& fromGraph, std::string type, property_map properties, std::string serviceName = "", std::string_view clientRequestID = "", std::source_location sourceLocation = std::source_location::current()) {
    auto reply = testing::sendAndWaitForReply<gr::message::Command::Set>(toGraph, fromGraph, serviceName, gr::scheduler::property::kEmplaceBlock, //
        {{gr::message::key::kType, std::move(type)}, {gr::message::key::kProperties, std::move(properties)}},                                     //
        ReplyChecker{.expectedEndpoint = gr::scheduler::property::kBlockEmplaced}, clientRequestID, sourceLocation);

    return gr::test::getValueOrFail<std::string>(gr::message::data(reply.value()).value().find_value("unique_name").value(), sourceLocation);
};

inline void sendAndWaitMessageEmplaceEdge(gr::MsgPortOut& toGraph, gr::MsgPortIn& fromGraph, std::string sourceBlock, std::string sourcePort, std::string destinationBlock, std::string destinationPort, std::string serviceName = "", std::string_view clientRequestID = "", std::source_location sourceLocation = std::source_location::current()) {
    gr::property_map data = {                                    //
        {gr::message::key::kSourceBlock, sourceBlock},           //
        {gr::message::key::kSourcePort, sourcePort},             //
        {gr::message::key::kDestinationBlock, destinationBlock}, //
        {gr::message::key::kDestinationPort, destinationPort},   //
        {gr::message::key::kMinBufferSize, gr::undefined_Size},  //
        {gr::message::key::kWeight, 0},                          //
        {gr::message::key::kEdgeName, "unnamed edge"}};
    testing::sendAndWaitForReply<gr::message::Command::Set>(toGraph, fromGraph, serviceName, gr::scheduler::property::kEmplaceEdge, data, //
        ReplyChecker{.expectedEndpoint = gr::scheduler::property::kEdgeEmplaced}, clientRequestID, sourceLocation);
};

} // namespace gr::testing

#endif // include guard
