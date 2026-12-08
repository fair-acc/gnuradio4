#include <boost/ut.hpp>

#include "message_utils.hpp"

#include "gnuradio-4.0/Block.hpp"
#include "gnuradio-4.0/Message.hpp"
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/ClockSource.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <magic_enum.hpp>
#include <magic_enum_utility.hpp>

#include <optional>
#include <thread>

#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

using namespace std::chrono_literals;
using namespace std::string_literals;

using namespace gr::message;

namespace gr::testing {

template<typename T>
struct TestBlock : public gr::Block<TestBlock<T>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out{};
    T              factor = static_cast<T>(1.0f);

    GR_MAKE_REFLECTABLE(TestBlock, in, out, factor);

    void settingsChanged(const property_map& /* oldSettings */, const property_map& newSettings) {
        if (newSettings.contains("factor")) {
            this->notifyListeners("Settings", {{"factor", newSettings.find_value("factor").value()}});
            // notifies only subscribed listeners
        }
    }

    std::optional<Message> unmatchedPropertyHandler(std::string_view propertyName, Message msg) {
        std::println("called Block's {} unmatchedPropertyHandler({}, {})", this->name, propertyName, msg);
        if (msg.endpoint == "Unknown") {
            // special case for the unit-test to mimic unknown properties
            return std::nullopt;
        }

        if (msg.endpoint == "CustomEndpoint") {
            emit(this->msgOut, property_map{{"key", "testReplyData"}}, {.endpoint = "custom_reply_kind", .serviceName = ""});
            return std::nullopt;
        }

        throw gr::exception(std::format("Blocks {} unsupported property in unmatchedPropertyHandler({}, {})", this->name, propertyName, msg));
    }

    [[nodiscard]] constexpr auto processOne(T a) const noexcept { return a * factor; }
};

template<typename T>
struct ChattySource : public gr::Block<ChattySource<T>> {
    using Description = Doc<"emits one message per work() call">;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(ChattySource, out);

    gr::work::Status processBulk(gr::OutputSpanLike auto& output) noexcept {
        std::ranges::fill(output, T{});
        output.publish(output.size());
        this->emitMessage("chatter", {});
        return gr::work::Status::OK;
    }
};

template<typename T>
struct IoThreadSettingsSource : public gr::Block<IoThreadSettingsSource<T>> {
    using Description = Doc<"applies its settings from its own IO thread, like the audio and SDR sources">;
    gr::PortOut<T>                      out;
    gr::Annotated<float, "sample_rate"> sample_rate = 96000.f;

    GR_MAKE_REFLECTABLE(IoThreadSettingsSource, out, sample_rate);

    bool                          toggleFromIoThread = true;
    gr::thread_pool::PooledIoTask _ioTask;

    void start() {
        if (toggleFromIoThread) {
            _ioTask.start([this] { toggleSampleRateUntilStopped(); });
        }
    }

    void stop() { std::ignore = _ioTask.stopAndJoin(); }

    gr::work::Result work(std::size_t requestedWork = std::numeric_limits<std::size_t>::max(), [[maybe_unused]] gr::device::DeviceContext& computeBackend = gr::device::hostBackend()) noexcept {
        if (!gr::lifecycle::isActive(this->state())) {
            return {requestedWork, 0UZ, gr::work::Status::DONE};
        }
        return {requestedWork, 0UZ, gr::work::Status::OK};
    }

    void applyFromThisThread(float sampleRate) {
        std::ignore = this->settings().setStaged({{"sample_rate", sampleRate}});
        this->applyChangedSettings();
    }

    void toggleSampleRateUntilStopped() {
        constexpr auto kApplyPeriod = 100us; // a device thread applies at its hardware rate; a bare yield() starved the message thread of the settings lock
        for (bool fallback = true; gr::lifecycle::isActive(this->state()); fallback = !fallback) {
            applyFromThisThread(fallback ? 44100.f : 96000.f);
            std::this_thread::sleep_for(kApplyPeriod);
        }
    }
};

template<typename T>
struct BusySink : public gr::Block<BusySink<T>> {
    using Description = Doc<"stays inside its first processOne() until released, so its message port goes unread meanwhile">;
    gr::PortIn<T> in;

    GR_MAKE_REFLECTABLE(BusySink, in);

    bool                      busy     = false;
    bool                      released = false;
    std::chrono::milliseconds maxBusy  = 20s; // a test that never releases it fails instead of hanging

    void processOne(T) noexcept {
        if (gr::atomic_ref(released).load_acquire()) {
            return;
        }
        gr::atomic_ref(busy).store_release(true);
        const auto deadline = std::chrono::steady_clock::now() + maxBusy;
        while (!gr::atomic_ref(released).load_acquire() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        gr::atomic_ref(released).store_release(true);
    }
};

} // namespace gr::testing

template<typename T>
struct ProcessMessageStdSpanBlock : gr::Block<ProcessMessageStdSpanBlock<T>> {
    gr::PortIn<T> in;

    T processOne(T) { return {}; }

    void processMessages(gr::MsgPortInBuiltin&, std::span<const gr::Message>) {}
};

static_assert(gr::traits::block::can_processMessagesForPortReaderSpan<ProcessMessageStdSpanBlock<int>, gr::MsgPortInBuiltin>);
static_assert(gr::traits::block::can_processMessagesForPortStdSpan<ProcessMessageStdSpanBlock<int>, gr::MsgPortInBuiltin>);

template<typename T>
struct ProcessMessageReaderSpanBlock : gr::Block<ProcessMessageReaderSpanBlock<T>> {
    gr::PortIn<T> in;

    T processOne(T) { return {}; }

    void processMessages(gr::MsgPortInBuiltin&, gr::ReaderSpanLike auto) {}
};

static_assert(gr::traits::block::can_processMessagesForPortReaderSpan<ProcessMessageReaderSpanBlock<int>, gr::MsgPortInBuiltin>);
static_assert(!gr::traits::block::can_processMessagesForPortStdSpan<ProcessMessageReaderSpanBlock<int>, gr::MsgPortInBuiltin>);

using namespace boost::ut;
using namespace gr;

const boost::ut::suite MessagesTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::test;

    "Block<T>-level message tests"_test = [] {
        using namespace gr::testing;
        using enum gr::message::Command;

        "Block<T>-level heartbeat tests"_test = [] {
            gr::MsgPortOut toBlock;
            TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
            gr::MsgPortIn  fromBlock;

            expect(toBlock.connect(unitTestBlock.msgIn).has_value());
            expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

            "w/o explicit serviceName"_test = [&] {
                emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kHeartbeat, .serviceName = "", .clientRequestID = "Heartbeat#set"});
                unitTestBlock.processScheduledMessages();

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive heartbeat reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "Heartbeat#set");
                expect(eq(reply.endpoint, std::string(block::property::kHeartbeat)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("heartbeat"));
            };

            "w/ explicit serviceName = unique_name"_test = [&] {
                emit<Get>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kHeartbeat, .serviceName = unitTestBlock.unique_name, .clientRequestID = "client#42"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive heartbeat reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "client#42");
                expect(eq(reply.endpoint, std::string(block::property::kHeartbeat)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("heartbeat"));
            };

            "subscription"_test = [&] {
                emit<Subscribe>(toBlock, {}, {.endpoint = block::property::kHeartbeat, .serviceName = unitTestBlock.unique_name, .clientRequestID = "client#42"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive reply";

                // trigger any message action
                emit<Get>(toBlock, {}, {.endpoint = "Unknown", .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "should receive heartbeat";
                const Message heartbeat1 = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(heartbeat1, "client#42");
                expect(heartbeat1.cmd == Notify) << std::format("mismatch between heartbeat1.cmd = {} and expected {} command", heartbeat1.cmd, Notify);
                expect(eq(heartbeat1.endpoint, std::string(block::property::kHeartbeat)));
                expect(heartbeat1.data.has_value());
                expect(heartbeat1.data.value().contains("heartbeat"));

                // unsubscribe
                emit<Unsubscribe>(toBlock, {}, {.endpoint = block::property::kHeartbeat, .serviceName = "", .clientRequestID = "client#42"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "should receive heartbeat";
                const Message heartbeat2 = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(heartbeat2, "client#42");
                expect(heartbeat2.cmd == Notify) << std::format("mismatch between heartbeat2.cmd = {} and expected {} command", heartbeat2.cmd, Notify);
                expect(eq(heartbeat2.endpoint, std::string(block::property::kHeartbeat)));
                expect(heartbeat2.data.has_value());
                expect(heartbeat2.data.value().contains("heartbeat"));

                emit<Get>(toBlock, {}, {.endpoint = "Unknown", .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive heartbeat";
            };
        };

        "Block<T>-level echo tests"_test = [] {
            gr::MsgPortOut toBlock;
            TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
            gr::MsgPortIn  fromBlock;

            expect(toBlock.connect(unitTestBlock.msgIn).has_value());
            expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

            "w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = "", .clientRequestID = "Echo#set"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "Echo#set");
                expect(eq(reply.endpoint, std::string(block::property::kEcho)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("myKey"));
            };

            "w/ explicit serviceName = unique_name"_test = [&] {
                emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = unitTestBlock.unique_name, .clientRequestID = "client#42"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "client#42");
                expect(eq(reply.endpoint, std::string(block::property::kEcho)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("myKey"));
            };

            "w/ explicit serviceName = name"_test = [&] {
                emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = unitTestBlock.name, .clientRequestID = "client#42"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "client#42");
                expect(eq(reply.endpoint, std::string(block::property::kEcho)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("myKey"));
            };

            "w/ explicit serviceName = <unknown>"_test = [&] {
                emit<Set>(toBlock, {}, {.endpoint = block::property::kEcho, .serviceName = "<unknown>"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive reply message for unknown/mismatching service";
            };

            "w/ unknown endpoint"_test = [&] {
                emit<Set>(toBlock, {}, {.endpoint = "Unknown", .serviceName = unitTestBlock.name});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive reply message for unknown property";
            };

            "w/ unknown command"_test = [&] {
                emit<Get>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = "", .clientRequestID = "client#42"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "client#42");
                expect(eq(reply.endpoint, std::string(block::property::kEcho)));
                expect(!reply.data.has_value());
            };
        };

        "a reply that finds msgOut full is dropped and counted, and replies flow again once a reader drains it"_test = [] {
            gr::MsgPortOut toBlock;
            TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
            gr::MsgPortIn  neverReadUntilDrained;
            expect(toBlock.connect(unitTestBlock.msgIn).has_value());
            expect(unitTestBlock.msgOut.connect(neverReadUntilDrained).has_value());

            const std::size_t     freeReplySlots = unitTestBlock.msgOut.streamWriter().available();
            constexpr std::size_t kOverflow      = 5UZ;
            const auto            echo           = [&] {
                emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = "", .clientRequestID = "Echo#overflow"});
                unitTestBlock.processScheduledMessages();
            };
            for (std::size_t request = 0UZ; request < freeReplySlots + kOverflow; ++request) {
                echo();
            }
            expect(eq(getNReplyMessages(neverReadUntilDrained), freeReplySlots));
            expect(eq(unitTestBlock._repliesDroppedOnFullMsgOut, kOverflow));

            const std::vector<Message> delivered = consumeAllReplyMessages(neverReadUntilDrained);
            expect(eq(delivered.size(), freeReplySlots));
            for (const Message& reply : delivered) {
                gr::testing::expectReplyClientRequestID(reply, "Echo#overflow");
            }
            echo();
            expect(eq(getNReplyMessages(neverReadUntilDrained), 1UZ)) << "a drained msgOut takes replies again";
            gr::testing::expectReplyClientRequestID(consumeFirstReply(neverReadUntilDrained), "Echo#overflow");
            expect(eq(unitTestBlock._repliesDroppedOnFullMsgOut, kOverflow));
        };

        "Block<T>-level lifecycle::State tests"_test = [] {
            gr::MsgPortOut toBlock;
            TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
            gr::MsgPortIn  fromBlock;

            expect(toBlock.connect(unitTestBlock.msgIn).has_value());
            expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

            "get - state"_test = [&] {
                emit<Get>(toBlock, {}, {.endpoint = block::property::kLifeCycleState, .serviceName = "", .clientRequestID = "client#42"});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "client#42");
                expect(eq(reply.endpoint, std::string(block::property::kLifeCycleState)));
                expect(reply.data.has_value());
            };

            "set - state"_test = [&] {
                emit<Set>(toBlock, {{"state", "INITIALISED"}}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive a reply";
                expect(unitTestBlock.state() == lifecycle::State::INITIALISED);
            };

            "set - state - error cases"_test = [&] {
<<<<<<< HEAD
                emit<Set>(toBlock, {}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {}, {.endpoint = block::property::kLifeCycleState, .serviceName = "", .clientRequestID = "LifecycleState#missing-state"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)
                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "should have one error (missing set data)";
                gr::testing::expectReplyClientRequestID(consumeFirstReply(fromBlock), "LifecycleState#missing-state");
                expect(unitTestBlock.state() == lifecycle::State::INITIALISED);

<<<<<<< HEAD
                emit<Set>(toBlock, {{"MisSpelledStateKey", "INITIALISED"}}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{"MisSpelledStateKey", "INITIALISED"}}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{"MisSpelledStateKey", "INITIALISED"}}, {.endpoint = block::property::kLifeCycleState, .serviceName = "", .clientRequestID = "LifecycleState#misspelled-key"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)
                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "should have one error (unknown key)";
                gr::testing::expectReplyClientRequestID(consumeFirstReply(fromBlock), "LifecycleState#misspelled-key");
                expect(unitTestBlock.state() == lifecycle::State::INITIALISED);

<<<<<<< HEAD
                emit<Set>(toBlock, {{"state", "UNKNOWN_STATE"}}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{"state", "UNKNOWN_STATE"}}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{"state", "UNKNOWN_STATE"}}, {.endpoint = block::property::kLifeCycleState, .serviceName = "", .clientRequestID = "LifecycleState#unknown-state"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)
                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "should have one error";
                gr::testing::expectReplyClientRequestID(consumeFirstReply(fromBlock), "LifecycleState#unknown-state");
                expect(unitTestBlock.state() == lifecycle::State::INITIALISED);

<<<<<<< HEAD
                emit<Set>(toBlock, {{"state", 6}}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{"state", 6}}, {.endpoint = block::property::kLifeCycleState, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{"state", 6}}, {.endpoint = block::property::kLifeCycleState, .serviceName = "", .clientRequestID = "LifecycleState#non-string-state"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)
                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "should have one error";
                gr::testing::expectReplyClientRequestID(consumeFirstReply(fromBlock), "LifecycleState#non-string-state");
                expect(unitTestBlock.state() == lifecycle::State::INITIALISED);
            };
        };

        "Block<T>-level (staged) settings tests"_test = [] {
            gr::MsgPortOut toBlock;
            TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
            std::ignore = unitTestBlock.settings().applyStagedParameters(); // call manually (N.B. normally initialised by Graph/Scheduler)
            gr::MsgPortIn fromBlock;

            expect(toBlock.connect(unitTestBlock.msgIn).has_value());
            expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

            "get - Settings"_test = [&] {
<<<<<<< HEAD
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSetting, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSetting, .serviceName = "", .clientRequestID = "Settings#get"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(reply, "Settings#get");
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                expect(eq(reply.endpoint, std::string(block::property::kSetting)));
                expect(reply.data.has_value());
                expect(!reply.data.value().empty());
                expect(reply.data.value().contains("factor"));
                expect(eq(1, gr::test::get_value_or_fail<int>(reply.data.value().find_value("factor").value())));
            };

            "get - StagedSettings"_test = [&] {
<<<<<<< HEAD
                emit<Get>(toBlock, {}, {.endpoint = block::property::kStagedSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Get>(toBlock, {}, {.endpoint = block::property::kStagedSetting, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Get>(toBlock, {}, {.endpoint = block::property::kStagedSetting, .serviceName = "", .clientRequestID = "StagedSettings#get"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive staged setting reply message";
                const Message reply = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(reply, "StagedSettings#get");
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                expect(eq(reply.endpoint, std::string(block::property::kStagedSetting)));
                expect(reply.data.has_value());
                expect(reply.data.value().empty());
            };

            "set - StagedSettings"_test = [&] {
                emit<Set>(toBlock, {{"factor", 42}}, {.endpoint = block::property::kStagedSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive a reply";
                property_map stagedSettings = unitTestBlock.settings().stagedParameters();
                expect(stagedSettings.contains("factor"));
                expect(eq(42, gr::test::get_value_or_fail<int>(stagedSettings.find_value("factor").value())));

                // setting staged setting via staged setting (N.B. non-real-time <-> real-time setting decoupling
                emit<Set>(toBlock, {{"factor", 43}}, {.endpoint = block::property::kSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive a reply";
                stagedSettings = unitTestBlock.settings().stagedParameters();
                expect(stagedSettings.contains("factor"));
                expect(eq(43, gr::test::get_value_or_fail<int>(stagedSettings.find_value("factor").value())));
            };

            "set - a broadcast ignores a key the block does not have"_test = [&] {
                emit<Set>(toBlock, {{"factor", 44}, {"not_a_setting_here", 1.0}}, {.endpoint = block::property::kSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); }));

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "no error reply for a key meant for other blocks";
                expect(eq(44, gr::test::get_value_or_fail<int>(unitTestBlock.settings().stagedParameters().find_value("factor").value())));
            };

            "set - a directed message with an unknown key is answered with an error"_test = [&] {
<<<<<<< HEAD
                emit<Set>(toBlock, {{"not_a_setting_here", 1.0}}, {.endpoint = block::property::kSetting, .serviceName = unitTestBlock.unique_name});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); }));
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{"not_a_setting_here", 1.0}}, {.endpoint = block::property::kSetting, .serviceName = unitTestBlock.unique_name});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{"not_a_setting_here", 1.0}}, {.endpoint = block::property::kSetting, .serviceName = unitTestBlock.unique_name, .clientRequestID = "Settings#unknown-key"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << fatal;
                const Message reply = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(reply, "Settings#unknown-key");
                expect(!reply.data.has_value());
            };

            "set - a value that cannot be converted is refused and reported, the rest applies"_test = [&] {
<<<<<<< HEAD
                emit<Set>(toBlock, {{"factor", std::string("not a number")}, {"name", std::string("renamed")}}, {.endpoint = block::property::kSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "refused, never fatal";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{"factor", std::string("not a number")}, {"name", std::string("renamed")}}, {.endpoint = block::property::kSetting, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{"factor", std::string("not a number")}, {"name", std::string("renamed")}}, {.endpoint = block::property::kSetting, .serviceName = "", .clientRequestID = "Settings#unconvertible"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << fatal << "the block has the key, so the refusal is reported";
                const Message reply = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(reply, "Settings#unconvertible");
                expect(!reply.data.has_value());
                expect(unitTestBlock.settings().stagedParameters().contains("name")) << "the convertible key still applies";
            };

            "set - StagedSettings, property_map field"_test = [&] {
                auto makeUiConstraints = [](float x, float y) { return gr::property_map{{"x", x}, {"y", y}}; };
                emit<Set>(toBlock, {{"ui_constraints", makeUiConstraints(42, 6)}}, {.endpoint = block::property::kStagedSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive a reply";
                property_map stagedSettings = unitTestBlock.settings().stagedParameters();
                expect(stagedSettings.contains("ui_constraints"));
                expect(eq(42.f, gr::test::get_value_or_fail<float>(gr::test::get_value_or_fail<gr::property_map>(stagedSettings.find_value("ui_constraints").value())["x"])));

                // setting staged setting via staged setting (N.B. non-real-time <-> real-time setting decoupling
                emit<Set>(toBlock, {{"ui_constraints", makeUiConstraints(43, 7)}}, {.endpoint = block::property::kStagedSetting, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";

                expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive a reply";
                stagedSettings = unitTestBlock.settings().stagedParameters();
                expect(stagedSettings.contains("ui_constraints"));
                expect(eq(43.f, gr::test::get_value_or_fail<float>(gr::test::get_value_or_fail<gr::property_map>(stagedSettings.find_value("ui_constraints").value())["x"])));

                expect(unitTestBlock.settings().applyStagedParameters().forwardParameters.empty());
                expect(eq(43.f, gr::test::get_value_or_fail<float>(unitTestBlock.ui_constraints["x"])));
            };
        };

        "Block<T>-level active context tests"_test = [] {
            gr::MsgPortOut toBlock;
            TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
            unitTestBlock.init(unitTestBlock.progress);
            gr::MsgPortIn fromBlock;

            expect(toBlock.connect(unitTestBlock.msgIn).has_value());
            expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

            "get all contexts default - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = "", .clientRequestID = "SettingsContexts#get-default"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const auto allStored = unitTestBlock.settings().getStoredAll();
                expect(eq(allStored.size(), 1UZ));
                expect(allStored.contains(""));

                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "SettingsContexts#get-default");
                expect(eq(reply.endpoint, std::string(block::property::kSettingsContexts)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("contexts"));
                auto contexts = reply.data.value().find_value("contexts").value().value_or(Tensor<Value>{});
                expect(eq(contexts.size(), 1UZ));
                expect(eq(contexts[0], ""s));
            };

            "get active context - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext#get-default"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "ActiveContext#get-default");
                expect(eq(reply.endpoint, std::string(block::property::kActiveContext)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains(gr::tag::kContext.key()));
                expect(eq(""s, gr::test::get_value_or_fail<std::string>(reply.data.value().find_value(gr::tag::kContext.key()).value())));
            };

            "create active test_context - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "test_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(1UZ)}}, {.endpoint = block::property::kSettingsCtx, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "test_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(1UZ)}}, {.endpoint = block::property::kSettingsCtx, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "test_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(1UZ)}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx#create-test"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const auto allStored = unitTestBlock.settings().getStoredAll();
                expect(allStored.contains("test_context"s));

                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "SettingsCtx#create-test");
                expect(eq(reply.endpoint, std::string(block::property::kSettingsCtx)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("failed_to_set"));
                auto failed_to_set = gr::test::get_value_or_fail<gr::property_map>(reply.data.value().find_value("failed_to_set").value());
                expect(failed_to_set.empty());
            };

            "create active new_context - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(2UZ)}}, {.endpoint = block::property::kSettingsCtx, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(2UZ)}}, {.endpoint = block::property::kSettingsCtx, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(2UZ)}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx#create-new"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const auto allStored = unitTestBlock.settings().getStoredAll();
                expect(allStored.contains("new_context"s));

                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "SettingsCtx#create-new");
                expect(eq(reply.endpoint, std::string(block::property::kSettingsCtx)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("failed_to_set"));
                auto failed_to_set = gr::test::get_value_or_fail<gr::property_map>(reply.data.value().find_value("failed_to_set").value());
                expect(failed_to_set.empty());
            };

            "activate new_context - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(2UZ)}}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(2UZ)}}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), static_cast<gr::Size_t>(2UZ)}}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext#activate-new"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                std::string activeContext = gr::test::get_value_or_fail<std::string>(unitTestBlock.settings().activeContext().context);
                expect(eq("new_context"s, activeContext));

                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "ActiveContext#activate-new");
                expect(eq(reply.endpoint, std::string(block::property::kActiveContext)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains(gr::tag::kContext.key()));
                expect(reply.data.value().contains(gr::tag::kContextTime.key()));
                expect(eq("new_context"s, gr::test::get_value_or_fail<std::string>(reply.data.value().find_value(gr::tag::kContext.key()).value())));
            };

            "get active new_context - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext#get-new"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "ActiveContext#get-new");
                expect(eq(reply.endpoint, std::string(block::property::kActiveContext)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains(gr::tag::kContext.key()));
                expect(reply.data.value().contains(gr::tag::kContextTime.key()));
                expect(eq("new_context"s, gr::test::get_value_or_fail<std::string>(reply.data.value().find_value(gr::tag::kContext.key()).value())));
            };

            "get all contexts - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Get>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = "", .clientRequestID = "SettingsContexts#get-all"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const auto allStored = unitTestBlock.settings().getStoredAll();
                expect(eq(allStored.size(), 3UZ));
                expect(allStored.contains(""s));
                expect(allStored.contains("new_context"s));
                expect(allStored.contains("test_context"s));

                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "SettingsContexts#get-all");
                expect(eq(reply.endpoint, std::string(block::property::kSettingsContexts)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains("contexts"));
                expect(reply.data.value().contains("times"));
                auto contexts = reply.data.value().find_value("contexts").value().value_or(Tensor<Value>());
                auto times    = reply.data.value().find_value("times").value().value_or(Tensor<std::uint64_t>());
                expect(eq(contexts.size(), 3UZ));
                expect(eq(times.size(), 3UZ));
                expect(eq(contexts, std::vector<Value>{"", "new_context", "test_context"}));
                // We do not check the default context as it's time is now()
                expect(eq(times[1], allStored.at("new_context")[0].context.time)); // We need internal time since wasm change our time
                expect(eq(times[2], allStored.at("test_context")[0].context.time));
            };

            "remove new_context - w/o explicit serviceName"_test = [&] {
                //  We need internal time since wasm change our time
                const auto allStored = unitTestBlock.settings().getStoredAll();
                expect(eq(allStored.size(), 3UZ));
                const std::uint64_t internalTimeForWasm = allStored.at("new_context")[0].context.time;

<<<<<<< HEAD
                emit<Disconnect>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), internalTimeForWasm}}, {.endpoint = block::property::kSettingsCtx, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Disconnect>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), internalTimeForWasm}}, {.endpoint = block::property::kSettingsCtx, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Disconnect>(toBlock, {{gr::tag::kContext.shortKey(), "new_context"}, {gr::tag::kContextTime.shortKey(), internalTimeForWasm}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx#remove-new"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(reply, "SettingsCtx#remove-new");
                std::string activeContext = gr::test::get_value_or_fail<std::string>(unitTestBlock.settings().activeContext().context);
                expect(eq(""s, activeContext));
            };

            "get active back to default context '' - w/o explicit serviceName"_test = [&] {
<<<<<<< HEAD
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages";
||||||| parent of 85d3c5bb (Make sure messages return clientRequestID in replies)
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = ""});
                unitTestBlock.processScheduledMessages();
=======
                emit<Get>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext#get-restored-default"});
                unitTestBlock.processScheduledMessages();
>>>>>>> 85d3c5bb (Make sure messages return clientRequestID in replies)

                expect(eq(fromBlock.streamReader().available(), 1UZ)) << "didn't receive reply message";
                const Message reply = consumeFirstReply(fromBlock);
                expect(reply.cmd == Final) << std::format("mismatch between reply.cmd = {} and expected {} command", reply.cmd, Final);
                expect(eq(reply.serviceName, unitTestBlock.unique_name));
                gr::testing::expectReplyClientRequestID(reply, "ActiveContext#get-restored-default");
                expect(eq(reply.endpoint, std::string(block::property::kActiveContext)));
                expect(reply.data.has_value());
                expect(reply.data.value().contains(gr::tag::kContext.key()));
                expect(eq(""s, gr::test::get_value_or_fail<std::string>(reply.data.value().find_value(gr::tag::kContext.key()).value())));
            };
        };
    };

    "Block<T>-level defaults, constraints, meta-information and subscription tests"_test = [] {
        using namespace gr::testing;
        using enum gr::message::Command;
        gr::MsgPortOut toBlock;
        TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
        unitTestBlock.init(unitTestBlock.progress);
        gr::MsgPortIn fromBlock;

        expect(toBlock.connect(unitTestBlock.msgIn).has_value());
        expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

        const auto process = [&] { expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages"; };

        const auto expectSingleErrorReply = [&](std::string_view scenario) {
            expect(eq(fromBlock.streamReader().available(), 1UZ)) << scenario;
            if (fromBlock.streamReader().available() == 1UZ) {
                const Message reply = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(reply, scenario); // the scenario text is also the request's clientRequestID
                expect(!reply.data.has_value()) << scenario;
            }
        };

        "reset defaults restores the values that were stored as defaults"_test = [&] {
            const auto changeFactor = [&unitTestBlock](int value) {
                expect(unitTestBlock.settings().set({{"factor", value}}).empty());
                expect(unitTestBlock.settings().activateContext() != std::nullopt);
                std::ignore = unitTestBlock.settings().applyStagedParameters();
                expect(eq(unitTestBlock.factor, value));
            };

            changeFactor(2);
            emit<Set>(toBlock, {}, {.endpoint = block::property::kStoreDefaults, .serviceName = ""});
            process();
            expect(eq(fromBlock.streamReader().available(), 0UZ)) << "storing defaults does not reply";

            changeFactor(7);
            emit<Set>(toBlock, {}, {.endpoint = block::property::kResetDefaults, .serviceName = ""});
            process();
            expect(eq(fromBlock.streamReader().available(), 0UZ)) << "resetting defaults does not reply";
            expect(eq(unitTestBlock.factor, 2)) << "the stored defaults are applied again";
        };

        "store and reset defaults only implement Set"_test = [&] {
            emit<Get>(toBlock, {}, {.endpoint = block::property::kStoreDefaults, .serviceName = "", .clientRequestID = "Get on StoreDefaults"});
            process();
            expectSingleErrorReply("Get on StoreDefaults");

            emit<Get>(toBlock, {}, {.endpoint = block::property::kResetDefaults, .serviceName = "", .clientRequestID = "Get on ResetDefaults"});
            process();
            expectSingleErrorReply("Get on ResetDefaults");
        };

        "meta-information and UI constraints can be read"_test = [&] {
            emit<Get>(toBlock, {}, {.endpoint = block::property::kMetaInformation, .serviceName = "", .clientRequestID = "MetaInformation#get"});
            process();
            expect(eq(fromBlock.streamReader().available(), 1UZ)) << "no reply to MetaInformation";
            const Message metaReply = consumeFirstReply(fromBlock);
            gr::testing::expectReplyClientRequestID(metaReply, "MetaInformation#get");
            expect(metaReply.data.has_value());

            emit<Get>(toBlock, {}, {.endpoint = block::property::kUiConstraints, .serviceName = "", .clientRequestID = "UiConstraints#get"});
            process();
            expect(eq(fromBlock.streamReader().available(), 1UZ)) << "no reply to UiConstraints";
            const Message uiReply = consumeFirstReply(fromBlock);
            gr::testing::expectReplyClientRequestID(uiReply, "UiConstraints#get");
            expect(uiReply.data.has_value());
        };

        "meta-information is read-only and unknown commands are rejected"_test = [&] {
            emit<Set>(toBlock, {{"key", "value"}}, {.endpoint = block::property::kMetaInformation, .serviceName = "", .clientRequestID = "Set on MetaInformation"});
            process();
            expectSingleErrorReply("Set on MetaInformation");

            emit<Disconnect>(toBlock, {}, {.endpoint = block::property::kMetaInformation, .serviceName = "", .clientRequestID = "Disconnect on MetaInformation"});
            process();
            expectSingleErrorReply("Disconnect on MetaInformation");

            emit<Disconnect>(toBlock, {}, {.endpoint = block::property::kUiConstraints, .serviceName = "", .clientRequestID = "Disconnect on UiConstraints"});
            process();
            expectSingleErrorReply("Disconnect on UiConstraints");

            emit<Disconnect>(toBlock, {}, {.endpoint = block::property::kSetting, .serviceName = "", .clientRequestID = "Disconnect on Setting"});
            process();
            expectSingleErrorReply("Disconnect on Setting");

            emit<Disconnect>(toBlock, {}, {.endpoint = block::property::kStagedSetting, .serviceName = "", .clientRequestID = "Disconnect on StagedSetting"});
            process();
            expectSingleErrorReply("Disconnect on StagedSetting");

            emit<Disconnect>(toBlock, {}, {.endpoint = block::property::kLifeCycleState, .serviceName = "", .clientRequestID = "Disconnect on LifeCycleState"});
            process();
            expectSingleErrorReply("Disconnect on LifeCycleState");

            emit<Disconnect>(toBlock, {}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "Disconnect on ActiveContext"});
            process();
            expectSingleErrorReply("Disconnect on ActiveContext");

            emit<Get>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = "", .clientRequestID = "SettingsContexts#get-readable"});
            process();
            const Message contextsReply = consumeFirstReply(fromBlock);
            gr::testing::expectReplyClientRequestID(contextsReply, "SettingsContexts#get-readable");
            expect(contextsReply.data.has_value()) << "SettingsContexts can still be read";

            emit<Set>(toBlock, {}, {.endpoint = block::property::kSettingsContexts, .serviceName = "", .clientRequestID = "Set on SettingsContexts"});
            process();
            expectSingleErrorReply("Set on SettingsContexts");
        };

        "setting UI constraints stages them like any other setting"_test = [&] {
            emit<Set>(toBlock, {{"ui_constraints", property_map{{"x", 10}}}}, {.endpoint = block::property::kUiConstraints, .serviceName = ""});
            process();
            expect(eq(fromBlock.streamReader().available(), 0UZ)) << "setting UI constraints does not reply";
            expect(unitTestBlock.settings().stagedParameters().contains("ui_constraints"));
        };

        "subscribing registers the client and unsubscribing removes it"_test = [&] {
            for (const char* endpoint : {block::property::kLifeCycleState, block::property::kSetting, block::property::kStagedSetting, block::property::kMetaInformation, block::property::kUiConstraints}) {
                emit<Subscribe>(toBlock, {}, {.endpoint = endpoint, .serviceName = "", .clientRequestID = "client#1"});
                process();
                expect(eq(fromBlock.streamReader().available(), 0UZ)) << std::format("subscribing to {} does not reply", endpoint);
                const auto subscribed = unitTestBlock.propertySubscriptions.find(endpoint);
                expect(subscribed != unitTestBlock.propertySubscriptions.end() && subscribed->second.contains("client#1")) << std::format("client is subscribed to {}", endpoint);

                emit<Unsubscribe>(toBlock, {}, {.endpoint = endpoint, .serviceName = "", .clientRequestID = "client#1"});
                process();
                expect(eq(fromBlock.streamReader().available(), 0UZ)) << std::format("unsubscribing from {} does not reply", endpoint);
                const auto unsubscribed = unitTestBlock.propertySubscriptions.find(endpoint);
                expect(unsubscribed == unitTestBlock.propertySubscriptions.end() || !unsubscribed->second.contains("client#1")) << std::format("client is unsubscribed from {}", endpoint);
            }
        };

        "subscribing without a client id registers nobody"_test = [&] {
            emit<Subscribe>(toBlock, {}, {.endpoint = block::property::kMetaInformation, .serviceName = ""});
            process();
            expect(eq(fromBlock.streamReader().available(), 0UZ));
            const auto it = unitTestBlock.propertySubscriptions.find(block::property::kMetaInformation);
            expect(it == unitTestBlock.propertySubscriptions.end() || it->second.empty());
        };
    };

    "Block<T>-level settings context message tests"_test = [] {
        using namespace gr::testing;
        using enum gr::message::Command;
        gr::MsgPortOut toBlock;
        TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
        unitTestBlock.init(unitTestBlock.progress);
        gr::MsgPortIn fromBlock;

        expect(toBlock.connect(unitTestBlock.msgIn).has_value());
        expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

        const auto process = [&] { expect(nothrow([&] { unitTestBlock.processScheduledMessages(); })) << "manually execute processing of messages"; };

        const auto expectSingleErrorReply = [&](std::string_view scenario) {
            expect(eq(fromBlock.streamReader().available(), 1UZ)) << scenario;
            if (fromBlock.streamReader().available() == 1UZ) {
                const Message reply = consumeFirstReply(fromBlock);
                gr::testing::expectReplyClientRequestID(reply, scenario); // the scenario text is also the request's clientRequestID
                expect(!reply.data.has_value()) << scenario;
            }
        };

        "stored parameters of a context can be read back by key"_test = [&] {
            emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), "stored_ctx"}, {gr::tag::kContextTime.shortKey(), std::uint64_t{1}}, {"parameters", property_map{{"factor", 7}}}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx#store"});
            process();
            expect(eq(fromBlock.streamReader().available(), 1UZ));
            const Message storeReply = consumeFirstReply(fromBlock);
            gr::testing::expectReplyClientRequestID(storeReply, "SettingsCtx#store");
            expect(gr::test::get_value_or_fail<gr::property_map>(storeReply.data.value().find_value("failed_to_set").value()).empty());

            Tensor<Value> keys;
            keys.push_back(Value(std::string("factor")));
            emit<Get>(toBlock, {{gr::tag::kContext.shortKey(), "stored_ctx"}, {gr::tag::kContextTime.shortKey(), std::uint64_t{1}}, {"parameters", std::move(keys)}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx#read-back"});
            process();
            expect(eq(fromBlock.streamReader().available(), 1UZ));
            const Message reply = consumeFirstReply(fromBlock);
            gr::testing::expectReplyClientRequestID(reply, "SettingsCtx#read-back");
            expect(reply.data.has_value());
            if (reply.data) {
                const auto parameters = gr::test::get_value_or_fail<gr::property_map>(reply.data.value().find_value("parameters").value());
                expect(parameters.contains("factor"));
                expect(eq(7, gr::test::get_value_or_fail<int>(parameters.find_value("factor").value())));
            }
        };

        "a context can be addressed by its long key and activated with a timestamp"_test = [&] {
            emit<Set>(toBlock, {{std::string_view{gr::tag::kContext}, "stored_ctx"}, {std::string_view{gr::tag::kContextTime}, std::uint64_t{1}}}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext#activate-long-key"});
            process();
            expect(eq(fromBlock.streamReader().available(), 1UZ));
            const Message reply = consumeFirstReply(fromBlock);
            gr::testing::expectReplyClientRequestID(reply, "ActiveContext#activate-long-key");
            expect(reply.data.has_value());
            if (reply.data) {
                expect(eq("stored_ctx"s, gr::test::get_value_or_fail<std::string>(reply.data.value().find_value(std::string_view{gr::tag::kContext}).value())));
            }

            emit<Get>(toBlock, {{std::string_view{gr::tag::kContext}, "stored_ctx"}, {std::string_view{gr::tag::kContextTime}, std::uint64_t{1}}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx#read-long-key"});
            process();
            expect(eq(fromBlock.streamReader().available(), 1UZ)) << "SettingsCtx accepts the prefixed keys as well";
            const Message longKeyReply = consumeFirstReply(fromBlock);
            gr::testing::expectReplyClientRequestID(longKeyReply, "SettingsCtx#read-long-key");
            expect(longKeyReply.data.has_value());
        };

        "context messages without a usable context name are rejected"_test = [&] {
            emit<Set>(toBlock, {{"something_else", 1}}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext without a context key"});
            process();
            expectSingleErrorReply("ActiveContext without a context key");

            emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), 42}}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext with a non-string context"});
            process();
            expectSingleErrorReply("ActiveContext with a non-string context");

            emit<Set>(toBlock, {{std::string_view{gr::tag::kContext}, 42}}, {.endpoint = block::property::kActiveContext, .serviceName = "", .clientRequestID = "ActiveContext with a non-string prefixed context"});
            process();
            expectSingleErrorReply("ActiveContext with a non-string prefixed context");

            emit<Set>(toBlock, {{"something_else", 1}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx without a context key"});
            process();
            expectSingleErrorReply("SettingsCtx without a context key");

            emit<Set>(toBlock, {{gr::tag::kContext.shortKey(), 42}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx with a non-string context"});
            process();
            expectSingleErrorReply("SettingsCtx with a non-string context");

            emit<Set>(toBlock, {{std::string_view{gr::tag::kContext}, 42}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "SettingsCtx with a non-string prefixed context"});
            process();
            expectSingleErrorReply("SettingsCtx with a non-string prefixed context");
        };

        "removing contexts that cannot be removed"_test = [&] {
            emit<Disconnect>(toBlock, {{gr::tag::kContext.shortKey(), ""}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "the default context cannot be removed"});
            process();
            expectSingleErrorReply("the default context cannot be removed");

            emit<Disconnect>(toBlock, {{gr::tag::kContext.shortKey(), "never_created"}}, {.endpoint = block::property::kSettingsCtx, .serviceName = "", .clientRequestID = "an unknown context cannot be removed"});
            process();
            expectSingleErrorReply("an unknown context cannot be removed");
        };
    };

    "Multi-Block<T> message passing tests"_test = [] {
        using namespace gr::testing;
        using enum gr::message::Command;

        gr::MsgPortOut toBlock;
        TestBlock<int> unitTestBlock1(property_map{{"name", "UnitTestBlock1"}});
        TestBlock<int> unitTestBlock2(property_map{{"name", "UnitTestBlock2"}});
        gr::MsgPortIn  fromBlock;

        const auto processMessage = [&]() {
            expect(nothrow([&] { unitTestBlock1.processScheduledMessages(); })) << "manually execute processing of messages";
            expect(nothrow([&] { unitTestBlock2.processScheduledMessages(); })) << "manually execute processing of messages";
        };

        expect(toBlock.connect(unitTestBlock1.msgIn).has_value());
        expect(toBlock.connect(unitTestBlock2.msgIn).has_value());

        // bug/missing connect API, second connect invalidates first unitTestBlock1.msgOut connections
        // expect(unitTestBlock1.msgOut.connect(fromBlock).has_value());
        // expect(unitTestBlock2.msgOut.connect(fromBlock).has_value());
        // workaround
        expect(unitTestBlock1.msgOut.connect(fromBlock).has_value());
        auto buffer = fromBlock.buffer();
        // unitTestBlock1.msgOut.setBuffer(buffer.streamBuffer, buffer.tagBuffer);
        unitTestBlock2.msgOut.setBuffer(buffer.streamBuffer, buffer.tagBuffer);

        expect(eq(toBlock.buffer().streamBuffer.n_readers(), 2UZ)) << "need two consumer";
        expect(eq(unitTestBlock1.msgOut.buffer().streamBuffer.n_readers(), 1UZ)) << "need one consumer";
        expect(eq(unitTestBlock2.msgOut.buffer().streamBuffer.n_readers(), 1UZ)) << "need one consumer";

        emit<Subscribe>(toBlock, {}, {.endpoint = block::property::kHeartbeat, .serviceName = unitTestBlock1.unique_name, .clientRequestID = "client#42"});
        emit<Subscribe>(toBlock, {}, {.endpoint = block::property::kHeartbeat, .serviceName = unitTestBlock2.unique_name, .clientRequestID = "client#42"});
        processMessage();
        expect(eq(fromBlock.streamReader().available(), 0UZ)) << "should not receive reply";

        // trigger any message action
        emit<Get>(toBlock, {}, {.endpoint = "Unknown", .serviceName = ""});
        processMessage();

        expect(eq(fromBlock.streamReader().available(), 2UZ)) << "should receive two heartbeats";
        const Message heartbeat1 = consumeFirstReply(fromBlock);
        gr::testing::expectReplyClientRequestID(heartbeat1, "client#42");
        const Message heartbeat2 = consumeFirstReply(fromBlock);
        gr::testing::expectReplyClientRequestID(heartbeat2, "client#42");
        expect(heartbeat2.cmd == Notify) << std::format("mismatch between heartbeat2.cmd = {} and expected {} command", heartbeat2.cmd, Notify);
        expect(eq(heartbeat2.endpoint, std::string(block::property::kHeartbeat)));
        expect(heartbeat1.cmd == Notify) << std::format("mismatch between heartbeat1.cmd = {} and expected {} command", heartbeat1.cmd, Notify);
        expect(eq(heartbeat1.endpoint, std::string(block::property::kHeartbeat)));
        expect(heartbeat1.data.has_value());
        expect(heartbeat1.data.value().contains("heartbeat"));
    };

    constexpr auto schedulerSetups = gr::testing::SchedulerSetups{};

    "Message passing via Scheduler"_test = []<typename SchedulerPolicy> {
        using namespace gr::testing;
        gr::Graph flow;

        auto& source  = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "TestSource"}, {"n_samples_max", gr::Size_t(-1)}});
        auto& process = flow.emplaceBlock<TestBlock<float>>({{"name", "UnitTestBlock"}});
        auto& sink    = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "TestSink"}, {"log_samples", false}});

        expect(flow.connect<"out", "in">(source, process).has_value());
        expect(flow.connect<"out", "in">(process, sink).has_value());

        gr::MsgPortOut                                toScheduler;
        gr::MsgPortIn                                 fromScheduler;
        gr::scheduler::Simple<SchedulerPolicy::value> scheduler(SchedulerPolicy::settings());
        if (auto ret = scheduler.exchange(std::move(flow)); !ret) {
            throw std::runtime_error(std::format("failed to initialize scheduler: {}", ret.error()));
        }

        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        using namespace block;
        auto sendCommand = [&toScheduler](std::string_view msg, gr::message::Command cmd, std::string_view serviceName, std::string_view endPoint, property_map data) {
            using enum gr::message::Command;

            std::fflush(stderr);
            std::print("launch test: {}", msg);
            std::fflush(stdout);
            switch (cmd) {
            case Set: emit<Set>(toScheduler, std::move(data), {.endpoint = endPoint, .serviceName = serviceName, .clientRequestID = "uniqueUserID#42"}); return;
            case Get: emit<Get>(toScheduler, std::move(data), {.endpoint = endPoint, .serviceName = serviceName, .clientRequestID = "uniqueUserID#42"}); return;
            default: throw gr::exception(std::format("unknown/unhandled cmd {}", cmd));
            };
        };

        auto checkReply = [](auto& fromSchedulerLoc, std::string testCase, std::size_t nReplyExpected, std::string_view serviceName, std::string_view endPoint, auto data, std::source_location location = std::source_location::current()) -> std::optional<bool> {
            using namespace boost::ut;

            std::size_t nAvailable = fromSchedulerLoc.streamReader().available();
            if (nReplyExpected == 0UZ) {
                if (nAvailable == 0UZ) {
                    return true;
                } else {
                    return false;
                }
            } else if (nAvailable == 0UZ) {
                return std::nullopt;
            }
            expect(ge(nAvailable, nReplyExpected)) << std::format("testCase: '{}' actual {} vs. expected {} reply messages, at {}:{}", testCase, nAvailable, nReplyExpected, location.file_name(), location.line());
            if (nReplyExpected == 0) {
                return false;
            }
            const Message reply = consumeFirstReply(fromSchedulerLoc);
            gr::testing::expectReplyClientRequestID(reply, "uniqueUserID#42");
            expect(eq(reply.serviceName, serviceName));
            expect(eq(reply.endpoint, std::string(endPoint)));
            if constexpr (std::is_same_v<decltype(data), property_map>) {
                auto is_contained = [](const property_map& haystack, const property_map& needle) -> bool {
                    for (const auto& [key, val] : needle) {
                        auto it = haystack.find(key);
                        if (it == haystack.end() || (*it).second != val) {
                            return false; // key not found or value mismatch
                        }
                    }
                    return true;
                };

                if (!data.empty()) {
                    expect(reply.data.has_value());
                    if (!is_contained(reply.data.value(), data)) {
                        std::print("testCase: '{}' scheduler return reply data: {}\n contains data {}\n", testCase, reply.data.value(), data);
                        return false;
                    }
                }
            } else if constexpr (std::is_same_v<decltype(data), property_map>) {
                expect(!reply.data.has_value());
            } else {
                static_assert(gr::meta::always_false<decltype(data)>, "data type not supported");
            }
            return true;
        };

        using namespace std::literals;
        struct MessageTestCase {
            using SendCommand                                 = std::function<void()>;
            using ResultCheck                                 = std::function<std::optional<bool>()>;
            SendCommand                              cmd      = [] {};
            ResultCheck                              check    = [] { return true; };
            std::chrono::milliseconds                delay    = 1ms;   // delay after 'cmd' which the reply is being checked
            std::chrono::milliseconds                timeout  = 4s;    // time-out for the 'check' test
            std::optional<std::chrono::milliseconds> retryFor = {};    // if the test fails, should we retry it and for how long?
            bool                                     mayFail  = false; // do not assert that the last retry of the command was successful
        };

        using enum gr::message::Command;
        // clang-format off
        std::vector<MessageTestCase> commands = {
                { .cmd = [&] { std::print("executing failing test"); /* simulate work */ }, .check = [&] { return false; /* simulate failure */ }, .mayFail = true },
                { .cmd = [&] { std::print("executing passing test"); /* simulate work */ }, .check = [&] { return true; /* simulate success */ }, .delay = 500ms },
                { .cmd = [&] { std::print("executing test timeout"); /* simulate work */ }, .check = [&] { return std::nullopt; /* simulate time-out */ }, .timeout=100ms, .mayFail = true },
                { .cmd = [&] { sendCommand("get settings      ", Get, "UnitTestBlock", property::kSetting, { }); }, .check = [&] { return checkReply(fromScheduler, "get settings", 1UZ, process.unique_name, property::kSetting, property_map{ { "factor", 1.0f } }); }, .delay = 100ms, .retryFor = 9s },
                { .cmd = [&] { sendCommand("set settings      ", Set, "UnitTestBlock", property::kSetting, { { "factor", 42.0f} }); }, .check = [&] { return checkReply(fromScheduler, "set settings", 0UZ, "", "", property_map{ }); }, .delay = 800ms , .retryFor = 9s},
                { .cmd = [&] { sendCommand("verify settings   ", Get, "UnitTestBlock", property::kSetting, { }); }, .check = [&] { return checkReply(fromScheduler, "verify settings", 1UZ, process.unique_name, property::kSetting, property_map{ { "factor", 42.0f } }); }, .delay = 100ms, .retryFor = 9s },
                { .cmd = [&] { sendCommand("shutdown scheduler", Set, "", property::kLifeCycleState, { { "state", std::string(magic_enum::enum_name(lifecycle::State::REQUESTED_STOP)) } }); }}
        };
        // clang-format on

        std::println("##### starting test for scheduler {}", gr::meta::type_name<decltype(scheduler)>());
        std::fflush(stdout);

        auto testWorker = gr::test::thread_pool::execute("test worker", [&scheduler, &commands] {
            std::println("starting testWorker.");
            std::fflush(stdout);
            while (scheduler.state() != gr::lifecycle::State::RUNNING) { // wait until scheduler is running
                std::this_thread::sleep_for(40ms);
            }
            std::println("scheduler is running.");
            std::fflush(stdout);

            for (auto& [command, resultCheck, delay, timeout, retryFor, mayFail] : commands) {
                auto commandStartTime = std::chrono::system_clock::now();
                bool success          = false;

                while (true) {
                    std::print("executing command: ");
                    std::fflush(stdout);
                    command();                          // execute the command
                    std::this_thread::sleep_for(delay); // wait for approximate time when command should be expected to be applied

                    // poll for result until timeout
                    std::optional<bool> result    = false;
                    auto                startTime = std::chrono::steady_clock::now();
                    while (std::chrono::steady_clock::now() - startTime < timeout) {
                        result = resultCheck();
                        if (result.has_value()) { // if result check passes
                            if (*result) {
                                std::println(" - passed.");
                                std::fflush(stdout);
                            } else {
                                std::println(" - failed.");
                                std::fflush(stdout);
                                // optional: throw gr::exception("command execution timed out");
                            }
                            break; // move on to the next command
                        }
                        // sleep a bit before polling again to reduce CPU usage
                        std::this_thread::sleep_for(10ms);
                    }
                    if (!result.has_value()) {
                        std::println(" - test timed-out after {}", std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - startTime));
                        std::fflush(stdout);
                    }

                    // The test passed successfully, no need to repeat
                    if (result.has_value() && *result) {
                        success = true;
                        break;
                    }

                    // Retry not specified, or the time for retrying has passed
                    if (!retryFor.has_value() || std::chrono::system_clock::now() - commandStartTime > *retryFor) {
                        break;
                    }
                }
                if (!mayFail) {
                    expect(success);
                }
            }
        });

        std::println("starting scheduler {}", gr::meta::type_name<decltype(scheduler)>());
        std::fflush(stdout);
        expect(scheduler.runAndWait().has_value());
        std::println("stopped scheduler {}", gr::meta::type_name<decltype(scheduler)>());

        testWorker.wait();

        std::println("##### finished test for scheduler {} - produced {} samples", gr::meta::type_name<decltype(scheduler)>(), sink._nSamplesProduced);
    } | schedulerSetups;

    "Subscribe to scheduler lifecycle messages"_test = []<typename SchedulerPolicy> {
        using namespace gr::testing;

        gr::Graph flow;

        auto& source  = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "TestSource"}, {"n_samples_max", gr::Size_t(100)}});
        auto& process = flow.emplaceBlock<TestBlock<float>>({{"name", "UnitTestBlock"}});
        auto& sink    = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "TestSink"}, {"log_samples", false}});

        expect(flow.connect<"out", "in">(source, process).has_value());
        expect(flow.connect<"out", "in">(process, sink).has_value());

        gr::MsgPortIn                                 fromScheduler;
        gr::MsgPortOut                                toScheduler;
        gr::scheduler::Simple<SchedulerPolicy::value> scheduler(SchedulerPolicy::settings());
        if (auto ret = scheduler.exchange(std::move(flow)); !ret) {
            throw std::runtime_error(std::format("failed to initialize scheduler: {}", ret.error()));
        }
        expect(scheduler.msgOut.connect(fromScheduler).has_value());
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        emit<Command::Subscribe>(toScheduler, {}, {.endpoint = block::property::kLifeCycleState, .serviceName = scheduler.unique_name, .clientRequestID = "TestClient#42"});

        auto       threadHandle            = gr::test::thread_pool::executeScheduler("qa_Messages::scheduler", scheduler);
        const auto stopAndJoinThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, threadHandle);

        std::vector<std::string> receivedStates;

        bool seenStopped = false;
        auto lastSeen    = std::chrono::steady_clock::now();
        while (!seenStopped && std::chrono::steady_clock::now() - lastSeen < 1s) {
            if (fromScheduler.streamReader().available() == 0) {
                std::this_thread::sleep_for(10ms);
                continue;
            }
            const Message msg = consumeFirstReply(fromScheduler);
            gr::testing::expectReplyClientRequestID(msg, "TestClient#42");
            expect(msg.cmd == Command::Notify);
            expect(msg.endpoint == block::property::kLifeCycleState);
            expect(msg.data.has_value());
            expect(msg.data.value().contains("state"));
            const auto state = gr::test::get_value_or_fail<std::string>(msg.data.value().find_value("state").value());
            receivedStates.push_back(state);
            lastSeen = std::chrono::steady_clock::now();
            if (state == magic_enum::enum_name(lifecycle::State::STOPPED)) {
                seenStopped = true;
            }
        }

        auto name = [](lifecycle::State s) { return std::string(magic_enum::enum_name(s)); };
        expect(eq(receivedStates, std::vector{name(lifecycle::State::INITIALISED), name(lifecycle::State::RUNNING), name(lifecycle::State::REQUESTED_STOP), name(lifecycle::State::STOPPED)}));

        threadHandle.wait();
    } | schedulerSetups;

    "lifecycle notifications from a foreign thread share the scheduler's message port"_test = []<typename SchedulerPolicy> {
        using namespace gr::testing;
        using enum lifecycle::State;
        constexpr std::size_t kCycles = 20UZ;

        for (const std::size_t nSubscribers : {0UZ, 128UZ}) {
            gr::Graph flow;
            auto&     source = flow.emplaceBlock<ChattySource<float>>();
            auto&     sink   = flow.emplaceBlock<NullSink<float>>();
            expect(flow.connect<"out", "in">(source, sink).has_value());

            gr::MsgPortIn                                 fromScheduler;
            gr::MsgPortOut                                toScheduler;
            gr::scheduler::Simple<SchedulerPolicy::value> scheduler;
            expect(scheduler.exchange(std::move(flow)).has_value());
            expect(scheduler.msgOut.connect(fromScheduler).has_value());
            expect(toScheduler.connect(scheduler.msgIn).has_value());
            for (std::size_t client = 0UZ; client < nSubscribers; ++client) {
                emit<Command::Subscribe>(toScheduler, {}, {.endpoint = block::property::kLifeCycleState, .serviceName = scheduler.unique_name, .clientRequestID = std::format("client#{}", client)});
            }

            std::atomic<std::size_t> nRequestedStop{0UZ};
            std::atomic<std::size_t> nStopped{0UZ};
            std::atomic<std::size_t> nForeignClientRequestID{0UZ}; // a notification not addressed to one of the subscribed clients; asserted after the drain thread has joined
            auto                     drainOnce = [&] {
                ReaderSpanLike auto messages = fromScheduler.streamReader().get();
                for (const Message& msg : messages) {
                    if (msg.endpoint != block::property::kLifeCycleState || !msg.data.has_value()) {
                        continue;
                    }
                    nForeignClientRequestID += !msg.clientRequestID.starts_with("client#");
                    const std::string state = gr::test::get_value_or_fail<std::string>(msg.data.value().find_value("state").value());
                    nRequestedStop += state == magic_enum::enum_name(REQUESTED_STOP);
                    nStopped += state == magic_enum::enum_name(STOPPED);
                }
                const std::size_t nDrained = messages.size();
                std::ignore                = messages.consume(nDrained);
                return nDrained;
            };
            std::jthread drain([&](std::stop_token stop) {
                while (!stop.stop_requested()) {
                    if (drainOnce() == 0UZ) {
                        std::this_thread::yield();
                    }
                }
            });

            for (std::size_t cycle = 0UZ; cycle < kCycles; ++cycle) {
                auto       schedulerDone            = gr::test::thread_pool::executeScheduler("qa_Messages::foreignStop", scheduler);
                const auto stopAndJoinSchedulerDone = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerDone);
                expect(awaitCondition(4s, [&scheduler] { return scheduler.state() == RUNNING; })) << fatal;
                scheduler.blockUntilWorking();
                expect(scheduler.changeStateTo(REQUESTED_STOP).has_value());
                expect(schedulerDone.wait_for(10s) == std::future_status::ready) << std::format("{} subscribers, cycle {}: the scheduler did not stop, a message-port write is stuck", nSubscribers, cycle) << fatal;
                expect(schedulerDone.get().has_value());
            }
            drain.request_stop();
            drain.join();
            while (drainOnce() != 0UZ) {
            }
            expect(eq(nRequestedStop.load(), nSubscribers * kCycles));
            expect(eq(nStopped.load(), nSubscribers * kCycles));
            expect(eq(nForeignClientRequestID.load(), 0UZ));
        }
    } | std::tuple<std::integral_constant<scheduler::ExecutionPolicy, scheduler::ExecutionPolicy::singleThreaded>, std::integral_constant<scheduler::ExecutionPolicy, scheduler::ExecutionPolicy::multiThreaded>>{};

    "Settings handling via scheduler"_test = []<typename SchedulerPolicy> {
        // ensure settings can be modified and setting change updates can be subscribed to when connected via the scheduler
        using namespace gr::basic;
        using namespace gr::testing;

        gr::Graph flow;

        auto& source    = flow.emplaceBlock<ClockSource<float>>({{"n_samples_max", gr::Size_t(0)}});
        auto& testBlock = flow.emplaceBlock<TestBlock<float>>({{"factor", 42.f}, {"ui_constraints", gr::property_map{{"x", 42.f}, {"y", 6.f}}}});
        auto& sink      = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"log_samples", false}});

        expect(flow.connect<"out", "in">(source, testBlock).has_value());
        expect(flow.connect<"out", "in">(testBlock, sink).has_value());

        gr::scheduler::Simple<SchedulerPolicy::value> scheduler(SchedulerPolicy::settings());
        if (auto ret = scheduler.exchange(std::move(flow)); !ret) {
            throw std::runtime_error(std::format("failed to initialize scheduler: {}", ret.error()));
        }

        gr::MsgPortIn  fromScheduler;
        gr::MsgPortOut toScheduler;
        expect(scheduler.msgOut.connect(fromScheduler).has_value());
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        emit<Command::Subscribe>(toScheduler, {}, {.endpoint = block::property::kStagedSetting, .serviceName = "", .clientRequestID = "TestClient"});

        auto client = gr::test::thread_pool::execute("qa_Mess::Client", [&fromScheduler, &toScheduler, &testBlock, blockName = testBlock.unique_name, schedulerName = scheduler.unique_name] {
            emit<Command::Set>(toScheduler,
                {{"factor", 43.0f},           //
                    {"name", "My New Name"s}, //
                    {"ui_constraints", gr::property_map{{"x", 43.f}, {"y", 7.f}}}},
                {.endpoint = block::property::kStagedSetting, .serviceName = blockName});
            bool       seenUpdate = false;
            const auto startTime  = std::chrono::steady_clock::now();
            auto       isExpired  = [&startTime] { return std::chrono::steady_clock::now() - startTime > 3s; };
            bool       expired    = false;
            while (!seenUpdate && !expired) {
                expired = isExpired();
                while (fromScheduler.streamReader().available() == 0 && !expired) {
                    expired = isExpired();
                    std::this_thread::sleep_for(10ms);
                }
                if (!expired) {
                    const auto msg = consumeFirstReply(fromScheduler);
                    if (msg.serviceName == blockName && msg.endpoint == block::property::kStagedSetting) {
                        gr::testing::expectReplyClientRequestID(msg, "TestClient");
                        expect(msg.data.has_value());
                        expect(msg.data.value().contains("factor"));
                        const auto factor = gr::test::get_value_or_fail<float>(msg.data.value().find_value("factor").value());
                        expect(eq(factor, 43.0f));

                        expect(msg.data.value().contains("name"));
                        const auto name = gr::test::get_value_or_fail<std::string>(msg.data.value().find_value("name").value());
                        expect(eq(name, "My New Name"s));

                        expect(msg.data.value().contains("ui_constraints"));
                        const auto uiConstraints = gr::test::get_value_or_fail<gr::property_map>(msg.data.value().find_value("ui_constraints").value());
                        expect(uiConstraints == gr::property_map{{"x", 43.f}, {"y", 7.f}});

                        expect(testBlock.settings().applyStagedParameters().forwardParameters.empty());
                        expect(eq(gr::test::get_value_or_fail<float>(testBlock.settings().get("factor").value()), 43.0f));
                        expect(eq(gr::test::get_value_or_fail<std::string>(testBlock.settings().get("name"s).value()), "My New Name"s));
                        expect(eq(gr::test::get_value_or_fail<float>(gr::test::get_value_or_fail<gr::property_map>(testBlock.settings().get("ui_constraints").value())["x"]), 43.f));
                        expect(eq(gr::test::get_value_or_fail<float>(gr::test::get_value_or_fail<gr::property_map>(testBlock.settings().get("ui_constraints").value())["y"]), 7.f));

                        seenUpdate = true;
                    }
                }
            }
            expect(seenUpdate);
            emit<Command::Set>(toScheduler, {{"state", std::string(magic_enum::enum_name(lifecycle::State::REQUESTED_STOP))}}, {.endpoint = block::property::kLifeCycleState, .serviceName = schedulerName});
        });

        auto       threadHandle            = gr::test::thread_pool::executeScheduler("qa_Messages::scheduler", scheduler);
        const auto stopAndJoinThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, threadHandle);

        client.wait();
        while (source.state() != lifecycle::State::STOPPED) {
            std::this_thread::sleep_for(10ms);
        }
        threadHandle.wait();
    } | schedulerSetups;
};

const boost::ut::suite<"settings applied off the message thread"> ioThreadSettingsTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using enum gr::message::Command;
    using enum gr::lifecycle::State;

    "an IO thread applying settings while clients re-subscribe through a scheduler"_test = []<typename SchedulerPolicy> {
        gr::Graph graph;
        auto&     source = graph.emplaceBlock<IoThreadSettingsSource<float>>();
        auto&     sink   = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());

        gr::scheduler::Simple<SchedulerPolicy::value> scheduler(SchedulerPolicy::settings());
        expect(scheduler.exchange(std::move(graph)).has_value());
        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerDone            = gr::test::thread_pool::executeScheduler("qa_Messages::ioThreadSettings", scheduler);
        const auto stopAndJoinSchedulerDone = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerDone);
        expect(awaitCondition(4s, [&scheduler] { return scheduler.state() == RUNNING; })) << fatal;

        const std::string sourceName{source.unique_name};
        const auto        awaitBlockCaughtUp = [&toScheduler, &fromScheduler, &sourceName](std::size_t round) {
            const std::string paceID = std::format("pace#{}", round);
            emit<Get>(toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = sourceName, .clientRequestID = paceID});
            return awaitCondition(10s, [&fromScheduler, &paceID] {
                ReaderSpanLike auto messages = fromScheduler.streamReader().get();
                const bool          caughtUp = std::ranges::any_of(messages, [&paceID](const Message& msg) { return msg.clientRequestID == paceID; });
                std::ignore                  = messages.consume(messages.size());
                return caughtUp;
            });
        };

        for (std::size_t i = 0UZ; i < 2000UZ; ++i) {
            const std::string clientID = std::format("client#{}", i % 16UZ);
            emit<Subscribe>(toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = sourceName, .clientRequestID = clientID});
            emit<Subscribe>(toScheduler, {}, {.endpoint = block::property::kStagedSetting, .serviceName = sourceName, .clientRequestID = clientID});
            if (i % 3UZ == 0UZ) {
                emit<Unsubscribe>(toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = sourceName, .clientRequestID = clientID});
            }
            if (i % 100UZ == 99UZ) {
                expect(awaitBlockCaughtUp(i)) << fatal;
            }
        }

        scheduler.requestStop();
        expect(schedulerDone.get().has_value());
    } | SchedulerSetups{};

    "a settings change applied off the message thread reaches subscribers, also through a parked scheduler and at stop"_test = []<typename SchedulerPolicy> {
        gr::Graph graph;
        auto&     source          = graph.emplaceBlock<IoThreadSettingsSource<float>>();
        auto&     sink            = graph.emplaceBlock<NullSink<float>>();
        source.toggleFromIoThread = false;
        expect(graph.connect<"out", "in">(source, sink).has_value());

        gr::scheduler::Simple<SchedulerPolicy::value> scheduler(SchedulerPolicy::settings());
        expect(scheduler.exchange(std::move(graph)).has_value());
        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerDone            = gr::test::thread_pool::executeScheduler("qa_Messages::parkedNotify", scheduler);
        const auto stopAndJoinSchedulerDone = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerDone);
        expect(awaitCondition(4s, [&scheduler] { return scheduler.state() == RUNNING; })) << fatal;

        const std::string sourceName{source.unique_name};
        emit<Subscribe>(toScheduler, {}, {.endpoint = block::property::kStagedSetting, .serviceName = sourceName, .clientRequestID = "client"});
        emit<Subscribe>(toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = sourceName, .clientRequestID = "control"});
        emit<Get>(toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = sourceName, .clientRequestID = "subscribed"});
        expect(waitForReply(fromScheduler, [](const Message& reply) { return reply.clientRequestID == "subscribed"; }, 10s).has_value()) << fatal;
        consumeAllReplyMessages(fromScheduler);

        const auto notifiedRate = [&sourceName](float expectedRate) {
            return [&sourceName, expectedRate](const Message& msg) {
                if (msg.cmd != Notify || msg.serviceName != sourceName || msg.endpoint != block::property::kStagedSetting || !msg.data.has_value()) {
                    return false;
                }
                const std::optional<Value> rate = msg.data.value().find_value("sample_rate");
                return rate.has_value() && rate->value_or(0.f) == expectedRate;
            };
        };

        source.applyFromThisThread(44100.f);
        const std::optional<Message> offThreadNotification = waitForReply(fromScheduler, notifiedRate(44100.f), 10s);
        expect(offThreadNotification.has_value()) << "notification of an off-thread apply";
        if (offThreadNotification) {
            gr::testing::expectReplyClientRequestID(*offThreadNotification, "client");
        }
        expect(waitForReply(fromScheduler, [&sourceName](const Message& msg) { return msg.endpoint == block::property::kSetting && msg.clientRequestID == "control" && msg.serviceName == sourceName && msg.data.has_value() && msg.data.value().find_value("sample_rate").value_or(Value{}).value_or(0.f) == 44100.f; }, 10s).has_value()) << "a kSetting subscriber sees the applied value";

        source.applyFromThisThread(22050.f);
        scheduler.requestStop();
        expect(schedulerDone.get().has_value());
        const std::optional<Message> stopNotification = waitForReply(fromScheduler, notifiedRate(22050.f), 1s);
        expect(stopNotification.has_value()) << "notification pending at stop is flushed";
        if (stopNotification) {
            gr::testing::expectReplyClientRequestID(*stopNotification, "client");
        }
    } | BlockingSchedulerSetups{};

    "a scheduler serves its message port while a child block is too busy to read its messages"_test = []<typename SchedulerPolicy> {
        using namespace gr::testing;
        expect(ge(gr::thread_pool::Manager::defaultCpuPool()->maxThreads(), 2U)) << fatal << "the busy child needs a runner of its own";

        gr::Graph graph;
        auto&     source   = graph.emplaceBlock<NullSource<float>>(); // first block: on the runner that serves the scheduler's messages
        auto&     busySink = graph.emplaceBlock<BusySink<float>>();   // second block: on a runner of its own
        expect(graph.connect<"out", "in">(source, busySink).has_value());

        gr::scheduler::Simple<SchedulerPolicy::value> scheduler(SchedulerPolicy::settings());
        expect(scheduler.exchange(std::move(graph)).has_value());
        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerDone            = gr::test::thread_pool::executeScheduler("qa_Messages::busyChild", scheduler);
        const auto stopAndJoinSchedulerDone = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerDone);
        expect(awaitCondition(4s, [&busySink] { return gr::atomic_ref(busySink.busy).load_acquire(); })) << fatal;

        const std::string busyName{busySink.unique_name};
        const std::size_t nChildMessages = 4UZ * toScheduler.streamWriter().bufferCapacity(); // more than the scheduler's port to its children holds
        const auto        sendStart      = std::chrono::steady_clock::now();
        for (std::size_t i = 0UZ; i < nChildMessages; i += 2UZ) {
            emit<Subscribe>(toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = busyName, .clientRequestID = "client"});
            emit<Unsubscribe>(toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = busyName, .clientRequestID = "client"});
        }
        const std::string requestedStop{magic_enum::enum_name(lifecycle::State::REQUESTED_STOP)};
        emit<Set>(toScheduler, {{"state", requestedStop}}, {.endpoint = block::property::kLifeCycleState, .serviceName = "", .clientRequestID = "stop"});
        const auto sendDuration = std::chrono::steady_clock::now() - sendStart;
        expect(sendDuration < busySink.maxBusy / 2) << "the sender blocked behind the busy child: the scheduler's write to its children blocked";
        const auto schedulerLeftRunning = [&scheduler] { return scheduler.state() != lifecycle::State::RUNNING; };
        expect(awaitCondition(5s, schedulerLeftRunning)) << "the stop request behind the child-bound messages reached the scheduler while the child was busy";

        gr::atomic_ref(busySink.released).store_release(true);
        expect(schedulerDone.wait_for(10s) == std::future_status::ready) << fatal << "the scheduler did not stop once the child was released";
        expect(schedulerDone.get().has_value());
    } | std::tuple<SchedulerSetup<gr::scheduler::ExecutionPolicy::multiThreaded>, SchedulerSetup<gr::scheduler::ExecutionPolicy::multiThreadedBlocking>>{};
};

inline Error generateError(std::string_view msg) { return Error(msg); }

const boost::ut::suite<"reply clientRequestID assertion"> replyClientRequestIDTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using enum gr::message::Command;

    "each reply carries the ID of its own request, in arrival order"_test = [] {
        gr::MsgPortOut toBlock;
        TestBlock<int> unitTestBlock(property_map{{"name", "UnitTestBlock"}});
        gr::MsgPortIn  fromBlock;
        expect(toBlock.connect(unitTestBlock.msgIn).has_value());
        expect(unitTestBlock.msgOut.connect(fromBlock).has_value());

        emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = "", .clientRequestID = "echo#first"});
        emit<Set>(toBlock, {{"myKey", "value"}}, {.endpoint = block::property::kEcho, .serviceName = "", .clientRequestID = "echo#second"});
        unitTestBlock.processScheduledMessages();

        expect(eq(getNReplyMessages(fromBlock), 2UZ)) << fatal;
        const Message first  = consumeFirstReply(fromBlock);
        const Message second = consumeFirstReply(fromBlock);
        expectReplyClientRequestID(first, "echo#first");
        expectReplyClientRequestID(second, "echo#second");
        expect(!hasClientRequestID(first, "echo#second")) << "the reply to another request is not accepted";
        expect(!hasClientRequestID(second, "echo#first")) << "a later correct reply does not make an earlier wrong one pass";
    };

    "a reply that lost its ID is not accepted"_test = [] {
        const Message dropped{.clientRequestID = "", .endpoint = scheduler::property::kBlockEmplaced};
        expect(!hasClientRequestID(dropped, "EmplaceBlock#1"));
        expect(hasClientRequestID(dropped, ""));
    };
};

const boost::ut::suite<"emit on a message port"> emitMessageTests = [] {
    using namespace boost::ut;
    using enum gr::message::Command;

    "a message emitted from another thread arrives with its command, address and payload"_test = [] {
        gr::MsgPortOut out;
        gr::MsgPortIn  in;
        expect(out.connect(in).has_value()) << fatal;

        const property_map payload{{"gain", 2.0}};
        std::thread([&out, &payload] { gr::emit<Set>(out, payload, {.endpoint = "Settings", .serviceName = "target", .clientRequestID = "client#1"}); }).join();
        std::thread([&out] { gr::emit(out, Error("refused"), {.endpoint = "Settings"}); }).join();

        auto received = in.streamReader().get<gr::SpanReleasePolicy::ProcessAll>();
        expect(eq(received.size(), 2UZ)) << fatal;
        expect(eq(received[0].cmd, Set));
        expect(eq(received[0].serviceName, std::string("target")));
        expect(eq(received[0].endpoint, std::string("Settings")));
        expect(eq(received[0].clientRequestID, std::string("client#1")));
        expect(received[0].data.has_value() && received[0].data->contains("gain"));
        expect(eq(received[1].cmd, Notify)) << "Notify is the default";
        expect(!received[1].data.has_value()) << "an Error travels as the unexpected payload";
    };

    "an unconnected message port drops the message"_test = [] {
        gr::MsgPortOut out;
        gr::emit(out, {{"gain", 2.0}}, {.endpoint = "Settings"});
        expect(!out.isConnected());
    };
};

const boost::ut::suite messageFormatter = [] {
    using namespace boost::ut;
    using namespace std::string_literals;
    std::println("\n\nmessageFormatter test suite (explicitly verbose):");

    "message::Command-Formatter"_test = [] {
        using enum gr::message::Command;
        magic_enum::enum_for_each<Command>([](Command value) { expect(eq(std::format("{}", value), std::string(magic_enum::enum_name(value)))); });

        expect(eq(gr::message::commandName<Set>(), std::string(magic_enum::enum_name<Set>())));
    };

    "Message-Formatter"_test = [] {
        using enum gr::message::Command;
        auto loc = std::format("{}", Message{.cmd = Set, .serviceName = "MyCustomBlock", .endpoint = "<propertyName>", .data = property_map{{"key", "value"}}, .rbac = "<rbac token>"});
        std::println("Message formatter test: {}", loc);
        expect(ge(loc.size(), 0UZ));
    };

    "Error-Formatter"_test = [] {
        using enum gr::message::Command;
        auto loc1 = std::format("{}", generateError("ErrorMsg"));
        std::println("Error formatter test: {}", loc1);
        expect(ge(loc1.size(), 0UZ));

        auto loc2 = std::format("{:s}", generateError("ErrorMsg"));
        std::println("Error formatter test: {}", loc2);
        expect(ge(loc2.size(), 0UZ));

        auto loc3 = std::format("{:f}", generateError("ErrorMsg"));
        std::println("Error formatter test: {}", loc3);
        expect(ge(loc3.size(), 0UZ));

        auto loc4 = std::format("{:t}", generateError("ErrorMsg"));
        std::println("Error formatter test: {}", loc4);
        expect(ge(loc4.size(), 0UZ));
    };
};

const boost::ut::suite testExceptions = [] {
    using namespace boost::ut;
    using namespace std::string_literals;

    "test gr::exception basic functionality"_test = [] {
        gr::exception ex("test exception");
        expect(eq(std::string_view(ex.what()).substr(0, 14), "test exception"sv));
    };

    "test Error class basic functionality"_test = [] {
        const std::source_location location = std::source_location::current();
        Error                      error("test error");
        expect(eq(error.message, "test error"sv));
        expect(eq(error.methodName(), location.function_name()));
        expect(ge(error.isoTime().size(), 10UZ));
        expect(ge(error.srcLoc().size(), 10UZ));
    };

    "test Error class with std::exception"_test = [] {
        const std::source_location location = std::source_location::current();
        std::exception             stdEx;
        Error                      error(stdEx);
        expect(eq(error.message, "std::exception"sv)) << "Error message should fall back to 'std::exception'";

        gr::exception grEx("custom exception message");
        Error         errorFromGrEx(grEx);
        expect(eq(errorFromGrEx.message, "custom exception message"sv));
        expect(eq(errorFromGrEx.methodName(), location.function_name()));
        expect(ge(errorFromGrEx.isoTime().size(), 10UZ));
        expect(ge(errorFromGrEx.srcLoc().size(), 10UZ));
    };

    "test Error class with gr::exception"_test = [] {
        const std::source_location location = std::source_location::current();
        gr::exception              grEx("test gr::exception");
        Error                      error(grEx);
        expect(eq(error.message, "test gr::exception"sv));
        expect(eq(error.methodName(), location.function_name()));
        expect(ge(error.isoTime().size(), 10UZ));
        expect(ge(error.srcLoc().size(), 10UZ));
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
