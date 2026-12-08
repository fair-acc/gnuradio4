#include <boost/ut.hpp>

#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>

#include <gnuradio-4.0/GrBasicBlocks.hpp>
#include <gnuradio-4.0/GrTestingBlocks.hpp>

#include "TestBlockRegistryContext.hpp"

#include "message_utils.hpp"

#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

using namespace std::chrono_literals;
using namespace std::string_literals;

namespace ut = boost::ut;

// For messages that change graph topology, see qa_SchedulerMessages.cpp instead

// We don't like new, but this will ensure the object is alive
// when ut starts running the tests. It runs the tests when
// its static objects get destroyed, which means other static
// objects might have been destroyed before that.
TestContext* context = new TestContext(paths{}, // plugin files
    gr::blocklib::initGrBasicBlocks,            //
    gr::blocklib::initGrTestingBlocks);

const boost::ut::suite<"Graph Formatter Tests"> graphFormatterTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace gr::test;

    "Edge formatter tests"_test = [] {
        Graph                  graph;
        [[maybe_unused]] auto& source = graph.emplaceBlock<NullSource<float>>();
        [[maybe_unused]] auto& sink   = graph.emplaceBlock<NullSink<float>>();
        Edge                   edge{graph.blocks()[0UZ], {1}, graph.blocks()[1UZ], {2}, 1024, 1, "test_edge"};

        "default"_test = [&edge] {
            std::string result = std::format("{:s}", edge);
            std::println("Edge formatter - default:   {}", result);

            expect(result.contains(" ⟶ (name: 'test_edge', size: 1024, weight:  1, state: WaitingToBeConnected) ⟶")) << result;
        };

        "short names"_test = [&edge] {
            std::string result = std::format("{:s}", edge);
            std::println("Edge formatter - short 's': {}", result);

            expect(result.contains(" ⟶ (name: 'test_edge', size: 1024, weight:  1, state: WaitingToBeConnected) ⟶")) << result;
        };

        "long names"_test = [&edge] {
            std::string result = std::format("{:l}", edge);
            std::println("Edge formatter - long  'l': {}", result);

            expect(result.contains(" ⟶ (name: 'test_edge', size: 1024, weight:  1, state: WaitingToBeConnected) ⟶")) << result;
        };
    };
};

const boost::ut::suite GraphMessageTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace gr::test;
    using enum gr::message::Command;

    expect(fatal(gt(std::ranges::distance(context->registry.snapshot().blocks()), 0))) << "didn't register any blocks";
    std::println("registered blocks:");
    for (const gr::module::InstanceEntry& entry : context->registry.snapshot().blocks()) {
        std::println("    block: {} ({})", entry.name, entry.typeName);
    }

    "BlockRegistry tests"_test = [] {
        // a graph's registry and inspection requests are answered by the scheduler that serves it, with the scheduler's block registry
        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        scheduler.attachBlockRegistry(context->registry);
        expect(scheduler.exchange(gr::Graph()).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        "Get available block types"_test = [&] {
            emit<Get>(toScheduler, {}, {.endpoint = graph::property::kRegistryBlockTypes, .serviceName = scheduler.graph().unique_name, .clientRequestID = "RegistryBlockTypes#1"});
            scheduler.processScheduledMessages();

            expect(eq(getNReplyMessages(fromScheduler), 1UZ));
            const Message reply = consumeFirstReply(fromScheduler);
            gr::testing::expectReplyClientRequestID(reply, "RegistryBlockTypes#1");
            expect(eq(gr::message::serviceName(reply), std::string(scheduler.graph().unique_name))) << "the reply comes from the graph it was addressed to";

            if (gr::message::data(reply).has_value()) {
                const gr::ValueMapView dataMap    = gr::message::data(reply).value();
                auto                   foundTypes = dataMap.find(gr::message::key::kTypes);
                if (foundTypes != dataMap.end()) {
                    const Value typesEntry = (*foundTypes).second; // bind to lvalue; ValueMap iter yields by value
                    if (typesEntry.holds<Tensor<Value>>()) {
                        std::vector<std::string> expectedBlockTypes;
                        for (const module::InstanceEntry& entry : context->registry.snapshot().blocks()) {
                            expectedBlockTypes.emplace_back(entry.name.empty() ? entry.typeName : entry.name);
                        }
                        std::ranges::sort(expectedBlockTypes);
                        expectedBlockTypes.erase(std::ranges::unique(expectedBlockTypes).begin(), expectedBlockTypes.end());
                        auto blockTypes = gr::test::getValueOrFail<std::vector<std::string>>(typesEntry);
                        std::ranges::sort(blockTypes);
                        expect(eq(expectedBlockTypes, blockTypes));
                    } else {
                        expect(false) << "`types` data type is not a Tensor<Value>";
                    }
                } else {
                    expect(false) << "`types` key not found";
                }
            } else {
                expect(false) << std::format("data has no value - error: {}", gr::message::data(reply).error());
            }
        };

        std::ignore = scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = scheduler.changeStateTo(lifecycle::State::STOPPED);
    };
    "SchedulerRegistry tests"_test = [] {
        BlockRegistry blockRegistry;
        expect(blockRegistry.insert<gr::scheduler::Simple<>>().has_value()) << fatal;

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        scheduler.attachBlockRegistry(blockRegistry);
        expect(scheduler.exchange(gr::Graph()).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        "Get available scheduler types"_test = [&] {
            emit<Get>(toScheduler, {}, {.endpoint = graph::property::kRegistrySchedulerTypes, .serviceName = scheduler.graph().unique_name, .clientRequestID = "RegistrySchedulerTypes#1"});
            expect(nothrow([&] { scheduler.processScheduledMessages(); })) << "manually execute processing of messages";

            expect(eq(getNReplyMessages(fromScheduler), 1UZ)) << fatal;
            const Message reply = consumeFirstReply(fromScheduler);
            gr::testing::expectReplyClientRequestID(reply, "RegistrySchedulerTypes#1");
            expect(eq(gr::message::serviceName(reply), std::string(scheduler.graph().unique_name))) << "the reply comes from the graph it was addressed to";
            expect(eq(gr::message::endpoint(reply), std::string(graph::property::kRegistrySchedulerTypes)));

            expect(gr::message::data(reply).has_value()) << fatal;
            const auto foundTypes = gr::message::data(reply).value().find_value(message::key::kTypes);
            expect(foundTypes.has_value()) << fatal << "`types` key not found";
            auto schedulerTypes = gr::test::getValueOrFail<std::vector<std::string>>(foundTypes.value());
            std::ranges::sort(schedulerTypes);

            expect(std::ranges::contains(schedulerTypes, std::string(gr::meta::type_name<gr::scheduler::Simple<>>()))) << "the registered scheduler type is listed";
        };

        std::ignore = scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = scheduler.changeStateTo(lifecycle::State::STOPPED);
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
