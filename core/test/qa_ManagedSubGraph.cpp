#include <boost/ut.hpp>
#include <future>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/SchedulerModel.hpp>
#include <gnuradio-4.0/basic/ClockSource.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>
#include <gnuradio-4.0/testing/SettingsChangeRecorder.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include "message_utils.hpp"

namespace gr::subgraph_test {

using namespace std::chrono_literals;
using namespace std::string_literals;

using namespace boost::ut;
using namespace gr;
using namespace gr::message;

using namespace gr::testing;

template<typename T>
struct DemoSubSchedulerResult {
    using Scheduler = gr::scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded>;
    using Wrapper   = SchedulerWrapper<Scheduler>;

    std::shared_ptr<gr::BlockModel> scheduler;
    std::string                     schedulerUniqueName;

    Wrapper*                                wrapper          = nullptr;
    gr::testing::Copy<T>*                   pass1            = nullptr;
    gr::testing::Copy<T>*                   pass2            = nullptr;
    gr::testing::SettingsChangeRecorder<T>* settingsRecorder = nullptr;

    DemoSubSchedulerResult() {}

    // Dedicated pool for nested sub-schedulers: prevents deadlock when the outer
    // multiThreaded scheduler already holds every slot of the 2-thread default_cpu pool.
    static constexpr std::string_view kSubSchedulerPoolId = "sub_scheduler_cpu";

    void setGraph(gr::Graph&& graph) {
        scheduler           = std::static_pointer_cast<BlockModel>(std::make_shared<Wrapper>(gr::property_map{{"poolName", kSubSchedulerPoolId}}));
        schedulerUniqueName = scheduler->uniqueName();
        wrapper             = static_cast<Wrapper*>(scheduler.get());
        wrapper->setGraph(std::move(graph));
    }
};

template<typename T>
DemoSubSchedulerResult<T> createDemoSubScheduler() {
    DemoSubSchedulerResult<T> result;
    gr::Graph                 graph;
    result.pass1 = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    result.pass2 = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    // We have a delayed connection to CountingSink, the scheduler shouldn't
    // stop before the connection is established just because pass2 doesn't
    // have a downstream connection yet
    result.pass2->disconnect_on_done = false;
    expect(graph.connect(*result.pass1, "out", *result.pass2, "in").has_value());
    result.setGraph(std::move(graph));
    return result;
}

template<typename T>
DemoSubSchedulerResult<T> createDemoSubSchedulerWithSettings() {
    DemoSubSchedulerResult<T> result;
    gr::Graph                 graph;
    result.pass1            = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    result.pass2            = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    result.settingsRecorder = std::addressof(graph.template emplaceBlock<gr::testing::SettingsChangeRecorder<T>>());
    expect(graph.connect(*result.pass1, "out", *result.pass2, "in").has_value());
    result.setGraph(std::move(graph));
    return result;
}

const boost::ut::suite BasicSchedulerWrapperTests = [] {
    using namespace gr;
    using Scheduler = gr::scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded>;

    "Instantiate scheduler wrapper"_test = [&] {
        SchedulerWrapper<Scheduler> scheduler;
        scheduler.setGraph(gr::Graph());
    };

    "Add scheduler wrapper to a graph"_test = [&] {
        auto scheduler = std::static_pointer_cast<BlockModel>(std::make_shared<SchedulerWrapper<Scheduler>>());

        gr::Graph graph;
        graph.addBlock(std::move(scheduler));
    };
};

void setCustomDefaultThreadPool() {
    auto cpu = std::make_shared<thread_pool::ThreadPoolWrapper>(std::make_unique<thread_pool::BasicThreadPool>(std::string(thread_pool::kDefaultCpuPoolId), thread_pool::TaskType::CPU_BOUND, 2U, 2U), "CPU");
    gr::thread_pool::Manager::instance().replacePool(std::string(thread_pool::kDefaultCpuPoolId), std::move(cpu));

    auto subCpu = std::make_shared<thread_pool::ThreadPoolWrapper>(std::make_unique<thread_pool::BasicThreadPool>(std::string(DemoSubSchedulerResult<float>::kSubSchedulerPoolId), thread_pool::TaskType::CPU_BOUND, 2U, 2U), "CPU");
    std::ignore = gr::thread_pool::Manager::instance().registerPool(std::string(DemoSubSchedulerResult<float>::kSubSchedulerPoolId), std::move(subCpu)); // "already registered" is the recoverable case — reuse from previous suite
}

const boost::ut::suite ManagedSubGraph = [] {
    setCustomDefaultThreadPool();

    using Scheduler = gr::scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded>;

    "lifecycle_subscheduler"_test = [] {
        using namespace std::string_literals;
        using namespace boost::ut;
        using namespace gr;
        using enum gr::message::Command;

        gr::Graph graph;

        // Basic source and sink
        [[maybe_unused]] auto& source = graph.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        [[maybe_unused]] auto& sink   = graph.emplaceBlock<CountingSink<float>>();

        // Sub-scheduler with a single block inside
        auto       demo              = createDemoSubScheduler<float>();
        auto       subSchedulerBlock = graph.addBlock(std::move(demo.scheduler));
        gr::Graph* subGraph          = subSchedulerBlock->graph();
        auto*      schedModel        = gr::scheduler::detail::asSchedulerModel(*subSchedulerBlock);

        expect(schedModel != nullptr) << "schedModel should not be null";
        expect(subGraph != nullptr) << "subGraph should not be null";
        expect(subGraph->state() == lifecycle::State::IDLE) << std::format("subGraph state should be IDLE - actual: {}", magic_enum::enum_name(subGraph->state()));
        expect(subSchedulerBlock->state() == lifecycle::State::IDLE) << std::format("subSchedulerBlock state should be IDLE - actual: {}", magic_enum::enum_name(subSchedulerBlock->state()));

        // Connecting the message ports
        Scheduler scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry()); // explicit, so the test also runs in `EMBEDDED` builds, which have no default registry
        if (auto ret = scheduler.exchange(std::move(graph)); !ret) {
            expect(false) << std::format("couldn't initialise scheduler. error: {}", ret.error()) << fatal;
        }

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        expect(scheduler.state() == lifecycle::State::IDLE) << std::format("scheduler state should be IDLE - actual: {}", magic_enum::enum_name(scheduler.state()));

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_ManagedSubGraph", scheduler);
        const auto stopAndJoinSchedulerThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThreadHandle);

        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler is not running";

        // Check the state of the sub-blocks before the state of the sub-scheduler, as the scheduler might be running
        // but still updating children states
        expect(eq(subGraph->blocks().size(), 2UZ)) << "subGraph should have 2 blocks";
        expect(eq(scheduler.graph().blocks().size(), 3UZ)) << "Graph should contain source->(copy->copy)->sink";

        auto allSubBlocksInState = [&subGraph](lifecycle::State target) { return std::ranges::all_of(subGraph->blocks(), [target](const auto& b) { return b->state() == target; }); };
        auto subBlockStates      = [&subGraph] {
            std::string result;
            for (const auto& b : subGraph->blocks()) {
                result += std::format("  {} -> {}\n", b->uniqueName(), magic_enum::enum_name(b->state()));
            }
            return result;
        };

        expect(awaitCondition(scheduler, [&] { return allSubBlocksInState(lifecycle::State::RUNNING); })) << std::format("not all sub-graph blocks are RUNNING:\n{}", subBlockStates());
        expect(subSchedulerBlock->state() == lifecycle::State::RUNNING) << "sub-scheduler is not running";

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, demo.wrapper->uniqueName(), graph::property::kSubgraphExportPort, //
            property_map{{gr::message::key::kUniqueName, std::string_view(demo.pass2->unique_name)}, {gr::message::key::kPortDirection, "output"}, {gr::message::key::kPortName, "out"}, {gr::message::key::kExportedName, "outExp"}, {gr::message::key::kExportFlag, true}}, [](const Message& reply) { return gr::message::endpoint(reply) == graph::property::kSubgraphExportedPort; });

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, demo.wrapper->uniqueName(), graph::property::kSubgraphExportPort, //
            property_map{{gr::message::key::kUniqueName, std::string_view(demo.pass1->unique_name)}, {gr::message::key::kPortDirection, "input"}, {gr::message::key::kPortName, "in"}, {gr::message::key::kExportedName, "inExp"}, {gr::message::key::kExportFlag, true}}, [](const Message& reply) { return gr::message::endpoint(reply) == graph::property::kSubgraphExportedPort; });

        expect(eq(demo.wrapper->dynamicPortsSize(PortDirection::INPUT), 1UZ));
        expect(eq(demo.wrapper->dynamicPortsSize(PortDirection::OUTPUT), 1UZ));

        // Make connections
        sendAndWaitMessageEmplaceEdge(toScheduler, fromScheduler, source.unique_name, "out", std::string(demo.wrapper->uniqueName()), "inExp", scheduler.unique_name);
        sendAndWaitMessageEmplaceEdge(toScheduler, fromScheduler, std::string(demo.wrapper->uniqueName()), "outExp", sink.unique_name, "in", scheduler.unique_name);

        // Get the whole graph
        {
            auto msg = testing::sendAndWaitForReply<Get>(toScheduler, fromScheduler, scheduler.graph().unique_name /* serviceName */, graph::property::kGraphInspect /* endpoint */, property_map{} /* data */, [](const Message& reply) { return gr::message::endpoint(reply) == graph::property::kGraphInspected; });
            expect(msg.has_value()) << "msg should have a value";
            const gr::ValueMapView data     = gr::message::data(msg.value()).value();
            const auto&            children = gr::test::getValueOrFail<property_map>(data.find_value("children").value());
            expect(eq(children.size(), 3UZ));

            const auto& edges = gr::test::getValueOrFail<property_map>(data.find_value("edges").value());
            expect(eq(edges.size(), 2UZ));

            std::size_t subGraphInConnections  = 0UZ;
            std::size_t subGraphOutConnections = 0UZ;

            for (const auto& [index, edgeValue] : edges) {
                const auto& edge = gr::test::getValueOrFail<property_map>(edgeValue);
                if (gr::test::getValueOrFail<std::string>(edge.find_value("destination_block").value()) == demo.wrapper->uniqueName()) {
                    subGraphInConnections++;
                }
                if (gr::test::getValueOrFail<std::string>(edge.find_value("source_block").value()) == demo.wrapper->uniqueName()) {
                    subGraphOutConnections++;
                }
            }

            // Check that the subgraph is connected properly
            expect(eq(subGraphInConnections, 1UZ));
            expect(eq(subGraphOutConnections, 1UZ));

            // Check subgraph topology
            const auto& subGraphData   = gr::test::getValueOrFail<property_map>(children.find_value(demo.wrapper->uniqueName()).value());
            const auto& subGraphGraph  = gr::test::getValueOrFail<property_map>(subGraphData.find_value("graph").value());
            const auto& subGraphBlocks = gr::test::getValueOrFail<Tensor<Value>>(subGraphGraph.find_value("blocks").value());
            const auto& subGraphConns  = gr::test::getValueOrFail<Tensor<Value>>(subGraphGraph.find_value("connections").value());
            expect(eq(subGraphBlocks.size(), 2UZ));
            expect(eq(subGraphConns.size(), 1UZ));
        }

        // Pause scheduler
        expect(scheduler.state() == lifecycle::State::RUNNING) << std::format("scheduler should be running before pause - actual: {}", magic_enum::enum_name(scheduler.state()));
        expect(scheduler.changeStateTo(lifecycle::State::REQUESTED_PAUSE).has_value()) << "could switch to REQUESTED_PAUSE?";

        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::PAUSED; })) << std::format("scheduler should be paused - actual: {}", magic_enum::enum_name(scheduler.state()));
        expect(awaitCondition(scheduler, [&] { return allSubBlocksInState(lifecycle::State::PAUSED); })) << std::format("not all sub-graph blocks are PAUSED:\n{}", subBlockStates());

        // Resume scheduler
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << "could switch to RUNNING?";
        expect(awaitCondition(scheduler, [&] { return allSubBlocksInState(lifecycle::State::RUNNING); })) << std::format("not all sub-graph blocks are RUNNING after resume:\n{}", subBlockStates());
        expect(scheduler.state() == lifecycle::State::RUNNING) << std::format("scheduler should be running - actual: {}", magic_enum::enum_name(scheduler.state()));
        expect(subSchedulerBlock->state() == lifecycle::State::RUNNING) << std::format("sub-scheduler should be running - actual: {}", magic_enum::enum_name(subSchedulerBlock->state()));

        // Stop scheduler

        scheduler.requestStop();

        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::STOPPED; })) << std::format("scheduler should be stopped - actual: {}", magic_enum::enum_name(scheduler.state()));

        auto schedulerRet = schedulerThreadHandle.get();
        if (!schedulerRet.has_value()) {
            expect(false) << std::format("scheduler.runAndWait() failed:\n{}\n", schedulerRet.error());
        }

        expect(subSchedulerBlock->state() == lifecycle::State::STOPPED) << std::format("sub-scheduler should be stopped - actual: {}", magic_enum::enum_name(subSchedulerBlock->state()));

        expect(awaitCondition(scheduler, [&] { return allSubBlocksInState(lifecycle::State::STOPPED); })) << std::format("not all sub-graph blocks are STOPPED:\n{}", subBlockStates());

        // return to initial state
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << "could not switch to INITIALISED?";
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; })) << "scheduler INITIALISED w/ timeout";

        expect(awaitCondition(scheduler, [&] { return allSubBlocksInState(lifecycle::State::INITIALISED); })) << std::format("not all sub-graph blocks are INITIALISED:\n{}", subBlockStates());
        expect(scheduler.state() == lifecycle::State::INITIALISED) << std::format("scheduler INITIALISED - actual: {}\n", magic_enum::enum_name(scheduler.state()));
        expect(subSchedulerBlock->state() == lifecycle::State::INITIALISED) << std::format("sub-scheduler should be stopped - actual: {}", magic_enum::enum_name(subSchedulerBlock->state()));
    };

    "run a nested managed subgraph which has exported ports already connected before being added to the scheduler"_test = [] {
        using namespace std::string_literals;
        using namespace boost::ut;
        using namespace gr;

        gr::Graph initGraph;
        auto&     source = initGraph.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        auto&     sink   = initGraph.emplaceBlock<CountingSink<float>>();

        gr::Graph subContents;
        auto&     copy          = subContents.emplaceBlock<gr::testing::Copy<float>>();
        copy.disconnect_on_done = false;

        auto wrapper = std::make_shared<SchedulerWrapper<Scheduler>>(gr::property_map{{"poolName", std::string(DemoSubSchedulerResult<float>::kSubSchedulerPoolId)}});
        wrapper->setGraph(std::move(subContents));
        const std::shared_ptr<BlockModel> subSchedulerBlock = initGraph.addBlock(std::static_pointer_cast<BlockModel>(wrapper));

        expect(wrapper->exportPort(true, copy.unique_name, PortDirection::INPUT, "in", "inExp").has_value()) << fatal;
        expect(wrapper->exportPort(true, copy.unique_name, PortDirection::OUTPUT, "out", "outExp").has_value()) << fatal;

        const std::shared_ptr<BlockModel> sourceModel = graph::findBlock(initGraph, source).value();
        const std::shared_ptr<BlockModel> sinkModel   = graph::findBlock(initGraph, sink).value();
        expect(initGraph.connect(sourceModel, PortDefinition("out"), subSchedulerBlock, PortDefinition("inExp")).has_value()) << fatal;
        expect(initGraph.connect(subSchedulerBlock, PortDefinition("outExp"), sinkModel, PortDefinition("in")).has_value()) << fatal;

        // We need to explicitly use singlethreaded scheduler here, instead of the this test's Scheduler class, because a multithreaded
        // scheduler's strategy is to dispatch min(poolSize, numBlocks) workers. We already start a thread from the same pool to do
        // runAndWait(), so pool size is not actually an accurate number for how many threads can be spawned by the pool
        //
        // TODO: don't take up threads from the pool, or give the scheduler its own pool, or maybe add a concept of reserving a # of
        // threads in a thread pool/checking how many can be reserved. the # of threads used by a scheduler is just preference
        // and it can still operate if fewer are available than expected
        scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded> scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("couldn't initialise scheduler. error: {}", ret.error()) << fatal;
        }

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_ManagedSubGraph::boundary", scheduler);
        const auto stopAndJoinSchedulerThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThreadHandle);
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";

        const gr::Size_t firstCount = sink.count;
        expect(awaitCondition(4s, [&sink, firstCount] { return sink.count > firstCount; })) << "the entire graph is connected, through the nested subgraph";

        scheduler.requestStop();
        auto schedulerRet = schedulerThreadHandle.get();
        if (!schedulerRet.has_value()) {
            expect(false) << std::format("scheduler.runAndWait() failed:\n{}\n", schedulerRet.error());
        }
    };
};

struct FailsOnFirstCall : gr::Block<FailsOnFirstCall> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(FailsOnFirstCall, in, out);

    [[nodiscard]] gr::work::Status processBulk(gr::InputSpanLike auto& input, gr::OutputSpanLike auto& output) {
        std::ignore = input.consume(0UZ);
        output.publish(0UZ);
        return gr::work::Status::ERROR;
    }
};

const boost::ut::suite<"nested scheduler lifecycle"> NestedLifecycleTests_ = [] {
    "a parent finishes by itself once the graph of its nested scheduler has ended"_test = [] {
        gr::Graph parent;
        auto&     source = parent.emplaceBlock<CountingSource<float>>({{"n_samples_max", gr::Size_t{1000U}}});
        auto&     sink   = parent.emplaceBlock<CountingSink<float>>();

        gr::Graph nestedMembers;
        auto&     copy   = nestedMembers.emplaceBlock<gr::testing::Copy<float>>();
        auto      nested = std::make_shared<SchedulerWrapper<scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded>>>();
        nested->setGraph(std::move(nestedMembers));
        const std::shared_ptr<BlockModel> nestedBlock = parent.addBlock(std::static_pointer_cast<BlockModel>(nested));
        expect(nested->exportPort(true, copy.unique_name, PortDirection::INPUT, "in", "inExp").has_value()) << fatal;
        expect(nested->exportPort(true, copy.unique_name, PortDirection::OUTPUT, "out", "outExp").has_value()) << fatal;
        expect(parent.connect(graph::findBlock(parent, source).value(), PortDefinition("out"), nestedBlock, PortDefinition("inExp")).has_value()) << fatal;
        expect(parent.connect(nestedBlock, PortDefinition("outExp"), graph::findBlock(parent, sink).value(), PortDefinition("in")).has_value()) << fatal;

        scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(parent)).has_value()) << fatal;
        auto       runner   = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
        const bool finished = runner.wait_for(10s) == std::future_status::ready;
        expect(finished) << "a nested scheduler whose graph ended must report DONE, or its parent waits forever";
        if (!finished) {
            scheduler.requestStop();
        }
        expect(runner.get().has_value());
        expect(eq(sink.count.value, gr::Size_t{1000U})) << "every sample crossed the nested scheduler";
    };

    "a member error in a nested scheduler stops its parent with an error"_test = [] {
        gr::Graph parent;
        auto&     source = parent.emplaceBlock<CountingSource<float>>({{"n_samples_max", gr::Size_t{1000U}}});
        auto&     sink   = parent.emplaceBlock<CountingSink<float>>();

        gr::Graph nestedMembers;
        auto&     failing = nestedMembers.emplaceBlock<FailsOnFirstCall>();
        auto      nested  = std::make_shared<SchedulerWrapper<scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded>>>();
        nested->setGraph(std::move(nestedMembers));
        const std::shared_ptr<BlockModel> nestedBlock = parent.addBlock(std::static_pointer_cast<BlockModel>(nested));
        expect(nested->exportPort(true, failing.unique_name, PortDirection::INPUT, "in", "inExp").has_value()) << fatal;
        expect(nested->exportPort(true, failing.unique_name, PortDirection::OUTPUT, "out", "outExp").has_value()) << fatal;
        expect(parent.connect(graph::findBlock(parent, source).value(), PortDefinition("out"), nestedBlock, PortDefinition("inExp")).has_value()) << fatal;
        expect(parent.connect(nestedBlock, PortDefinition("outExp"), graph::findBlock(parent, sink).value(), PortDefinition("in")).has_value()) << fatal;

        scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(parent)).has_value()) << fatal;
        auto       runner   = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
        const bool finished = runner.wait_for(10s) == std::future_status::ready;
        expect(finished) << "a nested scheduler that failed must report ERROR, or its parent waits forever";
        if (!finished) {
            scheduler.requestStop();
        }
        std::ignore = runner.get();
        expect(scheduler.state() == lifecycle::State::ERROR) << std::format("parent state: {}", gr::meta::enumName(scheduler.state()).value_or("?"));
    };

    "a parent run again after an error in its nested scheduler ends that run too, with an error, instead of terminating"_test = [] {
        gr::Graph parent;
        auto&     source = parent.emplaceBlock<CountingSource<float>>({{"n_samples_max", gr::Size_t{1000U}}});
        auto&     sink   = parent.emplaceBlock<CountingSink<float>>();

        gr::Graph nestedMembers;
        auto&     failing = nestedMembers.emplaceBlock<FailsOnFirstCall>();
        auto      nested  = std::make_shared<SchedulerWrapper<scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded>>>();
        nested->setGraph(std::move(nestedMembers));
        const std::shared_ptr<BlockModel> nestedBlock = parent.addBlock(std::static_pointer_cast<BlockModel>(nested));
        expect(nested->exportPort(true, failing.unique_name, PortDirection::INPUT, "in", "inExp").has_value()) << fatal;
        expect(nested->exportPort(true, failing.unique_name, PortDirection::OUTPUT, "out", "outExp").has_value()) << fatal;
        expect(parent.connect(graph::findBlock(parent, source).value(), PortDefinition("out"), nestedBlock, PortDefinition("inExp")).has_value()) << fatal;
        expect(parent.connect(nestedBlock, PortDefinition("outExp"), graph::findBlock(parent, sink).value(), PortDefinition("in")).has_value()) << fatal;

        scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(parent)).has_value()) << fatal;
        for (const std::string_view run : {"first", "second"}) {
            auto       runner   = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
            const bool finished = runner.wait_for(10s) == std::future_status::ready;
            expect(finished) << std::format("the {} run ends", run);
            if (!finished) {
                scheduler.requestStop();
            }
            const std::expected<void, gr::Error> ran = runner.get();
            expect(!ran.has_value() || scheduler.state() == lifecycle::State::ERROR) << std::format("the {} run reports its failure, the parent is in {}", run, gr::meta::enumName(scheduler.state()).value_or("?"));
        }
    };

    "a nested scheduler whose blocks finish first reports STOPPED, and stays STOPPED once its parent stops"_test = [] {
        using enum lifecycle::State;
        gr::Graph members;
        auto&     copy   = members.emplaceBlock<gr::testing::Copy<float>>();
        auto      nested = std::make_shared<SchedulerWrapper<scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded>>>();
        nested->setGraph(std::move(members));

        gr::Graph parent;
        auto&     source  = parent.emplaceBlock<CountingSource<float>>({{"n_samples_max", gr::Size_t{1000U}}});
        auto&     sink    = parent.emplaceBlock<AtomicCountingSink<float>>();
        auto&     endless = parent.emplaceBlock<NullSource<float>>();
        auto&     drain   = parent.emplaceBlock<NullSink<float>>();
        expect(parent.connect<"out", "in">(endless, drain).has_value()) << fatal;
        const std::shared_ptr<BlockModel> nestedBlock = parent.addBlock(std::static_pointer_cast<BlockModel>(nested));
        expect(nested->exportPort(true, copy.unique_name, PortDirection::INPUT, "in", "inExp").has_value()) << fatal;
        expect(nested->exportPort(true, copy.unique_name, PortDirection::OUTPUT, "out", "outExp").has_value()) << fatal;
        expect(parent.connect(graph::findBlock(parent, source).value(), PortDefinition("out"), nestedBlock, PortDefinition("inExp")).has_value()) << fatal;
        expect(parent.connect(nestedBlock, PortDefinition("outExp"), graph::findBlock(parent, sink).value(), PortDefinition("in")).has_value()) << fatal;

        scheduler::Simple<scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(parent)).has_value()) << fatal;
        auto runner = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
        expect(awaitCondition(4s, [&nested] { return nested->state() == STOPPED; })) << std::format("the nested run is still {} after its blocks finished", gr::meta::enumName(nested->state()).value_or("?"));
        expect(awaitCondition(4s, [&sink] { return sink.loadCount() == 1000U; })) << std::format("{} of 1000 samples crossed the nested scheduler", sink.loadCount());
        expect(scheduler.state() == RUNNING) << "the parent keeps running";

        scheduler.requestStop();
        expect(runner.wait_for(10s) == std::future_status::ready) << fatal << "the parent does not stop";
        expect(runner.get().has_value());
        expect(nested->state() == STOPPED) << std::format("the nested scheduler is {} after its parent stopped", gr::meta::enumName(nested->state()).value_or("?"));
    };
};

const boost::ut::suite ExportPortsTests_ = [] {
    "Test if port export messages work"_test = [] {
        using namespace std::string_literals;
        using namespace boost::ut;
        using namespace gr;
        using enum gr::message::Command;

        gr::Graph initGraph;

        // Basic source and sink
        auto& source = initGraph.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        auto demo = createDemoSubScheduler<float>();
        initGraph.addBlock(std::move(demo.scheduler));

        // Connecting the message ports
        gr::scheduler::Simple scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        const auto&    graph = scheduler.graph();
        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_HierBlock::scheduler", scheduler);
        const auto stopAndJoinSchedulerThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThreadHandle);
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";
        expect(scheduler.state() == lifecycle::State::RUNNING) << "scheduler thread up and running";

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, demo.schedulerUniqueName, graph::property::kSubgraphExportPort,                                                                                                                               //
            property_map{{gr::message::key::kUniqueName, demo.pass2->unique_name.value()}, {gr::message::key::kPortDirection, "output"}, {gr::message::key::kPortName, "out"}, {gr::message::key::kExportedName, "outExp"}, {gr::message::key::kExportFlag, true}}, //
            ReplyChecker{.expectedEndpoint = graph::property::kSubgraphExportedPort});
        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, demo.schedulerUniqueName, graph::property::kSubgraphExportPort,                                                                                                                            //
            property_map{{gr::message::key::kUniqueName, demo.pass1->unique_name.value()}, {gr::message::key::kPortDirection, "input"}, {gr::message::key::kPortName, "in"}, {gr::message::key::kExportedName, "inExp"}, {gr::message::key::kExportFlag, true}}, //
            ReplyChecker{.expectedEndpoint = graph::property::kSubgraphExportedPort});

        for (const auto& block : graph.blocks()) {
            std::println("block in list: {} - state() : {}", block->name(), magic_enum::enum_name(block->state()));
        }
        expect(eq(graph.blocks().size(), 3UZ)) << "should contain source->(copy->copy)->sink";

        // Make connections
        sendAndWaitMessageEmplaceEdge(toScheduler, fromScheduler, source.unique_name, "out", demo.schedulerUniqueName, "inExp", scheduler.unique_name);
        sendAndWaitMessageEmplaceEdge(toScheduler, fromScheduler, demo.schedulerUniqueName, "outExp", sink.unique_name, "in", scheduler.unique_name);

        // Get the whole graph
        {
            testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, graph.unique_name /* serviceName */, //
                graph::property::kGraphInspect /* endpoint */, property_map{} /* data */, [&](const Message& reply) {
                    if (gr::message::endpoint(reply) != graph::property::kGraphInspected) {
                        return false;
                    }

                    const gr::ValueMapView data     = gr::message::data(reply).value();
                    const auto&            children = gr::test::getValueOrFail<property_map>(data.find_value("children").value());
                    expect(eq(children.size(), 3UZ));

                    const auto& edges = gr::test::getValueOrFail<property_map>(data.find_value("edges").value());
                    expect(eq(edges.size(), 2UZ));

                    std::size_t subGraphInConnections  = 0UZ;
                    std::size_t subGraphOutConnections = 0UZ;

                    // Check that the subgraph is connected properly

                    for (const auto& [index, edgeValue] : edges) {
                        const auto& edge = gr::test::getValueOrFail<property_map>(edgeValue);
                        if (gr::test::getValueOrFail<std::string>(edge.find_value("destination_block").value()) == demo.schedulerUniqueName) {
                            subGraphInConnections++;
                        }
                        if (gr::test::getValueOrFail<std::string>(edge.find_value("source_block").value()) == demo.schedulerUniqueName) {
                            subGraphOutConnections++;
                        }
                    }
                    expect(eq(subGraphInConnections, 1UZ));
                    expect(eq(subGraphOutConnections, 1UZ));

                    // Check subgraph topology
                    const auto& subGraphData   = gr::test::getValueOrFail<property_map>(children.find_value(demo.schedulerUniqueName).value());
                    const auto& subGraphGraph  = gr::test::getValueOrFail<property_map>(subGraphData.find_value("graph").value());
                    const auto& subGraphBlocks = gr::test::getValueOrFail<Tensor<Value>>(subGraphGraph.find_value("blocks").value());
                    const auto& subGraphConns  = gr::test::getValueOrFail<Tensor<Value>>(subGraphGraph.find_value("connections").value());
                    expect(eq(subGraphBlocks.size(), 2UZ));
                    expect(eq(subGraphConns.size(), 1UZ));
                    return true;
                });
        }

        // Stopping scheduler
        scheduler.requestStop();
        auto schedulerRet = schedulerThreadHandle.get();
        if (!schedulerRet.has_value()) {
            expect(false) << std::format("scheduler.runAndWait() failed:\n{}\n", schedulerRet.error());
        }

        // return to initial state
        const auto initRet = scheduler.changeStateTo(lifecycle::State::INITIALISED);
        expect(initRet.has_value()) << [&initRet] { return std::format("could switch to INITIALISED - error: {}", initRet.error()); };
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; })) << "scheduler INITIALISED w/ timeout";
        expect(scheduler.state() == lifecycle::State::INITIALISED) << std::format("scheduler INITIALISED - actual: {}\n", magic_enum::enum_name(scheduler.state()));
    };
};

const boost::ut::suite GraphInspectYamlTests_ = [] {
    setCustomDefaultThreadPool();
    using Scheduler = gr::scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded>;

    "kGraphInspect returns yaml when serialization_format is yaml"_test = [] {
        using enum gr::message::Command;

        gr::Graph              initGraph;
        [[maybe_unused]] auto& source = initGraph.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        [[maybe_unused]] auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        auto demo = createDemoSubScheduler<float>();
        initGraph.addBlock(std::move(demo.scheduler));

        Scheduler scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        const auto& graph = scheduler.graph();

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_GraphInspectYaml_managed", scheduler);
        const auto stopAndJoinSchedulerThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThreadHandle);
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler running";

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, graph.unique_name,                     //
            graph::property::kGraphInspect, property_map{{gr::message::key::kSerializationFormat, "yaml"s}}, //
            [](const Message& reply) {
                if (gr::message::endpoint(reply) != graph::property::kGraphInspected) {
                    return false;
                }
                const gr::ValueMapView data     = gr::message::data(reply).value();
                const auto             yamlData = data.find(gr::message::key::kYaml);
                expect(yamlData != data.cend()) << "gr:yaml must be present";
                if (yamlData != data.cend()) {
                    const auto yamlStr = gr::test::getValueOrFail<std::string>((*yamlData).second);
                    expect(!yamlStr.empty()) << "gr:yaml must not be empty";
                    expect(yamlStr.find("unique_name") != std::string::npos) << "the YAML names the blocks it describes";
                }
                return true;
            });

        scheduler.requestStop();
        std::ignore = schedulerThreadHandle.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; }));
    };
};

const boost::ut::suite SchedulerInspectTests_ = [] {
    setCustomDefaultThreadPool();
    using Scheduler = gr::scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded>;

    "kSchedulerInspect returns non-yaml graph structure"_test = [] {
        using enum gr::message::Command;

        gr::Graph              initGraph;
        [[maybe_unused]] auto& source = initGraph.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        [[maybe_unused]] auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        auto demo = createDemoSubScheduler<float>();
        initGraph.addBlock(std::move(demo.scheduler));

        Scheduler scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        const auto& graph = scheduler.graph();

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_SchedulerInspect_managed", scheduler);
        const auto stopAndJoinSchedulerThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThreadHandle);
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler running";

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, scheduler.unique_name, //
            scheduler::property::kSchedulerInspect, property_map{},                          //
            [&](const Message& reply) {
                if (gr::message::endpoint(reply) != scheduler::property::kSchedulerInspected) {
                    return false;
                }
                const gr::ValueMapView data     = gr::message::data(reply).value();
                const auto&            children = gr::test::getValueOrFail<property_map>(data.find_value("children").value());
                expect(eq(children.size(), 1UZ)) << "scheduler children should contain the graph";

                const auto& graphData     = gr::test::getValueOrFail<property_map>(children.find_value(graph.unique_name).value());
                const auto& graphChildren = gr::test::getValueOrFail<property_map>(graphData.find_value("children").value());
                expect(eq(graphChildren.size(), 3UZ)) << "graph has source, sink, sub-scheduler";

                const auto& graphEdges = gr::test::getValueOrFail<property_map>(graphData.find_value("edges").value());
                expect(eq(graphEdges.size(), 0UZ)) << "no edges (not connected in this test)";
                return true;
            });

        scheduler.requestStop();
        std::ignore = schedulerThreadHandle.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; }));
    };

    "kSchedulerInspect returns yaml when serialization_format is yaml"_test = [] {
        using enum gr::message::Command;

        gr::Graph              initGraph;
        [[maybe_unused]] auto& source = initGraph.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        [[maybe_unused]] auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();
        auto                   demo   = createDemoSubScheduler<float>();
        initGraph.addBlock(std::move(demo.scheduler));

        Scheduler scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_SchedulerInspectYaml_managed", scheduler);
        const auto stopAndJoinSchedulerThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThreadHandle);
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler running";

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, scheduler.unique_name,                         //
            scheduler::property::kSchedulerInspect, property_map{{gr::message::key::kSerializationFormat, "yaml"s}}, //
            [](const Message& reply) {
                if (gr::message::endpoint(reply) != scheduler::property::kSchedulerInspected) {
                    return false;
                }
                const gr::ValueMapView data     = gr::message::data(reply).value();
                const auto             yamlData = data.find(gr::message::key::kYaml);
                expect(yamlData != data.cend()) << "gr:yaml must be present";
                if (yamlData != data.cend()) {
                    const auto yamlStr = gr::test::getValueOrFail<std::string>((*yamlData).second);
                    expect(!yamlStr.empty()) << "gr:yaml must not be empty";
                    expect(yamlStr.find("unique_name") != std::string::npos) << "the YAML names the blocks it describes";
                }
                return true;
            });

        scheduler.requestStop();
        std::ignore = schedulerThreadHandle.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; }));
    };
};

} // namespace gr::subgraph_test
int main() { return boost::ut::cfg<boost::ut::override>.run(); }
