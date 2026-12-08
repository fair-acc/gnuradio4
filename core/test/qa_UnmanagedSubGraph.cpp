#include <boost/ut.hpp>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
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
struct DemoSubGraphResult {
    using Wrapper = GraphWrapper<Graph>;

    std::shared_ptr<gr::BlockModel> graph;
    std::string                     graphUniqueName;

    Wrapper*                                wrapper          = nullptr;
    gr::testing::Copy<T>*                   pass1            = nullptr;
    gr::testing::Copy<T>*                   pass2            = nullptr;
    gr::testing::SettingsChangeRecorder<T>* settingsRecorder = nullptr;

    DemoSubGraphResult() {}

    void setGraph(gr::Graph&& _graph) {
        graph           = std::static_pointer_cast<BlockModel>(std::make_shared<Wrapper>(std::move(_graph)));
        graphUniqueName = graph->uniqueName();
        wrapper         = static_cast<Wrapper*>(graph.get());
    }
};

template<typename T>
DemoSubGraphResult<T> createDemoSubGraph() {
    DemoSubGraphResult<T> result;
    gr::Graph             graph;
    result.pass1 = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    result.pass2 = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    expect(graph.connect(*result.pass1, "out", *result.pass2, "in").has_value());
    result.setGraph(std::move(graph));
    return result;
}

template<typename T>
DemoSubGraphResult<T> createDemoSubGraphWithSettings() {
    DemoSubGraphResult<T> result;
    gr::Graph             graph;
    result.pass1            = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    result.pass2            = std::addressof(graph.template emplaceBlock<gr::testing::Copy<T>>());
    result.settingsRecorder = std::addressof(graph.template emplaceBlock<gr::testing::SettingsChangeRecorder<T>>());
    expect(graph.connect(*result.pass1, "out", *result.pass2, "in").has_value());
    result.setGraph(std::move(graph));
    return result;
}

const boost::ut::suite ExportPortsTests_ = [] {
    "Test if port export messages work"_test = [] {
        using namespace std::string_literals;
        using namespace boost::ut;
        using namespace gr;
        using enum gr::message::Command;

        gr::Graph initGraph;

        // Basic source and sink
        auto& source = initGraph.emplaceBlock<SlowSource<float>>();
        auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        auto demo = createDemoSubGraph<float>();
        initGraph.addBlock(std::move(demo.graph));

        // Connecting the message ports
        gr::scheduler::Simple scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry()); // explicit, so the test also runs in `EMBEDDED` builds, which have no default registry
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

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, demo.graphUniqueName, graph::property::kSubgraphExportPort,                                                                                                                                   //
            property_map{{gr::message::key::kUniqueName, demo.pass2->unique_name.value()}, {gr::message::key::kPortDirection, "output"}, {gr::message::key::kPortName, "out"}, {gr::message::key::kExportFlag, true}, {gr::message::key::kExportedName, "outExp"}}, //
            ReplyChecker{.expectedEndpoint = graph::property::kSubgraphExportedPort}, "SubgraphExportPort#1");
        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, demo.graphUniqueName, graph::property::kSubgraphExportPort,                                                                                                                                //
            property_map{{gr::message::key::kUniqueName, demo.pass1->unique_name.value()}, {gr::message::key::kPortDirection, "input"}, {gr::message::key::kPortName, "in"}, {gr::message::key::kExportFlag, true}, {gr::message::key::kExportedName, "inExp"}}, //
            ReplyChecker{.expectedEndpoint = graph::property::kSubgraphExportedPort}, "SubgraphExportPort#2");

        for (const auto& block : graph.blocks()) {
            std::println("block in list: {} - state() : {}", block->name(), magic_enum::enum_name(block->state()));
        }
        expect(eq(graph.blocks().size(), 3UZ)) << "should contain source->(copy->copy)->sink";

        // Make connections
        sendAndWaitMessageEmplaceEdge(toScheduler, fromScheduler, source.unique_name, "out", demo.graphUniqueName, "inExp", scheduler.unique_name, "EmplaceEdge#1");
        sendAndWaitMessageEmplaceEdge(toScheduler, fromScheduler, demo.graphUniqueName, "outExp", sink.unique_name, "in", scheduler.unique_name, "EmplaceEdge#2");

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

                    for (const auto& [index, edge_] : edges) {
                        const auto& edge = gr::test::getValueOrFail<property_map>(edge_);
                        if (gr::test::getValueOrFail<std::string>(edge.find_value("destination_block").value()) == demo.graphUniqueName) {
                            subGraphInConnections++;
                        }
                        if (gr::test::getValueOrFail<std::string>(edge.find_value("source_block").value()) == demo.graphUniqueName) {
                            subGraphOutConnections++;
                        }
                    }
                    expect(eq(subGraphInConnections, 1UZ));
                    expect(eq(subGraphOutConnections, 1UZ));

                    // Check subgraph topology
                    const auto& subGraphData   = gr::test::getValueOrFail<property_map>(children.find_value(convert_string_domain(demo.graphUniqueName)).value());
                    const auto& subGraphGraph  = gr::test::getValueOrFail<property_map>(subGraphData.find_value("graph").value());
                    const auto& subGraphBlocks = gr::test::getValueOrFail<Tensor<Value>>(subGraphGraph.find_value("blocks").value());
                    const auto& subGraphConns  = gr::test::getValueOrFail<Tensor<Value>>(subGraphGraph.find_value("connections").value());
                    expect(eq(subGraphBlocks.size(), 2UZ));
                    expect(eq(subGraphConns.size(), 1UZ));
                    return true;
                }, "GraphInspect#1");
        }

        testing::sendAndWaitForReply<Set>(toScheduler, fromScheduler, scheduler.unique_name, scheduler::property::kRemoveBlock, //
            property_map{{gr::message::key::kUniqueName, demo.pass1->unique_name.value()}, {gr::message::key::kTargetGraph, demo.graphUniqueName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved, .expectedHasData = false}, "RemoveBlock#1");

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

const boost::ut::suite SchedulerDiveIntoSubgraphTests_ = [] {
    "Test if the blocks in sub-graph get scheduled"_test = [] {
        using namespace std::string_literals;
        using namespace boost::ut;
        using namespace gr;
        using enum gr::message::Command;

        gr::Graph initGraph;
        // auto&     source = graph.emplaceBlock<SlowSource<float>>({{"n_samples_max", 32U}});
        auto& source = initGraph.emplaceBlock<SlowSource<float>>();
        auto& sink   = initGraph.emplaceBlock<AtomicCountingSink<float>>();

        auto demo = createDemoSubGraph<float>();
        initGraph.addBlock(demo.graph);

        expect(demo.graph->exportPort(true, demo.pass1->unique_name, PortDirection::INPUT, "in", "inExp").has_value());
        expect(demo.graph->exportPort(true, demo.pass2->unique_name, PortDirection::OUTPUT, "out", "outExp").has_value());

        auto sourceBlock = gr::graph::findBlock(initGraph, source).value();
        auto sinkBlock   = gr::graph::findBlock(initGraph, sink).value();
        expect(initGraph.connect(sourceBlock, "out", demo.graph, "inExp").has_value());
        expect(initGraph.connect(demo.graph, "outExp", sinkBlock, "in").has_value());
        expect(eq(initGraph.edges().size(), 2UZ));
        expect(eq(demo.graph->edges().size(), 1UZ));

        gr::scheduler::Simple scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_HierBlock::scheduler", scheduler);
        const auto stopAndJoinSchedulerThreadHandle = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThreadHandle);

        expect(awaitCondition(scheduler, [&] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";

        expect(scheduler.state() == lifecycle::State::RUNNING) << "scheduler thread up and running";

        expect(awaitCondition(scheduler, [&] { return sink.loadCount() > 0U; }));

        expect(source.state() == lifecycle::State::RUNNING);
        expect(sink.state() == lifecycle::State::RUNNING);
        expect(graph::findBlock(*demo.graph, demo.pass1->unique_name).value()->state() == lifecycle::State::RUNNING);
        expect(graph::findBlock(*demo.graph, demo.pass1->unique_name).value()->state() == lifecycle::State::RUNNING);

        // Stopping scheduler
        scheduler.requestStop();
        auto schedulerRet = schedulerThreadHandle.get();
        if (!schedulerRet.has_value()) {
            expect(false) << std::format("scheduler.runAndWait() failed:\n{}\n", schedulerRet.error());
        }

        expect(neq(sink.loadCount(), 0U)) << "At least one value should have gone through";

        // return to initial state
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << "could switch to INITIALISED?";
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; })) << "scheduler INITIALISED w/ timeout";
        expect(scheduler.state() == lifecycle::State::INITIALISED) << std::format("scheduler INITIALISED - actual: {}\n", magic_enum::enum_name(scheduler.state()));
    };
};

const boost::ut::suite SubgraphBlockSettingsTests_ = [] {
    "Test changing settings in blocks in subgraph"_test = [] {
        using namespace std::string_literals;
        using namespace boost::ut;
        using namespace gr;
        using enum gr::message::Command;

        gr::Graph initGraph;

        // Basic source and sink
        [[maybe_unused]] auto& source = initGraph.emplaceBlock<SlowSource<float>>();
        [[maybe_unused]] auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        // Subgraph with a single block inside
        auto demo = createDemoSubGraphWithSettings<float>();
        initGraph.addBlock(demo.graph);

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

        expect(eq(graph.blocks().size(), 3UZ)) << "should contain source->(copy->copy)->sink";

        // Sending messages to blocks in the subgraph
        emit<Set>(toScheduler, {{"scaling_factor", 42.0f}}, {.endpoint = block::property::kStagedSetting, .serviceName = std::string(demo.settingsRecorder->unique_name), .clientRequestID = "StagedSetting#1"});

        // Stopping scheduler
        scheduler.requestStop();
        auto schedulerRet = schedulerThreadHandle.get();
        if (!schedulerRet.has_value()) {
            expect(false) << std::format("scheduler.runAndWait() failed:\n{}\n", schedulerRet.error());
        }

        auto applyResult = demo.settingsRecorder->settings().applyStagedParameters();
        expect(eq(demo.settingsRecorder->scaling_factor, 42.0f)) << "settings didn't change";

        // return to initial state
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << "could switch to INITIALISED?";
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; })) << "scheduler INITIALISED w/ timeout";
        expect(scheduler.state() == lifecycle::State::INITIALISED) << std::format("scheduler INITIALISED - actual: {}\n", magic_enum::enum_name(scheduler.state()));
    };
};

const boost::ut::suite GraphInspectYamlTests_ = [] {
    "kGraphInspect returns yaml when serialization_format is yaml"_test = [] {
        using enum gr::message::Command;

        gr::Graph              initGraph;
        [[maybe_unused]] auto& source = initGraph.emplaceBlock<SlowSource<float>>();
        [[maybe_unused]] auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        auto demo = createDemoSubGraph<float>();
        expect(demo.graph->exportPort(true, demo.pass1->unique_name, PortDirection::INPUT, "in", "inExp").has_value());
        expect(demo.graph->exportPort(true, demo.pass2->unique_name, PortDirection::OUTPUT, "out", "outExp").has_value());
        initGraph.addBlock(std::move(demo.graph));

        gr::scheduler::Simple scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        const auto& graph = scheduler.graph();

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_GraphInspectYaml::scheduler", scheduler);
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
                    const auto yamlStr = gr::test::getValueOrFail<std::string>(yamlData->second);
                    expect(!yamlStr.empty()) << "gr:yaml must not be empty";
                }
                return true;
            }, "GraphInspect#2");

        scheduler.requestStop();
        std::ignore = schedulerThreadHandle.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; }));
    };
};

const boost::ut::suite SchedulerInspectTests_ = [] {
    "kSchedulerInspect returns non-yaml graph structure"_test = [] {
        using enum gr::message::Command;

        gr::Graph              initGraph;
        [[maybe_unused]] auto& source = initGraph.emplaceBlock<SlowSource<float>>();
        [[maybe_unused]] auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        auto demo = createDemoSubGraph<float>();
        initGraph.addBlock(std::move(demo.graph));

        gr::scheduler::Simple scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        const auto& graph = scheduler.graph();

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_SchedulerInspect::scheduler", scheduler);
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
                expect(eq(graphChildren.size(), 3UZ)) << "graph has source, sink, subgraph";

                const auto& graphEdges = gr::test::getValueOrFail<property_map>(graphData.find_value("edges").value());
                expect(eq(graphEdges.size(), 0UZ)) << "no edges (not connected in this test)";
                return true;
            }, "SchedulerInspect#1");

        scheduler.requestStop();
        std::ignore = schedulerThreadHandle.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; }));
    };

    "kSchedulerInspect returns yaml when serialization_format is yaml"_test = [] {
        using enum gr::message::Command;

        gr::Graph              initGraph;
        [[maybe_unused]] auto& source = initGraph.emplaceBlock<SlowSource<float>>();
        [[maybe_unused]] auto& sink   = initGraph.emplaceBlock<CountingSink<float>>();

        gr::scheduler::Simple scheduler;
        scheduler.attachBlockRegistry(gr::globalBlockRegistry());
        if (auto ret = scheduler.exchange(std::move(initGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThreadHandle            = gr::test::thread_pool::executeScheduler("qa_SchedulerInspectYaml::scheduler", scheduler);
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
                    const auto yamlStr = gr::test::getValueOrFail<std::string>(yamlData->second);
                    expect(!yamlStr.empty()) << "gr:yaml must not be empty";
                    expect(yamlStr.find("ui_constraints") != std::string::npos);
                }
                return true;
            }, "SchedulerInspect#2");

        scheduler.requestStop();
        std::ignore = schedulerThreadHandle.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; }));
    };
};

const boost::ut::suite SerializationTests_ = [] {
    "managed graph produces the \"graph\" as well as \"scheduler\" with scheduler block settings"_test = [] {
        auto schedulerModel = std::make_shared<gr::SchedulerWrapper<gr::scheduler::Simple<>>>();

        expect(schedulerModel->graph());

        auto serialized = gr::serializeBlock(schedulerModel, BlockSerializationFlags::All);
        expect(serialized.contains("graph"));
        auto schedulerMap = gr::test::getValueOrFail<gr::property_map>(serialized.find_value("scheduler").value());
        auto id           = gr::test::getValueOrFail<std::string>(schedulerMap.find_value(gr::serialization_fields::kBlockId).value());
        auto settings     = gr::test::getValueOrFail<gr::property_map>(schedulerMap.find_value(gr::serialization_fields::kBlockParameters).value());
        expect(schedulerModel->typeName() == id);
        gr::test::getValueOrFail<std::string>(settings.find_value("compute_domain").value()); // settings are present, this is for example used by opendigitizer
    };

    "unmanaged graph produces the \"scheduler\" with graph block settings"_test = [] {
        gr::Graph rootGraph;
        rootGraph.emplaceBlock<SlowSource<float>>();
        rootGraph.emplaceBlock<CountingSink<float>>();
        auto unmanagedGraph = rootGraph.addBlock(createDemoSubGraph<float>().graph);
        expect(unmanagedGraph->graph());

        auto serialized = gr::serializeBlock(unmanagedGraph, BlockSerializationFlags::All);
        expect(serialized.contains("graph"));
        expect(!serialized.contains("scheduler"));
    };
};

} // namespace gr::subgraph_test
int main() { return boost::ut::cfg<boost::ut::override>.run(); }
