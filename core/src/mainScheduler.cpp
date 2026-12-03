#include <cstdlib>
#include <string>
#include <tuple>
#include <vector>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/PluginLoader.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

#include "EmbeddedDemoBlocks.hpp"

using gr::testing::embedded::CountSource;
using gr::testing::embedded::ExpectSink;
using gr::testing::embedded::scale;

int main() {
    using enum gr::lifecycle::State;
    constexpr std::size_t kSteps = 1000UZ;

    gr::BlockRegistry     registry;
    gr::SchedulerRegistry schedulerRegistry;
    if (!registry.insert<CountSource<int>>("=count_source") || !registry.insert<scale<int, 2>>("=scale") || !registry.insert<ExpectSink<int>>("=expect_sink")) {
        return EXIT_FAILURE;
    }
    const std::vector<std::string> noPlugins;
    gr::PluginLoader               loader(registry, schedulerRegistry, noPlugins);

    gr::Graph graph;
    auto&     source  = graph.emplaceBlock<CountSource<int>>();
    auto&     doubler = graph.emplaceBlock<scale<int, 2>>();
    auto&     sink    = graph.emplaceBlock<ExpectSink<int>>();
    if (!graph.connect<"random", "original">(source, doubler).has_value() || !graph.connect<"scaled", "sink">(doubler, sink).has_value()) {
        return EXIT_FAILURE;
    }
    const std::string doublerName(doubler.unique_name.value());
    const std::string sinkName(sink.unique_name.value());

    gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> sched;
    sched.attachBlockLoader(loader);
    if (!sched.exchange(std::move(graph)).has_value() || !sched.changeStateTo(INITIALISED).has_value() || !sched.changeStateTo(RUNNING).has_value()) {
        return EXIT_FAILURE;
    }

    for (std::size_t stepCount = 0UZ; stepCount < kSteps; ++stepCount) {
        std::ignore = sched.step();
    }
    const std::size_t receivedBeforeMessages = sink.count;

    gr::MsgPortOut toScheduler;
    if (!toScheduler.connect(sched.msgIn).has_value()) {
        return EXIT_FAILURE;
    }
    gr::emit<gr::message::Command::Set>(toScheduler, gr::property_map{{"name", "sink"}}, {.endpoint = gr::block::property::kSetting, .serviceName = sinkName});
    gr::emit<gr::message::Command::Set>(toScheduler, gr::property_map{{"uniqueName", doublerName}, {"type", "scale"}, {"properties", gr::property_map{}}}, {.endpoint = gr::scheduler::property::kReplaceBlock, .serviceName = sched.unique_name});

    for (std::size_t stepCount = 0UZ; stepCount < kSteps; ++stepCount) {
        std::ignore = sched.step();
    }
    return receivedBeforeMessages > 0UZ ? EXIT_SUCCESS : EXIT_FAILURE;
}
