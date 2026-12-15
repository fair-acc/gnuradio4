#include "TestBlockRegistryContext.hpp"
#include "message_utils.hpp"

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/basic/CommonBlocks.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <boost/ut.hpp>

#include <cassert>

using namespace std::chrono_literals;

namespace ut = boost::ut;

auto makeTestContext() {
    return std::make_unique<TestContext>( //
        paths{"core/test/plugins", "test/plugins", "plugins"});
}

const boost::ut::suite PluginSchedulerTests = [] {
    auto context = makeTestContext();

    using namespace boost::ut;
    using namespace gr;

    "AvailableSchedulersList"_test = [&] {
        auto availableSchedulers = context->loader.availableSchedulers();

        expect(std::ranges::find(availableSchedulers, "good::GoodMathScheduler") != availableSchedulers.end()) << "The good::GoodMathScheduler should be available in the schedulers list";
        expect(availableSchedulers.size() == 1_u);
    };

    "SchedulerInstantiation"_test = [&] {
        gr::Graph testGraph;

        auto source = testGraph.emplaceBlock(context->loader, "good::fixed_source<float64>", {}).value();
        auto sink   = testGraph.emplaceBlock(context->loader, "good::cout_sink<float64>", {}).value();

        auto connection = testGraph.connect(source, 0, sink, 0);
        expect(connection.has_value());

        auto scheduler = context->loader.instantiateScheduler("good::GoodMathScheduler");
        scheduler->setGraph(std::move(testGraph));

        expect(scheduler != nullptr) << "The good::GoodMathScheduler should be instantiated successfully\n";
        auto schedulerBlock = SchedulerModel::asBlockModelPtr(scheduler);
        expect(schedulerBlock != nullptr) << "The block model cast should succeed";

        expect(schedulerBlock->graph()->blocks().size() == 2_u) << "Graph should contain 2 blocks";
    };

    "a scheduler from a plugin runs a graph of plugin blocks until the source stops"_test = [&] {
        using enum gr::lifecycle::State;
        using Sink                    = gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
        constexpr gr::Size_t kSamples = 100U;
        gr::Graph            testGraph;
        auto                 source   = testGraph.emplaceBlock(context->loader, "good::fixed_source<float64>", {{"event_count", kSamples}}).value();
        auto                 multiply = testGraph.emplaceBlock(context->loader, "good::multiply<float64>", {{"factor", 2.0}}).value();
        auto&                sink     = testGraph.emplaceBlock<Sink>();
        expect(testGraph.connect(source, 0, multiply, 0).has_value());
        expect(testGraph.connect(multiply, 0, gr::graph::findBlock(testGraph, sink).value(), 0).has_value());

        auto scheduler = context->loader.instantiateScheduler("good::GoodMathScheduler");
        expect(fatal(scheduler != nullptr));
        scheduler->setGraph(std::move(testGraph));
        scheduler->start();

        const auto sourceStopped = [&source] { return source->state() == STOPPED; };
        expect(gr::testing::awaitCondition(5s, sourceStopped)) << "the source stops itself after event_count samples";
        scheduler->stop();
        expect(eq(scheduler->asBlockModel()->state(), STOPPED));

        const std::vector<double> expected = std::views::iota(1U, kSamples + 1U) | std::views::transform([](gr::Size_t i) { return 2.0 * i; }) | std::ranges::to<std::vector>();
        expect(std::ranges::equal(sink._samples, expected)) << "the sink receives 2, 4, ..., 200 from the plugin's source and multiplier";
    };

    "NonExistentScheduler"_test = [&] {
        gr::Graph testGraph;

        gr::Graph graph;
        auto      scheduler = context->loader.instantiateScheduler("NonExistentScheduler");

        expect(scheduler == nullptr) << "Requesting a non-existent scheduler should return nullptr";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
