#include "PluginLoadingFixture.hpp"
#include "TestBlockRegistryContext.hpp"
#include "message_utils.hpp"

#include <gnuradio-4.0/GrCoreBlocks.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/CommonBlocks.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <boost/ut.hpp>

#include <cassert>

using namespace std::chrono_literals;

namespace ut = boost::ut;

auto makeTestContext() {
    return std::make_unique<TestContext>( //
        paths{gr::testing::pluginPath("GoodBasePlugin"), gr::testing::pluginPath("good_math_plugin"), gr::testing::pluginPath("good_conversion_plugin")});
}

const boost::ut::suite PluginSchedulerTests = [] {
    auto context = makeTestContext();

    using namespace boost::ut;
    using namespace gr;

    "AvailableSchedulersList"_test = [&] {
        expect(context->registry.containsScheduler("good::GoodMathScheduler")) << "The good::GoodMathScheduler should be available in the schedulers list";
        expect(std::ranges::distance(context->registry.snapshot().schedulers()) == 1_i);
    };

    "a scheduler from a plugin runs a graph of plugin blocks until the source stops"_test = [&] {
        using enum gr::lifecycle::State;
        using Sink                    = gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
        constexpr gr::Size_t kSamples = 100U;
        gr::Graph            testGraph;
        auto                 source   = testGraph.emplaceBlock("good::fixed_source<float64>", {{"event_count", kSamples}}, context->registry).value();
        auto                 multiply = testGraph.emplaceBlock("good::multiply<float64>", {{"factor", 2.0}}, context->registry).value();
        auto&                sink     = testGraph.emplaceBlock<Sink>();
        expect(testGraph.connect(source, 0, multiply, 0).has_value());
        expect(testGraph.connect(multiply, 0, gr::graph::findBlock(testGraph, sink).value(), 0).has_value());

        auto created = context->registry.createScheduler("good::GoodMathScheduler", {});
        expect(fatal(created.has_value()));
        auto scheduler = std::move(*created);
        scheduler->setGraph(std::move(testGraph));
        scheduler->start();

        const auto sourceStopped = [&source] { return source->state() == STOPPED; };
        expect(gr::testing::awaitCondition(5s, sourceStopped)) << "the source stops itself after event_count samples";
        scheduler->stop();
        expect(eq(scheduler->asBlockModel()->state(), STOPPED));

        const std::vector<double> expected = std::views::iota(1U, kSamples + 1U) | std::views::transform([](gr::Size_t i) { return 2.0 * i; }) | std::ranges::to<std::vector>();
        expect(std::ranges::equal(sink._samples, expected)) << "the sink receives 2, 4, ..., 200 from the plugin's source and multiplier";
    };

    "the global registry holds the core schedulers and the plain sub-graph without any insert"_test = [] {
        expect(gr_module_gr_core_descriptor() != nullptr) << "linking the shared library registers its module with the global registry";
        gr::BlockRegistry&         global                = gr::globalBlockRegistry();
        constexpr std::string_view kSimpleSingleThreaded = "gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>";
        expect(global.containsScheduler(kSimpleSingleThreaded));
        expect(global.containsSubGraph("gr::Graph"));

        for (const std::string_view containerType : {kSimpleSingleThreaded, std::string_view{}}) {
            gr::Graph                           graph;
            auto&                               copy          = graph.emplaceBlock<gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
            const std::vector<std::string_view> uniqueNames   = {copy.unique_name.value()};
            const auto                          groupedBlocks = gr::graph::findBlocks(graph, uniqueNames).value();
            const auto                          grouped       = graph.groupBlocks(groupedBlocks, containerType, global);
            expect(fatal(grouped.has_value())) << [&grouped] { return grouped ? std::string{} : grouped.error().message; };
            expect(((*grouped)->asSchedulerModel() != nullptr) == !containerType.empty()) << containerType;
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
