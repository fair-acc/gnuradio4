#include <boost/ut.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/BuiltinModules.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

using namespace boost::ut;
using namespace std::string_view_literals;

namespace {

std::vector<std::string_view> expectedModuleIds() {
    auto ids = std::string_view{GR4_BUILTIN_MODULE_IDS} | std::views::split(',') | std::views::transform([](auto&& id) { return std::string_view{id.begin(), id.end()}; });
    return {ids.begin(), ids.end()};
}

std::vector<std::string> attachedModuleIds(const gr::BlockRegistry& registry) {
    std::vector<std::string> ids;
    for (const gr::ModuleRecord& record : registry.snapshot().modules()) {
        ids.emplace_back(record.descriptor->moduleId);
    }
    return ids;
}

constexpr std::array kProbeBlockOfModule = {
    std::pair{"gr-basic"sv, "gr::basic::ClockSource"sv},                  //
    std::pair{"gr-testing"sv, "gr::testing::NullSource<float32>"sv},      //
    std::pair{"gr-math"sv, "gr::blocks::math::Argmax<float32>"sv},        //
    std::pair{"gr-fourier"sv, "gr::blocks::fft::FFT<float32>"sv},         //
    std::pair{"gr-filter"sv, "gr::filter::fir_filter<float32>"sv},        //
    std::pair{"gr-analog"sv, "gr::analog::AMDemodulator<float32>"sv},     //
    std::pair{"gr-audio"sv, "gr::audio::AudioSink<float32>"sv},           //
    std::pair{"gr-fileio"sv, "gr::blocks::fileio::WavSource<float32>"sv}, //
    std::pair{"gr-http"sv, "gr::http::HttpSink"sv},                       //
    std::pair{"gr-core"sv, "gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>"sv},
};

} // namespace

const boost::ut::suite<"attachBuiltinModules"> builtinModulesTests = [] {
    "attaches each configured built-in module once with origin builtin"_test = [] {
        gr::BlockRegistry registry;
        expect(gr::module::attachBuiltinModules(registry).has_value());

        std::vector<std::string>      attached = attachedModuleIds(registry);
        std::vector<std::string_view> expected = expectedModuleIds();
        std::ranges::sort(attached);
        std::ranges::sort(expected);
        expect(!expected.empty());
        expect(std::ranges::equal(attached, expected));
        expect(std::ranges::all_of(registry.snapshot().modules(), [](const gr::ModuleRecord& record) { return record.origin == gr::ModuleOrigin::builtin; }));
    };

    "a second call adds no record"_test = [] {
        gr::BlockRegistry registry;
        expect(gr::module::attachBuiltinModules(registry).has_value());
        const auto countBefore = std::ranges::distance(registry.snapshot().modules());
        expect(gr::module::attachBuiltinModules(registry).has_value());
        expect(eq(std::ranges::distance(registry.snapshot().modules()), countBefore));
    };

    "a block of each built-in module can be created by name"_test = [] {
        gr::BlockRegistry registry;
        expect(gr::module::attachBuiltinModules(registry).has_value());
        for (const std::string_view moduleId : expectedModuleIds()) {
            const auto probe = std::ranges::find(kProbeBlockOfModule, moduleId, &decltype(kProbeBlockOfModule)::value_type::first);
            expect(probe != kProbeBlockOfModule.end()) << "no probe block listed for module" << moduleId;
            if (probe == kProbeBlockOfModule.end()) {
                continue;
            }
            const bool created = registry.containsScheduler(probe->second) ? registry.createScheduler(probe->second, gr::property_map{}).has_value() : registry.create(probe->second, gr::property_map{}).has_value();
            expect(created) << "cannot create" << probe->second << "of module" << moduleId;
            const gr::BlockRegistry::Snapshot   snapshot = registry.snapshot();
            const gr::module::Descriptor* const owner    = snapshot.moduleOf(probe->second).descriptor;
            expect(owner != nullptr && moduleId == owner->moduleId) << probe->second << "is not provided by module" << moduleId;
        }
    };

    "the built-in modules provide the core schedulers, the device group and the plain sub-graph by name"_test = [] {
        gr::BlockRegistry registry;
        expect(gr::module::attachBuiltinModules(registry).has_value());
        constexpr std::array kSchedulerNames = {"gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>"sv, "gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::multiThreaded>"sv, //
            "gr::scheduler::BreadthFirst<gr::scheduler::ExecutionPolicy::singleThreaded>"sv, "gr::scheduler::BreadthFirst<gr::scheduler::ExecutionPolicy::multiThreaded>"sv,                         //
            "gr::scheduler::DepthFirst<gr::scheduler::ExecutionPolicy::singleThreaded>"sv, "gr::scheduler::DepthFirst<gr::scheduler::ExecutionPolicy::multiThreaded>"sv, "gr::DeviceGroup"sv};
        for (const std::string_view name : kSchedulerNames) {
            expect(registry.containsScheduler(name)) << name;
            expect(registry.createScheduler(name, gr::property_map{}).has_value()) << name;
        }
        const gr::BlockRegistry::Snapshot snapshot = registry.snapshot();
        expect(eq(std::ranges::distance(snapshot.schedulers()), 7L));
        expect(registry.containsSubGraph("gr::Graph"sv));
        expect(eq(std::ranges::distance(snapshot.subgraphs()), 1L));
    };

    "a graph groups blocks under a managed and under a plain sub-graph by the names the built-in modules provide"_test = [] {
        gr::BlockRegistry registry;
        expect(gr::module::attachBuiltinModules(registry).has_value());
        for (const std::string_view containerType : {std::string_view{"gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>"}, std::string_view{"gr::Graph"}, std::string_view{}}) {
            gr::Graph graph;
            expect(graph.emplaceBlock("gr::testing::Copy<float32>", {}, registry).has_value());
            const std::string                   copyName(graph.blocks().front()->uniqueName());
            const std::vector<std::string_view> uniqueNames   = {copyName};
            const auto                          groupedBlocks = gr::graph::findBlocks(graph, uniqueNames).value();
            const auto                          grouped       = graph.groupBlocks(groupedBlocks, containerType, registry);
            expect(fatal(grouped.has_value())) << containerType;
            expect(eq(graph.blocks().size(), 1UZ));
            const bool managed = !containerType.empty() && containerType != "gr::Graph";
            expect(((*grouped)->asSchedulerModel() != nullptr) == managed) << containerType;
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
