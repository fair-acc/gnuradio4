#include "PluginLoadingFixture.hpp"

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#ifndef __EMSCRIPTEN__
#include <gnuradio-4.0/SharedLibrary.hpp>
#endif

#include <boost/ut.hpp>

namespace test {

template<typename T>
struct CollectSink : gr::Block<CollectSink<T>> {
    gr::PortIn<T>  in;
    std::vector<T> samples;

    GR_MAKE_REFLECTABLE(CollectSink, in);

    void processOne(T value) { samples.push_back(value); }
};

} // namespace test

namespace {
struct LoadedModule : gr::testing::SequentialLoad {
    LoadedModule() {
        boost::ut::expect(registry.insert<test::CollectSink<double>, "=test::CollectSink<float64>">().has_value());
        loadSequentially({gr::testing::pluginPath("GoodBasePlugin")});
    }
};
} // namespace

const boost::ut::suite<"module loading"> tests = [] {
    using namespace boost::ut;

    "a second request for a plugin file still being opened is refused at once instead of opening it twice"_test = [] {
        gr::BlockRegistry                           registry;
        std::vector<std::expected<void, gr::Error>> completions;
        std::atomic<std::size_t>                    nFinished{0UZ};
        const std::vector<std::string>              paths{gr::testing::pluginPath("NotBuiltPlugin")};
        gr::testing::runOnEventLoop([&] {
            for (int request = 0; request < 2; ++request) {
                gr::module::attachFilesAsync(registry, paths, [&](std::expected<void, gr::Error> result) {
                    completions.push_back(std::move(result));
                    nFinished.fetch_add(1UZ, std::memory_order_release);
                });
            }
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (nFinished.load(std::memory_order_acquire) < 2UZ && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        expect(fatal(eq(nFinished.load(std::memory_order_acquire), 2UZ))) << "both requests complete within the deadline";
        expect(fatal(!completions[0].has_value() && !completions[1].has_value())) << "the file does not exist";
#ifdef __EMSCRIPTEN__
        expect(completions[0].error().message.contains("still being opened")) << "the second request completes first: " << completions[0].error().message;
        expect(!completions[1].error().message.contains("still being opened")) << completions[1].error().message;
#else
        expect(!completions[0].error().message.contains("still being opened") && !completions[1].error().message.contains("still being opened")) << "a native open completes before the next request";
#endif
    };

    "a module loaded from its file creates its blocks by name"_test = [] {
        LoadedModule module;
        expect(fatal(module.waitForCompletion())) << "the module did not attach within the deadline";
        expect(fatal(module.completions.front().has_value())) << [&] { return module.completions.front() ? std::string() : module.completions.front().error().message; };
        const auto snapshot = module.registry.snapshot();
        expect(std::ranges::any_of(snapshot.modules(), [](const gr::ModuleRecord& record) { return std::string_view(record.descriptor->moduleId) == "gr-test-goodbase"; })) << "moduleId in the GoodBase block library CMake call";

        expect(module.registry.contains("good::fixed_source<float64>"));
        const auto source = module.registry.create("good::fixed_source<float64>", {});
        expect(fatal(source.has_value()));
        expect(eq(snapshot.registeredName((*source)->typeName()), std::string_view("good::fixed_source<float64>")));

#ifndef __EMSCRIPTEN__
        gr::SharedLibrary library;
        expect(fatal(library.load(gr::testing::pluginPath("GoodBasePlugin")).has_value()));
        expect(library.resolve<void(void**)>("gr_plugin_make").has_value() == false) << "the file offers only the descriptor entry point";
        expect(library.resolve<const gr::module::Descriptor*() noexcept>("gr_module_descriptor_v1").has_value());
#endif
    };

    "a flow graph naming module blocks runs on a scheduler and delivers the expected samples"_test = [] {
        constexpr std::string_view kGrc = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: source
      event_count: !!uint32 10
  - id: test::CollectSink<float64>
    parameters:
      name: sink
connections:
  - [source, 0, sink, 0]
)";
        LoadedModule               module;
        expect(fatal(module.waitForCompletion())) << "the module did not attach within the deadline";
        auto graph = gr::loadGrc(kGrc, module.registry);
        expect(fatal(graph.has_value())) << [&] { return graph ? std::string() : graph.error().message; };

        gr::scheduler::Simple<> scheduler;
        expect(fatal(scheduler.exchange(std::move(*graph)).has_value()));
        expect(scheduler.runAndWait().has_value());

        const std::vector<double> expected{1., 2., 3., 4., 5., 6., 7., 8., 9., 10.};
        std::vector<double>       delivered;
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(scheduler.graph(), [&](const std::shared_ptr<gr::BlockModel>& block) {
            if (block->name() == "sink") {
                delivered = static_cast<test::CollectSink<double>*>(block->raw())->samples;
            }
        });
        expect(delivered == expected);
    };
};

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
