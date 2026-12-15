#include "PluginLoadingFixture.hpp"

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

    "a module loaded from its file creates its blocks by name"_test = [] {
        LoadedModule module;
        expect(fatal(module.waitForCompletion())) << "the module did not attach within the deadline";
        expect(fatal(module.loader.failedPlugins().empty()));
        expect(fatal(eq(module.loader.plugins().size(), 1UZ)));
        expect(eq(std::string_view(module.loader.plugins().front().descriptor()->moduleId), std::string_view("gr-test-goodbase")));

        expect(module.registry.contains("good::fixed_source<float64>"));
        const std::shared_ptr<gr::BlockModel> source = module.loader.instantiate("good::fixed_source<float64>");
        expect(fatal(source != nullptr));
        expect(std::string(source->typeName()).contains("fixed_source"));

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
        auto graph = gr::loadGrc(module.loader, kGrc);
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
