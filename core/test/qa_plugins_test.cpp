#include <array>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

#include <boost/ut.hpp>

#include <gnuradio-4.0/meta/formatter.hpp>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>
#include <gnuradio-4.0/basic/CommonBlocks.hpp>

#include <gnuradio-4.0/GrBasicBlocks.hpp>
#include <gnuradio-4.0/GrTestingBlocks.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include "PluginLoadingFixture.hpp"
#include "TestBlockRegistryContext.hpp"

using namespace std::chrono_literals;

namespace ut = boost::ut;

auto makeTestContext() {
    return std::make_unique<TestContext>(                                                                                                                 //
        paths{gr::testing::pluginPath("GoodBasePlugin"), gr::testing::pluginPath("good_math_plugin"), gr::testing::pluginPath("good_conversion_plugin")}, // plugin files
        gr::blocklib::initGrBasicBlocks,                                                                                                                  //
        gr::blocklib::initGrTestingBlocks);
}

const boost::ut::suite PluginFileTests = [] {
    auto context = makeTestContext();

    using namespace boost::ut;
    using namespace gr;

    "AvailableBlocksList"_test = [&] {
        std::array requireds{"good::cout_sink<float64>", "good::cout_sink<float32>", "good::fixed_source<float64>", "good::fixed_source<float32>", "good::divide<float64>", "good::divide<float32>", "builtin_multiply<float64>", "builtin_multiply<float32>"};

        for (const auto& required : requireds) {
            expect(context->registry.contains(required)) << required;
        }
    };
};

const boost::ut::suite BlockInstantiationTests = [] {
    using namespace boost::ut;
    using namespace gr;
    auto context = makeTestContext();

    "AvailableBlocksInstantiate"_test = [&] {
        expect(context->registry.create("good::fixed_source<float64>", {}).has_value());
        expect(context->registry.create("good::cout_sink<float64>", {}).has_value());
        expect(context->registry.create("good::multiply<float64>", {}).has_value());
        expect(context->registry.create("good::divide<float64>", {}).has_value());
        expect(context->registry.create("good::convert<float64, float32>", {}).has_value());
    };
};

const boost::ut::suite PluginPipelineTests = [] {
    using namespace boost::ut;
    using namespace gr;
    auto context = makeTestContext();

    "plugin blocks of two modules, scaled and converted to float32 and back, deliver the expected samples on a scheduler"_test = [&] {
        using Sink = gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
        gr::Graph  testGraph;
        const auto emplace = [&](std::string_view name, const property_map& parameters) {
            auto block = testGraph.emplaceBlock(name, parameters, context->registry);
            expect(fatal(block.has_value())) << std::string(name);
            return *block;
        };
        auto  source   = emplace("good::fixed_source<float64>", {{"event_count", gr::Size_t(10)}});
        auto  scale    = emplace("good::multiply<float64>", {{"factor", 2.5}});
        auto  toFloat  = emplace("good::convert<float64, float32>", {});
        auto  toDouble = emplace("good::convert<float32, float64>", {});
        auto& sink     = testGraph.emplaceBlock<Sink>();
        expect(testGraph.connect(source, 0, scale, 0).has_value());
        expect(testGraph.connect(scale, 0, toFloat, 0).has_value());
        expect(testGraph.connect(toFloat, 0, toDouble, 0).has_value());
        expect(testGraph.connect(toDouble, 0, gr::graph::findBlock(testGraph, sink).value(), 0).has_value());

        gr::scheduler::Simple<> scheduler;
        expect(fatal(scheduler.exchange(std::move(testGraph)).has_value()));
        expect(scheduler.runAndWait().has_value());

        const std::vector<double> expected{2.5, 5., 7.5, 10., 12.5, 15., 17.5, 20., 22.5, 25.};
        expect(sink._samples == expected);
    };
};

namespace {

using InnerModule       = gr::testing::SingleBlockModule<builtin_multiply<double>, "=inner::Block", "inner-module", "2.0">;
using UnversionedModule = gr::testing::SingleBlockModule<builtin_multiply<float>, "=unversioned::Block", "unversioned-module", "">;

} // namespace

const boost::ut::suite EmbeddedVersionConsistencyTests = [] {
    using namespace boost::ut;
    using namespace gr;

    const auto asValue = [](property_map map) { return gr::pmt::Value(std::move(map)); };

    const auto innerBlock = [](std::string id, std::optional<std::string> embeddedVersion) {
        property_map block{{"id", std::move(id)}};
        if (embeddedVersion) {
            block.insert_or_assign("yaml_definition_information", property_map{{"PLUGIN_VERSION", *embeddedVersion}});
        }
        return block;
    };

    // a definition holding one outer block whose graph holds the given inner blocks
    const auto definitionWithInnerBlocks = [&](Tensor<gr::pmt::Value> innerBlocks) {
        Tensor<gr::pmt::Value> outerBlocks;
        outerBlocks.push_back(asValue(property_map{{"graph", property_map{{"blocks", std::move(innerBlocks)}}}}));
        return property_map{{"blocks", std::move(outerBlocks)}};
    };

    BlockRegistry registry;
    expect(fatal(registry.attach(InnerModule::kDescriptor).has_value() && registry.attach(UnversionedModule::kDescriptor).has_value()));
    const auto check = [&registry](const property_map& definition) { return gr::module::checkEmbeddedVersionConsistency(registry, definition, "outer::Block"); };

    "definitions without nested blocks are consistent"_test = [&] {
        expect(check(property_map{}).has_value()) << "no blocks at all";
        expect(check(property_map{{"blocks", 5}}).has_value()) << "blocks that is not a list";

        Tensor<gr::pmt::Value> outerEntries;
        outerEntries.push_back(gr::pmt::Value(5));
        outerEntries.push_back(gr::pmt::Value(std::string("text")));
        expect(check(property_map{{"blocks", std::move(outerEntries)}}).has_value()) << "outer blocks that are not maps";

        const auto outerWith = [&](property_map outerBlock) {
            Tensor<gr::pmt::Value> outerBlocks;
            outerBlocks.push_back(asValue(std::move(outerBlock)));
            return property_map{{"blocks", std::move(outerBlocks)}};
        };
        expect(check(outerWith(property_map{{"id", "plain"}})).has_value()) << "an outer block without a graph";
        expect(check(outerWith(property_map{{"graph", 5}})).has_value()) << "a graph that is not a map";
        expect(check(outerWith(property_map{{"graph", property_map{{"connections", 1}}}})).has_value()) << "a graph without blocks";
        expect(check(outerWith(property_map{{"graph", property_map{{"blocks", 5}}}})).has_value()) << "graph blocks that are not a list";
    };

    "inner blocks that cannot disagree are consistent"_test = [&] {
        Tensor<gr::pmt::Value> inner;
        inner.push_back(asValue(property_map{{"parameters", property_map{}}})); // no id
        inner.push_back(asValue(innerBlock("inner::Block", std::nullopt)));     // no embedded version
        inner.push_back(asValue(innerBlock("never::Registered", "9.9")));       // not a known definition
        inner.push_back(asValue(innerBlock("unversioned::Block", "9.9")));      // known, but it carries no version
        inner.push_back(asValue(innerBlock("inner::Block", "2.0")));            // same version
        expect(check(definitionWithInnerBlocks(std::move(inner))).has_value());
    };

    "an inner block authored against another version is reported"_test = [&] {
        Tensor<gr::pmt::Value> inner;
        inner.push_back(asValue(innerBlock("inner::Block", "1.0")));
        const auto result = check(definitionWithInnerBlocks(std::move(inner)));
        expect(!result.has_value());
        if (!result.has_value()) {
            const std::string message = std::string(result.error().message);
            expect(message.find("inner::Block") != std::string::npos) << message;
            expect(message.find("1.0") != std::string::npos && message.find("2.0") != std::string::npos) << "both versions are named: " << message;
            expect(message.find("outer::Block") != std::string::npos) << "the definition is named: " << message;
        }
    };
};

const boost::ut::suite ReadUriTests = [] {
    using namespace boost::ut;

    "an unreadable location is an error"_test = [] {
        const auto result = gr::module::detail::readUriToString("/this/path/does/not/exist/qa_plugins_test.yaml");
        expect(!result.has_value());
        if (!result.has_value()) {
            expect(result.error().message.find("Failed to read URI") != std::string::npos);
        }
    };

    "a readable file is returned verbatim"_test = [] {
        const std::filesystem::path path = std::filesystem::temp_directory_path() / "qa_plugins_test_readable_file.txt";
        const std::string           content{"first line\nsecond line\n"};
        {
            std::ofstream file(path, std::ios::binary);
            file << content;
        }

        const auto result = gr::module::detail::readUriToString(path.string());
        std::filesystem::remove(path);

        expect(result.has_value());
        if (result.has_value()) {
            expect(eq(*result, content));
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
