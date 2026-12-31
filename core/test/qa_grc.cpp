#include <functional>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <build_configure.hpp>

#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/MemoryAllocators.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>
#include <gnuradio-4.0/basic/CommonBlocks.hpp>

#include <boost/ut.hpp>

#include "CollectionTestBlocks.hpp"

#include <gnuradio-4.0/GrBasicBlocks.hpp>
#include <gnuradio-4.0/GrFilterBlocks.hpp>
#include <gnuradio-4.0/GrTestingBlocks.hpp>
#include <gnuradio-4.0/filter/time_domain_filter.hpp>
#include <gnuradio-4.0/qa_grc.hpp>

#include "PluginLoadingFixture.hpp"
#include "TestBlockRegistryContext.hpp"
#include <gnuradio-4.0/BlockModel.hpp>

#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

namespace ut = boost::ut;

gr::meta::indirect<gr::Graph> loadGrcOrFail(const gr::BlockRegistry& registry, std::string_view yamlSrc, std::source_location location = std::source_location::current()) {
    std::expected<gr::meta::indirect<gr::Graph>, gr::Error> graph = gr::loadGrc(yamlSrc, registry);
    ut::expect(graph.has_value(), location) << [&graph] { return graph.has_value() ? std::string() : graph.error().message; } << ut::fatal;
    return std::move(*graph);
}

auto makeTestContext() {
    return std::make_unique<TestContext>(                                                                                                                 //
        paths{gr::testing::pluginPath("GoodBasePlugin"), gr::testing::pluginPath("good_math_plugin"), gr::testing::pluginPath("good_conversion_plugin")}, // plugin files
        gr::blocklib::initGrBasicBlocks,                                                                                                                  //
        gr::blocklib::initGrTestingBlocks,                                                                                                                //
        gr::blocklib::initGrFilterBlocks,                                                                                                                 //
        gr::blocklib::initqa_grc);
}

namespace {
auto collectBlocks(const gr::Graph& graph) {
    std::set<std::string> result;
    gr::graph::forEachBlock<gr::block::Category::NormalBlock>(graph, [&](const auto node) { result.insert(std::format("{}-{}", node->name(), node->typeName())); });
    return result;
}

auto collectEdges(const gr::Graph& graph) {
    std::set<std::string> result;
    gr::graph::forEachEdge<gr::block::Category::NormalBlock>(graph, [&](const auto& edge) {
        auto portDefinitionToString = [](const gr::PortDefinition& definition) {
            return std::visit(gr::meta::overloaded(                                                                                                                //
                                  [](const gr::PortDefinition::IndexBased& indexBased) { return std::format("{}#{}", indexBased.topLevel, indexBased.subIndex); }, //
                                  [](const gr::PortDefinition::StringBased& stringBased) { return stringBased.name; }),                                            //
                definition.definition);
        };
        result.insert(std::format("{}#{} - {}#{}",                                           //
            edge.sourceBlock()->name(), portDefinitionToString(edge.sourcePortDefinition()), //
            edge.destinationBlock()->name(), portDefinitionToString(edge.destinationPortDefinition())));
    });
    return result;
}

bool checkAndPrintMissingBlocks(const std::string& first, const std::string& second) {
    using namespace gr;
    gr::property_map firstYaml  = *pmt::yaml::deserialize(first);
    gr::property_map secondYaml = *pmt::yaml::deserialize(second);

    // Basic check for blocks
    using BlockMinData = std::pair<std::string, std::string>;
    std::vector<BlockMinData> firstBlocks;
    std::vector<BlockMinData> secondBlocks;
    std::set<BlockMinData>    seenBlocks;

    for (const auto& block : test::getValueOrFail<Tensor<Value>>(firstYaml.find_value("blocks"))) {
        const auto&  blockMap = test::getValueOrFail<gr::property_map>(block);
        BlockMinData data{test::getValueOrFail<std::string>(blockMap.find_value("id")), gr::getProperty<std::string>(blockMap, "properties"sv, "name"sv).value_or(""s)};
        firstBlocks.push_back(data);
        seenBlocks.insert(data);
    }

    for (const auto& block : test::getValueOrFail<Tensor<Value>>(secondYaml.find_value("blocks"))) {
        const auto& blockMap = test::getValueOrFail<gr::property_map>(block);
        std::println("Current block {}", blockMap);
        BlockMinData data{test::getValueOrFail<std::string>(blockMap.find_value("id")), gr::getProperty<std::string>(blockMap, "properties"sv, "name"sv).value_or(""s)};
        secondBlocks.push_back(data);
        seenBlocks.erase(data);
    }

    for (const auto& block : seenBlocks) {
        std::print("Missing id={} name={}\n", block.first, block.second);
    }

    if (seenBlocks.empty() && (test::getValueOrFail<Tensor<Value>>(firstYaml.find_value("connections")).size() == test::getValueOrFail<Tensor<Value>>(secondYaml.find_value("connections")).size())) {
        return true;
    }

    std::print("Blocks in first:\n");
    for (const auto& data : firstBlocks) {
        std::print("    id={} name={}\n", data.first, data.second);
    }
    std::print("Blocks in second:\n");
    for (const auto& data : secondBlocks) {
        std::print("    id={} name={}\n", data.first, data.second);
    }

    return false;
}

} // namespace

using namespace boost::ut;

namespace gr::qa_grc_test {

template<pmt::yaml::TypeTagMode tagMode = pmt::yaml::TypeTagMode::Auto>
std::string ymlDecodeEncode(std::string_view yml, std::source_location location = std::source_location::current()) {
    const auto yaml = pmt::yaml::deserialize(yml);
    boost::ut::expect(yaml.has_value(), location) << [&] { return std::format("Could not parse yaml: \n{}", pmt::yaml::formatAsLines(yml, yaml.error())); } << boost::ut::fatal;
    return pmt::yaml::serialize<tagMode>(*yaml);
}

const boost::ut::suite BasicGrcTests = [] {
    using namespace gr::test;

    auto context = makeTestContext();

    constexpr std::string_view kTestGrc = R"(
blocks:
  - id: gr::testing::ArraySink<float64>
    parameters:
      name: ArraySinkImpl<float64, true, 42>
  - id: gr::testing::ArraySource<float64>
    parameters:
      name: ArraySourceOne<float64>
  - id: gr::testing::ArraySource<float64>
    parameters:
      name: ArraySource<float64>
      ui_constraints:
        x: !!float32 43
        y: !!float32 7070

connections:
  - [ArraySourceOne<float64>, [0, 0], 'ArraySinkImpl<float64, true, 42>', [1, 1]]
  - [ArraySourceOne<float64>, [0, 1], 'ArraySinkImpl<float64, true, 42>', [1, 0]]
  - [ArraySource<float64>, [1, 0], 'ArraySinkImpl<float64, true, 42>', [0, 0]]
  - [ArraySource<float64>, [1, 1], 'ArraySinkImpl<float64, true, 42>', [0, 1]]
)";

    "blocks registered through an alias are created by the names a flow-graph file uses"_test = [&] {
        for (const std::string_view name : {"gr::testing::CountingSink<float32>", "gr::testing::AtomicCountingSink<float32>", "gr::filter::BasicFilter<float32>"}) {
            expect(context->registry.create(name, {}).has_value()) << name;
        }
    };

    "Basic graph loading and storing"_test = [&] {
        using namespace gr;
        for (const module::InstanceEntry& entry : context->registry.snapshot().blocks()) {
            std::print("Block {} is known\n", entry.typeName);
        }

        const auto graphSrc = ymlDecodeEncode(kTestGrc);
        auto       graph    = loadGrcOrFail(context->registry, graphSrc);

        for (const auto& block : graph->blocks()) {
            if (block->name() == "ArraySource<float64>") {
                expect(block->settings().applyStagedParameters().forwardParameters.empty());
                expect(test::getValueOrFail<property_map>(block->settings().get("ui_constraints")) == gr::property_map{{"x", 43.f}, {"y", 7070.f}});
            }
        }

        auto graphSavedSrc = gr::saveGrc(*graph, context->registry);
        expect(checkAndPrintMissingBlocks(graphSrc, graphSavedSrc));
    };

    "Unmanaged subgraph container positions survive YAML loading"_test = [&] {
        constexpr std::string_view kYaml = R"(
blocks:
  - id: SUBGRAPH
    parameters:
      name: group
      ui_constraints:
        x: !!float32 100
        y: !!float32 200
    graph:
      blocks: []
      connections: []
connections: []
)";

        const auto graph = loadGrcOrFail(context->registry, kYaml);
        expect(eq(graph->blocks().size(), 1UZ)) << fatal;
        expect(graph->blocks().front()->uiConstraints() == gr::property_map{{"x", 100.f}, {"y", 200.f}});
    };

    "Managed subgraphs keep outer names and prefer scheduler settings"_test = [&] {
        expect(context->registry.insert<gr::scheduler::Simple<>, "test::Simple">().has_value());
        constexpr std::string_view kYaml = R"(
blocks:
  - id: SUBGRAPH
    parameters:
      name: outer_only
      ui_constraints:
        x: !!float32 100
        y: !!float32 200
    scheduler:
      id: test::Simple
    graph:
      blocks: []
      connections: []
  - id: SUBGRAPH
    parameters:
      name: scheduler_only
    scheduler:
      id: test::Simple
      parameters:
        ui_constraints:
          x: !!float32 300
          y: !!float32 400
    graph:
      blocks: []
      connections: []
  - id: SUBGRAPH
    parameters:
      name: conflicting
      ui_constraints:
        x: !!float32 500
        y: !!float32 600
    scheduler:
      id: test::Simple
      parameters:
        name: scheduler_name
        ui_constraints:
          x: !!float32 700
          y: !!float32 800
    graph:
      blocks: []
      connections: []
connections: []
)";

        const auto graph = loadGrcOrFail(context->registry, kYaml);
        expect(eq(graph->blocks().size(), 3UZ)) << fatal;
        expect(graph->blocks()[0]->uiConstraints() == gr::property_map{{"x", 100.f}, {"y", 200.f}});
        expect(graph->blocks()[1]->uiConstraints() == gr::property_map{{"x", 300.f}, {"y", 400.f}});
        expect(graph->blocks()[2]->uiConstraints() == gr::property_map{{"x", 700.f}, {"y", 800.f}});
        expect(eq(graph->blocks()[2]->name(), std::string_view{"conflicting"}));
    };

    "Collection port indices survive YAML loading"_test = [&] {
        using namespace gr;

        auto graph = loadGrcOrFail(context->registry, kTestGrc);

        const std::set<std::string> expectedEdges{
            "ArraySource<float64>#1#0 - ArraySinkImpl<float64, true, 42>#0#0",
            "ArraySource<float64>#1#1 - ArraySinkImpl<float64, true, 42>#0#1",
            "ArraySourceOne<float64>#0#0 - ArraySinkImpl<float64, true, 42>#1#1",
            "ArraySourceOne<float64>#0#1 - ArraySinkImpl<float64, true, 42>#1#0",
        };

        expect(eq(collectEdges(*graph), expectedEdges));
    };

    "Save and load"_test = [&] {
        // Test if we get the same graph when saving it and loading the saved
        // data into another graph
        using namespace gr;

        auto graph1        = loadGrcOrFail(context->registry, kTestGrc);
        auto graphSavedSrc = gr::saveGrc(*graph1, context->registry);
        auto graph2        = loadGrcOrFail(context->registry, graphSavedSrc);
        expect(eq(collectBlocks(*graph1), collectBlocks(*graph2)));
        expect(eq(collectEdges(*graph1), collectEdges(*graph2)));
    };
};

#if not defined(__EMSCRIPTEN__) // && not defined(__APPLE__)
const boost::ut::suite PluginsGrcTests = [] {
    auto context = makeTestContext();

    "Basic graph loading and storing using plugins"_test = [&] {
        using namespace gr;

        constexpr std::string_view kPluginsTestGrc = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: main_source
      event_count: 100
      unknown_property: 42
  - id: good::multiply<float64>
    parameters:
      name: multiplier
  - id: builtin_counter<float64>
    parameters:
      name: counter
  - id: good::cout_sink<float64>
    parameters:
      name: sink
      total_count: 100
      unknown_property: 42

connections:
  - [main_source, 0, multiplier, 0]
  - [multiplier, 0, counter, 0]
  - [counter, 0, sink, 0]
)";

        const auto graphSrc1 = ymlDecodeEncode<pmt::yaml::TypeTagMode::Auto>(kPluginsTestGrc);
        const auto graphSrc2 = ymlDecodeEncode<pmt::yaml::TypeTagMode::None>(kPluginsTestGrc);
        std::println("yml-before:\n {}\nwith type-tags:\n{}\nwithout type tags:\n{}", kPluginsTestGrc, graphSrc1, graphSrc2);

        auto graph  = loadGrcOrFail(context->registry, graphSrc1);
        auto graph2 = loadGrcOrFail(context->registry, kPluginsTestGrc);

        expect(eq(graph->blocks().size(), 4UZ));

        auto graphSavedSrc = gr::saveGrc(*graph, context->registry);

        expect(checkAndPrintMissingBlocks(graphSrc2, graphSavedSrc));

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(graph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());
    };

    "Basic graph and subgraph loading and storing using plugins"_test = [&] {
        using namespace gr;

        constexpr std::string_view kPluginsTestGrc = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: main_source
      event_count: 100
      unknown_property: 42
  - id: good::multiply<float64>
    parameters:
      name: multiplier
  - id: builtin_counter<float64>
    parameters:
      name: counter
  - id: good::cout_sink<float64>
    parameters:
      name: sink
      total_count: 100
      unknown_property: 42
  - id: SUBGRAPH
    parameters:
      name: chained_multiplier
    graph:
      blocks:
        - id: good::multiply<float64>
          parameters:
            name: multiplier1
        - id: good::multiply<float64>
          parameters:
            name: multiplier2
      connections:
        - [multiplier1, 0, multiplier2, 0]
      exported_ports:
        - [multiplier1, INPUT, in, in]
        - [multiplier2, OUTPUT, out, out]

connections:
  - [main_source, 0, multiplier, 0]
  - [multiplier, 0, chained_multiplier, 0]
  - [chained_multiplier, 0, counter, 0]
  - [counter, 0, sink, 0]
)";

        const auto graphSrc = ymlDecodeEncode(kPluginsTestGrc);
        auto       graph    = loadGrcOrFail(context->registry, graphSrc);

        expect(eq(graph->blocks().size(), 5UZ));

        auto graphSavedSrc = gr::saveGrc(*graph, context->registry);

        expect(checkAndPrintMissingBlocks(graphSrc, graphSavedSrc));
    };

    "Basic graph and subgraph loading and storing using plugins"_test = [&] {
        using namespace gr;

        constexpr std::string_view kPluginsTestGrc = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: main_source
      event_count: 100
      unknown_property: 42
  - id: good::multiply<float64>
    parameters:
      name: multiplier
  - id: builtin_counter<float64>
    parameters:
      name: counter
  - id: good::cout_sink<float64>
    parameters:
      name: sink
      total_count: 100
      unknown_property: 42
  - id: SUBGRAPH
    parameters:
      name: chained_multiplier
    graph:
      blocks:
        - id: good::multiply<float64>
          parameters:
            name: multiplier1
        - id: good::multiply<float64>
          parameters:
            name: multiplier2
      connections:
        - [multiplier1, 0, multiplier2, 0]
      exported_ports:
        - [multiplier1, INPUT, in, in]
        - [multiplier2, OUTPUT, out, out]

connections:
  - [main_source, 0, multiplier, 0]
  - [multiplier, 0, chained_multiplier, 0]
  - [chained_multiplier, 0, counter, 0]
  - [counter, 0, sink, 0]
)";

        const auto graphSrc = ymlDecodeEncode(kPluginsTestGrc);
        auto       graph    = loadGrcOrFail(context->registry, graphSrc);

        expect(eq(graph->blocks().size(), 5UZ));

        auto graphSavedSrc = gr::saveGrc(*graph, context->registry);

        expect(checkAndPrintMissingBlocks(graphSrc, graphSavedSrc));
    };

    "Basic graph and managed subgraph loading and storing using plugins"_test = [&] {
        using namespace gr;

        constexpr std::string_view kPluginsTestGrc = R"(
    blocks:
      - id: good::fixed_source<float64>
        parameters:
          name: main_source
          event_count: 100
          unknown_property: 42
      - id: good::multiply<float64>
        parameters:
          name: multiplier
      - id: builtin_counter<float64>
        parameters:
          name: counter
      - id: good::cout_sink<float64>
        parameters:
          name: sink
          total_count: 100
          unknown_property: 42
      - id: SUBGRAPH
        parameters:
          name: chained_multiplier
        scheduler:
          id: good::GoodMathScheduler
          parameters:
            defaultPoolName: default_cpu
        graph:
          blocks:
            - id: good::multiply<float64>
              parameters:
                name: multiplier1
            - id: good::multiply<float64>
              parameters:
                name: multiplier2
          connections:
            - [multiplier1, 0, multiplier2, 0]
          exported_ports:
            - [multiplier1, INPUT, in, in]
            - [multiplier2, OUTPUT, out, out]

    connections:
      - [main_source, 0, multiplier, 0]
      - [multiplier, 0, chained_multiplier, 0]
      - [chained_multiplier, 0, counter, 0]
      - [counter, 0, sink, 0]
    )";

        const auto graphSrc = ymlDecodeEncode(kPluginsTestGrc);
        auto       graph    = loadGrcOrFail(context->registry, graphSrc);

        expect(eq(graph->blocks().size(), 5UZ));

        auto graphSavedSrc = gr::saveGrc(*graph, context->registry);

        expect(checkAndPrintMissingBlocks(graphSrc, graphSavedSrc));
    };
};
#endif

#if not defined(__EMSCRIPTEN__) // && not defined(__APPLE__)
const boost::ut::suite PortTests = [] {
    using namespace boost::ut;
    using namespace boost::ext::ut;
    using namespace gr::test;

    auto context = makeTestContext();

    "Port buffer sizes"_test = [&] {
        constexpr std::string_view kTestGrc = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: main_source
      event_count: 100
      unknown_property: 42
  - id: good::multiply<float64>
    parameters:
      name: multiplier
  - id: builtin_counter<float64>
    parameters:
      name: counter
  - id: good::cout_sink<float64>
    parameters:
      name: sink
      total_count: 100
      unknown_property: 42

connections:
  - [main_source, 0, multiplier, 0, 1024]
  - [multiplier, 0, counter, 0, 2048]
  - [counter, 0, sink, 0, 8192]
)";

        using namespace gr;
        const auto graphSrc = ymlDecodeEncode(kTestGrc);

        auto graph = loadGrcOrFail(context->registry, graphSrc);

        {
            std::unordered_set expectedSizes{1024UZ, 2048UZ, 8192UZ};
            gr::graph::forEachEdge<gr::block::Category::NormalBlock>(*graph, [&expectedSizes](const auto& edge) {
                auto it = expectedSizes.find(edge.minBufferSize());
                if (it != expectedSizes.end()) {
                    expectedSizes.erase(it);
                } else {
                    expect(false);
                }
            });
            expect(expectedSizes.empty());

            expect(graph->connectPendingEdges());

            std::size_t thresholdSize = 2 * 8192UZ;
            gr::graph::forEachEdge<gr::block::Category::NormalBlock>(*graph, [&thresholdSize](const auto& edge) { //
                expect(thresholdSize >= edge.bufferSize());
            });
        }

        auto graphSavedSrc = gr::saveGrc(*graph, context->registry);

        {
            auto               graphDuplicate = loadGrcOrFail(context->registry, graphSavedSrc);
            std::unordered_set expectedSizes{1024UZ, 2048UZ, 8192UZ};
            gr::graph::forEachEdge<gr::block::Category::NormalBlock>(*graphDuplicate, [&expectedSizes](const auto& edge) {
                auto it = expectedSizes.find(edge.minBufferSize());
                if (it != expectedSizes.end()) {
                    expectedSizes.erase(it);
                } else {
                    expect(false);
                }
            });
            expect(expectedSizes.empty());
        }
    };

    "an edge size of undefined_Size, as an inspected graph reports an edge without one, loads as an edge without a size"_test = [&] {
        constexpr std::string_view kTestGrc = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: main_source
      event_count: 100
  - id: good::cout_sink<float64>
    parameters:
      name: sink
      total_count: 100

connections:
  - [main_source, 0, sink, 0, 4294967295]
)";

        auto        graph  = loadGrcOrFail(context->registry, ymlDecodeEncode(kTestGrc));
        std::size_t nEdges = 0UZ;
        gr::graph::forEachEdge<gr::block::Category::NormalBlock>(*graph, [&nEdges](const auto& edge) {
            ++nEdges;
            expect(eq(edge.minBufferSize(), gr::undefined_size));
            expect(eq(gr::serializeEdge(edge).template value_or<gr::Size_t>(gr::serialization_fields::kEdgeMinBufferSize, gr::Size_t{0U}), gr::undefined_Size)) << "and is reported as undefined_Size again";
        });
        expect(eq(nEdges, 1UZ));
        expect(graph->connectPendingEdges());
        gr::graph::forEachEdge<gr::block::Category::NormalBlock>(*graph, [](const auto& edge) { expect(lt(edge.bufferSize(), std::size_t{gr::undefined_Size})) << "the default buffer, not one of undefined_Size samples"; });
    };

    "Array of Ports"_test = [&] {
        using namespace gr;

        gr::Graph graph1;
        auto&     arraySink    = graph1.emplaceBlock<gr::testing::ArraySink<double>>();
        auto&     arraySource0 = graph1.emplaceBlock<gr::testing::ArraySource<double>>({{"name", "ArraySource0"}});
        auto&     arraySource1 = graph1.emplaceBlock<gr::testing::ArraySource<double>>({{"name", "ArraySource1"}});

        expect(graph1.connect(arraySource0, "outA#0"s, arraySink, "inB#1"s).has_value());
        expect(graph1.connect(arraySource1, "outA#1"s, arraySink, "inB#0"s).has_value());
        expect(graph1.connect(arraySource0, "outB#0"s, arraySink, "inA#0"s).has_value());
        expect(graph1.connect(arraySource1, "outB#1"s, arraySink, "inA#1"s).has_value());

        expect(graph1.reconnectAllEdges());

        expect(eq(graph1.edges().size(), 4UZ));
        for (const auto& edge : graph1.edges()) {
            expect(edge.state() == Edge::EdgeState::Connected);
        }

        const auto graph1Saved = gr::saveGrc(graph1, context->registry);
        const auto graph2      = loadGrcOrFail(context->registry, graph1Saved);

        expect(eq(collectBlocks(graph1), collectBlocks(*graph2)));
        expect(eq(collectEdges(graph1), collectEdges(*graph2)));
    };

    "Vector of Ports"_test = [&] {
        using namespace gr;

        gr::Graph graph1;
        auto&     vectorSink    = graph1.emplaceBlock<gr::testing::VectorSink<double>>();
        auto&     vectorSource0 = graph1.emplaceBlock<gr::testing::VectorSource<double>>({{"name", "VectorSource0"}});
        auto&     vectorSource1 = graph1.emplaceBlock<gr::testing::VectorSource<double>>({{"name", "VectorSource1"}});

        expect(graph1.connect(vectorSource0, "outA#0"s, vectorSink, "inB#1"s).has_value());
        expect(graph1.connect(vectorSource0, "outB#0"s, vectorSink, "inA#0"s).has_value());
        expect(graph1.connect(vectorSource1, "outA#1"s, vectorSink, "inB#0"s).has_value());
        expect(graph1.connect(vectorSource1, "outB#1"s, vectorSink, "inA#1"s).has_value());

        expect(graph1.reconnectAllEdges());

        expect(eq(graph1.edges().size(), 4UZ));
        for (const auto& edge : graph1.edges()) {
            expect(edge.state() == Edge::EdgeState::Connected);
        }

        const auto graph1Saved = gr::saveGrc(graph1, context->registry);
        const auto graph2      = loadGrcOrFail(context->registry, graph1Saved);

        expect(eq(collectBlocks(graph1), collectBlocks(*graph2)));
        expect(eq(collectEdges(graph1), collectEdges(*graph2)));
    };
};
#endif

const boost::ut::suite MalformedGrcTests = [] {
    using namespace gr::test;

    auto context = makeTestContext();

    struct Scenario {
        std::string yaml;
        std::string name;
        std::string expectedErrorFragment;
    };

    constexpr std::string_view kTwoBlocks = R"(
blocks:
  - id: gr::testing::Copy<float32>
    parameters:
      name: A
  - id: gr::testing::Copy<float32>
    parameters:
      name: B
)";

    const auto withConnection = [&](std::string_view connection) { return std::format("{}connections:\n  - {}\n", kTwoBlocks, connection); };

    const auto subGraphWith = [](std::string_view subGraphBody) {
        return std::format(R"(
blocks:
  - id: SUBGRAPH
    parameters:
      name: group
{}
connections: []
)",
            subGraphBody);
    };

    constexpr std::string_view kInnerGraph = R"(
    graph:
      blocks:
        - id: gr::testing::Copy<float32>
          parameters:
            name: inner
      connections: []
)";

    const auto exportedPort = [&](std::string_view port) { return std::format("{}      exported_ports:\n        - {}\n", kInnerGraph, port); };

    const std::vector<Scenario> scenarios = [&] {
        std::vector<Scenario> list;
        const auto            add = [&list](std::string yaml, std::string name, std::string fragment) { list.push_back(Scenario{std::move(yaml), std::move(name), std::move(fragment)}); };

        add("blocks:\n  - id: gr::testing::Copy<float32>\n    parameters: {}\n", "a block without a name", "Missing field name");
        add("blocks:\n  - id: gr::testing::Copy<float32>\n", "a block without parameters", "Missing field parameters");
        add("blocks:\n  - parameters:\n      name: A\n", "a block without an id", "Missing field id");
        add("blocks:\n  - id: not::a::Block<float32>\n    parameters:\n      name: A\n", "a block of an unknown type", "not::a::Block<float32>");

        add(withConnection("[A, out, B]"), "a connection with too few elements", "Unable to parse connection");
        add(withConnection("A"), "a connection that is not a list", "Unable to parse connection");
        add(withConnection("[X, out, B, in]"), "an unknown source block", "Unknown block 'X'");
        add(withConnection("[A, out, X, in]"), "an unknown destination block", "Unknown block 'X'");
        add(withConnection("['', out, B, in]"), "an empty source block name", "Invalid blockField");
        add(withConnection("[A, [0, 1, 2], B, in]"), "a port index list of the wrong length", "invalid length");
        add(withConnection("[A, [x, y], B, in]"), "a port index list that is not numeric", "not a list of indices");
        add(withConnection("[A, [-1, 0], B, in]"), "a negative port index pair", "out-of-range indices");
        add(withConnection("[A, 1.5, B, in]"), "a port that is neither a name nor an index", "neither an index");
        add(withConnection("[A, -1, B, in]"), "a negative port index", "out-of-range index");

        add(std::format("{}    ctx_parameters: 5\n", kTwoBlocks), "ctx_parameters that is not a list", "ctx_parameters is not a vector");
        add(std::format("{}    ctx_parameters: [5, hello]\n", "blocks:\n  - id: gr::testing::Copy<float32>\n    parameters:\n      name: A\n"), "a ctx_parameters entry that is not a map", "ctxPar is not a property_map");
        add(std::format("{}    ctx_parameters:\n      - context: only_a_name\n", "blocks:\n  - id: gr::testing::Copy<float32>\n    parameters:\n      name: A\n"), "a ctx_parameters entry without time and parameters", "Missing context values");

        add(subGraphWith(exportedPort("[inner, INPUT, in]")), "an exported port with too few fields", "Unable to parse exported port");
        add(subGraphWith(exportedPort("[inner, INPUT, 1, 2]")), "an exported port with non-string fields", "Required fields for exported ports missing");
        add(subGraphWith(exportedPort("[nope, INPUT, in, exported_in]")), "an exported port of an unknown block", "not found");
        add(subGraphWith(exportedPort("[inner, INPUT, no_such_port, exported_in]")), "an exported port that does not exist", "");
        add(subGraphWith(std::format("{}    scheduler: 42\n", kInnerGraph)), "a scheduler that is not a map", "scheduler is not a property_map");
        add(subGraphWith(std::format("{}    scheduler:\n      parameters: {{}}\n", kInnerGraph)), "a scheduler without an id", "Missing field id");
        add(subGraphWith(std::format("{}    scheduler:\n      id: not::a::Scheduler\n", kInnerGraph)), "a scheduler of an unknown type", "not::a::Scheduler");
        add(subGraphWith("    graph:\n      blocks:\n        - id: not::a::Block<float32>\n          parameters:\n            name: inner\n"), "a sub-graph containing an unknown block", "not::a::Block<float32>");

        add("blocks: [unterminated", "yaml that cannot be parsed", "Could not parse yaml");
        return list;
    }();

    "malformed graph definitions are rejected with an error"_test = [&] {
        for (const auto& scenario : scenarios) {
            const auto graph = gr::loadGrc(scenario.yaml, context->registry);
            expect(!graph.has_value()) << std::format("expected an error for {}", scenario.name);
            if (!graph.has_value()) {
                const std::string message = std::string(graph.error().message);
                expect(message.find(scenario.expectedErrorFragment) != std::string::npos) << std::format("{}: error '{}' does not mention '{}'", scenario.name, message, scenario.expectedErrorFragment);
            }
        }
    };

    "stored settings contexts under a short key are loaded"_test = [&] {
        constexpr std::string_view kYaml = R"(
blocks:
  - id: gr::testing::Copy<float32>
    parameters:
      name: A
    ctx_parameters:
      - context: ctx_short
        ctx_time: !!uint64 100
        parameters:
          name: A
)";
        const auto                 graph = gr::loadGrc(kYaml, context->registry);
        expect(graph.has_value()) << (graph.has_value() ? std::string{} : std::string(graph.error().message));
    };

    "a misspelt setting is loaded with a warning that names the block and the key"_test = [&] {
        constexpr std::string_view    kYaml = R"(
blocks:
  - id: gr::testing::Copy<float32>
    parameters:
      name: A
      disconect_on_done: false
)";
        gr::log::HistoryLoggerBackend history;
        gr::log::Backend* const       previous = gr::log::setBackend(&history);
        const auto                    graph    = gr::loadGrc(kYaml, context->registry);
        std::ignore                            = gr::log::setBackend(previous);
        expect(graph.has_value()) << "the graph still loads";

        std::vector<std::string> unknownKeyWarnings;
        std::ignore = history.snapshot(
            [](const gr::log::LogRecord& record, void* user) noexcept {
                const std::string_view text{record.text, record.textLength};
                if (record.level == gr::log::Level::warning && text.contains("is not a setting")) {
                    static_cast<std::vector<std::string>*>(user)->emplace_back(text);
                }
            },
            &unknownKeyWarnings);
        expect(eq(unknownKeyWarnings.size(), 1UZ)) << "only the misspelt key is reported";
        expect(!unknownKeyWarnings.empty() && unknownKeyWarnings.front().contains("'disconect_on_done'") && unknownKeyWarnings.front().starts_with("block '")) << "the warning names the block and the key";
    };

    "stored settings contexts under prefixed keys are loaded"_test = [&] {
        constexpr std::string_view kYaml = R"(
blocks:
  - id: gr::testing::Copy<float32>
    parameters:
      name: A
    ctx_parameters:
      - gr:context: ctx_prefixed
        gr:ctx_time: !!uint64 200
        parameters:
          name: A
)";
        const auto                 graph = gr::loadGrc(kYaml, context->registry);
        expect(graph.has_value()) << (graph.has_value() ? std::string{} : std::string(graph.error().message));
    };

    "a context stored without a time stays untimed after save and load, so an expiry keeps it"_test = [&] {
        gr::Graph  graph;
        auto&      block = graph.emplaceBlock<gr::testing::ArraySink<double>>();
        const auto t100  = std::uint64_t{100};
        expect(block.settings().set({{"name", "untimed"}}, gr::SettingsCtx{std::uint64_t{0}, "ctx_untimed"}).empty());
        expect(block.settings().set({{"name", "timed"}}, gr::SettingsCtx{t100, "ctx_timed"}).empty());

        const auto reloaded = loadGrcOrFail(context->registry, gr::saveGrc(graph, context->registry));
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(*reloaded, [](const auto node) {
            node->settings().autoUpdate(gr::property_map{gr::tag::kContextExpire(std::numeric_limits<std::uint64_t>::max())});
            const auto stored = node->settings().getStoredAll();
            expect(stored.contains("ctx_untimed")) << "an untimed context must survive an expiry after a reload";
            expect(!stored.contains("ctx_timed")) << "a timed context not seen since the expiry time must expire";
        });
    };

    "a saved graph leaves out the values tags wrote and keeps the ones that were set"_test = [&] {
        using namespace std::string_literals;
        struct SaveScenario {
            std::string_view           description;
            gr::property_map           construction;
            gr::property_map           staged;
            bool                       storesDefaults;
            std::optional<std::string> tagValue;
            std::string                reloadedValue;
            bool                       followsTagsAfterReload;
        };
        const std::array saveScenarios{
            SaveScenario{"no tag yet: it holds its default", {}, {}, false, std::nullopt, ""s, true},
            SaveScenario{"a tag wrote it", {}, {}, false, "from a tag"s, ""s, true},
            SaveScenario{"set at construction, a tag ignored", {{"string_setting", "constructed"}}, {}, false, "from a tag"s, "constructed"s, false},
            SaveScenario{"set by a Set message", {}, {{"string_setting", "staged"}}, false, std::nullopt, "staged"s, false},
            SaveScenario{"set by a Set message, then stored as the default", {}, {{"string_setting", "staged"}}, true, std::nullopt, "staged"s, false},
            SaveScenario{"set by a Set message, a tag ignored", {}, {{"string_setting", "staged"}}, false, "from a tag"s, "staged"s, false},
        };
        for (const SaveScenario& scenario : saveScenarios) {
            gr::Graph graph;
            auto&     block = graph.emplaceBlock<gr::testing::ArraySink<double>>(scenario.construction);
            if (!scenario.staged.empty()) {
                expect(block.settings().setStaged(scenario.staged).empty());
                std::ignore = block.settings().applyStagedParameters();
            }
            if (scenario.storesDefaults) {
                expect(block.settings().setStaged(gr::property_map{{gr::tag::kStoreDefaults.shortKey(), true}}).empty());
                std::ignore = block.settings().applyStagedParameters();
            }
            if (scenario.tagValue.has_value()) {
                block.settings().autoUpdate(gr::property_map{{"string_setting", *scenario.tagValue}});
                std::ignore = block.settings().applyStagedParameters();
            }

            const auto reloaded = loadGrcOrFail(context->registry, gr::saveGrc(graph, context->registry));
            gr::graph::forEachBlock<gr::block::Category::NormalBlock>(*reloaded, [&scenario](const auto node) {
                expect(eq(test::getValueOrFail<std::string>(*node->settings().get("string_setting")), scenario.reloadedValue)) << scenario.description;
                expect(eq(std::ranges::contains(node->settings().autoUpdateParameters(), std::string_view{"string_setting"}), scenario.followsTagsAfterReload)) << scenario.description;
            });
        }
    };

    "a block's YAML inspection leaves out the values tags wrote, as a saved graph does"_test = [&] {
        gr::Graph graph;
        auto&     block = graph.emplaceBlock<gr::testing::ArraySink<double>>({{"bool_setting", true}});
        block.settings().autoUpdate(gr::property_map{{"string_setting", "from a tag"}});
        std::ignore = block.settings().applyStagedParameters();

        const gr::Message                request = gr::message::make(gr::message::Command::Get, {.endpoint = gr::graph::property::kInspectBlock}, gr::property_map{{gr::message::key::kUniqueName, block.unique_name.value()}, {gr::message::key::kSerializationFormat, "yaml"}});
        const std::optional<gr::Message> reply   = gr::graph::inspectBlock(context->registry, graph, request);
        expect(fatal(reply.has_value()));
        const std::string                                                yaml      = gr::message::data(*reply)->value_or<std::string>(gr::message::key::kYaml, std::string{});
        const std::expected<gr::property_map, gr::pmt::yaml::ParseError> inspected = gr::pmt::yaml::deserialize(yaml);
        expect(fatal(inspected.has_value()));
        const auto& parameters = gr::test::getValueOrFail<gr::property_map>(inspected->find_value("parameters"));
        expect(parameters.contains("bool_setting")) << "a value set at construction is kept";
        expect(!parameters.contains("string_setting")) << "a value a tag wrote is left out";
    };

    "a saved context keeps only the settings set in it, so the others still follow tags after a reload"_test = [&] {
        gr::Graph graph;
        auto&     block = graph.emplaceBlock<gr::testing::ArraySink<double>>();
        expect(block.settings().set({{"bool_setting", true}}, gr::SettingsCtx{std::uint64_t{0}, "ctx_a"}).empty());

        const auto reloaded = loadGrcOrFail(context->registry, gr::saveGrc(graph, context->registry));
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(*reloaded, [](const auto node) {
            const auto stored = node->settings().getStoredAll();
            expect(fatal(stored.contains("ctx_a")));
            const gr::SettingsCtx ctxA = stored.at("ctx_a").front().context;
            expect(!std::ranges::contains(node->settings().autoUpdateParameters(ctxA), std::string_view{"bool_setting"})) << "set in the context: pinned";
            expect(std::ranges::contains(node->settings().autoUpdateParameters(ctxA), std::string_view{"string_setting"})) << "not set in the context: follows tags";
        });
    };

    "a context switch does not pin the settings it restages, so they follow tags again after a reload"_test = [&] {
        gr::Graph graph;
        auto&     block = graph.emplaceBlock<gr::testing::ArraySink<double>>();
        expect(block.settings().set({{"bool_setting", true}}, gr::SettingsCtx{std::uint64_t{0}, "ctx_a"}).empty());
        expect(fatal(block.settings().activateContext(gr::SettingsCtx{std::uint64_t{0}, "ctx_a"}).has_value()));
        std::ignore = block.settings().applyStagedParameters();
        expect(fatal(block.settings().activateContext().has_value()));
        std::ignore = block.settings().applyStagedParameters();
        block.settings().autoUpdate(gr::property_map{{"bool_setting", false}});
        std::ignore = block.settings().applyStagedParameters();

        const auto reloaded = loadGrcOrFail(context->registry, gr::saveGrc(graph, context->registry));
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(*reloaded, [](const auto node) { //
            expect(std::ranges::contains(node->settings().autoUpdateParameters(), std::string_view{"bool_setting"})) << "restaged by the context switch, written last by a tag: follows tags";
        });
    };
};

const boost::ut::suite SettingsTests = [] {
    using namespace gr::test;
    auto context = makeTestContext();

    "Settings serialization"_test = [&] {
        using namespace gr;

        gr::Graph  graph1;
        const auto expectedString       = std::string("abc");
        const bool expectedBool         = true;
        const auto expectedComplex      = std::complex<double>(1., 1.);
        const auto expectedStringVector = std::vector<std::string>{"a", "b", "c"};
        const auto expectedBoolVector   = std::vector<bool>{true, false, true};
        const auto expectedDoubleVector = std::vector{1., 2., 3.};
        const auto expectedInt16Vector  = std::vector<std::int16_t>{1, 2, 3};

        using Complex                    = std::complex<double>;
        const auto expectedComplexVector = std::vector<std::complex<double>>{Complex{1., 1.}, Complex{2., 2.}, Complex{3., 3.}};

        std::ignore = graph1.emplaceBlock<gr::testing::ArraySink<double>>({{"bool_setting", bool(expectedBool)}, {"string_setting", expectedString}, {"complex_setting", expectedComplex}, //
            {"bool_vector", expectedBoolVector}, {"string_vector", expectedStringVector}, {"double_vector", expectedDoubleVector}, {"int16_vector", expectedInt16Vector}, {"complex_vector", expectedComplexVector}});

        const auto graph1Saved = gr::saveGrc(graph1, context->registry);
        const auto graph2      = loadGrcOrFail(context->registry, graph1Saved);
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(*graph2, [&](const auto node) {
            const auto settings = node->settings().get();
            expect(eq(test::getValueOrFail<bool>(settings.find_value("bool_setting")), expectedBool));
            expect(eq(test::getValueOrFail<std::string>(settings.find_value("string_setting")), expectedString));
            expect(eq(test::getValueOrFail<std::complex<double>>(settings.find_value("complex_setting")), expectedComplex));
            expect(eq(test::getValueOrFail<std::vector<bool>>(settings.find_value("bool_vector")), expectedBoolVector));
            expect(eq(test::getValueOrFail<std::vector<double>>(settings.find_value("double_vector")), expectedDoubleVector));
            expect(eq(test::getValueOrFail<std::vector<int16_t>>(settings.find_value("int16_vector")), expectedInt16Vector));
            expect(eq(test::getValueOrFail<std::vector<std::complex<double>>>(settings.find_value("complex_vector")), expectedComplexVector));
        });

        expect(eq(collectBlocks(graph1), collectBlocks(*graph2)));
        expect(eq(collectEdges(graph1), collectEdges(*graph2)));
    };

    "Context settings"_test = [&] {
        using namespace gr;

        gr::Graph  graph1;
        auto&      block = graph1.emplaceBlock<gr::testing::ArraySink<double>>({{"name", "ArraySink0"}});
        const auto now   = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
        expect(block.settings().set({{"name", "ArraySink1"}}, SettingsCtx{now, "1"}).empty());
        expect(block.settings().getStoredAll().size() == 2);
        expect(block.settings().set({{"name", "ArraySink1+10"}}, SettingsCtx{now + 10'000'000'000ULL, "1"}).empty());
        expect(block.settings().getStoredAll().size() == 2);
        expect(block.settings().set({{"name", "ArraySink1+20"}}, SettingsCtx{now + 20'000'000'000ULL, "1"}).empty());
        expect(block.settings().getStoredAll().size() == 2);
        expect(block.settings().set({{"name", "ArraySink2"}}, SettingsCtx{now, "2"}).empty());
        expect(block.settings().getStoredAll().size() == 3);
        expect(block.settings().set({{"name", "ArraySink3"}}, SettingsCtx{now, "3"}).empty()); // string-encoded int
        expect(block.settings().getStoredAll().size() == 4);

        const auto graph1Saved = gr::saveGrc(graph1, context->registry);

        const auto graph2 = loadGrcOrFail(context->registry, graph1Saved);

        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(*graph2, [&](const auto node) {
            const auto& stored = node->settings().getStoredAll();
            expect(eq(node->settings().getNStoredParameters(), 6UZ));
            for (const auto& [ctx, ctxParameters] : stored) {
                for (const auto& [ctxTime, settingsMap, timed] : ctxParameters) {
                    std::string expectedName = "ArraySink0";
                    if (ctxTime.context == "1" && ctxTime.time == now) {
                        expectedName = "ArraySink1";
                    } else if (ctxTime.context == "1" && ctxTime.time == now + 10'000'000'000ULL) {
                        expectedName = "ArraySink1+10";
                    } else if (ctxTime.context == "1" && ctxTime.time == now + 20'000'000'000ULL) {
                        expectedName = "ArraySink1+20";
                    } else if (ctxTime.context == "2" && ctxTime.time == now) {
                        expectedName = "ArraySink2";
                    } else if (ctxTime.context == "3" && ctxTime.time == now) {
                        expectedName = "ArraySink3";
                    }

                    expect(eq(test::getValueOrFail<std::string>(settingsMap.find_value("name")), expectedName));
                }
            }
        });

        expect(eq(collectBlocks(graph1), collectBlocks(*graph2)));
        expect(eq(collectEdges(graph1), collectEdges(*graph2)));
    };

    "decimating block sample_rate survives saveGrc/loadGrc"_test = [&] {
        using namespace gr;

        constexpr float      kInputRate  = 10'000.f;
        constexpr gr::Size_t kDecimation = 10U;
        const property_map   config{{"sample_rate", kInputRate}, {"f_low", 10.f}, {"decimation", kDecimation}};

        auto activeRate = [](const auto& block) { return test::getValueOrFail<float>(*block.settings().get("sample_rate")); };

        gr::Graph graph;
        auto&     filter = graph.emplaceBlock<gr::filter::BasicDecimatingFilter<float>>(config);

        const std::string yaml = gr::saveGrc(graph, context->registry);
        expect(eq(filter.sample_rate, kInputRate)) << "serialising a graph must not change a block member";
        expect(eq(activeRate(filter), kInputRate)) << "the persisted rate must be the block's input rate";

        const auto  reloaded = loadGrcOrFail(context->registry, yaml);
        std::size_t nBlocks  = 0UZ;
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(*reloaded, [&](const auto node) {
            nBlocks++;
            const auto settings = node->settings().get();
            expect(eq(test::getValueOrFail<float>(settings.find_value("sample_rate")), kInputRate)) << "reloaded sample_rate";
            expect(eq(test::getValueOrFail<gr::Size_t>(settings.find_value("decimation")), kDecimation)) << "reloaded decimation";
            expect(eq(test::getValueOrFail<gr::Size_t>(settings.find_value("input_chunk_size")), kDecimation)) << "reloaded input_chunk_size";
        });
        expect(eq(nBlocks, 1UZ)) << "reloaded block count";
    };
};

const boost::ut::suite GetPropertyTests = [] {
    using namespace boost::ut;
    using namespace std::string_view_literals;

    "getProperty<property_map>: returned map survives source destruction"_test = [] {
        // Pre-fix this returned a view-mode ValueMap aliasing the source's freed bytes.
        gr::property_map result;
        {
            gr::property_map nested;
            nested.insert_or_assign("k1", std::int64_t{100});
            nested.insert_or_assign("k2", std::int64_t{200});
            gr::property_map parent;
            parent.insert_or_assign("nested", nested);

            auto exp = gr::getProperty<gr::property_map>(parent, "nested"sv);
            expect(exp.has_value()) << "getProperty must succeed";
            result = std::move(*exp);
        }
        expect(eq(result.size(), 2UZ));
        expect(result.contains("k1"));
        expect(result.contains("k2"));
        expect(eq(test::getValueOrFail<std::int64_t>(result.find_value("k1")), std::int64_t{100}));
        expect(eq(test::getValueOrFail<std::int64_t>(result.find_value("k2")), std::int64_t{200}));
    };

    "getProperty<property_map>: two-level recursive lookup returns owning copy"_test = [] {
        gr::property_map result;
        {
            gr::property_map leaf;
            leaf.insert_or_assign("alpha", float{1.5f});
            gr::property_map mid;
            mid.insert_or_assign("inner", leaf);
            gr::property_map outer;
            outer.insert_or_assign("mid", mid);

            auto exp = gr::getProperty<gr::property_map>(outer, "mid"sv, "inner"sv);
            expect(exp.has_value());
            result = std::move(*exp);
        }
        expect(eq(result.size(), 1UZ));
        expect(result.contains("alpha"));
        expect(eq(test::getValueOrFail<float>(result.find_value("alpha")), 1.5f));
    };

    "getProperty<property_map>: nested Tensor<Value> entries survive"_test = [] {
        gr::property_map result;
        {
            Tensor<gr::Value> entries;
            entries.emplace_back(gr::Value{std::string_view{"first"}});
            entries.emplace_back(gr::Value{std::string_view{"second"}});

            gr::property_map nested;
            nested.insert_or_assign("items", std::move(entries));
            gr::property_map parent;
            parent.insert_or_assign("nested", nested);

            auto exp = gr::getProperty<gr::property_map>(parent, "nested"sv);
            expect(exp.has_value());
            result = std::move(*exp);
        }
        const std::optional<Value> found = result.find_value("items");
        expect(found.has_value()) << fatal;
        const Value itemsValue = *found;
        const auto  items      = itemsValue.value_or(Tensor<gr::Value>{});
        expect(eq(items.size(), 2UZ));
        expect(eq(items.data()[0].value_or(std::string_view{}), std::string_view{"first"}));
        expect(eq(items.data()[1].value_or(std::string_view{}), std::string_view{"second"}));
    };

    "getProperty<std::string>: returns owning string"_test = [] {
        std::string result;
        {
            gr::property_map parent;
            parent.insert_or_assign("name", "alpha");
            auto exp = gr::getProperty<std::string>(parent, "name"sv);
            expect(exp.has_value());
            result = std::move(*exp);
        }
        expect(eq(result, std::string{"alpha"}));
    };

    "getProperty<property_map>: returned map is owning (not view-mode)"_test = [] {
        gr::property_map parent;
        gr::property_map nested;
        nested.insert_or_assign("k", std::int32_t{1});
        parent.insert_or_assign("nested", nested);

        const auto exp = gr::getProperty<gr::property_map>(parent, "nested"sv);
        expect(exp.has_value());
        expect(!exp->is_view()) << "returned property_map must own its bytes";
    };

    "getProperty: missing key returns unexpected"_test = [] {
        const gr::property_map parent;
        const auto             exp = gr::getProperty<gr::property_map>(parent, "missing"sv);
        expect(!exp.has_value());
    };

    "getProperty of a number converts a stored number without loss, nested or not"_test = [] {
        gr::property_map inner;
        inner.insert_or_assign("rate", 48'000.f);
        gr::property_map parent;
        parent.insert_or_assign("gain", std::int64_t{3});
        parent.insert_or_assign("big", std::int64_t{1} << 40);
        parent.insert_or_assign("inner", inner);

        expect(eq(gr::getProperty<double>(parent, "inner"sv, "rate"sv).value_or(0.), 48'000.)) << "a float read as a double";
        expect(eq(gr::getProperty<float>(parent, "gain"sv).value_or(0.f), 3.f)) << "an int64 read as a float";
        expect(eq(gr::getProperty<std::int64_t>(parent, "gain"sv).value_or(0), std::int64_t{3})) << "the stored type itself";
        expect(!gr::getProperty<std::int32_t>(parent, "big"sv).has_value()) << "2^40 does not fit an int32";
    };

    "getProperty converts neither text nor bool, and names the field it could not read"_test = [] {
        gr::property_map parent;
        parent.insert_or_assign("count", "42");
        parent.insert_or_assign("enabled", true);
        parent.insert_or_assign("name", true);

        expect(!gr::getProperty<int>(parent, "count"sv).has_value()) << "text is not parsed into a number";
        expect(!gr::getProperty<double>(parent, "enabled"sv).has_value()) << "a bool is not a number";
        const auto name = gr::getProperty<std::string>(parent, "name"sv);
        expect(!name.has_value()) << "a bool is not a block name";
        expect(!name.has_value() && name.error().message.contains("name")) << "the error names the field";
        expect(!gr::getProperty<std::string>(parent, "inner"sv, "rate"sv).has_value()) << "a missing map on the way";
    };

    "getProperty<Tensor<Value>> reads a list of maps through nested names, each map with its entries"_test = [] {
        Tensor<gr::Value> blocks;
        for (const std::string_view id : {"source"sv, "sink"sv}) {
            gr::property_map block;
            block.insert_or_assign("id", id);
            block.insert_or_assign("sample_rate", 1000.f);
            blocks.emplace_back(gr::Value{block});
        }
        gr::property_map graph;
        graph.insert_or_assign("blocks", std::move(blocks));
        gr::property_map reply;
        reply.insert_or_assign("graph", graph);

        const auto read = gr::getProperty<Tensor<gr::Value>>(reply, "graph"sv, "blocks"sv);
        expect(read.has_value() && eq(read->size(), 2UZ)) << fatal;
        for (const auto& [block, id] : std::views::zip(*read, std::array{"source"sv, "sink"sv})) {
            expect(eq(gr::getProperty<std::string>(block, "id"sv).value_or(""), std::string{id}));
            expect(eq(gr::getProperty<float>(block, "sample_rate"sv).value_or(0.f), 1000.f));
        }
    };

    "getProperty<Tensor<T>> reads a number tensor of its own element type only, and names the field it could not read"_test = [] {
        gr::property_map parent;
        parent.insert_or_assign("taps", Tensor<float>(gr::data_from, {0.25f, 0.5f, 0.25f}));
        parent.insert_or_assign("counts", Tensor<std::int64_t>(gr::data_from, {std::int64_t{1}, std::int64_t{1} << 40}));

        const auto taps = gr::getProperty<Tensor<float>>(parent, "taps"sv);
        expect(taps.has_value() && std::ranges::equal(*taps, std::array{0.25f, 0.5f, 0.25f}));
        const auto counts = gr::getProperty<Tensor<std::int64_t>>(parent, "counts"sv);
        expect(counts.has_value() && std::ranges::equal(*counts, std::array{std::int64_t{1}, std::int64_t{1} << 40}));

        const auto missing = gr::getProperty<Tensor<float>>(parent, "window"sv);
        expect(!missing.has_value() && missing.error().message.contains("window")) << "a missing entry names the field";
        const auto widened = gr::getProperty<Tensor<double>>(parent, "taps"sv);
        expect(!widened.has_value()) << "a float tensor is not converted to a double one";
        expect(!widened.has_value() && widened.error().message.contains("taps") && widened.error().message.contains("Float32") && widened.error().message.contains("float64")) << "the error names the field and both types:" << (widened ? std::string{} : widened.error().message);
    };

    "getProperty<Tensor<T>> returns an owning tensor that outlives its source"_test = [] {
        Tensor<float> result;
        {
            gr::property_map parent;
            parent.insert_or_assign("taps", Tensor<float>(gr::data_from, {1.f, 2.f, 3.f}));
            const gr::pmt::Value source(parent);
            result = gr::getProperty<Tensor<float>>(source, "taps"sv).value_or(Tensor<float>{});
        }
        expect(std::ranges::equal(result, std::array{1.f, 2.f, 3.f}));
    };

    "getProperty through a field that holds no map is an error naming that field"_test = [] {
        gr::property_map parent;
        parent.insert_or_assign("gain", 3.0);

        const auto nested = gr::getProperty<double>(parent, "gain"sv, "rate"sv);
        expect(!nested.has_value() && nested.error().message.contains("gain") && nested.error().message.contains("no map")) << "a number on the way to a nested field";
        const auto fromValue = gr::getProperty<double>(gr::pmt::Value(3.0), "rate"sv);
        expect(!fromValue.has_value() && fromValue.error().message.contains("no map")) << "a value that is not a map";
        expect(eq(gr::getProperty<double>(gr::pmt::Value(parent), "gain"sv).value_or(0.), 3.)) << "a value that is a map is read like the map";
    };

    "getProperty<property_map>: returned map inherits source map's PMR allocator"_test = [] {
        gr::allocator::pmr::CountingResource mr;
        gr::property_map                     parent{&mr};
        gr::property_map                     nested{&mr};
        nested.insert_or_assign("k", std::int32_t{7});
        parent.insert_or_assign("nested", nested);

        const auto allocsBefore = mr.allocCount;

        const auto exp = gr::getProperty<gr::property_map>(parent, "nested"sv);
        expect(exp.has_value());
        expect(exp->resource() == &mr) << "returned property_map must inherit the source map's PMR resource";
        expect(gt(mr.allocCount, allocsBefore)) << "the owning materialisation must allocate on the source's arena";
    };
};

namespace requires_test {

struct ProbeV1 : Block<ProbeV1> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(ProbeV1, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

struct ProbeV2 : Block<ProbeV2> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(ProbeV2, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

struct Alpha : Block<Alpha> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(Alpha, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

struct Detacher : Block<Detacher> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(Detacher, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

using gr::testing::SingleBlockModule;

using ProbeModuleV1 = SingleBlockModule<ProbeV1, "=probe::Probe", "probe", "1.2.0">;
using ProbeModuleV2 = SingleBlockModule<ProbeV2, "=probe::Probe", "probe", "2.0.0">;
using AlphaModule   = SingleBlockModule<Alpha, "=alpha::Alpha", "alpha", "0.3.1">;
using BundleModule  = SingleBlockModule<Alpha, "=bundle::Alpha", "peak-finder", "1.0.0">;

std::function<void()> gWhileCreatingDetacher; // set by the scenarios that change the registry while a graph loads
int                   gDetacherCreations = 0;

std::expected<BlockModel*, Error> createDetacher(const module::CreateContext& context, const property_map& parameters) noexcept {
    ++gDetacherCreations;
    if (gWhileCreatingDetacher) {
        gWhileCreatingDetacher();
    }
    return module::createBlock<Detacher>(context, parameters);
}

constexpr std::array<module::InstanceEntry, 1>                  kDetacherEntries{module::InstanceEntry{.name = "detacher::Detacher", .typeName = meta::type_name<Detacher>(), .create = &createDetacher, .facts = &module::kTypeFacts<Detacher>}};
constexpr std::array<std::span<const module::InstanceEntry>, 1> kDetacherUnits{std::span<const module::InstanceEntry>{kDetacherEntries}};
constexpr module::Tables                                        kDetacherTables{kDetacherUnits, {}, {}};
constexpr module::Descriptor                                    kDetacherDescriptor = module::makeDescriptor("detacher", "1.0.0", "LGPL-3.0-or-later", kDetacherTables);

struct ProbeRegistry {
    BlockRegistry registry;

    ProbeRegistry() {
        std::ignore = gr::blocklib::initGrTestingBlocks(registry);
        expect(registry.attach(ProbeModuleV1::kDescriptor, ModuleOrigin::file).has_value());
        expect(registry.attach(ProbeModuleV2::kDescriptor, ModuleOrigin::file).has_value());
    }
};

constexpr std::string_view kProbeGraph = R"(
blocks:
  - id: gr::testing::NullSource<float32>
    parameters:
      name: src
  - id: probe::Probe
    parameters:
      name: probe
  - id: gr::testing::NullSink<float32>
    parameters:
      name: sink
connections:
  - [src, out, probe, in]
  - [probe, out, sink, in]
)";

std::string withRequires(std::string_view requiresYaml, std::string_view rest = kProbeGraph) { return std::format("requires:\n{}{}", requiresYaml, rest); }

std::string loadError(const BlockRegistry& registry, std::string_view yaml) {
    const auto graph = loadGrc(yaml, registry);
    return graph.has_value() ? std::string{"loaded"} : graph.error().message;
}

std::string probeTypeNameOf(const meta::indirect<Graph>& graph) {
    for (const auto& block : graph->blocks()) {
        if (block->name() == "probe") {
            return std::string{block->typeName()};
        }
    }
    return {};
}

bool isPinnedVisible(const BlockRegistry& registry, std::string_view id, std::string_view version) {
    const ModuleRecord visible = registry.snapshot().visibleModule(id);
    return visible.descriptor != nullptr && visible.pinned && std::string_view{visible.descriptor->version} == version;
}

} // namespace requires_test

const boost::ut::suite RequiresGrcTests = [] {
    using namespace requires_test;

    "a file without requires loads as before, and a graph of built-in and inserted blocks saves none"_test = [] {
        BlockRegistry registry;
        std::ignore = gr::blocklib::initGrTestingBlocks(registry);
        expect(registry.insert<ProbeV1, "=inserted::Probe">().has_value());
        const std::string yaml = "blocks:\n  - id: gr::testing::NullSource<float32>\n    parameters:\n      name: src\n  - id: inserted::Probe\n    parameters:\n      name: probe\nconnections:\n  - [src, out, probe, in]\n";

        const auto graph = loadGrc(yaml, registry);
        expect(graph.has_value()) << fatal;
        const auto saved = pmt::yaml::deserialize(saveGrc(**graph, registry));
        expect(saved.has_value()) << fatal;
        expect(!saved->contains("requires"));
        expect(saved->contains("blocks"));
    };

    "a flow graph naming a type only a local registry holds loads with that registry and is refused without it"_test = [] {
        BlockRegistry local;
        std::ignore = gr::blocklib::initGrTestingBlocks(local);
        expect(fatal(local.insert<ProbeV1, "=qa_grc::OnlyLocal">().has_value()));
        const std::string yaml = "blocks:\n  - id: qa_grc::OnlyLocal\n    parameters:\n      name: probe\n";

        expect(!loadGrc(yaml).has_value()) << "the global registry does not hold it";
        const auto loaded = loadGrc(yaml, local);
        expect(fatal(loaded.has_value())) << [&] { return loaded ? std::string{} : loaded.error().message; };
        expect(saveGrc(**loaded, local).contains("qa_grc::OnlyLocal"));
    };

    "a graph with a plain sub-graph is saved and loaded by a registry that holds no sub-graph entry"_test = [] {
        BlockRegistry registry;
        std::ignore              = gr::blocklib::initGrTestingBlocks(registry);
        const std::string yaml   = "blocks:\n  - id: SUBGRAPH\n    parameters:\n      name: plain\n    graph:\n      blocks:\n        - id: gr::testing::Copy<float32>\n          parameters:\n            name: inner\n";
        const auto        loaded = loadGrc(yaml, registry);
        expect(fatal(loaded.has_value())) << [&loaded] { return loaded ? std::string{} : loaded.error().message; };
        const std::string saved    = saveGrc(**loaded, registry);
        const auto        reloaded = loadGrc(saved, registry);
        expect(fatal(reloaded.has_value())) << [&reloaded] { return reloaded ? std::string{} : reloaded.error().message; };
        expect(eq(collectBlocks(**reloaded), collectBlocks(**loaded))) << "unique names differ between saves, so the blocks are compared, not the text";
        expect(eq((*reloaded)->blocks().size(), 1UZ));
        expect((*reloaded)->blocks().front()->asSchedulerModel() == nullptr);
        expect(!saved.contains("scheduler:"));

        expect(module::attachFile(registry, GR4_CORE_PLUGIN_FILE).has_value());
        expect(!saveGrc(**reloaded, registry).contains("requires:")) << "gr-core is no requirement of a plain sub-graph";
    };

    "a file requiring an attached module in range loads the block of the visible version"_test = [] {
        ProbeRegistry probes;
        const auto    graph = loadGrc(withRequires("  - module: probe\n    version: \">=1.0.0 <3\"\n  - module: probe\n"), probes.registry);
        expect(graph.has_value()) << [&graph] { return graph.has_value() ? std::string() : graph.error().message; } << fatal;
        expect(probeTypeNameOf(*graph).ends_with("ProbeV2")) << probeTypeNameOf(*graph);
    };

    "an entry no attached module meets is refused naming it, the first failing entry wins and no block is created"_test = [] {
        ProbeRegistry probes;
        expect(probes.registry.attach(kDetacherDescriptor, ModuleOrigin::file).has_value());
        const std::string rest = "blocks:\n  - id: detacher::Detacher\n    parameters:\n      name: detacher\n";
        gDetacherCreations     = 0;

        expect(eq(loadError(probes.registry, withRequires("  - module: nothere\n", rest)), std::string{"requires[0] module 'nothere': not attached"}));
        expect(eq(loadError(probes.registry, withRequires("  - module: probe\n    version: \">=3\"\n  - module: nothere\n", rest)), std::string{"requires[0] module 'probe' \">=3\": attached versions 1.2.0, 2.0.0 are outside the range"}));
        expect(eq(gDetacherCreations, 0)) << "no block is created when an entry fails";
    };

    "an in-range version below the visible one is refused naming BlockRegistry::pin"_test = [] {
        ProbeRegistry     probes;
        const std::string yaml = withRequires("  - module: probe\n    version: \"<2\"\n");

        expect(eq(loadError(probes.registry, yaml), std::string{"requires[0] module 'probe' \"<2\": visible version 2.0.0 is outside the range, 1.2.0 is attached: pin it with BlockRegistry::pin(\"probe\", \"1.2.0\")"}));
        expect(!isPinnedVisible(probes.registry, "probe", "1.2.0")) << "loading pins nothing";
    };

    "an in-range version below the visible one loads once the host has pinned it"_test = [] {
        ProbeRegistry     probes;
        const std::string yaml = withRequires("  - module: probe\n    version: \"<2\"\n");

        expect(probes.registry.pin("probe", "1.2.0").has_value());
        const auto graph = loadGrc(yaml, probes.registry);
        expect(graph.has_value()) << [&graph] { return graph.has_value() ? std::string() : graph.error().message; } << fatal;
        expect(probeTypeNameOf(*graph).ends_with("ProbeV1")) << probeTypeNameOf(*graph);
        expect(isPinnedVisible(probes.registry, "probe", "1.2.0"));
    };

    "a uri of a requires entry is ignored by loadGrc: nothing is read or attached"_test = [] {
        ProbeRegistry     probes;
        const auto        modulesOf = [&probes] { return probes.registry.snapshot().modules() | std::views::transform([](const ModuleRecord& record) { return std::string(record.descriptor->moduleId) + " " + record.descriptor->version; }) | std::ranges::to<std::vector>(); };
        const auto        before    = modulesOf();
        const std::string yaml      = withRequires("  - module: probe\n    version: \">=1 <3\"\n    uri: \"/does/not/exist/libprobe.so\"\n");

        expect(eq(loadError(probes.registry, yaml), std::string{"loaded"}));
        expect(modulesOf() == before);
    };

    "parseRequires returns the entries in file order, with the reserved keys read and unknown keys refused"_test = [] {
        const auto entries = parseRequires("requires:\n  - module: alpha\n    version: \">=1 <2\"\n    uri: \"/lib/libalpha.so\"\n  - bundle: lab\n    sha256: abc\n    index: \"https://example.org\"\nblocks: []\n");
        expect(fatal(entries.has_value())) << [&entries] { return entries ? std::string() : entries.error().message; };
        expect(fatal(eq(entries->size(), 2UZ)));
        const Requirement& first  = (*entries)[0];
        const Requirement& second = (*entries)[1];
        expect(eq(first.position, 0UZ) and first.kind == RequirementKind::module and eq(first.id, std::string{"alpha"}));
        expect(eq(first.versionRange, std::string{">=1 <2"}) and eq(first.uri, std::string{"/lib/libalpha.so"}));
        expect(eq(second.position, 1UZ) and second.kind == RequirementKind::bundle and eq(second.id, std::string{"lab"}));
        expect(second.versionRange.empty() and second.uri.empty());

        expect(parseRequires("blocks: []\n")->empty());
        const auto refused = parseRequires("requires:\n  - module: alpha\n    platform: linux\n");
        expect(fatal(!refused.has_value()));
        expect(eq(refused.error().message, std::string{"requires[0]: key 'platform' is not supported by this build"}));
        const auto notAString = parseRequires("requires:\n  - module: alpha\n    uri: 7\n");
        expect(fatal(!notAString.has_value()));
        expect(eq(notAString.error().message, std::string{"requires[0]: 'uri' is not a string (quote it)"}));
    };

    "an empty module name is refused, also while blocks inserted without a module id are attached"_test = [] {
        ProbeRegistry probes;
        expect(probes.registry.insert<Alpha>().has_value());
        expect(eq(loadError(probes.registry, withRequires("  - module: \"\"\n")), std::string{"requires[0]: the module or bundle name is empty"}));
    };

    "format errors are refused with their position and key before any entry is matched"_test = [] {
        ProbeRegistry probes;
        const auto    refused = [&probes](std::string_view requiresYaml) { return loadError(probes.registry, withRequires(requiresYaml)); };

        expect(eq(loadError(probes.registry, "requires: probe\n"), std::string{"requires: not a list"}));
        expect(eq(refused("  - probe\n"), std::string{"requires[0]: not a map"}));
        expect(eq(refused("  - module: probe\n  - module: a\n    bundle: b\n"), std::string{"requires[1]: needs exactly one of 'module' or 'bundle'"}));
        expect(eq(refused("  - version: \">=1\"\n"), std::string{"requires[0]: needs exactly one of 'module' or 'bundle'"}));
        expect(eq(refused("  - module: probe\n    version: 4.1\n"), std::string{"requires[0]: 'version' is not a string (quote it)"}));
        expect(eq(refused("  - module: 7\n"), std::string{"requires[0]: 'module' is not a string (quote it)"}));
        expect(eq(refused("  - module: probe\n    sha256: 7\n"), std::string{"requires[0]: 'sha256' is not a string (quote it)"}));
        expect(eq(refused("  - module: probe\n    uri: 7\n"), std::string{"requires[0]: 'uri' is not a string (quote it)"}));
        expect(eq(refused("  - module: probe\n    platform: abc\n"), std::string{"requires[0]: key 'platform' is not supported by this build"}));
        expect(eq(refused("  - module: probe\n    version: \"^1.2\"\n"), std::string{"requires[0] module 'probe' \"^1.2\": malformed version comparator '^1.2'"}));
        expect(eq(refused("  - module: nothere\n  - module: probe\n    version: \"^1.2\"\n"), std::string{"requires[1] module 'probe' \"^1.2\": malformed version comparator '^1.2'"})) << "format errors come before the match of entry 0";
    };

    "a bundle entry is met by an attached record of that id"_test = [] {
        ProbeRegistry     probes;
        const std::string yaml = withRequires("  - bundle: peak-finder\n    version: \">=1 <2\"\n", "blocks: []\nconnections: []\n");
        expect(eq(loadError(probes.registry, yaml), std::string{"requires[0] bundle 'peak-finder' \">=1 <2\": not attached"}));
        expect(probes.registry.attach(BundleModule::kDescriptor, ModuleOrigin::yamlBundle).has_value());
        expect(eq(loadError(probes.registry, yaml), std::string{"loaded"}));
    };

    "saving writes one sorted requires entry per non-built-in module, also from a sub-graph"_test = [] {
        ProbeRegistry probes;
        expect(probes.registry.attach(AlphaModule::kDescriptor, ModuleOrigin::file).has_value());
        const auto graph = loadGrc(R"(
blocks:
  - id: gr::testing::NullSource<float32>
    parameters:
      name: src
  - id: SUBGRAPH
    parameters:
      name: group
    graph:
      blocks:
        - id: probe::Probe
          parameters:
            name: inner
      connections: []
  - id: probe::Probe
    parameters:
      name: probe
  - id: alpha::Alpha
    parameters:
      name: alpha
connections: []
)",
            probes.registry);
        expect(graph.has_value()) << [&graph] { return graph.has_value() ? std::string() : graph.error().message; } << fatal;

        const std::string saved = saveGrc(**graph, probes.registry);
        const auto        yaml  = pmt::yaml::deserialize(saved);
        expect(yaml.has_value()) << fatal;
        const auto entries = test::getValueOrFail<Tensor<Value>>(yaml->find_value("requires"));
        expect(eq(entries.size(), 2UZ)) << saved << fatal;
        const auto alpha = test::getValueOrFail<property_map>(entries[0]);
        const auto probe = test::getValueOrFail<property_map>(entries[1]);
        expect(eq(test::getValueOrFail<std::string>(alpha.find_value("module")), std::string{"alpha"}));
        expect(eq(test::getValueOrFail<std::string>(alpha.find_value("version")), std::string{">=0.3.1 <1"}));
        expect(eq(test::getValueOrFail<std::string>(probe.find_value("module")), std::string{"probe"}));
        expect(eq(test::getValueOrFail<std::string>(probe.find_value("version")), std::string{">=2.0.0 <3"}));
    };

    "saving writes the attach source as uri, a bundle as bundle:, and no entry for a built-in module"_test = [] {
        BlockRegistry registry;
        std::ignore = gr::blocklib::initGrTestingBlocks(registry);
        expect(registry.attach(ModuleRef(std::shared_ptr<void>{}, &ProbeModuleV1::kDescriptor), ModuleOrigin::file, "/plugins/libprobe.so").has_value());
        expect(registry.attach(ModuleRef(std::shared_ptr<void>{}, &BundleModule::kDescriptor), ModuleOrigin::yamlBundle, "https://example.org/gr4/peak-finder").has_value());
        const auto graph = loadGrc("blocks:\n  - id: gr::testing::NullSource<float32>\n    parameters:\n      name: src\n  - id: probe::Probe\n    parameters:\n      name: probe\n  - id: bundle::Alpha\n    parameters:\n      name: alpha\nconnections: []\n", registry);
        expect(graph.has_value()) << [&graph] { return graph.has_value() ? std::string() : graph.error().message; } << fatal;

        const std::string expected = "requires:\n  - bundle: peak-finder\n    version: \">=1.0.0 <2\"\n    uri: \"https://example.org/gr4/peak-finder\"\n  - module: probe\n    version: \">=1.2.0 <2\"\n    uri: \"/plugins/libprobe.so\"\n";
        const auto        saved    = parseRequires(saveGrc(**graph, registry));
        expect(fatal(saved.has_value()));
        expect(fatal(eq(saved->size(), 2UZ))) << "built-in gr-testing has no entry";
        const auto expectedEntries = parseRequires(expected + "blocks: []\n");
        expect(fatal(expectedEntries.has_value()));
        for (std::size_t i = 0UZ; i < 2UZ; ++i) {
            expect((*saved)[i].kind == (*expectedEntries)[i].kind and eq((*saved)[i].id, (*expectedEntries)[i].id) and eq((*saved)[i].versionRange, (*expectedEntries)[i].versionRange) and eq((*saved)[i].uri, (*expectedEntries)[i].uri)) << i;
        }
    };

    "a saved graph loads again on the same registry with the same blocks and connections"_test = [] {
        ProbeRegistry probes;
        const auto    graph = loadGrc(kProbeGraph, probes.registry);
        expect(graph.has_value()) << fatal;
        const std::string saved  = saveGrc(**graph, probes.registry);
        const auto        loaded = loadGrc(saved, probes.registry);
        expect(loaded.has_value()) << [&loaded] { return loaded.has_value() ? std::string() : loaded.error().message; } << fatal;
        expect(checkAndPrintMissingBlocks(std::string{kProbeGraph}, saved));
        expect(eq(collectBlocks(**graph), collectBlocks(**loaded)));
        expect(eq(collectEdges(**graph), collectEdges(**loaded)));
    };

    "a visible module that changes while the graph loads refuses the graph"_test = [] {
        ProbeRegistry probes;
        expect(probes.registry.attach(kDetacherDescriptor, ModuleOrigin::file).has_value());
        gWhileCreatingDetacher  = [&probes] { std::ignore = probes.registry.detach(ProbeModuleV2::kDescriptor); };
        const std::string error = loadError(probes.registry, withRequires("  - module: probe\n", "blocks:\n  - id: detacher::Detacher\n    parameters:\n      name: detacher\n"));
        gWhileCreatingDetacher  = nullptr;
        expect(eq(error, std::string{"modules were attached, detached or pinned while the graph was loaded"}));
    };

    "a visible module that changes and changes back while the graph loads refuses the graph"_test = [] {
        ProbeRegistry probes;
        expect(probes.registry.attach(kDetacherDescriptor, ModuleOrigin::file).has_value());
        gWhileCreatingDetacher = [&probes] {
            std::ignore = probes.registry.pin("probe", "1.2.0");
            std::ignore = probes.registry.pin("probe", "2.0.0");
        };
        const std::string error = loadError(probes.registry, withRequires("  - module: probe\n", "blocks:\n  - id: detacher::Detacher\n    parameters:\n      name: detacher\n"));
        gWhileCreatingDetacher  = nullptr;
        expect(eq(error, std::string{"modules were attached, detached or pinned while the graph was loaded"})) << "the visible version is 2.0.0 before and after: only the change count tells";
        expect(isPinnedVisible(probes.registry, "probe", "2.0.0"));
    };
};

namespace port_list_test {

struct Channels : Block<Channels> {
    using Description = Doc<"consumes its inputs, and sizes its outputs to `n_channels` itself">;

    std::vector<PortIn<float>>            in = std::vector<PortIn<float>>(2UZ);
    std::vector<PortOut<float, Optional>> out;
    gr::Size_t                            n_channels = 1U;

    GR_MAKE_REFLECTABLE(Channels, in, out, n_channels);

    std::expected<void, Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& /*newSettings*/) { return resizePorts(out, n_channels); }

    template<InputSpanLike TIn, OutputSpanLike TOut>
    work::Status processBulk(std::span<TIn>& ins, std::span<TOut>& /*outs*/) {
        std::ranges::for_each(ins, [](TIn& input) { std::ignore = input.consume(input.size()); });
        return work::Status::OK;
    }
};

const boost::ut::suite<"port lists in a flow-graph file"> portListTests = [] {
    "a saved graph keeps the size of a list an edge grew and of one its block sized past kMaxPorts"_test = [] {
        BlockRegistry registry;
        std::ignore = gr::blocklib::initGrTestingBlocks(registry);
        expect(registry.insert<Channels, "=port_list_test::Channels">().has_value());
        constexpr auto    kManyChannels = static_cast<gr::Size_t>(port::kMaxPorts + 8UZ);
        const std::string yaml          = std::format("blocks:\n  - id: gr::testing::NullSource<float32>\n    parameters:\n      name: src\n"
                                                               "  - id: port_list_test::Channels\n    parameters:\n      name: channels\n      n_channels: {}\n"
                                                               "connections:\n  - [src, 0, channels, [0, 3]]\n",
                     kManyChannels);
        const auto        sizesOf       = [](const gr::Graph& graph) {
            std::pair<std::size_t, std::size_t> sizes;
            gr::graph::forEachBlock<gr::block::Category::NormalBlock>(graph, [&sizes](const auto& block) {
                if (block->name() == "channels") {
                    sizes = {block->dynamicPortsSize(PortDirection::INPUT, 0UZ), block->dynamicPortsSize(PortDirection::OUTPUT, 0UZ)};
                }
            });
            return sizes;
        };

        auto written = loadGrc(yaml, registry);
        expect(written.has_value()) << fatal;
        expect((*written)->reconnectAllEdges());
        const auto [writtenInputs, writtenOutputs] = sizesOf(**written);
        expect(eq(writtenInputs, 4UZ)) << "the edge to in#3 grew the list";
        expect(eq(writtenOutputs, std::size_t{kManyChannels}));

        auto reloaded = loadGrc(saveGrc(**written, registry), registry);
        expect(reloaded.has_value()) << fatal;
        const auto [reloadedInputs, reloadedOutputs] = sizesOf(**reloaded);
        expect(eq(reloadedInputs, 4UZ)) << "both sizes are read back before the edges connect";
        expect(eq(reloadedOutputs, std::size_t{kManyChannels}));
        expect((*reloaded)->reconnectAllEdges());
        expect(eq(collectEdges(**written), collectEdges(**reloaded)));
    };
};

} // namespace port_list_test

} // namespace gr::qa_grc_test

int main() { return boost::ut::cfg<boost::ut::override>.run(); }
