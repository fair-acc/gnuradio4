#include <boost/ut.hpp>

#include <fstream>
#include <iterator>

#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>

#include <gnuradio-4.0/GrBasicBlocks.hpp>
#include <gnuradio-4.0/GrTestingBlocks.hpp>

#include "TestBlockRegistryContext.hpp"

#include "message_utils.hpp"

#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

using namespace std::chrono_literals;
using namespace std::string_literals;

namespace ut = boost::ut;

// For messages that change graph topology, see qa_SchedulerMessages.cpp instead

// We don't like new, but this will ensure the object is alive
// when ut starts running the tests. It runs the tests when
// its static objects get destroyed, which means other static
// objects might have been destroyed before that.
TestContext* context = new TestContext(paths{}, // plugin files
    gr::blocklib::initGrBasicBlocks,            //
    gr::blocklib::initGrTestingBlocks);

namespace probe {
enum class Mode { Fast, Precise };

struct FactsProbe : gr::Block<FactsProbe> {
    using Description = gr::Doc<"a block whose type facts are known by heart">;

    std::vector<gr::PortIn<float>>   in;
    gr::PortOut<float>               out;
    gr::PortOut<float, gr::Optional> monitor;

    gr::Annotated<float, "gain", gr::Unit<"dB">, gr::Limits<-10.f, 10.f>, gr::Visible, gr::Doc<"amplification">> gain = 0.f;
    Mode                                                                                                         mode = Mode::Fast;

    GR_MAKE_REFLECTABLE(FactsProbe, in, out, monitor, gain, mode);

    template<gr::InputSpanLike TInSpan>
    [[nodiscard]] gr::work::Status processBulk(const std::span<TInSpan>& /*ins*/, gr::OutputSpanLike auto& /*output*/, gr::OutputSpanLike auto& /*monitored*/) const {
        return gr::work::Status::OK;
    }
};

using FactsProbeModule = gr::testing::SingleBlockModule<FactsProbe, "=probe::FactsProbe", "facts-probe", "1.0.0">;
} // namespace probe

const boost::ut::suite<"Graph Formatter Tests"> graphFormatterTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace gr::test;

    "Edge formatter tests"_test = [] {
        Graph                  graph;
        [[maybe_unused]] auto& source = graph.emplaceBlock<NullSource<float>>();
        [[maybe_unused]] auto& sink   = graph.emplaceBlock<NullSink<float>>();
        Edge                   edge{graph.blocks()[0UZ], {1}, graph.blocks()[1UZ], {2}, 1024, 1, "test_edge"};

        "default"_test = [&edge] {
            std::string result = std::format("{:s}", edge);
            std::println("Edge formatter - default:   {}", result);

            expect(result.contains(" ⟶ (name: 'test_edge', size: 1024, weight:  1, state: WaitingToBeConnected) ⟶")) << result;
        };

        "short names"_test = [&edge] {
            std::string result = std::format("{:s}", edge);
            std::println("Edge formatter - short 's': {}", result);

            expect(result.contains(" ⟶ (name: 'test_edge', size: 1024, weight:  1, state: WaitingToBeConnected) ⟶")) << result;
        };

        "long names"_test = [&edge] {
            std::string result = std::format("{:l}", edge);
            std::println("Edge formatter - long  'l': {}", result);

            expect(result.contains(" ⟶ (name: 'test_edge', size: 1024, weight:  1, state: WaitingToBeConnected) ⟶")) << result;
        };
    };
};

const boost::ut::suite GraphMessageTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace gr::test;
    using enum gr::message::Command;

    expect(fatal(gt(std::ranges::distance(context->registry.snapshot().blocks()), 0))) << "didn't register any blocks";
    std::println("registered blocks:");
    for (const gr::module::InstanceEntry& entry : context->registry.snapshot().blocks()) {
        std::println("    block: {} ({})", entry.name, entry.typeName);
    }

    "BlockRegistry tests"_test = [] {
        // a graph's registry and inspection requests are answered by the scheduler that serves it, with the scheduler's block registry
        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        scheduler.attachBlockRegistry(context->registry);
        expect(scheduler.exchange(gr::Graph()).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        "Get available block types"_test = [&] {
            emit<Get>(toScheduler, {}, {.endpoint = graph::property::kRegistryBlockTypes, .serviceName = scheduler.graph().unique_name});
            scheduler.processScheduledMessages();

            expect(eq(getNReplyMessages(fromScheduler), 1UZ));
            const Message reply = consumeFirstReply(fromScheduler);
            expect(eq(gr::message::serviceName(reply), std::string(scheduler.graph().unique_name))) << "the reply comes from the graph it was addressed to";

            if (gr::message::data(reply).has_value()) {
                const gr::ValueMapView dataMap    = gr::message::data(reply).value();
                auto                   foundTypes = dataMap.find(gr::message::key::kTypes);
                if (foundTypes != dataMap.end()) {
                    const Value typesEntry = (*foundTypes).second; // bind to lvalue; ValueMap iter yields by value
                    if (typesEntry.holds<Tensor<Value>>()) {
                        std::vector<std::string> expectedBlockTypes;
                        for (const module::InstanceEntry& entry : context->registry.snapshot().blocks()) {
                            expectedBlockTypes.emplace_back(entry.name.empty() ? entry.typeName : entry.name);
                        }
                        std::ranges::sort(expectedBlockTypes);
                        expectedBlockTypes.erase(std::ranges::unique(expectedBlockTypes).begin(), expectedBlockTypes.end());
                        auto blockTypes = gr::test::getValueOrFail<std::vector<std::string>>(typesEntry);
                        std::ranges::sort(blockTypes);
                        expect(eq(expectedBlockTypes, blockTypes));
                    } else {
                        expect(false) << "`types` data type is not a Tensor<Value>";
                    }
                } else {
                    expect(false) << "`types` key not found";
                }
            } else {
                expect(false) << std::format("data has no value - error: {}", gr::message::data(reply).error());
            }
        };

        const auto textAt = [](const ValueMapView& map, std::string_view at) { return map.get_if<std::string_view>(at).value_or(std::string_view{}); };
        const auto flagAt = [](const ValueMapView& map, std::string_view at) -> std::optional<bool> {
            const bool* flag = map.get_if<bool>(at);
            return flag == nullptr ? std::nullopt : std::optional<bool>(*flag);
        };
        const auto mapAt  = [](const ValueMapView& map, std::string_view at) { return map.get_if<ValueMap>(at).value_or(ValueMap{}); };
        const auto itemAt = [](const Tensor<Value>& list, std::size_t index) { return list[index].get_if<ValueMap>().value_or(ValueMap{}); };

        "RegistryTypeFacts sends a type's description, ports and settings, as the type declares them"_test = [&] {
            expect(context->registry.attach(probe::FactsProbeModule::kDescriptor).has_value()) << fatal;
            emit<Get>(toScheduler, {{gr::message::key::kType, std::string("probe::FactsProbe")}}, {.endpoint = graph::property::kRegistryTypeFacts, .serviceName = scheduler.graph().unique_name});
            scheduler.processScheduledMessages();
            expect(eq(getNReplyMessages(fromScheduler), 1UZ)) << fatal;
            const Message                            reply = consumeFirstReply(fromScheduler);
            const std::expected<ValueMapView, Error> data  = gr::message::data(reply);
            expect(data.has_value()) << fatal;
            namespace key = gr::module::key;
            expect(eq(data->get_if(gr::message::key::kType).value_or(std::string_view{}), "probe::FactsProbe"sv));
            const ValueMap inputs  = mapAt(*data, "input_ports");
            const ValueMap outputs = mapAt(*data, "output_ports");
            expect(eq(inputs.size(), 1UZ) && eq(outputs.size(), 2UZ)) << "the message ports every block has are not the type's";
            const ValueMap in      = mapAt(inputs, "in");
            const ValueMap out     = mapAt(outputs, "out");
            const ValueMap monitor = mapAt(outputs, "monitor");
            expect(eq(textAt(in, key::kValueType), "float32"sv));
            const gr::Size_t* inSize = in.get_if<gr::Size_t>(key::kSize);
            expect(inSize != nullptr && eq(*inSize, 0U)) << "a port list sized at run time";
            expect(!out.contains(key::kSize)) << "a single port has no size";
            expect(flagAt(monitor, key::kOptional) == true && flagAt(monitor, key::kStream) == true);
            expect(flagAt(out, key::kOptional) == false);

            const property_map  payload(*data);
            const Tensor<Value> settings = payload.value_or<Tensor<Value>>(key::kSettings, Tensor<Value>{});
            expect(eq(settings.size(), 2UZ)) << fatal;
            const ValueMap gain = itemAt(settings, 0UZ);
            const ValueMap mode = itemAt(settings, 1UZ);
            expect(eq(textAt(gain, key::kName), "gain"sv));
            expect(eq(textAt(gain, key::kValueType), "float32"sv));
            expect(eq(textAt(gain, key::kUnit), "dB"sv));
            const double* gainMin = gain.get_if<double>(key::kMin);
            const double* gainMax = gain.get_if<double>(key::kMax);
            expect(gainMin != nullptr && gainMax != nullptr && eq(*gainMin, -10.) && eq(*gainMax, 10.));
            expect(flagAt(gain, key::kVisible) == true);
            expect(eq(textAt(mode, key::kValueType), "enum"sv));
            expect(eq(textAt(mode, key::kEnumType), "probe::Mode"sv));
            const Tensor<Value> modes = mode.value_or<Tensor<Value>>(key::kEnumValues, Tensor<Value>{});
            expect(eq(modes.size(), 2UZ)) << fatal;
            expect(eq(modes[0].value_or(std::string{}), "Fast"s) && eq(modes[1].value_or(std::string{}), "Precise"s));
            expect(!mode.contains(key::kMin) && !mode.contains(key::kUnit)) << "nothing stated, nothing sent";
            if constexpr (GR_ENABLE_BLOCK_DOCS) {
                expect(eq(textAt(*data, key::kDescription), "a block whose type facts are known by heart"sv));
                expect(eq(textAt(gain, key::kDocumentation), "amplification"sv));
            }
            const Tensor<Value> inherited = payload.value_or<Tensor<Value>>(key::kInheritedSettings, Tensor<Value>{});
            expect(std::ranges::any_of(inherited, [&](const Value& setting) { return textAt(setting.get_if<ValueMap>().value_or(ValueMap{}), key::kName) == "compute_domain"; })) << "the settings every block has";
        };

        "RegistryTypeFacts answers every registered block and scheduler type, and refuses an unknown or missing type"_test = [&] {
            const auto describe = [&](property_map request) { return graph::describeType(context->registry, gr::message::make(Get, {.endpoint = graph::property::kRegistryTypeFacts}, std::move(request))); };
            for (const property_map& types : {graph::blockTypes(context->registry), graph::schedulerTypes(context->registry)}) {
                const auto listed = types.find(gr::message::key::kTypes);
                expect(listed != types.end()) << fatal;
                for (const std::string& type : gr::test::getValueOrFail<std::vector<std::string>>((*listed).second)) {
                    const std::optional<Message> reply = describe({{gr::message::key::kType, type}});
                    expect(reply.has_value() && gr::message::data(*reply).has_value()) << type;
                }
            }
            const std::optional<Message> unknown = describe({{gr::message::key::kType, std::string("no::SuchBlock")}});
            expect(unknown.has_value() && !gr::message::data(*unknown).has_value());
            const std::optional<Message> missing = describe({});
            expect(missing.has_value() && !gr::message::data(*missing).has_value());
        };

        const std::string graphFile = [] {
            std::ifstream file(GR4_REPEAT_GRAPH, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(file), {});
        }();

        "a block's registered example graph reads back as the text of its file"_test = [&] {
            expect(!graphFile.empty()) << fatal;
            const BlockRegistry::Snapshot snapshot = context->registry.snapshot();
            for (const std::string_view type : {"gr::basic::Repeat<float32>"sv, "gr::basic::Repeat<float64>"sv}) {
                const module::InstanceEntry* entry = snapshot.entry(type, BlockRegistry::EntryKind::block);
                expect(entry != nullptr) << fatal;
                expect(eq(entry->facts->graphs.size(), 1UZ)) << fatal;
                const module::GraphFacts& graph = entry->facts->graphs.front();
                expect(graph.role == module::GraphRole::Example);
                expect(eq(graph.name, "Repeat"sv));
                const std::expected<std::string, gr::Error> yaml = module::graphYaml(graph);
                expect(yaml.has_value()) << fatal;
                expect(eq(*yaml, graphFile));
            }
        };

        "RegistryTypeFacts sends a block's graphs with their role, name and YAML, and none for a type without"_test = [&] {
            const auto describe = [&](std::string type) {
                const std::optional<Message> reply = graph::describeType(context->registry, gr::message::make(Get, {.endpoint = graph::property::kRegistryTypeFacts}, {{gr::message::key::kType, std::move(type)}}));
                return property_map(gr::message::data(reply.value()).value());
            };
            const Tensor<Value> graphs = describe("gr::basic::Repeat<float32>").value_or<Tensor<Value>>(gr::module::key::kGraphs, Tensor<Value>{});
            expect(eq(graphs.size(), 1UZ)) << fatal;
            const ValueMap graph = itemAt(graphs, 0UZ);
            expect(eq(textAt(graph, gr::module::key::kRole), "Example"sv));
            expect(eq(textAt(graph, gr::module::key::kName), "Repeat"sv));
            expect(eq(textAt(graph, gr::message::key::kYaml), std::string_view(graphFile)));
            expect(!describe("gr::testing::NullSink<float32>").contains(std::string(gr::module::key::kGraphs)));
        };

        "a block's example graph loads into a flow graph that runs to completion"_test = [&] {
            auto graph = gr::loadGrc(graphFile, context->registry);
            expect(graph.has_value()) << fatal;
            gr::scheduler::Simple<> runner;
            expect(runner.exchange(std::move(**graph)).has_value()) << fatal;
            expect(runner.runAndWait().has_value()) << fatal;
            const auto sink = std::ranges::find_if(runner.graph().blocks(), [](const auto& block) { return block->name() == "sink"; });
            expect(sink != runner.graph().blocks().end()) << fatal;
            expect(eq(static_cast<CountingSink<float>*>((*sink)->raw())->count.value, gr::Size_t{3U * 16U}));
        };

        std::ignore = scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = scheduler.changeStateTo(lifecycle::State::STOPPED);
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
