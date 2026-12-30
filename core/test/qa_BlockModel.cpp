#include <boost/ut.hpp>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockModel.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

#include <array>
#include <format>
#include <ranges>
#include <stdexcept>
#include <unordered_map>

#include "message_utils.hpp"

using namespace boost::ut;
using namespace std::string_literals;

template<typename T, typename E>
T expectValue(std::expected<T, E> result, std::source_location loc = std::source_location::current()) {
    expect(result.has_value()) << std::format("expected value at {}:{}", loc.file_name(), loc.line());
    return result.has_value() ? result.value() : T{};
}

namespace gr::test {

struct SimpleBlock : Block<SimpleBlock, Resampling<2, 1, false>, Stride<4>> {
    using Description = Doc<R""(@brief synchronous single in/out, const resampling ratio, runtime stride)"">;

    PortIn<int>  in{};
    PortOut<int> out{};

    GR_MAKE_REFLECTABLE(SimpleBlock, in, out);

    work::Status processBulk(InputSpanLike auto& inputSpan, OutputSpanLike auto& outputSpan) const {
        if (const auto n = std::min(inputSpan.size(), outputSpan.size()); n > 0UZ) {
            std::copy_n(inputSpan.begin(), n, outputSpan.begin());
            outputSpan.publish(n);
        }
        return work::Status::DONE;
    }
};
static_assert(BlockLike<SimpleBlock>);

struct VectorPortBlock : Block<VectorPortBlock> {
    using Description = Doc<R""(@brief Dynamic port collections to test NamedPortCollection branches)"">;

    std::vector<PortIn<float, Async>>  vin  = std::vector<PortIn<float, Async>>(3UZ);
    std::vector<PortOut<float, Async>> vout = std::vector<PortOut<float, Async>>(3UZ);

    GR_MAKE_REFLECTABLE(VectorPortBlock, vin, vout);

    template<InputSpanLike TIn, OutputSpanLike TOut>
    work::Status processBulk(std::span<TIn>& inputs, std::span<TOut>& outputs) const {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto n = std::min(inputs[i].size(), outputs[i].size());
            std::copy_n(inputs[i].begin(), n, outputs[i].begin());
            std::ignore = inputs[i].consume(n);
            outputs[i].publish(n);
        }
        return work::Status::DONE;
    }
};
static_assert(BlockLike<VectorPortBlock>);

struct PortListBlock : Block<PortListBlock> {
    using Description = Doc<"consumes a list of inputs; refuses exactly three of them, and sizes its outputs to `n_channels` itself, when that is not 0">;

    std::vector<PortIn<float>>  in = std::vector<PortIn<float>>(2UZ);
    std::vector<PortOut<float>> out;
    float                       gain       = 1.f;
    Size_t                      n_channels = 0U;

    GR_MAKE_REFLECTABLE(PortListBlock, in, out, gain, n_channels);

    std::expected<void, Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& newSettings) {
        if (in.size() == 3UZ) {
            return std::unexpected(Error("three inputs are refused"));
        }
        const bool outputsDerived = newSettings.contains("n_channels") || (newSettings.contains("out") && n_channels != 0U);
        return outputsDerived ? resizePorts(out, n_channels) : std::expected<void, Error>{};
    }

    template<InputSpanLike TIn, OutputSpanLike TOut>
    work::Status processBulk(std::span<TIn>& inputs, std::span<TOut>& outputs) {
        std::ranges::for_each(inputs, [](auto& input) { std::ignore = input.consume(input.size()); });
        std::ranges::for_each(outputs, [](auto& output) { output.publish(0UZ); });
        return work::Status::OK;
    }
};
static_assert(BlockLike<PortListBlock>);

struct DrawableBlock : Block<DrawableBlock, Drawable<UICategory::Toolbar, "console">> {
    using Description = Doc<R""(@brief Drawable block to exercise draw()/uiCategory()/blockCategory())"">;

    PortOut<float> out{};

    GR_MAKE_REFLECTABLE(DrawableBlock, out);

    work::Status draw(const property_map& config = {}, std::source_location location = std::source_location::current()) const noexcept {
        std::println("DrawableBlock draw({}) called at {}", config, location);
        return work::Status::OK;
    }
    float processOne() const { return 1.f; }
};
static_assert(BlockLike<DrawableBlock>);

#if __cpp_exceptions
struct ThrowingBlock : Block<ThrowingBlock, Drawable<UICategory::Toolbar, "console">> {
    using Description = Doc<R""(@brief throws from its own init(), work(), draw() and message handler)"">;

    PortOut<float> out{};

    GR_MAKE_REFLECTABLE(ThrowingBlock, out);

    void         init(std::shared_ptr<gr::Sequence> /*progress*/, std::string_view /*ioThreadPool*/) { throw std::runtime_error("init failed"); }
    work::Result work(std::size_t /*requestedWork*/ = std::numeric_limits<std::size_t>::max(), device::DeviceContext& /*computeBackend*/ = device::hostBackend()) { throw std::runtime_error("work failed"); }
    work::Status draw(const property_map& /*config*/ = {}) { throw std::runtime_error("draw failed"); }
    void         processMessages(MsgPortInBuiltin& /*port*/, std::span<const Message> /*messages*/) { throw std::runtime_error("handler failed"); }
};
#endif

template<typename T, std::size_t nInSync, std::size_t nInAsync, std::size_t nMsgIn, std::size_t nOutSync, std::size_t nOutAsync, std::size_t nMsgOut>
requires(std::is_arithmetic_v<T>)
struct GenericBlock : gr::Block<GenericBlock<T, nInSync, nInAsync, nMsgIn, nOutSync, nOutAsync, nMsgOut>> {
    std::array<gr::PortIn<T>, nInSync>               in1{};
    std::array<gr::PortIn<T, gr::Async>, nInAsync>   in2{};
    std::array<gr::PortOut<T>, nOutSync>             out1{};
    std::array<gr::PortOut<T, gr::Async>, nOutAsync> out2{};

    std::array<gr::MsgPortIn, nMsgIn>   msgIns{};
    std::array<gr::MsgPortOut, nMsgOut> msgOuts{};

    GR_MAKE_REFLECTABLE(GenericBlock, in1, in2, out1, out2, msgIns, msgOuts);

    gr::work::Status processBulk(auto /*ins1*/, auto /*ins2*/, auto /*outs1*/, auto /*outs2*/) { return gr::work::Status::OK; }
};

} // namespace gr::test

const suite<"BlockModel API"> _1 = [] { // NOSONAR (N.B. lambda size)
    using namespace gr;
    using namespace gr::testing;
    using gr::test::SimpleBlock;
    using gr::test::VectorPortBlock;
    using gr::test::DrawableBlock;

    "dynamic ports: init, name/index/PortDefinition lookups, indices & sizes, protected helper"_test = [] { // NOSONAR (N.B. lambda size)
        std::shared_ptr<Sequence>     _progress = std::make_shared<Sequence>();
        BlockWrapper<VectorPortBlock> dynBlock;

        auto rawBlockRef = static_cast<VectorPortBlock*>(dynBlock.raw());
        rawBlockRef->init(_progress);

        std::vector<BlockWrapper<VectorPortBlock>::DynamicPortOrCollection>& inputCollections  = dynBlock.dynamicInputPorts();  // also implicitly initialises dynamic input ports
        std::vector<BlockWrapper<VectorPortBlock>::DynamicPortOrCollection>& outputCollections = dynBlock.dynamicOutputPorts(); // also implicitly initialises dynamic input ports

        expect(eq(inputCollections.size(), 1UZ));
        expect(eq(outputCollections.size(), 1UZ));

        expect(eq(dynBlock.dynamicInputPortsSize(), 1UZ));
        expect(eq(dynBlock.dynamicOutputPortsSize(), 1UZ));
        expect(eq(dynBlock.dynamicInputPortsSize(0), rawBlockRef->vin.size()));
        expect(eq(dynBlock.dynamicOutputPortsSize(0), rawBlockRef->vout.size()));

        auto inputPort1Result = dynBlock.dynamicInputPort("vin#1");
        expect(inputPort1Result.has_value()) << "vin#1 lookup";
        expect(eq(inputPort1Result.value()->metaInfo.name, "vin"s)); // user would probably expect 'vin#1'

        auto outputPort2Result = dynBlock.dynamicOutputPort(0, 2);
        expect(outputPort2Result.has_value()) << "output port by index";
        expect(eq(outputPort2Result.value()->metaInfo.name, "vout"s)); // user would probably expect 'vout#2'

        PortDefinition outputDefIdx{0UZ, 0UZ};
        PortDefinition outputDefStr{"vout#0"};
        auto           outByIdxResult = dynBlock.dynamicOutputPort(outputDefIdx);
        auto           outByStrResult = dynBlock.dynamicOutputPort(outputDefStr);
        expect(outByIdxResult.has_value() && eq(outByIdxResult.value()->metaInfo.name, "vout"s)); // user would probably expect 'vout#0'
        expect(outByStrResult.has_value() && eq(outByStrResult.value()->metaInfo.name, "vout"s)); // user would probably expect 'vout#0'

        auto outIndexResult = dynBlock.dynamicOutputPortIndex("vout");
        expect(outIndexResult.has_value() && eq(outIndexResult.value(), 0UZ));

        auto inIndexResult = dynBlock.dynamicInputPortIndex("vin");
        expect(inIndexResult.has_value() && eq(inIndexResult.value(), 0UZ));

        expect(eq(BlockModel::portName(outputCollections[0]), "vout"s)) << "portName utility";

        // error paths
        expect(!dynBlock.dynamicInputPort("does_not_exist").has_value()) << "invalid named port";
        expect(!dynBlock.dynamicInputPort(1UZ, 0UZ).has_value()) << "invalid input port index";
        expect(!dynBlock.dynamicOutputPort(1UZ, 0UZ).has_value()) << "invalid output port index";
        expect(!dynBlock.dynamicInputPort(0UZ, 99UZ).has_value()) << "invalid input port sub-index";
        expect(!dynBlock.dynamicOutputPort(0UZ, 99UZ).has_value()) << "invalid output port sub-index";
        expect(!dynBlock.dynamicInputPort(42UZ).has_value()) << "invalid input port sub-index";
        expect(!dynBlock.dynamicOutputPort(42UZ).has_value()) << "invalid output port sub-index";
    };

    "ratios/stride, masks, async flags"_test = [] {
        BlockWrapper<SimpleBlock> dynBlock;
        expect(!dynBlock.dynamicInputPorts().empty());  // also implicitly initialises dynamic input ports
        expect(!dynBlock.dynamicOutputPorts().empty()); // also implicitly initialises dynamic input ports

        expect(eq(dynBlock.resamplingRatio().num(), 2));
        expect(eq(dynBlock.resamplingRatio().den(), 1));
        expect(eq(dynBlock.stride(), 4UZ));

        auto inputMasks  = dynBlock.blockInputTypes();
        auto outputMasks = dynBlock.blockOutputTypes();
        expect(eq(inputMasks.size(), 1UZ));
        expect(eq(outputMasks.size(), 1UZ));

        expect(!dynBlock.hasAsyncInputPorts());
        expect(!dynBlock.hasAsyncOutputPorts());
    };

    "settings/uiConstraints getters & setters"_test = [] {
        BlockWrapper<SimpleBlock> dynBlock;

        expect(dynBlock.uiConstraints().empty());
        dynBlock.uiConstraints()["x-position"] = 3.0f;
        dynBlock.uiConstraints()["y-position"] = 4.0f;
        expect(eq(gr::test::getValueOrFail<float>(dynBlock.uiConstraints().find_value("x-position").value()), 3.0f));
        expect(eq(gr::test::getValueOrFail<float>(dynBlock.uiConstraints().find_value("y-position").value()), 4.0f));

        const property_map setReturn = dynBlock.settings().set({{"output_chunk_size", Size_t(5)}, {"input_chunk_size", Size_t(3)}});
        expect(setReturn.empty()) << std::format("set return not empty: {}", setReturn);
        expect(dynBlock.settings().activateContext() != std::nullopt);
        expect(eq(dynBlock.resamplingRatio().num(), 2));
        expect(eq(dynBlock.resamplingRatio().den(), 1));
    };

    "state machine, name/type/uniqueName, categories, uiCategory, draw(), processScheduledMessages()"_test = [] { // NOSONAR (N.B. lambda size)
        BlockWrapper<DrawableBlock> dynBlock;

        expect(dynBlock.blockCategory() == block::Category::NormalBlock);
        expect(dynBlock.uiCategory() == UICategory::Toolbar);
        expect(!dynBlock.isBlocking());

        auto initialName = dynBlock.name();
        expect(!initialName.empty());

        dynBlock.setName("new_runtime_name");
        expect(eq(dynBlock.name(), "new_runtime_name"sv));
        expect(!dynBlock.uniqueName().empty());
        expect(!dynBlock.typeName().empty());

        using enum gr::lifecycle::State;
        expect(dynBlock.state() == IDLE);
        expect(dynBlock.changeStateTo(INITIALISED).has_value());
        expect(dynBlock.state() == INITIALISED);
        expect(dynBlock.changeStateTo(RUNNING).has_value());
        expect(dynBlock.state() == RUNNING);

        expect(dynBlock.draw() == work::Status::OK) << "draw() reachable";

        // processScheduledMessages() no-op but callable
        dynBlock.processScheduledMessages();

        expect(dynBlock.changeStateTo(REQUESTED_STOP).has_value());
        expect(dynBlock.changeStateTo(STOPPED).has_value());
        expect(dynBlock.state() == STOPPED);
    };

#if __cpp_exceptions
    "a block's own work(), draw() or message handler that throws ends in one error message at the BlockModel boundary, not in std::terminate"_test = [] {
        BlockWrapper<gr::test::ThrowingBlock> wrapper;
        MsgPortOut                            toBlock;
        MsgPortIn                             fromBlock;
        expect(fatal(toBlock.connect(wrapper.blockRef().msgIn).has_value()));
        expect(fatal(wrapper.blockRef().msgOut.connect(fromBlock).has_value()));

        expect(wrapper.work(1UZ, device::hostBackend()).status == work::Status::ERROR);
        expect(wrapper.draw() == work::Status::ERROR);
        gr::emit<message::Command::Set>(toBlock, property_map{}, {.endpoint = "any"});
        wrapper.processScheduledMessages();
        wrapper.processScheduledMessages();

        const std::vector<Message> errors = consumeAllReplyMessages(fromBlock);
        expect(eq(errors.size(), 3UZ)) << "the message the handler threw on is consumed, not handled again" << fatal;
        for (const auto& [error, endpoint, reason] : std::views::zip(errors, std::array{"work()"sv, "draw()"sv, "processMessages()"sv}, std::array{"work failed"sv, "draw failed"sv, "handler failed"sv})) {
            expect(eq(gr::message::endpoint(error), std::string_view(endpoint)));
            expect(!gr::message::data(error).has_value() && gr::message::data(error).error().message.contains(reason)) << endpoint;
        }
    };

    "a block's own init() that throws leaves the block in ERROR, not in std::terminate"_test = [] {
        BlockWrapper<gr::test::ThrowingBlock> wrapper;
        wrapper.init(std::make_shared<Sequence>(), gr::thread_pool::kDefaultIoPoolId);
        expect(wrapper.state() == lifecycle::State::ERROR);
    };
#endif

    "work(), availableSamples()/requirements(), primeInputPort() with downstream verify"_test = [] { // NOSONAR (N.B. lambda size)
        Graph            processingGraph;
        constexpr Size_t kNumSamples = 128;

        auto& sourceBlock    = processingGraph.emplaceBlock<TagSource<int>>({{"n_samples_max", kNumSamples}, {"mark_tag", false}});
        auto& middleBlock    = processingGraph.emplaceBlock<SimpleBlock>();
        auto& sinkBlock      = processingGraph.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>({{"log_samples", false}});
        auto  middleBlockPtr = graph::findBlock(processingGraph, middleBlock).value();
        auto  sinkBlockPtr   = graph::findBlock(processingGraph, sinkBlock).value();

        expect(processingGraph.connect<"out", "in">(sourceBlock, middleBlock).has_value());
        expect(processingGraph.connect<"out", "in">(middleBlock, sinkBlock).has_value());
        expect(!processingGraph.blocks().empty());

        // Prime data into middle block input before any scheduler run
        constexpr static std::size_t kPrimeCount           = 16UZ;
        "test primeInputPort() with unconnected port"_test = [&middleBlockPtr] {
            std::expected<std::size_t, Error> primeResult = middleBlockPtr->primeInputPort(0, kPrimeCount);
            expect(!primeResult.has_value()) << [&primeResult] { return std::format("primeInputPort() did not fail returned: {}", primeResult.value()); };
        };

        "test primeInputPort() with unconnected port"_test = [&processingGraph, &middleBlockPtr] {
            processingGraph.connectPendingEdges(); // needed
            std::expected<std::size_t, Error> primeResult = middleBlockPtr->primeInputPort(0, kPrimeCount);
            expect(primeResult.has_value()) << [&primeResult] { return std::format("primeInputPort() failed: {}", primeResult.error()); };
            expect(eq(primeResult.value(), kPrimeCount));

            auto middleAvailAfterPrime = middleBlockPtr->availableInputSamples(true);
            expect(eq(middleAvailAfterPrime[0UZ], kPrimeCount));
        };

        auto sinkAvailBeforeWork = sinkBlockPtr->availableInputSamples(true);
        expect(eq(sinkAvailBeforeWork[0UZ], 0UZ)) << "downstream block (sink) should see zero samples (no processing done)";
    };

    "input/output meta infos"_test = [] {
        BlockWrapper<SimpleBlock> simpleWrapper;
        // meta infos are cached by port caches; reset=true forces reading
        auto inputInfos  = simpleWrapper.inputMetaInfos(true);
        auto outputInfos = simpleWrapper.outputMetaInfos(true);
        expect(eq(inputInfos.size(), 1UZ));
        expect(eq(outputInfos.size(), 1UZ));
    };

    "blocks()/edges() traversal on nested graphs"_test = [] {
        auto wrappedRootGraph = std::make_shared<BlockWrapper<Graph>>();
        auto rootGraph        = static_cast<Graph*>(wrappedRootGraph->raw());

        auto& sourceBlock = rootGraph->emplaceBlock<NullSource<float>>();
        auto& nestedGraph = rootGraph->emplaceBlock<Graph>();
        auto& sinkBlock   = nestedGraph.emplaceBlock<NullSink<float>>();

        "find blocks in flattened graph"_test = [rootGraph, &sourceBlock, &sinkBlock] {
            Graph flatGraph = graph::flatten(*rootGraph);
            auto  src       = graph::findBlock(flatGraph, sourceBlock);
            auto  dst       = graph::findBlock(flatGraph, sinkBlock);
            expect(src.has_value()) << [&src] { return std::format("sourceBlock not found in flattened graph: {}", src.error()); };
            expect(dst.has_value()) << [&dst] { return std::format("sinkBlock not found in flattened graph: {}", dst.error()); };
        };

        // FIXME: discuss how to connect from/to blocks in different (sub-)graphs
        skip / "connect source (in root graph) with sink (in nested graph)"_test = [&rootGraph, &sourceBlock, &sinkBlock, &wrappedRootGraph] {
            expect(rootGraph->connect<"out", "in">(sourceBlock, sinkBlock).has_value());
            rootGraph->connectPendingEdges();
            expect(!wrappedRootGraph->blocks().empty());
            expect(eq(wrappedRootGraph->edges().size(), 1UZ));
        };

        "two disjoint chains + isolate"_test = [] {
            gr::Graph graph;

            // sub-graph#1
            auto& s1 = graph.emplaceBlock<gr::testing::NullSource<float>>();
            auto& m1 = graph.emplaceBlock<gr::testing::NullSink<float>>();
            expect(graph.connect<"out", "in">(s1, m1).has_value());
            // sub-graph#2
            auto& s2 = graph.emplaceBlock<gr::testing::NullSource<float>>();
            auto& m2 = graph.emplaceBlock<gr::testing::NullSink<float>>();
            expect(graph.connect<"out", "in">(s2, m2).has_value());
            // sub-graph#3 -- only one block, no connections
            std::ignore = graph.emplaceBlock<gr::testing::NullSource<float>>();

            std::vector<gr::Graph> subgraphs = gr::graph::weaklyConnectedComponents(graph);

            using std::views::transform;
            using std::ranges::to;
            const auto sizes = subgraphs | transform([](const auto& sg) { return sg.blocks().size(); }) | to<std::vector<std::size_t>>();

            expect(eq(sizes.size(), 3UZ));
            expect(std::ranges::is_sorted(sizes, std::greater{}));
            expect(eq(sizes, std::vector{2UZ, 2UZ, 1UZ}));

            const auto esz = subgraphs | transform([](const auto& sg) { return sg.edges().size(); }) | to<std::vector<std::size_t>>();
            expect(eq(esz, std::vector{1UZ, 1UZ, 0UZ}));
        };
    };

    "raw() pointer exposes underlying block object"_test = [] {
        BlockWrapper<SimpleBlock> simpleWrapper;
        auto*                     underlying = static_cast<SimpleBlock*>(simpleWrapper.raw());
        expect(underlying != nullptr);
        expect(eq(&underlying->in, &static_cast<SimpleBlock*>(simpleWrapper.raw())->in));
    };

    "PortDefinition hashing & equality in unordered_map"_test = [] {
        PortDefinition defIndexA{1UZ, 2UZ};
        PortDefinition defIndexB{1UZ, 2UZ};
        PortDefinition defStringA{"foo"};
        PortDefinition defStringB{"foo"};

        expect(defIndexA == defIndexB);
        expect(defStringA == defStringB);

        std::unordered_map<PortDefinition, int> portMap;
        portMap[defIndexA]  = 10;
        portMap[defStringA] = 20;

        expect(eq(portMap[defIndexB], 10));
        expect(eq(portMap[defStringB], 20));
    };

    "Edge hash/equality/containers"_test = [] {
        gr::Graph  graph;
        const auto n    = graph.blocks().size();
        std::ignore     = graph.emplaceBlock<gr::testing::NullSource<float>>();
        std::ignore     = graph.emplaceBlock<gr::testing::NullSink<float>>();
        const auto& src = graph.blocks()[n + 0];
        const auto& dst = graph.blocks()[n + 1];

        gr::Edge e1{src, gr::PortDefinition{"out"}, dst, gr::PortDefinition{"in"}, 0UZ, 0, "a"};
        gr::Edge e2{src, gr::PortDefinition{"out"}, dst, gr::PortDefinition{"in"}, 64UZ, 7, "b"}; // equal key
        gr::Edge e3{src, gr::PortDefinition{"out"}, dst, gr::PortDefinition{"in2"}, 0UZ, 0, "c"}; // different key

        expect(e1 == e2);
        expect(e1 != e3);

        expect(eq(std::hash<gr::Edge>{}(e1), std::hash<gr::Edge>{}(e2)));
        expect(not eq(std::hash<gr::Edge>{}(e1), std::numeric_limits<std::size_t>::max()));
        expect(not eq(std::hash<gr::Edge>{}(e1), 0UZ));
        expect(not eq(std::hash<gr::Edge>{}(e3), 0UZ));
        expect(not eq(std::hash<gr::Edge>{}(e3), std::numeric_limits<std::size_t>::max()));

        std::unordered_map<gr::Edge, int> m{{e1, 42}};
        expect(eq(m[e2], 42));

        std::unordered_set<gr::Edge> s{e1, e2, e3};
        expect(eq(s.size(), 2UZ));
    };
};

const suite<"PortIndexTests"> _2 = [] {
    using namespace gr::test;

    "port index resolution - single ports"_test = []<typename T>(T) {
        constexpr static std::size_t nPortsBefore = T();

        gr::Graph graph;
        auto&     block      = graph.emplaceBlock<GenericBlock<float, nPortsBefore, 1, 0, 1, 0, 0>>({{"name", "single"}});
        auto      blockModel = gr::graph::findBlock(graph, block.unique_name).value();

        "input ports"_test = [&blockModel] {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{1UZ})), nPortsBefore + 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in2#0"})), nPortsBefore + 0UZ));
        };

        "output ports"_test = [&blockModel] {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{0UZ})), 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{"out1#0"})), 0UZ));
        };
    } | std::tuple<std::integral_constant<std::size_t, 0UZ>, std::integral_constant<std::size_t, 1UZ>, std::integral_constant<std::size_t, 2UZ>>{};

    "port index resolution - multiple sync ports"_test = []<typename T>(T) {
        constexpr static std::size_t nPortsBefore = T();

        gr::Graph graph;
        auto&     block      = graph.emplaceBlock<GenericBlock<float, 3, 0, 0, nPortsBefore, 2, 0>>({{"name", "multi_sync"}});
        auto      blockModel = gr::graph::findBlock(graph, block.unique_name).value();

        "input ports"_test = [&blockModel] {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{0UZ, 0UZ})), 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{0UZ, 1UZ})), 1UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{0UZ, 2UZ})), 2UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in1#0"})), 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in1#1"})), 1UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in1#2"})), 2UZ));
        };

        "output ports"_test = [&blockModel] {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{1UZ, 0UZ})), nPortsBefore + 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{1UZ, 1UZ})), nPortsBefore + 1UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{"out2#0"})), nPortsBefore + 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{"out2#1"})), nPortsBefore + 1UZ));
        };
    } | std::tuple<std::integral_constant<std::size_t, 0UZ>, std::integral_constant<std::size_t, 1UZ>, std::integral_constant<std::size_t, 2UZ>>{};
    ;

    "port index resolution - mixed sync and async"_test = [] {
        gr::Graph graph;
        auto&     block      = graph.emplaceBlock<GenericBlock<float, 2, 3, 0, 1, 2, 0>>({{"name", "mixed"}});
        auto      blockModel = gr::graph::findBlock(graph, block.unique_name).value();

        "input ports: 2 sync (in1), then 3 async (in2)"_test = [&blockModel] {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{0UZ, 0UZ})), 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{0UZ, 1UZ})), 1UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{1UZ, 0UZ})), 2UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{1UZ, 1UZ})), 3UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{1UZ, 2UZ})), 4UZ));
        };

        "string-based"_test = [&blockModel] {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in1#0"})), 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in1#1"})), 1UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in2#0"})), 2UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in2#1"})), 3UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"in2#2"})), 4UZ));
        };

        "output ports: 1 sync (out1), then 2 async (out2)"_test = [&blockModel] {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{0UZ, 0UZ})), 0UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{1UZ, 0UZ})), 1UZ));
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{1UZ, 1UZ})), 2UZ));
        };

        expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{"out1#0"})), 0UZ));
        expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{"out2#0"})), 1UZ));
        expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{"out2#1"})), 2UZ));
    };

    "flattening invariant"_test = [] {
        gr::Graph g;
        auto&     b  = g.emplaceBlock<GenericBlock<float, 2, 3, 0, 1, 2, 0>>({{"name", "inv"}}); // in: 2 then 3
        auto      bm = gr::graph::findBlock(g, b.unique_name).value();

        // expected ordinals: in1#0=0, in1#1=1, in2#0=2, in2#1=3, in2#2=4
        for (std::size_t k = 0; k < 2; ++k) {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {0UZ, k})), k));
        }
        for (std::size_t k = 0; k < 3; ++k) {
            expect(eq(expectValue(gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {1UZ, k})), 2UZ + k));
        }
    };

    "port index resolution - edge cases"_test = [] {
        "invalid PortDefinitions"_test = [] {
            gr::Graph graph;
            auto&     block      = graph.emplaceBlock<GenericBlock<float, 1, 1, 1, 1, 1, 1>>({{"name", "edge_cases"}});
            auto      blockModel = gr::graph::findBlock(graph, block.unique_name).value();

            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{"nonexistent"}).has_value()) << "nonexistent input port";
            expect(!gr::absolutePortIndex<gr::PortDirection::OUTPUT>(blockModel, gr::PortDefinition{"invalid_port"}).has_value()) << "nonexistent output port";
            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(blockModel, gr::PortDefinition{99UZ}).has_value()) << "toplevel index OOB";
        };

        "scalar hash OOB"_test = [] {
            gr::Graph g;
            auto&     b  = g.emplaceBlock<GenericBlock<float, 1, 0, 0, 1, 0, 0>>({{"name", "single"}});
            auto      bm = gr::graph::findBlock(g, b.unique_name).value();
            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {"in1#1"}).has_value());
            expect(!gr::absolutePortIndex<gr::PortDirection::OUTPUT>(bm, {"out1#2"}).has_value());
        };

        "collection missing subindex"_test = [] {
            gr::Graph g;
            auto&     b  = g.emplaceBlock<GenericBlock<float, 0, 3, 0, 0, 2, 0>>({{"name", "coll"}}); // in2 size 3, out2 size 2
            auto      bm = gr::graph::findBlock(g, b.unique_name).value();
            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {"in2"}).has_value());
            expect(!gr::absolutePortIndex<gr::PortDirection::OUTPUT>(bm, {"out2"}).has_value());
        };

        "indexbased subindex OOB"_test = [] {
            gr::Graph g;
            auto&     b  = g.emplaceBlock<GenericBlock<float, 0, 2, 0, 0, 1, 0>>({{"name", "oob"}}); // in2 size 2, out2 size 1
            auto      bm = gr::graph::findBlock(g, b.unique_name).value();
            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {1UZ, 2UZ}).has_value());  // in2#2 OOB
            expect(!gr::absolutePortIndex<gr::PortDirection::OUTPUT>(bm, {1UZ, 1UZ}).has_value()); // out2#1 OOB
        };

        "indexbased toplevel OOB"_test = [] {
            gr::Graph g;
            auto&     b  = g.emplaceBlock<GenericBlock<float, 1, 0, 0, 1, 0, 0>>({{"name", "oob2"}});
            auto      bm = gr::graph::findBlock(g, b.unique_name).value();
            expect(!gr::absolutePortIndex<gr::PortDirection::OUTPUT>(bm, {42UZ}).has_value());
        };

        "invalid hash tail rejects"_test = [] {
            gr::Graph g;
            auto&     b  = g.emplaceBlock<GenericBlock<float, 0, 3, 0, 0, 0, 0>>({{"name", "coll"}});
            auto      bm = gr::graph::findBlock(g, b.unique_name).value();
            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {"in2#-1"}).has_value());
            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {"in2#abc"}).has_value());
            expect(!gr::absolutePortIndex<gr::PortDirection::INPUT>(bm, {"in2#1 "}).has_value());
        };
    };
};

const suite<"port lists"> _portLists = [] {
    using namespace gr;
    using gr::test::PortListBlock;
    using testing::NullSource;

    const auto sizeOf = [](const std::shared_ptr<BlockModel>& block, std::string_view list) { return block->settings().get(std::string(list)).value_or(Value{}).value_or(gr::Size_t{0U}); };

    "an edge to a port past the end of a list grows the list, named or indexed"_test = [&sizeOf] {
        Graph      graph;
        auto&      sink      = graph.emplaceBlock<PortListBlock>();
        const auto sinkModel = graph::findBlock(graph, sink).value();
        const auto named     = graph::findBlock(graph, graph.emplaceBlock<NullSource<float>>()).value();
        const auto indexed   = graph::findBlock(graph, graph.emplaceBlock<NullSource<float>>()).value();
        expect(graph.connect(named, "out", sinkModel, "in#3").has_value());
        expect(graph.connect(indexed, PortDefinition(0UZ), sinkModel, PortDefinition(0UZ, 5UZ)).has_value());
        expect(eq(sink.in.size(), 2UZ)) << "an edge is only recorded until it connects";

        expect(fatal(graph.connectPendingEdges()));
        expect(eq(sink.in.size(), 6UZ));
        expect(sink.in[3].isConnected() && sink.in[5].isConnected());
        expect(eq(sinkModel->dynamicInputPortsSize(0UZ), 6UZ)) << "the block model's port table follows the list";
        expect(eq(sizeOf(sinkModel, "in"), gr::Size_t{6U})) << "and so does the setting";
        expect(!sinkModel->settings().defaultParameters().contains("in")) << "a port list is no default";
    };

    "looking up a port past the end of a list leaves the list as it was"_test = [] {
        Graph      graph;
        auto&      sink      = graph.emplaceBlock<PortListBlock>();
        const auto sinkModel = graph::findBlock(graph, sink).value();
        expect(!sinkModel->dynamicInputPort(PortDefinition("in#7")).has_value());
        expect(!sinkModel->dynamicInputPort(PortDefinition(0UZ, 7UZ)).has_value());
        expect(eq(sink.in.size(), 2UZ));
    };

    "an edge that does not connect, or a size settingsChanged refuses, leaves the list as it was"_test = [] {
        Graph      graph;
        auto&      sink     = graph.emplaceBlock<PortListBlock>();
        auto&      floats   = graph.emplaceBlock<NullSource<float>>();
        auto&      integers = graph.emplaceBlock<NullSource<int>>();
        const auto mismatch = graph.emplaceEdge(integers.unique_name, "out", sink.unique_name, "in#4", undefined_size, 0, "mismatch");
        expect(!mismatch.has_value());
        expect(eq(sink.in.size(), 2UZ)) << "a type mismatch takes back the grown ports";

        const auto refused = graph.emplaceEdge(floats.unique_name, "out", sink.unique_name, "in#2", undefined_size, 0, "refused");
        expect(fatal(!refused.has_value()));
        expect(refused.error().message.contains("refused")) << refused.error().message;
        expect(eq(sink.in.size(), 2UZ)) << "settingsChanged refused three inputs";

        expect(!graph.emplaceEdge(floats.unique_name, "out", sink.unique_name, std::format("in#{}", port::kMaxPorts), undefined_size, 0, "beyond").has_value()) << "a connection asks for at most kMaxPorts ports";
        expect(eq(sink.in.size(), 2UZ));
    };

    "a port list is set like a setting, but not per context, as a default or by a tag"_test = [&sizeOf] {
        Graph      graph;
        auto&      block = graph.emplaceBlock<PortListBlock>();
        const auto model = graph::findBlock(graph, block).value();
        expect(block.settings().setStaged({{"in", gr::Size_t{4U}}}).empty());
        expect(block.settings().applyStagedParameters().refusedParameters.empty());
        expect(eq(block.in.size(), 4UZ));
        expect(eq(sizeOf(model, "in"), gr::Size_t{4U}));

        expect(block.settings().set({{"in", gr::Size_t{5U}}}, SettingsCtx{.context = "alt"}).contains("in")) << "a port list does not vary by context";
        block.settings().autoUpdate(property_map{{"in", gr::Size_t{6U}}});
        expect(!block.settings().stagedParameters().contains("in")) << "nor does a tag size it";

        constexpr auto kBeyondCap = static_cast<gr::Size_t>(port::kMaxPorts + 8UZ);
        expect(block.settings().setStaged({{"in", kBeyondCap}}).empty());
        expect(block.settings().applyStagedParameters().refusedParameters.contains("in")) << "a client asks for at most kMaxPorts ports, and is told so";
        expect(eq(block.in.size(), port::kMaxPorts));

        expect(block.settings().setStaged({{"n_channels", kBeyondCap}, {"out", kBeyondCap}}).empty());
        expect(block.settings().applyStagedParameters().refusedParameters.empty()) << "a size the block sets itself, as a saved graph has it, loads silently";
        expect(eq(block.out.size(), std::size_t{kBeyondCap}));
        expect(block.settings().setStaged({{"out", kBeyondCap}}).empty());
        expect(block.settings().applyStagedParameters().refusedParameters.empty()) << "and so does writing back the size it reads";
        expect(eq(block.out.size(), std::size_t{kBeyondCap}));

        const std::expected<void, Error> putBack = block.settings().resizePortList("out", 2UZ);
        expect(fatal(!putBack.has_value())) << "the block sizes its outputs itself";
        expect(putBack.error().message.contains("keeps")) << putBack.error().message;
        expect(eq(block.out.size(), std::size_t{kBeyondCap}));

        expect(block.settings().setStaged({{"in", gr::Size_t{3U}}}).empty());
        expect(block.settings().applyStagedParameters().refusedParameters.contains("in"));
        expect(eq(block.in.size(), port::kMaxPorts)) << "settingsChanged refused three inputs: the list returns to its size";
    };

    "growing a list applies only that size, and a running block keeps its lists"_test = [] {
        Graph graph;
        auto& block = graph.emplaceBlock<PortListBlock>();
        expect(block.settings().setStaged({{"gain", 2.f}}).empty());
        expect(block.settings().resizePortList("in", 5UZ).has_value());
        expect(eq(block.in.size(), 5UZ));
        expect(eq(block.gain, 1.f));
        expect(block.settings().stagedParameters().contains("gain")) << "an unrelated staged setting stays staged";

        expect(block.changeStateTo(lifecycle::State::RUNNING).has_value());
        expect(block.settings().setStaged({{"in", gr::Size_t{5U}}}).empty());
        expect(block.settings().applyStagedParameters().refusedParameters.empty()) << "writing back the size it has is no change";
        expect(block.settings().setStaged({{"in", gr::Size_t{6U}}}).empty());
        expect(block.settings().applyStagedParameters().refusedParameters.contains("in"));
        expect(eq(block.in.size(), 5UZ));
    };

    "a port exported from a list through two sub-graph levels follows the list when it moves"_test = [] {
        auto       outer     = std::make_shared<GraphWrapper<Graph>>();
        auto       middle    = std::make_shared<GraphWrapper<Graph>>();
        auto&      block     = middle->graph()->emplaceBlock<PortListBlock>();
        const auto blockName = std::string(block.unique_name.value());
        expect(fatal(middle->exportPort(true, blockName, PortDirection::INPUT, "in#1", "list_in").has_value()));
        const auto middleName = std::string(outer->graph()->addBlock(middle)->uniqueName());
        expect(fatal(outer->exportPort(true, middleName, PortDirection::INPUT, "list_in", "outer_in").has_value()));

        const PortIn<float>* const before = block.in.data();
        expect(fatal(block.settings().resizePortList("in", block.in.capacity() + 2UZ).has_value())) << "past the capacity, and not the three inputs the block refuses";
        expect(fatal(block.in.data() != before));

        const auto exported = outer->dynamicInputPort(PortDefinition("outer_in"));
        const auto inner    = graph::findBlock(*middle->graph(), block).value()->dynamicInputPort(PortDefinition("in#1"));
        expect(fatal(exported.has_value() && inner.has_value()));
        expect(*exported.value() == *inner.value()) << "the outer export refers to the moved port";
    };

    "an export whose port a shrinking list dropped is withdrawn"_test = [] {
        auto       group     = std::make_shared<GraphWrapper<Graph>>();
        auto&      block     = group->graph()->emplaceBlock<PortListBlock>({{"in", gr::Size_t{4U}}});
        const auto blockName = std::string(block.unique_name.value());
        expect(fatal(group->exportPort(true, blockName, PortDirection::INPUT, "in#3", "last_in").has_value()));
        expect(fatal(block.settings().resizePortList("in", 2UZ).has_value())) << "in#3 is exported, not connected";
        expect(!group->dynamicInputPort(PortDefinition("last_in")).has_value());
        expect(group->graph()->_exportedPorts.empty());
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
