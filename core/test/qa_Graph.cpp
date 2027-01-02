#include <boost/ut.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include "CollectionTestBlocks.hpp"
#include <iostream>
#include <memory_resource>
#include <print>
#include <thread>

#include <optional>

template<typename T, std::size_t nPorts>
requires(std::is_arithmetic_v<T>)
struct MultiPortTestSource : public gr::Block<MultiPortTestSource<T, nPorts>> {
    std::vector<gr::PortOut<T>> out{nPorts};

    gr::Size_t             n_samples_max{1024}; // if 0 -> infinite samples
    gr::Tensor<gr::Size_t> active_indices = {gr::data_from, {0}};

    gr::Size_t _processBulkCount{0UZ};
    gr::Size_t _nSamplesProduced{0UZ};

    GR_MAKE_REFLECTABLE(MultiPortTestSource, out, n_samples_max, active_indices);

    template<gr::OutputSpanLike TOutSpan>
    gr::work::Status processBulk(std::span<TOutSpan>& outs) {
        if (active_indices.empty()) {
            std::println(std::cerr, "MultiPortTestSource::processBulk active_indices is empty");
        }

        std::size_t nSamples = 0UZ;
        for (std::size_t i = 0; i < outs.size(); i++) {
            if (std::ranges::find(active_indices, i) != active_indices.end()) {
                nSamples = outs[i].size(); // output size is the same for all ports
                outs[i].publish(nSamples);
            } else {
                outs[i].publish(0UZ);
            }
        }
        _processBulkCount++;
        _nSamplesProduced += static_cast<gr::Size_t>(nSamples);
        return _nSamplesProduced >= n_samples_max ? gr::work::Status::DONE : gr::work::Status::OK;
    }
};

struct EventEmitter : gr::Block<EventEmitter> {
    gr::EventPortOut out;

    GR_MAKE_REFLECTABLE(EventEmitter, out);

    gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        outSpan.publish(0UZ);
        return gr::work::Status::OK;
    }
};

struct EventCollector : gr::Block<EventCollector> {
    gr::EventPortIn in;

    GR_MAKE_REFLECTABLE(EventCollector, in);

    gr::work::Status processBulk(gr::InputSpanLike auto&) { return gr::work::Status::OK; }
};

struct OnlyLocal : gr::Block<OnlyLocal> {
    gr::PortIn<float> in;

    GR_MAKE_REFLECTABLE(OnlyLocal, in);

    gr::work::Status processBulk(gr::InputSpanLike auto&) { return gr::work::Status::OK; }
};

struct GraphListingProbe : gr::Block<GraphListingProbe> {
    gr::PortIn<float> in;
    float             gain = 1.f;

    GR_MAKE_REFLECTABLE(GraphListingProbe, in, gain);

    static inline const gr::Graph* _graph               = nullptr;
    static inline std::size_t      _nListedOnFirstApply = 0UZ;

    void settingsChanged(const gr::property_map&, const gr::property_map&) { _nListedOnFirstApply = _graph->blocks().size(); }

    void processOne(float) const noexcept {}
};

const boost::ut::suite<"New connection API tests"> connection_api_tests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    // a stream input owns exactly one reader, so a second edge would silently orphan the first
    "a second edge into one stream input takes it from the first"_test = [] {
        Graph graph;
        auto& src1 = graph.emplaceBlock<NullSource<float>>();
        auto& src2 = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src1, sink).has_value());
        expect(graph.connectPendingEdges());
        expect(eq(src1.out.buffer().streamBuffer.n_readers(), 1UZ));

        expect(graph.connect<"out", "in">(src2, sink).has_value()) << "the edge is only staged here";
        expect(graph.connectPendingEdges());
        expect(eq(src2.out.buffer().streamBuffer.n_readers(), 1UZ)) << "the later source now feeds the input";
        expect(eq(src1.out.buffer().streamBuffer.n_readers(), 0UZ)) << "the displaced source keeps no reader";
        expect(eq(graph.edges().size(), 1UZ)) << "the displaced edge is removed rather than left dangling";
    };

    "a bus wires the same however its edges are ordered"_test = [] {
        constexpr std::array<std::array<int, 3>, 6> kEdgeOrders{{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};

        for (const auto& order : kEdgeOrders) {
            Graph graph;
            auto& a = graph.emplaceBlock<EventEmitter>();
            auto& b = graph.emplaceBlock<EventEmitter>();
            auto& x = graph.emplaceBlock<EventCollector>();
            auto& y = graph.emplaceBlock<EventCollector>();

            for (int which : order) {
                switch (which) {
                case 0: expect(graph.connect<"out", "in">(a, x).has_value()); break;
                case 1: expect(graph.connect<"out", "in">(a, y).has_value()); break;
                default: expect(graph.connect<"out", "in">(b, y).has_value()); break;
                }
            }
            expect(graph.connectPendingEdges()) << std::format("every edge must connect, order {}", order);

            expect(eq(x.in.buffer().streamBuffer.n_writers(), 2UZ)) << std::format("both producers share the bus, order {}", order);
            expect(eq(x.in.bufferIdentity(), y.in.bufferIdentity())) << std::format("both consumers read one bus, order {}", order);
            expect(eq(graph.edges().size(), 3UZ)) << std::format("a bus input accumulates sources, order {}", order);
        }
    };

    "an edge that joins two live event buses merges them"_test = [] {
        Graph graph;
        auto& a = graph.emplaceBlock<EventEmitter>();
        auto& b = graph.emplaceBlock<EventEmitter>();
        auto& x = graph.emplaceBlock<EventCollector>();
        auto& y = graph.emplaceBlock<EventCollector>();

        expect(graph.connect<"out", "in">(a, x).has_value());
        expect(graph.connect<"out", "in">(b, y).has_value());
        expect(graph.connectPendingEdges());
        expect(neq(x.in.bufferIdentity(), y.in.bufferIdentity())) << "two separate buses to begin with";

        expect(graph.emplaceEdge(a.unique_name, "out", y.unique_name, "in", undefined_size, 0, "joining edge").has_value());

        expect(eq(x.in.bufferIdentity(), y.in.bufferIdentity())) << "the two buses must have become one";
        expect(eq(x.in.buffer().streamBuffer.n_writers(), 2UZ)) << "both producers now write to the surviving bus";
        expect(eq(x.in.buffer().streamBuffer.n_readers(), 2UZ)) << "both consumers now read the surviving bus";
    };

    "two event sources fan into one event sink"_test = [] {
        Graph graph;
        auto& src1 = graph.emplaceBlock<EventEmitter>();
        auto& src2 = graph.emplaceBlock<EventEmitter>();
        auto& sink = graph.emplaceBlock<EventCollector>();

        expect(graph.connect<"out", "in">(src1, sink).has_value());
        expect(graph.connect<"out", "in">(src2, sink).has_value());
        expect(graph.connectPendingEdges());

        expect(eq(sink.in.buffer().streamBuffer.n_writers(), 2UZ)) << "both edges must share the destination's ring";
        expect(src1.out.isConnected() && src2.out.isConnected() && sink.in.isConnected());
    };

    "Graph connection buffer size test - default"_test = [] {
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink).has_value());
        graph.connectPendingEdges();

        expect(eq(src.out.bufferSize(), graph::defaultMinBufferSize(true)));
        expect(eq(sink.in.bufferSize(), graph::defaultMinBufferSize(true)));
    };
};

const boost::ut::suite<"GraphTests"> _1 = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "Graph connection buffer size test - default"_test = [] {
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = undefined_size}).has_value());
        graph.connectPendingEdges();

        expect(eq(src.out.bufferSize(), graph::defaultMinBufferSize(true)));
        expect(eq(sink.in.bufferSize(), graph::defaultMinBufferSize(true)));
    };

    "Graph connection buffer size test - set, one"_test = [] {
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 8000UZ}).has_value());
        graph.connectPendingEdges();

        expect(ge(src.out.bufferSize(), 8000UZ));
        expect(ge(sink.in.bufferSize(), 8000UZ));
    };

    "Graph connection buffer size test - set, many"_test = [] {
        Graph graph;
        auto& src   = graph.emplaceBlock<NullSource<float>>();
        auto& sink1 = graph.emplaceBlock<NullSink<float>>();
        auto& sink2 = graph.emplaceBlock<NullSink<float>>();
        auto& sink3 = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink1, {.minBufferSize = 2000UZ}).has_value());
        expect(graph.connect<"out", "in">(src, sink2, {.minBufferSize = 10000UZ}).has_value());
        expect(graph.connect<"out", "in">(src, sink3, {.minBufferSize = 8000UZ}).has_value());

        graph.connectPendingEdges();

        // contract: min buffer is at least as larges 'minBufferSize' connection requirement
        const std::size_t maxBuffer = std::max<std::size_t>(2000UZ, std::max<std::size_t>(10000UZ, 8000UZ));
        expect(ge(src.out.bufferSize(), maxBuffer));
        expect(ge(sink1.in.bufferSize(), maxBuffer));
        expect(ge(sink2.in.bufferSize(), maxBuffer));
        expect(ge(sink3.in.bufferSize(), maxBuffer));
    };

    "Graph connection buffer size test - Multi output ports"_test = [] {
        Graph graph;

        const std::size_t  customBufferSize = 8192UZ;
        const std::size_t  nIterations      = 10;
        gr::Size_t         nMaxSamples      = static_cast<gr::Size_t>(nIterations * customBufferSize);
        Tensor<gr::Size_t> activeIndices    = {gr::data_from, {0}};
        auto&              src              = graph.emplaceBlock<MultiPortTestSource<float, 3>>({{"n_samples_max", nMaxSamples}, {"active_indices", activeIndices}});
        auto&              sink1            = graph.emplaceBlock<NullSink<float>>({{"disconnect_on_done", false}}); // keeps the edge's ring to be measured once it is done

        // only the first port is connected
        expect(graph.connect(src, "out#0", sink1, "in", {.minBufferSize = customBufferSize}).has_value());

        scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded> sched;
        if (auto ret = sched.exchange(std::move(graph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        expect(eq(src.out[0].bufferSize(), customBufferSize));
        expect(eq(sink1.in.bufferSize(), customBufferSize));
        expect(eq(src._nSamplesProduced, nMaxSamples));
        expect(eq(src._processBulkCount, 20UZ)); // it is 20 and not 10 because the not connected buffers are also included in calculation of ports limit

        expect(eq(src.out[1].bufferSize(), 4096UZ)); // port default buffer size
        expect(eq(src.out[2].bufferSize(), 4096UZ)); // port default buffer size
    };

    "a sub-graph refuses to replace a block whose port it exports"_test = [] {
        auto inner = std::make_shared<GraphWrapper<Graph>>();
        auto name  = std::string(inner->graph()->emplaceBlock<testing::Copy<float>>().unique_name.value());
        expect(fatal(inner->exportPort(true, name, PortDirection::INPUT, "in", "inExp").has_value()));

        const BlockRegistry registry;
        const auto          refused = inner->graph()->replaceBlock(name, "gr::testing::Copy<float32>", {}, registry);
        expect(fatal(!refused.has_value()));
        expect(refused.error().message.contains(name) && refused.error().message.contains("inExp")) << refused.error().message;
        expect(eq(inner->graph()->blocks().size(), 1UZ));

        expect(inner->exportPort(false, name, PortDirection::INPUT, "in", {}).has_value());
        expect(inner->graph()->removeBlockByName(name).has_value());
    };

    "an edge into a group keeps its port when the group exports another port or drops a neighbouring one"_test = [] {
        for (const bool dropsNeighbour : {false, true}) {
            Graph graph;
            std::ignore                              = graph.emplaceBlock<NullSource<float>>();
            const std::shared_ptr<BlockModel> source = graph.blocks().back();
            auto                              group  = std::make_shared<GraphWrapper<Graph>>();
            const std::string                 other  = std::string(group->graph()->emplaceBlock<testing::Copy<float>>().unique_name.value());
            const std::string                 linked = std::string(group->graph()->emplaceBlock<testing::Copy<float>>().unique_name.value());
            if (dropsNeighbour) {
                expect(fatal(group->exportPort(true, other, PortDirection::INPUT, "in", "other_in").has_value()));
            }
            expect(fatal(group->exportPort(true, linked, PortDirection::INPUT, "in", "linked_in").has_value()));
            const std::shared_ptr<BlockModel> groupModel = graph.addBlock(group);
            expect(fatal(graph.connect(source, "out", groupModel, "linked_in").has_value()));
            expect(fatal(graph.connectPendingEdges()));

            expect(fatal(group->exportPort(!dropsNeighbour, other, PortDirection::INPUT, "in", "other_in").has_value()));
            const auto removed = graph.removeEdgeBySourceAndDestinationPorts(source->uniqueName(), "out", groupModel->uniqueName(), "linked_in");
            expect(removed.has_value()) << std::format("{} the other port: {}", dropsNeighbour ? "after dropping" : "after exporting", removed ? std::string{} : removed.error().message);
        }
    };

    "removing a block ends and forgets its edge into a group whose port index went out of range"_test = [] {
        Graph graph;
        std::ignore                              = graph.emplaceBlock<NullSource<float>>();
        const std::shared_ptr<BlockModel> source = graph.blocks().back();
        auto                              group  = std::make_shared<GraphWrapper<Graph>>();
        const std::string                 other  = std::string(group->graph()->emplaceBlock<testing::Copy<float>>().unique_name.value());
        const std::string                 linked = std::string(group->graph()->emplaceBlock<testing::Copy<float>>().unique_name.value());
        expect(fatal(group->exportPort(true, other, PortDirection::INPUT, "in", "other_in").has_value()));
        expect(fatal(group->exportPort(true, linked, PortDirection::INPUT, "in", "linked_in").has_value()));
        const std::shared_ptr<BlockModel> groupModel = graph.addBlock(group);
        expect(fatal(graph.connect(source, PortDefinition{0UZ}, groupModel, PortDefinition{1UZ}).has_value()));
        expect(fatal(graph.connectPendingEdges()));
        expect(fatal(group->exportPort(false, other, PortDirection::INPUT, "in", "other_in").has_value()));

        expect(graph.removeBlockByName(source->uniqueName()).has_value());
        expect(graph.edges().empty());
    };

    "a graph lists a block only once its settings are applied"_test = [] {
        constexpr std::size_t kNotApplied = 42UZ;
        const property_map    settings{{"gain", 2.f}};
        const auto            nListedWhenAdded = [](auto&& add) {
            Graph graph;
            GraphListingProbe::_graph               = &graph;
            GraphListingProbe::_nListedOnFirstApply = kNotApplied;
            add(graph);
            expect(eq(graph.blocks().size(), 1UZ));
            return GraphListingProbe::_nListedOnFirstApply;
        };

        expect(eq(nListedWhenAdded([&settings](Graph& graph) { graph.emplaceBlock<GraphListingProbe>(settings); }), 0UZ)) << "emplaceBlock";
        expect(eq(nListedWhenAdded([&settings](Graph& graph) { graph.addBlock(std::make_shared<BlockWrapper<GraphListingProbe>>(settings)); }), 0UZ)) << "addBlock";
    };

    "copied blocks are the live ones, and a copy keeps a block that the graph removed"_test = [] {
        Graph      graph;
        auto&      source     = graph.emplaceBlock<NullSource<float>>();
        const auto copied     = graph.copyBlocks();
        const auto uniqueName = std::string(source.unique_name.value());
        expect(graph.removeBlockByName(uniqueName).has_value());

        expect(graph.copyBlocks().empty());
        expect(eq(copied.size(), 1UZ)) << fatal;
        expect(copied.front()->raw() == &source);
        expect(eq(copied.front()->uniqueName(), std::string_view(uniqueName)));
    };

    "a thread that copies the blocks while they are edited always finds each block or the group that holds it"_test = [] {
        using namespace std::chrono_literals;
        constexpr std::size_t kCopies = 2'000UZ;
        gr::BlockRegistry     registry;
        expect(registry.insert<gr::Graph>().has_value());
        expect(registry.insert<NullSink<float>>().has_value());
        Graph graph;
        graph.emplaceBlock<NullSource<float>>();
        graph.emplaceBlock<NullSink<float>>();
        const std::shared_ptr<BlockModel> untouched = graph.blocks()[0];

        std::atomic<std::size_t> nCopies{0UZ};
        std::atomic<std::size_t> nIncomplete{0UZ};
        std::jthread             reader([&](std::stop_token stop) {
            while (!stop.stop_requested()) {
                const std::vector<std::shared_ptr<BlockModel>> blocks = graph.copyBlocks();
                nIncomplete += blocks.size() != 2UZ || !std::ranges::contains(blocks, untouched) ? 1UZ : 0UZ;
                ++nCopies;
            }
        });

        bool       edited   = true;
        const auto deadline = std::chrono::steady_clock::now() + 20s;
        while (edited && nCopies < kCopies && std::chrono::steady_clock::now() < deadline) {
            const std::array sink{graph.blocks()[1]};
            const auto       group = graph.groupBlocks(sink, "", registry);
            edited                 = group.has_value() && graph.ungroupBlocks(*group).has_value() && graph.replaceBlock(graph.blocks()[1]->uniqueName(), gr::meta::type_name<NullSink<float>>(), {}, registry).has_value();
        }
        reader.request_stop();
        reader.join();

        expect(edited) << "every edit succeeds";
        expect(ge(nCopies.load(), kCopies)) << "the reader ran while the graph was edited";
        expect(eq(nIncomplete.load(), 0UZ));
    };

    "a block type only a local registry holds is created with that registry and unknown without it"_test = [] {
        gr::BlockRegistry local;
        expect(fatal(local.insert<OnlyLocal, "=qa_graph::OnlyLocal">().has_value()));
        gr::Graph graph;

        expect(!graph.emplaceBlock("qa_graph::OnlyLocal", {}).has_value()) << "the global registry does not hold it";
        const auto created = graph.emplaceBlock("qa_graph::OnlyLocal", {}, local);
        expect(fatal(created.has_value())) << [&] { return created ? std::string() : created.error().message; };
        expect(eq(graph.blocks().size(), 1UZ));
    };
};

struct TrackingResource : std::pmr::memory_resource {
    std::pmr::memory_resource* _upstream;
    std::atomic<std::size_t>   _allocCount{0};

    explicit TrackingResource(std::pmr::memory_resource* upstream = std::pmr::get_default_resource()) : _upstream(upstream) {}

    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        ++_allocCount;
        return _upstream->allocate(bytes, alignment);
    }

    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override { _upstream->deallocate(p, bytes, alignment); }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

const boost::ut::suite<"EdgeParameters PMR forwarding"> _pmr = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "Graph connection forwards data PMR resource"_test = [] {
        TrackingResource dataTracker;
        Graph            graph;
        auto&            src  = graph.emplaceBlock<NullSource<float>>();
        auto&            sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ, .dataResource = &dataTracker}).has_value());
        graph.connectPendingEdges();

        expect(gt(dataTracker._allocCount.load(), 0UZ)) << "data PMR resource should have been used for stream buffer";
    };

    "Graph connection forwards tag PMR resource"_test = [] {
        TrackingResource tagTracker;
        Graph            graph;
        auto&            src  = graph.emplaceBlock<NullSource<float>>();
        auto&            sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ, .tagResource = &tagTracker}).has_value());
        graph.connectPendingEdges();

        expect(gt(tagTracker._allocCount.load(), 0UZ)) << "tag PMR resource should have been used for tag buffer";
    };

    "Graph connection forwards both PMR resources"_test = [] {
        TrackingResource dataTracker;
        TrackingResource tagTracker;
        Graph            graph;
        auto&            src  = graph.emplaceBlock<NullSource<float>>();
        auto&            sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ, .dataResource = &dataTracker, .tagResource = &tagTracker}).has_value());
        graph.connectPendingEdges();

        expect(gt(dataTracker._allocCount.load(), 0UZ)) << "data PMR resource should have been used";
        expect(gt(tagTracker._allocCount.load(), 0UZ)) << "tag PMR resource should have been used";
    };

    "Graph connection with default PMR resources still works"_test = [] {
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ}).has_value());
        graph.connectPendingEdges();

        expect(ge(src.out.bufferSize(), 4096UZ));
    };
};

const boost::ut::suite<"GraphExtensionsTests"> _2 = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "findBlock by name"_test = [] {
        Graph                               graph;
        [[maybe_unused]] NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&                    snk = graph.emplaceBlock<NullSink<float>>();

        std::expected<std::shared_ptr<BlockModel>, Error> findSinkBlock = graph::findBlock(graph, snk.unique_name);
        expect(findSinkBlock.has_value());
        expect(eq(findSinkBlock.value()->uniqueName(), snk.unique_name));

        expect(!graph::findBlock(graph, "bogus").has_value());
    };

    "findBlock by BlockLike&"_test = [] {
        Graph                                             graph;
        NullSource<float>&                                block  = graph.emplaceBlock<NullSource<float>>();
        std::expected<std::shared_ptr<BlockModel>, Error> result = graph::findBlock(graph, block);
        expect(result.has_value());
        expect(eq(result.value()->uniqueName(), block.unique_name));

        NullSource<float> other;
        expect(!graph::findBlock(graph, other).has_value());
    };

    "findBlock by shared_ptr<BlockModel>"_test = [] {
        Graph                                             graph;
        NullSource<float>&                                block    = graph.emplaceBlock<NullSource<float>>();
        std::shared_ptr<BlockModel>                       blockPtr = graph::findBlock(graph, block).value();
        std::expected<std::shared_ptr<BlockModel>, Error> result   = graph::findBlock(graph, blockPtr);
        expect(result.has_value());
        expect(eq(result.value()->uniqueName(), block.unique_name));

        std::shared_ptr<BlockModel> bogus = std::make_shared<BlockWrapper<NullSource<float>>>();
        expect(!graph::findBlock(graph, bogus).has_value());
    };

    "blockIndex by name"_test = [] {
        Graph              graph;
        NullSource<float>& block1 = graph.emplaceBlock<NullSource<float>>();
        NullSource<float>& block2 = graph.emplaceBlock<NullSource<float>>();
        expect(eq(graph::blockIndex(graph, block1.unique_name).value(), 0UZ));
        expect(eq(graph::blockIndex(graph, block2.unique_name).value(), 1UZ));
        expect(!graph::blockIndex(graph, "unknownBlock").has_value());
    };

    "blockIndex by shared_ptr<BlockModel>"_test = [] {
        Graph                       graph;
        NullSource<float>&          block1    = graph.emplaceBlock<NullSource<float>>();
        NullSource<float>&          block2    = graph.emplaceBlock<NullSource<float>>();
        std::shared_ptr<BlockModel> blockPtr1 = graph::findBlock(graph, block1).value();
        std::shared_ptr<BlockModel> blockPtr2 = graph::findBlock(graph, block2).value();
        expect(eq(graph::blockIndex(graph, blockPtr1).value(), 0UZ));
        expect(eq(graph::blockIndex(graph, blockPtr2).value(), 1UZ));

        std::shared_ptr<BlockModel> bogus = std::make_shared<BlockWrapper<NullSource<float>>>();
        expect(!graph::blockIndex(graph, bogus).has_value());
    };

    "containsEdge returns true after connection"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, snk).has_value());

        expect(graph.containsEdge(graph.edges().front()));
        graph.connectPendingEdges();
        expect(graph.containsEdge(graph.edges().front()));
    };

    "addEdge and removeEdge work correctly"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, snk).has_value());
        graph.connectPendingEdges();

        const auto edge = graph.edges().front();
        expect(graph.containsEdge(edge));
        expect(graph.removeEdge(edge));
        expect(!graph.containsEdge(edge));
    };

    "emplaceEdge then removeEdgesBySourcePort erases the edge"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();

        const auto emplaced = graph.emplaceEdge(src.unique_name.value(), "out", snk.unique_name.value(), "in", undefined_size, 0, "unnamed edge");
        expect(emplaced.has_value()) << [&] { return emplaced ? std::string{} : emplaced.error().message; } << fatal;
        expect(eq(graph.edges().size(), 1UZ));

        const auto removed = graph.removeEdgesBySourcePort(src.unique_name.value(), "out");
        expect(removed.has_value()) << [&] { return removed ? std::string{} : removed.error().message; } << fatal;
        expect(eq(graph.edges().size(), 0UZ)) << "removed edge must not remain in the graph's edge list";
    };

    "using removeEdgesByDestinationPort() on a single edge"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();

        const auto emplaced = graph.emplaceEdge(src.unique_name.value(), "out", snk.unique_name.value(), "in", undefined_size, 0, "unnamed edge");
        expect(emplaced.has_value()) << [&emplaced] { return emplaced ? std::string{} : emplaced.error().message; } << fatal;
        expect(eq(graph.edges().size(), 1UZ));

        const auto removed = graph.removeEdgesByDestinationPort(snk.unique_name.value(), "in");
        expect(removed.has_value()) << [&removed] { return removed ? std::string{} : removed.error().message; } << fatal;
        expect(eq(graph.edges().size(), 0UZ)) << "all edges should be removed";
        expect(!snk.in.isConnected()) << "the sink block input port should be aware that it's no longer connected to anything";
        expect(eq(src.out.nReaders(), 0UZ)) << "the source block output port should be aware that it's no longer connected to anything";
    };

    "using removeEdgesByDestinationPort() on an edge connected to a multiproducing source port"_test = [] {
        Graph              graph;
        NullSource<float>& src     = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   removed = graph.emplaceBlock<NullSink<float>>();
        NullSink<float>&   sibling = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, removed).has_value());
        expect(graph.connect<"out", "in">(src, sibling).has_value());
        expect(graph.connectPendingEdges()) << fatal;
        expect(eq(src.out.nReaders(), 2UZ));

        const auto result = graph.removeEdgesByDestinationPort(removed.unique_name.value(), "in");
        expect(result.has_value()) << [&result] { return result ? std::string{} : result.error().message; } << fatal;

        expect(eq(graph.edges().size(), 1UZ)) << "removing an edge by destination should only remove the exact edge specified";
        expect(graph.edges().front().destinationBlock()->uniqueName() == sibling.unique_name.value()) << "there should be a remaining edge which is connected to the other block";
        expect(eq(src.out.nReaders(), 1UZ)) << "the source port is aware that it has lost a reader";
        expect(!removed.in.isConnected());

        constexpr std::size_t kSamples = 4UZ;
        {
            auto samples = src.out.streamWriter().reserve<SpanReleasePolicy::ProcessAll>(kSamples);
            std::ranges::fill(samples, 1.f);
            samples.publish(kSamples);
        }
        expect(eq(sibling.in.streamReader().available(), kSamples)) << "the connection between the remaining edge should still function to transfer data";
    };

    "using removeEdgesByDestinationPort() on a multiconsuming destination port"_test = [] {
        Graph graph;
        auto& src1 = graph.emplaceBlock<EventEmitter>();
        auto& src2 = graph.emplaceBlock<EventEmitter>();
        auto& sink = graph.emplaceBlock<EventCollector>();
        expect(graph.connect<"out", "in">(src1, sink).has_value());
        expect(graph.connect<"out", "in">(src2, sink).has_value());
        expect(graph.connectPendingEdges()) << fatal;
        expect(eq(sink.in.nWriters(), 2UZ));

        const auto result = graph.removeEdgesByDestinationPort(sink.unique_name.value(), "in");
        expect(result.has_value()) << [&result] { return result ? std::string{} : result.error().message; } << fatal;

        expect(graph.edges().empty()) << "all edges that go into the specified port are deleted";
        expect(!sink.in.isConnected());
        expect(!src1.out.isConnected() && !src2.out.isConnected()) << "both upstream ports are aware that they have been disconnected";
    };

    "an edge into a block that finished and disconnected its input is removed by each removal form"_test = [] {
        using RemoveEdge = std::expected<void, Error> (*)(Graph&, const NullSource<float>&, const NullSink<float>&);
        constexpr std::array<std::pair<std::string_view, RemoveEdge>, 3UZ> kRemovalForms{{
            {"by destination", [](Graph& graph, const NullSource<float>&, const NullSink<float>& sink) { return graph.removeEdgesByDestinationPort(sink.unique_name.value(), "in"); }},
            {"by source", [](Graph& graph, const NullSource<float>& source, const NullSink<float>&) { return graph.removeEdgesBySourcePort(source.unique_name.value(), "out"); }},
            {"by source and destination", [](Graph& graph, const NullSource<float>& source, const NullSink<float>& sink) { return graph.removeEdgeBySourceAndDestinationPorts(source.unique_name.value(), "out", sink.unique_name.value(), "in"); }},
        }};
        for (const auto& [form, removeEdge] : kRemovalForms) {
            Graph              graph;
            NullSource<float>& source = graph.emplaceBlock<NullSource<float>>();
            NullSink<float>&   sink   = graph.emplaceBlock<NullSink<float>>();
            expect(graph.connect<"out", "in">(source, sink).has_value());
            expect(graph.connectPendingEdges()) << fatal;
            expect(sink.in.disconnectAsFinished().has_value()) << fatal;

            const auto removed = removeEdge(graph, source, sink);
            expect(removed.has_value()) << form << [&removed] { return removed ? std::string{} : removed.error().message; };
            expect(graph.edges().empty()) << form;
        }
    };

    "removeEdgesByDestinationPort() with invalid names"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, snk).has_value());
        expect(graph.connectPendingEdges()) << fatal;

        expect(!graph.removeEdgesByDestinationPort("unknown_block", "in").has_value());
        expect(!graph.removeEdgesByDestinationPort(snk.unique_name.value(), "unknown_port").has_value());
        expect(!graph.removeEdgesByDestinationPort(src.unique_name.value(), "out").has_value()) << "can't try to specify an output port as a destination";
        expect(eq(graph.edges().size(), 1UZ)) << "edge seems unaffected after the invalid calls";
        expect(snk.in.isConnected());
    };

    "edges that failed to connect are retried after disconnectAllEdges"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();

        std::shared_ptr<BlockModel> srcModel = graph::findBlock(graph, src).value();
        std::shared_ptr<BlockModel> snkModel = graph::findBlock(graph, snk).value();
        expect(graph.connect(srcModel, PortDefinition("out"), snkModel, PortDefinition("does_not_exist")).has_value());

        expect(!graph.connectPendingEdges()) << "edge with an unknown destination port must fail to connect";
        expect(graph.edges().front().state() == Edge::EdgeState::PortNotFound);

        graph.disconnectAllEdges();
        expect(graph.edges().front().state() == Edge::EdgeState::WaitingToBeConnected) << "disconnectAllEdges must reset failed edges so they can be retried";

        expect(!graph.connectPendingEdges()) << "still-invalid edge must be retried and reported, not silently skipped";
    };

    "forEachBlock visits all blocks"_test = [] {
        Graph                    graph;
        std::vector<std::string> visited;

        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();

        graph::forEachBlock<gr::block::Category::TransparentBlockGroup>(graph, [&](std::shared_ptr<BlockModel> block) { //
            visited.push_back(std::string(block->uniqueName()));
        });

        expect(eq(visited.size(), 2UZ));
        expect(std::ranges::find(visited, std::string(src.unique_name.value())) != visited.end());
        expect(std::ranges::find(visited, std::string(snk.unique_name.value())) != visited.end());
    };

    "forEachEdge visits all edges"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, snk, {.minBufferSize = undefined_size}).has_value());
        graph.connectPendingEdges();

        int count = 0;
        graph::forEachEdge<gr::block::Category::TransparentBlockGroup>(graph, [&](auto) { ++count; });
        expect(eq(count, 1));
    };

    "traverseSubgraphs visits nested blocks"_test = [] {
        std::shared_ptr<BlockModel> wrappedGraph = std::make_shared<BlockWrapper<Graph>>();
        Graph*                      root         = static_cast<Graph*>(wrappedGraph->raw());

        auto& src    = root->emplaceBlock<NullSource<float>>();
        auto& nested = root->emplaceBlock<Graph>();
        auto& sink   = nested.emplaceBlock<NullSink<float>>();

        using enum gr::block::Category;
        "visit transparend (unmanaged) sub-graphs"_test = [&] {
            std::vector<std::string> visited;
            gr::graph::detail::traverseSubgraphs<TransparentBlockGroup>(*wrappedGraph, [&](auto& graph) {
                for (const auto& block : graph.blocks()) {
                    visited.push_back(std::string(block->uniqueName()));
                }
            });

            expect(eq(visited.size(), 3UZ)) << std::format("visited:\n{}\n", gr::join(visited, "\n"));
            expect(std::ranges::find(visited, std::string(src.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", src.unique_name, gr::join(visited, ", "));
            expect(std::ranges::find(visited, std::string(nested.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", nested.unique_name, gr::join(visited, ", "));
            expect(std::ranges::find(visited, std::string(sink.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", sink.unique_name, gr::join(visited, ", "));
        };

        "visit nmanaged sub-graphs"_test = [&] {
            std::vector<std::string> visited;
            gr::graph::detail::traverseSubgraphs<ScheduledBlockGroup>(*wrappedGraph, [&](auto& graph) {
                for (const auto& block : graph.blocks()) {
                    visited.push_back(std::string(block->uniqueName()));
                }
            });

            expect(eq(visited.size(), 2UZ)) << std::format("visited:\n{}\n", gr::join(visited, "\n"));
            expect(std::ranges::find(visited, std::string(src.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", src.unique_name, gr::join(visited, ", "));
            expect(std::ranges::find(visited, std::string(nested.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", nested.unique_name, gr::join(visited, ", ")); // in because it acts like a block
            expect(std::ranges::find(visited, std::string(sink.unique_name.value())) == visited.end()) << std::format("couldn't find '{}' in '{}", sink.unique_name, gr::join(visited, ", "));
        };

        "visit all sub-graphs"_test = [&] {
            std::vector<std::string> visited;
            gr::graph::detail::traverseSubgraphs<All>(*wrappedGraph, [&](auto& graph) {
                for (const auto& block : graph.blocks()) {
                    visited.push_back(std::string(block->uniqueName()));
                }
            });

            expect(eq(visited.size(), 3UZ)) << std::format("visited:\n{}\n", gr::join(visited, "\n"));
            expect(std::ranges::find(visited, std::string(src.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", src.unique_name, gr::join(visited, ", "));
            expect(std::ranges::find(visited, std::string(nested.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", nested.unique_name, gr::join(visited, ", "));
            expect(std::ranges::find(visited, std::string(sink.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", sink.unique_name, gr::join(visited, ", "));
        };

        "visit top-level Blocks only"_test = [&] {
            std::vector<std::string> visited;
            gr::graph::detail::traverseSubgraphs<NormalBlock>(*wrappedGraph, [&](auto& graph) {
                for (const auto& block : graph.blocks()) {
                    visited.push_back(std::string(block->uniqueName()));
                }
            });

            expect(eq(visited.size(), 2UZ)) << std::format("visited:\n{}\n", gr::join(visited, "\n"));
            expect(std::ranges::find(visited, std::string(src.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", src.unique_name, gr::join(visited, ", "));
            expect(std::ranges::find(visited, std::string(nested.unique_name.value())) != visited.end()) << std::format("couldn't find '{}' in '{}", nested.unique_name, gr::join(visited, ", ")); // in because it acts like a block
            expect(std::ranges::find(visited, std::string(sink.unique_name.value())) == visited.end()) << std::format("couldn't find '{}' in '{}", sink.unique_name, gr::join(visited, ", "));
        };
    };
};

template<gr::block::Category BlockCategory>
void visitBlocks(gr::Graph& graph, size_t nExpected, std::vector<std::string> expectedNames = {}, //
    gr::block::Category filter = gr::block::Category::All, std::source_location location = std::source_location::current()) {
    using namespace boost::ut;
    std::vector<std::string> visited;

    gr::graph::forEachBlock<BlockCategory>(
        graph,
        [&](auto& block) { //
            visited.emplace_back(block->uniqueName());
        },
        filter);

    expect(eq(visited.size(), nExpected)) << std::format("visited:\n{}\n location={}\n", gr::join(visited, "\n"), location);
    for (const auto& name : expectedNames) {
        expect(std::ranges::find(visited, name) != visited.end()) << std::format("couldn't find '{}' in '{} location={}", name, gr::join(visited, ", "), location);
    }
};

const boost::ut::suite<"forEachBlock"> _3 = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "No nesting"_test = [] {
        Graph              graph;
        NullSource<float>& src = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk = graph.emplaceBlock<NullSink<float>>();

        visitBlocks<gr::block::Category::All>(graph, 2UZ, {std::string(src.unique_name.value()), std::string(snk.unique_name.value())});
        visitBlocks<gr::block::Category::TransparentBlockGroup>(graph, 2UZ, {std::string(src.unique_name.value()), std::string(snk.unique_name.value())});
        visitBlocks<gr::block::Category::NormalBlock>(graph, 2UZ, {std::string(src.unique_name.value()), std::string(snk.unique_name.value())});
        visitBlocks<gr::block::Category::ScheduledBlockGroup>(graph, 2UZ, {std::string(src.unique_name.value()), std::string(snk.unique_name.value())});
    };

    "unmanaged sub-graph"_test = [] {
        Graph root;
        Graph subGraph;
        auto& subSrc        = subGraph.emplaceBlock<NullSource<float>>();
        auto& subSnk        = subGraph.emplaceBlock<NullSink<float>>();
        auto  subGraphModel = std::unique_ptr<BlockModel>(std::make_unique<GraphWrapper<Graph>>(std::move(subGraph)).release());

        auto& src         = root.emplaceBlock<NullSource<float>>();
        auto  nestedGraph = root.addBlock(std::move(subGraphModel));
        auto& sink        = root.emplaceBlock<NullSink<float>>();

        visitBlocks<gr::block::Category::All>(root, 5UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value()), std::string(subSrc.unique_name.value()), std::string(subSnk.unique_name.value()), std::string(nestedGraph->uniqueName())});
        visitBlocks<gr::block::Category::All>(root, 4UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value()), std::string(subSrc.unique_name.value()), std::string(subSnk.unique_name.value())}, //
            gr::block::Category::NormalBlock);
        visitBlocks<gr::block::Category::All>(root, 1UZ, {std::string(nestedGraph->uniqueName())}, //
            gr::block::Category::TransparentBlockGroup);
        visitBlocks<gr::block::Category::All>(root, 0UZ, {}, //
            gr::block::Category::ScheduledBlockGroup);

        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 5UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value()), std::string(subSrc.unique_name.value()), std::string(subSnk.unique_name.value()), std::string(nestedGraph->uniqueName())});
        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 4UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value()), std::string(subSrc.unique_name.value()), std::string(subSnk.unique_name.value())}, //
            gr::block::Category::NormalBlock);
        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 1UZ, {std::string(nestedGraph->uniqueName())}, //
            gr::block::Category::TransparentBlockGroup);
        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 0UZ, {}, //
            gr::block::Category::ScheduledBlockGroup);
    };

    "managed sub-graph"_test = [] {
        using Scheduler = gr::scheduler::Simple<scheduler::ExecutionPolicy::multiThreaded>;

        Graph root;
        Graph subGraph;
        auto& subSrc = subGraph.emplaceBlock<NullSource<float>>();
        auto& subSnk = subGraph.emplaceBlock<NullSink<float>>();

        auto schedulerModel = std::unique_ptr<BlockModel>(std::make_unique<SchedulerWrapper<Scheduler>>().release());
        auto wrapper        = static_cast<SchedulerWrapper<Scheduler>*>(schedulerModel.get());
        wrapper->setGraph(std::move(subGraph));

        auto& src             = root.emplaceBlock<NullSource<float>>();
        auto  nestedScheduler = root.addBlock(std::move(schedulerModel));
        auto& sink            = root.emplaceBlock<NullSink<float>>();

        visitBlocks<gr::block::Category::All>(root, 5UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value()), std::string(subSrc.unique_name.value()), std::string(subSnk.unique_name.value()), std::string(nestedScheduler->uniqueName())});
        visitBlocks<gr::block::Category::All>(root, 4UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value()), std::string(subSrc.unique_name.value()), std::string(subSnk.unique_name.value())}, //
            gr::block::Category::NormalBlock);
        visitBlocks<gr::block::Category::All>(root, 1UZ, {std::string(nestedScheduler->uniqueName())}, //
            gr::block::Category::ScheduledBlockGroup);
        visitBlocks<gr::block::Category::All>(root, 0UZ, {}, //
            gr::block::Category::TransparentBlockGroup);

        expect(subSrc.blockCategory == gr::block::Category::NormalBlock) << std::format("subSrc.blockCategory = {}", static_cast<int>(subSrc.blockCategory));
        expect(subSnk.blockCategory == gr::block::Category::NormalBlock) << std::format("subSnk.blockCategory = {}", static_cast<int>(subSnk.blockCategory));
        expect(nestedScheduler->blockCategory() == gr::block::Category::ScheduledBlockGroup) << std::format("nestedScheduler->blockCategory() = {}", static_cast<int>(nestedScheduler->blockCategory()));
        expect(src.blockCategory == gr::block::Category::NormalBlock) << std::format("src.blockCategory = {}", static_cast<int>(src.blockCategory));
        expect(sink.blockCategory == gr::block::Category::NormalBlock) << std::format("sink.blockCategory = {}", static_cast<int>(sink.blockCategory));

        expect(eq(root.blocks().size(), 3UZ)) << "root.blocks().size()";
        expect(eq(nestedScheduler->graph()->blocks().size(), 2UZ)) << "nestedScheduler->graph()->blocks().size()";

        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 3UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value()), std::string(nestedScheduler->uniqueName())});
        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 2UZ, {std::string(src.unique_name.value()), std::string(sink.unique_name.value())}, //
            gr::block::Category::NormalBlock);
        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 1UZ, {std::string(nestedScheduler->uniqueName())}, //
            gr::block::Category::ScheduledBlockGroup);
        visitBlocks<gr::block::Category::TransparentBlockGroup>(root, 0UZ, {}, gr::block::Category::TransparentBlockGroup);
    };
};

namespace {
struct TestMR : std::pmr::memory_resource {
    std::size_t allocCount = 0;
    void*       do_allocate(std::size_t n, std::size_t) override {
        ++allocCount;
        return ::operator new(n == 0 ? 1 : n);
    }
    void do_deallocate(void* p, std::size_t, std::size_t) override { ::operator delete(p); }
    bool do_is_equal(const std::pmr::memory_resource& o) const noexcept override { return this == &o; }
};

std::pmr::memory_resource* testProvider(const gr::ComputeDomain&, void* ctx) { return static_cast<std::pmr::memory_resource*>(ctx); }
} // namespace

const boost::ut::suite<"graph compute domain inheritance"> _graphDomainInheritance = [] {
    using namespace boost::ut;
    using namespace gr::testing;

    "a block emplaced into a graph inherits the graph's compute domain"_test = [] {
        gr::Graph testGraph;
        testGraph.compute_domain = "gpu:test-inherited";

        auto& block = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(1)}, {"verbose_console", false}});

        expect(eq(block.compute_domain.value, std::string("gpu:test-inherited"))) << "an emplaced block must take the graph's domain";
    };

    "a graph given its domain in its settings map passes it on"_test = [] {
        gr::Graph testGraph({{"compute_domain", "gpu:test-constructed"}});

        auto& block = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(1)}, {"verbose_console", false}});

        expect(eq(block.compute_domain.value, std::string("gpu:test-constructed"))) << "a top-level graph is never init()ed, so it must apply its own settings itself";
    };

    "a block that names its own compute domain keeps it"_test = [] {
        gr::Graph testGraph;
        testGraph.compute_domain = "gpu:test-inherited";

        auto& block = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(1)}, {"verbose_console", false}, {"compute_domain", "gpu:test-explicit"}});

        expect(eq(block.compute_domain.value, std::string("gpu:test-explicit"))) << "inheriting must not overwrite what the block was told";
    };
};

/// whether a view's characters live inside `owner` -- the ownership invariant an edge's domain must hold,
/// and the only part of it that can be checked deterministically
[[nodiscard]] bool pointsInto(std::string_view view, const std::string& owner) noexcept { return view.data() >= owner.data() && view.data() + view.size() <= owner.data() + owner.size(); }

const boost::ut::suite<"Edge domain resolution"> _edgeDomainResolution = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "an edge's compute domain survives the edge vector growing under it"_test = [] {
        // `_domain`'s string_views point into a spelling the Edge itself holds, and `_edges` is a
        // std::pmr::vector<Edge> that reallocates as edges are added. A short spelling kept in a std::string's
        // SSO buffer lives INSIDE the object, so a defaulted move would leave the views aimed at the moved-from
        // Edge -- which is why the spelling is held by shared_ptr. Enough edges to force several reallocations,
        // then every domain is read back.
        Graph                 testGraph;
        constexpr std::size_t kEdges = 64UZ;
        for (std::size_t n = 0UZ; n < kEdges; ++n) {
            auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(1)}, {"verbose_console", false}});
            auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

            EdgeParameters params;
            params.domain = ComputeDomain::gpu_shared("sycl"); // 4 chars: squarely inside any SSO buffer
            expect(testGraph.connect<"out", "in">(src, sink, params).has_value());
        }

        expect(eq(testGraph.edges().size(), kEdges));
        bool intact = true;
        bool owned  = true;
        for (const auto& edge : testGraph.edges()) {
            intact = intact && edge._domain.kind == "gpu" && edge._domain.backend == "sycl";
            // the content check alone cannot fail reliably -- reading a dangling view is undefined behaviour that
            // usually still finds the right bytes. What IS deterministic is where the view points.
            owned = owned && edge._domainStr != nullptr && pointsInto(edge._domain.kind, *edge._domainStr) && pointsInto(edge._domain.backend, *edge._domainStr);
        }
        expect(intact) << "an edge's domain spelling did not survive the vector reallocating";
        expect(owned) << "an edge's domain views must point into the spelling the edge itself owns";
    };

    "an edge keeps its domain after the caller's spelling is gone"_test = [] {
        // ComputeDomain is a bundle of string_views, so a domain parsed from a local string points at storage the
        // edge does not own. The Edge copies the spellings in, which a re-parse could not do without destroying
        // the `user` payload alongside them.
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(1)}, {"verbose_console", false}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        int payload = 42;
        {
            std::string    spelling = "gpu:sycl"; // dies before the edge is read
            EdgeParameters params;
            params.domain      = ComputeDomain::parse(spelling);
            params.domain.user = &payload;
            expect(testGraph.connect<"out", "in">(src, sink, params).has_value());
        }

        expect(eq(testGraph.edges().size(), 1UZ));
        const auto& edge = testGraph.edges().front();
        // `expect` does not halt, so the pointer checks are guarded rather than written flat -- otherwise a null
        // anchor turns a clean failure into a segfault and the report says nothing useful
        const bool anchored = edge._domainStr != nullptr;
        expect(anchored) << "the edge must have taken its own copy of the caller's spelling";
        expect(anchored && pointsInto(edge._domain.kind, *edge._domainStr)) << "the domain's kind still points at the caller's storage";
        expect(anchored && pointsInto(edge._domain.backend, *edge._domainStr)) << "the domain's backend still points at the caller's storage";
        expect(edge._domain.kind == "gpu");
        expect(edge._domain.backend == "sycl");
        expect(edge._domain.user == &payload) << "anchoring the spellings must not disturb the opaque payload";
    };

    "edge with explicit domain resolves resource"_test = [] {
        TestMR mr;
        ComputeRegistry::instance().registerProvider("test-edge", &testProvider);

        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        EdgeParameters params;
        params.domain      = ComputeDomain::gpu_shared("test-edge");
        params.domain.user = &mr;
        expect(testGraph.connect<"out", "in">(src, sink, params).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &mr) << "edge buffer must use resolved resource";
        expect(edges[0]._tagResource == &mr) << "tag buffer must use resolved resource";
    };

    "a host edge leaves its memory to the ring's own default"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        expect(testGraph.connect<"out", "in">(src, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == nullptr) << "a host edge with nothing set must leave the choice to the ring";
    };

    "non-host domain USM outranks explicit EdgeParameters resource"_test = [] {
        TestMR usmMr;
        TestMR edgeMr;
        ComputeRegistry::instance().registerProvider("test-override", &testProvider);

        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        EdgeParameters params;
        params.domain       = ComputeDomain::gpu_shared("test-override");
        params.domain.user  = &usmMr;  // device USM resolves for this non-host edge
        params.dataResource = &edgeMr; // explicit per-edge resource — outranked by device memory
        params.tagResource  = &edgeMr;
        expect(testGraph.connect<"out", "in">(src, sink, params).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &usmMr) << "device USM outranks an explicit EdgeParameters resource (data axis)";
        expect(edges[0]._tagResource == &usmMr) << "device USM outranks an explicit EdgeParameters resource (tag axis)";
    };

    "block compute_domain auto-resolves edge resource"_test = [] {
        TestMR mr;
        ComputeRegistry::instance().registerProvider("test-auto", &testProvider);

        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<NullSource<float>>({{"compute_domain", "gpu:test-auto"}});
        auto& sink = testGraph.emplaceBlock<CountingSink<float>>({{"n_samples_max", gr::Size_t(10)}});

        // connect without explicit EdgeParameters — domain should auto-resolve from block compute_domain
        expect(testGraph.connect<"out", "in">(src, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(eq(edges[0]._domain.kind, "gpu"sv)) << "domain kind auto-resolved from block compute_domain";
        expect(eq(edges[0]._domain.backend, "test-auto"sv)) << "domain backend auto-resolved";
    };

    "a device port that also feeds a host block keeps the edge to its device consumer host-visible"_test = [] {
        ComputeRegistry::instance().registerProvider("test-shared-port", &testProvider);
        const auto accessToDeviceConsumer = [](bool withHostReader) {
            Graph testGraph;
            auto& src        = testGraph.emplaceBlock<NullSource<float>>({{"compute_domain", "gpu:test-shared-port"}});
            auto& onDevice   = testGraph.emplaceBlock<Copy<float>>({{"compute_domain", "gpu:test-shared-port"}});
            auto& deviceSink = testGraph.emplaceBlock<CountingSink<float>>({{"n_samples_max", gr::Size_t(10)}});
            expect(testGraph.connect<"out", "in">(src, onDevice).has_value());
            expect(testGraph.connect<"out", "in">(onDevice, deviceSink).has_value());
            if (withHostReader) {
                auto& hostSink = testGraph.emplaceBlock<CountingSink<float>>({{"n_samples_max", gr::Size_t(10)}});
                expect(testGraph.connect<"out", "in">(src, hostSink).has_value());
            }
            const std::string deviceConsumer(onDevice.unique_name);

            scheduler::Simple<> sched;
            expect(sched.exchange(std::move(testGraph)).has_value());
            expect(sched.runAndWait().has_value());
            const auto edges = sched.graph().edges();
            const auto edge  = std::ranges::find_if(edges, [&](const Edge& e) { return e._destinationBlock->uniqueName() == deviceConsumer; });
            expect(fatal(edge != edges.end()));
            return edge->_domain.access;
        };
        expect(accessToDeviceConsumer(false) == Access::DeviceOnly) << "the device consumer is the port's only reader";
        expect(accessToDeviceConsumer(true) != Access::DeviceOnly) << "a host block also reads the port";
    };

    "an edge of DataSets stays on the host, also from a device producer"_test = [] {
        static_assert(NullSource<gr::DataSet<float>>::offersDevicePath(), "else the edge would stay on the host for another reason");
        ComputeRegistry::instance().registerProvider("test-datasets", &testProvider);

        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<NullSource<gr::DataSet<float>>>({{"compute_domain", "gpu:test-datasets"}});
        auto& sink = testGraph.emplaceBlock<CountingSink<gr::DataSet<float>>>({{"n_samples_max", gr::Size_t(10)}});
        expect(testGraph.connect<"out", "in">(src, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(eq(edges[0]._domain.kind, "host"sv)) << "no kernel reads a DataSet in place, and device memory would move the vectors it owns";
    };

    "a block that cannot run on a device does not take its edge there"_test = [] {
        // the edge is sized before any block has decided its residency, so a domain is only worth taking from a
        // block whose TYPE could reach a device at all. `TagSource` cannot -- it keeps its tag bookkeeping on the
        // host -- so naming a device domain on it would hand device memory to host code. The other direction is
        // the one that faulted: a device producer whose consumer falls back reads device-only memory.
        static_assert(!TagSource<float, ProcessFunction::USE_PROCESS_BULK>::offersDevicePath());
        static_assert(NullSource<float>::offersDevicePath());

        TestMR mr;
        ComputeRegistry::instance().registerProvider("test-incapable", &testProvider);

        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}, {"compute_domain", "gpu:test-incapable"}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});
        expect(testGraph.connect<"out", "in">(src, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(eq(edges[0]._domain.kind, "host"sv)) << "a host-only block must leave its edge on the host";
    };

    "explicit EdgeParameters.domain overrides block compute_domain"_test = [] {
        TestMR mr;
        ComputeRegistry::instance().registerProvider("test-explicit-dom", &testProvider);

        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}, {"compute_domain", "gpu:test-auto"}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        EdgeParameters params;
        params.domain      = ComputeDomain::gpu_shared("test-explicit-dom");
        params.domain.user = &mr;
        expect(testGraph.connect<"out", "in">(src, sink, params).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &mr) << "explicit EdgeParameters.domain must override block compute_domain";
        expect(eq(edges[0]._domain.backend, "test-explicit-dom"sv)) << "explicit domain backend preserved";
    };

    "two CPU blocks produce default edge"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        expect(testGraph.connect<"out", "in">(src, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        auto edges = sched.graph().edges();
        expect(eq(edges.size(), 1UZ));
        expect(eq(edges[0]._domain.kind, "host"sv)) << "default CPU blocks must produce host domain edge";
        expect(edges[0]._dataResource == nullptr) << "the ring's own default";
    };
};

const boost::ut::suite<"edge PMR resource precedence"> _edgePmrPrecedence = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "Edge/Connection resource outranks Graph profile"_test = [] {
        TrackingResource graphPool;
        TrackingResource edgePool;
        Graph            graph(ResourceProfile{.data = &graphPool, .tag = &graphPool});
        auto&            src  = graph.emplaceBlock<NullSource<float>>();
        auto&            sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ, .dataResource = &edgePool, .tagResource = &edgePool}).has_value());
        graph.connectPendingEdges();

        auto edges = graph.edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &edgePool) << "Edge/Connection outranks Graph profile (data axis)";
        expect(edges[0]._tagResource == &edgePool) << "Edge/Connection outranks Graph profile (tag axis)";
    };

    "Graph profile used when no Edge/Connection resource"_test = [] {
        TrackingResource graphPool;
        Graph            graph(ResourceProfile{.data = &graphPool, .tag = &graphPool});
        auto&            src  = graph.emplaceBlock<NullSource<float>>();
        auto&            sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ}).has_value());
        graph.connectPendingEdges();

        auto edges = graph.edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &graphPool) << "Graph profile used when Edge/Connection unset (data axis)";
        expect(edges[0]._tagResource == &graphPool) << "Graph profile used when Edge/Connection unset (tag axis)";
    };

    "non-host domain USM outranks Graph profile"_test = [] {
        TrackingResource graphPool;
        TrackingResource usmPool;
        ComputeRegistry::instance().registerProvider("test-precedence-usm", &testProvider);
        Graph graph(ResourceProfile{.data = &graphPool, .tag = &graphPool});
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        EdgeParameters params;
        params.minBufferSize = 4096UZ;
        params.domain        = ComputeDomain::gpu_shared("test-precedence-usm");
        params.domain.user   = &usmPool; // resolvable device USM — must back the device edge ahead of a host Graph profile
        expect(graph.connect<"out", "in">(src, sink, params).has_value());
        graph.connectPendingEdges();

        auto edges = graph.edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &usmPool) << "non-host domain USM outranks Graph profile (data axis)";
        expect(edges[0]._tagResource == &usmPool) << "non-host domain USM outranks Graph profile (tag axis)";
    };

    "a host edge with nothing set gets a double-mapped ring where the platform has one"_test = [] {
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ}).has_value());
        graph.connectPendingEdges();

        auto edges = graph.edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == nullptr) << "no tier sets a resource when Edge/Graph/USM are all unset";
        if constexpr (gr::has_posix_mmap_interface) {
            expect(src.out.dataResource() == gr::double_mapped_memory_resource::defaultAllocator()) << "a ring of trivially copyable samples must be double-mapped, else every publish copies its wrap";
        }
    };

    "explicit block resource outranks Edge and Graph"_test = [] {
        TrackingResource blockPool;
        TrackingResource edgePool;
        TrackingResource graphPool;
        Graph            graph(ResourceProfile{.data = &graphPool, .tag = &graphPool});
        auto&            src  = graph.emplaceBlock<NullSource<float>>(ResourceProfile{.data = &blockPool, .tag = &blockPool}, {}); // explicitly placed
        auto&            sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ, .dataResource = &edgePool, .tagResource = &edgePool}).has_value());
        graph.connectPendingEdges();

        auto edges = graph.edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &blockPool) << "explicit block resource outranks Edge and Graph (data axis)";
        expect(edges[0]._tagResource == &blockPool) << "explicit block resource outranks Edge and Graph (tag axis)";
    };

    // regression guard: a default block inherits the graph profile for its own storage, but must NOT report a
    // block-level override, or it would shadow an Edge resource (the exact failure of a "block != graph" heuristic)
    "default block does not shadow an Edge resource"_test = [] {
        TrackingResource edgePool;
        TrackingResource graphPool;
        Graph            graph(ResourceProfile{.data = &graphPool, .tag = &graphPool});
        auto&            src  = graph.emplaceBlock<NullSource<float>>(); // default block — no explicit placement
        auto&            sink = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink, {.minBufferSize = 4096UZ, .dataResource = &edgePool, .tagResource = &edgePool}).has_value());
        graph.connectPendingEdges();

        auto edges = graph.edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &edgePool) << "a default block must not shadow the Edge resource (data axis)";
        expect(edges[0]._tagResource == &edgePool) << "a default block must not shadow the Edge resource (tag axis)";
    };

    "non-host domain USM outranks an explicit block resource"_test = [] {
        TrackingResource blockPool;
        TrackingResource usmPool;
        ComputeRegistry::instance().registerProvider("test-block-usm", &testProvider);
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>(ResourceProfile{.data = &blockPool, .tag = &blockPool}, {});
        auto& sink = graph.emplaceBlock<NullSink<float>>();

        EdgeParameters params;
        params.minBufferSize = 4096UZ;
        params.domain        = ComputeDomain::gpu_shared("test-block-usm");
        params.domain.user   = &usmPool; // device USM resolves for this non-host edge
        expect(graph.connect<"out", "in">(src, sink, params).has_value());
        graph.connectPendingEdges();

        auto edges = graph.edges();
        expect(eq(edges.size(), 1UZ));
        expect(edges[0]._dataResource == &usmPool) << "device USM outranks even an explicit block resource";
    };
};

namespace group_blocks_test {

std::string registeredSimpleSchedulerType() {
    std::ignore = gr::globalBlockRegistry().insert<gr::scheduler::Simple<>>();
    std::ignore = gr::globalBlockRegistry().insert<gr::Graph>();
    return std::string(gr::meta::type_name<gr::scheduler::Simple<>>());
}

/**
 * Whether a scheduler can be spawned by name.
 *
 * Grouping into a *managed* sub-graph asks the registry to build a scheduler from its type name;
 * these tests say so once and skip when none is registered.
 */
[[nodiscard]] bool managedSchedulerAvailable() {
    static const bool available = [] {
        const std::string type  = registeredSimpleSchedulerType();
        const bool        found = gr::globalBlockRegistry().containsScheduler(type);
        if (!found) {
            std::println(stderr, "qa_Graph: no scheduler can be spawned by name -- skipping the managed sub-graph tests.");
        }
        return found;
    }();
    return available;
}

std::string exportedPortName(const gr::property_map& exportedPorts, std::string_view blockUniqueName, std::string_view internalPortName) {
    return exportedPorts //
        .value_or<gr::property_map>(gr::convert_string_domain(blockUniqueName), gr::property_map{})
        .value_or<gr::property_map>(gr::convert_string_domain(internalPortName), gr::property_map{})
        .value_or<std::string>("exportedName", std::string{});
}

// optional port names, if none are supplied then they will match all names and look for any edge
bool hasEdge(const gr::Graph& graph, const gr::BlockModel* sourceBlock, std::optional<std::string_view> sourcePortName, const gr::BlockModel* destinationBlock, std::optional<std::string_view> destinationPortName) {
    const auto portMatches = [](const gr::PortDefinition& definition, std::optional<std::string_view> name) {
        const auto* stringBased = std::get_if<gr::PortDefinition::StringBased>(&definition.definition);
        return !name.has_value() || (stringBased != nullptr && stringBased->name == *name);
    };
    return std::ranges::any_of(graph.edges(), [&](const gr::Edge& edge) { //
        return edge.sourceBlock().get() == sourceBlock && edge.destinationBlock().get() == destinationBlock && portMatches(edge.sourcePortDefinition(), sourcePortName) && portMatches(edge.destinationPortDefinition(), destinationPortName);
    });
}
constexpr std::optional<std::string_view> kAnyPortName; // matches any name

void testGroupSingleMiddleBlock(std::string_view subGraphType) {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    Graph graph;
    auto& src  = graph.emplaceBlock<NullSource<float>>();
    auto& copy = graph.emplaceBlock<Copy<float>>();
    auto& sink = graph.emplaceBlock<NullSink<float>>();
    expect(graph.connect<"out", "in">(src, copy).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy, sink).has_value()) << fatal;

    const BlockModel* originalCopyModel = graph.blocks()[1UZ].get();
    const auto        srcModel          = graph::findBlock(graph, src).value();
    const auto        sinkModel         = graph::findBlock(graph, sink).value();

    const std::vector<std::string_view> uniqueNamesOfGroupedBlocks = {copy.unique_name.value()};
    auto                                groupedBlocks              = graph::findBlocks(graph, uniqueNamesOfGroupedBlocks).value();
    const auto                          grouped                    = graph.groupBlocks(groupedBlocks, subGraphType);
    expect(grouped.has_value()) << [&] { return grouped ? std::string{} : grouped.error().message; } << fatal;
    const std::shared_ptr<BlockModel>& subGraph = grouped.value();
    expect((subGraph->asSchedulerModel() != nullptr) == (subGraphType != "gr::Graph")) << "a scheduler name groups into a managed sub-graph, gr::Graph into an unmanaged one";

    expect(graph::findBlock(graph, subGraph).has_value());
    expect(graph::findBlock(graph, src).has_value());
    expect(graph::findBlock(graph, sink).has_value());
    expect(eq(graph.blocks().size(), 3UZ)) << "graph should have replaced the Copy block with a subgraph";

    expect(eq(subGraph->blocks().size(), 1UZ)) << fatal;
    expect(eq(subGraph->edges().size(), 0UZ));
    expect(subGraph->blocks()[0UZ].get() == originalCopyModel) << "grouped block is the same block, just moved";

    expect(eq(subGraph->dynamicPortsSize(PortDirection::INPUT), 1UZ)) << "subgraph has exactly one exported input port";
    expect(eq(subGraph->dynamicPortsSize(PortDirection::OUTPUT), 1UZ)) << "subgraph has exactly one exported output port";

    const std::string exportedIn  = exportedPortName(subGraph->exportedInputPorts(), copy.unique_name.value(), "in");
    const std::string exportedOut = exportedPortName(subGraph->exportedOutputPorts(), copy.unique_name.value(), "out");
    expect(!exportedIn.empty()) << "input port of the Copy block is exported";
    expect(!exportedOut.empty()) << "output port of the Copy block is exported";
    expect(subGraph->dynamicInputPort(PortDefinition(exportedIn)).has_value());
    expect(subGraph->dynamicOutputPort(PortDefinition(exportedOut)).has_value());

    expect(eq(graph.edges().size(), 2UZ));
    expect(hasEdge(graph, srcModel.get(), kAnyPortName, subGraph.get(), exportedIn)) << "src connects to the exported input port";
    expect(hasEdge(graph, subGraph.get(), exportedOut, sinkModel.get(), kAnyPortName)) << "exported output port connects to the sink";

    expect(graph.connectPendingEdges());
    expect(std::ranges::all_of(graph.edges(), [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; }));
}

void testGroupNonAdjacentBlocks(std::string_view subGraphType) {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    Graph graph;
    auto& src   = graph.emplaceBlock<NullSource<float>>();
    auto& copy2 = graph.emplaceBlock<Copy<float>>();
    auto& copy3 = graph.emplaceBlock<Copy<float>>();
    auto& copy4 = graph.emplaceBlock<Copy<float>>();
    auto& sink  = graph.emplaceBlock<NullSink<float>>();
    expect(graph.connect<"out", "in">(src, copy2).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy2, copy3).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy3, copy4).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy4, sink).has_value()) << fatal;

    // group two blocks that have a block in between them, which produces a somewhat confusing but valid result
    const BlockModel* originalCopy2Model = graph.blocks()[1UZ].get();
    const BlockModel* originalCopy4Model = graph.blocks()[3UZ].get();
    // make sure they were at the expected indices + we are testing the correct blocks
    expect(originalCopy2Model->uniqueName() == copy2.unique_name.value());
    expect(originalCopy4Model->uniqueName() == copy4.unique_name.value());
    const auto srcModel   = graph::findBlock(graph, src).value();
    const auto copy3Model = graph::findBlock(graph, copy3).value();
    const auto sinkModel  = graph::findBlock(graph, sink).value();

    const std::vector<std::string_view> uniqueNamesOfGroupedBlocks = {copy2.unique_name.value(), copy4.unique_name.value()};
    const auto                          groupedBlocks              = graph::findBlocks(graph, uniqueNamesOfGroupedBlocks).value();
    const auto                          grouped                    = graph.groupBlocks(groupedBlocks, subGraphType);
    expect(grouped.has_value()) << [&] { return grouped ? std::string{} : grouped.error().message; } << fatal;
    const std::shared_ptr<BlockModel>& subGraph = grouped.value();

    expect(eq(graph.blocks().size(), 4UZ)) << "parent graph contains source, middle block, sink and the subgraph";
    expect(eq(subGraph->blocks().size(), 2UZ)) << fatal;
    expect(std::ranges::any_of(subGraph->blocks(), [&](const auto& block) { return block.get() == originalCopy2Model; })) << "grouped block 2 is moved, not copied";
    expect(std::ranges::any_of(subGraph->blocks(), [&](const auto& block) { return block.get() == originalCopy4Model; })) << "grouped block 4 is moved, not copied";
    expect(eq(subGraph->edges().size(), 0UZ)) << "non-adjacent blocks are/were not connected";

    expect(eq(subGraph->dynamicPortsSize(PortDirection::INPUT), 2UZ)) << "subgraph has two exported input ports";
    expect(eq(subGraph->dynamicPortsSize(PortDirection::OUTPUT), 2UZ)) << "subgraph has two exported output ports";

    const std::string exportedIn2  = exportedPortName(subGraph->exportedInputPorts(), copy2.unique_name.value(), "in");
    const std::string exportedOut2 = exportedPortName(subGraph->exportedOutputPorts(), copy2.unique_name.value(), "out");
    const std::string exportedIn4  = exportedPortName(subGraph->exportedInputPorts(), copy4.unique_name.value(), "in");
    const std::string exportedOut4 = exportedPortName(subGraph->exportedOutputPorts(), copy4.unique_name.value(), "out");
    expect(!exportedIn2.empty() && !exportedOut2.empty() && !exportedIn4.empty() && !exportedOut4.empty()) << "all boundary ports are exported" << fatal;
    expect(exportedIn2 != exportedIn4) << "input port names should be unique";
    expect(exportedOut2 != exportedOut4) << "output port names should be unique";
    expect(subGraph->dynamicInputPort(PortDefinition(exportedIn4)).has_value());
    expect(subGraph->dynamicOutputPort(PortDefinition(exportedOut4)).has_value());
    expect(subGraph->dynamicInputPort(PortDefinition(exportedIn2)).has_value());
    expect(subGraph->dynamicOutputPort(PortDefinition(exportedOut2)).has_value());

    expect(eq(graph.edges().size(), 4UZ));
    expect(hasEdge(graph, srcModel.get(), kAnyPortName, subGraph.get(), exportedIn2)) << "source connects to the exported input port of block 2";
    expect(hasEdge(graph, subGraph.get(), exportedOut2, copy3Model.get(), kAnyPortName)) << "exported output port of block 2 connects to block 3";
    expect(hasEdge(graph, copy3Model.get(), kAnyPortName, subGraph.get(), exportedIn4)) << "block 3 connects to the exported input port of block 4";
    expect(hasEdge(graph, subGraph.get(), exportedOut4, sinkModel.get(), kAnyPortName)) << "exported output port of block 4 connects to the sink";

    expect(graph.connectPendingEdges());
    expect(std::ranges::all_of(graph.edges(), [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; }));
}

void testGroupAdjacentBlocks(std::string_view subGraphType) {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    Graph graph;
    auto& src   = graph.emplaceBlock<NullSource<float>>();
    auto& copy2 = graph.emplaceBlock<Copy<float>>();
    auto& copy3 = graph.emplaceBlock<Copy<float>>();
    auto& sink  = graph.emplaceBlock<NullSink<float>>();
    expect(graph.connect<"out", "in">(src, copy2).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy2, copy3).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy3, sink).has_value()) << fatal;

    const BlockModel* originalCopy2Model = graph.blocks()[1UZ].get();
    const BlockModel* originalCopy3Model = graph.blocks()[2UZ].get();

    const std::vector<std::string_view> uniqueNamesOfGroupedBlocks = {copy2.unique_name.value(), copy3.unique_name.value()};
    const auto                          groupedBlocks              = graph::findBlocks(graph, uniqueNamesOfGroupedBlocks).value();
    const auto                          grouped                    = graph.groupBlocks(groupedBlocks, subGraphType);
    expect(grouped.has_value()) << [&] { return grouped ? std::string{} : grouped.error().message; } << fatal;
    const std::shared_ptr<BlockModel>& subGraph = grouped.value();

    expect(eq(graph.blocks().size(), 3UZ));
    expect(eq(graph.edges().size(), 2UZ));
    expect(eq(subGraph->blocks().size(), 2UZ));
    expect(eq(subGraph->edges().size(), 1UZ)) << "the edge between the grouped blocks moves into the subgraph" << fatal;
    expect(subGraph->edges()[0UZ].sourceBlock().get() == originalCopy2Model);
    expect(subGraph->edges()[0UZ].destinationBlock().get() == originalCopy3Model);

    expect(eq(subGraph->dynamicPortsSize(PortDirection::INPUT), 1UZ)) << "only the boundary-crossing input is exported";
    expect(eq(subGraph->dynamicPortsSize(PortDirection::OUTPUT), 1UZ)) << "only the boundary-crossing output is exported";

    expect(graph.connectPendingEdges());
    expect(std::ranges::all_of(graph.edges(), [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; }));
}

const boost::ut::suite<"Graph::groupBlocks"> _groupBlocks = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    std::ignore = gr::globalBlockRegistry().insert<gr::Graph>();

    "grouping a block keeps the samples still unread on the edge that now crosses into the group"_test = [] {
        Graph graph;
        auto& source = graph.emplaceBlock<NullSource<float>>();
        auto& copy   = graph.emplaceBlock<testing::Copy<float>>();
        auto& sink   = graph.emplaceBlock<NullSink<float>>();
        expect(fatal(graph.connect<"out", "in">(source, copy).has_value()));
        expect(fatal(graph.connect<"out", "in">(copy, sink).has_value()));
        expect(fatal(graph.connectPendingEdges()));
        constexpr std::size_t kUnread = 7UZ;
        {
            auto output = source.out.streamWriter().reserve(kUnread);
            std::ranges::fill(output, 1.f);
            output.publish(kUnread);
        }

        const std::vector<std::string_view> groupedNames{copy.unique_name.value()};
        const auto                          groupedBlocks = graph::findBlocks(graph, groupedNames).value();
        const auto                          grouped       = graph.groupBlocks(groupedBlocks, "gr::Graph");
        expect(grouped.has_value()) << (grouped ? std::string{} : grouped.error().message) << fatal;
        expect(graph.connectPendingEdges()) << "the edges of the group connect" << fatal;
        expect(eq(copy.in.streamReader().available(), kUnread));
    };

    "an edge from a member of a port collection stays connected once its block is grouped and the member exported as `block.port#k`"_test = [] {
        Graph      graph;
        auto&      source = graph.emplaceBlock<VectorSource<float>>();
        auto&      sink   = graph.emplaceBlock<NullSink<float>>();
        const auto model  = [&graph](std::string_view uniqueName) { return graph::findBlock(graph, uniqueName).value(); };
        expect(fatal(graph.connect(model(source.unique_name.value()), PortDefinition(0UZ, 1UZ), model(sink.unique_name.value()), PortDefinition("in")).has_value()));
        expect(fatal(graph.connectPendingEdges()));

        const std::vector<std::string_view> groupedNames{source.unique_name.value()};
        const auto                          grouped = graph.groupBlocks(graph::findBlocks(graph, groupedNames).value(), "gr::Graph");
        expect(grouped.has_value()) << (grouped ? std::string{} : grouped.error().message) << fatal;
        expect(graph.connectPendingEdges()) << "the edge out of the group connects";
        expect(fatal(eq(graph.edges().size(), 1UZ)));
        expect(graph.edges().front().state() == Edge::EdgeState::Connected);
        expect(graph.edges().front().sourcePort() != nullptr) << "the exported member is found by its name";
    };

    "group single middle block into unmanaged gr::Graph"_test = [] { testGroupSingleMiddleBlock("gr::Graph"); };
    "group single middle block into managed scheduler"_test   = [] {
        if (!managedSchedulerAvailable()) {
            return;
        }
        testGroupSingleMiddleBlock(registeredSimpleSchedulerType());
    };

    "group two non-adjacent blocks into unmanaged gr::Graph"_test = [] { testGroupNonAdjacentBlocks("gr::Graph"); };
    "group two non-adjacent blocks into managed scheduler"_test   = [] {
        if (!managedSchedulerAvailable()) {
            return;
        }
        testGroupNonAdjacentBlocks(registeredSimpleSchedulerType());
    };

    "group two adjacent blocks into unmanaged gr::Graph"_test = [] { testGroupAdjacentBlocks("gr::Graph"); };
    "group two adjacent blocks into managed scheduler"_test   = [] {
        if (!managedSchedulerAvailable()) {
            return;
        }
        testGroupAdjacentBlocks(registeredSimpleSchedulerType());
    };

    "graph::findBlocks() fails for unknown block names"_test = [] {
        Graph graph;
        auto& src   = graph.emplaceBlock<NullSource<float>>();
        std::ignore = src;

        const std::vector<std::string_view> uniqueNamesOfGroupedBlocks = {src.unique_name.value(), "foo"};
        const auto                          groupedBlocks              = graph::findBlocks(graph, uniqueNamesOfGroupedBlocks);
        expect(!groupedBlocks.has_value());
    };

    "grouping fails for unknown subgraph type"_test = [] {
        Graph graph;
        auto& src = graph.emplaceBlock<NullSource<float>>();

        const std::vector<std::string_view> uniqueNamesOfGroupedBlocks = {src.unique_name.value()};
        const auto                          groupedBlocks              = graph::findBlocks(graph, uniqueNamesOfGroupedBlocks).value();
        expect(!graph.groupBlocks(groupedBlocks, "does::not::Exist").has_value());
        expect(eq(graph.blocks().size(), 1UZ)) << "failed grouping leaves the graph unchanged";
    };

    "emplaceBlock creates a plain sub-graph only from a registry that holds it"_test = [] {
        Graph             graph;
        gr::BlockRegistry registry;
        const auto        refused = graph.emplaceBlock("gr::Graph", {}, registry);
        expect(!refused.has_value() && refused.error().message.contains("gr::Graph"));
        expect(eq(graph.blocks().size(), 0UZ));

        expect(registry.insert<gr::Graph>().has_value());
        const auto created = graph.emplaceBlock("gr::Graph", {}, registry);
        expect(fatal(created.has_value())) << [&] { return created ? std::string{} : created.error().message; };
        expect((*created)->graph() != nullptr);
        expect(eq(graph.blocks().size(), 1UZ));
    };

    "groupBlocks under a block type that is neither scheduler nor sub-graph is refused and leaves the graph as it was"_test = [] {
        gr::BlockRegistry registry;
        expect(registry.insert<Copy<float>>().has_value());
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& copy = graph.emplaceBlock<Copy<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, copy).has_value() && graph.connect<"out", "in">(copy, sink).has_value()) << fatal;

        const std::vector<std::string_view> uniqueNames   = {copy.unique_name.value()};
        const auto                          groupedBlocks = graph::findBlocks(graph, uniqueNames).value();
        const auto                          refused       = graph.groupBlocks(groupedBlocks, gr::meta::type_name<Copy<float>>(), registry);
        expect(!refused.has_value());
        expect(eq(graph.blocks().size(), 3UZ));
        expect(eq(graph.edges().size(), 2UZ));
    };

    "groupBlocks without a scheduler name groups into a plain sub-graph, and needs the registry to hold it"_test = [] {
        struct Grouping {
            bool        managed;
            std::size_t blocksOfGraph;
            std::size_t edgesOfGraph;
            std::size_t blocksOfSubGraph;
            std::size_t edgesOfSubGraph;
            std::size_t exportedInputs;
            std::size_t exportedOutputs;
            std::string exportedInput;
            std::string exportedOutput;
            bool        sourceFeedsSubGraph;
            bool        subGraphFeedsSink;
            bool        operator==(const Grouping&) const = default;
        };
        const auto groupInto = [](const gr::BlockRegistry& registry, std::string_view containerType) {
            Graph graph;
            auto& src  = graph.emplaceBlock<NullSource<float>>();
            auto& copy = graph.emplaceBlock<Copy<float>>();
            auto& sink = graph.emplaceBlock<NullSink<float>>();
            expect(graph.connect<"out", "in">(src, copy).has_value() && graph.connect<"out", "in">(copy, sink).has_value()) << fatal;
            const auto                          srcModel      = graph::findBlock(graph, src).value();
            const auto                          sinkModel     = graph::findBlock(graph, sink).value();
            const std::vector<std::string_view> uniqueNames   = {copy.unique_name.value()};
            const auto                          groupedBlocks = graph::findBlocks(graph, uniqueNames).value();
            const auto                          grouped       = graph.groupBlocks(groupedBlocks, containerType, registry);
            expect(fatal(grouped.has_value())) << [&] { return grouped ? std::string{} : grouped.error().message; };
            const std::shared_ptr<BlockModel>& subGraph = *grouped;
            const std::string                  in       = exportedPortName(subGraph->exportedInputPorts(), copy.unique_name.value(), "in");
            const std::string                  out      = exportedPortName(subGraph->exportedOutputPorts(), copy.unique_name.value(), "out");
            expect(subGraph->graph() != nullptr && subGraph->asSchedulerModel() == nullptr && subGraph->typeName() == "gr::Graph");
            return Grouping{subGraph->asSchedulerModel() != nullptr, graph.blocks().size(), graph.edges().size(), subGraph->blocks().size(), subGraph->edges().size(), subGraph->dynamicPortsSize(PortDirection::INPUT), subGraph->dynamicPortsSize(PortDirection::OUTPUT), in.substr(in.rfind('.') + 1UZ), out.substr(out.rfind('.') + 1UZ), hasEdge(graph, srcModel.get(), kAnyPortName, subGraph.get(), in), hasEdge(graph, subGraph.get(), out, sinkModel.get(), kAnyPortName)};
        };

        gr::BlockRegistry registry;
        expect(registry.insert<gr::Graph>().has_value());
        const Grouping byEmptyName = groupInto(registry, "");
        expect(byEmptyName == groupInto(registry, "gr::Graph")) << "an empty scheduler name is the plain gr::Graph";
        expect(!byEmptyName.managed && byEmptyName.sourceFeedsSubGraph && byEmptyName.subGraphFeedsSink);

        gr::BlockRegistry empty;
        for (const std::string_view containerType : {std::string_view{}, std::string_view{"gr::Graph"}}) {
            Graph graph;
            auto& src  = graph.emplaceBlock<NullSource<float>>();
            auto& copy = graph.emplaceBlock<Copy<float>>();
            expect(graph.connect<"out", "in">(src, copy).has_value()) << fatal;
            const std::vector<std::string_view> uniqueNames   = {copy.unique_name.value()};
            const auto                          groupedBlocks = graph::findBlocks(graph, uniqueNames).value();
            const auto                          refused       = graph.groupBlocks(groupedBlocks, containerType, empty);
            expect(!refused.has_value() && refused.error().message.contains("subgraph 'gr::Graph' is not registered"));
            expect(eq(graph.blocks().size(), 2UZ));
            expect(eq(graph.edges().size(), 1UZ));
        }

        Graph                               graph;
        auto&                               src           = graph.emplaceBlock<NullSource<float>>();
        const std::vector<std::string_view> uniqueNames   = {src.unique_name.value()};
        const auto                          groupedBlocks = graph::findBlocks(graph, uniqueNames).value();
        const auto                          unknown       = graph.groupBlocks(groupedBlocks, "does::not::Exist", registry);
        expect(!unknown.has_value() && unknown.error().message.contains("scheduler 'does::not::Exist' is not registered"));
    };
};

void testUngroupIsInverseOfGroup(std::string_view subGraphType) {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    Graph graph;
    auto& src   = graph.emplaceBlock<NullSource<float>>();
    auto& copy2 = graph.emplaceBlock<Copy<float>>();
    auto& copy3 = graph.emplaceBlock<Copy<float>>();
    auto& copy4 = graph.emplaceBlock<Copy<float>>();
    auto& sink  = graph.emplaceBlock<NullSink<float>>();
    expect(graph.connect<"out", "in">(src, copy2).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy2, copy3).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy3, copy4).has_value()) << fatal;
    expect(graph.connect<"out", "in">(copy4, sink).has_value()) << fatal;

    std::vector<const BlockModel*> originalBlockModels;
    std::ranges::transform(graph.blocks(), std::back_inserter(originalBlockModels), [](const auto& block) { return block.get(); });

    const std::vector<std::string_view> uniqueNamesOfGroupedBlocks = {copy2.unique_name.value(), copy3.unique_name.value(), copy4.unique_name.value()};
    const auto                          groupedBlocks              = graph::findBlocks(graph, uniqueNamesOfGroupedBlocks).value();
    const auto                          grouped                    = graph.groupBlocks(groupedBlocks, subGraphType);
    expect(grouped.has_value()) << [&] { return grouped ? std::string{} : grouped.error().message; } << fatal;

    std::shared_ptr<BlockModel> subGraph  = grouped.value();
    const auto                  ungrouped = graph.ungroupBlocks(std::move(subGraph));
    expect(ungrouped.has_value()) << [&] { return ungrouped ? std::string{} : ungrouped.error().message; } << fatal;

    expect(eq(graph.blocks().size(), 5UZ)) << "grouping followed by ungrouping restores the original block count";
    for (const BlockModel* original : originalBlockModels) {
        expect(std::ranges::any_of(graph.blocks(), [original](const auto& block) { return block.get() == original; })) << "every original block is back in the root graph";
    }
    expect(std::ranges::all_of(graph.blocks(), [](const auto& block) { return block->blockCategory() == block::Category::NormalBlock; })) << "no subgraph block remains";

    const auto srcModel   = graph::findBlock(graph, src).value();
    const auto copy2Model = graph::findBlock(graph, copy2).value();
    const auto copy3Model = graph::findBlock(graph, copy3).value();
    const auto copy4Model = graph::findBlock(graph, copy4).value();
    const auto sinkModel  = graph::findBlock(graph, sink).value();

    expect(eq(graph.edges().size(), 4UZ));
    expect(hasEdge(graph, srcModel.get(), kAnyPortName, copy2Model.get(), "in")) << "boundary edge into the group is restored";
    expect(hasEdge(graph, copy2Model.get(), kAnyPortName, copy3Model.get(), kAnyPortName)) << "edge internal to the group is restored";
    expect(hasEdge(graph, copy3Model.get(), kAnyPortName, copy4Model.get(), kAnyPortName)) << "edge internal to the group is restored";
    expect(hasEdge(graph, copy4Model.get(), "out", sinkModel.get(), kAnyPortName)) << "boundary edge out of the group is restored";

    expect(graph.connectPendingEdges());
    expect(std::ranges::all_of(graph.edges(), [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; }));
}

const boost::ut::suite<"Graph::ungroupBlocks"> _ungroupBlocks = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    std::ignore = gr::globalBlockRegistry().insert<gr::Graph>();

    "ungrouping a subgraph with a single block leaves just that block"_test = [] {
        Graph graph;

        Graph subGraphContents;
        auto& copy                                 = subGraphContents.emplaceBlock<Copy<float>>();
        std::ignore                                = copy;
        const std::shared_ptr<BlockModel> subGraph = graph.addBlock(std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));

        expect(eq(graph.blocks().size(), 1UZ)) << "root graph contains only the subgraph node" << fatal;
        expect(eq(subGraph->blocks().size(), 1UZ)) << fatal;
        const BlockModel* originalCopyModel = subGraph->blocks()[0UZ].get();

        std::shared_ptr<BlockModel> target    = subGraph;
        const auto                  ungrouped = graph.ungroupBlocks(std::move(target));
        expect(ungrouped.has_value()) << [&] { return ungrouped ? std::string{} : ungrouped.error().message; } << fatal;

        expect(eq(graph.blocks().size(), 1UZ)) << "root graph contains only the block that was in the subgraph" << fatal;
        expect(graph.blocks()[0UZ].get() == originalCopyModel) << "the block is moved, not copied";
        expect(eq(graph.edges().size(), 0UZ));
        expect(!graph::findBlock(graph, subGraph).has_value()) << "the subgraph node itself is removed";
        expect(eq(subGraph->blocks().size(), 0UZ)) << "the subgraph is emptied";
    };

    "ungrouping resolves exported port names to the correct inner blocks"_test = [] {
        Graph graph;
        auto& src1 = graph.emplaceBlock<NullSource<float>>();
        auto& src2 = graph.emplaceBlock<NullSource<float>>();

        Graph subGraphContents;
        auto& sink1 = subGraphContents.emplaceBlock<NullSink<float>>();
        auto& sink2 = subGraphContents.emplaceBlock<NullSink<float>>();

        const std::shared_ptr<BlockModel> subGraph = graph.addBlock(std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
        expect(subGraph->exportPort(true, sink1.unique_name, PortDirection::INPUT, "in", "sink1_in").has_value()) << fatal;
        expect(subGraph->exportPort(true, sink2.unique_name, PortDirection::INPUT, "in", "sink2_in").has_value()) << fatal;

        const auto src1Model  = graph::findBlock(graph, src1).value();
        const auto src2Model  = graph::findBlock(graph, src2).value();
        const auto sink1Model = graph::findBlock(*subGraph->graph(), sink1).value();
        const auto sink2Model = graph::findBlock(*subGraph->graph(), sink2).value();

        expect(graph.connect(src1Model, PortDefinition("out"), subGraph, PortDefinition("sink1_in")).has_value()) << fatal;
        expect(graph.connect(src2Model, PortDefinition("out"), subGraph, PortDefinition("sink2_in")).has_value()) << fatal;

        std::shared_ptr<BlockModel> target    = subGraph;
        const auto                  ungrouped = graph.ungroupBlocks(std::move(target));
        expect(ungrouped.has_value()) << [&] { return ungrouped ? std::string{} : ungrouped.error().message; } << fatal;

        expect(eq(graph.blocks().size(), 4UZ)) << "root graph contains both sources and both sinks";
        expect(eq(graph.edges().size(), 2UZ));
        expect(hasEdge(graph, src1Model.get(), "out", sink1Model.get(), "in")) << "the port exported as 'sink1_in' resolves to the input of the first sink";
        expect(hasEdge(graph, src2Model.get(), "out", sink2Model.get(), "in")) << "the port exported as 'sink2_in' resolves to the input of the second sink";
        expect(!hasEdge(graph, src1Model.get(), kAnyPortName, sink2Model.get(), kAnyPortName)) << "sources are not cross-connected";
        expect(!hasEdge(graph, src2Model.get(), kAnyPortName, sink1Model.get(), kAnyPortName)) << "sources are not cross-connected";

        expect(graph.connectPendingEdges());
        expect(std::ranges::all_of(graph.edges(), [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; }));
    };

    "ungrouping preserves edges between blocks of the subgraph"_test = [] {
        Graph graph;

        Graph subGraphContents;
        auto& copy1 = subGraphContents.emplaceBlock<Copy<float>>();
        auto& copy2 = subGraphContents.emplaceBlock<Copy<float>>();
        expect(subGraphContents.connect<"out", "in">(copy1, copy2).has_value()) << fatal;

        const std::shared_ptr<BlockModel> subGraph   = graph.addBlock(std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
        const auto                        copy1Model = graph::findBlock(*subGraph->graph(), copy1).value();
        const auto                        copy2Model = graph::findBlock(*subGraph->graph(), copy2).value();
        expect(eq(subGraph->edges().size(), 1UZ)) << fatal;

        std::shared_ptr<BlockModel> target    = subGraph;
        const auto                  ungrouped = graph.ungroupBlocks(std::move(target));
        expect(ungrouped.has_value()) << [&] { return ungrouped ? std::string{} : ungrouped.error().message; } << fatal;

        expect(eq(graph.blocks().size(), 2UZ));
        expect(eq(graph.edges().size(), 1UZ)) << "the edge between the subgraph's blocks moves into the root graph" << fatal;
        expect(hasEdge(graph, copy1Model.get(), kAnyPortName, copy2Model.get(), kAnyPortName)) << "the internal edge still connects the same blocks";
        expect(eq(subGraph->edges().size(), 0UZ));

        expect(graph.connectPendingEdges());
        expect(std::ranges::all_of(graph.edges(), [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; }));
    };

    "ungrouping is the inverse of grouping, unmanaged gr::Graph"_test = [] { testUngroupIsInverseOfGroup("gr::Graph"); };
    "ungrouping is the inverse of grouping, managed scheduler"_test   = [] {
        if (!managedSchedulerAvailable()) {
            return;
        }
        testUngroupIsInverseOfGroup(registeredSimpleSchedulerType());
    };
};

} // namespace group_blocks_test

namespace shared_ring_test {
struct SharedRing : gr::StreamBufferType<gr::CircularBuffer<float, std::dynamic_extent, gr::ProducerType::Multi>> {};

struct SharedSource : gr::Block<SharedSource> {
    gr::Port<float, gr::PortType::STREAM, gr::PortDirection::OUTPUT, SharedRing> out;
    GR_MAKE_REFLECTABLE(SharedSource, out);
    gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        outSpan.publish(0UZ);
        return gr::work::Status::OK;
    }
};

struct SharedSink : gr::Block<SharedSink> {
    gr::Port<float, gr::PortType::STREAM, gr::PortDirection::INPUT, SharedRing> in;
    GR_MAKE_REFLECTABLE(SharedSink, in);
    gr::work::Status processBulk(gr::InputSpanLike auto& inSpan) {
        std::ignore = inSpan.consume(inSpan.size());
        return gr::work::Status::OK;
    }
};
} // namespace shared_ring_test

const boost::ut::suite<"Graph shared-ring edges"> _sharedRingEdges = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace shared_ring_test;

    "a second source joins the ring the first edge sized"_test = [] {
        Graph graph;
        auto& first  = graph.emplaceBlock<SharedSource>();
        auto& second = graph.emplaceBlock<SharedSource>();
        auto& sink   = graph.emplaceBlock<SharedSink>();

        expect(graph.connect<"out", "in">(first, sink, {.minBufferSize = 8192UZ}).has_value());
        expect(graph.connect<"out", "in">(second, sink, {.minBufferSize = 65536UZ}).has_value());
        expect(graph.connectPendingEdges());

        expect(eq(sink.in.buffer().streamBuffer.n_writers(), 2UZ)) << "both sources write the one ring";
        expect(eq(first.out.bufferIdentity(), second.out.bufferIdentity())) << "and it is the same ring";
        expect(ge(sink.in.bufferSize(), 8192UZ)) << "sized by the edge that brought the ring into being";
    };
};

const boost::ut::suite<"removing specific edges with removeEdgeBySourceAndDestinationPorts()"> _specificEdgeRemoval = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace shared_ring_test;

    static constexpr std::size_t kSamples = 4UZ;

    const auto publishSamples = [](auto& outputPort, std::size_t nSamples) {
        auto samples = outputPort.streamWriter().template reserve<SpanReleasePolicy::ProcessAll>(nSamples);
        std::ranges::fill(samples, 1.f);
        samples.publish(nSamples);
    };

    const auto expectRemoved = [](const std::expected<void, Error>& result) { expect(result.has_value()) << [&result] { return result ? std::string{} : result.error().message; } << fatal; };

    "removing a single edge from a multiproducing output port doesn't affect the other sibling edges"_test = [&publishSamples, &expectRemoved] {
        Graph              graph;
        NullSource<float>& src          = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   removed      = graph.emplaceBlock<NullSink<float>>();
        NullSink<float>&   sibling      = graph.emplaceBlock<NullSink<float>>();
        NullSource<float>& unrelatedSrc = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   unrelatedSnk = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, removed).has_value());
        expect(graph.connect<"out", "in">(src, sibling).has_value());
        expect(graph.connect<"out", "in">(unrelatedSrc, unrelatedSnk).has_value());
        expect(graph.connectPendingEdges()) << fatal;

        expectRemoved(graph.removeEdgeBySourceAndDestinationPorts(src.unique_name.value(), "out", removed.unique_name.value(), "in"));

        expect(eq(graph.edges().size(), 2UZ)) << "only one edge should have been removed";
        expect(!removed.in.isConnected());
        expect(eq(src.out.nReaders(), 1UZ)) << "the ringbuffer should recognize that it has one less reader";
        publishSamples(src.out, kSamples);
        publishSamples(unrelatedSrc.out, kSamples);
        expect(eq(sibling.in.streamReader().available(), kSamples)) << "sibling edge should still function for transferring data";
        expect(eq(unrelatedSnk.in.streamReader().available(), kSamples)) << "the unrelated edge elsewhere in the graph was not affected";
    };

    "removing a single edge from a multiproducing output port doesn't affect the other sibling edges (SharedRing version)"_test = [&publishSamples, &expectRemoved] {
        Graph         graph;
        SharedSource& src     = graph.emplaceBlock<SharedSource>();
        SharedSink&   removed = graph.emplaceBlock<SharedSink>();
        SharedSink&   kept    = graph.emplaceBlock<SharedSink>();
        expect(graph.connect<"out", "in">(src, removed).has_value());
        expect(graph.connect<"out", "in">(src, kept).has_value());
        expect(graph.connectPendingEdges()) << fatal;
        expect(eq(src.out.nReaders(), 2UZ));

        expectRemoved(graph.removeEdgeBySourceAndDestinationPorts(src.unique_name.value(), "out", removed.unique_name.value(), "in"));

        expect(eq(graph.edges().size(), 1UZ));
        expect(!removed.in.isConnected());
        expect(eq(src.out.nReaders(), 1UZ));
        publishSamples(src.out, kSamples);
        expect(eq(kept.in.streamReader().available(), kSamples)) << "the edge that wasn't removed can still transfer data";
    };

    "removeEdgeBySourceAndDestinationPorts() with invalid port or block names"_test = [&publishSamples] {
        Graph              graph;
        NullSource<float>& src1 = graph.emplaceBlock<NullSource<float>>();
        NullSource<float>& src2 = graph.emplaceBlock<NullSource<float>>();
        NullSink<float>&   snk1 = graph.emplaceBlock<NullSink<float>>();
        NullSink<float>&   snk2 = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src1, snk1).has_value());
        expect(graph.connect<"out", "in">(src2, snk2).has_value());
        expect(graph.connectPendingEdges()) << fatal;

        expect(!graph.removeEdgeBySourceAndDestinationPorts(src1.unique_name.value(), "out", snk2.unique_name.value(), "in").has_value());
        expect(!graph.removeEdgeBySourceAndDestinationPorts("unknown_block", "out", snk1.unique_name.value(), "in").has_value());
        expect(!graph.removeEdgeBySourceAndDestinationPorts(src1.unique_name.value(), "unknown_port", snk1.unique_name.value(), "in").has_value());
        expect(!graph.removeEdgeBySourceAndDestinationPorts(src1.unique_name.value(), "out", snk1.unique_name.value(), "unknown_port").has_value());

        expect(eq(graph.edges().size(), 2UZ)) << "none of the actual edges were modified by the invalid requests";
        expect(eq(src1.out.nReaders(), 1UZ) && eq(src2.out.nReaders(), 1UZ));
        publishSamples(src2.out, kSamples);
        expect(eq(snk2.in.streamReader().available(), kSamples));
    };

    "removeEdgeBySourceAndDestinationPorts() with valid ports and shared buffer identify but nonexistent edge"_test = [&publishSamples] {
        Graph         graph;
        SharedSource& src1 = graph.emplaceBlock<SharedSource>();
        SharedSource& src2 = graph.emplaceBlock<SharedSource>();
        SharedSink&   snk1 = graph.emplaceBlock<SharedSink>();
        SharedSink&   snk2 = graph.emplaceBlock<SharedSink>();
        expect(graph.connect<"out", "in">(src1, snk1).has_value());
        expect(graph.connect<"out", "in">(src2, snk2).has_value());
        expect(graph.connectPendingEdges()) << fatal;

        expect(!graph.removeEdgeBySourceAndDestinationPorts(src1.unique_name.value(), "out", snk2.unique_name.value(), "in").has_value());

        expect(eq(graph.edges().size(), 2UZ));
        publishSamples(src1.out, kSamples);
        publishSamples(src2.out, kSamples);
        expect(eq(snk1.in.streamReader().available(), kSamples));
        expect(eq(snk2.in.streamReader().available(), kSamples));
    };

    "using removeEdgeBySourceAndDestinationPorts() to remove a specific edge connected into a multiconsuming input"_test = [&publishSamples, &expectRemoved] {
        Graph         graph;
        SharedSource& removed = graph.emplaceBlock<SharedSource>();
        SharedSource& kept    = graph.emplaceBlock<SharedSource>();
        SharedSink&   sink    = graph.emplaceBlock<SharedSink>();
        expect(graph.connect<"out", "in">(removed, sink).has_value());
        expect(graph.connect<"out", "in">(kept, sink).has_value());
        expect(graph.connectPendingEdges()) << fatal;
        expect(eq(sink.in.nWriters(), 2UZ));

        expectRemoved(graph.removeEdgeBySourceAndDestinationPorts(removed.unique_name.value(), "out", sink.unique_name.value(), "in"));

        expect(eq(graph.edges().size(), 1UZ));
        expect(!removed.out.isConnected()) << "the source block's output port should see that it has no readers";
        expect(eq(sink.in.nWriters(), 1UZ)) << "the shared desination block's input port should still see it has one reader";
        publishSamples(kept.out, kSamples);
        expect(eq(sink.in.streamReader().available(), kSamples)) << "the edge that wasn't removed still works to transfer data";
    };

    "using removeEdgeBySourceAndDestinationPorts() to disconnect one specific edge between multiple blocks all reading off of one SharedRing"_test = [&publishSamples, &expectRemoved] {
        Graph         graph;
        SharedSource& src1 = graph.emplaceBlock<SharedSource>();
        SharedSource& src2 = graph.emplaceBlock<SharedSource>();
        SharedSink&   snk1 = graph.emplaceBlock<SharedSink>();
        SharedSink&   snk2 = graph.emplaceBlock<SharedSink>();
        expect(graph.connect<"out", "in">(src1, snk1).has_value());
        expect(graph.connect<"out", "in">(src1, snk2).has_value());
        expect(graph.connect<"out", "in">(src2, snk2).has_value());
        expect(graph.connectPendingEdges()) << fatal;
        expect(eq(snk1.in.bufferIdentity(), snk2.in.bufferIdentity())) << "the readers are using the same SharedRing" << fatal;

        expectRemoved(graph.removeEdgeBySourceAndDestinationPorts(src1.unique_name.value(), "out", snk2.unique_name.value(), "in"));

        expect(eq(graph.edges().size(), 2UZ));
        expect(neq(snk1.in.bufferIdentity(), snk2.in.bufferIdentity())) << "the connections between src1->snk1 and src2->snk2 are no longer sharing a ring since they don't have a common input edge";
        expect(eq(snk1.in.nWriters(), 1UZ) && eq(snk2.in.nWriters(), 1UZ));

        publishSamples(src1.out, kSamples);
        expect(eq(snk1.in.streamReader().available(), kSamples)) << "src1->snk1 still transfers data";
        expect(eq(snk2.in.streamReader().available(), 0UZ)) << "src1->snk2 is functionally disconnected";

        publishSamples(src2.out, 2UZ * kSamples);
        expect(eq(snk2.in.streamReader().available(), 2UZ * kSamples)) << "src2->snk2 still transfers data";
        expect(eq(snk1.in.streamReader().available(), kSamples)) << "src2->snk1 is (still) functionally disconnected";
    };
};

const boost::ut::suite<"Graph edge supersession"> _edgeSupersession = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "a later source into one stream input removes the edge it displaces"_test = [] {
        Graph graph;
        auto& src   = graph.emplaceBlock<NullSource<float>>();
        auto& relay = graph.emplaceBlock<Copy<float>>();
        auto& sink  = graph.emplaceBlock<NullSink<float>>();

        expect(graph.connect<"out", "in">(src, sink).has_value());
        expect(graph.connect<"out", "in">(src, relay).has_value());
        expect(graph.connect<"out", "in">(relay, sink).has_value());
        expect(eq(graph.edges().size(), 3UZ)) << "all three edges are staged before connecting";

        graph.connectPendingEdges();

        expect(eq(graph.edges().size(), 2UZ)) << "the direct edge lost the input to the relay and must not linger";
        expect(eq(src.out.nReaders(), 1UZ)) << "the displaced source keeps only its remaining reader";
        expect(eq(relay.out.nReaders(), 1UZ)) << "the input now reads from the source that displaced the other";
        for (const auto& edge : graph.edges()) {
            expect(edge.state() == Edge::EdgeState::Connected) << "every surviving edge carries data";
        }
    };
};

namespace ring_release_test {
struct OutstandingBytesResource : std::pmr::memory_resource {
    std::size_t outstandingBytes = 0UZ;

    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        outstandingBytes += bytes;
        return std::pmr::new_delete_resource()->allocate(bytes, alignment);
    }
    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        outstandingBytes -= bytes;
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
};

[[nodiscard]] gr::EdgeParameters edgeIn(OutstandingBytesResource& resource) { return {.dataResource = &resource, .tagResource = &resource}; }
} // namespace ring_release_test

const boost::ut::suite<"Graph ring release"> _ringRelease = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace ring_release_test;

    "removing a source releases the edge's ring although the sink lives"_test = [] {
        OutstandingBytesResource resource;
        Graph                    graph;
        auto&                    src  = graph.emplaceBlock<NullSource<float>>();
        auto&                    sink = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, sink, edgeIn(resource)).has_value());
        expect(graph.connectPendingEdges()) << fatal;
        expect(gt(resource.outstandingBytes, 0UZ)) << "the edge's ring comes from its resource";

        auto removed = graph.removeBlockByName(src.unique_name.value());
        expect(fatal(removed.has_value()));
        expect(!sink.in.isConnected());
        removed = std::unexpected(Error{"dropped"});

        expect(eq(resource.outstandingBytes, 0UZ)) << "the sink must not keep the ring";
    };

    "destroying a graph releases the rings although the test still holds both blocks"_test = [] {
        OutstandingBytesResource    resource;
        std::shared_ptr<BlockModel> heldSource;
        std::shared_ptr<BlockModel> heldSink;
        {
            Graph graph;
            auto& src  = graph.emplaceBlock<NullSource<float>>();
            auto& sink = graph.emplaceBlock<NullSink<float>>();
            heldSource = *graph::findBlock(graph, src);
            heldSink   = *graph::findBlock(graph, sink);
            expect(graph.connect<"out", "in">(src, sink, edgeIn(resource)).has_value());
            expect(graph.connectPendingEdges()) << fatal;
            expect(gt(resource.outstandingBytes, 0UZ));
        }
        expect(eq(resource.outstandingBytes, 0UZ)) << "the held blocks must not keep the ring";
    };

    "removing one source of a bus releases its ring and connects the other edge again"_test = [] {
        OutstandingBytesResource firstResource;
        OutstandingBytesResource secondResource;
        Graph                    graph;
        auto&                    first  = graph.emplaceBlock<EventEmitter>();
        auto&                    second = graph.emplaceBlock<EventEmitter>();
        auto&                    sink   = graph.emplaceBlock<EventCollector>();
        expect(graph.connect<"out", "in">(first, sink, edgeIn(firstResource)).has_value());
        expect(graph.connect<"out", "in">(second, sink, edgeIn(secondResource)).has_value());
        expect(graph.connectPendingEdges()) << fatal;
        expect(eq(sink.in.nWriters(), 2UZ)) << "both sources write into one ring";

        auto removed = graph.removeBlockByName(first.unique_name.value());
        expect(fatal(removed.has_value()));

        expect(eq(firstResource.outstandingBytes, 0UZ)) << "the ring of the removed edge is gone";
        expect(eq(graph.edges().size(), 1UZ));
        expect(graph.edges().front().state() == Edge::EdgeState::Connected) << "the remaining edge is connected again";
        expect(eq(sink.in.nWriters(), 1UZ));
        expect(gt(secondResource.outstandingBytes, 0UZ)) << "its ring comes from its own resource";
    };

    "a flatten() temporary leaves every edge of the live graph connected"_test = [] {
        Graph graph;
        auto& src  = graph.emplaceBlock<NullSource<float>>();
        auto& sink = graph.emplaceBlock<NullSink<float>>();
        expect(graph.connect<"out", "in">(src, sink).has_value());
        expect(graph.connectPendingEdges()) << fatal;

        {
            const Graph flat = graph::flatten(graph);
            expect(eq(flat.edges().size(), 1UZ));
        }

        expect(eq(graph.edges().size(), 1UZ));
        for (const Edge& edge : graph.edges()) {
            expect(edge.state() == Edge::EdgeState::Connected);
        }
        expect(src.out.isConnected() && sink.in.isConnected());
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
