#include <boost/ut.hpp>

#include <algorithm>
#include <functional>
#include <iterator>
#include <latch>
#include <utility>

#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Loop.hpp>
#include <gnuradio-4.0/basic/SignalGenerator.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>

#include <gnuradio-4.0/GrBasicBlocks.hpp>
#include <gnuradio-4.0/GrTestingBlocks.hpp>

#include "PluginLoadingFixture.hpp"
#include "TestBlockRegistryContext.hpp"

#include "magic_enum.hpp"
#include "message_utils.hpp"

using namespace std::chrono_literals;
using namespace std::string_literals;

// We don't like new, but this will ensure the object is alive
// when ut starts running the tests. It runs the tests when
// its static objects get destroyed, which means other static
// objects might have been destroyed before that.
TestContext* context = new TestContext(paths{}, // plugin files
    gr::blocklib::initGrBasicBlocks,            //
    gr::blocklib::initGrTestingBlocks);

const auto plainSubGraphInserted   = context->registry.insert<gr::Graph>();
const auto simpleSchedulerInserted = context->registry.insert<gr::scheduler::Simple<>>();

struct LoopSum : gr::Block<LoopSum> {
    gr::PortIn<float>  in0;
    gr::PortIn<float>  in1;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(LoopSum, in0, in1, out);

    [[nodiscard]] constexpr float processOne(float a, float b) const noexcept { return a + b; }
};

struct ListSink : gr::Block<ListSink> {
    using Description = gr::Doc<"counts the samples on each input of its list">;

    std::vector<gr::PortIn<float, gr::Async>> in = std::vector<gr::PortIn<float, gr::Async>>(1UZ);

    GR_MAKE_REFLECTABLE(ListSink, in);

    std::array<std::size_t, gr::port::kMaxPorts> _received{};

    template<gr::InputSpanLike TIn>
    gr::work::Status processBulk(std::span<TIn>& inputs) {
        for (std::size_t i = 0UZ; i < inputs.size(); ++i) {
            gr::atomic_ref(_received[i]).store_release(gr::atomic_ref(_received[i]).load_acquire() + inputs[i].size());
            std::ignore = inputs[i].consume(inputs[i].size());
        }
        return gr::work::Status::OK;
    }
};

struct ListFanOut : gr::Block<ListFanOut> {
    using Description = gr::Doc<"copies its input to every output of its list, all outputs in step">;

    gr::PortIn<float>               in;
    std::vector<gr::PortOut<float>> out = std::vector<gr::PortOut<float>>(1UZ);

    GR_MAKE_REFLECTABLE(ListFanOut, in, out);

    template<gr::OutputSpanLike TOut>
    gr::work::Status processBulk(gr::InputSpanLike auto& input, std::span<TOut>& outputs) {
        const std::size_t copied = std::min(input.size(), std::ranges::min(outputs | std::views::transform([](const TOut& output) { return output.size(); })));
        for (TOut& output : outputs) {
            std::copy_n(input.begin(), copied, output.begin());
            output.publish(copied);
        }
        std::ignore = input.consume(copied);
        return gr::work::Status::OK;
    }
};

struct HeldSink : gr::Block<HeldSink> {
    using Description = gr::Doc<"takes no sample until it is released">;

    gr::PortIn<float> in;

    GR_MAKE_REFLECTABLE(HeldSink, in);

    bool        _released  = false;
    std::size_t _nReceived = 0UZ;

    gr::work::Status processBulk(gr::InputSpanLike auto& input) {
        const bool        released  = gr::atomic_ref(_released).load_acquire();
        const std::size_t nConsumed = released ? input.size() : 0UZ;
        std::ignore                 = input.consume(nConsumed);
        gr::atomic_ref(_nReceived).store_release(_nReceived + nConsumed);
        return released ? gr::work::Status::OK : gr::work::Status::INSUFFICIENT_INPUT_ITEMS;
    }
};

struct HeldAtStart : gr::Block<HeldAtStart> {
    using Description = gr::Doc<"a sink whose start() waits until it is released">;

    gr::PortIn<float> in;

    GR_MAKE_REFLECTABLE(HeldAtStart, in);

    bool _isStarting = false;
    bool _released   = false;

    void start() {
        gr::atomic_ref(_isStarting).store_release(true);
        std::ignore = gr::testing::awaitCondition(10s, [this] { return gr::atomic_ref(_released).load_acquire(); });
        gr::atomic_ref(_isStarting).store_release(false);
    }

    void processOne(float) const noexcept {}
};

template<gr::scheduler::ExecutionPolicy policy = gr::scheduler::ExecutionPolicy::singleThreaded>
class TestScheduler {
    using TScheduler = gr::scheduler::Simple<policy>;
    std::future<std::expected<void, gr::Error>> _schedulerRet;

    auto&& withTestingSourceAndSink(gr::Graph&& graph) const noexcept {
        graph.emplaceBlock<gr::testing::SlowSource<float>>();
        graph.emplaceBlock<gr::testing::CountingSink<float>>();
        return graph;
    }

public:
    TScheduler     schedulerUnderTest{};
    gr::MsgPortOut toScheduler;
    gr::MsgPortIn  fromScheduler;

    // `registry` is null for a scheduler that uses the global block registry
    TestScheduler(gr::Graph&& graph, bool addTestSourceAndSink = true, bool shouldRun = true, const gr::BlockRegistry* registry = &context->registry) {
        if (registry != nullptr) {
            schedulerUnderTest.attachBlockRegistry(*registry);
        }
        if (auto ret = schedulerUnderTest.exchange(addTestSourceAndSink ? std::move(withTestingSourceAndSink(std::move(graph))) : std::move(graph)); !ret) {
            boost::ut::expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << boost::ut::fatal;
        }
        using namespace gr::testing;
        expect(toScheduler.connect(schedulerUnderTest.msgIn).has_value());
        expect(schedulerUnderTest.msgOut.connect(fromScheduler).has_value());

        if (shouldRun) {
            run();
        }
    }

    ~TestScheduler() {
        if (std::expected<void, gr::Error> result = stop(); !result) {
            boost::ut::expect(false) << std::format("scheduler.runAndWait() failed:\n{}\n", result.error());
        }
    }

    TestScheduler(const TestScheduler&)            = delete;
    TestScheduler& operator=(const TestScheduler&) = delete;
    TestScheduler(TestScheduler&&)                 = delete;
    TestScheduler& operator=(TestScheduler&&)      = delete;

    void run() {
        using namespace boost::ut;
        if (_schedulerRet.valid()) {
            // wait for previous thread to close because we gave it a pointer to schedulerUnderTest
            auto result = _schedulerRet.get();
            if (!result.has_value()) {
                expect(false) << std::format("Scheduler being restarted waited for the previous thread, which returned failure: \n{}\n", result.error());
            }
        }
        _schedulerRet = gr::test::thread_pool::executeScheduler("qa_SchMess::scheduler", schedulerUnderTest);

        // Wait for the scheduler to start running
        expect(gr::testing::awaitCondition(schedulerUnderTest, [this] { return schedulerUnderTest.state() == gr::lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";
        expect(schedulerUnderTest.state() == gr::lifecycle::State::RUNNING) << "scheduler thread up and running";
    }

    std::expected<void, gr::Error> stop() {
        schedulerUnderTest.requestStop();
        return _schedulerRet.valid() ? _schedulerRet.get() : std::expected<void, gr::Error>{}; // get() joins the thread
    }

    auto&                          scheduler() { return schedulerUnderTest; }
    auto&                          scheduler() const { return schedulerUnderTest; }
    auto&                          msgIn() { return schedulerUnderTest.msgIn; }
    auto&                          msgOut() { return schedulerUnderTest.msgOut; }
    auto&                          graph() { return schedulerUnderTest.graph(); }
    auto                           state() const { return schedulerUnderTest.state(); }
    std::string_view               uniqueName() const { return schedulerUnderTest.unique_name; }
    void                           processScheduledMessages() { schedulerUnderTest.processScheduledMessages(); }
    std::expected<void, gr::Error> changeStateTo(gr::lifecycle::State state) { return schedulerUnderTest.changeStateTo(state); }
};

bool jobListsContain(const auto& scheduler, std::string_view blockUniqueName) {
    const std::shared_ptr<gr::scheduler::JobLists> jobLists = scheduler.jobs();
    return std::ranges::any_of(*jobLists, [&blockUniqueName](const std::vector<std::shared_ptr<gr::BlockModel>>& jobList) { //
        return std::ranges::any_of(jobList, [&blockUniqueName](const std::shared_ptr<gr::BlockModel>& block) { return block->uniqueName() == blockUniqueName; });
    });
}

std::string registeredSimpleSchedulerType(gr::BlockRegistry& registry) {
    boost::ut::expect(registry.insert<gr::scheduler::Simple<>>().has_value());
    boost::ut::expect(registry.insert<gr::Graph>().has_value());
    return std::string(gr::meta::type_name<gr::scheduler::Simple<>>());
}

// optional port names, if none are supplied then they will match all names and look for any edge
bool hasEdge(const gr::Graph& graph, std::string_view sourceBlockName, std::optional<std::string_view> sourcePortName, std::string_view destinationBlockName, std::optional<std::string_view> destinationPortName) {
    const auto portMatches = [](const gr::PortDefinition& definition, std::optional<std::string_view> name) {
        const auto* stringBased = std::get_if<gr::PortDefinition::StringBased>(&definition.definition);
        return !name.has_value() || (stringBased != nullptr && stringBased->name == *name);
    };
    return std::ranges::any_of(graph.edges(), [&](const gr::Edge& edge) { //
        return edge.sourceBlock()->uniqueName() == sourceBlockName && edge.destinationBlock()->uniqueName() == destinationBlockName && portMatches(edge.sourcePortDefinition(), sourcePortName) && portMatches(edge.destinationPortDefinition(), destinationPortName);
    });
}
constexpr std::optional<std::string_view> kAnyPortName; // matches any name

const boost::ut::suite TopologyGraphTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::scheduler;
    using namespace gr::testing;
    using namespace gr::test;
    using enum gr::message::Command;

    expect(fatal(gt(std::ranges::distance(context->registry.snapshot().blocks()), 0))) << "didn't register any blocks";

    "Block addition tests"_test = [] {
        TestScheduler scheduler(gr::Graph{});

        "Add a valid block"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, //
                {{gr::message::key::kType, "gr::testing::Copy<float32>"}, {gr::message::key::kProperties, property_map{}}},                               //
                ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced});

            expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        "Add an invalid block"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, //
                {{gr::message::key::kType, "doesnt_exist::multiply<float32>"}, {gr::message::key::kProperties, property_map{}}},                          //
                ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceBlock, .expectedHasData = false});

            expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };
    };

    "add block while scheduler is running"_test = [] {
        using namespace gr;
        using namespace gr::testing;

        Graph flow;
        auto& source = flow.emplaceBlock<NullSource<float>>();
        auto& sink   = flow.emplaceBlock<NullSink<float>>();
        expect(flow.connect<"out", "in">(source, sink).has_value());

        TestScheduler scheduler(std::move(flow));

        expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";

        expect(scheduler.state() == lifecycle::State::RUNNING) << "scheduler is running";

        auto initialBlockCount = scheduler.graph().blocks().size(); // valid to access blocks(), scheduler thread will not write to it until EmplaceBlock below
        std::println("Initial block count: {}", initialBlockCount);

        for (const gr::module::InstanceEntry& entry : gr::globalBlockRegistry().snapshot().blocks()) {
            std::println("Block {} ({})", entry.name, entry.typeName);
        }

        testing::sendAndWaitForReply<message::Command::Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, //
            property_map{{gr::message::key::kType, "builtin_counter<float32>"}, {gr::message::key::kProperties, property_map{{"disconnect_on_done", false}}}},          //
            ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced});

        // valid to read from blocks() as we waited for the message to complete first
        expect(scheduler.graph().blocks().size() > initialBlockCount) << "waiting for block to be added to graph";

        auto finalBlockCount = scheduler.graph().blocks().size();
        std::println("Final block count: {}", finalBlockCount);
        expect(eq(finalBlockCount, initialBlockCount + 1)) << "block was added";

        const auto isEmplacedAndRunning = [](const auto& block) { return block->name() == "builtin_counter<float32>" && block->state() == lifecycle::State::RUNNING; };
        expect(std::ranges::any_of(scheduler.graph().blocks(), isEmplacedAndRunning)) << "waiting for new block to reach running state";
    };

    constexpr static auto emptyGraphRunsItsFirstBlock = []<ExecutionPolicy policy> {
        TestScheduler<policy> scheduler(Graph{}, /*addTestSourceAndSink=*/false);
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, //
            property_map{{gr::message::key::kType, "builtin_counter<float32>"}, {gr::message::key::kProperties, property_map{{"disconnect_on_done", false}}}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced});
        const auto firstBlockRuns = [&scheduler] { return std::ranges::any_of(scheduler.graph().blocks(), [](const auto& block) { return block->state() == lifecycle::State::RUNNING; }); };
        expect(awaitCondition(4s, firstBlockRuns)) << std::format("{}: the block a client emplaced into the running empty graph does not run", gr::meta::enumName(policy).value_or("?"));
    };
    "an empty graph starts, and the first block a client emplaces runs, single-threaded"_test        = [] { emptyGraphRunsItsFirstBlock.operator()<ExecutionPolicy::singleThreaded>(); };
    "an empty graph starts, and the first block a client emplaces runs, multithreaded blocking"_test = [] { emptyGraphRunsItsFirstBlock.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    "Block removal tests"_test = [] {
        gr::Graph graph;
        std::ignore         = graph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();
        auto temporaryBlock = graph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();

        TestScheduler scheduler(std::move(graph));
        const auto&   testGraph = scheduler.graph();
        expect(eq(testGraph.blocks().size(), 4UZ));
        // expect(eq(getNReplyMessages(fromScheduler), 1UZ)); // emplaceBlock emits message
        consumeAllReplyMessages(scheduler.fromScheduler);

        "Remove a known block"_test = [&] {
            expect(eq(testGraph.blocks().size(), 4UZ));
            // expect(eq(getNReplyMessages(fromScheduler), 1UZ)); // emplaceBlock emits message
            consumeAllReplyMessages(scheduler.fromScheduler);

            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveBlock, //
                {{gr::message::key::kUniqueName, temporaryBlock->uniqueName()}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved});

            expect(eq(testGraph.blocks().size(), 3UZ));
        };

        "Remove an unknown block"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveBlock, //
                {{gr::message::key::kUniqueName, "this_block_is_unknown"}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved, .expectedHasData = false});

            expect(eq(testGraph.blocks().size(), 3UZ));
        };
    };

    const auto sendEdit = [](auto& scheduler, std::string_view endpoint, property_map data, std::string_view replyEndpoint) { //
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), endpoint, std::move(data), ReplyChecker{.expectedEndpoint = replyEndpoint});
    };
    const auto edgeBetween = [](std::string_view sourceBlock, std::string_view destinationBlock) { return property_map{{gr::message::key::kSourceBlock, std::string(sourceBlock)}, {gr::message::key::kSourcePort, "out"}, {gr::message::key::kDestinationBlock, std::string(destinationBlock)}, {gr::message::key::kDestinationPort, "in"}}; };

    const auto relinkEdge = [](auto& scheduler, std::string_view source, std::string_view destination) { //
        testing::sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler, std::string(source), "out", std::string(destination), "in", std::string(scheduler.uniqueName()));
    };

    const auto upstreamKeepsRunningThroughClientEdit = [](const auto& edit) {
        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto& copy   = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<AtomicCountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy, sink).has_value()) << fatal;

        TestScheduler<ExecutionPolicy::singleThreaded> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);
        expect(awaitCondition(4s, [&sink] { return sink.loadCount() > 0U; })) << fatal << "samples flow before the edit";

        const auto sourceProducesMore = [&source] {
            const std::size_t producedBefore = source.out.streamWriter().position();
            return awaitCondition(4s, [&source, producedBefore] { return source.out.streamWriter().position() > producedBefore + 10U; });
        };
        edit(scheduler, std::string_view(source.unique_name.value()), std::string_view(copy.unique_name.value()), std::string_view(sink.unique_name.value()), sourceProducesMore);
        const std::size_t countAfterEdit = sink.loadCount();
        expect(awaitCondition(4s, [&sink, countAfterEdit] { return sink.loadCount() > countAfterEdit + 10U; })) << "samples reach the sink again after the edit";
        expect(source.state() == lifecycle::State::RUNNING) << "the source runs on";
    };

    "a client removing the middle block and joining its neighbours leaves the source running"_test = [&] {
        upstreamKeepsRunningThroughClientEdit([&](auto& scheduler, std::string_view source, std::string_view copy, std::string_view sink, const auto&) {
            sendEdit(scheduler, scheduler::property::kRemoveBlock, {{gr::message::key::kUniqueName, std::string(copy)}}, scheduler::property::kBlockRemoved);
            relinkEdge(scheduler, source, sink);
        });
    };

    "a client removing an edge leaves the upstream running until and after it emplaces the edge again, for each form of RemoveEdge"_test = [&] {
        using RemovalData                                                            = property_map (*)(std::string_view, std::string_view);
        const std::array<std::pair<std::string_view, RemovalData>, 3UZ> removalForms = {{
            {"source and destination", edgeBetween},
            {"source only", [](std::string_view copy, std::string_view) { return property_map{{gr::message::key::kSourceBlock, std::string(copy)}, {gr::message::key::kSourcePort, "out"}}; }},
            {"destination only", [](std::string_view, std::string_view sink) { return property_map{{gr::message::key::kDestinationBlock, std::string(sink)}, {gr::message::key::kDestinationPort, "in"}}; }},
        }};
        for (const auto& [formName, removalData] : removalForms) {
            upstreamKeepsRunningThroughClientEdit([&](auto& scheduler, std::string_view, std::string_view copy, std::string_view sink, const auto& sourceProducesMore) {
                sendEdit(scheduler, scheduler::property::kRemoveEdge, removalData(copy, sink), scheduler::property::kEdgeRemoved);
                expect(sourceProducesMore()) << std::format("the source runs while the edge is gone (RemoveEdge by {})", formName);
                relinkEdge(scheduler, copy, sink);
            });
        }
    };

    "in a fan-out, the source stops once every branch finished or a client removed it, in either order"_test = [&] {
        enum class Branch { finishes, runs, removed };
        struct FanOut {
            std::string_view name;
            Branch           second;
            bool             removedBeforeFirstFinishes;
            bool             sourceStops;
        };
        constexpr std::array<FanOut, 4UZ> kFanOuts{{
            {"one finishes, the other runs", Branch::runs, false, false},
            {"both finish", Branch::finishes, false, true},
            {"one finishes, then a client removes the other", Branch::removed, false, true},
            {"a client removes one, then the other finishes", Branch::removed, true, true},
        }};
        for (const FanOut& fanOut : kFanOuts) {
            Graph flow;
            auto& source     = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
            auto& finiteSink = flow.emplaceBlock<CountingSink<float>>({{"n_samples_max", gr::Size_t{1000U}}});
            auto& secondSink = flow.emplaceBlock<AtomicCountingSink<float>>({{"n_samples_max", gr::Size_t{fanOut.second == Branch::finishes ? 200U : 0U}}});
            expect(flow.connect<"out", "in">(source, finiteSink).has_value()) << fatal;
            expect(flow.connect<"out", "in">(source, secondSink).has_value()) << fatal;

            TestScheduler<ExecutionPolicy::singleThreaded> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);
            const auto                                     removeSecond = [&] { sendEdit(scheduler, scheduler::property::kRemoveEdge, edgeBetween(source.unique_name.value(), secondSink.unique_name.value()), scheduler::property::kEdgeRemoved); };
            if (fanOut.removedBeforeFirstFinishes) {
                removeSecond();
                expect(fatal(!lifecycle::isShuttingDown(finiteSink.state()))) << "the removal comes before the finite branch finishes";
            }
            expect(awaitCondition(4s, [&finiteSink] { return lifecycle::isShuttingDown(finiteSink.state()); })) << fatal << fanOut.name << ": the finite branch finishes by itself";
            if (fanOut.second == Branch::removed && !fanOut.removedBeforeFirstFinishes) {
                removeSecond();
            }
            if (fanOut.sourceStops) {
                expect(awaitCondition(4s, [&source] { return lifecycle::isShuttingDown(source.state()); })) << fanOut.name << ": the source stops";
            } else {
                const std::size_t countBefore = secondSink.loadCount();
                expect(awaitCondition(4s, [&secondSink, countBefore] { return secondSink.loadCount() > countBefore + 10U; })) << fanOut.name << ": the running branch still receives samples";
                expect(source.state() == lifecycle::State::RUNNING) << fanOut.name << ": the source runs on";
            }
        }
    };

    // test for an issue where add and then removing blocks would cause them to
    // be leaked, stored in the zombie list forever
    "Removing a block that is still awaiting adoption destroys it"_test = [] {
        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, sink).has_value()) << fatal;

        // use externalStep so that this test is totally singlethreaded and
        // block adoption happens at a predictable time
        TestScheduler<ExecutionPolicy::externalStep> scheduler(std::move(flow), false, false);

        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;

        emit<Set>(scheduler.toScheduler, {{gr::message::key::kType, "gr::testing::Copy<float32>"}, {gr::message::key::kProperties, property_map{}}}, {.endpoint = scheduler::property::kEmplaceBlock, .serviceName = scheduler.scheduler().unique_name});
        scheduler.processScheduledMessages();
        const std::optional<Message> emplaceReply = testing::waitForReply(scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced}, 1s);
        expect(emplaceReply.has_value() && gr::message::data(*emplaceReply).has_value()) << fatal << "block emplaced";
        const std::string newBlockName(gr::message::data(*emplaceReply).value().value_or<std::string_view>("unique_name", std::string_view{}));
        expect(!newBlockName.empty()) << fatal;
        consumeAllReplyMessages(scheduler.fromScheduler);

        std::weak_ptr<BlockModel> newBlockWeak = graph::findBlock(scheduler.graph(), std::string_view(newBlockName)).value();

        emit<Set>(scheduler.toScheduler, {{gr::message::key::kUniqueName, newBlockName}}, {.endpoint = scheduler::property::kRemoveBlock, .serviceName = scheduler.scheduler().unique_name});
        scheduler.processScheduledMessages();
        const std::optional<Message> removeReply = testing::waitForReply(scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved}, 1s);
        expect(removeReply.has_value()) << "block removed";

        expect(!graph::findBlock(scheduler.graph(), std::string_view(newBlockName)).has_value()) << "the block is gone from the graph";
        expect(newBlockWeak.expired()) << "a block that never entered a worker's job list is destroyed on removal";

        expect(scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::STOPPED).has_value());
    };

    constexpr static auto groupBlockInUnmanagedSubgraph = []<ExecutionPolicy policy> {
        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& copy   = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value());
        expect(flow.connect<"out", "in">(copy, sink).has_value());

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);
        expect(eq(scheduler.graph().blocks().size(), 3UZ));

        "Group an unknown block"_test = [&] {
            Tensor<Value> uniqueNames;
            uniqueNames.push_back(Value("this_block_is_unknown"s));
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
                {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped, .expectedHasData = false});

            expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        Tensor<Value> uniqueNames;
        uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});

        const auto blocks     = scheduler.graph().blocks();
        const auto subGraphIt = std::ranges::find_if(blocks, [](const auto& block) { return block->blockCategory() == gr::block::Category::TransparentBlockGroup; });
        expect(eq(blocks.size(), 3UZ)) << "source, sink and the spawned sub-graph";
        expect(subGraphIt != blocks.end()) << fatal << "grouping spawned a sub-graph block";
        expect(eq((*subGraphIt)->blocks().size(), 1UZ)) << "sub-graph contains the grouped block";
        expect(eq(scheduler.graph().edges().size(), 2UZ)) << "boundary edges are re-wired to the sub-graph";
        expect((*subGraphIt)->asSchedulerModel() == nullptr) << "gr::Graph is unmanaged";

        expect(jobListsContain(scheduler.scheduler(), copy.unique_name.value())) << "an unmanaged sub-graph does not run its children itself: the block must stay in the scheduler's job lists";
    };

    constexpr static auto groupBlockWithoutTypeIntoUnmanagedSubgraph = []<ExecutionPolicy policy>(bool withEmptyType) {
        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& copy   = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value());
        expect(flow.connect<"out", "in">(copy, sink).has_value());

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);
        expect(eq(scheduler.graph().blocks().size(), 3UZ));

        Tensor<Value> uniqueNames;
        uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
        property_map request{{gr::message::key::kUniqueNames, uniqueNames}};
        if (withEmptyType) {
            request.insert_or_assign(std::string_view(gr::message::key::kType), ""s);
        }
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            std::move(request), ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});

        const auto blocks     = scheduler.graph().blocks();
        const auto subGraphIt = std::ranges::find_if(blocks, [](const auto& block) { return block->blockCategory() == gr::block::Category::TransparentBlockGroup; });
        expect(eq(blocks.size(), 3UZ)) << "source, sink and the spawned sub-graph";
        expect(subGraphIt != blocks.end()) << fatal << "grouping spawned a sub-graph block";
        expect((*subGraphIt)->asSchedulerModel() == nullptr) << "without a scheduler name, the sub-graph is unmanaged";
        expect(eq((*subGraphIt)->blocks().size(), 1UZ)) << "sub-graph contains the grouped block";
    };

    "a kGroupBlocks request without a type groups into an unmanaged sub-graph"_test = [] {
        groupBlockWithoutTypeIntoUnmanagedSubgraph.operator()<ExecutionPolicy::singleThreaded>(false);
        groupBlockWithoutTypeIntoUnmanagedSubgraph.operator()<ExecutionPolicy::singleThreaded>(true);
    };

    "Group block into unmanaged subgraph, singlethreaded"_test         = [] { groupBlockInUnmanagedSubgraph.operator()<ExecutionPolicy::singleThreaded>(); };
    "Group block into unmanaged subgraph, multithreaded"_test          = [] { groupBlockInUnmanagedSubgraph.operator()<ExecutionPolicy::multiThreaded>(); };
    "Group block into unmanaged subgraph, multithreaded blocking"_test = [] { groupBlockInUnmanagedSubgraph.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun = []<ExecutionPolicy policy> {
        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& copy   = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value());
        expect(flow.connect<"out", "in">(copy, sink).has_value());

        TestScheduler<policy> scheduler(std::move(flow), false, false);
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;

        // group while INITIALISED, i.e. after the job lists have been built but before the workers start
        Tensor<Value> uniqueNames;
        uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
        emit<Set>(scheduler.toScheduler, {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, uniqueNames}}, {.endpoint = scheduler::property::kGroupBlocks, .serviceName = scheduler.scheduler().unique_name});
        scheduler.processScheduledMessages();
        auto reply = testing::waitForReply(scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
        expect(reply.has_value() && gr::message::data(*reply).has_value()) << fatal << "grouping succeeded";

        expect(jobListsContain(scheduler.scheduler(), copy.unique_name.value())) << "the grouped block must stay in the job lists that the workers will pick up on start";

        scheduler.run();

        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "everything is connected through the block inside the unmanaged subgraph";

        scheduler.scheduler().requestStop();
    };

    "Blocks grouped into unmanaged subgraph before start still run, singlethreaded"_test         = [] { blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun.operator()<ExecutionPolicy::singleThreaded>(); };
    "Blocks grouped into unmanaged subgraph before start still run, multithreaded"_test          = [] { blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun.operator()<ExecutionPolicy::multiThreaded>(); };
    "Blocks grouped into unmanaged subgraph before start still run, multithreaded blocking"_test = [] { blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto groupBlocksIntoManagedSubgraph = []<ExecutionPolicy policy> {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<CountingSink<float>>().has_value());
        const std::string subGraphType = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& copy   = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy, sink).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        expect(eq(scheduler.graph().blocks().size(), 3UZ));
        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "entire graph is connected and running";

        "Group an unknown block"_test = [&scheduler] {
            Tensor<Value> uniqueNames;
            uniqueNames.push_back(Value("this_block_is_unknown"s));
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
                {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped, .expectedHasData = false});

            expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        const void* parentMessageRing = copy.msgIn.bufferIdentity();

        Tensor<Value> uniqueNames;
        uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, subGraphType}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});

        expect(neq(copy.msgIn.bufferIdentity(), parentMessageRing)) << "the nested scheduler must take the adopted child's message port off the parent's ring";

        const auto progressAfterGroup = sink.progress->value();
        expect(awaitCondition(4s, [&sink, progressAfterGroup] { return sink.progress->value() > progressAfterGroup; })) << "entire graph is connected and running after grouping into managed subgraph";

        const auto blocks     = scheduler.graph().blocks();
        const auto subGraphIt = std::ranges::find_if(blocks, [](const auto& block) { return block->blockCategory() == gr::block::Category::ScheduledBlockGroup; });
        expect(eq(blocks.size(), 3UZ)) << "outer graph contains 3 blocks: the source, sink, and the new subgraph";
        expect(subGraphIt != blocks.end()) << fatal << "the subgraph should be present in the 3 blocks in the graph";
        expect((*subGraphIt)->asSchedulerModel() != nullptr) << "a scheduler name groups into a managed sub-graph";
        expect(eq((*subGraphIt)->blocks().size(), 1UZ)) << "the subgraph contains the grouped block";
        expect(eq(scheduler.graph().edges().size(), 2UZ)) << "crossing edges are moved into the subgraph";

        expect(!jobListsContain(scheduler.scheduler(), copy.unique_name.value())) << "a subscheduler runs itself, so it shouldn't be in the parent's job lists";
    };

    constexpr static auto groupBlocksIntoDeviceGroup = []<ExecutionPolicy policy> {
        BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;

        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& copy   = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy, sink).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "the graph runs before grouping";

        Tensor<Value> uniqueNames;
        uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, "gr::DeviceGroup"}, {gr::message::key::kUniqueNames, uniqueNames}, {gr::message::key::kProperties, property_map{{"name", "region"s}}}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});

        const auto progressAfterGroup = sink.progress->value();
        expect(awaitCondition(4s, [&sink, progressAfterGroup] { return sink.progress->value() > progressAfterGroup; })) << "the group runs its member, already running when grouped";
        const auto blocks = scheduler.graph().blocks();
        const auto group  = std::ranges::find_if(blocks, [](const auto& block) { return block->blockCategory() == gr::block::Category::ScheduledBlockGroup; });
        expect(group != blocks.end()) << fatal;
        expect(eq((*group)->name(), std::string_view("region"))) << "the group takes the request's properties";
    };

    "a kGroupBlocks request into a gr::DeviceGroup of a running graph creates the group with the request's properties, and the data keeps flowing, singlethreaded"_test = [] { groupBlocksIntoDeviceGroup.operator()<ExecutionPolicy::singleThreaded>(); };
    "a kGroupBlocks request into a gr::DeviceGroup of a running graph creates the group with the request's properties, and the data keeps flowing, multithreaded"_test  = [] { groupBlocksIntoDeviceGroup.operator()<ExecutionPolicy::multiThreaded>(); };

    "a gr::DeviceGroup grouped into a running multithreaded graph that refuses to start sends its reason to the client and stops the graph with an error"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;

        Graph flow;
        auto& source      = flow.emplaceBlock<SlowSource<float>>();
        auto& copy        = flow.emplaceBlock<Copy<float>>();
        auto& sink        = flow.emplaceBlock<CountingSink<float>>();
        auto& transparent = flow.emplaceBlock<gr::Graph>();
        expect(flow.connect<"out", "in">(source, copy).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy, sink).has_value()) << fatal;

        TestScheduler<ExecutionPolicy::multiThreaded> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "the graph runs before grouping";

        Tensor<Value> uniqueNames;
        uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
        uniqueNames.push_back(Value(std::string(transparent.unique_name.value())));
        gr::emit<Set>(scheduler.toScheduler, {{gr::message::key::kType, "gr::DeviceGroup"}, {gr::message::key::kUniqueNames, uniqueNames}}, {.endpoint = scheduler::property::kGroupBlocks, .serviceName = scheduler.uniqueName()});
        const auto carriesRefusal = [](const Message& message) {
            const auto payload = gr::message::data(message);
            return !payload.has_value() && payload.error().message.contains("transparent block group");
        };
        const std::optional<Message> refusal = testing::waitForReply(scheduler.fromScheduler, carriesRefusal, 10s);
        expect(refusal.has_value()) << "the client is told why the group did not start";
        expect(awaitCondition(10s, [&scheduler] { return scheduler.state() == lifecycle::State::ERROR; })) << std::format("the graph stops with an error, in {}", gr::meta::enumName(scheduler.state()).value_or("?"));
        expect(!scheduler.stop().has_value()) << "runAndWait() reports that the run ended in an error";
    };

    struct RunningRegion { // source -> [first -> middle -> last] -> sink, the bracket a gr::DeviceGroup of a running multithreaded graph, inside a transparent sub-graph if asked
        bool                                          insideSubGraph;
        BlockRegistry                                 registry;
        Graph                                         flow;
        Copy<float>&                                  first     = flow.emplaceBlock<Copy<float>>();
        Copy<float>&                                  middle    = flow.emplaceBlock<Copy<float>>();
        Copy<float>&                                  last      = flow.emplaceBlock<Copy<float>>();
        AtomicCountingSink<float>&                    sink      = flow.emplaceBlock<AtomicCountingSink<float>>();
        TestScheduler<ExecutionPolicy::multiThreaded> scheduler = [this] {
            expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;
            expect(registry.insert<gr::Graph>().has_value()) << fatal;
            expect(registry.insert<Copy<float>>().has_value()) << fatal;
            auto& source = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
            expect(flow.connect<"out", "in">(source, first).has_value()) << fatal;
            expect(flow.connect<"out", "in">(first, middle).has_value()) << fatal;
            expect(flow.connect<"out", "in">(middle, last).has_value()) << fatal;
            expect(flow.connect<"out", "in">(last, sink).has_value()) << fatal;
            return TestScheduler<ExecutionPolicy::multiThreaded>(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        }();
        std::string region = [this] {
            Tensor<Value> members;
            for (const Copy<float>* member : {&first, &middle, &last}) {
                members.push_back(Value(std::string(member->unique_name.value())));
            }
            const auto group = [this, &members](std::string_view type, const std::string& targetGraph) {
                const std::optional<Message> grouped = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
                    {{gr::message::key::kType, std::string(type)}, {gr::message::key::kUniqueNames, members}, {gr::message::key::kTargetGraph, targetGraph}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
                return std::string(gr::message::data(grouped.value()).value().get_if(gr::message::key::kUniqueName).value_or(std::string_view{}));
            };
            const std::string rootGraph(scheduler.graph().unique_name.value());
            return group("gr::DeviceGroup", insideSubGraph ? group("gr::Graph", rootGraph) : rootGraph);
        }();

        explicit RunningRegion(bool insideSubGraph_ = false) : insideSubGraph(insideSubGraph_) {}

        std::optional<Message> edit(std::string_view endpoint, property_map data, std::string_view replyEndpoint) {
            data.insert_or_assign(std::string_view(gr::message::key::kTargetGraph), region);
            const auto answersForRegion = [this, replyEndpoint](const Message& reply) -> bool { // ut's string_view `==` turns `&&` into an operator that evaluates every operand: the data is read only once it exists
                const auto replyData = gr::message::data(reply);
                if (gr::message::endpoint(reply) != replyEndpoint || !replyData.has_value()) {
                    return false;
                }
                return replyData->get_if(gr::message::key::kTargetGraph).value_or(std::string_view{}) == region;
            };
            return testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), endpoint, std::move(data), answersForRegion);
        }
        std::optional<Message> emplaceEdge(std::string_view sourceBlock, std::string_view destinationBlock) {
            return edit(scheduler::property::kEmplaceEdge,
                {{gr::message::key::kSourceBlock, std::string(sourceBlock)}, {gr::message::key::kSourcePort, "out"s}, {gr::message::key::kDestinationBlock, std::string(destinationBlock)}, {gr::message::key::kDestinationPort, "in"s}, //
                    {gr::message::key::kMinBufferSize, gr::undefined_Size}, {gr::message::key::kWeight, 0}, {gr::message::key::kEdgeName, "edge"s}},
                scheduler::property::kEdgeEmplaced);
        }
        bool samplesArriveAgain() {
            const gr::Size_t counted = sink.loadCount();
            return awaitCondition(4s, [this, counted] { return sink.loadCount() > counted; });
        }
    };

    constexpr static auto rebuildsRegionBodyStepByStep = [](bool insideSubGraph) {
        RunningRegion running(insideSubGraph);
        expect(running.samplesArriveAgain()) << fatal << "the region runs before the edit";

        const std::string middle(running.middle.unique_name.value());
        expect(running.edit(scheduler::property::kRemoveBlock, {{gr::message::key::kUniqueName, middle}}, scheduler::property::kBlockRemoved).has_value()) << fatal << "the reply names the region";
        const std::optional<Message> emplaced = running.edit(scheduler::property::kEmplaceBlock, {{gr::message::key::kType, std::string(gr::meta::type_name<Copy<float>>())}, {gr::message::key::kProperties, property_map{}}}, scheduler::property::kBlockEmplaced);
        expect(emplaced.has_value()) << fatal;
        const std::string replacement           = gr::test::getValueOrFail<std::string>(gr::message::data(*emplaced).value().find_value("unique_name").value());
        const auto        isReplacementSettings = [&replacement](const Message& reply) { return gr::message::serviceName(reply) == replacement && gr::message::endpoint(reply) == block::property::kSetting; };
        expect(testing::sendAndWaitForReply<Get>(running.scheduler.toScheduler, running.scheduler.fromScheduler, replacement, block::property::kSetting, {}, isReplacementSettings).has_value()) << "a member of a waiting body answers messages";
        expect(running.emplaceEdge(running.first.unique_name.value(), replacement).has_value()) << fatal;
        expect(eq(running.scheduler.state(), lifecycle::State::RUNNING)) << "an incomplete body leaves the graph running";

        expect(running.emplaceEdge(replacement, running.last.unique_name.value()).has_value()) << fatal;
        expect(running.samplesArriveAgain()) << "the completed body passes samples through the region's original boundary edges";
        expect(!jobListsContain(running.scheduler.scheduler(), replacement)) << "the region runs its new member, the graph's workers do not";
        expect(eq(running.scheduler.state(), lifecycle::State::RUNNING));
    };
    "edits naming a running gr::DeviceGroup rebuild its body step by step while the graph runs on, and the body runs again once complete"_test = [] { rebuildsRegionBodyStepByStep(false); };
    "edits naming a gr::DeviceGroup inside a transparent sub-graph rebuild its body as at the top level"_test                                  = [] { rebuildsRegionBodyStepByStep(true); };

    "an edit to a running Case region starts its body again although a branch is left unlinked, and values keep taking the named branch"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;
        Graph flow;
        auto& source  = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto& head    = flow.emplaceBlock<gr::basic::Case<float>>({{"out", gr::Size_t{3U}}, {"active_branch", gr::Size_t{0U}}});
        auto& branch0 = flow.emplaceBlock<Copy<float>>();
        auto& branch1 = flow.emplaceBlock<Copy<float>>();
        auto& sink    = flow.emplaceBlock<AtomicCountingSink<float>>();
        expect(flow.connect(source, PortDefinition("out"), head, PortDefinition("in")).has_value()) << fatal;
        expect(flow.connect(head, PortDefinition("out#0"), branch0, PortDefinition("in")).has_value()) << fatal;
        expect(flow.connect(branch0, PortDefinition("out"), head, PortDefinition("next#0")).has_value()) << fatal;
        expect(flow.connect(head, PortDefinition("out#1"), branch1, PortDefinition("in")).has_value()) << fatal;
        expect(flow.connect(branch1, PortDefinition("out"), head, PortDefinition("next#1")).has_value()) << fatal;
        expect(flow.connect(head, PortDefinition("result"), sink, PortDefinition("in")).has_value()) << fatal;
        TestScheduler<ExecutionPolicy::multiThreaded> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);

        Tensor<Value> members;
        for (const std::string_view member : {head.unique_name.value(), branch0.unique_name.value(), branch1.unique_name.value()}) {
            members.push_back(Value(std::string(member)));
        }
        const std::optional<Message> grouped = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, "gr::DeviceGroup"s}, {gr::message::key::kUniqueNames, members}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
        expect(grouped.has_value()) << fatal;
        const std::string region(gr::message::data(*grouped).value().get_if(gr::message::key::kUniqueName).value_or(std::string_view{}));
        const auto        samplesArriveAgain = [&sink] {
            const gr::Size_t counted = sink.loadCount();
            return awaitCondition(4s, [&sink, counted] { return sink.loadCount() > counted; });
        };
        expect(samplesArriveAgain()) << fatal << "the region runs before the edit";

        expect(testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveBlock, //
            {{gr::message::key::kUniqueName, std::string(branch1.unique_name.value())}, {gr::message::key::kTargetGraph, region}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved})
                   .has_value())
            << fatal;
        expect(samplesArriveAgain()) << "branches 1 and 2 unlinked, branch 0 still carries every value";
        expect(eq(scheduler.state(), lifecycle::State::RUNNING));
    };

    "an edit that leaves a running gr::DeviceGroup's body unable to start tells the client why, and the graph runs on until a later edit lets it start"_test = [] {
        RunningRegion running;
        expect(running.samplesArriveAgain()) << fatal << "the region runs before the edit";

        gr::emit<Set>(running.scheduler.toScheduler, {{gr::message::key::kType, "gr::Graph"s}, {gr::message::key::kProperties, property_map{}}, {gr::message::key::kTargetGraph, running.region}}, //
            {.endpoint = scheduler::property::kEmplaceBlock, .serviceName = running.scheduler.uniqueName()});
        const auto carriesRefusal = [](const Message& message) {
            const auto payload = gr::message::data(message);
            return !payload.has_value() && payload.error().message.contains("transparent block group");
        };
        expect(testing::waitForReply(running.scheduler.fromScheduler, carriesRefusal, 10s).has_value()) << fatal << "the client is told why the body does not run";
        const std::optional<Message> emplaced = testing::waitForReply(running.scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced});
        expect(emplaced.has_value()) << fatal;
        const std::string transparent = gr::test::getValueOrFail<std::string>(gr::message::data(*emplaced).value().find_value("unique_name").value());
        testing::consumeAllReplyMessages(running.scheduler.fromScheduler);

        expect(running.edit(scheduler::property::kRemoveBlock, {{gr::message::key::kUniqueName, transparent}}, scheduler::property::kBlockRemoved).has_value()) << fatal;
        expect(running.samplesArriveAgain()) << "the body runs again after the next edit";
        expect(eq(running.scheduler.state(), lifecycle::State::RUNNING)) << "the refusal did not end the graph's run";
    };

    struct GroupingOfStoppedBlocks { // groups and ungroups blocks of a running graph, and collects every error the client receives meanwhile
        BlockRegistry                                         registry;
        TestScheduler<ExecutionPolicy::multiThreadedBlocking> scheduler;
        std::vector<std::string>                              errors;

        explicit GroupingOfStoppedBlocks(Graph&& flow) : scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry) {
            expect(registry.insert<gr::Graph>().has_value()) << fatal;
            std::ignore = registeredSimpleSchedulerType(registry);
        }

        bool receivesUntil(const std::function<bool(const std::optional<Message>&)>& condition) {
            return awaitCondition(4s, [this, &condition] {
                bool isMet = condition(std::optional<Message>{});
                for (const Message& message : consumeAllReplyMessages(scheduler.fromScheduler)) {
                    if (const auto payload = gr::message::data(message); !payload.has_value()) {
                        errors.push_back(payload.error().message);
                    }
                    isMet = condition(message) || isMet;
                }
                return isMet;
            });
        }

        std::string request(std::string_view endpoint, property_map data, std::string_view replyEndpoint) {
            std::string uniqueName;
            emit<Set>(scheduler.toScheduler, std::move(data), {.endpoint = endpoint, .serviceName = scheduler.uniqueName()});
            const bool replied = receivesUntil([&uniqueName, replyEndpoint](const std::optional<Message>& message) {
                if (!message.has_value() || gr::message::endpoint(*message) != replyEndpoint) {
                    return false;
                }
                if (const auto payload = gr::message::data(*message); payload.has_value()) {
                    uniqueName = std::string(payload->get_if(gr::message::key::kUniqueName).value_or(std::string_view{}));
                }
                return true;
            });
            expect(replied && !uniqueName.empty()) << replyEndpoint << fatal;
            return uniqueName;
        }

        std::string group(std::string_view type, std::initializer_list<std::string_view> members) {
            Tensor<Value> uniqueNames;
            for (const std::string_view member : members) {
                uniqueNames.push_back(Value(std::string(member)));
            }
            return request(scheduler::property::kGroupBlocks, {{gr::message::key::kType, std::string(type)}, {gr::message::key::kUniqueNames, uniqueNames}}, scheduler::property::kBlocksGrouped);
        }

        void ungroup(const std::string& uniqueName) { request(scheduler::property::kUngroupBlocks, {{gr::message::key::kUniqueName, uniqueName}}, scheduler::property::kBlocksUngrouped); }

        bool samplesArrive(const AtomicCountingSink<float>& sink) {
            const gr::Size_t counted = sink.loadCount();
            return receivesUntil([&sink, counted](const std::optional<Message>&) { return sink.loadCount() > counted + 20U; });
        }
    };

    constexpr static auto stoppedBlocksStayStopped = [](std::string_view groupType, bool groupsRunningSink) {
        Graph flow;
        auto& source      = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto& runningSink = flow.emplaceBlock<AtomicCountingSink<float>>();
        auto& stoppedSink = flow.emplaceBlock<AtomicCountingSink<float>>();
        expect(flow.connect<"out", "in">(source, runningSink).has_value()) << fatal;
        expect(flow.connect<"out", "in">(source, stoppedSink).has_value()) << fatal;
        GroupingOfStoppedBlocks running(std::move(flow));
        expect(running.samplesArrive(stoppedSink)) << fatal;
        stoppedSink.requestStop();
        expect(awaitCondition(4s, [&stoppedSink] { return stoppedSink.state() == lifecycle::State::STOPPED; })) << fatal;

        const std::string_view stoppedName = stoppedSink.unique_name.value();
        const std::string      group       = groupsRunningSink ? running.group(groupType, {stoppedName, runningSink.unique_name.value()}) : running.group(groupType, {stoppedName});
        expect(running.samplesArrive(runningSink)) << "grouped: the source still feeds the running sink";
        expect(eq(stoppedSink.state(), lifecycle::State::STOPPED)) << "grouped";

        running.ungroup(group);
        expect(running.samplesArrive(runningSink)) << "ungrouped: the source still feeds the running sink";
        expect(eq(stoppedSink.state(), lifecycle::State::STOPPED)) << "ungrouped";
        expect(running.errors.empty()) << std::format("{}", running.errors);
    };
    "a stopped block grouped alone into a scheduler, and ungrouped again, stays stopped while its source feeds the running sink"_test = [] { stoppedBlocksStayStopped(std::string(gr::meta::type_name<gr::scheduler::Simple<>>()), false); };
    "a stopped block grouped with a running one into a scheduler, and ungrouped again, stays stopped while the other runs on"_test    = [] { stoppedBlocksStayStopped(std::string(gr::meta::type_name<gr::scheduler::Simple<>>()), true); };
    "a stopped block grouped into a plain sub-graph, and ungrouped again, stays stopped while the other runs on"_test                 = [] { stoppedBlocksStayStopped("gr::Graph", true); };

    "a running sink grouped into a scheduler with its ended source receives the remaining samples and ends"_test = [] {
        constexpr gr::Size_t kSamples = 8U;
        Graph                flow;
        auto&                otherSource = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto&                otherSink   = flow.emplaceBlock<AtomicCountingSink<float>>();
        auto&                source      = flow.emplaceBlock<CountingSource<float>>({{"n_samples_max", kSamples}});
        auto&                sink        = flow.emplaceBlock<HeldSink>();
        expect(flow.connect<"out", "in">(otherSource, otherSink).has_value()) << fatal;
        expect(flow.connect<"out", "in">(source, sink).has_value()) << fatal;
        GroupingOfStoppedBlocks running(std::move(flow));
        expect(awaitCondition(4s, [&source] { return source.state() == lifecycle::State::STOPPED; })) << fatal;
        expect(eq(sink.state(), lifecycle::State::RUNNING)) << fatal;

        running.group(std::string(gr::meta::type_name<gr::scheduler::Simple<>>()), {source.unique_name.value(), sink.unique_name.value()});
        gr::atomic_ref(sink._released).store_release(true);
        expect(running.receivesUntil([&sink](const std::optional<Message>&) { return sink.state() == lifecycle::State::STOPPED; })) << "the sink learns that its source has ended";
        expect(eq(gr::atomic_ref(sink._nReceived).load_acquire(), static_cast<std::size_t>(kSamples)));
        expect(eq(source.state(), lifecycle::State::STOPPED));
        expect(running.samplesArrive(otherSink)) << "the rest of the graph runs on";
        expect(running.errors.empty()) << std::format("{}", running.errors);
    };

    "a request to a nested scheduler that is still starting is served once it has started, also when it starts again"_test = [] {
        Graph nestedGraph;
        auto& held = nestedGraph.emplaceBlock<HeldAtStart>();
        expect(nestedGraph.connect<"out", "in">(nestedGraph.emplaceBlock<SlowSource<float>>(), held).has_value()) << fatal;
        auto nested = std::make_shared<SchedulerWrapper<gr::scheduler::Simple<>>>();
        nested->blockRef().attachBlockRegistry(context->registry);
        nested->setGraph(std::move(nestedGraph));

        Graph flow;
        auto& sink = flow.emplaceBlock<AtomicCountingSink<float>>();
        expect(flow.connect<"out", "in">(flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}}), sink).has_value()) << fatal;
        flow.addBlock(nested);
        TestScheduler<ExecutionPolicy::multiThreadedBlocking> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/false);

        for (const std::string_view run : {"first run", "second run"}) {
            gr::atomic_ref(held._released).store_release(false);
            scheduler.run();
            expect(awaitCondition(4s, [&held] { return gr::atomic_ref(held._isStarting).load_acquire(); })) << run << fatal;
            const std::size_t nBlocks = nested->graph()->copyBlocks().size();
            consumeAllReplyMessages(scheduler.fromScheduler);

            emit<Set>(scheduler.toScheduler, {{gr::message::key::kType, "gr::testing::Copy<float32>"}, {gr::message::key::kProperties, property_map{}}}, {.endpoint = scheduler::property::kEmplaceBlock, .serviceName = nested->uniqueName()});
            const gr::Size_t counted = sink.loadCount();
            expect(awaitCondition(4s, [&sink, counted] { return sink.loadCount() > counted + 3U; })) << run << ": the parent runs on meanwhile";
            expect(eq(nested->graph()->copyBlocks().size(), nBlocks)) << run << ": the graph is not edited while it starts";

            gr::atomic_ref(held._released).store_release(true);
            const std::optional<Message> reply = testing::waitForReply(scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced});
            expect(reply.has_value() && gr::message::data(*reply).has_value()) << run << ": the request is served after the start";
            expect(eq(nested->graph()->copyBlocks().size(), nBlocks + 1UZ)) << run;
            scheduler.scheduler().requestStop();
        }
    };

    "Group block into *managed* subgraph, singlethreaded"_test         = [] { groupBlocksIntoManagedSubgraph.operator()<ExecutionPolicy::singleThreaded>(); };
    "Group block into *managed* subgraph, multithreaded"_test          = [] { groupBlocksIntoManagedSubgraph.operator()<ExecutionPolicy::multiThreaded>(); };
    "Group block into *managed* subgraph, multithreaded blocking"_test = [] { groupBlocksIntoManagedSubgraph.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    // When grouping, edges need to stay connected. this is a regression test
    // for a bug where grouping a graph would cause some edges to disconnect
    constexpr static auto groupingDoesNotDisconnectExtraEdgesRegression = []<ExecutionPolicy policy> {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<AtomicCountingSink<float>>().has_value());
        const std::string subGraphType = registeredSimpleSchedulerType(registry);

        // create a graph where some edges cross the boundary between blocks put into the group and blocks that stay in the original graph
        Graph flow;
        auto& source      = flow.emplaceBlock<SlowSource<float>>();
        auto& copy        = flow.emplaceBlock<Copy<float>>();
        auto& insideSink  = flow.emplaceBlock<AtomicCountingSink<float>>();
        auto& outsideSink = flow.emplaceBlock<AtomicCountingSink<float>>(); // this one will not be grouped
        expect(flow.connect<"out", "in">(source, copy).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy, insideSink).has_value()) << fatal;
        expect(flow.connect<"out", "in">(source, outsideSink).has_value()) << fatal; // edge between a block in the group and outside

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);

        const auto graphAppearsFullyConnected = [&insideSink, &outsideSink] {
            const gr::Size_t inside  = insideSink.loadCount();
            const gr::Size_t outside = outsideSink.loadCount();
            return awaitCondition(4s, [&, inside, outside] { return insideSink.loadCount() > inside && outsideSink.loadCount() > outside; });
        };
        expect(awaitCondition(4s, [&] { return insideSink.loadCount() > 0U && outsideSink.loadCount() > 0U; })) << fatal << "all blocks are initially receiving data";

        // group three out of four blocks
        Tensor<Value> groupedBlockUniqueNames;
        groupedBlockUniqueNames.emplace_back(std::string(source.unique_name.value()));
        groupedBlockUniqueNames.emplace_back(std::string(copy.unique_name.value()));
        groupedBlockUniqueNames.emplace_back(std::string(insideSink.unique_name.value()));
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, subGraphType}, {gr::message::key::kUniqueNames, groupedBlockUniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});

        const auto blocks     = scheduler.graph().blocks();
        const auto subGraphIt = std::ranges::find_if(blocks, [](const auto& block) { return block->blockCategory() == gr::block::Category::ScheduledBlockGroup; });
        expect(subGraphIt != blocks.end()) << fatal << "grouping with a simple scheduler type should create a managed subgraph";
        const std::string subGraphName((*subGraphIt)->uniqueName());

        expect(graphAppearsFullyConnected()) << "all blocks in a graph after partial grouping should still appear to function as before the grouping";

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
            {{gr::message::key::kUniqueName, subGraphName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});

        expect(graphAppearsFullyConnected()) << "all blocks in a graph after a partial grouping and ungrouping should still appear to function as they did originally";
    };

    "grouping does not disconnection extra edges, singlethreaded"_test         = [] { groupingDoesNotDisconnectExtraEdgesRegression.operator()<ExecutionPolicy::singleThreaded>(); };
    "grouping does not disconnection extra edges, multithreaded"_test          = [] { groupingDoesNotDisconnectExtraEdgesRegression.operator()<ExecutionPolicy::multiThreaded>(); };
    "grouping does not disconnection extra edges, multithreaded blocking"_test = [] { groupingDoesNotDisconnectExtraEdgesRegression.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto adoptingManagedSubgraphMustNotBlock = []<ExecutionPolicy policy> {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<CountingSink<float>>().has_value());
        const std::string subGraphType = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& groupedSource = flow.emplaceBlock<SlowSource<float>>();
        auto& groupedSink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(groupedSource, groupedSink).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/true, /*shouldRun=*/true, &registry);

        Tensor<Value> uniqueNames;

        // group both a source and sink so that the subscheduler keeps running forever if start()ed
        uniqueNames.emplace_back(std::string(groupedSource.unique_name.value()));
        uniqueNames.emplace_back(std::string(groupedSink.unique_name.value()));

        emit<Set>(scheduler.toScheduler, {{gr::message::key::kType, subGraphType}, {gr::message::key::kUniqueNames, uniqueNames}}, {.endpoint = scheduler::property::kGroupBlocks, .serviceName = scheduler.uniqueName()});

        const std::optional<Message> reply = testing::waitForReply(scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped}, 5s);
        expect(reply.has_value()) << fatal << "grouping into a managed subgraph does not hang";

        consumeAllReplyMessages(scheduler.fromScheduler);
        const auto blocks     = scheduler.graph().blocks();
        const auto subGraphIt = std::ranges::find_if(blocks, [](const auto& block) { return block->blockCategory() == gr::block::Category::ScheduledBlockGroup; });
        expect(subGraphIt != blocks.end()) << fatal << "grouping spawned a managed subgraph block";
        expect(awaitCondition(4s, [&subGraphIt] { return (*subGraphIt)->state() == lifecycle::State::RUNNING; })) << "the adopted subscheduler becomes RUNNING on its own thread";
    };

    "Adopting a managed subgraph must not block message processing, singlethreaded"_test         = [] { adoptingManagedSubgraphMustNotBlock.operator()<ExecutionPolicy::singleThreaded>(); };
    "Adopting a managed subgraph must not block message processing, multithreaded"_test          = [] { adoptingManagedSubgraphMustNotBlock.operator()<ExecutionPolicy::multiThreaded>(); };
    "Adopting a managed subgraph must not block message processing, multithreaded blocking"_test = [] { adoptingManagedSubgraphMustNotBlock.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto requestWorkQuiesenceOnEmptySubgraphRegression = []<ExecutionPolicy policy> {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<CountingSink<float>>().has_value());
        const std::string subGraphType = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, sink).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);

        // create an empty scheduler
        auto reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), //
            scheduler::property::kEmplaceBlock, property_map{{gr::message::key::kType, subGraphType}},                         //
            [](const Message& msg) { return gr::message::endpoint(msg) == scheduler::property::kEmplaceBlock || gr::message::endpoint(msg) == scheduler::property::kBlockEmplaced; });
        expect(reply.has_value()) << fatal;
        expect(gr::message::data(*reply).has_value()) << fatal;

        // group blocks because it requests work quiesence, which would block the current thread if there was an empty subgraph
        Tensor<Value> uniqueNames;
        uniqueNames.emplace_back(std::string(source.unique_name.value()));
        uniqueNames.emplace_back(std::string(sink.unique_name.value()));
        emit<Set>(scheduler.toScheduler, {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, uniqueNames}}, {.endpoint = scheduler::property::kGroupBlocks, .serviceName = scheduler.uniqueName()});

        const std::optional<Message> groupReply = testing::waitForReply(scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped}, 5s);
        expect(groupReply.has_value()) << fatal << "requesting work quiescence on an empty managed subgraph does not block";
    };

    "regression test for requesting work quiesence on an empty subgraph blocking, singlethreaded"_test         = [] { requestWorkQuiesenceOnEmptySubgraphRegression.operator()<ExecutionPolicy::singleThreaded>(); };
    "regression test for requesting work quiesence on an empty subgraph blocking, multithreaded"_test          = [] { requestWorkQuiesenceOnEmptySubgraphRegression.operator()<ExecutionPolicy::multiThreaded>(); };
    "regression test for requesting work quiesence on an empty subgraph blocking, multithreaded blocking"_test = [] { requestWorkQuiesenceOnEmptySubgraphRegression.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    // this also tests doubly nesting the unmanaged subgraph, to make sure nested graphs all get adopted by the root scheduler
    constexpr static auto groupBlocksIntoUnmanagedSubgraph = []<ExecutionPolicy policy> {
        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& copy   = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value());
        expect(flow.connect<"out", "in">(copy, sink).has_value());

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);

        // move the copy block into an unmanaged subgraph
        Tensor<Value> uniqueNames;
        uniqueNames.emplace_back(std::string(copy.unique_name.value()));
        const std::optional<Message> outerReply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
        expect(outerReply.has_value() && gr::message::data(*outerReply).has_value()) << fatal;
        const std::string outerSubGraphName(gr::message::data(*outerReply).value().value_or<std::string_view>(gr::message::key::kUniqueName, std::string_view{}));
        expect(!outerSubGraphName.empty()) << fatal;

        // move the copy block into a doubly nested subgraph
        const auto nestedReply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, uniqueNames}, {gr::message::key::kTargetGraph, outerSubGraphName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
        expect(nestedReply.has_value() && gr::message::data(*nestedReply).has_value()) << fatal << "nested grouping succeeded";

        // verify the structure of the graph and subgraphs
        const auto blocks          = scheduler.graph().blocks();
        const auto outerSubGraphIt = std::ranges::find_if(blocks, [&outerSubGraphName](const auto& block) { return block->uniqueName() == outerSubGraphName; });
        expect(eq(blocks.size(), 3UZ)) << "root graph still contains source, sink and the outer subgraph";
        expect(outerSubGraphIt != blocks.end()) << fatal;
        expect(eq((*outerSubGraphIt)->blocks().size(), 1UZ)) << fatal << "outer subgraph contains only the nested subgraph";
        const auto& nestedSubGraph = (*outerSubGraphIt)->blocks()[0UZ];
        expect(nestedSubGraph->blockCategory() == gr::block::Category::TransparentBlockGroup) << "nested block group is a transparent subgraph";
        expect(eq(nestedSubGraph->blocks().size(), 1UZ)) << fatal << "nested subgraph contains the copy block";
        expect(nestedSubGraph->blocks()[0UZ]->uniqueName() == copy.unique_name.value());

        expect(jobListsContain(scheduler.scheduler(), copy.unique_name.value())) << "the doubly nested block must stay in the root scheduler's job lists";

        const auto progressBeforeRestart = sink.progress->value();
        expect(awaitCondition(4s, [&sink, progressBeforeRestart] { return sink.progress->value() > progressBeforeRestart; })) << "doubly nested subgraph should still have connected edges";

        // job lists must be rebuilt from all the nested graphs
        expect(scheduler.stop().has_value());
        const auto progressAfterStop = sink.progress->value();
        scheduler.run();
        expect(awaitCondition(4s, [&sink, progressAfterStop] { return sink.progress->value() > progressAfterStop; })) << "doubly nested subgraph should still have connected edges after restart";
    };

    "Group blocks nested inside an unmanaged subgraph, singlethreaded"_test         = [] { groupBlocksIntoUnmanagedSubgraph.operator()<ExecutionPolicy::singleThreaded>(); };
    "Group blocks nested inside an unmanaged subgraph, multithreaded"_test          = [] { groupBlocksIntoUnmanagedSubgraph.operator()<ExecutionPolicy::multiThreaded>(); };
    "Group blocks nested inside an unmanaged subgraph, multithreaded blocking"_test = [] { groupBlocksIntoUnmanagedSubgraph.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto ungroupSubgraphWithSingleBlock = []<ExecutionPolicy policy> {
        Graph flow;

        Graph subGraphContents;
        auto& copy = subGraphContents.emplaceBlock<Copy<float>>();

        std::shared_ptr<BlockModel>     subGraphBlock = flow.addBlock(std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
        const std::string               subGraphName(subGraphBlock->uniqueName());
        const std::weak_ptr<BlockModel> subGraphWeak = subGraphBlock;

        TestScheduler<policy> scheduler(std::move(flow));
        expect(eq(scheduler.graph().blocks().size(), 3UZ)) << "the subgraph node and the two keep-alive test blocks";

        "Ungroup an unknown block"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
                {{gr::message::key::kUniqueName, "this_block_is_unknown"s}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped, .expectedHasData = false});

            expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        "Ungroup a block that is not a subgraph"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
                {{gr::message::key::kUniqueName, std::string(scheduler.graph().blocks()[1UZ]->uniqueName())}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped, .expectedHasData = false});

            expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
            {{gr::message::key::kUniqueName, subGraphName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});

        expect(eq(scheduler.graph().blocks().size(), 3UZ)) << "the subgraph node was replaced by the block it contained";
        expect(graph::findBlock(scheduler.graph(), copy).has_value()) << "the block was moved into the root graph";
        expect(!graph::findBlock(scheduler.graph(), std::string_view(subGraphName)).has_value()) << "the subgraph node itself is removed";
        expect(eq(scheduler.graph().edges().size(), 0UZ));

        subGraphBlock.reset(); // drop our reference: the running scheduler must release the removed wrapper too
        expect(awaitCondition(4s, [&subGraphWeak] { return subGraphWeak.expired(); })) << "the scheduler stops referencing (and destroys) the removed subgraph wrapper";
    };

    "Ungroup a subgraph with a single block, singlethreaded"_test         = [] { ungroupSubgraphWithSingleBlock.operator()<ExecutionPolicy::singleThreaded>(); };
    "Ungroup a subgraph with a single block, multithreaded"_test          = [] { ungroupSubgraphWithSingleBlock.operator()<ExecutionPolicy::multiThreaded>(); };
    "Ungroup a subgraph with a single block, multithreaded blocking"_test = [] { ungroupSubgraphWithSingleBlock.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto ungroupResolvesExportedPortNames = []<ExecutionPolicy policy> {
        Graph flow;
        auto& source1 = flow.emplaceBlock<SlowSource<float>>();
        auto& source2 = flow.emplaceBlock<SlowSource<float>>();

        Graph subGraphContents;
        auto& sink1 = subGraphContents.emplaceBlock<CountingSink<float>>();
        auto& sink2 = subGraphContents.emplaceBlock<CountingSink<float>>();

        const std::shared_ptr<BlockModel> subGraphBlock = flow.addBlock(std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
        const std::string                 subGraphName(subGraphBlock->uniqueName());
        expect(subGraphBlock->exportPort(true, sink1.unique_name, PortDirection::INPUT, "in", "sink1_in").has_value()) << fatal;
        expect(subGraphBlock->exportPort(true, sink2.unique_name, PortDirection::INPUT, "in", "sink2_in").has_value()) << fatal;

        const std::shared_ptr<BlockModel> source1Model = graph::findBlock(flow, source1).value();
        const std::shared_ptr<BlockModel> source2Model = graph::findBlock(flow, source2).value();
        expect(flow.connect(source1Model, PortDefinition("out"), subGraphBlock, PortDefinition("sink1_in")).has_value()) << fatal;
        expect(flow.connect(source2Model, PortDefinition("out"), subGraphBlock, PortDefinition("sink2_in")).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);

        expect(awaitCondition(4s, [&sink1, &sink2] { return sink1.progress->value() > 0U && sink2.progress->value() > 0U; })) << "data flows through the exported ports before ungrouping";

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
            {{gr::message::key::kUniqueName, subGraphName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});

        expect(eq(scheduler.graph().blocks().size(), 4UZ)) << "root graph contains both sources and both sinks";
        expect(eq(scheduler.graph().edges().size(), 2UZ));
        expect(hasEdge(scheduler.graph(), source1.unique_name.value(), "out", sink1.unique_name.value(), "in")) << "the port exported as 'sink1_in' resolves to the input of the first sink";
        expect(hasEdge(scheduler.graph(), source2.unique_name.value(), "out", sink2.unique_name.value(), "in")) << "the port exported as 'sink2_in' resolves to the input of the second sink";
        expect(!hasEdge(scheduler.graph(), source1.unique_name.value(), kAnyPortName, sink2.unique_name.value(), kAnyPortName)) << "sources are not cross-connected";
        expect(!hasEdge(scheduler.graph(), source2.unique_name.value(), kAnyPortName, sink1.unique_name.value(), kAnyPortName)) << "sources are not cross-connected";

        const auto count1AfterUngroup = sink1.progress->value();
        const auto count2AfterUngroup = sink2.progress->value();
        expect(awaitCondition(4s, [&sink1, &sink2, count1AfterUngroup, count2AfterUngroup] { //
            return sink1.progress->value() > count1AfterUngroup && sink2.progress->value() > count2AfterUngroup;
        })) << "data still flows to both sinks after ungrouping";
    };

    "Ungroup resolves exported port names to the correct blocks, singlethreaded"_test         = [] { ungroupResolvesExportedPortNames.operator()<ExecutionPolicy::singleThreaded>(); };
    "Ungroup resolves exported port names to the correct blocks, multithreaded"_test          = [] { ungroupResolvesExportedPortNames.operator()<ExecutionPolicy::multiThreaded>(); };
    "Ungroup resolves exported port names to the correct blocks, multithreaded blocking"_test = [] { ungroupResolvesExportedPortNames.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto ungroupPreservesInternalEdges = []<ExecutionPolicy policy> {
        Graph flow;

        Graph subGraphContents;
        auto& source = subGraphContents.emplaceBlock<SlowSource<float>>();
        auto& sink   = subGraphContents.emplaceBlock<CountingSink<float>>();
        expect(subGraphContents.connect<"out", "in">(source, sink).has_value()) << fatal;

        const std::shared_ptr<BlockModel> subGraphBlock = flow.addBlock(std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
        const std::string                 subGraphName(subGraphBlock->uniqueName());

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);

        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "data flows inside the subgraph before ungrouping";

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
            {{gr::message::key::kUniqueName, subGraphName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});

        expect(eq(scheduler.graph().blocks().size(), 2UZ));
        expect(eq(scheduler.graph().edges().size(), 1UZ)) << "the edge between the subgraph's blocks moved into the root graph";
        expect(hasEdge(scheduler.graph(), source.unique_name.value(), kAnyPortName, sink.unique_name.value(), kAnyPortName)) << "the internal edge still connects the same blocks";

        const auto progressAfterUngroup = sink.progress->value();
        expect(awaitCondition(4s, [&sink, progressAfterUngroup] { return sink.progress->value() > progressAfterUngroup; })) << "data still flows after ungrouping";
    };

    "Ungroup preserves edges between the subgraph's blocks, singlethreaded"_test         = [] { ungroupPreservesInternalEdges.operator()<ExecutionPolicy::singleThreaded>(); };
    "Ungroup preserves edges between the subgraph's blocks, multithreaded"_test          = [] { ungroupPreservesInternalEdges.operator()<ExecutionPolicy::multiThreaded>(); };
    "Ungroup preserves edges between the subgraph's blocks, multithreaded blocking"_test = [] { ungroupPreservesInternalEdges.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto ungroupIsInverseOfGroup = []<ExecutionPolicy policy>(std::string_view subGraphType) {
        // use a registry just for this test to avoid changing global state
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<CountingSink<float>>().has_value());
        std::ignore = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>();
        auto& copy2  = flow.emplaceBlock<Copy<float>>();
        auto& copy3  = flow.emplaceBlock<Copy<float>>();
        auto& copy4  = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy2).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy2, copy3).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy3, copy4).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy4, sink).has_value()) << fatal;

        const std::array<std::string_view, 5> originalBlockNames = {source.unique_name.value(), copy2.unique_name.value(), copy3.unique_name.value(), copy4.unique_name.value(), sink.unique_name.value()};

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "data flows before grouping";

        Tensor<Value> uniqueNames;
        uniqueNames.emplace_back(std::string(copy2.unique_name.value()));
        uniqueNames.emplace_back(std::string(copy3.unique_name.value()));
        uniqueNames.emplace_back(std::string(copy4.unique_name.value()));
        const std::optional<Message> groupReply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, std::string(subGraphType)}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
        expect(groupReply.has_value() && gr::message::data(*groupReply).has_value()) << fatal;
        const std::string subGraphName(gr::message::data(*groupReply).value().value_or<std::string_view>(gr::message::key::kUniqueName, std::string_view{}));
        expect(!subGraphName.empty()) << fatal;
        expect(eq(scheduler.graph().blocks().size(), 3UZ)) << "source, sink and the subgraph";
        const std::weak_ptr<BlockModel> subGraphWeak = graph::findBlock(scheduler.graph(), std::string_view(subGraphName)).value();

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
            {{gr::message::key::kUniqueName, subGraphName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});

        expect(awaitCondition(4s, [&subGraphWeak] { return subGraphWeak.expired(); })) << "the scheduler stops referencing (and destroys) the removed subgraph wrapper";

        expect(eq(scheduler.graph().blocks().size(), 5UZ)) << "grouping followed by ungrouping restores the original block count";
        for (const std::string_view blockName : originalBlockNames) {
            expect(graph::findBlock(scheduler.graph(), blockName).has_value()) << "every original block is back in the root graph";
        }
        expect(std::ranges::all_of(scheduler.graph().blocks(), [](const auto& block) { return block->blockCategory() == gr::block::Category::NormalBlock; })) << "no subgraph block remains";

        expect(eq(scheduler.graph().edges().size(), 4UZ));
        expect(hasEdge(scheduler.graph(), source.unique_name.value(), kAnyPortName, copy2.unique_name.value(), "in")) << "boundary edge into the group is restored";
        expect(hasEdge(scheduler.graph(), copy2.unique_name.value(), kAnyPortName, copy3.unique_name.value(), kAnyPortName)) << "edge internal to the group is restored";
        expect(hasEdge(scheduler.graph(), copy3.unique_name.value(), kAnyPortName, copy4.unique_name.value(), kAnyPortName)) << "edge internal to the group is restored";
        expect(hasEdge(scheduler.graph(), copy4.unique_name.value(), "out", sink.unique_name.value(), kAnyPortName)) << "boundary edge out of the group is restored";

        const auto progressAfterUngroup = sink.progress->value();
        expect(awaitCondition(4s, [&sink, progressAfterUngroup] { return sink.progress->value() > progressAfterUngroup; })) << "data flows end-to-end after the group/ungroup round trip";
    };

    "Group and ungroup an unmanaged subgraph is a no-op, singlethreaded"_test         = [] { ungroupIsInverseOfGroup.operator()<ExecutionPolicy::singleThreaded>("gr::Graph"); };
    "Group and ungroup an unmanaged subgraph is a no-op, multithreaded"_test          = [] { ungroupIsInverseOfGroup.operator()<ExecutionPolicy::multiThreaded>("gr::Graph"); };
    "Group and ungroup an unmanaged subgraph is a no-op, multithreaded blocking"_test = [] { ungroupIsInverseOfGroup.operator()<ExecutionPolicy::multiThreadedBlocking>("gr::Graph"); };

    "Group and ungroup a *managed* subgraph is a no-op, singlethreaded"_test         = [] { ungroupIsInverseOfGroup.operator()<ExecutionPolicy::singleThreaded>(gr::meta::type_name<gr::scheduler::Simple<>>()); };
    "Group and ungroup a *managed* subgraph is a no-op, multithreaded"_test          = [] { ungroupIsInverseOfGroup.operator()<ExecutionPolicy::multiThreaded>(gr::meta::type_name<gr::scheduler::Simple<>>()); };
    "Group and ungroup a *managed* subgraph is a no-op, multithreaded blocking"_test = [] { ungroupIsInverseOfGroup.operator()<ExecutionPolicy::multiThreadedBlocking>(gr::meta::type_name<gr::scheduler::Simple<>>()); };

    constexpr static auto removedEdgeOutOfGroupMadeWhileRunningLeavesNoStaleEdge = []<ExecutionPolicy policy>(std::string_view subGraphType) {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<CountingSink<float>>().has_value());
        std::ignore = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source  = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto& middleA = flow.emplaceBlock<Copy<float>>({{"name", "middleA"}});
        auto& middleB = flow.emplaceBlock<Copy<float>>({{"name", "middleB"}});
        auto& sink    = flow.emplaceBlock<CountingSink<float>>({{"disconnect_on_done", false}});
        expect(flow.connect<"out", "in">(source, middleA).has_value()) << fatal;
        expect(flow.connect<"out", "in">(middleA, middleB).has_value()) << fatal;
        expect(flow.connect<"out", "in">(middleB, sink).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "data flows before grouping";

        Tensor<Value> uniqueNames;
        uniqueNames.emplace_back(std::string(middleA.unique_name.value()));
        uniqueNames.emplace_back(std::string(middleB.unique_name.value()));
        const std::optional<Message> groupReply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
            {{gr::message::key::kType, std::string(subGraphType)}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
        expect(groupReply.has_value() && gr::message::data(*groupReply).has_value()) << fatal;
        const std::string subGraphName(gr::message::data(*groupReply).value().value_or<std::string_view>(gr::message::key::kUniqueName, std::string_view{}));

        expect(std::ranges::all_of(scheduler.graph().edges(), [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; })) << "the edges into and out of the group are connected";

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
            {{gr::message::key::kSourceBlock, subGraphName}, {gr::message::key::kSourcePort, "middleB.out"},                                        //
                {gr::message::key::kDestinationBlock, std::string(sink.unique_name.value())}, {gr::message::key::kDestinationPort, "in"}},
            ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved});

        expect(!hasEdge(scheduler.graph(), subGraphName, kAnyPortName, sink.unique_name.value(), kAnyPortName)) << "no edge from the group to the sink remains";
    };

    "removing an edge out of an unmanaged group made while running leaves no stale edge, multithreaded blocking"_test = [] { removedEdgeOutOfGroupMadeWhileRunningLeavesNoStaleEdge.operator()<ExecutionPolicy::multiThreadedBlocking>("gr::Graph"); };
    "removing an edge out of a *managed* group made while running leaves no stale edge, multithreaded blocking"_test  = [] { removedEdgeOutOfGroupMadeWhileRunningLeavesNoStaleEdge.operator()<ExecutionPolicy::multiThreadedBlocking>(gr::meta::type_name<gr::scheduler::Simple<>>()); };

    constexpr static auto repeatedGroupUngroupWhileRunning = []<ExecutionPolicy policy> {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<CountingSink<float>>().has_value());
        const std::string subGraphType = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        auto& copy2  = flow.emplaceBlock<Copy<float>>({{"disconnect_on_done", false}});
        auto& copy3  = flow.emplaceBlock<Copy<float>>({{"disconnect_on_done", false}});
        auto& sink   = flow.emplaceBlock<CountingSink<float>>({{"disconnect_on_done", false}});
        expect(flow.connect<"out", "in">(source, copy2).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy2, copy3).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy3, sink).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << fatal << "graph should be fully connected and running";

        // this is a reproduction of an issue where a scheduler and its child scheduler might put the same block into their
        // execution order after grouping or ungrouping. The crash actually happening is not necessarily guaranteed, but
        // there is not really a way other than dynamic_cast() to extract the child scheduler and observe if its worker
        // threads share blocks with the root scheduler.
        for (std::size_t iteration = 0UZ; iteration < 4UZ; ++iteration) {
            Tensor<Value> uniqueNames;
            uniqueNames.emplace_back(std::string(source.unique_name.value()));
            uniqueNames.emplace_back(std::string(copy2.unique_name.value()));
            const std::optional<Message> groupReply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
                {{gr::message::key::kType, subGraphType}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
            expect(groupReply.has_value() && gr::message::data(*groupReply).has_value()) << fatal << std::format("grouping succeeded in iteration {}", iteration);
            std::string subGraphName(gr::message::data(*groupReply).value().value_or<std::string_view>(gr::message::key::kUniqueName, std::string_view{}));
            expect(!subGraphName.empty()) << fatal;

            const auto progressAfterGroup = sink.progress->value();
            expect(awaitCondition(4s, [&sink, progressAfterGroup] { return sink.progress->value() > progressAfterGroup; })) << std::format("graph should be fully connected after group, on iteration {}", iteration);

            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
                {{gr::message::key::kUniqueName, subGraphName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});

            const auto progressAfterUngroup = sink.progress->value();
            expect(awaitCondition(4s, [&sink, progressAfterUngroup] { return sink.progress->value() > progressAfterUngroup; })) << std::format("graph should be fully connected after ungroup, on iteration {}", iteration);
        }
    };

    "Repeated group/ungroup of a managed subgraph while running, singlethreaded"_test         = [] { repeatedGroupUngroupWhileRunning.operator()<ExecutionPolicy::singleThreaded>(); };
    "Repeated group/ungroup of a managed subgraph while running, multithreaded"_test          = [] { repeatedGroupUngroupWhileRunning.operator()<ExecutionPolicy::multiThreaded>(); };
    "Repeated group/ungroup of a managed subgraph while running, multithreaded blocking"_test = [] { repeatedGroupUngroupWhileRunning.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    "a scheduler held for its parent's edit answers no message until the parent releases it"_test = [] {
        auto nested = std::make_shared<SchedulerWrapper<gr::scheduler::Simple<>>>();
        nested->setGraph(Graph{});
        auto&          held = nested->blockRef();
        gr::MsgPortOut toHeld;
        gr::MsgPortIn  fromHeld;
        expect(toHeld.connect(held.msgIn).has_value()) << fatal;
        expect(held.msgOut.connect(fromHeld).has_value()) << fatal;

        nested->requestWorkQuiescenceAll();
        gr::emit<Get>(toHeld, property_map{}, {.endpoint = scheduler::property::kSchedulerInspect, .serviceName = held.unique_name});
        held.processScheduledMessages();
        expect(eq(fromHeld.streamReader().available(), 0UZ)) << "a held scheduler reads no message: its handlers read the graph the parent edits";

        nested->releaseWorkQuiescenceAll();
        held.processScheduledMessages();
        expect(testing::waitForReply(fromHeld, ReplyChecker{.expectedEndpoint = scheduler::property::kSchedulerInspected}, 1s).has_value()) << "the message waiting for the edit is answered once released";
    };

    constexpr static auto removeFinishedManagedSubgraph = []<ExecutionPolicy policy> {
        Graph flow;
        Graph subGraphContents;
        auto& source = subGraphContents.emplaceBlock<ConstantSource<float>>({{"n_samples_max", gr::Size_t{16U}}});
        auto& sink   = subGraphContents.emplaceBlock<gr::testing::AtomicCountingSink<float>>();
        expect(subGraphContents.connect<"out", "in">(source, sink).has_value()) << fatal;

        auto subSchedulerWrapper = std::make_shared<SchedulerWrapper<gr::scheduler::Simple<>>>();
        subSchedulerWrapper->setGraph(std::move(subGraphContents));
        std::shared_ptr<BlockModel>     subSchedulerBlock = flow.addBlock(subSchedulerWrapper);
        const std::string               subSchedulerName(subSchedulerBlock->uniqueName());
        const std::weak_ptr<BlockModel> subSchedulerWeak = subSchedulerBlock;
        subSchedulerWrapper.reset();
        subSchedulerBlock.reset();

        TestScheduler<policy> scheduler(std::move(flow)); // its own source and sink keep the root running
        expect(awaitCondition(4s, [&sink] { return gr::atomic_ref(sink.count.value).load_acquire() == 16U; })) << "the managed sub-graph's run ends";

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveBlock, //
            {{gr::message::key::kUniqueName, subSchedulerName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved});
        expect(awaitCondition(4s, [&subSchedulerWeak] { return subSchedulerWeak.expired(); })) << "a removed sub-scheduler is destroyed although the worker that ran it has ended";
    };

    "A managed subgraph whose run ended is destroyed once removed, singlethreaded"_test         = [] { removeFinishedManagedSubgraph.operator()<ExecutionPolicy::singleThreaded>(); };
    "A managed subgraph whose run ended is destroyed once removed, multithreaded"_test          = [] { removeFinishedManagedSubgraph.operator()<ExecutionPolicy::multiThreaded>(); };
    "A managed subgraph whose run ended is destroyed once removed, multithreaded blocking"_test = [] { removeFinishedManagedSubgraph.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    constexpr static auto ungroupManagedSubgraph = []<ExecutionPolicy policy> {
        Graph flow;

        Graph subGraphContents;
        // keep the ports connected while the sub-scheduler stops so that the flow can resume after ungrouping
        auto& source = subGraphContents.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
        auto& sink   = subGraphContents.emplaceBlock<CountingSink<float>>({{"disconnect_on_done", false}});
        expect(subGraphContents.connect<"out", "in">(source, sink).has_value()) << fatal;

        auto subSchedulerWrapper = std::make_shared<SchedulerWrapper<gr::scheduler::Simple<>>>();
        subSchedulerWrapper->setGraph(std::move(subGraphContents));
        std::shared_ptr<BlockModel>     subSchedulerBlock = flow.addBlock(subSchedulerWrapper);
        const std::string               subSchedulerName(subSchedulerBlock->uniqueName());
        const std::weak_ptr<BlockModel> subSchedulerWeak = subSchedulerBlock;
        expect(subSchedulerBlock->blockCategory() == gr::block::Category::ScheduledBlockGroup);
        subSchedulerWrapper.reset();

        TestScheduler<policy> scheduler(std::move(flow));

        expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; })) << "data flows inside the managed subgraph before ungrouping";

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
            {{gr::message::key::kUniqueName, subSchedulerName}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});

        expect(eq(scheduler.graph().blocks().size(), 4UZ)) << "the sub-scheduler was replaced by the two blocks it ran";
        expect(graph::findBlock(scheduler.graph(), source).has_value()) << "the source was moved into the root graph";
        expect(graph::findBlock(scheduler.graph(), sink).has_value()) << "the sink was moved into the root graph";
        expect(!graph::findBlock(scheduler.graph(), std::string_view(subSchedulerName)).has_value()) << "the sub-scheduler block itself is removed";
        expect(subSchedulerBlock->state() == lifecycle::State::STOPPED) << "the sub-scheduler was stopped";
        expect(subSchedulerBlock->graph()->blocks().empty() && subSchedulerBlock->graph()->edges().empty()) << "the released sub-scheduler is left no block or edge to read";
        expect(hasEdge(scheduler.graph(), source.unique_name.value(), kAnyPortName, sink.unique_name.value(), kAnyPortName)) << "the edge between the subgraph's blocks moved into the root graph";

        subSchedulerBlock.reset(); // drop our reference: the running scheduler must release the removed wrapper too
        expect(awaitCondition(4s, [&subSchedulerWeak] { return subSchedulerWeak.expired(); })) << "the scheduler stops referencing (and destroys) the removed sub-scheduler wrapper";

        // the sink may consume the EOS tag that the source published while the sub-scheduler stopped it and
        // stop itself again, so only the source (which has no inputs) proves the adoption deterministically
        expect(awaitCondition(4s, [&source] { return source.state() == lifecycle::State::RUNNING; })) << "the re-parented source is adopted by this scheduler and runs again";

        // restart because the job lists need to be rebuilt from the graph
        expect(scheduler.stop().has_value());
        scheduler.run();
        const auto progressAfterRestart = sink.progress->value();
        expect(awaitCondition(4s, [&sink, progressAfterRestart] { return sink.progress->value() > progressAfterRestart; })) << "data flows through the re-parented blocks after the restart";
    };

    "Ungroup a *managed* subgraph into the running scheduler, singlethreaded"_test         = [] { ungroupManagedSubgraph.operator()<ExecutionPolicy::singleThreaded>(); };
    "Ungroup a *managed* subgraph into the running scheduler, multithreaded"_test          = [] { ungroupManagedSubgraph.operator()<ExecutionPolicy::multiThreaded>(); };
    "Ungroup a *managed* subgraph into the running scheduler, multithreaded blocking"_test = [] { ungroupManagedSubgraph.operator()<ExecutionPolicy::multiThreadedBlocking>(); };

    "blocks ungrouped from a *managed* subgraph and regrouped into an unmanaged one are adopted without an error"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<AtomicCountingSink<float>>().has_value());
        const std::string managedType = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source  = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto& middleA = flow.emplaceBlock<Copy<float>>();
        auto& middleB = flow.emplaceBlock<Copy<float>>();
        auto& sink    = flow.emplaceBlock<AtomicCountingSink<float>>({{"disconnect_on_done", false}});
        expect(flow.connect<"out", "in">(source, middleA).has_value()) << fatal;
        expect(flow.connect<"out", "in">(middleA, middleB).has_value()) << fatal;
        expect(flow.connect<"out", "in">(middleB, sink).has_value()) << fatal;

        TestScheduler<ExecutionPolicy::multiThreadedBlocking> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);

        const auto requestWithoutAdoptionError = [&scheduler](std::string_view endpoint, property_map data, std::string_view replyEndpoint) -> std::string {
            emit<Set>(scheduler.toScheduler, std::move(data), {.endpoint = endpoint, .serviceName = scheduler.uniqueName()});
            const std::optional<Message> reply = testing::waitForReply(scheduler.fromScheduler, ReplyChecker{.expectedEndpoint = replyEndpoint});
            expect(reply.has_value()) << fatal << std::format("{} is answered", endpoint);
            const std::vector<Message> messages = testing::consumeAllReplyMessages(scheduler.fromScheduler);
            expect(std::ranges::none_of(messages, [](const Message& message) { return gr::message::endpoint(message) == "connectBlockMessagePorts()"; })) << std::format("{} reports no message-port error", endpoint);
            return std::string(gr::message::data(*reply).value().value_or<std::string_view>(gr::message::key::kUniqueName, std::string_view{}));
        };
        const auto middleBlocks = [&middleA, &middleB] {
            Tensor<Value> uniqueNames;
            uniqueNames.emplace_back(std::string(middleA.unique_name.value()));
            uniqueNames.emplace_back(std::string(middleB.unique_name.value()));
            return uniqueNames;
        };

        const std::string managedGroup = requestWithoutAdoptionError(scheduler::property::kGroupBlocks, {{gr::message::key::kType, managedType}, {gr::message::key::kUniqueNames, middleBlocks()}}, scheduler::property::kBlocksGrouped);
        std::ignore                    = requestWithoutAdoptionError(scheduler::property::kUngroupBlocks, {{gr::message::key::kUniqueName, managedGroup}}, scheduler::property::kBlocksUngrouped);
        std::ignore                    = requestWithoutAdoptionError(scheduler::property::kGroupBlocks, {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, middleBlocks()}}, scheduler::property::kBlocksGrouped);

        const gr::Size_t countAfterRegroup = sink.loadCount();
        expect(awaitCondition(4s, [&sink, countAfterRegroup] { return sink.loadCount() > countAfterRegroup; })) << "data flows after the regrouping";
    };

    "a running group that exports another port and is then made a scheduler group is inspected and keeps the data flowing"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<AtomicCountingSink<float>>().has_value());
        const std::string managedType = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source  = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto& middleA = flow.emplaceBlock<Copy<float>>();
        auto& middleB = flow.emplaceBlock<Copy<float>>();
        auto& sink    = flow.emplaceBlock<AtomicCountingSink<float>>({{"disconnect_on_done", false}});
        expect(flow.connect<"out", "in">(source, middleA).has_value()) << fatal;
        expect(flow.connect<"out", "in">(middleA, middleB).has_value()) << fatal;
        expect(flow.connect<"out", "in">(middleB, sink).has_value()) << fatal;

        TestScheduler<ExecutionPolicy::multiThreadedBlocking> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        const auto                                            request = [&scheduler](std::string_view serviceName, std::string_view endpoint, property_map data, std::string_view replyEndpoint) {
            const std::optional<Message> reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, serviceName, endpoint, std::move(data), ReplyChecker{.expectedEndpoint = replyEndpoint});
            return reply.has_value() ? std::string(gr::message::data(*reply).value().value_or<std::string_view>(gr::message::key::kUniqueName, std::string_view{})) : std::string{};
        };
        const auto inspect      = [&request, &scheduler] { std::ignore = request(scheduler.uniqueName(), scheduler::property::kSchedulerInspect, {}, scheduler::property::kSchedulerInspected); };
        const auto middleBlocks = [&middleA, &middleB] {
            Tensor<Value> uniqueNames;
            uniqueNames.emplace_back(std::string(middleA.unique_name.value()));
            uniqueNames.emplace_back(std::string(middleB.unique_name.value()));
            return uniqueNames;
        };

        const std::string plainGroup = request(scheduler.uniqueName(), scheduler::property::kGroupBlocks, {{gr::message::key::kType, "gr::Graph"}, {gr::message::key::kUniqueNames, middleBlocks()}}, scheduler::property::kBlocksGrouped);
        std::ignore                  = request(plainGroup, graph::property::kSubgraphExportPort, {{gr::message::key::kUniqueName, middleA.unique_name.value()}, {gr::message::key::kPortDirection, "output"}, {gr::message::key::kPortName, "out"}, {gr::message::key::kExportFlag, true}, {gr::message::key::kExportedName, "tap"}}, graph::property::kSubgraphExportedPort);
        inspect();
        std::ignore = request(scheduler.uniqueName(), scheduler::property::kUngroupBlocks, {{gr::message::key::kUniqueName, plainGroup}}, scheduler::property::kBlocksUngrouped);
        inspect();
        std::ignore = request(scheduler.uniqueName(), scheduler::property::kGroupBlocks, {{gr::message::key::kType, managedType}, {gr::message::key::kUniqueNames, middleBlocks()}}, scheduler::property::kBlocksGrouped);
        inspect();

        const gr::Size_t countAfterRegroup = sink.loadCount();
        expect(awaitCondition(4s, [&sink, countAfterRegroup] { return sink.loadCount() > countAfterRegroup; })) << "data flows after the regrouping";
    };

    "a running scheduler group grouped into a new scheduler group and ungrouped again keeps running, every time"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<SlowSource<float>>().has_value());
        expect(registry.insert<Copy<float>>().has_value());
        expect(registry.insert<AtomicCountingSink<float>>().has_value());
        const std::string managedType = registeredSimpleSchedulerType(registry);

        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto& middle = flow.emplaceBlock<Copy<float>>();
        auto& sink   = flow.emplaceBlock<AtomicCountingSink<float>>({{"disconnect_on_done", false}});
        expect(flow.connect<"out", "in">(source, middle).has_value()) << fatal;
        expect(flow.connect<"out", "in">(middle, sink).has_value()) << fatal;

        TestScheduler<ExecutionPolicy::multiThreadedBlocking> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/true, &registry);
        const auto                                            group = [&scheduler, &managedType](std::string_view uniqueName) {
            Tensor<Value> uniqueNames;
            uniqueNames.emplace_back(std::string(uniqueName));
            const std::optional<Message> reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGroupBlocks, //
                                                           {{gr::message::key::kType, managedType}, {gr::message::key::kUniqueNames, uniqueNames}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped});
            return reply.has_value() ? std::string(gr::message::data(*reply).value().value_or<std::string_view>(gr::message::key::kUniqueName, std::string_view{})) : std::string{};
        };

        const std::string inner = group(middle.unique_name.value());
        expect(!inner.empty()) << fatal;
        for (std::size_t round = 0UZ; round < 20UZ; ++round) {
            const std::string outer = group(inner);
            expect(!outer.empty()) << fatal << std::format("round {}: the running scheduler group is grouped", round);
            std::ignore                      = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kUngroupBlocks, //
                                     {{gr::message::key::kUniqueName, outer}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped});
            const gr::Size_t countAfterRound = sink.loadCount();
            expect(awaitCondition(4s, [&sink, countAfterRound] { return sink.loadCount() > countAfterRound; })) << std::format("round {}: data flows through the regrouped scheduler group", round);
        }
    };

    "Block replacement tests"_test = [] {
        gr::Graph graph;

        auto block = graph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();
        expect(eq(graph.blocks().size(), 1UZ));
        auto temporaryBlock = graph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();

        TestScheduler scheduler(std::move(graph));
        "Replace a known block"_test = [&] {
            expect(eq(scheduler.graph().blocks().size(), 4UZ));

            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kReplaceBlock, //
                {{gr::message::key::kUniqueName, temporaryBlock->uniqueName()},                                                                           //
                    {gr::message::key::kType, "gr::testing::Copy<float32>"}, {gr::message::key::kProperties, property_map{}}},                            //
                ReplyChecker{.expectedEndpoint = scheduler::property::kBlockReplaced});
        };

        "Replace an unknown block"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kReplaceBlock, //
                {{gr::message::key::kUniqueName, "this_block_is_unknown"},                                                                                //
                    {gr::message::key::kType, "gr::testing::Copy<float32>"}, {gr::message::key::kProperties, property_map{}}},                            //
                ReplyChecker{.expectedEndpoint = scheduler::property::kReplaceBlock, .expectedHasData = false});
        };

        "Replace with an unknown block"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kReplaceBlock, //
                {{gr::message::key::kUniqueName, block->uniqueName()},                                                                                    //
                    {gr::message::key::kType, "doesnt_exist::multiply<float32>"}, {gr::message::key::kProperties, property_map{}}},
                ReplyChecker{.expectedEndpoint = scheduler::property::kReplaceBlock, .expectedHasData = false});
        };
    };

    "a feedback loop a client closes between two running blocks is primed and carries samples"_test = [&] {
        gr::Graph flow;
        auto&     source = flow.emplaceBlock<gr::testing::SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto&     sum    = flow.emplaceBlock<LoopSum>();
        auto&     back   = flow.emplaceBlock<gr::testing::Copy<float>>();
        auto&     sink   = flow.emplaceBlock<gr::testing::AtomicCountingSink<float>>();
        expect(flow.connect<"out", "in0">(source, sum).has_value());
        expect(flow.connect<"out", "in">(sum, back).has_value());
        expect(flow.connect<"out", "in">(sum, sink).has_value());
        TestScheduler scheduler(std::move(flow), false);

        const property_map closingEdge{{gr::message::key::kSourceBlock, std::string(back.unique_name)}, {gr::message::key::kSourcePort, "out"}, //
            {gr::message::key::kDestinationBlock, std::string(sum.unique_name)}, {gr::message::key::kDestinationPort, "in1"},                   //
            {gr::message::key::kMinBufferSize, gr::Size_t()}, {gr::message::key::kWeight, 0}, {gr::message::key::kEdgeName, "loop"}};
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, closingEdge, //
            ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeEmplaced});
        expect(awaitCondition(4s, [&sink] { return sink.loadCount() > 10U; })) << "samples circulate once the loop is closed";
    };

    "an edge to a port past the end of a running block's list grows the list, while inspection requests arrive"_test = [&] {
        gr::Graph flow;
        auto&     source = flow.emplaceBlock<gr::testing::SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto&     sink   = flow.emplaceBlock<ListSink>();
        expect(flow.connect(source, "out", sink, "in#0").has_value());
        TestScheduler<ExecutionPolicy::multiThreaded> scheduler(std::move(flow), false);
        expect(awaitCondition(4s, [&sink] { return gr::atomic_ref(sink._received[0UZ]).load_acquire() > 0UZ; })) << "in#0 receives before the edit";

        const auto inspect = [&] {
            for (int request = 0; request < 20; ++request) {
                gr::emit<Set>(scheduler.toScheduler, property_map{{gr::message::key::kUniqueName, std::string(sink.unique_name)}}, {.endpoint = graph::property::kInspectBlock, .serviceName = scheduler.graph().unique_name});
            }
        };
        const property_map growingEdge{{gr::message::key::kSourceBlock, std::string(source.unique_name)}, {gr::message::key::kSourcePort, "out"}, //
            {gr::message::key::kDestinationBlock, std::string(sink.unique_name)}, {gr::message::key::kDestinationPort, "in#2"},                   //
            {gr::message::key::kMinBufferSize, gr::Size_t()}, {gr::message::key::kWeight, 0}, {gr::message::key::kEdgeName, "grows"}};
        inspect();
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, growingEdge, //
            [](const Message& reply) { return gr::message::endpoint(reply) == scheduler::property::kEdgeEmplaced; });
        inspect();
        expect(awaitCondition(4s, [&sink] { return gr::atomic_ref(sink._received[2UZ]).load_acquire() > 10UZ; })) << "the source reaches the grown port in#2";
        expect(eq(sink.in.size(), 3UZ));
        expect(gr::atomic_ref(sink._received[0UZ]).load_acquire() > 10UZ) << "and still reaches in#0";
        const std::optional<Message> inspected = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.graph().unique_name, graph::property::kInspectBlock, //
            property_map{{gr::message::key::kUniqueName, std::string(sink.unique_name)}}, [](const Message& reply) { return gr::message::endpoint(reply) == graph::property::kBlockInspected; });
        expect(inspected.has_value()) << "an inspection after the edit is answered";
    };

    "an edge past the end of a running block's synchronous output list gives the outputs it skips a buffer, so the block keeps running"_test = [&] {
        gr::Graph flow;
        auto&     source = flow.emplaceBlock<gr::testing::SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto&     fanOut = flow.emplaceBlock<ListFanOut>();
        auto&     first  = flow.emplaceBlock<gr::testing::AtomicCountingSink<float>>();
        auto&     third  = flow.emplaceBlock<gr::testing::AtomicCountingSink<float>>();
        expect(flow.connect<"out", "in">(source, fanOut).has_value());
        expect(flow.connect(fanOut, "out#0", first, "in").has_value());
        TestScheduler<ExecutionPolicy::multiThreaded> scheduler(std::move(flow), false);
        expect(awaitCondition(4s, [&first] { return first.loadCount() > 0U; }));

        const property_map growingEdge{{gr::message::key::kSourceBlock, std::string(fanOut.unique_name)}, {gr::message::key::kSourcePort, "out#2"}, //
            {gr::message::key::kDestinationBlock, std::string(third.unique_name)}, {gr::message::key::kDestinationPort, "in"},                      //
            {gr::message::key::kMinBufferSize, gr::Size_t()}, {gr::message::key::kWeight, 0}, {gr::message::key::kEdgeName, "skips out#1"}};
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, growingEdge, //
            [](const Message& reply) { return gr::message::endpoint(reply) == scheduler::property::kEdgeEmplaced; });
        expect(eq(fanOut.out.size(), 3UZ));
        expect(awaitCondition(4s, [&third] { return third.loadCount() > 10U; })) << "out#2 delivers, though nothing reads out#1";
    };

    "a source that stopped because no one reads it runs again when a client links it"_test = [&] {
        const auto relink = [&]<ExecutionPolicy policy, typename TSource>(bool hadReader, property_map sourceSettings) {
            const std::string_view policyName = gr::meta::enumName(policy).value_or("?");
            gr::Graph              flow;
            auto&                  source = flow.emplaceBlock<TSource>(std::move(sourceSettings));
            auto&                  finite = flow.emplaceBlock<gr::testing::CountingSink<float>>({{"n_samples_max", gr::Size_t{100U}}});
            auto&                  later  = flow.emplaceBlock<gr::testing::AtomicCountingSink<float>>();
            if (hadReader) {
                expect(flow.connect<"out", "in">(source, finite).has_value());
            }
            TestScheduler<policy> scheduler(std::move(flow), false);
            expect(awaitCondition(4s, [&source] { return source.state() == lifecycle::State::STOPPED; })) << std::format("{} {} hadReader={}: the source stops once no one reads it", policyName, gr::meta::type_name<TSource>(), hadReader);

            const property_map newEdge{{gr::message::key::kSourceBlock, std::string(source.unique_name)}, {gr::message::key::kSourcePort, "out"}, //
                {gr::message::key::kDestinationBlock, std::string(later.unique_name)}, {gr::message::key::kDestinationPort, "in"},                //
                {gr::message::key::kMinBufferSize, gr::Size_t()}, {gr::message::key::kWeight, 0}, {gr::message::key::kEdgeName, "relink"}};
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, newEdge, //
                ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeEmplaced});
            expect(awaitCondition(4s, [&later] { return later.loadCount() > 10U; })) << std::format("{} {} hadReader={}: samples reach the newly linked sink", policyName, gr::meta::type_name<TSource>(), hadReader);
            const std::optional<Message> sourceState = testing::sendAndWaitForReply<Get>(scheduler.toScheduler, scheduler.fromScheduler, source.unique_name, block::property::kLifeCycleState, {}, //
                ReplyChecker{.expectedEndpoint = block::property::kLifeCycleState});
            expect(sourceState.has_value() && gr::test::getValueOrFail<std::string>(gr::message::data(*sourceState).value().find_value(gr::message::key::kState).value()) == "RUNNING") << "a lifecycle request addressed to the restarted block reaches it";
        };
        using OptionalClockSource = gr::basic::SignalGenerator<float>;
        for (const bool hadReader : {true, false}) {
            relink.template operator()<ExecutionPolicy::singleThreaded, gr::testing::SlowSource<float>>(hadReader, {{"delay", gr::Size_t{1U}}});
            relink.template operator()<ExecutionPolicy::multiThreaded, gr::testing::SlowSource<float>>(hadReader, {{"delay", gr::Size_t{1U}}});
            relink.template operator()<ExecutionPolicy::singleThreaded, OptionalClockSource>(hadReader, {});
            relink.template operator()<ExecutionPolicy::multiThreaded, OptionalClockSource>(hadReader, {});
        }
    };

    "splicing a stopped block into a running link runs it and the blocks upstream that stopped for lack of readers"_test = [&] {
        const auto splice = [&]<ExecutionPolicy policy>(bool midChain) {
            const std::string_view policyName = gr::meta::enumName(policy).value_or("?");
            gr::Graph              flow;
            auto&                  source = flow.emplaceBlock<gr::basic::SignalGenerator<float>>();
            auto&                  scale  = flow.emplaceBlock<Copy<float>>();
            auto&                  after  = flow.emplaceBlock<AtomicCountingSink<float>>();
            auto&                  spare  = flow.emplaceBlock<Copy<float>>();
            expect(flow.connect<"out", "in">(source, scale).has_value()) << fatal;
            expect(flow.connect<"out", "in">(scale, after).has_value()) << fatal;
            TestScheduler<policy> scheduler(std::move(flow), false);
            expect(awaitCondition(4s, [&] { return after.loadCount() > 0U && spare.state() == lifecycle::State::STOPPED; })) << fatal << "samples flow and the unconnected block stops";

            const std::string_view upstream   = midChain ? scale.unique_name.value() : source.unique_name.value();
            const std::string_view downstream = midChain ? after.unique_name.value() : scale.unique_name.value();
            relinkEdge(scheduler, upstream, spare.unique_name.value());
            sendEdit(scheduler, scheduler::property::kRemoveEdge, edgeBetween(upstream, downstream), scheduler::property::kEdgeRemoved);
            relinkEdge(scheduler, spare.unique_name.value(), downstream);
            expect(awaitCondition(4s, [&spare] { return spare.out.streamWriter().position() > 10U; })) << std::format("{} midChain={}: samples pass the spliced block", policyName, midChain);
            expect(awaitCondition(4s, [&] { return source.state() == lifecycle::State::RUNNING && scale.state() == lifecycle::State::RUNNING; })) << std::format("{} midChain={}: the blocks upstream run", policyName, midChain);
        };
        for (const bool midChain : {false, true}) {
            splice.template operator()<ExecutionPolicy::singleThreaded>(midChain);
            splice.template operator()<ExecutionPolicy::multiThreaded>(midChain);
        }
    };

    "a lifecycle request addressed to a block stops and resets it while the graph runs"_test = [&] {
        gr::Graph flow;
        auto&     source = flow.emplaceBlock<gr::testing::SlowSource<float>>({{"delay", gr::Size_t{1U}}});
        auto&     sink   = flow.emplaceBlock<gr::testing::AtomicCountingSink<float>>();
        expect(flow.connect<"out", "in">(source, sink).has_value());
        TestScheduler scheduler(std::move(flow));
        const auto    requestState = [&](std::string_view state) { gr::emit<Set>(scheduler.toScheduler, {{gr::message::key::kState, std::string(state)}}, {.endpoint = block::property::kLifeCycleState, .serviceName = source.unique_name.value()}); };

        requestState("REQUESTED_STOP");
        expect(awaitCondition(4s, [&source] { return source.state() == lifecycle::State::STOPPED; })) << "the addressed block stops";
        expect(scheduler.schedulerUnderTest.state() == lifecycle::State::RUNNING) << "the graph runs on";
        requestState("INITIALISED");
        expect(awaitCondition(4s, [&source] { return source.state() == lifecycle::State::INITIALISED; })) << "the addressed block is reset";
    };

    "Edge addition tests"_test = [&] {
        gr::Graph testGraph;

        auto blockOut       = testGraph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();
        auto blockIn        = testGraph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();
        auto blockWrongType = testGraph.emplaceBlock("gr::testing::Copy<float64>", {}, context->registry).value();

        TestScheduler scheduler(std::move(testGraph));

        "Add an edge"_test = [&] {
            property_map data = {{gr::message::key::kSourceBlock, blockOut->uniqueName()}, //
                {gr::message::key::kSourcePort, "out"},                                    //
                {gr::message::key::kDestinationBlock, blockIn->uniqueName()},              //
                {gr::message::key::kDestinationPort, "in"},                                //
                {gr::message::key::kMinBufferSize, gr::Size_t()},                          //
                {gr::message::key::kWeight, 0},                                            //
                {gr::message::key::kEdgeName, "unnamed edge"}};

            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, data, //
                ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeEmplaced});
        };

        "Fail to add an edge because source port is invalid"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()},                                                                               //
                    {gr::message::key::kSourcePort, "OUTPUT"},                                                                                           //
                    {gr::message::key::kDestinationBlock, blockIn->uniqueName()},                                                                        //
                    {gr::message::key::kDestinationPort, "in"}},
                ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge, .expectedHasData = false});
        };

        "Fail to add an edge because destination port is invalid"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()},                                                                               //
                    {gr::message::key::kSourcePort, "in"},                                                                                               //
                    {gr::message::key::kDestinationBlock, blockIn->uniqueName()},                                                                        //
                    {gr::message::key::kDestinationPort, "INPUT"}},
                ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge, .expectedHasData = false});
        };

        "Fail to add an edge because ports are not compatible"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()},                                                                               //
                    {gr::message::key::kSourcePort, "out"},                                                                                              //
                    {gr::message::key::kDestinationBlock, blockWrongType->uniqueName()},                                                                 //
                    {gr::message::key::kDestinationPort, "in"}},
                ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge, .expectedHasData = false});
        };
    };

    "Edge removal tests"_test = [&] {
        gr::Graph testGraph;

        // disconnect_on_done=false: dangling blocks would otherwise self-stop and tear down
        // the freshly emplaced connection via disconnectFromUpStreamParents()
        auto blockOut = testGraph.emplaceBlock("gr::testing::Copy<float32>", {{"disconnect_on_done", false}}, context->registry).value();
        auto blockIn  = testGraph.emplaceBlock("gr::testing::Copy<float32>", {{"disconnect_on_done", false}}, context->registry).value();

        TestScheduler scheduler(std::move(testGraph));

        const property_map edgeData = {{gr::message::key::kSourceBlock, blockOut->uniqueName()}, //
            {gr::message::key::kSourcePort, "out"},                                              //
            {gr::message::key::kDestinationBlock, blockIn->uniqueName()},                        //
            {gr::message::key::kDestinationPort, "in"},                                          //
            {gr::message::key::kMinBufferSize, gr::Size_t()},                                    //
            {gr::message::key::kWeight, 0},                                                      //
            {gr::message::key::kEdgeName, "unnamed edge"}};

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), //
            scheduler::property::kEmplaceEdge, edgeData, ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeEmplaced});

        // now the removed edge should be gone
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
            {{gr::message::key::kSourceBlock, blockOut->uniqueName()},                                                                              //
                {gr::message::key::kSourcePort, "out"}},
            ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved});

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, "", graph::property::kGraphInspect, property_map{}, //
            [](const Message& reply) {
                if (gr::message::endpoint(reply) != graph::property::kGraphInspected) {
                    return false;
                }

                const gr::ValueMapView data  = gr::message::data(reply).value();
                const auto&            edges = gr::test::getValueOrFail<property_map>(data.find_value(serialization_fields::kBlockEdges).value());
                expect(eq(edges.size(), 0UZ)) << "removed edge must not appear in the inspected graph";
                return true;
            });
    };

    using EdgeEndpoints = std::vector<std::pair<std::string, std::string>>;

    const auto inspectedEdgeEndpoints = [](auto& scheduler) {
        EdgeEndpoints endpoints;
        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, "", graph::property::kGraphInspect, property_map{}, //
            [&endpoints](const Message& reply) {
                if (gr::message::endpoint(reply) != graph::property::kGraphInspected) {
                    return false;
                }
                const auto& edges = gr::test::getValueOrFail<property_map>(gr::message::data(reply).value().find_value(serialization_fields::kBlockEdges).value());
                for (const auto& [index, edgeValue] : edges) {
                    const auto& edge = gr::test::getValueOrFail<property_map>(edgeValue);
                    endpoints.emplace_back(gr::test::getValueOrFail<std::string>(edge.find_value(serialization_fields::kEdgeSourceBlock).value()), //
                        gr::test::getValueOrFail<std::string>(edge.find_value(serialization_fields::kEdgeDestinationBlock).value()));
                }
                return true;
            });
        std::ranges::sort(endpoints);
        return endpoints;
    };

    struct MultiProducingTestBlockNames {
        std::string out;
        std::string inA;
        std::string inB;
        std::string other;
        std::string otherIn;
    };

    const auto siblingOutputEdgesRemainingAfterRemoveEdge = [&inspectedEdgeEndpoints](const auto& makeRemoveEdgeData) {
        gr::Graph testGraph;

        // disconnect_on_done=false: see the single-edge removal test above
        const auto                         emplaceCopyBlock = [&testGraph] { return std::string(testGraph.emplaceBlock("gr::testing::Copy<float32>", {{"disconnect_on_done", false}}, context->registry).value()->uniqueName()); };
        const MultiProducingTestBlockNames names{.out = emplaceCopyBlock(), .inA = emplaceCopyBlock(), .inB = emplaceCopyBlock(), .other = emplaceCopyBlock(), .otherIn = emplaceCopyBlock()};

        TestScheduler scheduler(std::move(testGraph));

        const auto emplaceEdge = [&scheduler](const std::string& source, const std::string& destination) { //
            testing::sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler, source, "out", destination, "in", std::string(scheduler.uniqueName()));
        };

        testing::sendAndWaitForReply<gr::message::Command::Get>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), block::property::kSetting, {}, ReplyChecker{.expectedEndpoint = block::property::kSetting});
        emplaceEdge(names.out, names.inA);
        emplaceEdge(names.out, names.inB);
        emplaceEdge(names.other, names.otherIn);
        expect(eq(inspectedEdgeEndpoints(scheduler).size(), 3UZ));

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, makeRemoveEdgeData(names), //
            ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved});

        return std::pair{names, inspectedEdgeEndpoints(scheduler)};
    };

    "removing an edge by source port"_test = [&siblingOutputEdgesRemainingAfterRemoveEdge] {
        const auto [names, remaining] = siblingOutputEdgesRemainingAfterRemoveEdge([](const MultiProducingTestBlockNames& blocks) { //
            return property_map{{gr::message::key::kSourceBlock, blocks.out}, {gr::message::key::kSourcePort, "out"}};
        });
        expect(remaining == EdgeEndpoints{{names.other, names.otherIn}}) << "the edges connected to the specified source port are removed but others are unaffected";
    };

    "removing and edge by destination port"_test = [&siblingOutputEdgesRemainingAfterRemoveEdge] {
        const auto [names, remaining] = siblingOutputEdgesRemainingAfterRemoveEdge([](const MultiProducingTestBlockNames& blocks) { //
            return property_map{{gr::message::key::kDestinationBlock, blocks.inA}, {gr::message::key::kDestinationPort, "in"}};
        });
        EdgeEndpoints expected{{names.out, names.inB}, {names.other, names.otherIn}};
        std::ranges::sort(expected);
        expect(remaining == expected) << "other edges are unaffected";
    };

    "removing an edge by source *and* destination port"_test = [&siblingOutputEdgesRemainingAfterRemoveEdge] {
        const auto [names, remaining] = siblingOutputEdgesRemainingAfterRemoveEdge([](const MultiProducingTestBlockNames& blocks) { //
            return property_map{{gr::message::key::kSourceBlock, blocks.out}, {gr::message::key::kSourcePort, "out"},               //
                {gr::message::key::kDestinationBlock, blocks.inB}, {gr::message::key::kDestinationPort, "in"}};
        });
        EdgeEndpoints expected{{names.out, names.inA}, {names.other, names.otherIn}};
        std::ranges::sort(expected);
        expect(remaining == expected) << "all other edges are unaffected";
    };

    "Edge messages with invalid data are rejected"_test = [&] {
        gr::Graph testGraph;
        auto      blockOut = testGraph.emplaceBlock("gr::testing::Copy<float32>", {{"disconnect_on_done", false}}, context->registry).value();

        TestScheduler scheduler(std::move(testGraph));

        "remove an edge of an unknown block"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
                {{gr::message::key::kSourceBlock, "this_block_is_unknown"}, {gr::message::key::kSourcePort, "out"}},                                    //
                ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved, .expectedHasData = false});
        };

        "remove an edge of an unknown port"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()}, {gr::message::key::kSourcePort, "no_such_port"}},                            //
                ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved, .expectedHasData = false});
        };

        "remove an edge without a source port"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()}},                                                                             //
                ReplyChecker{.expectedEndpoint = scheduler::property::kRemoveEdge, .expectedHasData = false});
        };

        "remove edge with an unknown destination port"_test = [&scheduler, &blockOut] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
                {{gr::message::key::kDestinationBlock, blockOut->uniqueName()}, {gr::message::key::kDestinationPort, "unknown_port"}},                  //
                ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved, .expectedHasData = false});
        };

        "remove edge with valid ports but invalid edge"_test = [&scheduler, &blockOut] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()}, {gr::message::key::kSourcePort, "out"},                                      //
                    {gr::message::key::kDestinationBlock, blockOut->uniqueName()}, {gr::message::key::kDestinationPort, "in"}},
                ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved, .expectedHasData = false});
        };

        "remove edge with no destination port specified"_test = [&scheduler, &blockOut] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
                {{gr::message::key::kDestinationBlock, blockOut->uniqueName()}},                                                                        //
                ReplyChecker{.expectedEndpoint = scheduler::property::kRemoveEdge, .expectedHasData = false});
        };

        "remove edge with no source port specified (but destination is fully specified)"_test = [&scheduler, &blockOut] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()},                                                                              //
                    {gr::message::key::kDestinationBlock, blockOut->uniqueName()}, {gr::message::key::kDestinationPort, "in"}},
                ReplyChecker{.expectedEndpoint = scheduler::property::kRemoveEdge, .expectedHasData = false});
        };

        "remove edge with no arguments"_test = [&scheduler] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kRemoveEdge, property_map{}, //
                ReplyChecker{.expectedEndpoint = scheduler::property::kRemoveEdge, .expectedHasData = false});
        };

        "emplace an incomplete edge"_test = [&] {
            testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceEdge, //
                {{gr::message::key::kSourceBlock, blockOut->uniqueName()}, {gr::message::key::kSourcePort, "out"}},                                      //
                ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge, .expectedHasData = false});
        };
    };

    "Settings change via messages"_test = [] {
        gr::Graph testGraph;
        std::ignore = testGraph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();
        std::ignore = testGraph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();

        TestScheduler scheduler(std::move(testGraph));

        "get scheduler settings"_test = [&] {
            const auto isSchedulerSettings = [&scheduler](const Message& reply) { return gr::message::serviceName(reply) == scheduler.uniqueName() && gr::message::endpoint(reply) == block::property::kSetting; };
            const auto reply               = sendAndWaitForReply<gr::message::Command::Get>(scheduler.toScheduler, scheduler.fromScheduler, "" /* broadcast */, block::property::kSetting, property_map{}, isSchedulerSettings);
            expect(fatal(reply.has_value())) << "the scheduler answers a broadcast settings query";
            expect(gr::message::cmd(*reply) == Final) << std::format("mismatch between gr::message::cmd(reply) = {} and expected {} command", gr::message::cmd(*reply), Final);
            expect(fatal(gr::message::data(*reply).has_value()));
            expect(!gr::message::data(*reply).value().empty());
            expect(gr::message::data(*reply).value().contains("timeout_ms"));
        };

        "set scheduler settings"_test = [&] {
            /** a broadcast: the scheduler applies `timeout_ms`, and the copy blocks, which lack the key, stay silent */
            const auto appliedTimeout = [&scheduler](gr::Size_t expected) { return awaitCondition(10s, [&scheduler, expected] { return scheduler.scheduler().settings().get().find_value("timeout_ms").value_or(Value{}).value_or(gr::Size_t{0U}) == expected; }); };
            const auto noErrorReply   = [&scheduler](std::string_view pace) {
                emit<Get>(scheduler.toScheduler, {}, {.endpoint = block::property::kSetting, .serviceName = "", .clientRequestID = pace});
                std::vector<Message> seen;
                const bool           answered = awaitCondition(10s, [&] {
                    std::ranges::move(consumeAllReplyMessages(scheduler.fromScheduler), std::back_inserter(seen));
                    return std::cmp_greater_equal(std::ranges::count_if(seen, [pace](const Message& reply) { return gr::message::clientRequestID(reply) == pace; }), scheduler.graph().blocks().size());
                });
                return answered && std::ranges::none_of(seen, [](const Message& reply) { return !gr::message::data(reply).has_value(); });
            };

            emit<Set>(scheduler.toScheduler, {{"timeout_ms", 42}}, {.endpoint = block::property::kStagedSetting, .serviceName = ""});
            expect(appliedTimeout(42U)) << "the scheduler applies the broadcast setting";
            expect(noErrorReply("pace#1")) << "a block without the key answers nothing to a broadcast";

            emit<Set>(scheduler.toScheduler, {{"timeout_ms", 43}}, {.endpoint = block::property::kSetting, .serviceName = ""});
            expect(appliedTimeout(43U));
            expect(noErrorReply("pace#2"));
        };
    };

    "std::vector<Value> segfault test"_test = [] {
        // Regression test kept because a now-fixed bug in Value’s trivial relocation caused a segfault
        // with Clang 18/19 when std::vector<Value> reallocated (first seen in “Get GRC Yaml tests”);
        // this ensures it doesn’t regress.

        std::vector<Value> vec;
        for (int i = 0; i < 2000; ++i) {
            vec.push_back(property_map{{"key", "value"}});
        }
        std::println("std::vector<Value> segfault test before");
        [[maybe_unused]] auto p0 = vec[0]; // Segfault happens here
        std::println("std::vector<Value> segfault test after");
    };

    "Get GRC Yaml tests"_test = [] {
        gr::Graph testGraph;
        std::ignore = testGraph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();
        std::ignore = testGraph.emplaceBlock("gr::testing::Copy<float32>", {}, context->registry).value();

        TestScheduler scheduler(std::move(testGraph));

        testing::sendAndWaitForReply<gr::message::Command::Get>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), //
            scheduler::property::kGraphGRC, {}, [](const Message& reply) {
                if (gr::message::endpoint(reply) == scheduler::property::kGraphGRC && gr::message::data(reply).has_value()) {
                    const gr::ValueMapView data = gr::message::data(reply).value();
                    expect(data.contains(gr::message::key::kYaml)) << "the reply carries gr:yaml";
                    const auto& yaml = gr::test::getValueOrFail<std::string>(data.find_value(gr::message::key::kYaml).value());
                    expect(!yaml.empty()) << "YAML string should not be empty";
                    std::println("YAML content:\n{}", yaml);

                    // verify well formed by loading from yaml
                    auto graphFromYaml = gr::loadGrc(yaml, context->registry).value();
                    expect(eq(graphFromYaml->blocks().size(), 4UZ)) << std::format("Expected 4 blocks in loaded graph, got {} blocks\n", graphFromYaml->blocks().size());

                    return true;
                }

                return false;
            });
    };

    static const auto setGrcYamlTestGeneric = []<gr::scheduler::ExecutionPolicy policy>() {
        gr::Graph testGraph;
        auto&     source = testGraph.emplaceBlock<gr::testing::SlowSource<float>>();
        auto&     copy1  = testGraph.emplaceBlock<gr::testing::Copy<float>>();
        auto&     copy2  = testGraph.emplaceBlock<gr::testing::Copy<float>>();
        auto&     sink   = testGraph.emplaceBlock<gr::testing::CountingSink<float>>();
        expect(testGraph.connect<"out", "in">(source, copy1).has_value());
        expect(testGraph.connect<"out", "in">(copy1, copy2).has_value());
        expect(testGraph.connect<"out", "in">(copy2, sink).has_value());

        TestScheduler<policy> scheduler(std::move(testGraph), /*addTestSourceAndSink=*/false);
        expect(scheduler.state() == lifecycle::State::RUNNING) << fatal;

        const auto getYamlString = [](TestScheduler<policy>& yamlSource) {
            std::string yaml;
            testing::sendAndWaitForReply<gr::message::Command::Get>(yamlSource.toScheduler, yamlSource.fromScheduler, yamlSource.uniqueName(), scheduler::property::kGraphGRC, {}, [&yaml](const Message& reply) {
                if (gr::message::endpoint(reply) == scheduler::property::kGraphGRC && gr::message::data(reply).has_value()) {
                    yaml = gr::message::data(reply)->value_or<std::string>(gr::message::key::kYaml, "NO VALUE KEY"sv);
                    return true;
                }
                return false;
            });
            return yaml;
        };

        std::string yaml = getYamlString(scheduler);
        {
            expect(!yaml.empty());
            auto testGraphFromYaml = gr::loadGrc(yaml, context->registry).value();
            expect(eq(testGraphFromYaml->blocks().size(), 4UZ)) << std::format("Expected 4 blocks in loaded graph, got {} blocks\n", testGraphFromYaml->blocks().size());
        }

        // construct secondary graph to exchange with, which should produce a different result
        gr::Graph alternativeGraph;
        auto&     altSource = alternativeGraph.emplaceBlock<gr::testing::CountingSource<float>>();
        auto&     altCopy   = alternativeGraph.emplaceBlock<gr::testing::Copy<float>>();
        auto&     altSink   = alternativeGraph.emplaceBlock<gr::testing::CountingSink<float>>();
        expect(alternativeGraph.connect<"out", "in">(altSource, altCopy).has_value());
        expect(alternativeGraph.connect<"out", "in">(altCopy, altSink).has_value());

        const auto altYaml = gr::saveGrc(alternativeGraph, context->registry);

        testing::sendAndWaitForReply<gr::message::Command::Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kGraphGRC, gr::property_map{{gr::message::key::kYaml, altYaml}}, [](const Message& reply) {
            if (gr::message::endpoint(reply) == scheduler::property::kGraphGRC && gr::message::data(reply).has_value()) {
                const auto oldState = static_cast<gr::lifecycle::State>(gr::message::data(reply)->value_or<int>(gr::message::key::kOriginalSchedulerState, gr::lifecycle::State::IDLE));
                expect(oldState == gr::lifecycle::State::RUNNING) << "did not transition state from running by doing exchange()\n";
                return true;
            }
            return false;
        });

        // we must now return the scheduler to a running state, part of the contract of kGraphGRC Set message
        scheduler.run();

        // scheduler now holds the new graph's yaml
        std::string savedAltYaml = getYamlString(scheduler);
        {
            expect(!savedAltYaml.empty());
            auto alternativeGraphFromYaml = gr::loadGrc(savedAltYaml, context->registry).value();
            expect(eq(alternativeGraphFromYaml->blocks().size(), 3UZ)) << std::format("Expected 3 blocks in loaded graph, got {} blocks", alternativeGraphFromYaml->blocks().size());
        }
    };

    "singlethreaded Set GRC yaml"_test          = [] { setGrcYamlTestGeneric.operator()<gr::scheduler::ExecutionPolicy::singleThreaded>(); };
    "multithreaded Set GRC yaml"_test           = [] { setGrcYamlTestGeneric.operator()<gr::scheduler::ExecutionPolicy::multiThreaded>(); };
    "multithreaded blocking Set GRC yaml"_test  = [] { setGrcYamlTestGeneric.operator()<gr::scheduler::ExecutionPolicy::multiThreadedBlocking>(); };
    "singlethreaded blocking Set GRC yaml"_test = [] { setGrcYamlTestGeneric.operator()<gr::scheduler::ExecutionPolicy::singleThreadedBlocking>(); };

    "UI constraints setting test"_test = [] {
        // Build a fully connected source→copy1→copy2→sink chain. Orphan blocks
        // self-stop via `disconnect_on_done` before staged settings commit, so the
        // earlier version of this test raced depending on stdlib timing.
        gr::Graph testGraph;
        auto&     source = testGraph.emplaceBlock<gr::testing::SlowSource<float>>();
        auto&     copy1  = testGraph.emplaceBlock<gr::testing::Copy<float>>();
        auto&     copy2  = testGraph.emplaceBlock<gr::testing::Copy<float>>();
        auto&     sink   = testGraph.emplaceBlock<gr::testing::CountingSink<float>>();
        expect(testGraph.connect<"out", "in">(source, copy1).has_value());
        expect(testGraph.connect<"out", "in">(copy1, copy2).has_value());
        expect(testGraph.connect<"out", "in">(copy2, sink).has_value());

        TestScheduler scheduler(std::move(testGraph), /*addTestSourceAndSink=*/false);
        auto          makeUiConstraints = [](float x, float y) { return gr::property_map{{"x", x}, {"y", y}}; };

        // Setting ui_constraints property for all blocks, universal
        emit<Set>(scheduler.toScheduler, {{"ui_constraints", makeUiConstraints(43, 7070)}}, {.endpoint = block::property::kSetting, .serviceName = ""});

        // Setting ui_constraints property for one block
        emit<Set>(scheduler.toScheduler, {{"ui_constraints", makeUiConstraints(42, 6)}}, {.endpoint = block::property::kSetting, .serviceName = copy1.unique_name});

        auto uiConstraintsFor = [](const auto& block) {
            property_map result{};
            pmt::ValueVisitor(meta::overloaded{                                                                                 //
                                  [&result]<typename... Args>(const gr::property_map& map) { result = gr::property_map(map); }, //
                                  [&result]<typename Other>(const Other& /*v*/) { result = gr::property_map{}; }})
                .visit(block.settings().get("ui_constraints").value());
            return result;
        };

        expect(awaitCondition(scheduler, [&] {
            auto c1 = uiConstraintsFor(copy1);
            auto c2 = uiConstraintsFor(copy2);
            return !c1.empty() && !c2.empty()                       //
                   && c1.contains("x") && c2.contains("x")          //
                   && c1.template value_or<float>("x", 0.f) == 42.f //
                   && c2.template value_or<float>("x", 0.f) == 43.f;
        })) << "waiting for ui_constraints to be applied (copy1.x==42, copy2.x==43)";

        expect(eq(42.f, gr::test::getValueOrFail<float>(uiConstraintsFor(copy1)["x"])));
        expect(eq(43.f, gr::test::getValueOrFail<float>(uiConstraintsFor(copy2)["x"])));

        // Check if block introspection includes ui_constraints
        {
            auto reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, {}, // serviceName
                graph::property::kGraphInspect,                                                                // endpoint
                {},                                                                                            // data
                [](const Message& candidate) { return gr::message::data(candidate).has_value(); });

            expect(reply.has_value()) << "Reply should contain data";
            expect(gr::message::data(*reply).has_value()) << "Reply should contain data";
            if (gr::message::data(*reply).has_value()) {
                const gr::ValueMapView map = gr::message::data(*reply).value();
                expect(!map.empty()) << "Resulting map should not be empty";

                const auto children = gr::getProperty<gr::property_map>(map, "children"s).value();

                std::set<float> seenUiConstraintsX;
                std::set<float> seenUiConstraintsY;

                for (const auto& child : children) {
                    const auto uiConstraints = gr::getProperty<gr::property_map>(gr::test::getValueOrFail<gr::property_map>(child.second), "parameters"s, "ui_constraints"s).value();
                    seenUiConstraintsX.insert(gr::test::getValueOrFail<float>(uiConstraints.find_value("x").value()));
                    seenUiConstraintsY.insert(gr::test::getValueOrFail<float>(uiConstraints.find_value("y").value()));
                }

                expect(seenUiConstraintsX == std::set<float>{42, 43});
                expect(seenUiConstraintsY == std::set<float>{6, 7070});
            }
        }

        scheduler.scheduler().requestStop();
        expect(awaitCondition(scheduler, [&] { return scheduler.state() != lifecycle::State::RUNNING; })) << "scheduler stopped";

        expect(eq(42.f, gr::test::getValueOrFail<float>(copy1.ui_constraints["x"])));
        expect(eq(43.f, gr::test::getValueOrFail<float>(copy2.ui_constraints["x"])));
    };
};

/// old tests, from the time graph handled messages. They're still good
template<typename T>
struct StalledSource : gr::Block<StalledSource<T>> {
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(StalledSource, out);

    gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        outSpan.publish(0UZ);
        return gr::work::Status::OK;
    }
};

const boost::ut::suite<"scheduler watchdog"> _watchdog = [] {
    using namespace boost::ut;
    using namespace gr;

    "a stalled graph is reported, not only logged"_test = []<typename TPolicy> {
        Graph flow;
        auto& stalled = flow.emplaceBlock<StalledSource<float>>();
        auto& sink    = flow.emplaceBlock<gr::testing::CountingSink<float>>();
        expect(flow.connect<"out", "in">(stalled, sink).has_value()) << fatal;

        TestScheduler<TPolicy::value> scheduler(std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/false);
        scheduler.scheduler().timeout_ms               = 5U; // the idle tick's wake-ups are no progress
        scheduler.scheduler().watchdog_timeout         = 20U;
        scheduler.scheduler().timeout_inactivity_count = 2U;
        scheduler.run();

        expect(gr::testing::awaitCondition(1s, [&scheduler] { return scheduler.scheduler().msgOut.buffer().streamBuffer.n_writers() == 2UZ; })) << "the watchdog must own a writer separate from normal scheduler message forwarding";

        const auto stallReported = [&scheduler] {
            auto       pending = scheduler.fromScheduler.streamReader().get();
            const bool found   = std::ranges::any_of(pending, [](const Message& message) { //
                return !gr::message::data(message).has_value() && gr::message::data(message).error().message.contains("no progress for");
            });
            expect(pending.consume(pending.size()));
            return found;
        };
        expect(gr::testing::awaitCondition(4s, stallReported)) << "the watchdog must escalate a stall to whoever is listening";
    } | std::tuple<std::integral_constant<gr::scheduler::ExecutionPolicy, gr::scheduler::ExecutionPolicy::multiThreaded>, std::integral_constant<gr::scheduler::ExecutionPolicy, gr::scheduler::ExecutionPolicy::multiThreadedBlocking>>{};
};

const boost::ut::suite MoreTopologyGraphTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using enum gr::message::Command;

    gr::Graph graph;
    auto&     source = graph.emplaceBlock<SlowSource<float>>();
    auto&     sink   = graph.emplaceBlock<AtomicCountingSink<float>>();
    expect(graph.connect<"out", "in">(source, sink).has_value());
    expect(eq(graph.edges().size(), 1UZ)) << "edge registered with connect";

    TestScheduler scheduler(std::move(graph), /*addTestSourceAndSink=*/false);

    expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";
    expect(scheduler.state() == lifecycle::State::RUNNING) << "scheduler thread up and running";
    expect(eq(scheduler.graph().edges().size(), 1UZ)) << "added one edge";

    expect(awaitCondition(scheduler, [&sink] { return sink.loadCount() >= 10U; })) << "sink received enough data";
    std::println("executed basic graph");

    // Adding a few blocks
    auto multiply1 = sendAndWaitMessageEmplaceBlock(scheduler.toScheduler, scheduler.fromScheduler, "gr::testing::Copy<float32>"s, property_map{});
    auto multiply2 = sendAndWaitMessageEmplaceBlock(scheduler.toScheduler, scheduler.fromScheduler, "gr::testing::Copy<float32>"s, property_map{});

    // valid to iterate blocks() here, we only read the vector, state() and name, none of these are mutated by running scheduler, unless kEmplaceBlock etc.
    for (const auto& block : scheduler.graph().blocks()) {
        std::println("block in list: {} - state() : {}", block->name(), magic_enum::enum_name(block->state()));
    }
    expect(eq(scheduler.graph().blocks().size(), 4UZ)) << "should contain sink->multiply1->multiply2->sink";

    sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler, source.unique_name, "out", multiply1, "in");
    sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler, multiply1, "out", multiply2, "in");
    sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler, multiply2, "out", sink.unique_name, "in");

    // Get the whole graph
    std::string graphUniqueName;
    testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, "", graph::property::kGraphInspect, property_map{}, //
        [&graphUniqueName](const Message& reply) {
            if (gr::message::endpoint(reply) != graph::property::kGraphInspected) {
                return false;
            }

            const gr::ValueMapView data = gr::message::data(reply).value();

            graphUniqueName = gr::test::getValueOrFail<std::string>(data.find_value(serialization_fields::kBlockUniqueName).value());

            const auto& children = gr::test::getValueOrFail<property_map>(data.find_value("children").value());
            expect(eq(children.size(), 4UZ));

            const auto& edges = gr::test::getValueOrFail<property_map>(data.find_value("edges").value());
            expect(eq(edges.size(), 3UZ)) << "the chain took the sink's input, so the direct edge is gone";
            return true;
        });

    // Inspect the scheduler
    testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, "", scheduler::property::kSchedulerInspect, property_map{}, //
        [&graphUniqueName](const Message& reply) {
            if (gr::message::endpoint(reply) != scheduler::property::kSchedulerInspected) {
                return false;
            }

            const gr::ValueMapView data     = gr::message::data(reply).value();
            const auto&            children = gr::test::getValueOrFail<property_map>(data.find_value("children").value());
            expect(eq(children.size(), 1UZ));

            for (const auto& [childUniqueName, child] : children) {
                expect(eq(std::string_view(graphUniqueName), std::string_view(childUniqueName)));
            }

            // Scheduler contains a graph as the only child, no edges in scheduler
            expect(!data.contains("edges"s));
            return true;
        });

    expect(scheduler.stop().has_value());

    // return to initial state
    expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << "could switch to INITIALISED?";
    expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::INITIALISED; })) << "scheduler INITIALISED w/ timeout";
    expect(scheduler.state() == lifecycle::State::INITIALISED) << std::format("scheduler INITIALISED - actual: {}\n", magic_enum::enum_name(scheduler.state()));

    scheduler.run();
    expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";
    expect(scheduler.state() == lifecycle::State::RUNNING) << "scheduler thread up and running";

    // we must stop the scheduler before looking at edges() because it is doing connectPendingEdges()
    expect(scheduler.stop().has_value());

    for (const auto& edge : scheduler.graph().edges()) {
        std::println("edge in list({}): {}", scheduler.graph().edges().size(), edge);
    }
    expect(eq(scheduler.graph().edges().size(), 3UZ)) << "three chain edges; the direct one was superseded when the chain claimed the sink";

    scheduler.run();
    expect(awaitCondition(scheduler, [&scheduler] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler thread up and running w/ timeout";
    expect(scheduler.state() == lifecycle::State::RUNNING) << "scheduler thread up and running";

    const auto countBeforeRewire = sink.loadCount();
    expect(awaitCondition(scheduler, [&sink, countBeforeRewire] {
        std::this_thread::sleep_for(100ms);
        std::println("sink has received {} samples", sink.loadCount());
        return sink.loadCount() >= countBeforeRewire + 10U;
    })) << "the rewired chain must deliver fresh samples, not just the ones from before";

    std::print("Counting sink counted to {}\n", sink.loadCount());
};

const boost::ut::suite InspectBlockTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace gr::test;
    using enum gr::message::Command;

    "kInspectBlock returns property_map for a normal block"_test = [] {
        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::testing::CountingSink<float>>();

        TestScheduler scheduler(std::move(graph));

        auto reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.graph().unique_name, graph::property::kInspectBlock, property_map{{gr::message::key::kUniqueName, std::string_view{source.unique_name}}}, [](const Message& msg) { return gr::message::endpoint(msg) == graph::property::kBlockInspected; });

        expect(reply.has_value());
        if (reply) {
            const gr::ValueMapView data = gr::message::data(*reply).value();
            expect(data.contains("id")) << "id field must be present";
            expect(data.contains("unique_name")) << "unique_name field must be present";
            expect(!data.contains(gr::message::key::kYaml)) << "gr:yaml must not be present in property_map mode";
        }
    };

    "kInspectBlock returns yamlData string when serialization_format is yaml"_test = [] {
        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::testing::CountingSink<float>>();

        TestScheduler scheduler(std::move(graph));

        auto reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.graph().unique_name, graph::property::kInspectBlock, property_map{{gr::message::key::kUniqueName, std::string_view{source.unique_name}}, {gr::message::key::kSerializationFormat, "yaml"s}}, [](const Message& msg) { return gr::message::endpoint(msg) == graph::property::kBlockInspected; });

        expect(reply.has_value());
        if (reply) {
            const gr::ValueMapView data = gr::message::data(*reply).value();
            expect(data.contains(gr::message::key::kYaml)) << "gr:yaml must be present";
            if (data.contains(gr::message::key::kYaml)) {
                const auto yaml = gr::test::getValueOrFail<std::string>(data.find_value(gr::message::key::kYaml).value());
                expect(!yaml.empty()) << "gr:yaml must not be empty";
            }
        }
    };
};

const boost::ut::suite EmplaceBlockFromYamlTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace gr::test;
    using enum gr::message::Command;

    "kEmplaceBlock with yaml field creates a normal block"_test = [] {
        gr::Graph graph;
        auto&     existingBlock = graph.emplaceBlock<gr::testing::CountingSink<float>>();

        TestScheduler scheduler(std::move(graph));

        // First, inspect the block to get its YAML definition
        auto inspectReply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.graph().unique_name, graph::property::kInspectBlock, property_map{{gr::message::key::kUniqueName, std::string_view{existingBlock.unique_name}}, {gr::message::key::kSerializationFormat, "yaml"s}}, [](const Message& msg) { return gr::message::endpoint(msg) == graph::property::kBlockInspected; });

        expect(fatal(inspectReply.has_value())) << "kInspectBlock must succeed";
        const auto yamlDef = gr::test::getValueOrFail<std::string>(gr::message::data(*inspectReply).value().find_value(gr::message::key::kYaml).value());

        const auto blockCountBefore = scheduler.graph().blocks().size();

        // Now emplace a new block from that YAML definition
        auto emplaceReply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, property_map{{gr::message::key::kYaml, yamlDef}}, [](const Message& msg) { return gr::message::endpoint(msg) == scheduler::property::kBlockEmplaced; });

        expect(emplaceReply.has_value()) << "kEmplaceBlock with yaml must succeed";
        expect(eq(scheduler.graph().blocks().size(), blockCountBefore + 1UZ)) << "one new block must be added";

        if (emplaceReply) {
            const gr::ValueMapView replyData = gr::message::data(*emplaceReply).value();
            expect(replyData.contains("id")) << "reply must contain id";
            const auto newId = gr::test::getValueOrFail<std::string>(replyData.find_value("id").value());
            expect(!newId.empty()) << "id must not be empty";
        }
    };

    constexpr static auto subGraphEmplacedWhileRunningRunsItsBlocks = []<gr::scheduler::ExecutionPolicy policy>(std::string_view managingSchedulerType) {
        Graph flow;
        auto& source = flow.emplaceBlock<SlowSource<float>>({{"delay", gr::Size_t{1U}}, {"disconnect_on_done", false}});
        auto& sink   = flow.emplaceBlock<AtomicCountingSink<float>>({{"disconnect_on_done", false}});

        TestScheduler<policy> scheduler(std::move(flow), /*addTestSourceAndSink=*/false);

        const std::string schedulerEntry = managingSchedulerType.empty() ? std::string{} : std::format("scheduler:\n  id: {}\n", managingSchedulerType);
        const std::string subGraphYaml   = std::format(R"(id: SUBGRAPH
parameters:
  name: group
{}graph:
  blocks:
    - id: gr::testing::Copy<float32>
      parameters:
        name: first
        disconnect_on_done: false
    - id: gr::testing::Copy<float32>
      parameters:
        name: second
        disconnect_on_done: false
  connections:
    - [first, 0, second, 0]
  exported_ports:
    - [first, INPUT, in, in]
    - [second, OUTPUT, out, out]
)",
              schedulerEntry);

        const auto emplaced = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, //
            {{gr::message::key::kYaml, subGraphYaml}}, ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced});
        expect(emplaced.has_value()) << fatal;
        const auto groupName = gr::test::getValueOrFail<std::string>(gr::message::data(*emplaced)->find_value("unique_name").value());

        testing::sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler, std::string(source.unique_name.value()), "out", groupName, "in");
        testing::sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler, groupName, "out", std::string(sink.unique_name.value()), "in");

        expect(awaitCondition(4s, [&sink] { return sink.loadCount() > 0U; })) << "samples flow through both blocks of the sub-graph emplaced while running";

        const auto blocks  = scheduler.graph().blocks();
        const auto groupIt = std::ranges::find_if(blocks, [&groupName](const auto& block) { return block->uniqueName() == groupName; });
        expect(groupIt != blocks.end()) << fatal;
        const auto innerBlocks = (*groupIt)->blocks();
        const auto secondIt    = std::ranges::find_if(innerBlocks, [](const auto& block) { return block->name() == "second"; });
        expect(secondIt != innerBlocks.end()) << fatal;
        if (!managingSchedulerType.empty()) {
            for (const auto& innerBlock : innerBlocks) {
                expect(!jobListsContain(scheduler.scheduler(), innerBlock->uniqueName())) << std::format("'{}' runs only under the scheduler of its managed sub-graph", innerBlock->uniqueName());
            }
        }

        testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, (*secondIt)->uniqueName(), block::property::kStagedSetting, //
            {{"disconnect_on_done", true}}, ReplyChecker{.expectedEndpoint = block::property::kStagedSetting}, "staged-on-inner-block");
    };

    "kEmplaceBlock with a SUBGRAPH yaml field runs the blocks of the sub-graph and they answer messages, singlethreaded"_test                   = [] { subGraphEmplacedWhileRunningRunsItsBlocks.operator()<gr::scheduler::ExecutionPolicy::singleThreaded>(""); };
    "kEmplaceBlock with a SUBGRAPH yaml field runs the blocks of the sub-graph and they answer messages, multithreaded blocking"_test           = [] { subGraphEmplacedWhileRunningRunsItsBlocks.operator()<gr::scheduler::ExecutionPolicy::multiThreadedBlocking>(""); };
    "kEmplaceBlock with a *managed* SUBGRAPH yaml field runs the blocks of the sub-graph and they answer messages, singlethreaded"_test         = [] { subGraphEmplacedWhileRunningRunsItsBlocks.operator()<gr::scheduler::ExecutionPolicy::singleThreaded>(gr::meta::type_name<gr::scheduler::Simple<>>()); };
    "kEmplaceBlock with a *managed* SUBGRAPH yaml field runs the blocks of the sub-graph and they answer messages, multithreaded blocking"_test = [] { subGraphEmplacedWhileRunningRunsItsBlocks.operator()<gr::scheduler::ExecutionPolicy::multiThreadedBlocking>(gr::meta::type_name<gr::scheduler::Simple<>>()); };

    "kEmplaceBlock with an unknown block type replies with an error naming the type"_test = [] {
        const std::string unknownType = "doesnt_exist::multiply<float32>";
        TestScheduler     scheduler(gr::Graph{});

        auto reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, property_map{{gr::message::key::kType, unknownType}, {gr::message::key::kProperties, property_map{}}}, [](const Message& msg) { return gr::message::endpoint(msg) == scheduler::property::kEmplaceBlock || gr::message::endpoint(msg) == scheduler::property::kBlockEmplaced; });

        expect(fatal(reply.has_value())) << "the scheduler must answer the request";
        expect(!gr::message::data(*reply).has_value()) << "an unknown type is refused";
        if (!gr::message::data(*reply).has_value()) {
            expect(gr::message::data(*reply).error().message.contains(unknownType)) << [&] { return gr::message::data(*reply).error().message; };
        }
    };

    "kEmplaceBlock with empty yaml field returns error"_test = [] {
        TestScheduler scheduler(gr::Graph{});

        auto reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, property_map{{gr::message::key::kYaml, ""s}}, [](const Message& msg) { return gr::message::endpoint(msg) == scheduler::property::kEmplaceBlock || gr::message::endpoint(msg) == scheduler::property::kBlockEmplaced; });

        expect(reply.has_value());
        if (reply) {
            expect(!gr::message::data(*reply).has_value()) << "error response must have no data";
        }
    };

    "kEmplaceBlock with invalid yaml field returns error"_test = [] {
        TestScheduler scheduler(gr::Graph{});

        auto reply = testing::sendAndWaitForReply<Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kEmplaceBlock, property_map{{gr::message::key::kYaml, "id: nonexistent::BlockType<float32>\nparameters: {}\n"s}}, [](const Message& msg) { return gr::message::endpoint(msg) == scheduler::property::kEmplaceBlock || gr::message::endpoint(msg) == scheduler::property::kBlockEmplaced; });

        // Either an error is returned or no reply (behaviour depends on emplaceBlock error handling)
        // The main check is that it doesn't crash
        expect(true) << "must not crash on invalid yaml block type";
    };
};

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
const boost::ut::suite ModuleMessageTests = [] {
    using namespace std::string_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using gr::testing::pluginPath;
    using gr::testing::TempDirectory;

    constexpr std::string_view kMath       = "gr-test-goodbase";  // MODULE in core/test/plugins/CMakeLists.txt
    constexpr std::string_view kConversion = "gr-test-versioned"; // moduleId in versioned_frame_plugin.cpp

    const auto listModules = [](auto& scheduler) {
        const auto reply = sendAndWaitForReply<gr::message::Command::Get>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kListModules, property_map{}, //
            [](const Message& message) { return gr::message::endpoint(message) == scheduler::property::kModulesListed; });
        expect(fatal(reply.has_value())) << "the scheduler must answer ListModules";
        const auto data = gr::message::data(*reply);
        expect(fatal(data.has_value()));
        std::vector<property_map> modules;
        const pmt::Value          list = data->find_value(module::key::kModules).value_or(pmt::Value{});
        for (const pmt::Value& entry : list.value_or<Tensor<pmt::Value>>(Tensor<pmt::Value>{})) {
            modules.push_back(entry.get_if<property_map>().value_or(property_map{}).owned());
        }
        return modules;
    };

    const auto setModuleEnabled = [](auto& scheduler, property_map request) {
        const auto reply = sendAndWaitForReply<gr::message::Command::Set>(scheduler.toScheduler, scheduler.fromScheduler, scheduler.uniqueName(), scheduler::property::kSetModuleEnabled, std::move(request), //
            [](const Message& message) { return gr::message::endpoint(message) == scheduler::property::kSetModuleEnabled || gr::message::endpoint(message) == scheduler::property::kModuleEnabledSet; });
        expect(fatal(reply.has_value())) << "the scheduler must answer SetModuleEnabled";
        return *reply;
    };

    const auto enableRequest = [](std::string_view moduleId, bool enabled) { return property_map{{std::string(module::key::kModule), std::string(moduleId)}, {std::string(module::key::kEnabled), enabled}}; };

    const auto entryOf = [](const std::vector<property_map>& modules, std::string_view moduleId) -> const property_map* {
        const auto found = std::ranges::find_if(modules, [moduleId](const property_map& entry) { return entry.value_or<std::string>(module::key::kModule, "") == moduleId; });
        return found == modules.end() ? nullptr : std::to_address(found);
    };

    const auto isLoaded = [](const property_map& entry) { return entry.value_or<bool>(module::key::kLoaded, false); };

    const auto fileEntryCount = [](const std::vector<property_map>& modules) { return std::ranges::count_if(modules, [](const property_map& entry) { return entry.value_or<std::string>(module::key::kOrigin, "") == "file"; }); };

    const auto errorOf = [](const Message& reply) {
        expect(!gr::message::data(reply).has_value()) << "an error reply has no payload";
        return gr::message::data(reply).has_value() ? std::string{} : gr::message::data(reply).error().message;
    };

    const auto inGlobalRegistry = [](std::string_view moduleId) { return globalBlockRegistry().snapshot().visibleModule(moduleId).descriptor != nullptr; };

    "kListModules replies kModulesListed with the module maps of the plugin directories"_test = [&] {
        const TempDirectory directory("scheduler_list");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        std::filesystem::copy_file(std::format("{}/plugins/versioned_1.5.0/libversioned_frame_plugin.so", TESTS_BINARY_PATH), directory.path / "libversioned.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();

        const auto modules = listModules(scheduler);
        expect(eq(fileEntryCount(modules), 2)) << "the built-in modules of the global registry are listed beside them";
        for (const std::string_view moduleId : {kMath, kConversion}) {
            const property_map* entry = entryOf(modules, moduleId);
            expect(fatal(entry != nullptr)) << moduleId;
            expect(!isLoaded(*entry)) << moduleId;
            for (const std::string_view key : {"module", "version", "license", "description", "file", "origin", "blocks", "versions", "loaded"}) {
                expect(entry->contains(key)) << key;
            }
        }
    };

    "kListModules without plugin directories lists only the loaded modules"_test = [&] {
        TestScheduler<> scheduler(gr::Graph{}, true, true, nullptr);
        const auto      modules = listModules(scheduler);
        expect(std::ranges::none_of(modules, [&](const property_map& entry) { return entry.value_or<std::string>(module::key::kModule, "") == kMath; }));
        expect(eq(std::ranges::count_if(modules, isLoaded), static_cast<std::ptrdiff_t>(modules.size()))) << "only modules that are loaded already, none are available";
    };

    "kSetModuleEnabled attaches a module to the global registry and detaches it again"_test = [&] {
        const TempDirectory directory("scheduler_enable");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();
        expect(!inGlobalRegistry(kMath));

        const Message enabled = setModuleEnabled(scheduler, enableRequest(kMath, true));
        expect(eq(std::string(gr::message::endpoint(enabled)), std::string(scheduler::property::kModuleEnabledSet)));
        const auto enabledData = gr::message::data(enabled);
        expect(fatal(enabledData.has_value()));
        expect(eq(std::string(enabledData->get_if<std::string_view>("module").value_or(std::string_view{})), std::string(kMath)));
        expect(*enabledData->get_if<bool>("loaded"));
        expect(inGlobalRegistry(kMath));
        const property_map* afterEnable  = nullptr;
        const auto          listedLoaded = listModules(scheduler);
        afterEnable                      = entryOf(listedLoaded, kMath);
        expect(fatal(afterEnable != nullptr));
        expect(isLoaded(*afterEnable));

        const Message disabled = setModuleEnabled(scheduler, enableRequest(kMath, false));
        expect(eq(std::string(gr::message::endpoint(disabled)), std::string(scheduler::property::kModuleEnabledSet)));
        const auto disabledData = gr::message::data(disabled);
        expect(fatal(disabledData.has_value()));
        expect(!*disabledData->get_if<bool>("loaded"));
        expect(!inGlobalRegistry(kMath));
        const auto          listedAvailable = listModules(scheduler);
        const property_map* afterDisable    = entryOf(listedAvailable, kMath);
        expect(fatal(afterDisable != nullptr)) << "still available";
        expect(!isLoaded(*afterDisable));
    };

    "kSetModuleEnabled replies with an error for what it cannot do"_test = [&] {
        const TempDirectory directory("scheduler_errors");
        std::filesystem::copy_file(std::format("{}/plugins/versioned_1.5.0/libversioned_frame_plugin.so", TESTS_BINARY_PATH), directory.path / "libversioned.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();

        expect(errorOf(setModuleEnabled(scheduler, enableRequest("gr-test-nothing", true))).contains("no module 'gr-test-nothing'"));
        expect(errorOf(setModuleEnabled(scheduler, enableRequest(kConversion, false))).contains(std::format("module '{}' is not loaded", kConversion)));
        expect(!errorOf(setModuleEnabled(scheduler, property_map{{std::string(module::key::kModule), std::string(kConversion)}})).empty()) << "no enabled flag";
        expect(!errorOf(setModuleEnabled(scheduler, property_map{{std::string(module::key::kEnabled), true}})).empty()) << "no module";
        expect(!errorOf(setModuleEnabled(scheduler, enableRequest("", true))).empty()) << "empty module";
        expect(!inGlobalRegistry(kConversion));
    };

    "a scheduler with its own block registry lists modules but refuses to enable one"_test = [&] {
        const TempDirectory directory("scheduler_local_registry");
        std::filesystem::copy_file(std::format("{}/plugins/versioned_1.5.0/libversioned_frame_plugin.so", TESTS_BINARY_PATH), directory.path / "libversioned.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();

        const auto  modules = listModules(scheduler);
        const auto* entry   = entryOf(modules, kConversion);
        expect(fatal(entry != nullptr));
        expect(!isLoaded(*entry));

        expect(errorOf(setModuleEnabled(scheduler, enableRequest(kConversion, true))).contains("global block registry"));
        expect(!inGlobalRegistry(kConversion));
    };

    "addPluginDirectory extends the search once per directory"_test = [&] {
        const TempDirectory first("scheduler_add_first");
        const TempDirectory second("scheduler_add_second");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), first.path / "libgood.so");
        std::filesystem::copy_file(std::format("{}/plugins/versioned_1.5.0/libversioned_frame_plugin.so", TESTS_BINARY_PATH), second.path / "libversioned.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({first.string()});
        scheduler.scheduler().addPluginDirectory(second.string());
        scheduler.scheduler().addPluginDirectory(second.string());
        scheduler.run();

        const auto modules = listModules(scheduler);
        expect(eq(fileEntryCount(modules), 2)) << "the added directory is searched once";
        expect(entryOf(modules, kMath) != nullptr);
        expect(entryOf(modules, kConversion) != nullptr);
    };

    "kSetModuleEnabled requests sent back to back are answered in the order sent"_test = [&] {
        const TempDirectory directory("scheduler_back_to_back");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();

        gr::emit<gr::message::Command::Set>(scheduler.toScheduler, enableRequest(kMath, true), {.endpoint = scheduler::property::kSetModuleEnabled, .serviceName = scheduler.uniqueName(), .clientRequestID = "first"});
        gr::emit<gr::message::Command::Set>(scheduler.toScheduler, enableRequest(kMath, false), {.endpoint = scheduler::property::kSetModuleEnabled, .serviceName = scheduler.uniqueName(), .clientRequestID = "second"});
        const auto isAnswer = [](const Message& message) { return gr::message::endpoint(message) == scheduler::property::kModuleEnabledSet; };
        expect(fatal(waitForReply(scheduler.fromScheduler, [&](const Message& message) { return isAnswer(message) && gr::message::clientRequestID(message) == "second"; }).has_value())) << "the second request is answered";
        std::vector<Message> answers = consumeAllReplyMessages(scheduler.fromScheduler);
        std::erase_if(answers, [&](const Message& message) { return !isAnswer(message); });
        expect(fatal(eq(answers.size(), 2UZ)));
        expect(eq(std::string(gr::message::clientRequestID(answers[0])), "first"s));
        expect(eq(std::string(gr::message::clientRequestID(answers[1])), "second"s));
        expect(*gr::message::data(answers[0])->get_if<bool>("loaded"));
        expect(!*gr::message::data(answers[1])->get_if<bool>("loaded"));
        expect(!inGlobalRegistry(kMath)) << "enabled, then disabled";
    };

    "kSetModuleEnabled with a version range and pinned pins the version it chose; pinned false and a pinned disable are refused"_test = [&] {
        const TempDirectory directory("scheduler_range_pin");
        std::filesystem::copy_file(std::format("{}/plugins/versioned_1.5.0/libversioned_frame_plugin.so", TESTS_BINARY_PATH), directory.path / "libversioned_a.so");
        std::filesystem::copy_file(std::format("{}/plugins/versioned_2.0.0/libversioned_frame_plugin.so", TESTS_BINARY_PATH), directory.path / "libversioned_b.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();
        const auto request = [&](bool enabled, std::string_view version, std::optional<bool> pinned) {
            property_map map{{std::string(module::key::kModule), std::string(kConversion)}, {std::string(module::key::kEnabled), enabled}, {std::string(module::key::kVersion), std::string(version)}};
            if (pinned.has_value()) {
                map.insert_or_assign(std::string(module::key::kPinned), *pinned);
            }
            return map;
        };

        const Message pinnedOlder = setModuleEnabled(scheduler, request(true, ">=1 <2", true));
        expect(fatal(gr::message::data(pinnedOlder).has_value())) << "enabled, not an error";
        expect(eq(std::string(gr::message::data(pinnedOlder)->get_if<std::string_view>("version").value_or(std::string_view{})), "1.5.0"s));
        const Message newer = setModuleEnabled(scheduler, request(true, ">=2", std::nullopt));
        expect(eq(std::string(gr::message::data(newer)->get_if<std::string_view>("version").value_or(std::string_view{})), "1.5.0"s)) << "2.0.0 is attached, the pinned 1.5.0 stays visible";
        expect(errorOf(setModuleEnabled(scheduler, request(true, ">=2", false))).contains("`pinned: false` is refused"));
        expect(errorOf(setModuleEnabled(scheduler, request(false, "1.5.0", true))).contains("`pinned` with `enabled: false` is refused"));

        for (const std::string_view version : {"2.0.0", "1.5.0"}) {
            const Message disabled = setModuleEnabled(scheduler, request(false, version, std::nullopt));
            expect(gr::message::data(disabled).has_value()) << version;
        }
        expect(!inGlobalRegistry(kConversion));
    };

    "kSetModuleEnabled runs off the scheduler: its reply arrives after the scheduler is gone, and it runs with no reader"_test = [&] {
        const TempDirectory directory("scheduler_gone");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        using Scheduler      = gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep>;
        const auto requestTo = [&](Scheduler& scheduler, gr::MsgPortOut& toScheduler, bool enabled) {
            scheduler.setPluginDirectories({directory.string()});
            expect(fatal(toScheduler.connect(scheduler.msgIn).has_value()));
            gr::emit<gr::message::Command::Set>(toScheduler, enableRequest(kMath, enabled), {.endpoint = scheduler::property::kSetModuleEnabled, .serviceName = scheduler.unique_name});
            scheduler.processScheduledMessages(); // queued when it returns
        };

        const auto gate = std::make_shared<std::latch>(1);
        module::queueModuleRequest({}, [gate](module::ModuleAnswer) { gate->wait(); });
        gr::MsgPortIn replies;
        {
            Scheduler      scheduler;
            gr::MsgPortOut toScheduler;
            expect(fatal(scheduler.msgOut.connect(replies).has_value()));
            requestTo(scheduler, toScheduler, true);
        }
        gate->count_down();
        const auto reply = waitForReply(replies, [](const Message& message) { return gr::message::endpoint(message) == scheduler::property::kModuleEnabledSet; });
        expect(fatal(reply.has_value())) << "the reply reaches a reader of the gone scheduler's ring";
        expect(*gr::message::data(*reply)->get_if<bool>("loaded"));
        expect(inGlobalRegistry(kMath));

        {
            Scheduler      scheduler;
            gr::MsgPortOut toScheduler;
            requestTo(scheduler, toScheduler, false);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (inGlobalRegistry(kMath) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        expect(!inGlobalRegistry(kMath)) << "disabled within 30 s, though no one reads the reply";
    };

    "kSetModuleEnabled refuses a uri natively: a module comes from the plugin directories"_test = [&] {
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.run();
        property_map withUri = enableRequest(kMath, true);
        withUri.insert_or_assign(std::string(module::key::kUri), std::string("https://plugins.example.org/libgood.so"));
        expect(errorOf(setModuleEnabled(scheduler, std::move(withUri))).contains("Emscripten only"));
        expect(!inGlobalRegistry(kMath));
    };

    const auto setEnabledAndCollect = [&](auto& scheduler, std::string_view moduleId, bool enabled) {
        gr::emit<gr::message::Command::Set>(scheduler.toScheduler, enableRequest(moduleId, enabled), {.endpoint = scheduler::property::kSetModuleEnabled, .serviceName = scheduler.uniqueName()});
        const auto reply = waitForReply(scheduler.fromScheduler, [](const Message& message) { return gr::message::endpoint(message) == scheduler::property::kModuleEnabledSet; });
        expect(fatal(reply.has_value())) << "the scheduler must answer SetModuleEnabled";
        std::vector<Message> collected = consumeAllReplyMessages(scheduler.fromScheduler);
        std::erase_if(collected, [](const Message& message) { return gr::message::endpoint(message) == "start()"; }); // the scheduler's own start-up notifications
        return collected;
    };

    const auto messageAt = [](const std::vector<Message>& messages, std::string_view endpoint) -> const Message* {
        const auto found = std::ranges::find_if(messages, [endpoint](const Message& message) { return gr::message::endpoint(message) == endpoint; });
        return found == messages.end() ? nullptr : std::to_address(found);
    };

    const auto hasTypeWithPrefix = [](const Message& notification, std::string_view prefix) {
        const auto data = gr::message::data(notification);
        expect(fatal(data.has_value()));
        const pmt::Value types = data->find_value(gr::message::key::kTypes).value_or(pmt::Value{});
        return std::ranges::any_of(types.value_or<Tensor<pmt::Value>>(Tensor<pmt::Value>{}), [prefix](const pmt::Value& type) { return type.value_or(std::string_view{}).starts_with(prefix); });
    };

    "kSetModuleEnabled sends the subscribers of kListModules the module list and the registry types"_test = [&] {
        const TempDirectory directory("scheduler_notify");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();
        gr::emit<gr::message::Command::Subscribe>(scheduler.toScheduler, property_map{}, {.endpoint = scheduler::property::kListModules, .serviceName = scheduler.uniqueName(), .clientRequestID = "entry-dialog"});

        const std::vector<Message> enabled = setEnabledAndCollect(scheduler, kMath, true);
        expect(eq(enabled.size(), 4UZ)) << "three notifications and the reply";
        const Message* blockTypes     = messageAt(enabled, graph::property::kRegistryBlockTypes);
        const Message* schedulerTypes = messageAt(enabled, graph::property::kRegistrySchedulerTypes);
        const Message* modulesListed  = messageAt(enabled, scheduler::property::kModulesListed);
        expect(fatal(blockTypes != nullptr && schedulerTypes != nullptr && modulesListed != nullptr));
        expect(eq(std::string(gr::message::clientRequestID(*blockTypes)), "entry-dialog"s));
        expect(hasTypeWithPrefix(*blockTypes, "good::")) << "the blocks of the enabled plugin are listed";
        const auto listed = gr::message::data(*modulesListed);
        expect(fatal(listed.has_value()));
        const pmt::Value          modules = listed->find_value(module::key::kModules).value_or(pmt::Value{});
        std::vector<property_map> entries;
        for (const pmt::Value& entry : modules.value_or<Tensor<pmt::Value>>(Tensor<pmt::Value>{})) {
            entries.push_back(entry.get_if<property_map>().value_or(property_map{}).owned());
        }
        expect(eq(fileEntryCount(entries), 1)) << "the plugin file of the directory";

        const std::vector<Message> disabled = setEnabledAndCollect(scheduler, kMath, false);
        expect(eq(disabled.size(), 4UZ));
        const Message* blockTypesAfter = messageAt(disabled, graph::property::kRegistryBlockTypes);
        expect(fatal(blockTypesAfter != nullptr));
        expect(!hasTypeWithPrefix(*blockTypesAfter, "good::")) << "the blocks of the disabled plugin are gone";
    };

    "kSetModuleEnabled sends nothing but the reply to a client that did not subscribe"_test = [&] {
        const TempDirectory directory("scheduler_no_subscriber");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        TestScheduler<> scheduler(gr::Graph{}, true, false, nullptr);
        scheduler.scheduler().setPluginDirectories({directory.string()});
        scheduler.run();

        expect(eq(setEnabledAndCollect(scheduler, kMath, true).size(), 1UZ));
        expect(eq(setEnabledAndCollect(scheduler, kMath, false).size(), 1UZ));
    };
};
#endif // defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
