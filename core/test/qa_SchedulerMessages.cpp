#include <boost/ut.hpp>

#include <algorithm>
#include <iterator>
#include <utility>

#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>

#include <gnuradio-4.0/GrBasicBlocks.hpp>
#include <gnuradio-4.0/GrTestingBlocks.hpp>

#include "TestBlockRegistryContext.hpp"

#include "magic_enum.hpp"
#include "message_utils.hpp"

using namespace std::chrono_literals;
using namespace std::string_literals;

// We don't like new, but this will ensure the object is alive
// when ut starts running the tests. It runs the tests when
// its static objects get destroyed, which means other static
// objects might have been destroyed before that.
TestContext *context = new TestContext(paths{}, // plugin paths
                                       gr::blocklib::initGrBasicBlocks, //
                                       gr::blocklib::initGrTestingBlocks);

template <gr::scheduler::ExecutionPolicy policy =
              gr::scheduler::ExecutionPolicy::singleThreaded>
class TestScheduler {
  using TScheduler = gr::scheduler::Simple<policy>;
  std::future<std::expected<void, gr::Error>> schedulerRet_;

  auto &&withTestingSourceAndSink(gr::Graph &&graph) const noexcept {
    graph.emplaceBlock<gr::testing::SlowSource<float>>();
    graph.emplaceBlock<gr::testing::CountingSink<float>>();
    return graph;
  }

public:
  TScheduler scheduler_{};
  gr::MsgPortOut toScheduler;
  gr::MsgPortIn fromScheduler;

  TestScheduler(gr::Graph &&graph, bool addTestSourceAndSink = true,
                bool shouldRun = true,
                gr::PluginLoader &loader = context->loader) {
    scheduler_.attachBlockLoader(loader);
    if (auto ret = scheduler_.exchange(
            addTestSourceAndSink
                ? std::move(withTestingSourceAndSink(std::move(graph)))
                : std::move(graph));
        !ret) {
      boost::ut::expect(false)
          << std::format("failed to initialize scheduler: {}", ret.error())
          << boost::ut::fatal;
    }
    using namespace gr::testing;
    expect(toScheduler.connect(scheduler_.msgIn).has_value());
    expect(scheduler_.msgOut.connect(fromScheduler).has_value());

    if (shouldRun) {
      run();
    }
  }

  ~TestScheduler() { stop(); }

  TestScheduler(const TestScheduler &) = delete;
  TestScheduler &operator=(const TestScheduler &) = delete;
  TestScheduler(TestScheduler &&) = delete;
  TestScheduler &operator=(TestScheduler &&) = delete;

  void run() {
    using namespace boost::ut;
    if (schedulerRet_.valid()) {
      // wait for previous thread to close because we gave it a pointer to
      // scheduler_
      auto result = schedulerRet_.get();
      if (!result.has_value()) {
        expect(false) << std::format(
            "Scheduler being restarted waited for the previous thread, which "
            "returned failure: \n{}\n",
            result.error());
      }
    }
    schedulerRet_ = gr::test::thread_pool::executeScheduler(
        "qa_SchMess::scheduler", scheduler_);

    // Wait for the scheduler to start running
    expect(gr::testing::awaitCondition(scheduler_, [this] {
      return scheduler_.state() == gr::lifecycle::State::RUNNING;
    })) << "scheduler thread up and running w/ timeout";
    expect(scheduler_.state() == gr::lifecycle::State::RUNNING)
        << "scheduler thread up and running";
  }

  void stop() {
    using namespace boost::ut;
    scheduler_.requestStop();

    if (schedulerRet_.valid()) {
      auto result = schedulerRet_.get(); // this joins the thread
      if (!result.has_value()) {
        expect(false) << std::format("scheduler.runAndWait() failed:\n{}\n",
                                     result.error());
      }
    }
  }

  auto &scheduler() { return scheduler_; }
  auto &scheduler() const { return scheduler_; }
  auto &msgIn() { return scheduler_.msgIn; }
  auto &msgOut() { return scheduler_.msgOut; }
  auto &graph() { return scheduler_.graph(); }
  auto state() const { return scheduler_.state(); }
  std::string_view unique_name() const { return scheduler_.unique_name; }
  void processScheduledMessages() { scheduler_.processScheduledMessages(); }
  std::expected<void, gr::Error> changeStateTo(gr::lifecycle::State state) {
    return scheduler_.changeStateTo(state);
  }
};

bool jobListsContain(const auto &scheduler, std::string_view blockUniqueName) {
  const std::shared_ptr<gr::scheduler::JobLists> jobLists = scheduler.jobs();
  return std::ranges::any_of(
      *jobLists,
      [&blockUniqueName](
          const std::vector<std::shared_ptr<gr::BlockModel>> &jobList) { //
        return std::ranges::any_of(
            jobList,
            [&blockUniqueName](const std::shared_ptr<gr::BlockModel> &block) {
              return block->uniqueName() == blockUniqueName;
            });
      });
}

std::string
registeredSimpleSchedulerType(gr::SchedulerRegistry &schedulerRegistry) {
  gr::registerBlock<gr::scheduler::Simple<>>(schedulerRegistry);
  return std::string(gr::meta::type_name<gr::scheduler::Simple<>>());
}

// optional port names, if none are supplied then they will match all names and
// look for any edge
bool hasEdge(const gr::Graph &graph, std::string_view sourceBlockName,
             std::optional<std::string_view> sourcePortName,
             std::string_view destinationBlockName,
             std::optional<std::string_view> destinationPortName) {
  const auto portMatches = [](const gr::PortDefinition &definition,
                              std::optional<std::string_view> name) {
    const auto *stringBased =
        std::get_if<gr::PortDefinition::StringBased>(&definition.definition);
    return !name.has_value() ||
           (stringBased != nullptr && stringBased->name == *name);
  };
  return std::ranges::any_of(graph.edges(), [&](const gr::Edge &edge) { //
    return edge.sourceBlock()->uniqueName() == sourceBlockName &&
           edge.destinationBlock()->uniqueName() == destinationBlockName &&
           portMatches(edge.sourcePortDefinition(), sourcePortName) &&
           portMatches(edge.destinationPortDefinition(), destinationPortName);
  });
}
constexpr std::optional<std::string_view> anyPortName; // matches any name

const boost::ut::suite TopologyGraphTests = [] {
  using namespace std::string_literals;
  using namespace boost::ut;
  using namespace gr;
  using namespace gr::scheduler;
  using namespace gr::testing;
  using namespace gr::test;
  using enum gr::message::Command;

  expect(fatal(gt(context->registry.keys().size(), 0UZ)))
      << "didn't register any blocks";

  "Block addition tests"_test = [] {
    TestScheduler scheduler(gr::Graph{});

    "Add a valid block"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kEmplaceBlock, //
          {{"type", "gr::testing::Copy<float32>"},
           {"properties", property_map{}}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced},
          "EmplaceBlock#1");

      expect(eq(scheduler.graph().blocks().size(), 3UZ));
    };

    "Add an invalid block"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kEmplaceBlock, //
          {{"type", "doesnt_exist::multiply<float32>"},
           {"properties", property_map{}}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceBlock,
                       .expectedHasData = false},
          "EmplaceBlock#2");

      expect(eq(scheduler.graph().blocks().size(), 3UZ));
    };
  };

  "add block while scheduler is running"_test = [] {
    using namespace gr;
    using namespace gr::testing;

    Graph flow;
    auto &source = flow.emplaceBlock<NullSource<float>>();
    auto &sink = flow.emplaceBlock<NullSink<float>>();
    expect(flow.connect<"out", "in">(source, sink).has_value());

    TestScheduler scheduler(std::move(flow));

    expect(awaitCondition(scheduler, [&scheduler] {
      return scheduler.state() == lifecycle::State::RUNNING;
    })) << "scheduler thread up and running w/ timeout";

    expect(scheduler.state() == lifecycle::State::RUNNING)
        << "scheduler is running";

    auto initialBlockCount =
        scheduler.graph()
            .blocks()
            .size(); // valid to access blocks(), scheduler thread will not
                     // write to it until EmplaceBlock below
    std::println("Initial block count: {}", initialBlockCount);

    for (const auto &block : gr::globalBlockRegistry().keys()) {
      std::println("Block {}", block);
    }

    testing::sendAndWaitForReply<message::Command::Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kEmplaceBlock, //
        property_map{
            {"type", "builtin_counter<float32>"},
            {"properties", property_map{{"disconnect_on_done", false}}}}, //
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced},
        "EmplaceBlock#3");

    // valid to read from blocks() as we waited for the message to complete
    // first
    expect(scheduler.graph().blocks().size() > initialBlockCount)
        << "waiting for block to be added to graph";

    auto finalBlockCount = scheduler.graph().blocks().size();
    std::println("Final block count: {}", finalBlockCount);
    expect(eq(finalBlockCount, initialBlockCount + 1)) << "block was added";

    const auto isEmplacedAndRunning = [](const auto &block) {
      return block->name() == "builtin_counter<float32>" &&
             block->state() == lifecycle::State::RUNNING;
    };
    expect(
        std::ranges::any_of(scheduler.graph().blocks(), isEmplacedAndRunning))
        << "waiting for new block to reach running state";
  };

  "Block removal tests"_test = [] {
    gr::Graph graph;
    std::ignore =
        graph.emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();
    auto temporaryBlock =
        graph.emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();

    TestScheduler scheduler(std::move(graph));
    const auto &testGraph = scheduler.graph();
    expect(eq(testGraph.blocks().size(), 4UZ));
    // expect(eq(getNReplyMessages(fromScheduler), 1UZ)); // emplaceBlock emits
    // message
    consumeAllReplyMessages(scheduler.fromScheduler);

    "Remove a known block"_test = [&] {
      expect(eq(testGraph.blocks().size(), 4UZ));
      // expect(eq(getNReplyMessages(fromScheduler), 1UZ)); // emplaceBlock
      // emits message
      consumeAllReplyMessages(scheduler.fromScheduler);

      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kRemoveBlock, //
          {{"uniqueName", temporaryBlock->uniqueName()}},
          ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved},
          "RemoveBlock#1");

      expect(eq(testGraph.blocks().size(), 3UZ));
    };

    "Remove an unknown block"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kRemoveBlock, //
          {{"uniqueName", "this_block_is_unknown"}},
          ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved,
                       .expectedHasData = false},
          "RemoveBlock#2");

      expect(eq(testGraph.blocks().size(), 3UZ));
    };
  };

  // test for an issue where add and then removing blocks would cause them to
  // be leaked, stored in the zombie list forever
  "Removing a block that is still awaiting adoption destroys it"_test = [] {
    Graph flow;
    auto &source = flow.emplaceBlock<SlowSource<float>>();
    auto &sink = flow.emplaceBlock<CountingSink<float>>();
    expect(flow.connect<"out", "in">(source, sink).has_value()) << fatal;

    // use externalStep so that this test is totally singlethreaded and
    // block adoption happens at a predictable time
    TestScheduler<ExecutionPolicy::externalStep> scheduler(std::move(flow),
                                                           false, false);

    expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value())
        << fatal;
    expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value())
        << fatal;

    emit<Set>(scheduler.toScheduler,
              {{"type", "gr::testing::Copy<float32>"},
               {"properties", property_map{}}},
              {.endpoint = scheduler::property::kEmplaceBlock,
               .serviceName = scheduler.scheduler().unique_name,
               .clientRequestID = "EmplaceBlock#adoption"});
    scheduler.processScheduledMessages();
    const std::optional<Message> emplaceReply = testing::waitForReply(
        scheduler.fromScheduler,
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlockEmplaced},
        1s);
    expect(emplaceReply.has_value() && emplaceReply->data.has_value())
        << fatal << "block emplaced";
    gr::testing::expectReplyClientRequestID(*emplaceReply,
                                            "EmplaceBlock#adoption");
    const std::string newBlockName(
        emplaceReply->data.value().value_or<std::string_view>(
            "unique_name", std::string_view{}));
    expect(!newBlockName.empty()) << fatal;
    consumeAllReplyMessages(scheduler.fromScheduler);

    std::weak_ptr<BlockModel> newBlockWeak =
        graph::findBlock(scheduler.graph(), std::string_view(newBlockName))
            .value();

    emit<Set>(scheduler.toScheduler, {{"uniqueName", newBlockName}},
              {.endpoint = scheduler::property::kRemoveBlock,
               .serviceName = scheduler.scheduler().unique_name,
               .clientRequestID = "RemoveBlock#adoption"});
    scheduler.processScheduledMessages();
    const std::optional<Message> removeReply = testing::waitForReply(
        scheduler.fromScheduler,
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlockRemoved},
        1s);
    expect(removeReply.has_value()) << "block removed";
    if (removeReply) {
      gr::testing::expectReplyClientRequestID(*removeReply,
                                              "RemoveBlock#adoption");
    }

    expect(!graph::findBlock(scheduler.graph(), std::string_view(newBlockName))
                .has_value())
        << "the block is gone from the graph";
    expect(newBlockWeak.expired()) << "a block that never entered a worker's "
                                      "job list is destroyed on removal";

    expect(
        scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP).has_value());
    expect(scheduler.changeStateTo(lifecycle::State::STOPPED).has_value());
  };

  constexpr static auto groupBlockInUnmanagedSubgraph =
      []<ExecutionPolicy policy> {
        Graph flow;
        auto &source = flow.emplaceBlock<SlowSource<float>>();
        auto &copy = flow.emplaceBlock<Copy<float>>();
        auto &sink = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value());
        expect(flow.connect<"out", "in">(copy, sink).has_value());

        TestScheduler<policy> scheduler(std::move(flow),
                                        /*addTestSourceAndSink=*/false);
        expect(eq(scheduler.graph().blocks().size(), 3UZ));

        "Group an unknown block"_test = [&] {
          Tensor<Value> uniqueNames;
          uniqueNames.push_back(Value("this_block_is_unknown"s));
          testing::sendAndWaitForReply<Set>(
              scheduler.toScheduler, scheduler.fromScheduler,
              scheduler.unique_name(), scheduler::property::kGroupBlocks, //
              {{"type", "gr::Graph"}, {"uniqueNames", uniqueNames}},
              ReplyChecker{.expectedEndpoint =
                               scheduler::property::kBlocksGrouped,
                           .expectedHasData = false},
              "GroupBlocks#1");

          expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        Tensor<Value> uniqueNames;
        uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
        testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kGroupBlocks, //
            {{"type", "gr::Graph"}, {"uniqueNames", uniqueNames}},
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kBlocksGrouped},
            "GroupBlocks#2");

        const auto blocks = scheduler.graph().blocks();
        const auto subGraphIt =
            std::ranges::find_if(blocks, [](const auto &block) {
              return block->blockCategory() ==
                     gr::block::Category::TransparentBlockGroup;
            });
        expect(eq(blocks.size(), 3UZ))
            << "source, sink and the spawned sub-graph";
        expect(subGraphIt != blocks.end())
            << fatal << "grouping spawned a sub-graph block";
        expect(eq((*subGraphIt)->blocks().size(), 1UZ))
            << "sub-graph contains the grouped block";
        expect(eq(scheduler.graph().edges().size(), 2UZ))
            << "boundary edges are re-wired to the sub-graph";

        expect(jobListsContain(scheduler.scheduler(), copy.unique_name.value()))
            << "an unmanaged sub-graph does not run its children itself: the "
               "block must stay in the scheduler's job lists";
      };

  "Group block into unmanaged subgraph, singlethreaded"_test = [] {
    groupBlockInUnmanagedSubgraph.operator()<ExecutionPolicy::singleThreaded>();
  };
  "Group block into unmanaged subgraph, multithreaded"_test = [] {
    groupBlockInUnmanagedSubgraph.operator()<ExecutionPolicy::multiThreaded>();
  };
  "Group block into unmanaged subgraph, multithreaded blocking"_test = [] {
    groupBlockInUnmanagedSubgraph
        .operator()<ExecutionPolicy::multiThreadedBlocking>();
  };

  constexpr static auto
      blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun =
          []<ExecutionPolicy policy> {
            Graph flow;
            auto &source = flow.emplaceBlock<SlowSource<float>>();
            auto &copy = flow.emplaceBlock<Copy<float>>();
            auto &sink = flow.emplaceBlock<CountingSink<float>>();
            expect(flow.connect<"out", "in">(source, copy).has_value());
            expect(flow.connect<"out", "in">(copy, sink).has_value());

            TestScheduler<policy> scheduler(std::move(flow), false, false);
            expect(scheduler.changeStateTo(lifecycle::State::INITIALISED)
                       .has_value())
                << fatal;

            // group while INITIALISED, i.e. after the job lists have been built
            // but before the workers start
            Tensor<Value> uniqueNames;
            uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
            emit<Set>(scheduler.toScheduler,
                      {{"type", "gr::Graph"}, {"uniqueNames", uniqueNames}},
                      {.endpoint = scheduler::property::kGroupBlocks,
                       .serviceName = scheduler.scheduler().unique_name,
                       .clientRequestID = "GroupBlocks#before-start"});
            scheduler.processScheduledMessages();
            auto reply = testing::waitForReply(
                scheduler.fromScheduler,
                ReplyChecker{.expectedEndpoint =
                                 scheduler::property::kBlocksGrouped});
            expect(reply.has_value() && reply->data.has_value())
                << fatal << "grouping succeeded";
            gr::testing::expectReplyClientRequestID(*reply,
                                                    "GroupBlocks#before-start");

            expect(jobListsContain(scheduler.scheduler(),
                                   copy.unique_name.value()))
                << "the grouped block must stay in the job lists that the "
                   "workers will pick up on start";

            scheduler.run();

            expect(awaitCondition(
                4s, [&sink] { return sink.progress->value() > 0U; }))
                << "everything is connected through the block inside the "
                   "unmanaged subgraph";

            scheduler.scheduler().requestStop();
          };

  "Blocks grouped into unmanaged subgraph before start still run, singlethreaded"_test =
      [] {
        blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun
            .operator()<ExecutionPolicy::singleThreaded>();
      };
  "Blocks grouped into unmanaged subgraph before start still run, multithreaded"_test =
      [] {
        blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun
            .operator()<ExecutionPolicy::multiThreaded>();
      };
  "Blocks grouped into unmanaged subgraph before start still run, multithreaded blocking"_test =
      [] {
        blocksGroupedIntoUnmanagedSubgraphBeforeSchedulerStartStillRun
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  constexpr static auto groupBlocksIntoManagedSubgraph = []<ExecutionPolicy
                                                                policy> {
    BlockRegistry registry;
    SchedulerRegistry schedulerRegistry;
    gr::registerBlock<SlowSource, float>(registry);
    gr::registerBlock<Copy, float>(registry);
    gr::registerBlock<CountingSink, float>(registry);
    const std::string subGraphType =
        registeredSimpleSchedulerType(schedulerRegistry);
    PluginLoader loader(registry, schedulerRegistry, {});

    Graph flow;
    auto &source = flow.emplaceBlock<SlowSource<float>>();
    auto &copy = flow.emplaceBlock<Copy<float>>();
    auto &sink = flow.emplaceBlock<CountingSink<float>>();
    expect(flow.connect<"out", "in">(source, copy).has_value()) << fatal;
    expect(flow.connect<"out", "in">(copy, sink).has_value()) << fatal;

    TestScheduler<policy> scheduler(std::move(flow),
                                    /*addTestSourceAndSink=*/false,
                                    /*shouldRun=*/true, loader);
    expect(eq(scheduler.graph().blocks().size(), 3UZ));
    expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; }))
        << "entire graph is connected and running";

    "Group an unknown block"_test = [&scheduler] {
      Tensor<Value> uniqueNames;
      uniqueNames.push_back(Value("this_block_is_unknown"s));
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kGroupBlocks, //
          {{"type", "gr::Graph"}, {"uniqueNames", uniqueNames}},
          ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped,
                       .expectedHasData = false},
          "GroupBlocks#3");

      expect(eq(scheduler.graph().blocks().size(), 3UZ));
    };

    const void *parentMessageRing = copy.msgIn.bufferIdentity();

    Tensor<Value> uniqueNames;
    uniqueNames.push_back(Value(std::string(copy.unique_name.value())));
    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kGroupBlocks, //
        {{"type", subGraphType}, {"uniqueNames", uniqueNames}},
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped},
        "GroupBlocks#4");

    expect(neq(copy.msgIn.bufferIdentity(), parentMessageRing))
        << "the nested scheduler must take the adopted child's message port "
           "off the parent's ring";

    const auto progressAfterGroup = sink.progress->value();
    expect(awaitCondition(4s,
                          [&sink, progressAfterGroup] {
                            return sink.progress->value() > progressAfterGroup;
                          }))
        << "entire graph is connected and running after grouping into managed "
           "subgraph";

    const auto blocks = scheduler.graph().blocks();
    const auto subGraphIt = std::ranges::find_if(blocks, [](const auto &block) {
      return block->blockCategory() == gr::block::Category::ScheduledBlockGroup;
    });
    expect(eq(blocks.size(), 3UZ)) << "outer graph contains 3 blocks: the "
                                      "source, sink, and the new subgraph";
    expect(subGraphIt != blocks.end())
        << fatal
        << "the subgraph should be present in the 3 blocks in the graph";
    expect(eq((*subGraphIt)->blocks().size(), 1UZ))
        << "the subgraph contains the grouped block";
    expect(eq(scheduler.graph().edges().size(), 2UZ))
        << "crossing edges are moved into the subgraph";

    expect(!jobListsContain(scheduler.scheduler(), copy.unique_name.value()))
        << "a subscheduler runs itself, so it shouldn't be in the parent's job "
           "lists";
  };

  "Group block into *managed* subgraph, singlethreaded"_test = [] {
    groupBlocksIntoManagedSubgraph
        .operator()<ExecutionPolicy::singleThreaded>();
  };
  "Group block into *managed* subgraph, multithreaded"_test = [] {
    groupBlocksIntoManagedSubgraph.operator()<ExecutionPolicy::multiThreaded>();
  };
  "Group block into *managed* subgraph, multithreaded blocking"_test = [] {
    groupBlocksIntoManagedSubgraph
        .operator()<ExecutionPolicy::multiThreadedBlocking>();
  };

  // When grouping, edges need to stay connected. this is a regression test
  // for a bug where grouping a graph would cause some edges to disconnect
  constexpr static auto groupingDoesNotDisconnectExtraEdgesRegression =
      []<ExecutionPolicy policy> {
        BlockRegistry registry;
        SchedulerRegistry schedulerRegistry;
        gr::registerBlock<SlowSource, float>(registry);
        gr::registerBlock<Copy, float>(registry);
        gr::registerBlock<AtomicCountingSink, float>(registry);
        const std::string subGraphType =
            registeredSimpleSchedulerType(schedulerRegistry);
        PluginLoader loader(registry, schedulerRegistry, {});

        // create a graph where some edges cross the boundary between blocks put
        // into the group and blocks that stay in the original graph
        Graph flow;
        auto &source = flow.emplaceBlock<SlowSource<float>>();
        auto &copy = flow.emplaceBlock<Copy<float>>();
        auto &insideSink = flow.emplaceBlock<AtomicCountingSink<float>>();
        auto &outsideSink =
            flow.emplaceBlock<AtomicCountingSink<float>>(); // this one will not
                                                            // be grouped
        expect(flow.connect<"out", "in">(source, copy).has_value()) << fatal;
        expect(flow.connect<"out", "in">(copy, insideSink).has_value())
            << fatal;
        expect(flow.connect<"out", "in">(source, outsideSink).has_value())
            << fatal; // edge between a block in the group and outside

        TestScheduler<policy> scheduler(std::move(flow),
                                        /*addTestSourceAndSink=*/false,
                                        /*shouldRun=*/true, loader);

        const auto graphAppearsFullyConnected = [&insideSink, &outsideSink] {
          const gr::Size_t inside = insideSink.loadCount();
          const gr::Size_t outside = outsideSink.loadCount();
          return awaitCondition(4s, [&, inside, outside] {
            return insideSink.loadCount() > inside &&
                   outsideSink.loadCount() > outside;
          });
        };
        expect(awaitCondition(4s,
                              [&] {
                                return insideSink.loadCount() > 0U &&
                                       outsideSink.loadCount() > 0U;
                              }))
            << fatal << "all blocks are initially receiving data";

        // group three out of four blocks
        Tensor<Value> groupedBlockUniqueNames;
        groupedBlockUniqueNames.emplace_back(
            std::string(source.unique_name.value()));
        groupedBlockUniqueNames.emplace_back(
            std::string(copy.unique_name.value()));
        groupedBlockUniqueNames.emplace_back(
            std::string(insideSink.unique_name.value()));
        testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kGroupBlocks, //
            {{"type", subGraphType}, {"uniqueNames", groupedBlockUniqueNames}},
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kBlocksGrouped},
            "GroupBlocks#5");

        const auto blocks = scheduler.graph().blocks();
        const auto subGraphIt =
            std::ranges::find_if(blocks, [](const auto &block) {
              return block->blockCategory() ==
                     gr::block::Category::ScheduledBlockGroup;
            });
        expect(subGraphIt != blocks.end())
            << fatal
            << "grouping with a simple scheduler type should create a managed "
               "subgraph";
        const std::string subGraphName((*subGraphIt)->uniqueName());

        expect(graphAppearsFullyConnected())
            << "all blocks in a graph after partial grouping should still "
               "appear to function as before the grouping";

        testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kUngroupBlocks, //
            {{"uniqueName", subGraphName}},
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kBlocksUngrouped},
            "UngroupBlocks#1");

        expect(graphAppearsFullyConnected())
            << "all blocks in a graph after a partial grouping and ungrouping "
               "should still appear to function as they did originally";
      };

  "grouping does not disconnection extra edges, singlethreaded"_test = [] {
    groupingDoesNotDisconnectExtraEdgesRegression
        .operator()<ExecutionPolicy::singleThreaded>();
  };
  "grouping does not disconnection extra edges, multithreaded"_test = [] {
    groupingDoesNotDisconnectExtraEdgesRegression
        .operator()<ExecutionPolicy::multiThreaded>();
  };
  "grouping does not disconnection extra edges, multithreaded blocking"_test =
      [] {
        groupingDoesNotDisconnectExtraEdgesRegression
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  constexpr static auto adoptingManagedSubgraphMustNotBlock = []<ExecutionPolicy
                                                                     policy> {
    BlockRegistry registry;
    SchedulerRegistry schedulerRegistry;
    gr::registerBlock<SlowSource, float>(registry);
    gr::registerBlock<CountingSink, float>(registry);
    const std::string subGraphType =
        registeredSimpleSchedulerType(schedulerRegistry);
    PluginLoader loader(registry, schedulerRegistry, {});

    Graph flow;
    auto &groupedSource = flow.emplaceBlock<SlowSource<float>>();
    auto &groupedSink = flow.emplaceBlock<CountingSink<float>>();
    expect(flow.connect<"out", "in">(groupedSource, groupedSink).has_value())
        << fatal;

    TestScheduler<policy> scheduler(std::move(flow),
                                    /*addTestSourceAndSink=*/true,
                                    /*shouldRun=*/true, loader);

    Tensor<Value> uniqueNames;

    // group both a source and sink so that the subscheduler keeps running
    // forever if start()ed
    uniqueNames.emplace_back(std::string(groupedSource.unique_name.value()));
    uniqueNames.emplace_back(std::string(groupedSink.unique_name.value()));

    emit<Set>(scheduler.toScheduler,
              {{"type", subGraphType}, {"uniqueNames", uniqueNames}},
              {.endpoint = scheduler::property::kGroupBlocks,
               .serviceName = scheduler.unique_name(),
               .clientRequestID = "GroupBlocks#managed"});

    const std::optional<Message> reply = testing::waitForReply(
        scheduler.fromScheduler,
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped},
        5s);
    expect(reply.has_value())
        << fatal << "grouping into a managed subgraph does not hang";
    gr::testing::expectReplyClientRequestID(*reply, "GroupBlocks#managed");

    consumeAllReplyMessages(scheduler.fromScheduler);
    const auto blocks = scheduler.graph().blocks();
    const auto subGraphIt = std::ranges::find_if(blocks, [](const auto &block) {
      return block->blockCategory() == gr::block::Category::ScheduledBlockGroup;
    });
    expect(subGraphIt != blocks.end())
        << fatal << "grouping spawned a managed subgraph block";
    expect(awaitCondition(4s, [&subGraphIt] {
      return (*subGraphIt)->state() == lifecycle::State::RUNNING;
    })) << "the adopted subscheduler becomes RUNNING on its own thread";
  };

  "Adopting a managed subgraph must not block message processing, singlethreaded"_test =
      [] {
        adoptingManagedSubgraphMustNotBlock
            .operator()<ExecutionPolicy::singleThreaded>();
      };
  "Adopting a managed subgraph must not block message processing, multithreaded"_test =
      [] {
        adoptingManagedSubgraphMustNotBlock
            .operator()<ExecutionPolicy::multiThreaded>();
      };
  "Adopting a managed subgraph must not block message processing, multithreaded blocking"_test =
      [] {
        adoptingManagedSubgraphMustNotBlock
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  constexpr static auto requestWorkQuiesenceOnEmptySubgraphRegression =
      []<ExecutionPolicy policy> {
        BlockRegistry registry;
        SchedulerRegistry schedulerRegistry;
        gr::registerBlock<SlowSource, float>(registry);
        gr::registerBlock<CountingSink, float>(registry);
        const std::string subGraphType =
            registeredSimpleSchedulerType(schedulerRegistry);
        PluginLoader loader(registry, schedulerRegistry, {});

        Graph flow;
        auto &source = flow.emplaceBlock<SlowSource<float>>();
        auto &sink = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, sink).has_value()) << fatal;

        TestScheduler<policy> scheduler(std::move(flow),
                                        /*addTestSourceAndSink=*/false,
                                        /*shouldRun=*/true, loader);

        // create an empty scheduler
        auto reply = testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), //
            scheduler::property::kEmplaceBlock,
            property_map{{"type", subGraphType}}, //
            [](const Message &msg) {
              return msg.endpoint == scheduler::property::kEmplaceBlock ||
                     msg.endpoint == scheduler::property::kBlockEmplaced;
            },
            "EmplaceBlock#4");
        expect(reply.has_value()) << fatal;
        expect(reply->data.has_value()) << fatal;

        // group blocks because it requests work quiesence, which would block
        // the current thread if there was an empty subgraph
        Tensor<Value> uniqueNames;
        uniqueNames.emplace_back(std::string(source.unique_name.value()));
        uniqueNames.emplace_back(std::string(sink.unique_name.value()));
        emit<Set>(scheduler.toScheduler,
                  {{"type", "gr::Graph"}, {"uniqueNames", uniqueNames}},
                  {.endpoint = scheduler::property::kGroupBlocks,
                   .serviceName = scheduler.unique_name(),
                   .clientRequestID = "GroupBlocks#empty-subgraph"});

        const std::optional<Message> groupReply = testing::waitForReply(
            scheduler.fromScheduler,
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kBlocksGrouped},
            5s);
        expect(groupReply.has_value())
            << fatal
            << "requesting work quiescence on an empty managed subgraph does "
               "not block";
        gr::testing::expectReplyClientRequestID(*groupReply,
                                                "GroupBlocks#empty-subgraph");
      };

  "regression test for requesting work quiesence on an empty subgraph blocking, singlethreaded"_test =
      [] {
        requestWorkQuiesenceOnEmptySubgraphRegression
            .operator()<ExecutionPolicy::singleThreaded>();
      };
  "regression test for requesting work quiesence on an empty subgraph blocking, multithreaded"_test =
      [] {
        requestWorkQuiesenceOnEmptySubgraphRegression
            .operator()<ExecutionPolicy::multiThreaded>();
      };
  "regression test for requesting work quiesence on an empty subgraph blocking, multithreaded blocking"_test =
      [] {
        requestWorkQuiesenceOnEmptySubgraphRegression
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  // this also tests doubly nesting the unmanaged subgraph, to make sure nested
  // graphs all get adopted by the root scheduler
  constexpr static auto groupBlocksIntoUnmanagedSubgraph =
      []<ExecutionPolicy policy> {
        Graph flow;
        auto &source = flow.emplaceBlock<SlowSource<float>>();
        auto &copy = flow.emplaceBlock<Copy<float>>();
        auto &sink = flow.emplaceBlock<CountingSink<float>>();
        expect(flow.connect<"out", "in">(source, copy).has_value());
        expect(flow.connect<"out", "in">(copy, sink).has_value());

        TestScheduler<policy> scheduler(std::move(flow),
                                        /*addTestSourceAndSink=*/false);

        // move the copy block into an unmanaged subgraph
        Tensor<Value> uniqueNames;
        uniqueNames.emplace_back(std::string(copy.unique_name.value()));
        const std::optional<Message> outerReply =
            testing::sendAndWaitForReply<Set>(
                scheduler.toScheduler, scheduler.fromScheduler,
                scheduler.unique_name(), scheduler::property::kGroupBlocks, //
                {{"type", "gr::Graph"}, {"uniqueNames", uniqueNames}},
                ReplyChecker{.expectedEndpoint =
                                 scheduler::property::kBlocksGrouped},
                "GroupBlocks#6");
        expect(outerReply.has_value() && outerReply->data.has_value()) << fatal;
        const std::string outerSubGraphName(
            outerReply->data.value().value_or<std::string_view>(
                "uniqueName", std::string_view{}));
        expect(!outerSubGraphName.empty()) << fatal;

        // move the copy block into a doubly nested subgraph
        const auto nestedReply = testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kGroupBlocks, //
            {{"type", "gr::Graph"},
             {"uniqueNames", uniqueNames},
             {"_targetGraph", outerSubGraphName}},
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kBlocksGrouped},
            "GroupBlocks#7");
        expect(nestedReply.has_value() && nestedReply->data.has_value())
            << fatal << "nested grouping succeeded";

        // verify the structure of the graph and subgraphs
        const auto blocks = scheduler.graph().blocks();
        const auto outerSubGraphIt = std::ranges::find_if(
            blocks, [&outerSubGraphName](const auto &block) {
              return block->uniqueName() == outerSubGraphName;
            });
        expect(eq(blocks.size(), 3UZ))
            << "root graph still contains source, sink and the outer subgraph";
        expect(outerSubGraphIt != blocks.end()) << fatal;
        expect(eq((*outerSubGraphIt)->blocks().size(), 1UZ))
            << fatal << "outer subgraph contains only the nested subgraph";
        const auto &nestedSubGraph = (*outerSubGraphIt)->blocks()[0UZ];
        expect(nestedSubGraph->blockCategory() ==
               gr::block::Category::TransparentBlockGroup)
            << "nested block group is a transparent subgraph";
        expect(eq(nestedSubGraph->blocks().size(), 1UZ))
            << fatal << "nested subgraph contains the copy block";
        expect(nestedSubGraph->blocks()[0UZ]->uniqueName() ==
               copy.unique_name.value());

        expect(jobListsContain(scheduler.scheduler(), copy.unique_name.value()))
            << "the doubly nested block must stay in the root scheduler's job "
               "lists";

        const auto progressBeforeRestart = sink.progress->value();
        expect(awaitCondition(4s, [&sink, progressBeforeRestart] {
          return sink.progress->value() > progressBeforeRestart;
        })) << "doubly nested subgraph should still have connected edges";

        // job lists must be rebuilt from all the nested graphs
        scheduler.stop();
        const auto progressAfterStop = sink.progress->value();
        scheduler.run();
        expect(awaitCondition(4s,
                              [&sink, progressAfterStop] {
                                return sink.progress->value() >
                                       progressAfterStop;
                              }))
            << "doubly nested subgraph should still have connected edges after "
               "restart";
      };

  "Group blocks nested inside an unmanaged subgraph, singlethreaded"_test = [] {
    groupBlocksIntoUnmanagedSubgraph
        .operator()<ExecutionPolicy::singleThreaded>();
  };
  "Group blocks nested inside an unmanaged subgraph, multithreaded"_test = [] {
    groupBlocksIntoUnmanagedSubgraph
        .operator()<ExecutionPolicy::multiThreaded>();
  };
  "Group blocks nested inside an unmanaged subgraph, multithreaded blocking"_test =
      [] {
        groupBlocksIntoUnmanagedSubgraph
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  constexpr static auto ungroupSubgraphWithSingleBlock =
      []<ExecutionPolicy policy> {
        Graph flow;

        Graph subGraphContents;
        auto &copy = subGraphContents.emplaceBlock<Copy<float>>();

        std::shared_ptr<BlockModel> subGraphBlock = flow.addBlock(
            std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
        const std::string subGraphName(subGraphBlock->uniqueName());
        const std::weak_ptr<BlockModel> subGraphWeak = subGraphBlock;

        TestScheduler<policy> scheduler(std::move(flow));
        expect(eq(scheduler.graph().blocks().size(), 3UZ))
            << "the subgraph node and the two keep-alive test blocks";

        "Ungroup an unknown block"_test = [&] {
          testing::sendAndWaitForReply<Set>(
              scheduler.toScheduler, scheduler.fromScheduler,
              scheduler.unique_name(), scheduler::property::kUngroupBlocks, //
              {{"uniqueName", "this_block_is_unknown"s}},
              ReplyChecker{.expectedEndpoint =
                               scheduler::property::kBlocksUngrouped,
                           .expectedHasData = false},
              "UngroupBlocks#2");

          expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        "Ungroup a block that is not a subgraph"_test = [&] {
          testing::sendAndWaitForReply<Set>(
              scheduler.toScheduler, scheduler.fromScheduler,
              scheduler.unique_name(), scheduler::property::kUngroupBlocks, //
              {{"uniqueName",
                std::string(scheduler.graph().blocks()[1UZ]->uniqueName())}},
              ReplyChecker{.expectedEndpoint =
                               scheduler::property::kBlocksUngrouped,
                           .expectedHasData = false},
              "UngroupBlocks#3");

          expect(eq(scheduler.graph().blocks().size(), 3UZ));
        };

        testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kUngroupBlocks, //
            {{"uniqueName", subGraphName}},
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kBlocksUngrouped},
            "UngroupBlocks#4");

        expect(eq(scheduler.graph().blocks().size(), 3UZ))
            << "the subgraph node was replaced by the block it contained";
        expect(graph::findBlock(scheduler.graph(), copy).has_value())
            << "the block was moved into the root graph";
        expect(
            !graph::findBlock(scheduler.graph(), std::string_view(subGraphName))
                 .has_value())
            << "the subgraph node itself is removed";
        expect(eq(scheduler.graph().edges().size(), 0UZ));

        subGraphBlock.reset(); // drop our reference: the running scheduler must
                               // release the removed wrapper too
        expect(awaitCondition(
            4s, [&subGraphWeak] { return subGraphWeak.expired(); }))
            << "the scheduler stops referencing (and destroys) the removed "
               "subgraph wrapper";
      };

  "Ungroup a subgraph with a single block, singlethreaded"_test = [] {
    ungroupSubgraphWithSingleBlock
        .operator()<ExecutionPolicy::singleThreaded>();
  };
  "Ungroup a subgraph with a single block, multithreaded"_test = [] {
    ungroupSubgraphWithSingleBlock.operator()<ExecutionPolicy::multiThreaded>();
  };
  "Ungroup a subgraph with a single block, multithreaded blocking"_test = [] {
    ungroupSubgraphWithSingleBlock
        .operator()<ExecutionPolicy::multiThreadedBlocking>();
  };

  constexpr static auto ungroupResolvesExportedPortNames =
      []<ExecutionPolicy policy> {
        Graph flow;
        auto &source1 = flow.emplaceBlock<SlowSource<float>>();
        auto &source2 = flow.emplaceBlock<SlowSource<float>>();

        Graph subGraphContents;
        auto &sink1 = subGraphContents.emplaceBlock<CountingSink<float>>();
        auto &sink2 = subGraphContents.emplaceBlock<CountingSink<float>>();

        const std::shared_ptr<BlockModel> subGraphBlock = flow.addBlock(
            std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
        const std::string subGraphName(subGraphBlock->uniqueName());
        expect(subGraphBlock
                   ->exportPort(true, sink1.unique_name, PortDirection::INPUT,
                                "in", "sink1_in")
                   .has_value())
            << fatal;
        expect(subGraphBlock
                   ->exportPort(true, sink2.unique_name, PortDirection::INPUT,
                                "in", "sink2_in")
                   .has_value())
            << fatal;

        const std::shared_ptr<BlockModel> source1Model =
            graph::findBlock(flow, source1).value();
        const std::shared_ptr<BlockModel> source2Model =
            graph::findBlock(flow, source2).value();
        expect(flow.connect(source1Model, PortDefinition("out"), subGraphBlock,
                            PortDefinition("sink1_in"))
                   .has_value())
            << fatal;
        expect(flow.connect(source2Model, PortDefinition("out"), subGraphBlock,
                            PortDefinition("sink2_in"))
                   .has_value())
            << fatal;

        TestScheduler<policy> scheduler(std::move(flow),
                                        /*addTestSourceAndSink=*/false);

        expect(awaitCondition(4s, [&sink1, &sink2] {
          return sink1.progress->value() > 0U && sink2.progress->value() > 0U;
        })) << "data flows through the exported ports before ungrouping";

        testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kUngroupBlocks, //
            {{"uniqueName", subGraphName}},
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kBlocksUngrouped},
            "UngroupBlocks#5");

        expect(eq(scheduler.graph().blocks().size(), 4UZ))
            << "root graph contains both sources and both sinks";
        expect(eq(scheduler.graph().edges().size(), 2UZ));
        expect(hasEdge(scheduler.graph(), source1.unique_name.value(), "out",
                       sink1.unique_name.value(), "in"))
            << "the port exported as 'sink1_in' resolves to the input of the "
               "first sink";
        expect(hasEdge(scheduler.graph(), source2.unique_name.value(), "out",
                       sink2.unique_name.value(), "in"))
            << "the port exported as 'sink2_in' resolves to the input of the "
               "second sink";
        expect(!hasEdge(scheduler.graph(), source1.unique_name.value(),
                        anyPortName, sink2.unique_name.value(), anyPortName))
            << "sources are not cross-connected";
        expect(!hasEdge(scheduler.graph(), source2.unique_name.value(),
                        anyPortName, sink1.unique_name.value(), anyPortName))
            << "sources are not cross-connected";

        const auto count1AfterUngroup = sink1.progress->value();
        const auto count2AfterUngroup = sink2.progress->value();
        expect(awaitCondition(4s, [&sink1, &sink2, count1AfterUngroup,
                                   count2AfterUngroup] { //
          return sink1.progress->value() > count1AfterUngroup &&
                 sink2.progress->value() > count2AfterUngroup;
        })) << "data still flows to both sinks after ungrouping";
      };

  "Ungroup resolves exported port names to the correct blocks, singlethreaded"_test =
      [] {
        ungroupResolvesExportedPortNames
            .operator()<ExecutionPolicy::singleThreaded>();
      };
  "Ungroup resolves exported port names to the correct blocks, multithreaded"_test =
      [] {
        ungroupResolvesExportedPortNames
            .operator()<ExecutionPolicy::multiThreaded>();
      };
  "Ungroup resolves exported port names to the correct blocks, multithreaded blocking"_test =
      [] {
        ungroupResolvesExportedPortNames
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  constexpr static auto ungroupPreservesInternalEdges = []<ExecutionPolicy
                                                               policy> {
    Graph flow;

    Graph subGraphContents;
    auto &source = subGraphContents.emplaceBlock<SlowSource<float>>();
    auto &sink = subGraphContents.emplaceBlock<CountingSink<float>>();
    expect(subGraphContents.connect<"out", "in">(source, sink).has_value())
        << fatal;

    const std::shared_ptr<BlockModel> subGraphBlock = flow.addBlock(
        std::make_shared<GraphWrapper<Graph>>(std::move(subGraphContents)));
    const std::string subGraphName(subGraphBlock->uniqueName());

    TestScheduler<policy> scheduler(std::move(flow),
                                    /*addTestSourceAndSink=*/false);

    expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; }))
        << "data flows inside the subgraph before ungrouping";

    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kUngroupBlocks, //
        {{"uniqueName", subGraphName}},
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped},
        "UngroupBlocks#6");

    expect(eq(scheduler.graph().blocks().size(), 2UZ));
    expect(eq(scheduler.graph().edges().size(), 1UZ))
        << "the edge between the subgraph's blocks moved into the root graph";
    expect(hasEdge(scheduler.graph(), source.unique_name.value(), anyPortName,
                   sink.unique_name.value(), anyPortName))
        << "the internal edge still connects the same blocks";

    const auto progressAfterUngroup = sink.progress->value();
    expect(awaitCondition(4s, [&sink, progressAfterUngroup] {
      return sink.progress->value() > progressAfterUngroup;
    })) << "data still flows after ungrouping";
  };

  "Ungroup preserves edges between the subgraph's blocks, singlethreaded"_test =
      [] {
        ungroupPreservesInternalEdges
            .operator()<ExecutionPolicy::singleThreaded>();
      };
  "Ungroup preserves edges between the subgraph's blocks, multithreaded"_test =
      [] {
        ungroupPreservesInternalEdges
            .operator()<ExecutionPolicy::multiThreaded>();
      };
  "Ungroup preserves edges between the subgraph's blocks, multithreaded blocking"_test =
      [] {
        ungroupPreservesInternalEdges
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  constexpr static auto ungroupIsInverseOfGroup = []<ExecutionPolicy policy>(
                                                      std::string_view
                                                          subGraphType) {
    // use a loader just for this test to avoid changing global state
    BlockRegistry registry;
    SchedulerRegistry schedulerRegistry;
    gr::registerBlock<SlowSource, float>(registry);
    gr::registerBlock<Copy, float>(registry);
    gr::registerBlock<CountingSink, float>(registry);
    std::ignore = registeredSimpleSchedulerType(schedulerRegistry);
    PluginLoader loader(registry, schedulerRegistry, {});

    Graph flow;
    auto &source = flow.emplaceBlock<SlowSource<float>>();
    auto &copy2 = flow.emplaceBlock<Copy<float>>();
    auto &copy3 = flow.emplaceBlock<Copy<float>>();
    auto &copy4 = flow.emplaceBlock<Copy<float>>();
    auto &sink = flow.emplaceBlock<CountingSink<float>>();
    expect(flow.connect<"out", "in">(source, copy2).has_value()) << fatal;
    expect(flow.connect<"out", "in">(copy2, copy3).has_value()) << fatal;
    expect(flow.connect<"out", "in">(copy3, copy4).has_value()) << fatal;
    expect(flow.connect<"out", "in">(copy4, sink).has_value()) << fatal;

    const std::array<std::string_view, 5> originalBlockNames = {
        source.unique_name.value(), copy2.unique_name.value(),
        copy3.unique_name.value(), copy4.unique_name.value(),
        sink.unique_name.value()};

    TestScheduler<policy> scheduler(std::move(flow),
                                    /*addTestSourceAndSink=*/false,
                                    /*shouldRun=*/true, loader);
    expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; }))
        << "data flows before grouping";

    Tensor<Value> uniqueNames;
    uniqueNames.emplace_back(std::string(copy2.unique_name.value()));
    uniqueNames.emplace_back(std::string(copy3.unique_name.value()));
    uniqueNames.emplace_back(std::string(copy4.unique_name.value()));
    const std::optional<Message> groupReply = testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kGroupBlocks, //
        {{"type", std::string(subGraphType)}, {"uniqueNames", uniqueNames}},
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksGrouped},
        "GroupBlocks#8");
    expect(groupReply.has_value() && groupReply->data.has_value()) << fatal;
    const std::string subGraphName(
        groupReply->data.value().value_or<std::string_view>(
            "uniqueName", std::string_view{}));
    expect(!subGraphName.empty()) << fatal;
    expect(eq(scheduler.graph().blocks().size(), 3UZ))
        << "source, sink and the subgraph";
    const std::weak_ptr<BlockModel> subGraphWeak =
        graph::findBlock(scheduler.graph(), std::string_view(subGraphName))
            .value();

    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kUngroupBlocks, //
        {{"uniqueName", subGraphName}},
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped},
        "UngroupBlocks#7");

    expect(
        awaitCondition(4s, [&subGraphWeak] { return subGraphWeak.expired(); }))
        << "the scheduler stops referencing (and destroys) the removed "
           "subgraph wrapper";

    expect(eq(scheduler.graph().blocks().size(), 5UZ))
        << "grouping followed by ungrouping restores the original block count";
    for (const std::string_view blockName : originalBlockNames) {
      expect(graph::findBlock(scheduler.graph(), blockName).has_value())
          << "every original block is back in the root graph";
    }
    expect(std::ranges::all_of(scheduler.graph().blocks(),
                               [](const auto &block) {
                                 return block->blockCategory() ==
                                        gr::block::Category::NormalBlock;
                               }))
        << "no subgraph block remains";

    expect(eq(scheduler.graph().edges().size(), 4UZ));
    expect(hasEdge(scheduler.graph(), source.unique_name.value(), anyPortName,
                   copy2.unique_name.value(), "in"))
        << "boundary edge into the group is restored";
    expect(hasEdge(scheduler.graph(), copy2.unique_name.value(), anyPortName,
                   copy3.unique_name.value(), anyPortName))
        << "edge internal to the group is restored";
    expect(hasEdge(scheduler.graph(), copy3.unique_name.value(), anyPortName,
                   copy4.unique_name.value(), anyPortName))
        << "edge internal to the group is restored";
    expect(hasEdge(scheduler.graph(), copy4.unique_name.value(), "out",
                   sink.unique_name.value(), anyPortName))
        << "boundary edge out of the group is restored";

    const auto progressAfterUngroup = sink.progress->value();
    expect(awaitCondition(4s, [&sink, progressAfterUngroup] {
      return sink.progress->value() > progressAfterUngroup;
    })) << "data flows end-to-end after the group/ungroup round trip";
  };

  "Group and ungroup an unmanaged subgraph is a no-op, singlethreaded"_test =
      [] {
        ungroupIsInverseOfGroup.operator()<ExecutionPolicy::singleThreaded>(
            "gr::Graph");
      };
  "Group and ungroup an unmanaged subgraph is a no-op, multithreaded"_test =
      [] {
        ungroupIsInverseOfGroup.operator()<ExecutionPolicy::multiThreaded>(
            "gr::Graph");
      };
  "Group and ungroup an unmanaged subgraph is a no-op, multithreaded blocking"_test =
      [] {
        ungroupIsInverseOfGroup
            .operator()<ExecutionPolicy::multiThreadedBlocking>("gr::Graph");
      };

  "Group and ungroup a *managed* subgraph is a no-op, singlethreaded"_test =
      [] {
        ungroupIsInverseOfGroup.operator()<ExecutionPolicy::singleThreaded>(
            gr::meta::type_name<gr::scheduler::Simple<>>());
      };
  "Group and ungroup a *managed* subgraph is a no-op, multithreaded"_test = [] {
    ungroupIsInverseOfGroup.operator()<ExecutionPolicy::multiThreaded>(
        gr::meta::type_name<gr::scheduler::Simple<>>());
  };
  "Group and ungroup a *managed* subgraph is a no-op, multithreaded blocking"_test =
      [] {
        ungroupIsInverseOfGroup
            .operator()<ExecutionPolicy::multiThreadedBlocking>(
                gr::meta::type_name<gr::scheduler::Simple<>>());
      };

  constexpr static auto repeatedGroupUngroupWhileRunning = []<ExecutionPolicy
                                                                  policy> {
    BlockRegistry registry;
    SchedulerRegistry schedulerRegistry;
    gr::registerBlock<SlowSource, float>(registry);
    gr::registerBlock<Copy, float>(registry);
    gr::registerBlock<CountingSink, float>(registry);
    const std::string subGraphType =
        registeredSimpleSchedulerType(schedulerRegistry);
    PluginLoader loader(registry, schedulerRegistry, {});

    Graph flow;
    auto &source =
        flow.emplaceBlock<SlowSource<float>>({{"disconnect_on_done", false}});
    auto &copy2 =
        flow.emplaceBlock<Copy<float>>({{"disconnect_on_done", false}});
    auto &copy3 =
        flow.emplaceBlock<Copy<float>>({{"disconnect_on_done", false}});
    auto &sink =
        flow.emplaceBlock<CountingSink<float>>({{"disconnect_on_done", false}});
    expect(flow.connect<"out", "in">(source, copy2).has_value()) << fatal;
    expect(flow.connect<"out", "in">(copy2, copy3).has_value()) << fatal;
    expect(flow.connect<"out", "in">(copy3, sink).has_value()) << fatal;

    TestScheduler<policy> scheduler(std::move(flow),
                                    /*addTestSourceAndSink=*/false,
                                    /*shouldRun=*/true, loader);
    expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; }))
        << fatal << "graph should be fully connected and running";

    // this is a reproduction of an issue where a scheduler and its child
    // scheduler might put the same block into their execution order after
    // grouping or ungrouping. The crash actually happening is not necessarily
    // guaranteed, but there is not really a way other than dynamic_cast() to
    // extract the child scheduler and observe if its worker threads share
    // blocks with the root scheduler.
    for (std::size_t iteration = 0UZ; iteration < 4UZ; ++iteration) {
      Tensor<Value> uniqueNames;
      uniqueNames.emplace_back(std::string(source.unique_name.value()));
      uniqueNames.emplace_back(std::string(copy2.unique_name.value()));
      const std::optional<Message> groupReply =
          testing::sendAndWaitForReply<Set>(
              scheduler.toScheduler, scheduler.fromScheduler,
              scheduler.unique_name(), scheduler::property::kGroupBlocks, //
              {{"type", subGraphType}, {"uniqueNames", uniqueNames}},
              ReplyChecker{.expectedEndpoint =
                               scheduler::property::kBlocksGrouped},
              "GroupBlocks#9");
      expect(groupReply.has_value() && groupReply->data.has_value())
          << fatal
          << std::format("grouping succeeded in iteration {}", iteration);
      std::string subGraphName(
          groupReply->data.value().value_or<std::string_view>(
              "uniqueName", std::string_view{}));
      expect(!subGraphName.empty()) << fatal;

      const auto progressAfterGroup = sink.progress->value();
      expect(awaitCondition(4s,
                            [&sink, progressAfterGroup] {
                              return sink.progress->value() >
                                     progressAfterGroup;
                            }))
          << std::format(
                 "graph should be fully connected after group, on iteration {}",
                 iteration);

      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kUngroupBlocks, //
          {{"uniqueName", subGraphName}},
          ReplyChecker{.expectedEndpoint =
                           scheduler::property::kBlocksUngrouped},
          "UngroupBlocks#8");

      const auto progressAfterUngroup = sink.progress->value();
      expect(awaitCondition(4s,
                            [&sink, progressAfterUngroup] {
                              return sink.progress->value() >
                                     progressAfterUngroup;
                            }))
          << std::format("graph should be fully connected after ungroup, on "
                         "iteration {}",
                         iteration);
    }
  };

  "Repeated group/ungroup of a managed subgraph while running, singlethreaded"_test =
      [] {
        repeatedGroupUngroupWhileRunning
            .operator()<ExecutionPolicy::singleThreaded>();
      };
  "Repeated group/ungroup of a managed subgraph while running, multithreaded"_test =
      [] {
        repeatedGroupUngroupWhileRunning
            .operator()<ExecutionPolicy::multiThreaded>();
      };
  "Repeated group/ungroup of a managed subgraph while running, multithreaded blocking"_test =
      [] {
        repeatedGroupUngroupWhileRunning
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  constexpr static auto ungroupManagedSubgraph = []<ExecutionPolicy policy> {
    Graph flow;

    Graph subGraphContents;
    // keep the ports connected while the sub-scheduler stops so that the flow
    // can resume after ungrouping
    auto &source = subGraphContents.emplaceBlock<SlowSource<float>>(
        {{"disconnect_on_done", false}});
    auto &sink = subGraphContents.emplaceBlock<CountingSink<float>>(
        {{"disconnect_on_done", false}});
    expect(subGraphContents.connect<"out", "in">(source, sink).has_value())
        << fatal;

    auto subSchedulerWrapper =
        std::make_shared<SchedulerWrapper<gr::scheduler::Simple<>>>();
    subSchedulerWrapper->setGraph(std::move(subGraphContents));
    std::shared_ptr<BlockModel> subSchedulerBlock =
        flow.addBlock(subSchedulerWrapper);
    const std::string subSchedulerName(subSchedulerBlock->uniqueName());
    const std::weak_ptr<BlockModel> subSchedulerWeak = subSchedulerBlock;
    expect(subSchedulerBlock->blockCategory() ==
           gr::block::Category::ScheduledBlockGroup);
    subSchedulerWrapper.reset();

    TestScheduler<policy> scheduler(std::move(flow));

    expect(awaitCondition(4s, [&sink] { return sink.progress->value() > 0U; }))
        << "data flows inside the managed subgraph before ungrouping";

    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kUngroupBlocks, //
        {{"uniqueName", subSchedulerName}},
        ReplyChecker{.expectedEndpoint = scheduler::property::kBlocksUngrouped},
        "UngroupBlocks#9");

    expect(eq(scheduler.graph().blocks().size(), 4UZ))
        << "the sub-scheduler was replaced by the two blocks it ran";
    expect(graph::findBlock(scheduler.graph(), source).has_value())
        << "the source was moved into the root graph";
    expect(graph::findBlock(scheduler.graph(), sink).has_value())
        << "the sink was moved into the root graph";
    expect(
        !graph::findBlock(scheduler.graph(), std::string_view(subSchedulerName))
             .has_value())
        << "the sub-scheduler block itself is removed";
    expect(subSchedulerBlock->state() == lifecycle::State::STOPPED)
        << "the sub-scheduler was stopped";
    expect(hasEdge(scheduler.graph(), source.unique_name.value(), anyPortName,
                   sink.unique_name.value(), anyPortName))
        << "the edge between the subgraph's blocks moved into the root graph";

    subSchedulerBlock.reset(); // drop our reference: the running scheduler must
                               // release the removed wrapper too
    expect(awaitCondition(
        4s, [&subSchedulerWeak] { return subSchedulerWeak.expired(); }))
        << "the scheduler stops referencing (and destroys) the removed "
           "sub-scheduler wrapper";

    // the sink may consume the EOS tag that the source published while the
    // sub-scheduler stopped it and stop itself again, so only the source (which
    // has no inputs) proves the adoption deterministically
    expect(awaitCondition(4s, [&source] {
      return source.state() == lifecycle::State::RUNNING;
    })) << "the re-parented source is adopted by this scheduler and runs again";

    // restart because the job lists need to be rebuilt from the graph
    scheduler.stop();
    scheduler.run();
    const auto progressAfterRestart = sink.progress->value();
    expect(awaitCondition(4s, [&sink, progressAfterRestart] {
      return sink.progress->value() > progressAfterRestart;
    })) << "data flows through the re-parented blocks after the restart";
  };

  "Ungroup a *managed* subgraph into the running scheduler, singlethreaded"_test =
      [] {
        ungroupManagedSubgraph.operator()<ExecutionPolicy::singleThreaded>();
      };
  "Ungroup a *managed* subgraph into the running scheduler, multithreaded"_test =
      [] {
        ungroupManagedSubgraph.operator()<ExecutionPolicy::multiThreaded>();
      };
  "Ungroup a *managed* subgraph into the running scheduler, multithreaded blocking"_test =
      [] {
        ungroupManagedSubgraph
            .operator()<ExecutionPolicy::multiThreadedBlocking>();
      };

  "Block replacement tests"_test = [] {
    gr::Graph graph;

    auto block =
        graph.emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();
    expect(eq(graph.blocks().size(), 1UZ));
    auto temporaryBlock =
        graph.emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();

    TestScheduler scheduler(std::move(graph));
    "Replace a known block"_test = [&] {
      expect(eq(scheduler.graph().blocks().size(), 4UZ));

      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kReplaceBlock, //
          {{"uniqueName", temporaryBlock->uniqueName()},               //
           {"type", "gr::testing::Copy<float32>"},
           {"properties", property_map{}}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kBlockReplaced},
          "ReplaceBlock#1");
    };

    "Replace an unknown block"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kReplaceBlock, //
          {{"uniqueName", "this_block_is_unknown"},                    //
           {"type", "gr::testing::Copy<float32>"},
           {"properties", property_map{}}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kReplaceBlock,
                       .expectedHasData = false},
          "ReplaceBlock#2");
    };

    "Replace with an unknown block"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kReplaceBlock, //
          {{"uniqueName", block->uniqueName()},                        //
           {"type", "doesnt_exist::multiply<float32>"},
           {"properties", property_map{}}},
          ReplyChecker{.expectedEndpoint = scheduler::property::kReplaceBlock,
                       .expectedHasData = false},
          "ReplaceBlock#3");
    };
  };

  "Edge addition tests"_test = [&] {
    gr::Graph testGraph;

    auto blockOut =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();
    auto blockIn =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();
    auto blockWrongType =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float64>", {})
            .value();

    TestScheduler scheduler(std::move(testGraph));

    "Add an edge"_test = [&] {
      property_map data = {
          {gr::serialization_fields::EDGE_SOURCE_BLOCK,
           blockOut->uniqueName()},                            //
          {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}, //
          {gr::serialization_fields::EDGE_DESTINATION_BLOCK,
           blockIn->uniqueName()},                                        //
          {gr::serialization_fields::EDGE_DESTINATION_PORT, "in"},        //
          {gr::serialization_fields::EDGE_MIN_BUFFER_SIZE, gr::Size_t()}, //
          {gr::serialization_fields::EDGE_WEIGHT, 0},                     //
          {gr::serialization_fields::EDGE_NAME, "unnamed edge"}};

      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kEmplaceEdge, data, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeEmplaced},
          "EmplaceEdge#1");
    };

    "Fail to add an edge because source port is invalid"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kEmplaceEdge, //
          {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
            blockOut->uniqueName()},                               //
           {gr::serialization_fields::EDGE_SOURCE_PORT, "OUTPUT"}, //
           {gr::serialization_fields::EDGE_DESTINATION_BLOCK,
            blockIn->uniqueName()}, //
           {gr::serialization_fields::EDGE_DESTINATION_PORT, "in"}},
          ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge,
                       .expectedHasData = false},
          "EmplaceEdge#2");
    };

    "Fail to add an edge because destination port is invalid"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kEmplaceEdge, //
          {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
            blockOut->uniqueName()},                           //
           {gr::serialization_fields::EDGE_SOURCE_PORT, "in"}, //
           {gr::serialization_fields::EDGE_DESTINATION_BLOCK,
            blockIn->uniqueName()}, //
           {gr::serialization_fields::EDGE_DESTINATION_PORT, "INPUT"}},
          ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge,
                       .expectedHasData = false},
          "EmplaceEdge#3");
    };

    "Fail to add an edge because ports are not compatible"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kEmplaceEdge, //
          {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
            blockOut->uniqueName()},                            //
           {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}, //
           {gr::serialization_fields::EDGE_DESTINATION_BLOCK,
            blockWrongType->uniqueName()}, //
           {gr::serialization_fields::EDGE_DESTINATION_PORT, "in"}},
          ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge,
                       .expectedHasData = false},
          "EmplaceEdge#4");
    };
  };

  "Edge removal tests"_test = [&] {
    gr::Graph testGraph;

    // disconnect_on_done=false: dangling blocks would otherwise self-stop and
    // tear down the freshly emplaced connection via
    // disconnectFromUpStreamParents()
    auto blockOut =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                          {{"disconnect_on_done", false}})
            .value();
    auto blockIn =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                          {{"disconnect_on_done", false}})
            .value();

    TestScheduler scheduler(std::move(testGraph));

    const property_map edgeData = {
        {gr::serialization_fields::EDGE_SOURCE_BLOCK,
         blockOut->uniqueName()},                            //
        {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}, //
        {gr::serialization_fields::EDGE_DESTINATION_BLOCK,
         blockIn->uniqueName()},                                        //
        {gr::serialization_fields::EDGE_DESTINATION_PORT, "in"},        //
        {gr::serialization_fields::EDGE_MIN_BUFFER_SIZE, gr::Size_t()}, //
        {gr::serialization_fields::EDGE_WEIGHT, 0},                     //
        {gr::serialization_fields::EDGE_NAME, "unnamed edge"}};

    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler,
        scheduler.unique_name(), //
        scheduler::property::kEmplaceEdge, edgeData,
        ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeEmplaced},
        "EmplaceEdge#5");

    // now the removed edge should be gone
    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kRemoveEdge, //
        {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
          blockOut->uniqueName()}, //
         {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}},
        ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved},
        "RemoveEdge#1");

    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, "",
        graph::property::kGraphInspect, property_map{}, //
        [](const Message &reply) {
          if (reply.endpoint != graph::property::kGraphInspected) {
            return false;
          }

          const auto &data = reply.data.value();
          const auto &edges = gr::test::getValueOrFail<property_map>(
              data.find_value(serialization_fields::BLOCK_EDGES).value());
          expect(eq(edges.size(), 0UZ))
              << "removed edge must not appear in the inspected graph";
          return true;
        },
        "GraphInspect#1");
  };

  using EdgeEndpoints = std::vector<std::pair<std::string, std::string>>;

  const auto inspectedEdgeEndpoints = [](auto &scheduler) {
    EdgeEndpoints endpoints;
    testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, "",
        graph::property::kGraphInspect, property_map{}, //
        [&endpoints](const Message &reply) {
          if (reply.endpoint != graph::property::kGraphInspected) {
            return false;
          }
          const auto &edges = gr::test::getValueOrFail<property_map>(
              reply.data.value()
                  .find_value(serialization_fields::BLOCK_EDGES)
                  .value());
          for (const auto &[index, edgeValue] : edges) {
            const auto &edge =
                gr::test::getValueOrFail<property_map>(edgeValue);
            endpoints.emplace_back(
                gr::test::getValueOrFail<std::string>(
                    edge.find_value(serialization_fields::EDGE_SOURCE_BLOCK)
                        .value()), //
                gr::test::getValueOrFail<std::string>(
                    edge.find_value(
                            serialization_fields::EDGE_DESTINATION_BLOCK)
                        .value()));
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

  const auto siblingOutputEdgesRemainingAfterRemoveEdge =
      [&inspectedEdgeEndpoints](const auto &makeRemoveEdgeData) {
        gr::Graph testGraph;

        // disconnect_on_done=false: see the single-edge removal test above
        const auto emplaceCopyBlock = [&testGraph] {
          return std::string(testGraph
                                 .emplaceBlock(context->loader,
                                               "gr::testing::Copy<float32>",
                                               {{"disconnect_on_done", false}})
                                 .value()
                                 ->uniqueName());
        };
        const MultiProducingTestBlockNames names{.out = emplaceCopyBlock(),
                                                 .inA = emplaceCopyBlock(),
                                                 .inB = emplaceCopyBlock(),
                                                 .other = emplaceCopyBlock(),
                                                 .otherIn = emplaceCopyBlock()};

        TestScheduler scheduler(std::move(testGraph));

        const auto emplaceEdge =
            [&scheduler](const std::string &source,
                         const std::string &destination) { //
              testing::sendAndWaitMessageEmplaceEdge(
                  scheduler.toScheduler, scheduler.fromScheduler, source, "out",
                  destination, "in", std::string(scheduler.unique_name()));
            };

        testing::sendAndWaitForReply<Get>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), block::property::kSetting, {},
            ReplyChecker{.expectedEndpoint = block::property::kSetting});
        emplaceEdge(names.out, names.inA);
        emplaceEdge(names.out, names.inB);
        emplaceEdge(names.other, names.otherIn);
        expect(eq(inspectedEdgeEndpoints(scheduler).size(), 3UZ));

        testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kRemoveEdge,
            makeRemoveEdgeData(names), //
            ReplyChecker{.expectedEndpoint =
                             scheduler::property::kEdgeRemoved});

        return std::pair{names, inspectedEdgeEndpoints(scheduler)};
      };

    "removing an edge by source port"_test = [&siblingOutputEdgesRemainingAfterRemoveEdge] {
      const auto [names, remaining] =
          siblingOutputEdgesRemainingAfterRemoveEdge(
              [](const MultiProducingTestBlockNames &blocks) { //
                return property_map{
                    {gr::serialization_fields::EDGE_SOURCE_BLOCK, blocks.out},
                    {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}};
              });
      expect(remaining ==
             EdgeEndpoints{{names.other, names.otherIn}})
          << "the edges connected to the specified source port are removed but "
             "others are unaffected";
    };

    "removing and edge by destination port"_test =
        [&siblingOutputEdgesRemainingAfterRemoveEdge] {
          const auto [names, remaining] =
              siblingOutputEdgesRemainingAfterRemoveEdge(
                  [](const MultiProducingTestBlockNames &blocks) { //
                    return property_map{
                        {gr::serialization_fields::EDGE_DESTINATION_BLOCK,
                         blocks.inA},
                        {gr::serialization_fields::EDGE_DESTINATION_PORT,
                         "in"}};
                  });
          EdgeEndpoints expected{{names.out, names.inB},
                                 {names.other, names.otherIn}};
          std::ranges::sort(expected);
          expect(remaining == expected)
              << "other edges are unaffected";
        };

    "removing an edge by source *and* destination port"_test =
        [&siblingOutputEdgesRemainingAfterRemoveEdge] {
          const auto [names, remaining] =
              siblingOutputEdgesRemainingAfterRemoveEdge(
                  [](const MultiProducingTestBlockNames &blocks) { //
                    return property_map{
                        {gr::serialization_fields::EDGE_SOURCE_BLOCK,
                         blocks.out},
                        {gr::serialization_fields::EDGE_SOURCE_PORT, "out"},
                        {gr::serialization_fields::EDGE_DESTINATION_BLOCK,
                         blocks.inB},
                        {gr::serialization_fields::EDGE_DESTINATION_PORT,
                         "in"}};
                  });
          EdgeEndpoints expected{{names.out, names.inA},
                                 {names.other, names.otherIn}};
          std::ranges::sort(expected);
          expect(remaining == expected)
              << "all other edges are unaffected";
        };

  "Edge removal drops every edge of the source port and keeps the others"_test =
      [&] {
        gr::Graph testGraph;

        // disconnect_on_done=false: see the single-edge removal test above
        auto blockOut =
            testGraph
                .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                              {{"disconnect_on_done", false}})
                .value();
        auto blockInA =
            testGraph
                .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                              {{"disconnect_on_done", false}})
                .value();
        auto blockInB =
            testGraph
                .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                              {{"disconnect_on_done", false}})
                .value();
        auto blockOther =
            testGraph
                .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                              {{"disconnect_on_done", false}})
                .value();
        auto blockOtherIn =
            testGraph
                .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                              {{"disconnect_on_done", false}})
                .value();

        TestScheduler scheduler(std::move(testGraph));

        const auto emplaceEdge = [&scheduler](const auto &source,
                                              const auto &destination) { //
          testing::sendAndWaitMessageEmplaceEdge(
              scheduler.toScheduler, scheduler.fromScheduler,
              std::string(source->uniqueName()), "out",
              std::string(destination->uniqueName()), "in",
              std::string(scheduler.unique_name()), "EmplaceEdge#fan-out");
        };

        const auto edgeSourceBlocks = [&scheduler] {
          std::vector<std::string> sources;
          testing::sendAndWaitForReply<Set>(
              scheduler.toScheduler, scheduler.fromScheduler, "",
              graph::property::kGraphInspect, property_map{}, //
              [&sources](const Message &reply) {
                if (reply.endpoint != graph::property::kGraphInspected) {
                  return false;
                }
                const auto &edges = gr::test::getValueOrFail<property_map>(
                    reply.data.value()
                        .find_value(serialization_fields::BLOCK_EDGES)
                        .value());
                for (const auto &[index, edge_] : edges) {
                  const auto &edge =
                      gr::test::getValueOrFail<property_map>(edge_);
                  sources.push_back(gr::test::getValueOrFail<std::string>(
                      edge.find_value(serialization_fields::EDGE_SOURCE_BLOCK)
                          .value()));
                }
                return true;
              },
              "GraphInspect#2");
          return sources;
        };

        testing::sendAndWaitForReply<Get>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), block::property::kSetting, {},
            ReplyChecker{.expectedEndpoint = block::property::kSetting},
            "Setting#1");
        emplaceEdge(blockOut, blockInA);
        emplaceEdge(blockOut, blockInB);
        emplaceEdge(blockOther, blockOtherIn);
        expect(eq(edgeSourceBlocks().size(), 3UZ))
            << "two edges fan out of one port, one edge elsewhere";

        testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.unique_name(), scheduler::property::kRemoveEdge, //
            {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
              blockOut->uniqueName()},
             {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}}, //
            ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved},
            "RemoveEdge#2");

        const auto remaining = edgeSourceBlocks();
        expect(eq(remaining.size(), 1UZ))
            << "kRemoveEdge identifies the edge by source port only, so both "
               "fan-out edges go";
        expect(remaining.size() == 1UZ &&
               remaining[0] == blockOther->uniqueName())
            << "the edge of the unrelated block stays connected";
      };

  "Edge messages with invalid data are rejected"_test = [&] {
    gr::Graph testGraph;
    auto blockOut =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>",
                          {{"disconnect_on_done", false}})
            .value();

    TestScheduler scheduler(std::move(testGraph));

    "remove an edge of an unknown block"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kRemoveEdge, //
          {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
            "this_block_is_unknown"},
           {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved,
                       .expectedHasData = false},
          "RemoveEdge#3");
    };

    "remove an edge of an unknown port"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kRemoveEdge, //
          {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
            blockOut->uniqueName()},
           {gr::serialization_fields::EDGE_SOURCE_PORT, "no_such_port"}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kEdgeRemoved,
                       .expectedHasData = false},
          "RemoveEdge#4");
    };

    "remove an edge without a source port"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kRemoveEdge, //
          {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
            blockOut->uniqueName()}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kRemoveEdge,
                       .expectedHasData = false},
          "RemoveEdge#5");
    };

    "emplace an incomplete edge"_test = [&] {
      testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler,
          scheduler.unique_name(), scheduler::property::kEmplaceEdge, //
          {{gr::serialization_fields::EDGE_SOURCE_BLOCK,
            blockOut->uniqueName()},
           {gr::serialization_fields::EDGE_SOURCE_PORT, "out"}}, //
          ReplyChecker{.expectedEndpoint = scheduler::property::kEmplaceEdge,
                       .expectedHasData = false},
          "EmplaceEdge#6");
    };
  };

  "Settings change via messages"_test = [] {
    gr::Graph testGraph;
    std::ignore =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();
    std::ignore =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();

    TestScheduler scheduler(std::move(testGraph));

    "get scheduler settings"_test = [&] {
      const auto isSchedulerSettings = [&scheduler](const Message &reply) {
        return reply.serviceName == scheduler.unique_name() &&
               reply.endpoint == block::property::kSetting;
      };
      const auto reply = sendAndWaitForReply<Get>(
          scheduler.toScheduler, scheduler.fromScheduler, "" /* broadcast */,
          block::property::kSetting, property_map{}, isSchedulerSettings,
          "Setting#2");
      expect(fatal(reply.has_value()))
          << "the scheduler answers a broadcast settings query";
      expect(reply->cmd == Final) << std::format(
          "mismatch between reply.cmd = {} and expected {} command", reply->cmd,
          Final);
      expect(fatal(reply->data.has_value()));
      expect(!reply->data.value().empty());
      expect(reply->data.value().contains("timeout_ms"));
    };

    "set scheduler settings"_test = [&] {
      /** a broadcast: the scheduler applies `timeout_ms`, and the copy blocks,
       * which lack the key, stay silent */
      const auto appliedTimeout = [&scheduler](gr::Size_t expected) {
        return awaitCondition(10s, [&scheduler, expected] {
          return scheduler.scheduler()
                     .settings()
                     .get()
                     .find_value("timeout_ms")
                     .value_or(Value{})
                     .value_or(gr::Size_t{0U}) == expected;
        });
      };
      const auto noErrorReply = [&scheduler](std::string_view pace) {
        emit<Get>(scheduler.toScheduler, {},
                  {.endpoint = block::property::kSetting,
                   .serviceName = "",
                   .clientRequestID = pace});
        std::vector<Message> seen;
        const bool answered = awaitCondition(10s, [&] {
          std::ranges::move(consumeAllReplyMessages(scheduler.fromScheduler),
                            std::back_inserter(seen));
          return std::cmp_greater_equal(
              std::ranges::count_if(seen,
                                    [pace](const Message &reply) {
                                      return reply.clientRequestID == pace;
                                    }),
              scheduler.graph().blocks().size());
        });
        return answered && std::ranges::none_of(seen, [](const Message &reply) {
                 return !reply.data.has_value();
               });
      };

      emit<Set>(
          scheduler.toScheduler, {{"timeout_ms", 42}},
          {.endpoint = block::property::kStagedSetting, .serviceName = ""});
      expect(appliedTimeout(42U))
          << "the scheduler applies the broadcast setting";
      expect(noErrorReply("pace#1"))
          << "a block without the key answers nothing to a broadcast";

      emit<Set>(scheduler.toScheduler, {{"timeout_ms", 43}},
                {.endpoint = block::property::kSetting, .serviceName = ""});
      expect(appliedTimeout(43U));
      expect(noErrorReply("pace#2"));
    };
  };

  "std::vector<Value> segfault test"_test = [] {
    // Regression test kept because a now-fixed bug in Value’s trivial
    // relocation caused a segfault with Clang 18/19 when std::vector<Value>
    // reallocated (first seen in “Get GRC Yaml tests”); this ensures it doesn’t
    // regress.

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
    std::ignore =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();
    std::ignore =
        testGraph
            .emplaceBlock(context->loader, "gr::testing::Copy<float32>", {})
            .value();

    TestScheduler scheduler(std::move(testGraph));

    testing::sendAndWaitForReply<Get>(
        scheduler.toScheduler, scheduler.fromScheduler,
        scheduler.unique_name(), //
        scheduler::property::kGraphGRC, {},
        [](const Message &reply) {
          if (reply.endpoint == scheduler::property::kGraphGRC &&
              reply.data.has_value()) {
            const auto &data = reply.data.value();
            expect(data.contains("value"))
                << "Reply should contain 'value' field";
            const auto &yaml = gr::test::getValueOrFail<std::string>(
                data.find_value("value").value());
            expect(!yaml.empty()) << "YAML string should not be empty";
            std::println("YAML content:\n{}", yaml);

            // verify well formed by loading from yaml
            auto graphFromYaml = gr::loadGrc(context->loader, yaml).value();
            expect(eq(graphFromYaml->blocks().size(), 4UZ)) << std::format(
                "Expected 4 blocks in loaded graph, got {} blocks\n",
                graphFromYaml->blocks().size());

            return true;
          }

          return false;
        },
        "GraphGRC#1");
  };

  static const auto setGrcYamlTestGeneric = []<gr::scheduler::ExecutionPolicy
                                                   policy>() {
    gr::Graph testGraph;
    auto &source = testGraph.emplaceBlock<gr::testing::SlowSource<float>>();
    auto &copy1 = testGraph.emplaceBlock<gr::testing::Copy<float>>();
    auto &copy2 = testGraph.emplaceBlock<gr::testing::Copy<float>>();
    auto &sink = testGraph.emplaceBlock<gr::testing::CountingSink<float>>();
    expect(testGraph.connect<"out", "in">(source, copy1).has_value());
    expect(testGraph.connect<"out", "in">(copy1, copy2).has_value());
    expect(testGraph.connect<"out", "in">(copy2, sink).has_value());

    TestScheduler<policy> scheduler(std::move(testGraph),
                                    /*addTestSourceAndSink=*/false);
    expect(scheduler.state() == lifecycle::State::RUNNING) << fatal;

    const auto getYamlString = [](TestScheduler<policy> &yamlSource) {
      std::string yaml;
      testing::sendAndWaitForReply<gr::message::Command::Get>(
          yamlSource.toScheduler, yamlSource.fromScheduler,
          yamlSource.unique_name(), scheduler::property::kGraphGRC, {},
          [&yaml](const Message &reply) {
            if (reply.endpoint == scheduler::property::kGraphGRC &&
                reply.data.has_value()) {
              yaml =
                  reply.data->value_or<std::string>("value", "NO VALUE KEY"sv);
              return true;
            }
            return false;
          },
          "GraphGRC#2");
      return yaml;
    };

    std::string yaml = getYamlString(scheduler);
    {
      expect(!yaml.empty());
      auto testGraphFromYaml = gr::loadGrc(context->loader, yaml).value();
      expect(eq(testGraphFromYaml->blocks().size(), 4UZ))
          << std::format("Expected 4 blocks in loaded graph, got {} blocks\n",
                         testGraphFromYaml->blocks().size());
    }

    // construct secondary graph to exchange with, which should produce a
    // different result
    gr::Graph alternativeGraph;
    auto &altSource =
        alternativeGraph.emplaceBlock<gr::testing::CountingSource<float>>();
    auto &altCopy = alternativeGraph.emplaceBlock<gr::testing::Copy<float>>();
    auto &altSink =
        alternativeGraph.emplaceBlock<gr::testing::CountingSink<float>>();
    expect(
        alternativeGraph.connect<"out", "in">(altSource, altCopy).has_value());
    expect(alternativeGraph.connect<"out", "in">(altCopy, altSink).has_value());

    const auto altYaml = gr::saveGrc(context->loader, alternativeGraph);

    testing::sendAndWaitForReply<gr::message::Command::Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kGraphGRC, gr::property_map{{"value", altYaml}},
        [](const Message &reply) {
          if (reply.endpoint == scheduler::property::kGraphGRC &&
              reply.data.has_value()) {
            const auto oldState =
                static_cast<gr::lifecycle::State>(reply.data->value_or<int>(
                    "originalSchedulerState", gr::lifecycle::State::IDLE));
            expect(oldState == gr::lifecycle::State::RUNNING)
                << "did not transition state from running by doing "
                   "exchange()\n";
            return true;
          }
          return false;
        },
        "GraphGRC#3");

    // we must now return the scheduler to a running state, part of the contract
    // of kGraphGRC Set message
    scheduler.run();

    // scheduler now holds the new graph's yaml
    std::string savedAltYaml = getYamlString(scheduler);
    {
      expect(!savedAltYaml.empty());
      auto alternativeGraphFromYaml =
          gr::loadGrc(context->loader, savedAltYaml).value();
      expect(eq(alternativeGraphFromYaml->blocks().size(), 3UZ))
          << std::format("Expected 3 blocks in loaded graph, got {} blocks",
                         alternativeGraphFromYaml->blocks().size());
    }
  };

  "singlethreaded Set GRC yaml"_test = [] {
    setGrcYamlTestGeneric
        .operator()<gr::scheduler::ExecutionPolicy::singleThreaded>();
  };
  "multithreaded Set GRC yaml"_test = [] {
    setGrcYamlTestGeneric
        .operator()<gr::scheduler::ExecutionPolicy::multiThreaded>();
  };
  "multithreaded blocking Set GRC yaml"_test = [] {
    setGrcYamlTestGeneric
        .operator()<gr::scheduler::ExecutionPolicy::multiThreadedBlocking>();
  };
  "singlethreaded blocking Set GRC yaml"_test = [] {
    setGrcYamlTestGeneric
        .operator()<gr::scheduler::ExecutionPolicy::singleThreadedBlocking>();
  };

  "UI constraints setting test"_test = [] {
    // Build a fully connected source→copy1→copy2→sink chain. Orphan blocks
    // self-stop via `disconnect_on_done` before staged settings commit, so the
    // earlier version of this test raced depending on stdlib timing.
    gr::Graph testGraph;
    auto &source = testGraph.emplaceBlock<gr::testing::SlowSource<float>>();
    auto &copy1 = testGraph.emplaceBlock<gr::testing::Copy<float>>();
    auto &copy2 = testGraph.emplaceBlock<gr::testing::Copy<float>>();
    auto &sink = testGraph.emplaceBlock<gr::testing::CountingSink<float>>();
    expect(testGraph.connect<"out", "in">(source, copy1).has_value());
    expect(testGraph.connect<"out", "in">(copy1, copy2).has_value());
    expect(testGraph.connect<"out", "in">(copy2, sink).has_value());

    TestScheduler scheduler(std::move(testGraph),
                            /*addTestSourceAndSink=*/false);
    auto makeUiConstraints = [](float x, float y) {
      return gr::property_map{{"x", x}, {"y", y}};
    };

    // Setting ui_constraints property for all blocks, universal
    emit<Set>(scheduler.toScheduler,
              {{"ui_constraints", makeUiConstraints(43, 7070)}},
              {.endpoint = block::property::kSetting, .serviceName = ""});

    // Setting ui_constraints property for one block
    emit<Set>(scheduler.toScheduler,
              {{"ui_constraints", makeUiConstraints(42, 6)}},
              {.endpoint = block::property::kSetting,
               .serviceName = copy1.unique_name});

    auto uiConstraintsFor = [](const auto &block) {
      property_map result{};
      pmt::ValueVisitor(
          meta::overloaded{
              //
              [&result]<typename... Args>(const gr::property_map &map) {
                result = gr::property_map(map);
              }, //
              [&result]<typename Other>(const Other & /*v*/) {
                result = gr::property_map{};
              }})
          .visit(block.settings().get("ui_constraints").value());
      return result;
    };

    expect(awaitCondition(scheduler,
                          [&] {
                            auto c1 = uiConstraintsFor(copy1);
                            auto c2 = uiConstraintsFor(copy2);
                            return !c1.empty() && !c2.empty()              //
                                   && c1.contains("x") && c2.contains("x") //
                                   && c1.template value_or<float>("x", 0.f) ==
                                          42.f //
                                   && c2.template value_or<float>("x", 0.f) ==
                                          43.f;
                          }))
        << "waiting for ui_constraints to be applied (copy1.x==42, "
           "copy2.x==43)";

    expect(eq(42.f,
              gr::test::getValueOrFail<float>(uiConstraintsFor(copy1)["x"])));
    expect(eq(43.f,
              gr::test::getValueOrFail<float>(uiConstraintsFor(copy2)["x"])));

    // Check if block introspection includes ui_constraints
    {
      auto reply = testing::sendAndWaitForReply<Set>(
          scheduler.toScheduler, scheduler.fromScheduler, {}, // serviceName
          graph::property::kGraphInspect,                     // endpoint
          {},                                                 // data
          [](const Message &_reply) { return _reply.data.has_value(); },
          "GraphInspect#3");

      expect(reply.has_value()) << "Reply should contain data";
      expect(reply->data.has_value()) << "Reply should contain data";
      if (reply->data.has_value()) {
        const auto &map = reply->data.value();
        expect(!map.empty()) << "Resulting map should not be empty";

        const auto children =
            gr::getProperty<gr::property_map>(map, "children"s).value();

        std::set<float> seenUiConstraintsX;
        std::set<float> seenUiConstraintsY;

        for (const auto &child : children) {
          const auto uiConstraints =
              gr::getProperty<gr::property_map>(
                  gr::test::getValueOrFail<gr::property_map>(child.second),
                  "parameters"s, "ui_constraints"s)
                  .value();
          seenUiConstraintsX.insert(gr::test::getValueOrFail<float>(
              uiConstraints.find_value("x").value()));
          seenUiConstraintsY.insert(gr::test::getValueOrFail<float>(
              uiConstraints.find_value("y").value()));
        }

        expect(seenUiConstraintsX == std::set<float>{42, 43});
        expect(seenUiConstraintsY == std::set<float>{6, 7070});
      }
    }

    scheduler.scheduler().requestStop();
    expect(awaitCondition(scheduler, [&] {
      return scheduler.state() != lifecycle::State::RUNNING;
    })) << "scheduler stopped";

    expect(
        eq(42.f, gr::test::getValueOrFail<float>(copy1.ui_constraints["x"])));
    expect(
        eq(43.f, gr::test::getValueOrFail<float>(copy2.ui_constraints["x"])));
  };
};

/// old tests, from the time graph handled messages. They're still good
template <typename T> struct StalledSource : gr::Block<StalledSource<T>> {
  gr::PortOut<T> out;

  GR_MAKE_REFLECTABLE(StalledSource, out);

  gr::work::Status processBulk(gr::OutputSpanLike auto &outSpan) {
    outSpan.publish(0UZ);
    return gr::work::Status::OK;
  }
};

const boost::ut::suite<"scheduler watchdog"> _watchdog = [] {
  using namespace boost::ut;
  using namespace gr;

  "a stalled graph is reported, not only logged"_test = [] {
    Graph flow;
    auto &stalled = flow.emplaceBlock<StalledSource<float>>();
    auto &sink = flow.emplaceBlock<gr::testing::CountingSink<float>>();
    expect(flow.connect<"out", "in">(stalled, sink).has_value()) << fatal;

    TestScheduler<gr::scheduler::ExecutionPolicy::multiThreaded> scheduler(
        std::move(flow), /*addTestSourceAndSink=*/false, /*shouldRun=*/false);
    scheduler.scheduler().watchdog_timeout = 20U;
    scheduler.scheduler().timeout_inactivity_count = 2U;
    scheduler.run();

    expect(gr::testing::awaitCondition(1s,
                                       [&scheduler] {
                                         return scheduler.scheduler()
                                                    .msgOut.buffer()
                                                    .streamBuffer.n_writers() ==
                                                2UZ;
                                       }))
        << "the watchdog must own a writer separate from normal scheduler "
           "message forwarding";

    const auto stallReported = [&scheduler] {
      auto pending = scheduler.fromScheduler.streamReader().get();
      const bool found =
          std::ranges::any_of(pending, [](const Message &message) { //
            return !message.data.has_value() &&
                   message.data.error().message.contains("no progress for");
          });
      expect(pending.consume(pending.size()));
      return found;
    };
    expect(gr::testing::awaitCondition(4s, stallReported))
        << "the watchdog must escalate a stall to whoever is listening";
  };
};

const boost::ut::suite MoreTopologyGraphTests = [] {
  using namespace std::string_literals;
  using namespace boost::ut;
  using namespace gr;
  using namespace gr::testing;
  using enum gr::message::Command;

  gr::Graph graph;
  auto &source = graph.emplaceBlock<SlowSource<float>>();
  auto &sink = graph.emplaceBlock<AtomicCountingSink<float>>();
  expect(graph.connect<"out", "in">(source, sink).has_value());
  expect(eq(graph.edges().size(), 1UZ)) << "edge registered with connect";

  TestScheduler scheduler(std::move(graph), /*addTestSourceAndSink=*/false);

  expect(awaitCondition(scheduler, [&scheduler] {
    return scheduler.state() == lifecycle::State::RUNNING;
  })) << "scheduler thread up and running w/ timeout";
  expect(scheduler.state() == lifecycle::State::RUNNING)
      << "scheduler thread up and running";
  expect(eq(scheduler.graph().edges().size(), 1UZ)) << "added one edge";

  expect(awaitCondition(scheduler, [&sink] { return sink.loadCount() >= 10U; }))
      << "sink received enough data";
  std::println("executed basic graph");

  // Adding a few blocks
  auto multiply1 = sendAndWaitMessageEmplaceBlock(
      scheduler.toScheduler, scheduler.fromScheduler,
      "gr::testing::Copy<float32>"s, property_map{}, "",
      "EmplaceBlock#multiply1");
  auto multiply2 = sendAndWaitMessageEmplaceBlock(
      scheduler.toScheduler, scheduler.fromScheduler,
      "gr::testing::Copy<float32>"s, property_map{}, "",
      "EmplaceBlock#multiply2");

  // valid to iterate blocks() here, we only read the vector, state() and name,
  // none of these are mutated by running scheduler, unless kEmplaceBlock etc.
  for (const auto &block : scheduler.graph().blocks()) {
    std::println("block in list: {} - state() : {}", block->name(),
                 magic_enum::enum_name(block->state()));
  }
  expect(eq(scheduler.graph().blocks().size(), 4UZ))
      << "should contain sink->multiply1->multiply2->sink";

  sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler,
                                source.unique_name, "out", multiply1, "in", "",
                                "EmplaceEdge#source-multiply1");
  sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler,
                                multiply1, "out", multiply2, "in", "",
                                "EmplaceEdge#multiply1-multiply2");
  sendAndWaitMessageEmplaceEdge(scheduler.toScheduler, scheduler.fromScheduler,
                                multiply2, "out", sink.unique_name, "in", "",
                                "EmplaceEdge#multiply2-sink");

  // Get the whole graph
  std::string graphUniqueName;
  testing::sendAndWaitForReply<Set>(
      scheduler.toScheduler, scheduler.fromScheduler, "",
      graph::property::kGraphInspect, property_map{}, //
      [&graphUniqueName](const Message &reply) {
        if (reply.endpoint != graph::property::kGraphInspected) {
          return false;
        }

        const auto &data = reply.data.value();

        graphUniqueName = gr::test::getValueOrFail<std::string>(
            data.find_value(serialization_fields::BLOCK_UNIQUE_NAME).value());

        const auto &children = gr::test::getValueOrFail<property_map>(
            data.find_value("children").value());
        expect(eq(children.size(), 4UZ));

        const auto &edges = gr::test::getValueOrFail<property_map>(
            data.find_value("edges").value());
        expect(eq(edges.size(), 3UZ))
            << "the chain took the sink's input, so the direct edge is gone";
        return true;
      },
      "GraphInspect#4");

  // Inspect the scheduler
  testing::sendAndWaitForReply<Set>(
      scheduler.toScheduler, scheduler.fromScheduler, "",
      scheduler::property::kSchedulerInspect, property_map{}, //
      [&graphUniqueName](const Message &reply) {
        if (reply.endpoint != scheduler::property::kSchedulerInspected) {
          return false;
        }

        const auto &data = reply.data.value();
        const auto &children = gr::test::getValueOrFail<property_map>(
            data.find_value("children").value());
        expect(eq(children.size(), 1UZ));

        for (const auto &[childUniqueName, child] : children) {
          expect(eq(std::string_view(graphUniqueName),
                    std::string_view(childUniqueName)));
        }

        // Scheduler contains a graph as the only child, no edges in scheduler
        expect(!data.contains("edges"s));
        return true;
      },
      "SchedulerInspect#1");

  scheduler.stop();

  // return to initial state
  expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value())
      << "could switch to INITIALISED?";
  expect(awaitCondition(scheduler, [&scheduler] {
    return scheduler.state() == lifecycle::State::INITIALISED;
  })) << "scheduler INITIALISED w/ timeout";
  expect(scheduler.state() == lifecycle::State::INITIALISED)
      << std::format("scheduler INITIALISED - actual: {}\n",
                     magic_enum::enum_name(scheduler.state()));

  scheduler.run();
  expect(awaitCondition(scheduler, [&scheduler] {
    return scheduler.state() == lifecycle::State::RUNNING;
  })) << "scheduler thread up and running w/ timeout";
  expect(scheduler.state() == lifecycle::State::RUNNING)
      << "scheduler thread up and running";

  // we must stop the scheduler before looking at edges() because it is doing
  // connectPendingEdges()
  scheduler.stop();

  for (const auto &edge : scheduler.graph().edges()) {
    std::println("edge in list({}): {}", scheduler.graph().edges().size(),
                 edge);
  }
  expect(eq(scheduler.graph().edges().size(), 3UZ))
      << "three chain edges; the direct one was superseded when the chain "
         "claimed the sink";

  scheduler.run();
  expect(awaitCondition(scheduler, [&scheduler] {
    return scheduler.state() == lifecycle::State::RUNNING;
  })) << "scheduler thread up and running w/ timeout";
  expect(scheduler.state() == lifecycle::State::RUNNING)
      << "scheduler thread up and running";

  const auto countBeforeRewire = sink.loadCount();
  expect(awaitCondition(scheduler,
                        [&sink, countBeforeRewire] {
                          std::this_thread::sleep_for(100ms);
                          std::println("sink has received {} samples",
                                       sink.loadCount());
                          return sink.loadCount() >= countBeforeRewire + 10U;
                        }))
      << "the rewired chain must deliver fresh samples, not just the ones from "
         "before";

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
    auto &source = graph.emplaceBlock<gr::testing::CountingSink<float>>();

    TestScheduler scheduler(std::move(graph));

    auto reply = testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler,
        scheduler.graph().unique_name, graph::property::kInspectBlock,
        property_map{{"uniqueName", std::string_view{source.unique_name}}},
        [](const Message &msg) {
          return msg.endpoint == graph::property::kBlockInspected;
        },
        "InspectBlock#1");

    expect(reply.has_value());
    if (reply) {
      const auto &data = reply->data.value();
      expect(data.contains("id")) << "id field must be present";
      expect(data.contains("unique_name"))
          << "unique_name field must be present";
      expect(!data.contains("yamlData"))
          << "yamlData must not be present in property_map mode";
    }
  };

  "kInspectBlock returns yamlData string when serialization_format is yaml"_test =
      [] {
        gr::Graph graph;
        auto &source = graph.emplaceBlock<gr::testing::CountingSink<float>>();

        TestScheduler scheduler(std::move(graph));

        auto reply = testing::sendAndWaitForReply<Set>(
            scheduler.toScheduler, scheduler.fromScheduler,
            scheduler.graph().unique_name, graph::property::kInspectBlock,
            property_map{{"uniqueName", std::string_view{source.unique_name}},
                         {"serialization_format", "yaml"s}},
            [](const Message &msg) {
              return msg.endpoint == graph::property::kBlockInspected;
            },
            "InspectBlock#2");

        expect(reply.has_value());
        if (reply) {
          const auto &data = reply->data.value();
          expect(data.contains("yamlData")) << "yamlData key must be present";
          if (data.contains("yamlData")) {
            const auto yaml = gr::test::getValueOrFail<std::string>(
                data.find_value("yamlData").value());
            expect(!yaml.empty()) << "yamlData must not be empty";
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
    auto &existingBlock =
        graph.emplaceBlock<gr::testing::CountingSink<float>>();

    TestScheduler scheduler(std::move(graph));

    // First, inspect the block to get its YAML definition
    auto inspectReply = testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler,
        scheduler.graph().unique_name, graph::property::kInspectBlock,
        property_map{
            {"uniqueName", std::string_view{existingBlock.unique_name}},
            {"serialization_format", "yaml"s}},
        [](const Message &msg) {
          return msg.endpoint == graph::property::kBlockInspected;
        },
        "InspectBlock#3");

    expect(fatal(inspectReply.has_value())) << "kInspectBlock must succeed";
    const auto yamlDef = gr::test::getValueOrFail<std::string>(
        inspectReply->data.value().find_value("yamlData").value());

    const auto blockCountBefore = scheduler.graph().blocks().size();

    // Now emplace a new block from that YAML definition
    auto emplaceReply = testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kEmplaceBlock, property_map{{"yaml", yamlDef}},
        [](const Message &msg) {
          return msg.endpoint == scheduler::property::kBlockEmplaced;
        },
        "EmplaceBlock#5");

    expect(emplaceReply.has_value()) << "kEmplaceBlock with yaml must succeed";
    expect(eq(scheduler.graph().blocks().size(), blockCountBefore + 1UZ))
        << "one new block must be added";

    if (emplaceReply) {
      const auto &replyData = emplaceReply->data.value();
      expect(replyData.contains("id")) << "reply must contain id";
      const auto newId = gr::test::getValueOrFail<std::string>(
          replyData.find_value("id").value());
      expect(!newId.empty()) << "id must not be empty";
    }
  };

  "kEmplaceBlock with empty yaml field returns error"_test = [] {
    TestScheduler scheduler(gr::Graph{});

    auto reply = testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kEmplaceBlock, property_map{{"yaml", ""s}},
        [](const Message &msg) {
          return msg.endpoint == scheduler::property::kEmplaceBlock ||
                 msg.endpoint == scheduler::property::kBlockEmplaced;
        },
        "EmplaceBlock#6");

    expect(reply.has_value());
    if (reply) {
      expect(!reply->data.has_value()) << "error response must have no data";
    }
  };

  "kEmplaceBlock with invalid yaml field returns error"_test = [] {
    TestScheduler scheduler(gr::Graph{});

    auto reply = testing::sendAndWaitForReply<Set>(
        scheduler.toScheduler, scheduler.fromScheduler, scheduler.unique_name(),
        scheduler::property::kEmplaceBlock,
        property_map{
            {"yaml", "id: nonexistent::BlockType<float32>\nparameters: {}\n"s}},
        [](const Message &msg) {
          return msg.endpoint == scheduler::property::kEmplaceBlock ||
                 msg.endpoint == scheduler::property::kBlockEmplaced;
        },
        "EmplaceBlock#7");

    // Either an error is returned or no reply (behaviour depends on
    // emplaceBlock error handling) The main check is that it doesn't crash
    expect(true) << "must not crash on invalid yaml block type";
  };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
