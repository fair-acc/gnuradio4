#include <boost/ut.hpp>
#include <future>
#include <print>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/MemoryAllocators.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/device/SyclRuntime.hpp>

#include <gnuradio-4.0/test/DeviceExpectation.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include "CollectionTestBlocks.hpp"
#include "device_test_helpers.hpp"

namespace gr::subgraph_test {

using namespace boost::ut;
using namespace gr;

using Copy   = gr::testing::Copy<float>;
using Source = gr::testing::CountingSource<float>;
using Sink   = gr::testing::CountingSink<float>;

/// records, in one shared log, when each member APPLIES a setting and when it RUNS. The group's contract is that
/// every member has applied before any member runs, so one change lands on the same chunk throughout the chain.
struct OrderProbe : gr::Block<OrderProbe> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    gr::Annotated<gr::Size_t, "marker"> marker = 0U;
    GR_MAKE_REFLECTABLE(OrderProbe, in, out, marker);

    static inline std::vector<std::string> log{}; // one group, one thread, one log

    void settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& newSettings) {
        if (newSettings.contains(std::string_view{"marker"})) {
            log.push_back(std::format("{} applied", name.value));
        }
    }

    [[nodiscard]] gr::work::Status processBulk(gr::InputSpanLike auto& input, gr::OutputSpanLike auto& output) {
        log.push_back(std::format("{} ran", name.value));
        const std::size_t n = std::min(input.size(), output.size());
        std::copy_n(input.begin(), n, output.begin());
        std::ignore = input.consume(n);
        output.publish(n);
        return gr::work::Status::OK;
    }
};

struct Accumulate : gr::Block<Accumulate> {
    gr::PortIn<float>  in;
    gr::PortIn<float>  back;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(Accumulate, in, back, out);

    [[nodiscard]] constexpr float processOne(float x, float previous) const noexcept { return x + previous; }
};

struct CopyDrainingFeedback : gr::Block<CopyDrainingFeedback> {
    gr::PortIn<float>                          in;
    gr::PortIn<float, gr::Async, gr::Optional> feedback;
    gr::PortOut<float>                         out;
    GR_MAKE_REFLECTABLE(CopyDrainingFeedback, in, feedback, out);

    gr::work::Status processBulk(InputSpanLike auto& inSpan, InputSpanLike auto& feedbackSpan, OutputSpanLike auto& outSpan) {
        const std::size_t n = std::min(inSpan.size(), outSpan.size());
        std::ranges::copy(inSpan.first(n), outSpan.begin());
        std::ignore = inSpan.consume(n);
        std::ignore = feedbackSpan.consume(feedbackSpan.size());
        outSpan.publish(n);
        return gr::work::Status::OK;
    }
};

struct Gate : gr::Block<Gate> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(Gate, in, out);

    bool open = false; // closed, it leaves every sample on its input

    gr::work::Status processBulk(InputSpanLike auto& inSpan, OutputSpanLike auto& outSpan) {
        const std::size_t n = open ? std::min(inSpan.size(), outSpan.size()) : 0UZ;
        std::ranges::copy(inSpan.first(n), outSpan.begin());
        std::ignore = inSpan.consume(n);
        outSpan.publish(n);
        return gr::work::Status::OK;
    }
};

struct MessageCounter : gr::Block<MessageCounter> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(MessageCounter, in, out);

    std::size_t nDelivered = 0UZ;

    void processMessages(gr::MsgPortInBuiltin& port, std::span<const gr::Message> messages) {
        nDelivered += messages.size();
        gr::Block<MessageCounter>::processMessages(port, messages);
    }

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

struct Started {
    gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;

    explicit Started(gr::Graph&& graph) {
        expect(scheduler.exchange(std::move(graph)).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;
    }
    ~Started() {
        std::ignore = scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = scheduler.changeStateTo(lifecycle::State::STOPPED);
    }
};

struct Pipeline {
    gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
    Sink*                                                               sink   = nullptr;
    gr::DeviceGroupHandle                                               handle = {};
};

// a reversed `emplacementOrder` exercises the topological sort rather than the emplacement order
std::unique_ptr<Pipeline> makePipeline(std::size_t nMembers, bool reverseEmplacement) {
    gr::Graph                inner;
    std::vector<Copy*>       members(nMembers, nullptr);
    std::vector<std::size_t> emplacementOrder(nMembers);
    std::ranges::generate(emplacementOrder, [n = 0UZ]() mutable { return n++; });
    if (reverseEmplacement) {
        std::ranges::reverse(emplacementOrder);
    }
    for (std::size_t slot : emplacementOrder) {
        members[slot] = std::addressof(inner.emplaceBlock<Copy>());
    }
    for (std::size_t i = 1UZ; i < nMembers; ++i) {
        expect(inner.connect(*members[i - 1UZ], "out", *members[i], "in").has_value());
    }

    auto domain = gr::makeDeviceGroup(std::move(inner));
    expect(domain.has_value()) << [&] { return domain ? std::string{} : domain.error().message; };

    auto pipeline    = std::make_unique<Pipeline>();
    pipeline->handle = std::move(domain.value());

    gr::Graph graph;
    auto&     src  = graph.emplaceBlock<Source>();
    auto&     snk  = graph.emplaceBlock<Sink>();
    pipeline->sink = std::addressof(snk);

    const auto&       domainRef = graph.addBlock(std::move(pipeline->handle.block));
    const std::string domainName(domainRef->uniqueName());

    expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(domainName), pipeline->handle.inputs.at(0), gr::undefined_size, 0, "src->domain").has_value());
    expect(graph.emplaceEdge(std::string_view(domainName), pipeline->handle.outputs.at(0), std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "domain->sink").has_value());

    expect(pipeline->scheduler.exchange(std::move(graph)).has_value());
    expect(pipeline->scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
    expect(pipeline->scheduler.changeStateTo(lifecycle::State::RUNNING).has_value());
    return pipeline;
}

std::size_t stepsUntilFirstSample(std::size_t nMembers, bool reverseEmplacement) {
    constexpr std::size_t kCap     = 64UZ;
    auto                  pipeline = makePipeline(nMembers, reverseEmplacement);
    for (std::size_t step = 1UZ; step <= kCap; ++step) {
        std::ignore = pipeline->scheduler.step();
        if (pipeline->sink->count.value > 0U) {
            return step;
        }
    }
    return kCap + 1UZ;
}

const boost::ut::suite<"DeviceGroup"> _deviceGroupTests = [] {
    "makeDeviceGroup exports exactly the ports no interior edge claims, named after their member"_test = [] {
        gr::Graph inner;
        auto&     first  = inner.emplaceBlock<Copy>({{"name", std::string("head")}});
        auto&     second = inner.emplaceBlock<Copy>({{"name", std::string("tail")}});
        expect(inner.connect(first, "out", second, "in").has_value());

        auto domain = gr::makeDeviceGroup(std::move(inner));
        expect(domain.has_value());
        expect(eq(domain->inputs.size(), 1UZ)) << "only the head's input is unclaimed";
        expect(eq(domain->outputs.size(), 1UZ)) << "only the tail's output is unclaimed";
        expect(eq(domain->inputs.at(0), std::string("head:in"))) << "a boundary port carries the name of the member it belongs to";
        expect(eq(domain->outputs.at(0), std::string("tail:out")));
        expect(domain->block->blockCategory() == block::Category::ScheduledBlockGroup);
        expect(domain->block->asSchedulerModel() != nullptr) << "the parent refuses a group that is not a SchedulerModel";
    };

    // two unnamed members of one type collide; an ambiguous port lookup hangs the graph, so refuse it early
    "makeDeviceGroup refuses two members that would export the same port name"_test = [] {
        gr::Graph inner;
        std::ignore = inner.emplaceBlock<Copy>(); // both unnamed => both named after their type
        std::ignore = inner.emplaceBlock<Copy>();

        auto domain = gr::makeDeviceGroup(std::move(inner));
        expect(!domain.has_value()) << "two members exporting one name must be an error, not two ports sharing a name";
        if (!domain.has_value()) {
            expect(domain.error().message.contains("must be unique")) << "the error must say what the user has to change";
        }

        gr::Graph named;
        auto&     a = named.emplaceBlock<Copy>({{"name", std::string("alpha")}});
        auto&     b = named.emplaceBlock<Copy>({{"name", std::string("beta")}});
        std::ignore = a;
        std::ignore = b;
        expect(gr::makeDeviceGroup(std::move(named)).has_value()) << "positive control: the same two members with distinct names are accepted";
    };

    "a domain streams end-to-end inside a parent graph"_test = [] {
        auto pipeline = makePipeline(3UZ, false);
        for (std::size_t i = 0UZ; i < 32UZ; ++i) {
            std::ignore = pipeline->scheduler.step();
        }
        expect(gt(pipeline->sink->count.value, 0U)) << "samples must cross both domain boundaries";

        std::ignore = pipeline->scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = pipeline->scheduler.changeStateTo(lifecycle::State::STOPPED);
    };

    "a running group reports RUNNING, and STOPPED once its parent stops it, as a nested scheduler does"_test = [] {
        auto       pipeline = makePipeline(2UZ, false);
        const auto blocks   = pipeline->scheduler.blocks();
        const auto group    = std::ranges::find_if(blocks, [](const std::shared_ptr<BlockModel>& block) { return block->asSchedulerModel() != nullptr; });
        expect(fatal(group != blocks.end()));
        expect((*group)->state() == lifecycle::State::RUNNING) << "the parent started it through SchedulerModel::start()";

        std::ignore = pipeline->scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = pipeline->scheduler.changeStateTo(lifecycle::State::STOPPED);
        expect((*group)->state() == lifecycle::State::STOPPED);
    };

    "a group applies every member's staged settings before any member runs"_test = [] {
        OrderProbe::log.clear();

        gr::Graph inner;
        auto&     first  = inner.emplaceBlock<OrderProbe>({{"name", std::string("first")}});
        auto&     second = inner.emplaceBlock<OrderProbe>({{"name", std::string("second")}});
        expect(inner.connect(first, "out", second, "in").has_value());

        auto domain = gr::makeDeviceGroup(std::move(inner));
        expect(domain.has_value());
        if (!domain) {
            return;
        }
        BlockModel* domainBlock = domain->block.get();

        gr::Graph                      graph;
        auto&                          src     = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t(8192)}});
        auto&                          snk     = graph.emplaceBlock<Sink>();
        const std::vector<std::string> inputs  = domain->inputs;
        const std::vector<std::string> outputs = domain->outputs;
        const auto&                    added   = graph.addBlock(std::move(domain->block));
        const std::string              name(added->uniqueName());
        expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(name), inputs.at(0), gr::undefined_size, 0, "src->domain").has_value());
        expect(graph.emplaceEdge(std::string_view(name), outputs.at(0), std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "domain->sink").has_value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value());

        // get samples into the group first: with externalStep nothing runs until it is asked to
        for (std::size_t warmUp = 0UZ; warmUp < 4UZ; ++warmUp) {
            std::ignore = src.work(256UZ);
            std::ignore = domainBlock->work(256UZ, gr::device::hostBackend());
        }

        // stage the same change on both members, then take ONE group work() call
        for (const std::shared_ptr<BlockModel>& member : domainBlock->graph()->blocks()) {
            std::ignore = member->settings().setStaged({{"marker", gr::Size_t(7)}});
        }
        OrderProbe::log.clear();
        std::ignore = src.work(256UZ);
        std::ignore = domainBlock->work(256UZ, gr::device::hostBackend());

        const auto firstRun     = std::ranges::find_if(OrderProbe::log, [](const std::string& entry) { return entry.ends_with("ran"); });
        const auto lastApplied  = std::ranges::find_last_if(OrderProbe::log, [](const std::string& entry) { return entry.ends_with("applied"); });
        const auto appliedCount = std::ranges::count_if(OrderProbe::log, [](const std::string& entry) { return entry.ends_with("applied"); });

        expect(eq(appliedCount, 2L)) << std::format("both members must apply the change, log: [{}]", gr::join(OrderProbe::log, ", "));
        expect(firstRun != OrderProbe::log.end()) << "a member must have run";
        if (firstRun != OrderProbe::log.end() && !lastApplied.empty()) {
            expect(lastApplied.begin() < firstRun) << std::format("every member must apply before ANY member runs, or one change lands on a different chunk per hop; log: [{}]", gr::join(OrderProbe::log, ", "));
        }
    };

    // a Domain's interior edges are connected by its OWN graph, not the parent's, so residency must still reach them
    "an interior edge between two same-domain device members is marked device-only"_test = [] {
        gr::Graph inner;
        auto&     first  = inner.emplaceBlock<Copy>({{"compute_domain", std::string("gpu:sycl")}});
        auto&     second = inner.emplaceBlock<Copy>({{"compute_domain", std::string("gpu:sycl")}});
        expect(inner.connect(first, "out", second, "in").has_value());

        auto domain = gr::makeDeviceGroup(std::move(inner));
        expect(domain.has_value());
        BlockModel* domainBlock = domain->block.get();

        gr::Graph                      graph;
        auto&                          src       = graph.emplaceBlock<Source>();
        auto&                          snk       = graph.emplaceBlock<Sink>();
        const std::vector<std::string> inputs    = domain->inputs;
        const std::vector<std::string> outputs   = domain->outputs;
        const auto&                    domainRef = graph.addBlock(std::move(domain->block));
        const std::string              domainName(domainRef->uniqueName());
        expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(domainName), inputs.at(0), gr::undefined_size, 0, "src->domain").has_value());
        expect(graph.emplaceEdge(std::string_view(domainName), outputs.at(0), std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "domain->sink").has_value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()); // triggers startDispatch -> connectPendingEdges

        std::span<Edge> interior = domainBlock->edges();
        expect(eq(interior.size(), 1UZ)) << "the Domain owns exactly the one interior edge";
        if (interior.size() == 1UZ) {
            expect(interior[0]._domain.isDevice()) << "the interior edge must inherit the members' compute_domain";
            expect(interior[0]._domain.access == gr::Access::DeviceOnly) << "an edge inside one device domain never crosses to the host, so it must be device-only";
        }
    };

    // a cycle degrades the sort to emplacement order, giving plausible wrong numbers rather than a failure
    "members run in dependency order, not emplacement order"_test = [] {
        const std::size_t forward = stepsUntilFirstSample(3UZ, false);
        const std::size_t reverse = stepsUntilFirstSample(3UZ, true);
        expect(le(forward, 8UZ)) << "a sorted chain should traverse in a couple of steps";
        expect(eq(reverse, forward)) << "reversing emplacement must not cost a step; the domain sorts topologically";
    };

    // registerSyclRuntime() mutates the process-global registry, so this runs last
    "an interior edge between two same-domain device members lives in memory the device can actually dereference"_test = [] {
        if (!gr::device::registerSyclRuntime()) {
            expect(!gr::testing::deviceDomainRequired("gpu:sycl")) << "GR4_REQUIRE_DEVICE names gpu:sycl but no SYCL backend was compiled in";
            boost::ut::log << "skipped: this build has no SYCL backend compiled in";
            return;
        }
        boost::ut::expect(!gr::device::registerSyclRuntime() || gr::device::hostSyclIsServed()) //
            << "a build with a SYCL backend must serve 'host:sycl'; without it every device case below skips and asserts nothing";
        if (!gr::device::DeviceContextRegistry::instance().isServedExactly("gpu:sycl")) {
            expect(!gr::testing::deviceDomainRequired("gpu:sycl")) << "GR4_REQUIRE_DEVICE names gpu:sycl, so this lane must exercise it rather than skip";
            boost::ut::log << "skipped: no gpu:sycl device is registered on this machine";
            return;
        }
        auto* ctx = gr::device::DeviceContextRegistry::instance().tryResolve("gpu:sycl");

        gr::Graph inner;
        auto&     first  = inner.emplaceBlock<Copy>({{"compute_domain", std::string("gpu:sycl")}});
        auto&     second = inner.emplaceBlock<Copy>({{"compute_domain", std::string("gpu:sycl")}});
        expect(inner.connect(first, "out", second, "in").has_value()) << "the two device members must connect before the domain can be built";

        auto domain = gr::makeDeviceGroup(std::move(inner));
        expect(domain.has_value()) << "makeDeviceGroup must succeed for two device-domain members joined by one interior edge";
        BlockModel* domainBlock = domain->block.get();

        gr::Graph                      graph;
        auto&                          src       = graph.emplaceBlock<Source>();
        auto&                          snk       = graph.emplaceBlock<Sink>();
        const std::vector<std::string> inputs    = domain->inputs;
        const std::vector<std::string> outputs   = domain->outputs;
        const auto&                    domainRef = graph.addBlock(std::move(domain->block));
        const std::string              domainName(domainRef->uniqueName());
        expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(domainName), inputs.at(0), gr::undefined_size, 0, "src->domain").has_value()) << "the source must reach the domain's boundary input";
        expect(graph.emplaceEdge(std::string_view(domainName), outputs.at(0), std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "domain->sink").has_value()) << "the domain's boundary output must reach the sink";

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value()) << "the parent graph must install into the scheduler";
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << "the scheduler must reach INITIALISED before RUNNING";
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << "RUNNING triggers startDispatch -> connectPendingEdges, which resolves the interior edge's data resource";

        std::span<Edge> interior = domainBlock->edges();
        expect(eq(interior.size(), 1UZ)) << "the Domain owns exactly the one interior edge";
        if (interior.size() == 1UZ) {
            expect(interior[0]._domain.access == gr::Access::DeviceOnly) << "an edge interior to one device domain must be marked device-only before its resource is even resolved";

            std::pmr::memory_resource* resource = interior[0]._dataResource;
            expect(resource != nullptr) << "the interior edge must have a resolved data resource once the domain is running";
            if (resource != nullptr) {
                // a double-mapping resource must be sized in granules; 0 means no such constraint
                const std::size_t granularity = gr::allocationGranularity(resource);
                const std::size_t nBytes      = granularity == 0UZ ? sizeof(float) : granularity;
                void*             ptr         = resource->allocate(nBytes, alignof(std::max_align_t));
                expect(ctx->isDeviceAccessible(ptr)) << "an interior edge inside one device domain must allocate memory the device can actually dereference, not merely memory tagged device-only";
                resource->deallocate(ptr, nBytes, alignof(std::max_align_t));
            }
        }
    };

    // `gr:`-prefixed because that is the set the framework auto-forwards
    "a gr: tag survives both domain boundaries at its original sample index"_test = [] {
        using gr::testing::ProcessFunction;
        constexpr gr::Size_t  kSamples  = 1024U;
        constexpr std::size_t kTagIndex = 3UZ;

        gr::Graph inner;
        auto&     first  = inner.emplaceBlock<Copy>();
        auto&     second = inner.emplaceBlock<Copy>();
        expect(inner.connect(first, "out", second, "in").has_value());
        auto domain = gr::makeDeviceGroup(std::move(inner));
        expect(domain.has_value());

        gr::Graph flow;
        auto&     src = flow.emplaceBlock<gr::testing::TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kSamples}, {"mark_tag", false}});
        auto&     snk = flow.emplaceBlock<gr::testing::TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_expected", kSamples}, {"log_tags", true}, {"log_samples", true}});

        gr::property_map payload;
        gr::tag::put(payload, "gr:trigger_name", gr::pmt::Value(std::string("domain-boundary")));
        src._tags.push_back(gr::testing::OwningTag{kTagIndex, payload});

        const std::vector<std::string> inputs    = domain->inputs;
        const std::vector<std::string> outputs   = domain->outputs;
        const auto&                    domainRef = flow.addBlock(std::move(domain->block));
        const std::string              domainName(domainRef->uniqueName());
        expect(flow.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(domainName), inputs.at(0), gr::undefined_size, 0, "src->domain").has_value());
        expect(flow.emplaceEdge(std::string_view(domainName), outputs.at(0), std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "domain->sink").has_value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        expect(scheduler.exchange(std::move(flow)).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value());
        for (std::size_t i = 0UZ; i < 256UZ && snk._samples.size() < static_cast<std::size_t>(kSamples); ++i) {
            std::ignore = scheduler.step();
        }

        expect(ge(snk._samples.size(), static_cast<std::size_t>(kSamples))) << "the samples themselves must arrive before the tag can be judged";
        expect(eq(snk._tags.size(), 1UZ)) << "exactly the one published tag must cross both domain boundaries";
        if (snk._tags.size() == 1UZ) {
            expect(eq(snk._tags[0].index, kTagIndex)) << "a tag that arrives at the wrong sample index is as broken as one that is lost";
            expect(snk._tags[0].map.contains("gr:trigger_name")) << "the forwarded key must survive the trip, not just the tag's position";
        }

        std::ignore = scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = scheduler.changeStateTo(lifecycle::State::STOPPED);
    };

    // settings().set() through a BlockModel never reached the field, so this pins what actually holds
    "makeDeviceGroup leaves its members' settings alone"_test = [] {
        gr::Graph inner;
        auto&     head   = inner.emplaceBlock<Copy>({{"name", std::string("head")}});
        auto&     middle = inner.emplaceBlock<Copy>({{"name", std::string("middle")}});
        auto&     tail   = inner.emplaceBlock<Copy>({{"name", std::string("tail")}});
        expect(inner.connect(head, "out", middle, "in").has_value());
        expect(inner.connect(middle, "out", tail, "in").has_value());
        expect(head.disconnect_on_done && middle.disconnect_on_done && tail.disconnect_on_done) << "precondition: all three start at the default";

        auto domain = gr::makeDeviceGroup(std::move(inner));
        expect(domain.has_value());
        static_cast<gr::DeviceGroupWrapper*>(domain->block.get())->start();

        expect(head.disconnect_on_done) << "a boundary member's settings are the caller's, not the helper's";
        expect(middle.disconnect_on_done) << "and so are an interior member's";
        expect(tail.disconnect_on_done);
    };

    "makeDeviceGroup keeps a port private when asked, and exports the rest"_test = [] {
        gr::Graph inner;
        auto&     head = inner.emplaceBlock<Copy>({{"name", std::string("head")}});
        auto&     tail = inner.emplaceBlock<Copy>({{"name", std::string("tail")}});
        expect(inner.connect(head, "out", tail, "in").has_value());

        auto domain = gr::makeDeviceGroup(std::move(inner), {"tail:out"});
        expect(domain.has_value());
        expect(eq(domain->inputs.size(), 1UZ)) << "the head's input is still exported";
        expect(eq(domain->inputs.at(0), std::string("head:in")));
        expect(eq(domain->outputs.size(), 0UZ)) << "the port named in doNotExport must stay private";
    };

    // two DEVICE domains: only one could have its buffers bound, the other falls back silently
    "a group refuses a cycle closing on a synchronous input, which its parent neither sees nor primes"_test = [] {
        gr::Graph inner;
        auto&     sum  = inner.emplaceBlock<Accumulate>({{"name", std::string("sum")}});
        auto&     echo = inner.emplaceBlock<Copy>({{"name", std::string("echo")}});
        auto&     tap  = inner.emplaceBlock<Copy>({{"name", std::string("tap")}});
        expect(inner.connect(sum, "out", echo, "in").has_value());
        expect(inner.connect(echo, "out", sum, "back").has_value());
        expect(inner.connect(sum, "out", tap, "in").has_value());
        auto group = gr::makeDeviceGroup(std::move(inner));
        expect(group.has_value()) << fatal;

        gr::Graph         graph;
        auto&             src = graph.emplaceBlock<Source>();
        auto&             snk = graph.emplaceBlock<Sink>();
        const std::string groupName(graph.addBlock(std::move(group->block))->uniqueName());
        expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(groupName), "sum:in", gr::undefined_size, 0, "src->group").has_value());
        expect(graph.emplaceEdge(std::string_view(groupName), "tap:out", std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "group->sink").has_value());
        expect(eq(gr::graph::detectFeedbackLoops(gr::graph::flatten(graph)).size(), 0UZ)) << "the parent's view of a group ends at its ports";

        Started started(std::move(graph));
        expect(eq(sum.back.streamReader().available(), 0UZ)) << "an edge inside a group is the group's own; the parent must not prime it";
        expect(sum.state() == lifecycle::State::ERROR) << "nothing primes the cycle, so its synchronous input would wait forever";
    };

    "a group accepts a cycle that closes on an asynchronous input, whichever member its walk meets first"_test = [] {
        gr::Graph inner;
        auto&     b = inner.emplaceBlock<Accumulate>({{"name", std::string("b")}});
        auto&     p = inner.emplaceBlock<Copy>({{"name", std::string("p")}});
        auto&     a = inner.emplaceBlock<CopyDrainingFeedback>({{"name", std::string("a")}});
        expect(inner.connect(p, "out", a, "in").has_value());
        expect(inner.connect(a, "out", b, "in").has_value());
        expect(inner.connect(b, "out", a, "feedback").has_value());
        auto group = gr::makeDeviceGroup(std::move(inner));
        expect(group.has_value()) << fatal;
        gr::Graph graph;
        std::ignore = graph.addBlock(std::move(group->block));
        Started started(std::move(graph));
        expect(b.state() != lifecycle::State::ERROR && a.state() != lifecycle::State::ERROR) << "`b` is met first and its `in` is synchronous, yet the cycle closes on `a.feedback`, which waits for nothing";
    };

    "a group whose port collection is wired in full has no boundary there, one wired in part is refused naming the free element"_test = [] {
        const auto wire = [](bool full) {
            gr::Graph  inner;
            auto&      source = inner.emplaceBlock<gr::testing::VectorSource<float>>({{"name", std::string("source")}});
            auto&      sink   = inner.emplaceBlock<gr::testing::VectorSink<float>>({{"name", std::string("sink")}});
            const auto link   = [&](std::string from, std::string to) { expect(inner.connect(source, gr::PortDefinition{std::move(from)}, sink, gr::PortDefinition{std::move(to)}).has_value()); };
            link("outA#0", "inA#0");
            link("outA#1", "inA#1");
            link("outB#0", "inB#0");
            if (full) {
                link("outB#1", "inB#1");
            }
            return gr::boundaryPorts(inner);
        };
        const auto wiredInFull = wire(true);
        expect(wiredInFull.has_value()) << [&] { return wiredInFull ? std::string{} : wiredInFull.error().message; };
        expect(wiredInFull.has_value() && wiredInFull->inputs.empty() && wiredInFull->outputs.empty()) << "every element is claimed inside";
        const auto wiredInPart = wire(false);
        expect(!wiredInPart.has_value()) << "a free element of a collection is neither exported nor dropped silently";
        expect(!wiredInPart.has_value() && wiredInPart.error().message.contains("outB#1")) << [&] { return wiredInPart ? std::string{} : wiredInPart.error().message; };
    };

    "a group restarted after a stop starts from fresh interior edges, not from what the stopped run left on them"_test = [] {
        gr::Graph inner;
        auto&     copy = inner.emplaceBlock<Copy>({{"name", std::string("copy")}});
        auto&     gate = inner.emplaceBlock<Gate>({{"name", std::string("gate")}});
        expect(inner.connect(copy, "out", gate, "in").has_value());
        auto group = gr::makeDeviceGroup(std::move(inner));
        expect(group.has_value()) << fatal;

        gr::Graph         graph;
        auto&             src = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{8U}}});
        auto&             snk = graph.emplaceBlock<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"log_samples", true}});
        const std::string groupName(graph.addBlock(std::move(group->block))->uniqueName());
        expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(groupName), "copy:in", gr::undefined_size, 0, "src->group").has_value());
        expect(graph.emplaceEdge(std::string_view(groupName), "gate:out", std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "group->sink").has_value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value()) << fatal;
        const auto runSteps = [&scheduler] {
            expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;
            expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;
            for (std::size_t step = 0UZ; step < 10UZ; ++step) {
                std::ignore = scheduler.step();
            }
            expect(scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP).has_value());
            expect(scheduler.changeStateTo(lifecycle::State::STOPPED).has_value());
        };

        runSteps();
        expect(eq(gate.in.streamReader().available(), 8UZ)) << "the closed gate leaves the first run's samples on the interior edge";
        const void* const interiorRing = copy.out.bufferIdentity();

        gate.open   = true;
        std::ignore = src.settings().setStaged({{"default_value", 100.f}});
        runSteps();
        const std::vector<float> delivered(snk._samples.begin(), snk._samples.end());
        expect(delivered == std::vector{101.f, 102.f, 103.f, 104.f, 105.f, 106.f, 107.f, 108.f}) << std::format("the second run delivers its own samples, none left over from the first: {}", delivered);
        expect(copy.out.bufferIdentity() == interiorRing) << "and reuses the interior ring, as a restarted scheduler keeps its edges";
    };

    "a group made from running blocks keeps the values on its interior edges, which a member may wait for"_test = [] {
        gr::BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;
        gr::Graph graph;
        auto&     src  = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{8U}}});
        auto&     copy = graph.emplaceBlock<Copy>();
        auto&     gate = graph.emplaceBlock<Gate>();
        auto&     snk  = graph.emplaceBlock<Sink>();
        expect(graph.connect(src, "out", copy, "in").has_value());
        expect(graph.connect(copy, "out", gate, "in").has_value());
        expect(graph.connect(gate, "out", snk, "in").has_value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;
        for (std::size_t step = 0UZ; step < 10UZ; ++step) {
            std::ignore = scheduler.step();
        }
        expect(fatal(eq(gate.in.streamReader().available(), 8UZ))) << "the closed gate holds every sample on the edge from copy";

        const auto members = gr::graph::findBlocks(scheduler.graph(), std::vector{std::string(copy.unique_name), std::string(gate.unique_name)});
        expect(fatal(members.has_value()));
        const auto group = scheduler.graph().groupBlocks(*members, "gr::DeviceGroup", registry);
        expect(fatal(group.has_value() && (*group)->asSchedulerModel() != nullptr));
        (*group)->asSchedulerModel()->start();
        expect(eq(gate.in.streamReader().available(), 8UZ)) << "the group starts with the samples the running members left in flight";
        (*group)->asSchedulerModel()->stop();
        expect(scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP).has_value());
        expect(scheduler.changeStateTo(lifecycle::State::STOPPED).has_value());
    };

    "a group created by name takes the settings a save writes, refusing none of them"_test = [] {
        gr::BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;
        gr::Graph                     graph;
        gr::log::HistoryLoggerBackend capture;
        gr::log::Backend* const       previousBackend = gr::log::setBackend(&capture);
        const auto                    group           = graph.emplaceBlock("gr::DeviceGroup", {{"name", std::string("region")}, {"compute_domain", std::string("host")}, {"unique_name", std::string("gr::DeviceGroup#7")}, {"input_chunk_size", gr::Size_t{1U}}}, registry);
        std::ignore                                   = gr::log::setBackend(previousBackend);
        expect(group.has_value()) << fatal;
        std::size_t refusals = 0UZ;
        std::ignore          = capture.snapshot([](const gr::log::LogRecord& record, void* count) noexcept { *static_cast<std::size_t*>(count) += std::string_view(record.text, record.textLength).contains("settings refused") ? 1UZ : 0UZ; }, &refusals);
        expect(eq(refusals, 0UZ)) << "a save also writes read-only settings such as unique_name; creating the group from them refuses none";
        expect((*group)->blockCategory() == block::Category::ScheduledBlockGroup);
        expect(eq((*group)->name(), std::string_view("region")));
        const auto domain = (*group)->settings().get("compute_domain");
        expect(domain.has_value() && domain->value_or(std::string_view{}) == "host") << "the group keeps the compute_domain it was created with";
    };

    "a group refuses a transparent sub-graph as a member"_test = [] {
        gr::Graph inner;
        auto&     copy = inner.emplaceBlock<Copy>({{"name", std::string("copy")}});
        std::ignore    = inner.emplaceBlock<gr::Graph>();
        auto group     = gr::makeDeviceGroup(std::move(inner));
        expect(group.has_value()) << fatal;

        gr::Graph         graph;
        auto&             src = graph.emplaceBlock<Source>();
        const std::string groupName(graph.addBlock(std::move(group->block))->uniqueName());
        expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(groupName), "copy:in", gr::undefined_size, 0, "src->group").has_value());

        Started started(std::move(graph));
        expect(copy.state() == lifecycle::State::ERROR) << "a transparent sub-graph's members belong to whoever flattens it, and a group flattens nothing";
    };

    "a parent still primes a loop that runs through a group's ports"_test = [] {
        gr::Graph inner;
        std::ignore = inner.emplaceBlock<Copy>({{"name", std::string("echo")}});
        auto group  = gr::makeDeviceGroup(std::move(inner));
        expect(group.has_value()) << fatal;

        gr::Graph         graph;
        auto&             src = graph.emplaceBlock<Source>();
        auto&             sum = graph.emplaceBlock<Accumulate>();
        auto&             snk = graph.emplaceBlock<Sink>();
        const std::string groupName(graph.addBlock(std::move(group->block))->uniqueName());
        expect(graph.connect(src, "out", sum, "in").has_value());
        expect(graph.emplaceEdge(std::string_view(sum.unique_name), "out", std::string_view(groupName), "echo:in", gr::undefined_size, 0, "sum->group").has_value());
        expect(graph.emplaceEdge(std::string_view(groupName), "echo:out", std::string_view(sum.unique_name), "back", gr::undefined_size, 0, "group->sum").has_value());
        expect(graph.connect(sum, "out", snk, "in").has_value());
        expect(eq(gr::graph::detectFeedbackLoops(gr::graph::flatten(graph)).size(), 1UZ)) << "the loop through the group's ports is the parent's";

        Started started(std::move(graph));
        expect(eq(sum.back.streamReader().available(), 1UZ)) << "the loop closes in the parent, so the parent primes it with one sample";
    };

    "a group passes on to its members only the messages to every block or to one of its members, and a nested group filters its own"_test = [] {
        gr::Graph plainMembers;
        auto&     plain      = plainMembers.emplaceBlock<MessageCounter>({{"name", std::string("plain")}});
        auto      plainGroup = gr::makeDeviceGroup(std::move(plainMembers));
        expect(plainGroup.has_value()) << fatal;

        gr::Graph innerMembers;
        auto&     grandchild = innerMembers.emplaceBlock<MessageCounter>({{"name", std::string("grandchild")}});
        auto      innerGroup = gr::makeDeviceGroup(std::move(innerMembers));
        expect(innerGroup.has_value()) << fatal;
        gr::Graph outerMembers;
        std::ignore     = outerMembers.addBlock(std::move(innerGroup->block));
        auto outerGroup = gr::makeDeviceGroup(std::move(outerMembers));
        expect(outerGroup.has_value()) << fatal;

        gr::Graph graph;
        std::ignore = graph.addBlock(std::move(plainGroup->block));
        std::ignore = graph.addBlock(std::move(outerGroup->block));
        Started        started(std::move(graph));
        gr::MsgPortOut toScheduler;
        expect(toScheduler.connect(started.scheduler.msgIn).has_value()) << fatal;
        for (const std::string_view service : {"stranger", "plain", "", "grandchild"}) {
            gr::emit<gr::message::Command::Get>(toScheduler, gr::property_map{}, {.endpoint = gr::block::property::kSetting, .serviceName = service});
        }

        const auto bothServed = [&] { return plain.nDelivered >= 2UZ && grandchild.nDelivered >= 2UZ; };
        for (std::size_t step = 0UZ; step < 100UZ && !bothServed(); ++step) {
            std::ignore = started.scheduler.step();
        }
        for (std::size_t step = 0UZ; step < 10UZ; ++step) { // a stranger's message, if passed on, arrives by now
            std::ignore = started.scheduler.step();
        }
        expect(eq(plain.nDelivered, 2UZ)) << "its own and the one to every block, never the stranger's or the grandchild's";
        expect(eq(grandchild.nDelivered, 2UZ)) << "through two groups, its own and the one to every block, never the stranger's or plain's";
    };

    "a group refused at start tells the flow graph why: the run returns the refusal's reason"_test = [] {
        gr::Graph inner;
        auto&     sum  = inner.emplaceBlock<Accumulate>({{"name", std::string("sum")}});
        auto&     echo = inner.emplaceBlock<Copy>({{"name", std::string("echo")}});
        auto&     tap  = inner.emplaceBlock<Copy>({{"name", std::string("tap")}});
        expect(inner.connect(sum, "out", echo, "in").has_value());
        expect(inner.connect(echo, "out", sum, "back").has_value());
        expect(inner.connect(sum, "out", tap, "in").has_value());
        auto group = gr::makeDeviceGroup(std::move(inner));
        expect(group.has_value()) << fatal;

        gr::Graph         graph;
        auto&             src = graph.emplaceBlock<Source>();
        auto&             snk = graph.emplaceBlock<Sink>();
        const std::string groupName(graph.addBlock(std::move(group->block))->uniqueName());
        expect(graph.emplaceEdge(std::string_view(src.unique_name), "out", std::string_view(groupName), "sum:in", gr::undefined_size, 0, "src->group").has_value());
        expect(graph.emplaceEdge(std::string_view(groupName), "tap:out", std::string_view(snk.unique_name), "in", gr::undefined_size, 0, "group->sink").has_value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value()) << fatal;
        auto       runner   = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
        const bool finished = runner.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
        expect(finished) << "a refused group ends its run";
        if (!finished) {
            scheduler.requestStop();
        }
        const std::expected<void, gr::Error> ran = runner.get();
        expect(!ran.has_value() && ran.error().message.contains("closes on its synchronous input")) << [&] { return ran ? std::string("the run succeeded") : ran.error().message; };
        expect(scheduler.state() == lifecycle::State::ERROR) << std::format("the run ends in {}", gr::meta::enumName(scheduler.state()).value_or("?"));
    };

    "makeDeviceGroup refuses members spread across two device domains"_test = [] {
        gr::Graph mixed;
        auto&     cuda = mixed.emplaceBlock<Copy>({{"name", std::string("a")}, {"compute_domain", std::string("gpu:cuda")}});
        auto&     sycl = mixed.emplaceBlock<Copy>({{"name", std::string("b")}, {"compute_domain", std::string("gpu:sycl")}});
        expect(mixed.connect(cuda, "out", sycl, "in").has_value());

        auto refused = gr::makeDeviceGroup(std::move(mixed));
        expect(!refused.has_value()) << "two device domains in one group must be an error, not a silent host fallback for one of them";
        if (!refused.has_value()) {
            expect(refused.error().message.contains("at most one device")) << "the error must say what the constraint is";
        }

        gr::Graph allowed;
        auto&     host   = allowed.emplaceBlock<Copy>({{"name", std::string("a")}});
        auto&     device = allowed.emplaceBlock<Copy>({{"name", std::string("b")}, {"compute_domain", std::string("gpu:cuda")}});
        expect(allowed.connect(host, "out", device, "in").has_value());
        expect(gr::makeDeviceGroup(std::move(allowed)).has_value()) << "a host member alongside one device domain is a legitimate mix";
    };
};

} // namespace gr::subgraph_test

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
