#ifndef GNURADIO_DEVICE_GROUP_HPP
#define GNURADIO_DEVICE_GROUP_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/SchedulerModel.hpp>
#include <gnuradio-4.0/meta/indirect.hpp>

#include <algorithm>
#include <expected>
#include <format>
#include <memory>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace gr {

[[nodiscard]] inline std::expected<void, Error> refuseTwoDeviceDomains(const gr::Graph& members, log::CallSite location = {});

namespace detail {

/// the port's name, `name#k` for element k of a collection
[[nodiscard]] inline std::string resolvePortName(BlockModel& block, PortDirection direction, const PortDefinition& definition) {
    if (const auto* named = std::get_if<PortDefinition::StringBased>(&definition.definition)) {
        return named->name;
    }
    auto&                             ports = direction == PortDirection::INPUT ? block.dynamicInputPorts() : block.dynamicOutputPorts();
    const PortDefinition::IndexBased& index = std::get<PortDefinition::IndexBased>(definition.definition);
    if (index.topLevel >= ports.size()) {
        return {};
    }
    const std::string name = BlockModel::portName(ports[index.topLevel]);
    return index.subIndex == meta::invalid_index ? name : std::format("{}#{}", name, index.subIndex);
}

[[nodiscard]] inline std::string boundaryName(std::string_view blockName, std::string_view portName) { return std::format("{}:{}", blockName, portName); }

} // namespace detail

/// a port no interior edge claims
struct BoundaryPort {
    std::string unique; // the member's unique name, for looking the port up
    std::string name;   // the member's user-provided name, for the exported label
    std::string port;
};

struct Boundaries {
    std::vector<BoundaryPort> inputs;
    std::vector<BoundaryPort> outputs;
};

/// what makeDeviceGroup would export, for callers that must act on the boundary before the group exists
[[nodiscard]] inline std::expected<Boundaries, Error> boundaryPorts(const gr::Graph& members, const std::set<std::string>& doNotExport = {}, log::CallSite location = {}) {
    using PortKey = std::pair<std::string, std::string>; // block unique name, port name
    auto keyOf    = [](const BoundaryPort& b) { return PortKey{b.unique, b.port}; };

    std::set<PortKey> claimedInputs;
    std::set<PortKey> claimedOutputs;
    for (const Edge& edge : members.edges()) {
        if (edge.sourceBlock()) {
            claimedOutputs.emplace(std::string(edge.sourceBlock()->uniqueName()), detail::resolvePortName(*edge.sourceBlock(), PortDirection::OUTPUT, edge.sourcePortDefinition()));
        }
        if (edge.destinationBlock()) {
            claimedInputs.emplace(std::string(edge.destinationBlock()->uniqueName()), detail::resolvePortName(*edge.destinationBlock(), PortDirection::INPUT, edge.destinationPortDefinition()));
        }
    }

    std::vector<BoundaryPort> boundaryInputs;
    std::vector<BoundaryPort> boundaryOutputs;
    for (const auto& member : members.blocks()) {
        const std::string memberName(member->uniqueName());
        const std::string memberLabel(member->name());

        const auto collect = [&](PortDirection direction, const std::set<PortKey>& claimed, std::vector<BoundaryPort>& out) -> std::expected<void, Error> {
            auto& ports = direction == PortDirection::INPUT ? member->dynamicInputPorts() : member->dynamicOutputPorts();
            for (const auto& portOrCollection : ports) {
                BoundaryPort candidate{memberName, memberLabel, BlockModel::portName(portOrCollection)};
                if (doNotExport.contains(detail::boundaryName(candidate.name, candidate.port))) {
                    continue;
                }
                if (const auto* collection = std::get_if<BlockModel::NamedPortCollection>(&portOrCollection)) {
                    const auto isFree   = [&](std::size_t k) { return !claimed.contains(PortKey{memberName, std::format("{}#{}", candidate.port, k)}); };
                    const auto elements = std::views::iota(0UZ, collection->ports.size());
                    if (const auto free = std::ranges::find_if(elements, isFree); free != elements.end()) {
                        return std::unexpected(Error(std::format("block '{}' leaves '{}#{}' of a port collection free; a domain cannot export collections yet, so wire every element inside", memberName, candidate.port, *free), location));
                    }
                    continue;
                }
                if (!claimed.contains(keyOf(candidate))) {
                    out.push_back(std::move(candidate));
                }
            }
            return {};
        };

        if (auto result = collect(PortDirection::INPUT, claimedInputs, boundaryInputs); !result) {
            return std::unexpected(result.error());
        }
        if (auto result = collect(PortDirection::OUTPUT, claimedOutputs, boundaryOutputs); !result) {
            return std::unexpected(result.error());
        }
    }

    return Boundaries{.inputs = std::move(boundaryInputs), .outputs = std::move(boundaryOutputs)};
}

/**
 * A group of blocks sharing one compute domain, run synchronously by one in-built scheduler from work().
 *
 * The caller drives it rather than it running a work loop of its own, which is what single-threaded device
 * submission needs. Members run depth-first, starting from those that take a group input. An interior cycle is
 * accepted only if it closes on an input that runs without a sample waiting (a Loop's `next`), whatever that order.
 */
struct DeviceGroup : gr::Block<DeviceGroup> {
    using Description = Doc<R""(@brief a block group whose in-built scheduler runs its members synchronously from `work()`, depth-first from the members that take a group input.

- the members share at most one device `compute_domain`, which becomes the group's;
- a cycle closes on an asynchronous input, such as Loop's `next`;
- messages to every block, or naming a member, pass on to all members;
- an edit message whose `target_graph` names the group changes its body: the body stops, takes the edit and restarts alone, its members keeping their names and settings;
- a body that an edit leaves incomplete or unable to start reports why and waits for the next edit.)"">;

    GR_MAKE_REFLECTABLE(DeviceGroup);

    constexpr static block::Category blockCategory = block::Category::ScheduledBlockGroup;

    meta::indirect<gr::Graph>                _graph{};
    std::vector<std::shared_ptr<BlockModel>> _order; // topological; empty until startDispatch()
    bool                                     _quiescent    = false;
    device::DeviceContext*                   _groupContext = nullptr; // the group's single device domain, latched at start; NOT Block::_deviceContext, which is this group block's own residency
    MsgPortOutForChildren                    toMembers;               // no scheduler reaches a member, so the group passes on what is not its own
    std::string                              _refusal;                // why startDispatch() refused, sent to the flow graph by the next work()
    bool                                     _awaitsNextEdit = false; // an edit left the body incomplete or refused: idles instead of ending the parent's run

    [[nodiscard]] const gr::Graph& graph() const noexcept { return *_graph; }
    [[nodiscard]] gr::Graph&       graph() noexcept { return *_graph; }

    [[nodiscard]] std::span<std::shared_ptr<BlockModel>>       blocks() noexcept { return _graph->blocks(); }
    [[nodiscard]] std::span<const std::shared_ptr<BlockModel>> blocks() const noexcept { return _graph->blocks(); }
    [[nodiscard]] std::span<Edge>                              edges() noexcept { return _graph->edges(); }
    [[nodiscard]] std::span<const Edge>                        edges() const noexcept { return _graph->edges(); }

    void setGraph(gr::Graph&& newGraph) { _graph = meta::indirect<gr::Graph>(std::move(newGraph)); } // gr::Graph move-assignment is deleted

    void shareProgress(const std::shared_ptr<gr::Sequence>& schedulerProgress) noexcept {
        _graph->shareProgress(schedulerProgress); // a member emplaced into the body later gets this one too
        if (this->progress != schedulerProgress) {
            this->progress = schedulerProgress;
        }
    }

    // not only in makeDeviceGroup(): setGraph() replaces the graph wholesale, so the invariant belongs to a RUNNING group
    void startDispatch() {
        _order        = sweepOrder();
        _groupContext = nullptr; // cleared before the refusal below can return, or a restart keeps the last one
        _refusal.clear();
        _awaitsNextEdit = false;
        if (auto singleDomain = gr::refuseTwoDeviceDomains(*_graph); !singleDomain) {
            failGroup(singleDomain.error().message);
            return;
        }
        if (auto cycles = refuseCyclesThatWaitForever(); !cycles) {
            failGroup(cycles.error().message);
            return;
        }
        // a transparent group's members belong to whoever flattens it, and nothing here does
        for (const auto& member : _order) {
            if (member->blockCategory() == block::Category::TransparentBlockGroup) {
                failGroup(std::format("device group '{}': member '{}' is a transparent block group, which a group cannot drive; make it a group of its own", this->name.value, member->name()));
                return;
            }
        }

        for (const auto& member : _order) { // as a parent's reset(): a nested scheduler starts only from INITIALISED, and resets its own edges there
            if (member->asSchedulerModel() != nullptr && (member->state() == lifecycle::State::STOPPED || member->state() == lifecycle::State::ERROR)) {
                std::ignore = member->changeStateTo(lifecycle::State::INITIALISED);
            }
        }
        const bool isGroupedWhileRunning = std::ranges::any_of(_order, [](const std::shared_ptr<BlockModel>& member) { return member->state() == lifecycle::State::RUNNING; });
        if (!isGroupedWhileRunning) {
            _graph->disconnectAllEdges(); // as a scheduler's start(): a restart must not see what a stopped run left in flight
        }
        std::ignore = _graph->connectPendingEdges(); // interior edges only; the boundary ones belong to the parent

        const auto groupOut = this->msgOut.buffer();
        for (const auto& member : _order) {
            std::ignore = member->msgIn->disconnect();
            if (const auto connected = toMembers.connect(*member->msgIn); !connected) {
                failGroup(std::format("device group '{}': member '{}' takes no messages: {}", this->name.value, member->name(), connected.error().message));
                return;
            }
            member->msgOut->setBuffer(groupOut.streamBuffer, groupOut.tagBuffer);
        }

        if (_quiescent) { // restarted after an edit: a member without input or without any reader would end, and disconnect the blocks around the group
            for (const auto& member : _order) {
                const std::vector<graph::MandatoryPort> ports            = graph::mandatoryStreamPorts(*member);
                const auto                              isOutput         = [](const graph::MandatoryPort& port) { return port.direction == gr::PortDirection::OUTPUT; };
                const auto                              unconnectedInput = std::ranges::find_if(ports, [](const graph::MandatoryPort& port) { return port.direction == gr::PortDirection::INPUT && !port.connected; });
                const bool                              hasNoReader      = std::ranges::any_of(ports, isOutput) && std::ranges::none_of(ports, [&isOutput](const graph::MandatoryPort& port) { return isOutput(port) && port.connected; });
                if (unconnectedInput == ports.end() && !hasNoReader) {
                    continue;
                }
                const std::string missing = unconnectedInput != ports.end() ? std::format("its mandatory input port '{}' not connected", unconnectedInput->name) : std::string("none of its mandatory output ports connected");
                _refusal                  = std::format("device group '{}' waits for an edit that completes its body: member '{}' has {}", this->name.value, member->name(), missing);
                _awaitsNextEdit           = true;
                return;
            }
        }

        // at most one device domain across the members is already an invariant, so the first one found is the
        // group's: it is the queue every member's work is enqueued on, and therefore the one barrier to take.
        // This has to settle before any member starts, because starting is when a member decides its residency --
        // a member that reaches RUNNING without the group's context would re-seat its fields onto device memory and
        // then be run on the host.
        for (const auto& member : _order) {
            const auto             setting = member->settings().get("compute_domain");
            const std::string_view domain  = setting ? setting->value_or(std::string_view{}) : std::string_view{};
            if (!ComputeDomain::parse(domain).isDevice()) {
                continue;
            }
            // the same decision a scheduler makes for a loose block, so a member cannot be answered by a device it
            // did not ask for merely because it is inside a group
            const device::DomainOutcome outcome = device::resolveDeclaredDomain(domain);
            if (outcome.refused) {
                failGroup(std::format("device group '{}': member '{}' compute_domain '{}' is required and {}", this->name.value, member->name(), outcome.declared, outcome.reason));
                return;
            }
            if (outcome.context == nullptr) {
                gr::log::warning("device group '{}': member '{}' compute_domain '{}' {} — functional fallback to 'host'; spell it '{}!' to make this a stop", this->name.value, member->name(), outcome.declared, outcome.reason, outcome.declared);
                continue; // keep scanning: a later member may name the same domain as a requirement
            }
            if (_groupContext == nullptr) {
                _groupContext = outcome.context; // at most one device domain across the members is already an invariant
            }
        }
        if (_groupContext != nullptr) {
            for (auto& member : _order) {
                member->setComputeBackend(*_groupContext);
            }
        }

        for (auto& member : _order) {
            if (SchedulerModel* group = member->asSchedulerModel()) { // as a parent scheduler starts a group
                group->start();
                continue;
            }
            if (member->state() == lifecycle::State::RUNNING) { // grouped while its graph ran
                continue;
            }
            if (member->state() != lifecycle::State::INITIALISED) {
                if (auto initialised = member->changeStateTo(lifecycle::State::INITIALISED); !initialised) {
                    failGroup(std::format("device group '{}': member '{}' refused to initialise: {}", this->name.value, member->name(), initialised.error().message));
                    return;
                }
            }
            if (auto running = member->changeStateTo(lifecycle::State::RUNNING); !running) {
                failGroup(std::format("device group '{}': member '{}' refused to start: {}", this->name.value, member->name(), running.error().message));
                return;
            }
        }
    }

    /// messages to every block or naming a member pass on to all members, which take them at the start of the group's next work(); a nested group filters its own
    void processMessages(MsgPortInBuiltin& port, std::span<const Message> messages) {
        gr::Block<DeviceGroup>::processMessages(port, messages);
        auto       forMembers  = messages | std::views::filter([this](const Message& message) {
            const std::string_view service  = message::serviceName(message);
            const auto             mayServe = [service](const std::shared_ptr<BlockModel>& member) { return member->uniqueName() == service || member->name() == service || member->asSchedulerModel() != nullptr; };
            return message::endpoint(message) != block::property::kLifeCycleState && (service.empty() || std::ranges::any_of(_order, mayServe));
        });
        const auto nForMembers = static_cast<std::size_t>(std::ranges::distance(forMembers));
        if (nForMembers == 0UZ || _order.empty()) {
            return;
        }
        auto&               writer   = toMembers.streamWriter();
        const auto          nKept    = std::min(nForMembers, writer.available());
        WriterSpanLike auto reserved = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(nKept);
        std::ranges::copy(forMembers | std::views::take(reserved.size()), reserved.begin());
        if (reserved.size() < nForMembers) [[unlikely]] {
            gr::log::warning("device group '{}': {} of {} messages for its members dropped, their queue is full", this->name.value, nForMembers - reserved.size(), nForMembers);
        }
    }

    /// a member's refusal is the group's: it names the member, because the parent only ever sees the group
    void failGroup(std::string reason) {
        _refusal        = std::move(reason);
        _awaitsNextEdit = _quiescent; // the parent holds the group quiescent only while it edits the body
        for (auto& member : _order) {
            std::ignore = member->changeStateTo(lifecycle::State::ERROR);
        }
    }

    void stopDispatch() {
        // no group drain here: every member drains the shared queue on its own way to STOPPED, and the first one to
        // do so has already waited for every member's work -- a group-level drain would only add a barrier to count
        for (auto& member : _order) {
            if (SchedulerModel* group = member->asSchedulerModel()) {
                group->stop();
                continue;
            }
            std::ignore = member->changeStateTo(lifecycle::State::REQUESTED_STOP);
            std::ignore = member->changeStateTo(lifecycle::State::STOPPED);
        }
    }

    // drops everything derived from the old topology; the next startDispatch() recomputes it
    void removeMembers(std::span<const std::shared_ptr<BlockModel>> blocksToRemove) {
        _order.clear();
        for (const auto& block : blocksToRemove) {
            std::ignore = _graph->removeBlockByName(block->uniqueName());
        }
    }

    // no wait loop: work() only ever runs on the thread that calls it
    void requestWorkQuiescence() { _quiescent = true; }
    void releaseWorkQuiescence() { _quiescent = false; }

    // the group's own backend is not used to run its members: each member carries the one the group resolved for it
    // before it started, and passing anything else would contradict the residency it already committed to
    [[nodiscard]] work::Result work(std::size_t requestedWork, [[maybe_unused]] device::DeviceContext& computeBackend = device::hostBackend()) noexcept {
        if (_quiescent) {
            return {requestedWork, 0UZ, work::Status::OK};
        }
        for (auto& member : _order) {
            member->processScheduledMessages();
        }
        if (_awaitsNextEdit) [[unlikely]] {
            if (!_refusal.empty()) {
                this->emitErrorMessage("start()", std::exchange(_refusal, {}));
            }
            return {requestedWork, 0UZ, work::Status::OK};
        }
        // one cut for the chain: every member commits what is staged before any member runs, so a settings change
        // lands on the same chunk throughout instead of one chunk later at each hop
        for (auto& member : _order) {
            if (member->settings().changed()) {
                member->applyStagedSettings();
            }
        }

        std::size_t performed  = 0UZ;
        bool        unfinished = false;
        for (auto& member : _order) {
            if (member->state() == lifecycle::State::ERROR) [[unlikely]] { // refused at start (failGroup)
                if (!_refusal.empty()) {
                    // sent here, not from start(): a child error before the parent's first traversal stops the parent instead of failing it
                    this->emitErrorMessage("start()", std::exchange(_refusal, {}));
                }
                return {requestedWork, performed, work::Status::ERROR};
            }
            const work::Result result = member->work(requestedWork, member->computeBackend());
            performed += result.performed_work;
            if (result.status == work::Status::ERROR) [[unlikely]] { // the member reports its own reason, as under a scheduler
                return {requestedWork, performed, work::Status::ERROR};
            }
            unfinished = unfinished || result.status != work::Status::DONE;
        }
        // peek, not poll: the members' kernels were enqueued rather than awaited, and taking a barrier here would
        // add one per work() call to a chain whose interior hops already cost none. The boundary transfers drain the
        // queue; this only gives a fault a place to be attributed to the group rather than to whoever polls next.
        if (_groupContext != nullptr) {
            if (auto deviceErr = _groupContext->peekDeviceError()) {
                this->emitErrorMessage("work()", std::format("device group '{}': device fault in a member's kernel: {}", this->name.value, *deviceErr));
                return {requestedWork, performed, work::Status::ERROR};
            }
        }
        return {requestedWork, performed, unfinished ? work::Status::OK : work::Status::DONE};
    }

    /// depth-first from the members taking a group input, then from the rest in member order; an edge back to a member still on the walk is a cycle's last hop
    [[nodiscard]] std::vector<std::shared_ptr<BlockModel>> sweepOrder() const {
        const auto blocks = _graph->blocks();
        const auto edges  = _graph->edges();

        enum class Walk : std::uint8_t { unseen, onWalk, done };
        std::unordered_map<const BlockModel*, Walk> walk;
        std::vector<std::shared_ptr<BlockModel>>    finished;
        const auto                                  visit = [&](this auto&& self, const std::shared_ptr<BlockModel>& member) -> void {
            walk[member.get()] = Walk::onWalk;
            for (const Edge& edge : edges) {
                if (edge.sourceBlock() == member && edge.destinationBlock() && walk[edge.destinationBlock().get()] == Walk::unseen) {
                    self(edge.destinationBlock());
                }
            }
            walk[member.get()] = Walk::done;
            finished.push_back(member);
        };

        const auto boundaries      = boundaryPorts(*_graph); // refused, e.g. a partly wired collection: no member is walked first
        const auto takesGroupInput = [&](const std::shared_ptr<BlockModel>& member) { return boundaries.has_value() && std::ranges::any_of(boundaries->inputs, [&](const BoundaryPort& port) { return port.unique == member->uniqueName(); }); };
        const auto walkFrom        = [&](auto&& roots) {
            for (const auto& member : roots) {
                if (walk[member.get()] == Walk::unseen) {
                    visit(member);
                }
            }
        };
        walkFrom(blocks | std::views::filter(takesGroupInput));
        walkFrom(blocks);
        return {finished.rbegin(), finished.rend()};
    }

    /// an interior cycle is never primed, so it must close on an input that runs without a sample waiting (Loop's `next`)
    [[nodiscard]] std::expected<void, Error> refuseCyclesThatWaitForever() const {
        const auto entersSynchronously = [](const Edge& edge) {
            if (!edge.sourceBlock() || !edge.destinationBlock()) {
                return false;
            }
            const auto entered = edge.destinationBlock()->dynamicInputPort(edge.destinationPortDefinition());
            return entered.has_value() && (*entered)->isSynchronous();
        };
        enum class Walk : std::uint8_t { unseen, onWalk, done };
        std::unordered_map<const BlockModel*, Walk> walk;
        const Edge*                                 closing = nullptr;
        const auto                                  visit   = [&](const auto& self, const BlockModel* member) -> void {
            walk[member] = Walk::onWalk;
            for (const Edge& edge : _graph->edges() | std::views::filter(entersSynchronously)) {
                const BlockModel* next = edge.destinationBlock().get();
                if (closing != nullptr || edge.sourceBlock().get() != member) {
                    continue;
                }
                if (walk[next] == Walk::onWalk) {
                    closing = &edge;
                } else if (walk[next] == Walk::unseen) {
                    self(self, next);
                }
            }
            walk[member] = Walk::done;
        };
        for (const auto& member : _graph->blocks()) {
            if (closing == nullptr && walk[member.get()] == Walk::unseen) {
                visit(visit, member.get());
            }
        }
        if (closing == nullptr) {
            return {};
        }
        BlockModel& waiting = *closing->destinationBlock();
        return std::unexpected(Error(std::format("device group '{}': the cycle back into '{}' closes on its synchronous input '{}', which waits forever for a sample nothing primes; close it on an asynchronous input such as Loop's `next`", this->name.value, waiting.name(), detail::resolvePortName(waiting, PortDirection::INPUT, closing->destinationPortDefinition()))));
    }
};

// SchedulerWrapper without the std::thread: start() primes the members and returns
class DeviceGroupWrapper : public GraphWrapper<DeviceGroup, gr::Graph>, public SchedulerModel {
public:
    explicit DeviceGroupWrapper(gr::property_map props = {}) : GraphWrapper<DeviceGroup, gr::Graph>(std::move(props)) {}

    void            setGraph(gr::Graph&& graph) noexcept final { this->blockRef().setGraph(std::move(graph)); }
    BlockModel*     asBlockModel() noexcept final { return static_cast<BlockModel*>(this); }
    SchedulerModel* asSchedulerModel() noexcept override { return this; }

    // a parent starts and stops a group through these, not through changeStateTo: the group's own state follows, as a scheduler's thread sets its own
    void start() noexcept override {
        DeviceGroup& group = this->blockRef();
        if (group.state() == lifecycle::State::IDLE || group.state() == lifecycle::State::STOPPED) {
            std::ignore = group.changeStateTo(lifecycle::State::INITIALISED);
        }
        group.startDispatch();
        std::ignore = group.changeStateTo(lifecycle::State::RUNNING);
    }
    void stop() noexcept override {
        DeviceGroup& group = this->blockRef();
        group.stopDispatch();
        std::ignore = group.changeStateTo(lifecycle::State::REQUESTED_STOP);
        std::ignore = group.changeStateTo(lifecycle::State::STOPPED);
    }

    // members run on whichever thread calls work(), so quiescence is a flag rather than a wait
    void requestWorkQuiescenceAll() noexcept override { this->blockRef().requestWorkQuiescence(); }
    void releaseWorkQuiescenceAll() noexcept override { this->blockRef().releaseWorkQuiescence(); }

    void blockUntilWorking() noexcept override {}

    // contractually called only within quiescence
    void removeBlocks(std::span<const std::shared_ptr<BlockModel>> blocksToRemove) noexcept final { this->blockRef().removeMembers(blocksToRemove); }
};

} // namespace gr

namespace gr::module {
/// created by name (a graph file's `scheduler: {id: gr::DeviceGroup}`); the read-only settings a save writes are skipped, not refused
template<>
inline std::expected<BlockModel*, Error> createScheduler<DeviceGroup>(const CreateContext&, const property_map& parameters) noexcept {
    auto group = std::make_unique<DeviceGroupWrapper>();
    if (auto loaded = group->settings().loadParametersFromPropertyMap(parameters); !loaded) {
        return std::unexpected(loaded.error());
    }
    return group.release();
}
} // namespace gr::module

namespace gr {

struct DeviceGroupHandle {
    std::shared_ptr<BlockModel> block;
    std::vector<std::string>    inputs; // exported boundary port names, in member order
    std::vector<std::string>    outputs;
};

/// two DEVICE domains cannot share a group: only one can own its residency, the other falls back silently
[[nodiscard]] inline std::expected<void, Error> refuseTwoDeviceDomains(const gr::Graph& members, log::CallSite location) {
    const auto deviceDomainOf = [](const std::shared_ptr<BlockModel>& member) -> std::string {
        const auto setting = member->settings().get("compute_domain");
        if (!setting) {
            return {};
        }
        const std::string_view domain = setting->value_or(std::string_view{});
        // one grammar, one reader: `parse` already maps "", "host" and every thread-pool spelling to the host
        return ComputeDomain::parse(domain).isDevice() ? ComputeRegistry::instance().resolvedDomainName(domain) : std::string{};
    };
    auto declared = members.blocks()                                                       // filter_view is not
                    | std::views::transform(deviceDomainOf)                                // const-iterable, hence
                    | std::views::filter([](const std::string& d) { return !d.empty(); }); // a non-const `declared`

    const std::set<std::string> deviceDomains(declared.begin(), declared.end());
    if (deviceDomains.size() > 1UZ) {
        return std::unexpected(Error(std::format("a group may hold members of at most one device compute_domain, but these members declare {}: build one group per device domain", deviceDomains.size()), location));
    }
    return {};
}

/**
 * Wraps an already-built device group into a domain block, exporting every port no interior edge claims.
 *
 * The returned handle carries the block to add to the parent graph and its boundary port names. Two members that
 * would export the same name are refused with an error naming them.
 */
[[nodiscard]] inline std::expected<DeviceGroupHandle, Error> makeDeviceGroup(gr::Graph&& members, const std::set<std::string>& doNotExport = {}, log::CallSite location = {}) {
    if (auto refusal = refuseTwoDeviceDomains(members, location); !refusal) {
        return std::unexpected(refusal.error());
    }
    auto boundaries = boundaryPorts(members, doNotExport, location);
    if (!boundaries) {
        return std::unexpected(boundaries.error());
    }
    const std::vector<BoundaryPort>& boundaryInputs  = boundaries->inputs;
    const std::vector<BoundaryPort>& boundaryOutputs = boundaries->outputs;

    // the wrapper carries the group's own domain outward. Without it the group block defaults to a host thread pool
    // and an edge between two groups is a host edge, so two device groups cannot chain device-to-device however
    // their members are placed -- the exported port would be the only host hop in an otherwise device chain.
    gr::property_map wrapperSettings;
    if (const std::string groupDomain(members.compute_domain.value); ComputeDomain::parse(groupDomain).isDevice()) {
        wrapperSettings["compute_domain"] = groupDomain;
    }

    DeviceGroupHandle handle;
    handle.block  = std::static_pointer_cast<BlockModel>(std::make_shared<DeviceGroupWrapper>(std::move(wrapperSettings)));
    auto* wrapper = static_cast<DeviceGroupWrapper*>(handle.block.get());
    wrapper->setGraph(std::move(members));

    std::set<std::string> exportedNames;
    const auto            exportAll = [&](const std::vector<BoundaryPort>& toExport, PortDirection direction, std::vector<std::string>& names) -> std::expected<void, Error> {
        for (const auto& boundary : toExport) {
            std::string exported = detail::boundaryName(boundary.name, boundary.port);
            if (!exportedNames.insert(exported).second) {
                return std::unexpected(Error(std::format("two members would export the port '{}': block names must be unique within a domain. A block with no name set takes its type name, so two unnamed members of the same type always collide", exported), location));
            }
            if (auto result = wrapper->exportPort(true, boundary.unique, direction, boundary.port, exported, location); !result) {
                return std::unexpected(result.error());
            }
            names.push_back(std::move(exported));
        }
        return {};
    };

    if (auto result = exportAll(boundaryInputs, PortDirection::INPUT, handle.inputs); !result) {
        return std::unexpected(result.error());
    }
    if (auto result = exportAll(boundaryOutputs, PortDirection::OUTPUT, handle.outputs); !result) {
        return std::unexpected(result.error());
    }

    return handle;
}

} // namespace gr

#endif // GNURADIO_DEVICE_GROUP_HPP
