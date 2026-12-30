#ifndef GNURADIO_SCHEDULER_HPP
#define GNURADIO_SCHEDULER_HPP

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <expected>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <queue>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <vector>

#include <thread>
#include <utility>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/LifeCycle.hpp>
#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Profiler.hpp>
#include <gnuradio-4.0/SchedulerModel.hpp> // nested-scheduler dispatch (detail::asSchedulerModel)
#include <gnuradio-4.0/meta/indirect.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

// plugin files are opened by the hosted, dynamic-module builds only; the scheduler's plugin endpoints answer an error elsewhere
#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
#include <gnuradio-4.0/ModuleSources.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>
#endif

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/threading.h>
#endif

// Under Windows windows.h defines ERROR as 0.  This messes the ERROR function work::status::ERROR.
#ifdef _WIN32
#ifdef ERROR
#undef ERROR
#endif // #ifdef ERROR
#endif // #ifdef _WIN32

/// returns once `sequence` moved off oldValue or after its next notify_all(), such as a scheduler's idle tick every timeout_ms
inline void waitForChangeOrNotify(gr::Sequence& sequence, std::size_t oldValue, [[maybe_unused]] unsigned int delay_ms) {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    if (sequence.value() == oldValue) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms)); // an atomic wait needs a worker thread
    }
#else
    sequence.waitChangedOrNotified(oldValue);
#endif
}

namespace gr::module::plugins {

namespace key {
inline constexpr std::string_view kPlugins     = "plugins"; ///< `ListPlugins` reply: a list of plugin maps
inline constexpr std::string_view kModule      = "module";  ///< request and plugin map: the module id, e.g. gr-spectrum
inline constexpr std::string_view kVersion     = "version";
inline constexpr std::string_view kLicense     = "license";
inline constexpr std::string_view kDescription = "description";
inline constexpr std::string_view kFile        = "file";
inline constexpr std::string_view kBlocks      = "blocks";  ///< plugin map: the block families it registers, if the file could be read
inline constexpr std::string_view kLoaded      = "loaded";  ///< plugin map: true when attached to the registry
inline constexpr std::string_view kEnabled     = "enabled"; ///< `SetPluginEnabled` request: true attaches the plugin, false detaches it
} // namespace key

struct PluginInfo {
    std::string              module{};
    std::string              version{};
    std::string              license{};
    std::string              description{};
    std::string              file{};
    std::vector<std::string> blocks{};
    bool                     loaded = false;
};

[[nodiscard]] inline property_map serializePlugin(const PluginInfo& plugin) {
    Tensor<pmt::Value> blocks(plugin.blocks | std::views::transform([](const std::string& block) { return pmt::Value(block); }));
    return property_map{{std::string(key::kModule), plugin.module}, {std::string(key::kVersion), plugin.version}, {std::string(key::kLicense), plugin.license}, {std::string(key::kDescription), plugin.description}, //
        {std::string(key::kFile), plugin.file}, {std::string(key::kBlocks), blocks}, {std::string(key::kLoaded), plugin.loaded}};
}

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)

namespace detail {

/// the plugin `file` is: its header keys, and from the rest of the metadata frame the licence, description and block families (empty if that cannot be read)
[[nodiscard]] inline PluginInfo loadPluginInfo(const PluginFile& file) {
    PluginInfo plugin{.module = file.moduleId, .version = file.version, .file = file.path.string()};
    const auto metadata = gr::module::readModuleMetadata(file.path); // reads the file, does not load it
    if (!metadata) {
        return plugin;
    }
    const auto document = pmt::yaml::deserialize(*metadata);
    if (!document) {
        return plugin;
    }
    plugin.license                  = document->value_or<std::string>("license", "");
    plugin.description              = document->value_or<std::string>("description", "");
    const Tensor<pmt::Value> blocks = document->value_or<Tensor<pmt::Value>>("blocks", Tensor<pmt::Value>{});
    for (const pmt::Value& block : blocks) {
        std::string family = block.get_if<property_map>().value_or(property_map{}).value_or<std::string>("family", "");
        if (!family.empty() && !std::ranges::contains(plugin.blocks, family)) {
            plugin.blocks.push_back(std::move(family));
        }
    }
    return plugin;
}

} // namespace detail

/// the plugin files of `catalog` that have the host's ABI, one per module id: the highest valid version, of equal versions the earlier directory's; the files are read, not opened
[[nodiscard]] inline std::vector<PluginInfo> scanPluginDirectories(const PluginCatalog& catalog) {
    std::vector<PluginFile> chosen;
    for (PluginFile& file : catalog.scan().files) {
        if (!checkAbiFingerprint(file.moduleId, file.abi) || !module::checkVersion(file.version).has_value()) {
            continue;
        }
        const auto same = std::ranges::find(chosen, file.moduleId, &PluginFile::moduleId);
        if (same == chosen.end()) {
            chosen.push_back(std::move(file));
        } else if (module::compareVersions(file.version, same->version) > 0) {
            *same = std::move(file);
        }
    }
    return chosen | std::views::transform([](const PluginFile& file) { return detail::loadPluginInfo(file); }) | std::ranges::to<std::vector>();
}

/// the plugins attached to `registry` (modules of `ModuleOrigin::file`); of one module id, the visible record
[[nodiscard]] inline std::vector<PluginInfo> loadedPlugins(const BlockRegistry& registry) {
    std::vector<PluginInfo> plugins;
    const auto              snapshot = registry.snapshot();
    for (const ModuleRecord& record : snapshot.modules()) {
        if (record.origin != ModuleOrigin::file || record.descriptor == nullptr) {
            continue;
        }
        const std::string module = record.descriptor->moduleId;
        if (std::ranges::contains(plugins, module, &PluginInfo::module)) {
            continue;
        }
        PluginInfo plugin{.module = module, .version = record.descriptor->version, .license = record.descriptor->spdxLicense, .file = std::string(record.sourceUri), .loaded = true};
        if (!plugin.file.empty()) { // description and blocks only come from the file
            const PluginInfo described = detail::loadPluginInfo(PluginFile{plugin.file, plugin.module, plugin.version, {}});
            plugin.description         = described.description;
            plugin.blocks              = described.blocks;
        }
        plugins.push_back(std::move(plugin));
    }
    return plugins;
}

/// the available and the loaded plugins, one entry per module id, sorted by it: `loaded` says which are attached
[[nodiscard]] inline std::vector<PluginInfo> listPlugins(const BlockRegistry& registry, const PluginCatalog& catalog) {
    std::vector<PluginInfo> plugins = loadedPlugins(registry);
    for (PluginInfo& available : scanPluginDirectories(catalog)) {
        if (!std::ranges::contains(plugins, available.module, &PluginInfo::module)) {
            plugins.push_back(std::move(available));
        }
    }
    std::ranges::sort(plugins, {}, &PluginInfo::module);
    return plugins;
}

/// attaches the available plugin `moduleId` (the file `PluginCatalog::find` chooses); attached already: no-op
[[nodiscard]] inline std::expected<PluginInfo, Error> enablePlugin(BlockRegistry& registry, const PluginCatalog& catalog, std::string_view moduleId) {
    std::vector<PluginInfo> loaded = loadedPlugins(registry);
    if (const auto found = std::ranges::find(loaded, moduleId, &PluginInfo::module); found != loaded.end()) {
        return *found;
    }
    const std::optional<PluginFile> file = catalog.find(moduleId);
    if (!file) {
        return std::unexpected(Error(std::format("no plugin '{}' in the plugin directories", moduleId)));
    }
    if (auto attached = attachFile(registry, file->path); !attached) {
        return std::unexpected(std::move(attached.error()));
    }
    PluginInfo plugin = detail::loadPluginInfo(*file);
    plugin.loaded     = true;
    return plugin;
}

/// detaches the loaded plugin `moduleId`; blocks already created from it keep it alive until they are destroyed. The plugin file stays mapped
[[nodiscard]] inline std::expected<PluginInfo, Error> disablePlugin(BlockRegistry& registry, std::string_view moduleId) {
    const auto snapshot = registry.snapshot();
    for (const ModuleRecord& record : snapshot.modules()) {
        if (record.origin != ModuleOrigin::file || record.descriptor == nullptr || std::string_view(record.descriptor->moduleId) != moduleId) {
            continue;
        }
        PluginInfo plugin{.module = std::string(moduleId), .version = record.descriptor->version, .license = record.descriptor->spdxLicense, .file = std::string(record.sourceUri), .loaded = false};
        if (auto detached = registry.detach(*record.descriptor); !detached) {
            return std::unexpected(std::move(detached.error()));
        }
        return plugin;
    }
    return std::unexpected(Error(std::format("plugin '{}' is not loaded", moduleId)));
}

#endif // defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)

} // namespace gr::module::plugins

namespace gr::scheduler {

namespace detail {
inline thread_local const void* tSchedulerOfThisWorker = nullptr;

/// One default_io task checks every running scheduler, instead of one sleeping task per run holding a thread.
/// A watch ends when its check returns false or on unwatch(), which returns only after a check in flight has ended.
class WatchdogService {
    struct Watch {
        std::uint64_t                         id;
        std::chrono::milliseconds             period;
        std::chrono::steady_clock::time_point due;
        std::function<bool()>                 check;
    };

    std::mutex              _mutex;
    std::condition_variable _changed;
    std::vector<Watch>      _watches;
    std::uint64_t           _nextId{1U};
    std::uint64_t           _checking{0U};
    bool                    _serving{false};

    void serve() {
        std::unique_lock lock(_mutex);
        while (!_watches.empty()) {
            const auto nextDue = std::ranges::min_element(_watches, {}, &Watch::due)->due;
            if (_changed.wait_until(lock, nextDue) == std::cv_status::no_timeout || _watches.empty()) {
                continue;
            }
            const auto next = std::ranges::min_element(_watches, {}, &Watch::due);
            if (next->due > std::chrono::steady_clock::now()) {
                continue;
            }
            const std::uint64_t id    = next->id;
            auto                check = next->check;
            next->due += next->period;
            _checking = id;
            lock.unlock();
            const bool keepWatching = check();
            lock.lock();
            _checking = 0U;
            if (!keepWatching) {
                std::erase_if(_watches, [id](const Watch& watch) { return watch.id == id; });
            }
            _changed.notify_all();
        }
        _serving = false;
    }

public:
    GNURADIO_EXPORT static WatchdogService& instance() {
        static WatchdogService service;
        return service;
    }

    [[nodiscard]] std::uint64_t watch(std::chrono::milliseconds period, std::function<bool()> check) {
        std::lock_guard     lock(_mutex);
        const std::uint64_t id = _nextId++;
        _watches.push_back({.id = id, .period = period, .due = std::chrono::steady_clock::now() + period, .check = std::move(check)});
        if (!_serving) {
            _serving = true;
            gr::thread_pool::Manager::defaultIoPool()->execute([this] { serve(); });
        }
        _changed.notify_all();
        return id;
    }

    void unwatch(std::uint64_t id) {
        std::unique_lock lock(_mutex);
        std::erase_if(_watches, [id](const Watch& watch) { return watch.id == id; });
        _changed.wait(lock, [this, id] { return _checking != id; });
        _changed.notify_all();
    }
};
} // namespace detail
using namespace gr::message;

namespace property {

inline static const char* const kEmplaceBlock  = "EmplaceBlock";
inline static const char* const kRemoveBlock   = "RemoveBlock";
inline static const char* const kReplaceBlock  = "ReplaceBlock";
inline static const char* const kGroupBlocks   = "GroupBlocks";
inline static const char* const kUngroupBlocks = "UngroupBlocks";
inline static const char* const kEmplaceEdge   = "EmplaceEdge";
inline static const char* const kRemoveEdge    = "RemoveEdge";

inline static const char* const kBlockEmplaced   = "BlockEmplaced";
inline static const char* const kBlockRemoved    = "BlockRemoved";
inline static const char* const kBlockReplaced   = "BlockReplaced";
inline static const char* const kBlocksGrouped   = "BlocksGrouped";
inline static const char* const kBlocksUngrouped = "BlocksUngrouped";
inline static const char* const kEdgeEmplaced    = "EdgeEmplaced";
inline static const char* const kEdgeRemoved     = "EdgeRemoved";

inline static const char* const kListPlugins      = "ListPlugins";
inline static const char* const kSetPluginEnabled = "SetPluginEnabled";
inline static const char* const kPluginsListed    = "PluginsListed";
inline static const char* const kPluginEnabledSet = "PluginEnabledSet";

inline static const char* const kGraphGRC           = "GraphGRC";
inline static const char* const kSchedulerInspect   = "SchedulerInspect";
inline static const char* const kSchedulerInspected = "SchedulerInspected";
} // namespace property

enum class ExecutionPolicy {
    singleThreaded,         /// runs the whole graph on the calling thread in one owned loop; no thread pool
    multiThreaded,          /// splits the blocks into job sets dispatched across thread-pool workers
    singleThreadedBlocking, /// single-threaded, but blocks with a time-out when no block made progress (CPU/battery power-saving)
    externalStep,           /// external drive (MCU/freestanding): no owned loop, watchdog, or thread pool; the application calls step() in its superloop
    multiThreadedBlocking   /// multiThreaded, but each worker blocks with a time-out when no block made progress (CPU/battery power-saving)
};

enum class BlockErrorPolicy {
    stopGraph,   /// the whole graph stops and the scheduler ends in ERROR
    isolateBlock /// only the failing block's branch ends, other branches keep running
};

[[nodiscard]] constexpr bool usesThreadPool(ExecutionPolicy policy) noexcept { return policy == ExecutionPolicy::multiThreaded || policy == ExecutionPolicy::multiThreadedBlocking; }
[[nodiscard]] constexpr bool blocksWhenIdle(ExecutionPolicy policy) noexcept { return policy == ExecutionPolicy::singleThreadedBlocking || policy == ExecutionPolicy::multiThreadedBlocking; }

using JobLists = std::vector<std::vector<std::shared_ptr<BlockModel>>>;

template<typename Derived, ExecutionPolicy execution = ExecutionPolicy::singleThreaded, profiling::ProfilerLike TProfiler = profiling::null::Profiler>
struct SchedulerBase : Block<Derived> {
    friend class lifecycle::StateMachine<Derived>;
    using TaskExecutor = gr::thread_pool::TaskExecutor;
    using enum block::Category;

private:
    static consteval void _forbid_reserved_overrides() {
        using Base = SchedulerBase<Derived, execution, TProfiler>;
        // Lifecycle callback functions init/start/stop/pause/resume/reset need to remain reserved to SchedulerBase<Derived, ...>.
        // Do NOT re-implement them in the Derived custom user-defined scheduler.
        static_assert(std::same_as<decltype(&Derived::init), decltype(&Base::init)>, "Derived defines 'init()' (reserved). Use 'customInit()' instead.");
        static_assert(std::same_as<decltype(&Derived::start), decltype(&Base::start)>, "Derived defines 'start()' (reserved). Use 'customStart()' instead.");
        static_assert(std::same_as<decltype(&Derived::stop), decltype(&Base::stop)>, "Derived defines 'stop()' (reserved). Use 'customStop()' instead.");
        static_assert(std::same_as<decltype(&Derived::pause), decltype(&Base::pause)>, "Derived defines 'pause()' (reserved). Use 'customPause()' instead.");
        static_assert(std::same_as<decltype(&Derived::resume), decltype(&Base::resume)>, "Derived defines 'resume()' (reserved). Use 'customResume()' instead.");
        static_assert(std::same_as<decltype(&Derived::reset), decltype(&Base::reset)>, "Derived defines 'reset()' (reserved). Use 'customReset()' instead.");
    }

    struct EditTarget {
        gr::Graph*      graph = nullptr;
        SchedulerModel* group = nullptr; // a DeviceGroup's body: only the group runs its members, so an edit neither adopts nor zombifies them
        std::string     name;            // target_graph in the reply
    };

    EditTarget findEditTarget(const ValueMapView& data) {
        const EditTarget root{std::addressof(*_graph), nullptr, std::string{_graph->unique_name.value()}};
        if (!data.contains(message::key::kTargetGraph)) {
            return root;
        }
        const std::string_view targetGraphName = data.get_if(message::key::kTargetGraph).value_or(std::string_view{});
        if (targetGraphName == std::string_view(_graph->unique_name.value()) || targetGraphName == std::string_view(this->unique_name.value())) {
            return root;
        }
        if (targetGraphName.empty()) {
            return {};
        }
        std::shared_ptr<BlockModel> target;
        graph::forEachBlock<block::Category::TransparentBlockGroup>(*_graph, [&target, targetGraphName](const std::shared_ptr<BlockModel>& block) {
            if (block->uniqueName() == targetGraphName) {
                target = block;
            }
        });
        if (target == nullptr) {
            return {};
        }
        if (target->typeName() == "gr::Graph") {
            auto* subGraph = static_cast<gr::Graph*>(target->raw());
            return {subGraph, nullptr, std::string{subGraph->unique_name.value()}};
        }
        if (target->typeName() == "gr::DeviceGroup") {
            return {target->graph(), target->asSchedulerModel(), std::string{targetGraphName}};
        }
        return {};
    }

protected:
    using ProfileHandle = decltype(std::declval<TProfiler&>().forThisThread());

    meta::indirect<gr::Graph>     _graph{};
    mutable std::mutex            _currentProgressMutex;
    std::shared_ptr<gr::Sequence> _currentProgress = _graph->progressHandle();
    std::size_t                   _runGeneration{0UZ};
    std::size_t                   _nDroppedNotifications{0UZ};
    bool                          _failsOnUnhandledChildError{false};
    std::optional<Error>          _unhandledChildError;
    std::recursive_mutex          _runGenerationMutex; // recursive: a message handled at the end of a run may exchange() the graph
    TProfiler                     _profiler{};
    ProfileHandle                 _profilerHandler{_profiler.forThisThread()};
    std::shared_ptr<TaskExecutor> _pool{gr::thread_pool::Manager::instance().defaultCpuPool()};
    std::shared_ptr<gr::Sequence> _nRunningJobs = std::allocate_shared<gr::Sequence>(std::pmr::polymorphic_allocator<gr::Sequence>(this->_resources.mechanicsResource()));
    mutable std::recursive_mutex  _executionOrderMutex; // only used when modifying and copying the graph->local job list
    std::shared_ptr<JobLists>     _executionOrder = std::allocate_shared<JobLists>(std::pmr::polymorphic_allocator<JobLists>(this->_resources.mechanicsResource()));

    std::uint64_t _watchdogId{0U};
    std::uint64_t _idleTickId{0U};

    struct HandedBackWorker {
        std::size_t                              runnerID;
        std::size_t                              runGeneration;
        std::vector<std::shared_ptr<BlockModel>> blocks;
    };
    std::mutex                    _handedBackMutex;
    std::vector<HandedBackWorker> _handedBack;
    std::size_t                   _nHandedBack{0UZ};
    bool                          _runnerZeroResumes{false};

    std::mutex                               _zombieBlocksMutex;
    std::vector<std::shared_ptr<BlockModel>> _zombieBlocks;
    bool                                     _mayHaveZombies{false}; // written under _zombieBlocksMutex, read through gr::atomic_ref so a worker locks only when there may be zombies

    // blocks moved to another scheduler without stopping the graph; per runner, written only under work quiescence, read only by its runner inside a WorkGuard
    JobLists _movedBlocks;

    // for blocks that were added while scheduler was running. They need to be adopted by a thread
    std::mutex _adoptionBlocksMutex;
    // fixed-sized vector indexed by runnerId. Cheaper than a map.
    std::vector<std::vector<std::shared_ptr<BlockModel>>> _adoptionBlocks;
    std::vector<bool>                                     _exitedRunners;           // indexed by runnerId, written under _adoptionBlocksMutex: an exited worker adopts nothing
    bool                                                  _mayHaveAdoptions{false}; // written under _adoptionBlocksMutex, read through gr::atomic_ref so a worker locks only when there may be blocks to adopt

    MsgPortOutForChildren    _toChildMessagePort;
    MsgPortInFromChildren    _fromChildMessagePort;
    std::vector<gr::Message> _pendingMessagesToChildren;
    std::size_t              _nPendingMessagesToChildren{0UZ};
    bool                     _messagePortsConnected = false;

    const BlockRegistry* _blockRegistry = nullptr; // creates blocks by type name; see attachBlockRegistry()
#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
    module::PluginCatalog _pluginCatalog; // where `ListPlugins` and `SetPluginEnabled` look for plugin files; see setPluginDirectories()
#endif
    void (SchedulerBase::*_answerGraphRequests)(std::span<const gr::Message>) = nullptr; // set with the block-registry handlers, so a scheduler without a registry links none of them

    std::atomic_flag _processingScheduledMessages;
    bool             _heldByParent = false; // written only by the parent that holds _processingScheduledMessages
    bool             _workQuiescenceRequested{false};
    bool             _stateStartPostGraphEdgesReconnected{false};
    std::size_t      _nWorkersInWork{0};

    void rebuildProfiler(const profiling::Options& opt) {
        std::destroy_at(std::addressof(_profiler));
        std::construct_at(std::addressof(_profiler), opt);
        _profilerHandler = _profiler.forThisThread();
    }

    void registerPropertyCallbacks() noexcept {
        _forbid_reserved_overrides();
        using PropertyCallback                         = BlockBase::PropertyCallback;
        auto& callbacks                                = this->propertyCallbacks;
        callbacks[scheduler::property::kRemoveBlock]   = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackRemoveBlock);
        callbacks[scheduler::property::kUngroupBlocks] = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackUngroupBlocks);
        callbacks[scheduler::property::kRemoveEdge]    = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackRemoveEdge);
        callbacks[scheduler::property::kEmplaceEdge]   = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackEmplaceEdge);
#if defined(EMBEDDED)
        // the endpoints registerBlockRegistryCallbacks() serves: until a registry is attached, a request is refused with an error reply, not left unanswered
        const std::array<const char*, 8UZ> blockRegistryEndpoints{scheduler::property::kGroupBlocks, graph::property::kInspectBlock,                        //
            scheduler::property::kEmplaceBlock, scheduler::property::kReplaceBlock, scheduler::property::kGraphGRC, scheduler::property::kSchedulerInspect, //
            scheduler::property::kListPlugins, scheduler::property::kSetPluginEnabled};
        for (const char* endpoint : blockRegistryEndpoints) {
            callbacks[endpoint] = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackWithoutBlockRegistry);
        }
#else
        registerBlockRegistryCallbacks();
#endif
        this->settings().updateActiveParameters();
    }

    void registerBlockRegistryCallbacks() {
        using PropertyCallback                            = BlockBase::PropertyCallback;
        auto& callbacks                                   = this->propertyCallbacks;
        callbacks[scheduler::property::kGroupBlocks]      = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackGroupBlocks);
        callbacks[graph::property::kInspectBlock]         = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackInspectBlock);
        callbacks[scheduler::property::kEmplaceBlock]     = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackEmplaceBlock);
        callbacks[scheduler::property::kReplaceBlock]     = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackReplaceBlock);
        callbacks[scheduler::property::kGraphGRC]         = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackGraphGRC);
        callbacks[scheduler::property::kSchedulerInspect] = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackSchedulerInspect);
        callbacks[scheduler::property::kListPlugins]      = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackListPlugins);
        callbacks[scheduler::property::kSetPluginEnabled] = static_cast<PropertyCallback>(&SchedulerBase::propertyCallbackSetPluginEnabled);
        _answerGraphRequests                              = &SchedulerBase::answerGraphRequests;
    }

    [[nodiscard]] const BlockRegistry& blockRegistry() {
#if defined(EMBEDDED)
        assert(_blockRegistry != nullptr && "the block-registry handlers are registered only by attachBlockRegistry()");
        return *_blockRegistry;
#else
        if (_blockRegistry != nullptr) {
            return *_blockRegistry;
        }
        return globalBlockRegistry();
#endif
    }

    // the inspection and registry requests addressed to a graph this scheduler serves (by its name, or to everyone) are answered here when
    // they are forwarded to the children, on the graph's behalf: the reply leaves through the graph's own message port, as if the graph had answered
    void answerGraphRequests(std::span<const gr::Message> messages) {
        const auto answer = [this](const Graph& graph, const gr::Message& request) -> std::optional<gr::Message> {
            if (const std::string_view endpoint = message::endpoint(request); endpoint == graph::property::kInspectBlock) {
                return graph::inspectBlock(blockRegistry(), graph, request);
            } else if (endpoint == graph::property::kGraphInspect) {
                return graph::inspectGraph(blockRegistry(), graph, request);
            } else if (endpoint == graph::property::kRegistryBlockTypes) {
                return graph::listBlockTypes(blockRegistry(), request);
            } else if (endpoint == graph::property::kRegistrySchedulerTypes) {
                return graph::listSchedulerTypes(blockRegistry(), request);
            }
            return std::nullopt;
        };
        const auto addressedTo = [](const gr::Message& request, std::string_view uniqueName, std::string_view name) {
            const std::string_view serviceName = message::serviceName(request);
            return serviceName.empty() || serviceName == uniqueName || serviceName == name;
        };

        for (const gr::Message& request : messages) {
            if (message::serviceName(request) == this->unique_name || message::serviceName(request) == this->name) {
                continue;
            }
            if (addressedTo(request, _graph->unique_name, _graph->name)) {
                if (auto answered = answer(*_graph, request)) {
                    this->sendReply(std::move(*answered), _graph->unique_name); // the scheduler's own port: a child's port writer belongs to the thread that runs the child
                }
            }
            graph::forEachBlock<TransparentBlockGroup>(
                *_graph,
                [this, &request, &answer, &addressedTo](const std::shared_ptr<BlockModel>& subGraph) {
                    if (subGraph->graph() == nullptr || !addressedTo(request, subGraph->uniqueName(), subGraph->name())) {
                        return;
                    }
                    if (auto answered = answer(*subGraph->graph(), request)) {
                        this->sendReply(std::move(*answered), subGraph->uniqueName());
                    }
                },
                TransparentBlockGroup);
        }
    }

public:
    std::expected<void, Error> changeStateTo(lifecycle::State newState, log::CallSite location = {}) {
        using enum lifecycle::State;
        if (this->state() == ERROR && (newState == REQUESTED_STOP || newState == STOPPED)) {
            return {};
        }
        return Block<Derived>::changeStateTo(newState, location);
    }

    void requestStop() noexcept {
        if (this->state() != lifecycle::State::ERROR) {
            Block<Derived>::requestStop();
        }
    }

    using base_t = Block<Derived>;

    Annotated<gr::Size_t, "timeout", Unit<"ms">, Doc<"sleep timeout to wait if graph has made no progress ">>                                                                                                                                                                  timeout_ms                      = 100U;
    Annotated<gr::Size_t, "watchdog_timeout", Unit<"ms">, Doc<"sleep timeout for watchdog">>                                                                                                                                                                                   watchdog_timeout                = 1000U;
    Annotated<gr::Size_t, "timeout_inactivity_count", Doc<"number of inactive cycles w/o progress before sleep is triggered">>                                                                                                                                                 timeout_inactivity_count        = 5U;
    Annotated<gr::Size_t, "process_stream_to_message_ratio", Doc<"number of stream to msg processing">>                                                                                                                                                                        process_stream_to_message_ratio = 16U;
    Annotated<HouseKeepPolicy, "house_keeping_policy", Doc<"when to run buffer housekeeping: Light = none, Normal = riding the message-handling gate">>                                                                                                                        house_keeping_policy            = HouseKeepPolicy::Normal;
    Annotated<HouseKeepDepth, "house_keeping_depth", Doc<"per-pass reclaim depth: Shallow = clear() only (keeps slot capacity → steady-state tag publish is allocation-free), Deep = clear() + shrink_to_fit() (returns idle-slot memory, but re-allocates on next publish)">> house_keeping_depth             = HouseKeepDepth::Shallow;
    Annotated<std::string, "pool name", Doc<"default pool name">>                                                                                                                                                                                                              poolName                        = std::string(gr::thread_pool::kDefaultCpuPoolId);
    Annotated<std::size_t, "max_work_items", Doc<"number of work items per work scheduling interval (controls latency)">>                                                                                                                                                      max_work_items                  = std::numeric_limits<std::size_t>::max(); // TODO: check whether we can keep this std::size_t or more consistently to gr::Size_t
    Annotated<BlockErrorPolicy, "block_error_policy", Doc<"on a block error, stop the whole graph or only that block's branch">>                                                                                                                                               block_error_policy              = BlockErrorPolicy::stopGraph;
    Annotated<property_map, "sched_settings", Doc<"scheduler implementation specific settings">>                                                                                                                                                                               sched_settings{};

    GR_MAKE_REFLECTABLE(SchedulerBase, timeout_ms, watchdog_timeout, timeout_inactivity_count, process_stream_to_message_ratio, house_keeping_policy, house_keeping_depth, max_work_items, poolName, block_error_policy, sched_settings);

    constexpr static block::Category blockCategory = block::Category::ScheduledBlockGroup;

    [[nodiscard]] static constexpr auto executionPolicy() { return execution; }

    void requestWorkQuiescence() {
        gr::atomic_ref(_workQuiescenceRequested).store_release(true);
        // _nWorkersInWork load may not be reordered before _workQuiescenceRequested store
        std::atomic_thread_fence(std::memory_order_seq_cst);
        while (gr::atomic_ref(_nWorkersInWork).load_acquire() > 0) {
            std::this_thread::yield();
        }
    }

    void releaseWorkQuiescence() {
        gr::atomic_ref(_workQuiescenceRequested).store_release(false);
        wakeParkedWorkers(); // an edit made under quiescence may unblock any block
    }

    /// Invokes blockUntilWorking(), do not call when scheduler is not running or being started
    /// as it may block until a child scheduler's start() has finished modifying the graph
    void requestWorkQuiescenceAll() {
        requestWorkQuiescence();
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [](auto& block) {
            if (block->blockCategory() == block::Category::ScheduledBlockGroup) {
                if (auto* sm = detail::asSchedulerModel(*block)) {
                    sm->blockUntilWorking();
                    sm->requestWorkQuiescenceAll();
                }
            }
        });
    }

    void releaseWorkQuiescenceAll() {
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [](auto& block) {
            if (block->blockCategory() == block::Category::ScheduledBlockGroup) {
                if (auto* sm = detail::asSchedulerModel(*block)) {
                    sm->releaseWorkQuiescenceAll();
                }
            }
        });
        releaseWorkQuiescence();
    }

    /// a parent's edit holds this nested scheduler's message pass as well, since the pass reads the graph the edit changes;
    /// the scheduler's own edits run inside that pass, so the two never overlap
    void requestQuiescenceForParentEdit() {
        while (std::atomic_flag_test_and_set_explicit(&_processingScheduledMessages, std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        _heldByParent = true;
        requestWorkQuiescenceAll();
    }

    void releaseQuiescenceForParentEdit() {
        releaseWorkQuiescenceAll(); // also when not held: a held scheduler may have moved into a group this edit made
        if (std::exchange(_heldByParent, false)) {
            std::atomic_flag_clear_explicit(&_processingScheduledMessages, std::memory_order_release);
            wakeParkedWorkers(); // the messages that waited for the edit
        }
    }

    /// If this scheduler is INITIALISED or RUNNING, this function will block the calling thread until the scheduler's
    /// start() has finished observing _graph and modifying ports. This is useful when spawning another thread to call
    /// start(), because a scheduler's start() observes _graph and modifies ports before it spawns workers, so this can
    /// be used to wait until that is done.
    ///
    /// Do not call this on a scheduler which has been INITIALISED but has not (been started | is planned to be
    /// started by another thread), as this will block indefinitely in that case, waiting for another thread to
    /// issue changeStateTo(RUNNING). Calling this via the SchedulerModel, which manages the starting thread, and
    /// can check if it has been spawned, prevents this issue.
    void blockUntilWorking() {
        using enum lifecycle::State;
        if constexpr (executionPolicy() == ExecutionPolicy::externalStep) {
            return; // you are doing step() so you know when it is working :)
        }
        while (!gr::atomic_ref(_stateStartPostGraphEdgesReconnected).load_acquire()) {
            const auto currentState = this->state();
            if (currentState != INITIALISED && currentState != RUNNING) {
                return;
            }
            std::this_thread::yield();
        }
    }

    template<typename SchedulerType>
    struct WorkQuiescenceGuard {
        SchedulerType*  _scheduler;
        SchedulerModel* _restartedGroup; // a running DeviceGroup whose body is edited: stopped for the edit and restarted alone
        explicit WorkQuiescenceGuard(SchedulerType* s, SchedulerModel* editedGroup = nullptr) : _scheduler(s), _restartedGroup(lifecycle::isActive(s->state()) ? editedGroup : nullptr) {
            _scheduler->requestWorkQuiescenceAll();
            if (_restartedGroup != nullptr) {
                _restartedGroup->stop();
            }
        }
        ~WorkQuiescenceGuard() {
            if (_restartedGroup != nullptr) {
                _restartedGroup->start();
            }
            _scheduler->releaseWorkQuiescenceAll();
        }
        WorkQuiescenceGuard(const WorkQuiescenceGuard&)            = delete;
        WorkQuiescenceGuard& operator=(const WorkQuiescenceGuard&) = delete;
    };

    struct WorkGuard {
        SchedulerBase* _scheduler;
        bool           _needsDecrement         = false;
        bool           _isWorking              = false;
        WorkGuard(const WorkGuard&)            = delete;
        WorkGuard& operator=(const WorkGuard&) = delete;
        explicit WorkGuard(SchedulerBase* s) : _scheduler(s) {
            if (!gr::atomic_ref(_scheduler->_workQuiescenceRequested).load_acquire()) {
                gr::atomic_ref(_scheduler->_nWorkersInWork).fetch_add(1UZ);
                // incrementing _nWorkersInWork may not be reordered after loading _workQuiescenceRequested
                std::atomic_thread_fence(std::memory_order_seq_cst);
                _needsDecrement  = true;
                this->_isWorking = !gr::atomic_ref(_scheduler->_workQuiescenceRequested).load_acquire();
            }
        }
        ~WorkGuard() {
            if (_needsDecrement) {
                gr::atomic_ref(_scheduler->_nWorkersInWork).fetch_sub(1UZ);
            }
        }

        constexpr explicit operator bool() const { return _isWorking; }
    };

    SchedulerBase() : base_t(gr::property_map()) {
        this->progress = _currentProgress; // the scheduler's own transitions bump what its workers wait on; start() then rewrites nothing
        registerPropertyCallbacks();
    }

    SchedulerBase(std::initializer_list<std::pair<std::string_view, Value>> initParameter) noexcept(false) : base_t(initParameter) {
        this->progress = _currentProgress;
        registerPropertyCallbacks();
        std::ignore = this->settings().set(property_map{initParameter});
        std::ignore = this->settings().activateContext();
        std::ignore = this->settings().applyStagedParameters();
    }

    explicit SchedulerBase(property_map initParameters) noexcept(false) : base_t(initParameters) {
        this->progress = _currentProgress;
        registerPropertyCallbacks();
        std::ignore = this->settings().set(initParameters);
        std::ignore = this->settings().activateContext();
        std::ignore = this->settings().applyStagedParameters();
    }

    ~SchedulerBase() {
        if (this->state() == lifecycle::RUNNING) {
            if (auto e = this->changeStateTo(lifecycle::REQUESTED_STOP); !e) {
                gr::log::fatal("Failed to stop execution at destruction of scheduler: {} ({})", e.error().message, e.error().location());
            }
        }
        waitDone();
        reclaimIdleBufferStorage();
        if (this->state() == lifecycle::State::ERROR) {
            stopBlocks();
        }
        setMessageWakeUp(nullptr);

        stopWatchdog();
        releaseMessageRings(*_graph);

        _executionOrder.reset(); // force earlier crashes if this is accessed after destruction (e.g. from thread that was kept running)
    }

    // the registry through which this scheduler creates blocks by type name and answers inspection and registry requests; call it before the
    // scheduler starts, and keep `registry` alive as long as the scheduler. Without one, hosted builds use `globalBlockRegistry()`, and
    // `EMBEDDED` builds refuse those requests with an error reply; a scheduler this one creates (a group, a sub-graph) gets no registry
    void attachBlockRegistry(const BlockRegistry& registry) {
        _blockRegistry = std::addressof(registry);
        registerBlockRegistryCallbacks();
    }

    // the directories whose plugin files `ListPlugins` offers and `SetPluginEnabled` attaches from (e.g. `gr::module::pluginDirectories(...)`); call it before the scheduler starts
    void setPluginDirectories([[maybe_unused]] std::vector<std::string> directories) {
#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
        _pluginCatalog = module::PluginCatalog(std::move(directories));
#endif
    }

    // appends a directory to the search order; nothing in it is loaded, `SetPluginEnabled` attaches a plugin on request
    void addPluginDirectory([[maybe_unused]] std::string directory) {
#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
        _pluginCatalog.addSearchDirectory(std::move(directory));
#endif
    }

    [[nodiscard]] std::expected<meta::indirect<Graph>, Error> exchange(Graph&& newGraph, const profiling::Options& option = {}) { return exchange(meta::indirect<Graph>(std::in_place, std::move(newGraph)), option); }

    [[nodiscard]] std::expected<meta::indirect<Graph>, Error> exchange(meta::indirect<Graph>&& newGraph, const profiling::Options& option = {}) {
        using enum lifecycle::State;
        const auto oldState = this->state();
        if (lifecycle::isActive(oldState)) { // need to stop running scheduler
            if (auto result = this->changeStateTo(REQUESTED_STOP); !result) {
                return std::unexpected(result.error());
            }
            waitDone(); // wait for all jobs to complete

            if (auto result = this->changeStateTo(STOPPED); !result) {
                return std::unexpected(result.error());
            }
        }

        if (this->state() == ERROR || this->state() == STOPPED) {
            reset(); // reset internal states
        }

        // Watchdogs may read from _graph, potentially during the exchange() below
        stopWatchdog();

        auto oldGraph = std::exchange(_graph, std::move(newGraph));
        releaseMessageRings(*oldGraph);
        {
            std::lock_guard progressLock(_currentProgressMutex);
            _currentProgress = _graph->progressHandle();
            this->progress   = _currentProgress;
        }

        if ((option != profiling::Options{})) { // need to update profiler
            rebuildProfiler(option);
        }

        if (_pool->name() != std::string_view(poolName.value)) { // sync pool with (possibly updated) poolName setting
            const std::string_view requested{poolName.value};
            if (auto r = gr::thread_pool::Manager::instance().get(requested); r) {
                _pool = *r;
            } else {
                this->emitErrorMessage("exchange(poolName)", std::format("unknown thread pool '{}': {}; keeping existing pool '{}'", requested, r.error().message, _pool->name()));
            }
        }

        // restore the original lifecycle state
        if (lifecycle::isActive(oldState)) {
            if (auto result = this->changeStateTo(INITIALISED); !result) { // Need to go to INITIALISED first
                return std::unexpected(result.error());
            }
            if constexpr (executionPolicy() == ExecutionPolicy::singleThreaded || executionPolicy() == ExecutionPolicy::singleThreadedBlocking) {
                return std::unexpected(Error("exchange() cannot restore RUNNING under a single-threaded policy: start() drives the work loop on the calling thread, so the graph is swapped and left INITIALISED for its owner to run again"));
            }
            if (auto result = this->changeStateTo(RUNNING); !result) {
                return std::unexpected(result.error());
            }

            if (oldState == REQUESTED_PAUSE) {
                if (auto result = this->changeStateTo(REQUESTED_PAUSE); !result) {
                    return std::unexpected(result.error());
                }
            } else if (oldState == PAUSED) {
                if (auto result = this->changeStateTo(REQUESTED_PAUSE); !result) {
                    return std::unexpected(result.error());
                }
                if (auto result = this->changeStateTo(PAUSED); !result) {
                    return std::unexpected(result.error());
                }
            }
        }
        return oldGraph;
    }

    [[nodiscard]] const gr::Graph& graph() const noexcept { return *_graph; }
    [[nodiscard]] gr::Graph&       graph() noexcept { return *_graph; }

    [[nodiscard]] const TProfiler& profiler() const noexcept { return _profiler; }

    [[nodiscard]] bool isProcessing() const { return _nRunningJobs->value() > 0UZ; }

    [[nodiscard]] std::shared_ptr<gr::Sequence> progressHandle() const {
        std::lock_guard progressLock(_currentProgressMutex);
        return _currentProgress;
    }

    void shareProgress(const std::shared_ptr<gr::Sequence>& schedulerProgress) {
        std::lock_guard progressLock(_currentProgressMutex);
        _graph->shareProgress(schedulerProgress);
        if (this->progress != schedulerProgress) {
            this->progress = schedulerProgress;
        }
        _currentProgress = schedulerProgress;
    }

    std::expected<void, Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& newSettings) noexcept {
        if (!newSettings.contains("poolName")) {
            return {};
        }
        const std::string_view requested{poolName.value};
        if (!_pool || _pool->name() == requested) {
            return {};
        }
        auto r = gr::thread_pool::Manager::instance().get(requested);
        if (!r) {
            return std::unexpected(Error(std::format("unknown thread pool '{}': {}", requested, r.error().message)));
        }
        _pool = *r;
        return {};
    }

    void stateChanged(lifecycle::State newState) { this->notifyListeners(block::property::kLifeCycleState, {{message::key::kState, std::string(gr::meta::enumName(newState).value_or(""))}}); }

    void wakeParkedWorkers() {
        const std::shared_ptr<gr::Sequence> progress = _graph->progressHandle();
        progress->incrementAndGet();
        progress->notify_all();
    }

    // never blocks: the child that would drain a full port may be waiting for this very runner to resume it
    void forwardPendingMessagesToChildren() {
        auto&             writer   = _toChildMessagePort.streamWriter();
        const std::size_t nForward = std::min(_pendingMessagesToChildren.size(), writer.available());
        std::size_t       nWritten = 0UZ;
        if (nForward != 0UZ) {
            WriterSpanLike auto msgSpan = writer.template tryReserve<SpanReleasePolicy::ProcessAll>(nForward);
            nWritten                    = msgSpan.size();
            if (_answerGraphRequests != nullptr) {
                (this->*_answerGraphRequests)(std::span<const gr::Message>(_pendingMessagesToChildren).first(nWritten));
            }
            std::ranges::move(_pendingMessagesToChildren | std::views::take(nWritten), msgSpan.begin());
        } // published here
        if (nWritten != 0UZ) {
            _pendingMessagesToChildren.erase(_pendingMessagesToChildren.begin(), _pendingMessagesToChildren.begin() + static_cast<std::ptrdiff_t>(nWritten));
            wakeParkedWorkers(); // a child that idled meanwhile serves its message pass before it parks or hands back
        }
        gr::atomic_ref(_nPendingMessagesToChildren).store_release(_pendingMessagesToChildren.size());
    }

    void setMessageWakeUp(std::shared_ptr<gr::Sequence> target) {
        this->msgIn.buffer().streamBuffer.setPublishNotifier(target);
        _fromChildMessagePort.buffer().streamBuffer.setPublishNotifier(std::move(target));
    }

    [[nodiscard]] std::span<std::shared_ptr<BlockModel>>       blocks() noexcept { return _graph->blocks(); }
    [[nodiscard]] std::span<const std::shared_ptr<BlockModel>> blocks() const noexcept { return _graph->blocks(); }
    [[nodiscard]] std::span<Edge>                              edges() noexcept { return _graph->edges(); }
    [[nodiscard]] std::span<const Edge>                        edges() const noexcept { return _graph->edges(); }

    /// the message rings are created by this scheduler's module, so the children leave them before the scheduler lets go of the graph
    static void releaseMessageRings(Graph& graph) {
        std::ignore = graph.msgIn.disconnect();
        std::ignore = graph.msgOut.disconnect();
        graph::forEachBlock<TransparentBlockGroup>(graph, [](auto& block) {
            std::ignore = block->msgIn->disconnect();
            std::ignore = block->msgOut->disconnect();
        });
    }

    void connectBlockMessagePorts() {
        const auto available = _graph->msgIn.streamReader().available();
        if (available != 0UZ) {
            ReaderSpanLike auto msgInSpan = _graph->msgIn.streamReader().get<SpanReleasePolicy::ProcessAll>(available);
            _pendingMessagesToChildren.insert(_pendingMessagesToChildren.end(), msgInSpan.begin(), msgInSpan.end());
        }

        _fromChildMessagePort.materialiseDefaultBuffer(_graph->resources().dataResource(), _graph->resources().tagResource());
        auto toSchedulerBuffer = _fromChildMessagePort.buffer();
        if (const auto connected = _toChildMessagePort.connect(_graph->msgIn); !connected) {
            this->emitErrorMessage("connectBlockMessagePorts()", std::format("Failed to connect scheduler input message port to graph msgIn: {}", connected.error().message));
        }
        _graph->msgOut.setBuffer(toSchedulerBuffer.streamBuffer, toSchedulerBuffer.tagBuffer);

        graph::forEachBlock<TransparentBlockGroup>(*_graph, [this, &toSchedulerBuffer](auto& block) {
            std::ignore = block->msgIn->disconnect();
            if (const auto connected = _toChildMessagePort.connect(*block->msgIn); !connected) {
                this->emitErrorMessage("connectBlockMessagePorts()", std::format("Failed to connect scheduler input message port to child '{}': {}", block->uniqueName(), connected.error().message));
            }

            block->msgOut->setBuffer(toSchedulerBuffer.streamBuffer, toSchedulerBuffer.tagBuffer);
        });

        // Forward any messages to children that were received before the scheduler was initialised
        _messagePortsConnected = true;

        forwardPendingMessagesToChildren();
    }

    void processMessages(gr::MsgPortInBuiltin& port, std::span<const gr::Message> messages) {
        base_t::processMessages(port, messages); // filters messages and calls own property handler

        for (const gr::Message& msg : messages) {
            const std::string_view serviceName         = message::serviceName(msg);
            const bool             isWildcardLifecycle = serviceName.empty() && message::endpoint(msg) == block::property::kLifeCycleState;
            if (serviceName != this->unique_name && serviceName != this->name && !isWildcardLifecycle) {
                _pendingMessagesToChildren.push_back(msg);
            }
        }
        if (_messagePortsConnected) { // if not yet connected, they are forwarded when connecting
            forwardPendingMessagesToChildren();
        }
    }

    void processScheduledMessages() {
        if (std::atomic_flag_test_and_set_explicit(&_processingScheduledMessages, std::memory_order_acquire)) {
            return;
        }

        on_scope_exit _ = [&] { std::atomic_flag_clear_explicit(&_processingScheduledMessages, std::memory_order_release); };

        if (_messagePortsConnected) {
            forwardPendingMessagesToChildren(); // the backlog goes first, so the children see the messages in arrival order
        }
        base_t::processScheduledMessages(); // filters messages and calls own property handler

        // Process messages in the graph
        _graph->processScheduledMessages();
        if (_nRunningJobs->value() == 0UZ) {
            graph::forEachBlock<TransparentBlockGroup>(*_graph, [](auto& block) { block->processScheduledMessages(); });
        }

        ReaderSpanLike auto messagesFromChildren = _fromChildMessagePort.streamReader().get();
        if (messagesFromChildren.size() == 0) {
            return;
        }

        if (this->msgOut.buffer().streamBuffer.n_readers() == 0) {
            for (const auto& msg : messagesFromChildren) {
                const std::expected<ValueMapView, Error> payload = message::data(msg);
                if (payload.has_value()) {
                    continue;
                }
                if (!gr::atomic_ref(_failsOnUnhandledChildError).load_acquire()) {
                    const ValueMapView     errorFields    = msg.get_if<ValueMapView>(std::string_view(message::key::kError)).value_or(ValueMapView{});
                    const std::string_view senderLocation = errorFields.get_if<std::string_view>(message::kErrorLocation).value_or(std::string_view{});
                    gr::log::error("scheduler {}: unhandled child error {}: {}: {}", this->name, payload.error().timeText(), senderLocation, payload.error().message);
                } else if (!_unhandledChildError) {
                    _unhandledChildError = payload.error();
                    if (lifecycle::isActive(this->state()) && block_error_policy.value == BlockErrorPolicy::stopGraph) {
                        this->emitErrorMessageIfAny("processScheduledMessages() -> unhandled child error", this->changeStateTo(lifecycle::State::REQUESTED_STOP));
                    }
                }
            }
            std::ignore = messagesFromChildren.consume(messagesFromChildren.size());
            return;
        }

        auto&       toClients  = this->msgOut.streamWriter();
        std::size_t nForwarded = 0UZ;
        if (const std::size_t nFit = std::min(messagesFromChildren.size(), toClients.available()); nFit > 0UZ) {
            WriterSpanLike auto msgSpan = toClients.template tryReserve<SpanReleasePolicy::ProcessAll>(nFit);
            if (!msgSpan.empty()) {
                std::ranges::copy_n(messagesFromChildren.begin(), static_cast<std::ptrdiff_t>(nFit), msgSpan.begin());
                msgSpan.publish(nFit);
                nForwarded = nFit;
            }
        }
        std::size_t nConsumed = nForwarded;
        while (nConsumed < messagesFromChildren.size() && message::cmd(messagesFromChildren[nConsumed]) == message::Command::Notify) {
            ++nConsumed; // a notification is latest-state: a client that stopped reading loses it rather than stalling the run
        }
        if (nConsumed > nForwarded && _nDroppedNotifications == 0UZ) {
            gr::log::warning("scheduler {}: message output is full, dropping notifications", this->name);
        }
        _nDroppedNotifications += nConsumed - nForwarded;
        if (!messagesFromChildren.consume(nConsumed)) {
            this->emitErrorMessage("process child return messages", "Failed to consume messages from child message port");
        }
    }

    std::expected<void, Error> runAndWait() {
        using enum lifecycle::State;
        [[maybe_unused]] const auto pe = this->_profilerHandler->startCompleteEvent("scheduler_base.runAndWait");
        _unhandledChildError.reset();
        gr::atomic_ref(_failsOnUnhandledChildError).store_release(true);
        on_scope_exit failsOnlyWhileRunAndWait = [this] { gr::atomic_ref(_failsOnUnhandledChildError).store_release(false); };
        processScheduledMessages(); // make sure initial subscriptions are processed
        if (this->state() == STOPPED || this->state() == ERROR) {
            if (auto e = this->changeStateTo(INITIALISED); !e) {
                this->emitErrorMessage("runAndWait() -> LifecycleState", e.error());
                return std::unexpected(e.error());
            }
        }
        if (this->state() == IDLE) {
            if (auto e = this->changeStateTo(INITIALISED); !e) {
                this->emitErrorMessage("runAndWait() -> LifecycleState", e.error());
                return std::unexpected(e.error());
            }
        }
        const std::size_t thisRun = gr::atomic_ref(_runGeneration).load_acquire();
        if (auto e = this->changeStateTo(RUNNING); !e) {
            this->emitErrorMessage("runAndWait() -> LifecycleState", e.error());
            return std::unexpected(e.error());
        }

        // N.B. the transition to lifecycle::State::RUNNING will for the ExecutionPolicy:
        // * singleThreaded[Blocking] naturally block in the calling thread
        // * multiThreaded[Blocking] spawn two worker and block on 'waitDone()'
        waitDone();
        std::lock_guard runLock(_runGenerationMutex); // a restart's reset() waits until this run has wound down
        if (gr::atomic_ref(_runGeneration).load_acquire() != thisRun) {
            return {};
        }
        reclaimIdleBufferStorage();
        processScheduledMessages();
        if (this->state() == ERROR) {
            stopBlocks();
        }

        if (this->state() == RUNNING) {
            if (auto e = this->changeStateTo(REQUESTED_STOP); !e) {
                this->emitErrorMessage("runAndWait() -> LifecycleState", e.error());
                return std::unexpected(e.error());
            }
        }
        if (this->state() == REQUESTED_STOP) {
            if (auto e = this->changeStateTo(STOPPED); !e) {
                this->emitErrorMessage("runAndWait() -> LifecycleState", e.error());
            }
        }
        processScheduledMessages();
        if (_unhandledChildError) {
            return std::unexpected(*std::exchange(_unhandledChildError, std::nullopt));
        }
        if (this->state() == ERROR) {
            return std::unexpected(Error(std::format("{} ended in ERROR", this->unique_name)));
        }
        return {};
    }

    bool waitDone(std::chrono::milliseconds timeout = std::chrono::milliseconds::max(), std::chrono::milliseconds pollPeriod = std::chrono::milliseconds(1)) {
        [[maybe_unused]] const auto pe           = _profilerHandler->startCompleteEvent("scheduler_base.waitDone");
        const std::size_t           nOwnJobs     = detail::tSchedulerOfThisWorker == this ? 1UZ : 0UZ;
        const bool                  waitsForever = timeout == std::chrono::milliseconds::max();
        const auto                  deadline     = waitsForever ? std::chrono::steady_clock::time_point::max() : std::chrono::steady_clock::now() + timeout;
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
        const bool mayBlock = waitsForever && !emscripten_is_main_browser_thread();
#elif defined(__EMSCRIPTEN__)
        const bool mayBlock = false;
#else
        const bool mayBlock = waitsForever;
#endif
        for (std::size_t nJobs = _nRunningJobs->value(); nJobs > nOwnJobs; nJobs = _nRunningJobs->value()) {
            if (mayBlock) {
                _nRunningJobs->wait(nJobs);
                continue;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::min<std::chrono::steady_clock::duration>(pollPeriod, deadline - now));
        }
        return true;
    }

    /// Returns a deep copy of jobs to avoid data races on the std::vectors that make up the JobLists.
    /// It is unsafe to access any fields of the blocks which work() may be mutating, if the
    /// scheduler is running.
    [[nodiscard]] std::shared_ptr<JobLists> jobs() const noexcept {
        std::unique_lock guard(_executionOrderMutex);
        if (!_executionOrder) {
            return {};
        }
        return std::make_shared<JobLists>(std::as_const(*_executionOrder));
    }

    // external-drive superloop entry; precondition: start() has primed the graph to RUNNING.
    [[nodiscard]] work::Result step()
    requires(executionPolicy() == ExecutionPolicy::externalStep)
    {
        processScheduledMessages();
        auto& jobList = (*_executionOrder)[0];
        cleanupZombieBlocks(jobList);
        adoptBlocks(0UZ, jobList);
        return traverseBlockListOnce(jobList);
    }

    /*
     * Removes blocks which may currently be owned by this scheduler. While the
     * block may not be destroyed immediately, it is guaranteed to never be
     * dereferenced again by this scheduler after this function returns.
     *
     * This only makes sense to call while worker threads are not working, so
     * one or both of the scheduler being stopped or work quiescence requested.
     */
    void removeBlocks(std::span<const std::shared_ptr<BlockModel>> blocksToRemoveSpan) {
        if (lifecycle::isActive(this->state())) {
            removeBlocksWhileRunning(blocksToRemoveSpan);
        } else {
            // to avoid UB in the case of a customInit() that reads from
            // residual state in these, and to prevent lengthening the
            // lifetimes of the blocks behind the shared ptrs in unexpected
            // ways, just clear these immediately.
            std::scoped_lock guard(_adoptionBlocksMutex, _executionOrderMutex);
            _adoptionBlocks.clear();
            _exitedRunners.clear();
            if (_executionOrder) {
                _executionOrder->clear();
            }
        }
    }

protected:
    void disconnectAllEdges() {
        _graph->disconnectAllEdges();
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [](auto& block) {
            if (block->blockCategory() == TransparentBlockGroup) {
                auto* graph = static_cast<GraphWrapper<gr::Graph>*>(block.get());
                graph->blockRef().disconnectAllEdges();
            }
        });
    }

    void primeFeedbackLoop(const graph::FeedbackLoop& loop) {
        std::expected<std::size_t, Error> primed = gr::graph::calculateLoopPrimingSize(loop).and_then([&loop](std::size_t nPrimeSamples) { return gr::graph::primeLoop(loop, nPrimeSamples); });
        if (!primed) {
            this->emitErrorMessage("primeFeedbackLoop()", std::format("failed to prime feedback loop: {}\nloop: {}", primed.error(), loop.edges));
        }
    }

    bool connectPendingEdges() {
        auto primeFeedbackPorts = [&](const gr::Graph& graph) {
            for (const graph::FeedbackLoop& loop : gr::graph::detectFeedbackLoops(graph)) {
                if (std::ranges::any_of(loop.edges, [](const Edge& edge) { return edge.sourceBlock()->state() == lifecycle::State::RUNNING; })) {
                    continue; // primed when it started; a graph edited while running connects again what already runs
                }
                primeFeedbackLoop(loop);
            }
        };

        bool result = _graph->connectPendingEdges();
        primeFeedbackPorts(gr::graph::flatten(*_graph)); // need to flatten graph due to potential loops from within the subgraph to blocks in the parents.
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [&result, &primeFeedbackPorts](auto& block) {
            if (block->blockCategory() == TransparentBlockGroup) {
                auto* graph = static_cast<GraphWrapper<gr::Graph>*>(block.get());
                result      = result && graph->blockRef().connectPendingEdges();
                primeFeedbackPorts(gr::graph::flatten(graph->blockRef()));
            }
        });
        return result;
    }

    work::Result traverseBlockListOnce(const std::vector<std::shared_ptr<BlockModel>>& blocks) const {
        const std::size_t requestedWorkAllBlocks = max_work_items;
        std::size_t       performedWorkAllBlocks = 0UZ;
        bool              unfinishedBlocksExist  = false; // i.e. at least one block returned OK, INSUFFICIENT_INPUT_ITEMS, or INSUFFICIENT_OUTPU_ITEMS
        for (auto& currentBlock : blocks) {
            const auto [requested_work, performed_work, status] = currentBlock->work(requestedWorkAllBlocks, currentBlock->computeBackend());
            performedWorkAllBlocks += performed_work;

            if (status == work::Status::ERROR && block_error_policy.value == BlockErrorPolicy::isolateBlock && currentBlock->state() == lifecycle::State::RUNNING) {
                currentBlock->isolateAfterError();
                unfinishedBlocksExist = true;
            } else if (status == work::Status::ERROR) {
                return {requested_work, performedWorkAllBlocks, work::Status::ERROR};
            } else if (status != work::Status::DONE) {
                unfinishedBlocksExist = true;
            }
        }
#ifdef __EMSCRIPTEN__
        std::this_thread::sleep_for(std::chrono::microseconds(10u)); // workaround for incomplete std::atomic implementation (at least it seems for nodejs)
#endif
        return {max_work_items, performedWorkAllBlocks, unfinishedBlocksExist ? work::Status::OK : work::Status::DONE};
    }

    // threads currently free in the pool (at least one), used to bound the parallel job-lists so none
    // is left permanently queued when a pool thread is busy elsewhere (issue #813)
    [[nodiscard]] std::size_t availableThreadCount() const {
        const std::size_t poolMaxThreads = static_cast<std::size_t>(_pool->maxThreads());
        const std::size_t busyThreads    = _pool->numTasksRunning();
        return poolMaxThreads > busyThreads ? poolMaxThreads - busyThreads : 1UZ;
    }

    void init() {
        [[maybe_unused]] const auto pe = _profilerHandler->startCompleteEvent("scheduler_base.init");
        base_t::processScheduledMessages(); // make sure initial subscriptions are processed
        connectBlockMessagePorts();

        if constexpr (requires(Derived& d) { d.customInit(); }) {
            static_cast<Derived*>(this)->customInit();
        }
    }

    // one Aggressive pass returning buffer storage to the allocator, once waitDone() saw no work() left; buffers and their
    // pools are single-owner, so the pass holds _runGenerationMutex: two threads never drain one graph at once
    void reclaimIdleBufferStorage() {
        if (house_keeping_policy.value == HouseKeepPolicy::Light) { // Light: the buffers' own writer-pressure path only
            return;
        }
        std::lock_guard runLock(_runGenerationMutex);
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [](auto& block) { block->houseKeeping(HouseKeepPolicy::Aggressive, HouseKeepDepth::Deep); });
    }

    void reset() {
        {
            std::lock_guard runLock(_runGenerationMutex);
            gr::atomic_ref(_runGeneration).fetch_add(1UZ);
        }
        waitDone(); // the stopped run's workers may still be unwinding
        reclaimIdleBufferStorage();
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [this](auto& block) { this->emitErrorMessageIfAny("reset() -> LifecycleState", block->changeStateTo(lifecycle::INITIALISED)); });
        disconnectAllEdges();

        if constexpr (requires(Derived& d) { d.customReset(); }) {
            static_cast<Derived*>(this)->customReset();
        }
    }

    /// Which context answers a block's compute domain, and whether a domain that nothing serves may fall back to the
    /// host, is decided here once for the run rather than by each block: the registry is asked one time per block,
    /// and `work()` is then handed the answer. A domain spelled with a trailing '!' is required, so failing to serve
    /// it stops the block instead of quietly running it on the host.
    void resolveComputeBackend(BlockModel& block, std::string_view endpoint) {
        const auto             setting = block.settings().get("compute_domain");
        const std::string_view domain  = setting ? setting->value_or(std::string_view{}) : std::string_view{};
        if (!ComputeDomain::parse(domain).isDevice()) {
            block.setComputeBackend(device::hostBackend());
            return;
        }
        const device::DomainOutcome outcome = device::resolveDeclaredDomain(domain);
        if (outcome.context != nullptr) {
            block.setComputeBackend(*outcome.context);
            return;
        }
        if (outcome.refused) {
            this->emitErrorMessage(endpoint, std::format("block '{}': compute_domain '{}' is required and {}", block.name(), outcome.declared, outcome.reason));
        } else {
            gr::log::warning("block '{}': compute_domain '{}' {} — functional fallback to 'host'; spell it '{}!' to make this a stop", block.name(), outcome.declared, outcome.reason, outcome.declared);
        }
        block.setComputeBackend(device::hostBackend()); // the block refuses at its RUNNING transition if '!' was spelled
    }

    void resolveComputeBackends() {
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [this](auto& block) { resolveComputeBackend(*block, "start()"); });
    }

    void reportUnconnectedMandatoryPorts() {
        graph::forEachBlock<TransparentBlockGroup>(
            *_graph,
            [this](auto& block) {
                for (const graph::MandatoryPort& port : graph::mandatoryStreamPorts(*block)) {
                    if (!port.connected) {
                        const std::string_view direction = port.direction == gr::PortDirection::INPUT ? "input" : "output";
                        this->emitMessage("start()", property_map{{message::key::kWarning, std::format("block '{}': mandatory {} port '{}' is not connected", block->uniqueName(), direction, port.name)}});
                    }
                }
            },
            NormalBlock);
    }

    std::expected<void, Error> start() {
        using enum gr::lifecycle::State;

        gr::atomic_ref(_stateStartPostGraphEdgesReconnected).store_release(false);

        disconnectAllEdges();
        resolveComputeBackends();
        shareProgress(_graph->progressHandle()); // a block inside a sub-graph, region or nested scheduler must wake the workers that wait on this one
        if (!connectPendingEdges()) {            // a block waiting on an edge that never connects would keep the graph running forever
            gr::atomic_ref(_stateStartPostGraphEdgesReconnected).store_release(true);
            const gr::Graph flatGraph   = gr::graph::flatten(*_graph);
            const auto      isConnected = [](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected; };
            return std::unexpected(Error(std::format("failed to connect blocks in graph, these edges cannot connect: {}", flatGraph.edges() | std::views::filter(std::not_fn(isConnected)) | std::ranges::to<std::vector>())));
        }
        reportUnconnectedMandatoryPorts();
        if (this->state() == IDLE) {
            if (auto result = this->changeStateTo(INITIALISED); !result) { // Need to go to INITIALISED first
                this->emitErrorMessage("start()", result.error());
            }
        }

        std::unique_lock lock(_executionOrderMutex);

        // initialize _movedBlocks so that it can be safely indexed by runner
        // ID from different threads while the scheduler is running
        _movedBlocks.resize(_executionOrder->size());

        graph::forEachBlock<TransparentBlockGroup>(*_graph, [this](auto& block) { //
            if (block->blockCategory() == ScheduledBlockGroup) {
                // We don't simply move to RUNNING, as schedulers block. This code path
                // uses a separate thread.
                auto* schedulerModel = detail::asSchedulerModel(*block);
                if (schedulerModel) {
                    schedulerModel->start();
                } else {
                    this->emitErrorMessage("start()", std::format("ScheduledBlockGroup is not a SchedulerModel {}", block->uniqueName()));
                }
            } else if (std::expected<void, Error> started = block->changeStateTo(lifecycle::RUNNING); !started) {
                this->emitErrorMessage("LifecycleState -> RUNNING", started.error());
                if (block->state() == lifecycle::State::ERROR && gr::atomic_ref(_failsOnUnhandledChildError).load_acquire() && !_unhandledChildError) {
                    _unhandledChildError = started.error();
                }
            }
        });

        // we are done modifying the graph. if a parent scheduler created us it is now free to modify our graph (within work quiescence)
        gr::atomic_ref(_stateStartPostGraphEdgesReconnected).store_release(true);

        if constexpr (executionPolicy() == ExecutionPolicy::externalStep) { // no watchdog/pool; the application drives step()
            if constexpr (requires(Derived& d) { d.customStart(); }) {
                static_cast<Derived*>(this)->customStart();
            }
            return {};
        }

        assert(!_executionOrder->empty());
        if constexpr (executionPolicy() == ExecutionPolicy::singleThreaded || executionPolicy() == ExecutionPolicy::singleThreadedBlocking) {
            // in multithreaded mode, poolWorkers operate while _executionOrderMutex is not held. let's do that same behavior here
            // because propertyCallbackUngroupBlocks() relies on being able to modify the _executionOrder of another running scheduler
            lock.unlock();
            on_scope_exit exit = [&lock] { lock.lock(); };

            _nRunningJobs->incrementAndGet();
            startWatchdog(); // after the count: a watch that sees no running job ends itself
            static_cast<Derived*>(this)->poolWorker(0UZ, _executionOrder, gr::atomic_ref(_runGeneration).load_acquire());
        } else { // run on processing thread pool
            [[maybe_unused]] const auto pe            = _profilerHandler->startCompleteEvent("scheduler_base.runOnPool");
            auto                        jobListsCopy  = _executionOrder;
            const std::size_t           runGeneration = gr::atomic_ref(_runGeneration).load_acquire();
            {
                std::lock_guard handedBackLock(_handedBackMutex);
                _handedBack.clear();
                gr::atomic_ref(_nHandedBack).store_release(0UZ);
            }
            gr::atomic_ref(_runnerZeroResumes).store_release(true);
            std::ignore = _nRunningJobs->addAndGet(_executionOrder->size()); // counted at submission, while still queued
            _nRunningJobs->notify_all();
            startWatchdog();
            for (std::size_t runnerID = 0UZ; runnerID < _executionOrder->size(); runnerID++) {
                _pool->execute([this, runnerID, jobListsCopy, runGeneration]() { static_cast<Derived*>(this)->poolWorker(runnerID, jobListsCopy, runGeneration); });
            }
        }
        if constexpr (requires(Derived& d) { d.customStart(); }) {
            static_cast<Derived*>(this)->customStart();
        }
        return {};
    }

    void poolWorker(const std::size_t runnerID, std::shared_ptr<std::vector<std::vector<std::shared_ptr<BlockModel>>>> jobList, const std::size_t runGeneration, std::vector<std::shared_ptr<BlockModel>> resumedBlocks = {}) {
        using enum lifecycle::State;
        std::shared_ptr<gr::Sequence> progress           = _graph->progressHandle(); // life-time guaranteed
        std::shared_ptr<gr::Sequence> nRunningJobs       = _nRunningJobs;
        bool                          handedBack         = false;
        const auto                    sleepUntilAdoption = [this] {
            constexpr gr::Size_t kMaxIdleSleepMs = 10U; // a sleeping worker sees no stop, resume, adoption, hand-back or last worker's exit
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(timeout_ms.value, kMaxIdleSleepMs)));
        };
        const auto sleepWhileIdle = [&] {
            if constexpr (!blocksWhenIdle(executionPolicy())) { // a blocking policy parks on the progress counter below instead
                sleepUntilAdoption();
            }
        };

        const void* const outerScheduler     = std::exchange(detail::tSchedulerOfThisWorker, this);
        on_scope_exit     restoreScheduler   = [outerScheduler] { detail::tSchedulerOfThisWorker = outerScheduler; };
        on_scope_exit     announceWorkerExit = [nRunningJobs, progress, &handedBack] {
            std::ignore = nRunningJobs->subAndGet(1UZ); // before the bump: a peer woken by it must already see this worker gone
            nRunningJobs->notify_all();
            if (blocksWhenIdle(executionPolicy())) { // wake peers parked on progress so they re-check for DONE
                if (!handedBack) {
                    progress->incrementAndGet();
                }
                progress->notify_all();
            }
        };

        gr::thread_pool::thread::setThreadName(std::format("pW{}-{}", runnerID, gr::meta::shorten_type_name(this->unique_name)));

        [[maybe_unused]] auto profiler_handler = _profiler.forThisThread();

        std::vector<std::shared_ptr<BlockModel>> localBlockList = std::move(resumedBlocks);
        if (localBlockList.empty()) {
            assert(jobList->size() > runnerID);
            std::lock_guard                          lock(_executionOrderMutex);
            std::vector<std::shared_ptr<BlockModel>> blocks = jobList->at(runnerID);
            localBlockList.reserve(blocks.size());
            std::ranges::copy(blocks, std::back_inserter(localBlockList));
        }

        if (localBlockList.empty() && runnerID != 0UZ) { // a grouping may have taken this worker's blocks before it started; the first worker serves the messages and adopts what the others leave, also in an empty graph
            std::scoped_lock guard(_adoptionBlocksMutex, _executionOrderMutex);
            _exitedRunners[runnerID] = true;
            std::ranges::move(_adoptionBlocks[runnerID], std::back_inserter(_adoptionBlocks[0UZ]));
            _adoptionBlocks[runnerID].clear();
            gr::atomic_ref(_mayHaveAdoptions).store_release(true);
            return;
        }

        [[maybe_unused]] auto currentProgress    = progress->value();
        std::size_t           inactiveCycleCount = 0UZ;
        std::size_t           msgToCount         = 0UZ;
        [[maybe_unused]] bool progressSincePass  = false;
        auto                  activeState        = this->state();
        bool                  endedTheRun        = false;
        do {
            [[maybe_unused]] auto pe = profiler_handler->startCompleteEvent("scheduler_base.work");
            if constexpr (blocksWhenIdle(executionPolicy())) {
                // optionally tracking progress and block if there is none
                currentProgress = progress->value();
            }

            // Process messages either when the ratio gate opens, or immediately when any entry-point port has
            // pending traffic. This keeps the ratio's amortisation of empty-queue checks while giving arriving
            // messages single-iteration latency (important for multi-hop sub-scheduler message paths).
            const bool hasPortTraffic = runnerID == 0UZ && [this] {
                const WorkGuard isWorking(this); // a parent's edit rewires these ports while it holds this scheduler's workers out
                return isWorking && (this->msgIn.available() > 0UZ || _fromChildMessagePort.available() > 0UZ);
            }();
            const bool hasBacklogForChildren = gr::atomic_ref(_nPendingMessagesToChildren).load_acquire() > 0UZ;
            const bool hasMessagesToProcess  = msgToCount == 0UZ || (runnerID == 0UZ && (hasPortTraffic || hasBacklogForChildren));
            if (hasMessagesToProcess) {
                progressSincePass = false;
                if (runnerID == 0UZ) {
                    this->processScheduledMessages(); // execute the scheduler- and Graph-specific message handler only once globally
                }
                if (gr::atomic_ref(_runGeneration).load_acquire() != runGeneration) {
                    return;
                }

                // although we do not do work() on child blocks inside of this WorkGuard, these operations modify
                // Ports. cleanupZombieBlocks will destroy ports, processScheduledMessages may access
                // ports, and housekeeping resizes port buffers. cleanupRemovedBlocks and adoptBlocks must be in
                // this block to preserve adoption/removal ordering. Some messages, such as grouping/ungrouping
                // and emplacing and removing edges, may modify these ports while work quiescence is requested.
                WorkGuard isWorking(this);
                if (isWorking) {
                    // we must always clean up removed blocks before accessing localBlockList
                    cleanupRemovedBlocks(runnerID, localBlockList);

                    // Zombies are cleaned per-thread, as we remove from the localBlockList as well.
                    // Cleaning zombies has low priority, so uses process_stream_to_message_ratio (a different ratio could be introduced)
                    cleanupZombieBlocks(localBlockList);

                    adoptBlocks(runnerID, localBlockList);

                    std::ranges::for_each(localBlockList, &BlockModel::processScheduledMessages);
                    // Buffer housekeeping rides the same cadence as message handling. Light skips
                    // the scheduler-driven trigger entirely (intrinsic writer-pressure path still
                    // fires inside the buffer); Aggressive's post-consume hook is a follow-up.
                    if (house_keeping_policy.value != HouseKeepPolicy::Light) {
                        const HouseKeepPolicy policy = house_keeping_policy.value;
                        const HouseKeepDepth  depth  = house_keeping_depth.value;
                        std::ranges::for_each(localBlockList, [policy, depth](auto& b) { b->houseKeeping(policy, depth); });
                    }
                }
                activeState = this->state();
                msgToCount++;
            } else {
                if (std::has_single_bit(process_stream_to_message_ratio.value)) {
                    msgToCount = (msgToCount + 1U) & (process_stream_to_message_ratio.value - 1);
                } else {
                    msgToCount = (msgToCount + 1U) % process_stream_to_message_ratio.value;
                }
            }

            if (activeState == RUNNING) {
                bool idleUntilAdoption = false;
                if (auto isWorking = WorkGuard{this}) {
                    // we must always clean up removed blocks before accessing localBlockList
                    cleanupRemovedBlocks(runnerID, localBlockList);
                    idleUntilAdoption = localBlockList.empty();
                    if (!idleUntilAdoption) {
                        gr::work::Result  result       = traverseBlockListOnce(localBlockList);
                        const std::size_t nRunning     = nRunningJobs->value();                                         // read before the parked count: a worker parks before it stops counting as running
                        const bool        isLastWorker = nRunning + gr::atomic_ref(_nHandedBack).load_acquire() <= 1UZ; // a parked worker still has blocks to run
                        if (result.status == work::Status::DONE && (runnerID != 0UZ || isLastWorker)) {
                            // the first worker ends the run under the hold every adoption takes, kept until it has stopped, so no block is adopted into a run that ended
                            if (runnerID == 0UZ && std::atomic_flag_test_and_set_explicit(&_processingScheduledMessages, std::memory_order_acquire)) {
                                msgToCount = 0UZ;
                                continue;
                            }
                            std::scoped_lock guard(_adoptionBlocksMutex, _executionOrderMutex); // this worker's blocks, and those still waiting for it, go to the first one, which outlives every other: a block removed later is freed only by a worker that lists it
                            if (runnerID == 0UZ && !_adoptionBlocks[0UZ].empty()) {
                                std::atomic_flag_clear_explicit(&_processingScheduledMessages, std::memory_order_release);
                                msgToCount = 0UZ;
                                continue;
                            }
                            _exitedRunners[runnerID] = true;
                            endedTheRun              = runnerID == 0UZ; // the first worker leaves last, once every block is done
                            if (runnerID != 0UZ) {
                                std::ranges::move(_adoptionBlocks[runnerID], std::back_inserter(_adoptionBlocks[0UZ]));
                                _adoptionBlocks[runnerID].clear();
                                std::ranges::move(localBlockList, std::back_inserter(_adoptionBlocks[0UZ]));
                                (*_executionOrder)[runnerID].clear();
                                gr::atomic_ref(_mayHaveAdoptions).store_release(true);
                            }
                            break; // nothing happened -> shutdown this worker; the first one answers the scheduler's messages until the last ends
                        } else if (result.status == work::Status::DONE) {
                            idleUntilAdoption = true;
                        } else if (result.status == work::Status::ERROR) {
                            this->emitErrorMessageIfAny("LifecycleState (ERROR)", this->changeStateTo(ERROR));
                            break;
                        }
                    }
                }
                if (idleUntilAdoption) {
                    sleepUntilAdoption(); // also under a blocking policy: the other workers' progress never lets this one park
                    msgToCount = 0UZ;
                }
            } else if (activeState == PAUSED) {
                sleepWhileIdle();
                msgToCount = 0UZ;
            } else if (lifecycle::isActive(activeState)) {
                sleepWhileIdle();
                msgToCount = 0UZ;
            }

            // optionally tracking progress and block if there is none
            if constexpr (blocksWhenIdle(executionPolicy())) {
                auto progressAfter = progress->value();
                if (currentProgress == progressAfter) {
                    inactiveCycleCount++;
                } else {
                    inactiveCycleCount = 0UZ;
                    progressSincePass  = true;
                    if (runnerID == 0UZ) {
                        resumeHandedBackWorkers(jobList, runGeneration);
                    }
                }

                currentProgress = progressAfter;
                if (inactiveCycleCount > timeout_inactivity_count && progressSincePass) {
                    // a bump that landed before parking wakes nobody: serve what it queued for the message pass (e.g. a deferred settings notification) first
                    msgToCount = 0UZ;
                } else if (inactiveCycleCount > timeout_inactivity_count) {
                    // allow a scheduler process to wait on progress before retrying (N.B. intended to save CPU/battery power)
                    // N.B. a watchdog will periodically update the progress to check for non-responsive blocks.
                    bool messagesPending = false;
                    if (const WorkGuard isWorking(this); runnerID == 0UZ && isWorking) {
                        setMessageWakeUp(progress); // arm, then re-check: a message published before arming bumps nothing
                        messagesPending = this->msgIn.available() > 0UZ || _fromChildMessagePort.available() > 0UZ;
                    }
                    activeState = this->state(); // a stop bumped before progressAfter was read would be slept through
                    if (runnerID != 0UZ && !localBlockList.empty() && lifecycle::isActive(activeState) && handBack(runnerID, runGeneration, localBlockList, *progress, currentProgress)) {
                        handedBack = true;
                        return;
                    }
                    if (!messagesPending && lifecycle::isActive(activeState)) {
                        waitForChangeOrNotify(*progress, currentProgress, timeout_ms);
                        resumeHandedBackWorkers(jobList, runGeneration);
                    }
                    msgToCount = 0UZ;
                }
            }
        } while (lifecycle::isActive(activeState));

        if constexpr (blocksWhenIdle(executionPolicy())) {
            if (runnerID == 0UZ) { // the others still have to see the end of their streams
                gr::atomic_ref(_runnerZeroResumes).store_release(false);
                resumeHandedBackWorkers(jobList, runGeneration);
            }
        }
        // a run that ended by itself stops while this worker still counts, so waitDone() sees STOPPED, under the hold taken when its end was decided
        if (endedTheRun) {
            on_scope_exit    releaseHold = [this] { std::atomic_flag_clear_explicit(&_processingScheduledMessages, std::memory_order_release); };
            lifecycle::State running     = RUNNING;
            if (gr::atomic_ref(_runGeneration).load_acquire() == runGeneration && this->claimTransition(running, REQUESTED_STOP)) { // a pause, an error, a stop or a restart that came first keeps its state
                this->notifyStateChanged(REQUESTED_STOP);
                this->emitErrorMessageIfAny("poolWorker() -> REQUESTED_STOP", this->invokeLifecycleMethod(&Derived::stop, {}));
            }
        }
    }

    [[nodiscard]] bool handBack(std::size_t runnerID, std::size_t runGeneration, std::vector<std::shared_ptr<BlockModel>>& blocks, const gr::Sequence& progress, std::size_t idleProgress) {
        if (!gr::atomic_ref(_runnerZeroResumes).load_acquire()) {
            return false;
        }
        {
            std::lock_guard lock(_handedBackMutex);
            _handedBack.push_back({.runnerID = runnerID, .runGeneration = runGeneration, .blocks = std::move(blocks)});
            gr::atomic_ref(_nHandedBack).store_release(_handedBack.size());
        }
        if (progress.value() == idleProgress && lifecycle::isActive(this->state()) && gr::atomic_ref(_runnerZeroResumes).load_acquire()) {
            return true;
        }
        std::lock_guard lock(_handedBackMutex);
        const auto      entry = std::ranges::find_if(_handedBack, [runnerID, runGeneration](const HandedBackWorker& worker) { return worker.runnerID == runnerID && worker.runGeneration == runGeneration; });
        if (entry == _handedBack.end()) {
            return true;
        }
        blocks = std::move(entry->blocks);
        _handedBack.erase(entry);
        gr::atomic_ref(_nHandedBack).store_release(_handedBack.size());
        return false;
    }

    void resumeHandedBackWorkers(const std::shared_ptr<JobLists>& jobList, std::size_t runGeneration) {
        if (gr::atomic_ref(_nHandedBack).load_acquire() == 0UZ) {
            return;
        }
        std::vector<HandedBackWorker> resumed;
        {
            std::lock_guard lock(_handedBackMutex);
            if (!lifecycle::isActive(this->state())) {
                return;
            }
            resumed = std::exchange(_handedBack, {});
            gr::atomic_ref(_nHandedBack).store_release(0UZ);
        }
        std::erase_if(resumed, [runGeneration](const HandedBackWorker& worker) { return worker.runGeneration != runGeneration; });
        std::ignore = _nRunningJobs->addAndGet(resumed.size());
        _nRunningJobs->notify_all();
        for (HandedBackWorker& worker : resumed) {
            _pool->execute([this, jobList, runGeneration, runnerID = worker.runnerID, blocks = std::move(worker.blocks)]() mutable { static_cast<Derived*>(this)->poolWorker(runnerID, jobList, runGeneration, std::move(blocks)); });
        }
    }

    struct WatchdogProgress {
        MsgPortOutBuiltin msgOut;
        std::size_t       lastProgress{0UZ};
        std::size_t       nWarnings{0UZ};
        bool              escalated{false};
    };

    void startWatchdog() {
        stopWatchdog();
        auto state          = std::make_shared<WatchdogProgress>();
        auto messageBuffers = this->msgOut.buffer();
        state->lastProgress = _graph->progress().value();
        state->msgOut.setBuffer(messageBuffers.streamBuffer, messageBuffers.tagBuffer);
        const std::size_t periodMs = watchdog_timeout.value;
        const std::size_t nPeriods = timeout_inactivity_count.value;
        _watchdogId                = detail::WatchdogService::instance().watch(std::chrono::milliseconds(periodMs), [this, state, periodMs, nPeriods] { return checkProgress(*state, periodMs, nPeriods); });
        if constexpr (blocksWhenIdle(executionPolicy())) { // parked workers still pass every timeout_ms, without progress too
            const auto tickPeriod = std::chrono::milliseconds(std::max(timeout_ms.value, gr::Size_t{1U}));
            _idleTickId           = detail::WatchdogService::instance().watch(tickPeriod, [this, progress = _graph->progressHandle()] {
                progress->notify_all();
                return _nRunningJobs->value() > 0UZ;
            });
        }
    }

    void stopWatchdog() {
        for (std::uint64_t* watchId : {&_watchdogId, &_idleTickId}) {
            if (const std::uint64_t id = std::exchange(*watchId, 0U); id != 0U) {
                detail::WatchdogService::instance().unwatch(id);
            }
        }
    }

    [[nodiscard]] bool checkProgress(WatchdogProgress& state, std::size_t periodMs, std::size_t nPeriods) {
        const std::shared_ptr<gr::Sequence> progress        = _graph->progressHandle();
        const std::size_t                   currentProgress = progress->value();
        if (_nRunningJobs->value() > 0UZ && currentProgress == state.lastProgress) {
            ++state.nWarnings;
            state.lastProgress = progress->incrementAndGet();
            progress->notify_all();
            if (state.nWarnings >= nPeriods && !state.escalated) {
                state.escalated = true;
                emit(state.msgOut, Error(std::format("no progress for {} watchdog periods of {} ms in {}", state.nWarnings, periodMs, gr::meta::shorten_type_name(this->unique_name))), {.endpoint = "runWatchDog()", .serviceName = this->unique_name});
            }
        } else {
            state.lastProgress = currentProgress;
            state.nWarnings    = 0UZ;
            state.escalated    = false;
        }
        return _nRunningJobs->value() > 0UZ;
    }

    void stop() {
        using enum lifecycle::State;
        stopBlocks();
        this->emitErrorMessageIfAny("stop() -> LifecycleState ->STOPPED", this->changeStateTo(STOPPED));
        wakeParkedWorkers();
        if constexpr (requires(Derived& d) { d.customStop(); }) {
            static_cast<Derived*>(this)->customStop();
        }
    }

    void stopBlocks() {
        using enum lifecycle::State;
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [this](auto& block) {
            if (block->state() == ERROR) {
                return;
            }
            if (block->blockCategory() == ScheduledBlockGroup) {
                auto* schedulerModel = detail::asSchedulerModel(*block);
                if (schedulerModel) {
                    schedulerModel->stop();
                } else {
                    this->emitErrorMessage("stop()", std::format("ScheduledBlockGroup is not a SchedulerModel {}", block->uniqueName()));
                }
            } else {
                this->emitErrorMessageIfAny("forEachBlock -> stop() -> LifecycleState", block->changeStateTo(REQUESTED_STOP));
                if (!block->isBlocking()) { // N.B. no other thread/constraint to consider before shutting down
                    this->emitErrorMessageIfAny("forEachBlock -> stop() -> LifecycleState", block->changeStateTo(STOPPED));
                }
            }
        });
    }

    void pause() {
        using enum lifecycle::State;
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [this](auto& block) {
            this->emitErrorMessageIfAny("pause() -> LifecycleState", block->changeStateTo(REQUESTED_PAUSE));
            if (!block->isBlocking()) { // N.B. no other thread/constraint to consider before shutting down
                this->emitErrorMessageIfAny("pause() -> LifecycleState", block->changeStateTo(PAUSED));
            }
        });
        this->emitErrorMessageIfAny("pause() -> LifecycleState", this->changeStateTo(PAUSED));
        wakeParkedWorkers();
        if constexpr (requires(Derived& d) { d.customPause(); }) {
            static_cast<Derived*>(this)->customPause();
        }
    }

    void resume() {
        using enum lifecycle::State;
        {
            WorkQuiescenceGuard quiescence(this);
            auto                result = connectPendingEdges();
            if (!result) {
                this->emitErrorMessage("init()", "Failed to connect blocks in graph");
            }
        }
        graph::forEachBlock<TransparentBlockGroup>(*_graph, [this](auto& block) { this->emitErrorMessageIfAny("resume() -> LifecycleState", block->changeStateTo(RUNNING)); });
        if constexpr (requires(Derived& d) { d.customResume(); }) {
            static_cast<Derived*>(this)->customResume();
        }
        wakeParkedWorkers();
    }

    void adoptBlock(const std::shared_ptr<BlockModel>& newBlock) {
        using enum lifecycle::State;
        newBlock->shareProgress(_graph->progressHandle());
        std::ignore = newBlock->msgIn->disconnect(); // a block ungrouped from a managed sub-graph still listens to its former scheduler
        if (const auto connectResult = _toChildMessagePort.connect(*newBlock->msgIn); !connectResult.has_value()) {
            this->emitErrorMessage("connectBlockMessagePorts()", std::format("Failed to connect scheduler input message port to child '{}'", newBlock->uniqueName()));
        }
        _fromChildMessagePort.materialiseDefaultBuffer(_graph->resources().dataResource(), _graph->resources().tagResource());
        auto toSchedulerBuffer = _fromChildMessagePort.buffer();
        newBlock->msgOut->setBuffer(toSchedulerBuffer.streamBuffer, toSchedulerBuffer.tagBuffer);

        if (!lifecycle::isActive(this->state())) {
            return;
        }

        const auto nBatches = _adoptionBlocks.size();
        if (nBatches == 0) {
            return;
        }
        std::lock_guard guard(_adoptionBlocksMutex);

        const std::size_t hashedRunner = std::hash<BlockModel*>{}(newBlock.get()) % nBatches;
        _adoptionBlocks[_exitedRunners[hashedRunner] ? 0UZ : hashedRunner].push_back(newBlock);
        gr::atomic_ref(_mayHaveAdoptions).store_release(true);
        wakeParkedWorkers();

        // start scheduler via the SchedulerWrapper::start() so it spins up a
        // thread, instead of potentially blocking this scheduler
        if (auto* schedulerModel = detail::asSchedulerModel(*newBlock)) {
            assert(newBlock->blockCategory() == ScheduledBlockGroup && "scheduler found with incorrect category");

            if (gr::lifecycle::isActive(newBlock->state())) {
                return;
            }

            schedulerModel->start();
            schedulerModel->blockUntilWorking();
            return;
        }

        resolveComputeBackend(*newBlock, "adoptBlock()"); // adoption places a block just as start() does

        switch (newBlock->state()) {
        case STOPPED:
        case IDLE: //
            this->emitErrorMessageIfAny("adoptBlock -> INITIALIZED", newBlock->changeStateTo(INITIALISED));
            this->emitErrorMessageIfAny("adoptBlock -> INITIALIZED", newBlock->changeStateTo(RUNNING));
            break;
        case INITIALISED: //
            this->emitErrorMessageIfAny("adoptBlock -> INITIALIZED", newBlock->changeStateTo(RUNNING));
            break;
        case RUNNING: break; // may occur when grouping or ungrouping blocks, as the blocks are moved to the parent while still in a running state
        default: this->emitErrorMessage("propertyCallbackEmplaceBlock", std::format("Unexpected block state during emplacement: {}", gr::meta::enumName(newBlock->state()).value_or("")));
        }
    }

    /*
     * Synchronously removes a blocks from execution order and adoption list,
     * and adds it to the moved block lists so that workers know to remove it
     * from their local job lists.
     *
     * Must be called within a WorkQuiescenceGuard while the scheduler is running.
     */
    void removeBlocksWhileRunning(std::span<const std::shared_ptr<BlockModel>> blocksToRemoveSpan) {
        assert(lifecycle::isActive(this->state()) && gr::atomic_ref(_workQuiescenceRequested).load_acquire() //
               && gr::atomic_ref(_nWorkersInWork).load_acquire() == 0);

        // we need to filter some items from this so it is easiest to create a copy, so at least avoid shared ptr copy and use raw ptrs
        auto blocksToRemove = blocksToRemoveSpan | std::views::transform(&std::shared_ptr<BlockModel>::get) | std::ranges::to<std::vector>();

        // Start by dealing with blocks that have not been adopted yet, they can be removed immediately
        {
            std::lock_guard guard(_adoptionBlocksMutex);
            const auto      toAddress   = [](const auto& ptr) { return std::to_address(ptr); };
            auto            toRemoveSet = blocksToRemove | std::views::transform(toAddress) | std::ranges::to<std::unordered_set>();
            for (std::vector<std::shared_ptr<BlockModel>>& adoptionList : _adoptionBlocks) {
                if (adoptionList.empty()) {
                    continue;
                }

                auto adoptionSet = adoptionList | std::views::transform(toAddress) | std::ranges::to<std::unordered_set>();
                std::erase_if(blocksToRemove, [&adoptionSet](const auto& block) { return adoptionSet.contains(std::to_address(block)); });
                std::erase_if(adoptionList, [&toRemoveSet](const auto& block) { return toRemoveSet.contains(std::to_address(block)); });
            }
        }

        std::lock_guard lock(_executionOrderMutex);

        // transfer blocks from the executionOrder to the movedBlocksList, so
        // the thread can observe that it needs to remove that from its
        // worklist after it wakes up
        const auto moveToMovedList = [&blocksToRemove](auto& workList, std::vector<std::shared_ptr<BlockModel>>& movedBlocks) {
            auto iterator = workList.begin();
            while (iterator != workList.end()) {
                if (std::ranges::contains(blocksToRemove, (*iterator).get())) {
                    movedBlocks.emplace_back(std::move(*iterator));
                    iterator = workList.erase(iterator);
                } else {
                    ++iterator;
                }
            }
        };

        auto&       executionOrder = *_executionOrder;
        std::size_t numThreads     = executionOrder.size();
        assert(_movedBlocks.size() == numThreads);
        for (std::size_t i = 0; i < numThreads; ++i) {
            std::vector<std::shared_ptr<BlockModel>>& workList = executionOrder.at(i);

            moveToMovedList(workList, _movedBlocks.at(i));
        }
    }

    std::optional<Message> propertyCallbackEmplaceBlock(Message message) {
        using enum lifecycle::State;
        const ValueMapView messageData = message::data(message).value_or(ValueMapView{});

        const EditTarget target = findEditTarget(messageData);
        if (target.graph == nullptr) {
            return toErrorReply(message, std::format("No target graph for the message {}", message));
        }
        std::optional<WorkQuiescenceGuard<SchedulerBase>> bodyEdit; // this scheduler's own graph adopts a new block as it runs
        if (target.group != nullptr) {
            bodyEdit.emplace(this, target.group);
        }

        std::string  blockType;
        property_map blockProperties;

        const bool isYamlPath = messageData.contains(message::key::kYaml);
        if (isYamlPath) {
            const std::string_view yamlStr = messageData.get_if(message::key::kYaml).value_or(std::string_view{});
            if (yamlStr.empty()) {
                return toErrorReply(message, "yaml field is empty");
            }
            auto parsed = gr::detail::parseYamlMap(yamlStr);
            if (!parsed) {
                return toErrorReply(message, parsed.error());
            }

            blockType = std::string(parsed->get_if<std::string_view>("id").value_or(std::string_view{}));
            if (blockType.empty()) {
                return toErrorReply(message, "yaml block definition is missing id field");
            }

            if (blockType == "SUBGRAPH") {
                // Wrap the single block definition so loadGraphFromMap can process it
                property_map  graphMap;
                Tensor<Value> blocksSeq;
                blocksSeq.push_back(Value(*parsed));
                graphMap.insert_or_assign(std::string_view{"blocks"}, std::move(blocksSeq));

                const std::size_t blocksBefore = target.graph->blocks().size();
                if (auto loadResult = gr::detail::loadGraphFromMap(*target.graph, graphMap, blockRegistry()); !loadResult) {
                    return toErrorReply(message, std::format("Failed to create subgraph from yaml: {}", loadResult.error().message));
                }

                const auto& blocks = target.graph->blocks();
                if (blocks.size() <= blocksBefore) {
                    return toErrorReply(message, "No block was added from yaml");
                }

                const auto adoptWithInterior = [this](const std::shared_ptr<BlockModel>& block) {
                    if (block->blockCategory() == TransparentBlockGroup && !block->graph()->connectPendingEdges()) {
                        this->emitErrorMessage("propertyCallbackEmplaceBlock", std::format("Failed to connect the edges inside '{}'", block->uniqueName()));
                    }
                    adoptBlock(block);
                };
                if (target.group == nullptr) {
                    for (std::size_t i = blocksBefore; i < blocks.size(); ++i) {
                        adoptWithInterior(blocks[i]);
                        if (blocks[i]->blockCategory() == TransparentBlockGroup) {
                            graph::forEachBlock<TransparentBlockGroup>(*blocks[i], adoptWithInterior); // start() schedules a transparent group's blocks, not only the group
                        }
                    }
                }

                auto replyData = serializeBlock(blocks[blocksBefore], BlockSerializationFlags::All, blockRegistry());
                replyData.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name);
                this->emitMessage(scheduler::property::kBlockEmplaced, std::move(replyData));
                return {};
            }

            if (const std::optional<ValueMapView> parameters = parsed->get_if<ValueMapView>("parameters")) {
                blockProperties = property_map(*parameters);
                blockProperties.erase("unique_name"); // auto-generated, not user-settable
            }
        } else {
            blockType = std::string(messageData.get_if(message::key::kType).value_or(std::string_view{}));
            if (blockType.empty()) {
                return toErrorReply(message, std::format("No type specified for the message {}", message));
            }
            if (const std::optional<ValueMapView> properties = messageData.get_if(message::key::kProperties)) {
                blockProperties = property_map(*properties);
            }
        }

        // the YAML path applies the serialised block's settings after emplacement, via loadParametersFromPropertyMap
        property_map yamlSettings = isYamlPath ? std::exchange(blockProperties, {}) : property_map{};

        auto emplaceResult = target.graph->emplaceBlock(blockType, blockProperties, blockRegistry());
        if (!emplaceResult) {
            return toErrorReply(message, emplaceResult.error());
        }
        auto newBlock = std::move(*emplaceResult);

        if (isYamlPath && !yamlSettings.empty()) {
            if (auto loaded = newBlock->settings().loadParametersFromPropertyMap(yamlSettings); !loaded) {
                std::ignore = target.graph->removeBlockByName(newBlock->uniqueName());
                return toErrorReply(message, loaded.error());
            }
        }

        if (target.group == nullptr) {
            adoptBlock(newBlock);
        }

        auto replyData = serializeBlock(newBlock, BlockSerializationFlags::All, blockRegistry());
        replyData.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name);
        this->emitMessage(scheduler::property::kBlockEmplaced, std::move(replyData));

        // Message is sent as a reaction to emplaceBlock, no need for a separate one
        return {};
    }

    std::optional<Message> propertyCallbackRemoveBlock(Message message) {
        property_map           messageData(message::data(message).value_or(ValueMapView{}));
        const std::string_view uniqueName = messageData.get_if(message::key::kUniqueName).value_or(std::string_view{});
        if (uniqueName.empty()) {
            return toErrorReply(message, std::format("No uniqueName in the message {}", message));
        }

        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kBlockRemoved));

        const EditTarget target = findEditTarget(messageData);

        if (target.graph == nullptr) {
            return toErrorReply(message, std::format("No target graph for the message {}", message));
        }

        {
            WorkQuiescenceGuard quiescence(this, target.group);
            auto                removedBlock = target.graph->removeBlockByName(uniqueName);
            if (!removedBlock.has_value()) {
                return toErrorReply(message, removedBlock.error());
            }
            if (target.group == nullptr) {
                makeZombie(std::move(*removedBlock));
            }
        }

        messageData.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name); // last: the reads above alias messageData
        return toReply(message, std::move(messageData));
    }

    std::optional<Message> propertyCallbackGroupBlocks(Message message) {
        property_map messageData(message::data(message).value_or(ValueMapView{}));

        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kBlocksGrouped));

        const std::string        typeCopy(messageData.get_if(message::key::kType).value_or(std::string_view{}));
        std::vector<std::string> uniqueNames;
        if (const std::optional<Value> names = messageData.get_if(message::key::kUniqueNames)) {
            for (const Value& name : names->value_or(Tensor<Value>{})) {
                const auto nameView = name.value_or(std::string_view{});
                if (nameView.data() != nullptr) {
                    uniqueNames.emplace_back(nameView);
                }
            }
        }
        if (uniqueNames.empty()) {
            return toErrorReply(message, std::format("No uniqueNames specified for the message {}", message));
        }

        const EditTarget target = findEditTarget(messageData);
        if (target.graph == nullptr) {
            return toErrorReply(message, "No target graph specified");
        }

        messageData.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name);
        std::expected<std::shared_ptr<BlockModel>, Error> grouped;
        bool                                              edgesConnected = false;
        {
            WorkQuiescenceGuard quiescence(this, target.group);
            const auto          blocksToGroup = graph::findBlocks(*target.graph, uniqueNames);
            if (!blocksToGroup) {
                return toErrorReply(message, blocksToGroup.error());
            }

            // create the subgraph and move blocks into it
            const property_map parameters(messageData.get_if(message::key::kProperties).value_or(ValueMapView{}));
            grouped = target.graph->groupBlocks(*blocksToGroup, typeCopy, blockRegistry(), parameters);

            // if the blocks have been grouped into a new scheduler, we must
            // stop referencing these blocks forever as they are now
            // potentially being worked on by this subscheduler
            if (target.group == nullptr && grouped.has_value() && grouped.value()->blockCategory() == block::Category::ScheduledBlockGroup) {
                removeBlocks(*blocksToGroup);
            }
            edgesConnected = grouped.has_value() && connectPendingEdges();
            if (grouped.has_value() && target.group == nullptr) {
                adoptBlock(grouped.value()); // within the hold: starting a scheduler group rewires the ports of the running scheduler groups it took
            }
        }

        if (!grouped.has_value()) {
            return toErrorReply(message, grouped.error());
        }
        if (!edgesConnected) {
            return toErrorReply(message, std::format("failed to connect the edges of the group '{}'", grouped.value()->uniqueName()));
        }
        messageData.insert_or_assign(std::string_view(message::key::kUniqueName), std::string{grouped.value()->uniqueName()});
        return toReply(message, std::move(messageData));
    }

    std::optional<Message> propertyCallbackUngroupBlocks(Message message) {
        property_map         messageData(message::data(message).value_or(ValueMapView{}));
        std::optional<Error> pendingEdgesError;

        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kBlocksUngrouped));

        const std::string uniqueName(messageData.get_if(message::key::kUniqueName).value_or(std::string_view{}));
        if (uniqueName.empty()) {
            return toErrorReply(message, "No uniqueName specified");
        }

        const EditTarget target = findEditTarget(messageData);
        if (target.graph == nullptr) {
            return toErrorReply(message, "No target graph specified");
        }
        messageData.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name);

        std::expected<std::shared_ptr<BlockModel>, Error> subGraphBlock = graph::findBlock(*target.graph, std::string_view(uniqueName));
        if (!subGraphBlock.has_value()) {
            return toErrorReply(message, subGraphBlock.error());
        }

        const block::Category category = subGraphBlock.value()->blockCategory();
        if (category != block::Category::TransparentBlockGroup && category != block::Category::ScheduledBlockGroup) {
            return toErrorReply(message, std::format("block '{}' is not a sub-graph", uniqueName));
        }

        // if the subgraph is unmanaged, then we were already managing these blocks, this is relatively simple, just change the graph structure
        if (category == block::Category::TransparentBlockGroup) {
            {
                WorkQuiescenceGuard quiescence(this, target.group);
                if (auto result = target.graph->ungroupBlocks(std::shared_ptr<BlockModel>(*subGraphBlock)); !result.has_value()) {
                    return toErrorReply(message, result.error());
                }
                if (!connectPendingEdges()) {
                    pendingEdgesError = Error{std::format("failed to connect pending edges after ungrouping '{}'", uniqueName)};
                }
            }

            // we must now discard the subgraph block which is no longer in our graph. zombie cleanup only removes stopped blocks, but this
            // will not come to a stopped state on its own, so we have to stop it manually
            if ((*subGraphBlock)->state() == lifecycle::State::RUNNING || (*subGraphBlock)->state() == lifecycle::State::PAUSED) {
                this->emitErrorMessageIfAny("ungroupBlocks -> REQUESTED_STOP", (*subGraphBlock)->changeStateTo(lifecycle::State::REQUESTED_STOP));
                if (!(*subGraphBlock)->isBlocking()) {
                    this->emitErrorMessageIfAny("ungroupBlocks -> STOPPED", (*subGraphBlock)->changeStateTo(lifecycle::State::STOPPED));
                }
            }
            if (target.group == nullptr) {
                makeZombie(std::move((*subGraphBlock)));
            }
            return pendingEdgesError.has_value() ? toErrorReply(message, *pendingEdgesError) : toReply(message, std::move(messageData));
        }

        // the graph that is about to be ungrouped is a managed subgraph. we need to tell it to pause work, then remove its
        // blocks, and then we adopt its blocks, without changing their state.
        auto* schedulerModel = detail::asSchedulerModel(**subGraphBlock);
        if (schedulerModel == nullptr) {
            return toErrorReply(message, std::format("ScheduledBlockGroup is not a SchedulerModel {}", uniqueName));
        }
        assert(category == block::Category::ScheduledBlockGroup);

        gr::Graph* graphAboutToBeUngrouped = (*subGraphBlock)->graph();
        if (graphAboutToBeUngrouped == nullptr) {
            return toErrorReply(message, std::format("ScheduledBlockGroup {} has no graph", uniqueName));
        }
        auto ungroupedBlocks = graphAboutToBeUngrouped->blocks() | std::ranges::to<std::vector>();

        {
            WorkQuiescenceGuard thisQuiescence(this, target.group);
            // although we have requested work quiescence which prevents worker threads from modifying the graph, there is also the
            // SchedulerModel's runner thread that could potentially read/write to the graph/ports during start(). If that thread
            // has not been started then this function will not block at all.
            schedulerModel->blockUntilWorking();

            if (auto result = target.graph->ungroupBlocks(*subGraphBlock); !result.has_value()) {
                return toErrorReply(message, result.error());
            }
            // some new edges had to be created, connecting ports directly instead of via exported ports.
            // we must connect those and, in the process, overwrite old port connections. These will
            // continue to exist and write to nothing until the next disconnectAllEdges + connectPendingEdges
            if (!connectPendingEdges()) {
                pendingEdgesError = Error{std::format("failed to connect pending edges after ungrouping '{}'", uniqueName)}; // no return: the subgraph is in an invalid state
            }

            // while the child is still not running, we tell it to remove all its blocks. when workers
            // come back online, they will not touch these blocks again
            schedulerModel->removeBlocks(ungroupedBlocks);
            if (target.group == nullptr) { // within the hold: adoption rewires the message ports of a running scheduler group among them
                for (const std::shared_ptr<BlockModel>& block : ungroupedBlocks) {
                    adoptBlock(block);
                }
            }
        }
        if (target.group == nullptr) {
            makeZombie(std::move(*subGraphBlock));
        }

        return pendingEdgesError.has_value() ? toErrorReply(message, *pendingEdgesError) : toReply(message, std::move(messageData));
    }

    std::optional<Message> propertyCallbackRemoveEdge(Message message) {
        property_map           messageData(message::data(message).value_or(ValueMapView{}));
        const std::string_view sourceBlock      = messageData.get_if(message::key::kSourceBlock).value_or(std::string_view{});
        const std::string_view sourcePort       = messageData.get_if(message::key::kSourcePort).value_or(std::string_view{});
        const std::string_view destinationBlock = messageData.get_if(message::key::kDestinationBlock).value_or(std::string_view{});
        const std::string_view destinationPort  = messageData.get_if(message::key::kDestinationPort).value_or(std::string_view{});

        const bool hasSource      = !sourceBlock.empty() && !sourcePort.empty();
        const bool hasDestination = !destinationBlock.empty() && !destinationPort.empty();
        if (const bool hasPartialEndpoint = sourceBlock.empty() != sourcePort.empty() || destinationBlock.empty() != destinationPort.empty(); hasPartialEndpoint || (!hasSource && !hasDestination)) {
            return toErrorReply(message, std::format("RemoveEdge needs a source block and port, a destination block and port, or both: {}", message));
        }

        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kEdgeRemoved));

        const EditTarget target = findEditTarget(messageData);

        if (target.graph == nullptr) {
            return toErrorReply(message, std::format("No target graph for the message {}", message));
        }

        {
            WorkQuiescenceGuard quiescence(this, target.group);
            const auto          result = [targetGraph = target.graph, hasSource, hasDestination, sourceBlock, sourcePort, destinationBlock, destinationPort] {
                if (hasSource && hasDestination) {
                    return targetGraph->removeEdgeBySourceAndDestinationPorts(sourceBlock, sourcePort, destinationBlock, destinationPort);
                }
                if (hasSource) {
                    return targetGraph->removeEdgesBySourcePort(sourceBlock, sourcePort);
                }
                return targetGraph->removeEdgesByDestinationPort(destinationBlock, destinationPort);
            }();
            if (!result.has_value()) {
                return toErrorReply(message, result.error());
            }
        }

        messageData.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name); // last: the reads above alias messageData
        return toReply(message, std::move(messageData));
    }

    std::optional<Message> propertyCallbackEmplaceEdge(Message message) {
        property_map           messageData(message::data(message).value_or(ValueMapView{}));
        const std::string_view sourceBlock      = messageData.get_if(message::key::kSourceBlock).value_or(std::string_view{});
        const std::string_view sourcePort       = messageData.get_if(message::key::kSourcePort).value_or(std::string_view{});
        const std::string_view destinationBlock = messageData.get_if(message::key::kDestinationBlock).value_or(std::string_view{});
        const std::string_view destinationPort  = messageData.get_if(message::key::kDestinationPort).value_or(std::string_view{});
        const gr::Size_t*      minBufferSize    = messageData.get_if(message::key::kMinBufferSize);
        const std::int32_t*    weight           = messageData.get_if(message::key::kWeight);
        const std::string_view edgeName         = messageData.get_if(message::key::kEdgeName).value_or(std::string_view{});

        if (sourceBlock.empty() || sourcePort.empty() || destinationBlock.empty() || destinationPort.empty() || minBufferSize == nullptr || weight == nullptr || edgeName.empty()) {
            return toErrorReply(message, std::format("Message is incomplete {}", message));
        }

        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kEdgeEmplaced));

        const EditTarget target = findEditTarget(messageData);

        if (target.graph == nullptr) {
            return toErrorReply(message, std::format("No target graph for the message {}", message));
        }

        {
            WorkQuiescenceGuard quiescence(this, target.group);
            const std::size_t   effectiveMinBufferSize = (*minBufferSize == gr::undefined_Size) ? gr::undefined_size : static_cast<std::size_t>(*minBufferSize);
            if (auto result = target.graph->emplaceEdge(sourceBlock, std::string(sourcePort), destinationBlock, std::string(destinationPort), effectiveMinBufferSize, *weight, edgeName); !result.has_value()) {
                return toErrorReply(message, result.error());
            }
            if (target.group == nullptr && lifecycle::isActive(this->state())) {
                const Edge                               newEdge                   = target.graph->edges().back();
                const gr::Graph                          flatGraph                 = gr::graph::flatten(*_graph);
                const auto                               isStoppedForLackOfReaders = [](const std::shared_ptr<BlockModel>& block) { return block->state() == lifecycle::State::STOPPED && block->stoppedForLackOfReaders(); };
                std::vector<std::shared_ptr<BlockModel>> stoppedUpstream;
                for (std::vector<std::shared_ptr<BlockModel>> pending{newEdge.sourceBlock()}; !pending.empty();) {
                    const std::shared_ptr<BlockModel> block = std::move(pending.back());
                    pending.pop_back();
                    if (!isStoppedForLackOfReaders(block) || std::ranges::contains(stoppedUpstream, block)) {
                        continue;
                    }
                    stoppedUpstream.push_back(block);
                    for (const Edge& feeding : flatGraph.edges() | std::views::filter([&block](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected && edge.destinationBlock() == block; })) {
                        this->emitErrorMessageIfAny("EmplaceEdge -> reconnect the edges feeding a stopped block", feeding.sourcePort()->connect(*feeding.destinationPort()));
                        pending.push_back(feeding.sourceBlock());
                    }
                }
                removeBlocksWhileRunning(std::span(stoppedUpstream));
                std::ranges::for_each(stoppedUpstream, [this](const std::shared_ptr<BlockModel>& block) { adoptBlock(block); });
                for (const graph::FeedbackLoop& loop : gr::graph::detectFeedbackLoops(flatGraph)) {
                    if (std::ranges::contains(loop.edges, newEdge)) {
                        primeFeedbackLoop(loop);
                    }
                }
            }
        }

        messageData.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name); // last: the reads above alias messageData
        return toReply(message, std::move(messageData));
    }

    /*
      Zombie Tutorial:

      Blocks cannot be deleted unless stopped, but stopping may take time (asynchronous).
      We therefore move such blocks to the "zombie list" and disconnect them immediately from the graph,
      allowing them to stop and be deleted safely.

      Each worker thread periodically calls cleanupZombieBlocks(), which:
      - removes fully stopped zombies from the zombie list
      - erases corresponding entries from its own localBlockList
      - updates the shared _executionOrder to ensure zombies do not reappear on restart

      This mechanism supports safe dynamic block removal while the scheduler is running, without blocking execution.
    */
    void cleanupZombieBlocks(std::vector<std::shared_ptr<BlockModel>>& localBlockList) {
        using enum lifecycle::State;
        if (localBlockList.empty() || !gr::atomic_ref(_mayHaveZombies).load_acquire()) {
            return;
        }

        std::lock_guard guard(_zombieBlocksMutex);

        auto it = _zombieBlocks.begin();

        while (it != _zombieBlocks.end()) {
            const auto localBlockIt = std::ranges::find(localBlockList, *it);
            if (localBlockIt == localBlockList.end()) {
                // we only care about the blocks local to our thread.
                ++it;
                continue;
            }

            bool shouldDelete = false;

            switch ((*it)->state()) {
            case IDLE:
            case STOPPED:
            case INITIALISED: // block can be deleted immediately
                shouldDelete = true;
                break;
            case ERROR: // delete as well
                shouldDelete = true;
                break;
            case REQUESTED_STOP: // block will be deleted later
                break;
            case REQUESTED_PAUSE: // block will be deleted later
                // There's no transition from REQUESTED_PAUSE to REQUESTED_STOP
                // Will be moved to REQUESTED_STOP as soon as it's possible
                break;
            case PAUSED: // zombie was in REQUESTED_PAUSE and now finally in PAUSED. Can be stopped now.
                // Will be deleted in a next zombie maintenance period
                this->emitErrorMessageIfAny("cleanupZombieBlocks", (*it)->changeStateTo(REQUESTED_STOP));
                break;
            case RUNNING: assert(false && "Doesn't happen: zombie blocks are never running"); break;
            }

            if (shouldDelete) {
                localBlockList.erase(localBlockIt);

                std::shared_ptr<BlockModel> zombieRaw = *it;
                it                                    = _zombieBlocks.erase(it); // ~Block() runs here

                // We need to remove zombieRaw from jobLists as well, in case Scheduler ever goes to INITIALIZED again.
                std::lock_guard lock(_executionOrderMutex);
                for (auto& jobList : *this->_executionOrder) {
                    auto job_it = std::remove(jobList.begin(), jobList.end(), zombieRaw);
                    if (job_it != jobList.end()) {
                        jobList.erase(job_it, jobList.end());
                        break;
                    }
                }

            } else {
                ++it;
            }
        }
        gr::atomic_ref(_mayHaveZombies).store_release(!_zombieBlocks.empty());
    }

    void adoptBlocks(std::size_t runnerID, std::vector<std::shared_ptr<BlockModel>>& localBlockList) {
        if (!gr::atomic_ref(_mayHaveAdoptions).load_acquire()) {
            return;
        }
        std::scoped_lock guard(_adoptionBlocksMutex, _executionOrderMutex);

        assert(_adoptionBlocks.size() > runnerID);
        if (auto& newBlocks = _adoptionBlocks[runnerID]; !newBlocks.empty()) {
            // adopt both into our local blocklist and _executionOrder, because removeBlocksWhileRunning()
            // observes _executionOrder in order to understand what blocks a thread is working on
            assert(_executionOrder->size() > runnerID);
            auto& sharedJobList = (*_executionOrder)[runnerID];
            sharedJobList.insert(sharedJobList.end(), newBlocks.begin(), newBlocks.end());

            if (&localBlockList != &sharedJobList) { // externalStep's step() works on the shared job list itself
                localBlockList.reserve(localBlockList.size() + newBlocks.size());
                localBlockList.insert(localBlockList.end(), newBlocks.begin(), newBlocks.end());
            }
            newBlocks.clear();
        }
        gr::atomic_ref(_mayHaveAdoptions).store_release(std::ranges::any_of(_adoptionBlocks, [](const auto& pending) { return !pending.empty(); }));
    }

    /*
     * Removes blocks from a thread's local blocklist if they were removed
     * during workquiescence due to being grouped into a subgraph
     */
    void cleanupRemovedBlocks(std::size_t runnerID, std::vector<std::shared_ptr<BlockModel>>& localBlockList) {
        std::vector<std::shared_ptr<BlockModel>>& ourMovedBlocks = _movedBlocks[runnerID];
        if (ourMovedBlocks.empty()) {
            return;
        }

        auto ourMovedBlockListSet = ourMovedBlocks | std::ranges::to<std::unordered_set>();
        auto localBlockListSet    = localBlockList | std::ranges::to<std::unordered_set>();

        std::erase_if(ourMovedBlocks, //
            [&localBlockListSet](const auto& block) { return localBlockListSet.contains(block); });
        std::erase_if(localBlockList, //
            [&ourMovedBlockListSet](const auto& block) { return ourMovedBlockListSet.contains(block); });
    }

    /*
      Moves a block to the zombie list:

      - Requests stop if the block is still running or paused.
      - Removes the block from adoption lists (to handle edge cases such as Add Block → Remove Block).
      - Adds it to the zombie list.

      The block will be physically deleted by cleanupZombieBlocks() when it reaches a safe state.
    */
    void makeZombie(std::shared_ptr<BlockModel> block) {
        using enum lifecycle::State;
        if (auto* removedScheduler = detail::asSchedulerModel(*block)) {
            removedScheduler->releaseWorkQuiescenceAll(); // the edit's release walks the graph, which no longer holds it
        }
        if (block->state() == PAUSED || block->state() == RUNNING) {
            this->emitErrorMessageIfAny("makeZombie", block->changeStateTo(REQUESTED_STOP));
        }

        // maybe the block is not yet adopted, in which case there is no need to zombify it, just refuse to adopt it.
        // happens if the user issues quick successive add and then remove requests for the same block.
        {
            std::lock_guard guard(_adoptionBlocksMutex);
            for (std::vector<std::shared_ptr<BlockModel>>& adoptionList : _adoptionBlocks) {
                if (auto it = std::ranges::find(adoptionList, block); it != adoptionList.end()) {
                    adoptionList.erase(it);
                    return;
                }
            }
        }

        std::lock_guard guard(_zombieBlocksMutex);
        _zombieBlocks.push_back(std::move(block));
        gr::atomic_ref(_mayHaveZombies).store_release(true);
    }

    // Moves all blocks into the zombie list
    // Useful for bulk operations such as "set grc yaml" message
    void makeAllZombies() {
        using enum lifecycle::State;
        WorkQuiescenceGuard quiescence(this);
        std::lock_guard     guard(_zombieBlocksMutex);

        for (auto& block : this->_graph->blocks()) {
            switch (block->state()) {
            case RUNNING:
            case REQUESTED_PAUSE:
            case PAUSED: //
                this->emitErrorMessageIfAny("makeAllZombies", block->changeStateTo(REQUESTED_STOP));
                break;

            case INITIALISED: //
                this->emitErrorMessageIfAny("makeAllZombies", block->changeStateTo(STOPPED));
                break;
            case IDLE:
            case STOPPED:
            case ERROR:
            case REQUESTED_STOP:
                // Can go into the zombie list and deleted
                break;
            default:;
            }

            _zombieBlocks.push_back(std::move(block));
        }
        gr::atomic_ref(_mayHaveZombies).store_release(!_zombieBlocks.empty());

        this->_graph->clear();
    }

    std::optional<Message> propertyCallbackGraphGRC(Message message) {
        using enum lifecycle::State;

        const BlockRegistry&   registry = blockRegistry();
        const message::Command command  = message::cmd(message);
        if (command == message::Command::Get) {
            return toReply(message, property_map{{message::key::kYaml, gr::saveGrc(*_graph, registry)}});
        }
        if (command != message::Command::Set) {
            return toErrorReply(message, std::format("Unexpected command type {}", command));
        }

        const auto yamlContent = std::string(message::data(message).value_or(ValueMapView{}).get_if(message::key::kYaml).value_or(std::string_view{}));
        if (yamlContent.empty()) {
            return toErrorReply(message, "Yaml content not found");
        }
        auto newGraphResult = gr::loadGrc(yamlContent, registry);
        if (!newGraphResult) {
            return toErrorReply(message, std::format("Error parsing YAML: {}", newGraphResult.error().message));
        }
        auto newGraph = std::move(*newGraphResult);

        makeAllZombies();

        const auto originalState = this->state();

        // stopped first: exchange() changes state as from an external thread, while this may run on a worker thread that waitDone() does not wait for
        if (lifecycle::isActive(originalState)) {
            if (auto result = this->changeStateTo(REQUESTED_STOP); !result) {
                auto msg = std::format("Failed to request stop: {}", result.error());
                this->emitErrorMessage("propertyCallbackGraphGRC", msg);
                return toErrorReply(message, msg);
            }
            waitDone(); // wait for all *other* jobs to complete

            if (auto result = this->changeStateTo(STOPPED); !result) {
                auto msg = std::format("Failed to finish stopping scheduler: {}", result.error());
                this->emitErrorMessage("propertyCallbackGraphGRC", msg);
                return toErrorReply(message, msg);
            }
        }
        assert(this->state() == STOPPED);

        if (auto result = this->exchange(std::move(newGraph)); !result) {
            auto msg = std::format("Failed to exchange graph: {}", result.error());
            this->emitErrorMessage("propertyCallbackGraphGRC", msg);
            return toErrorReply(message, msg);
        }

        return toReply(message, property_map{{message::key::kOriginalSchedulerState, static_cast<std::int32_t>(originalState)}});
    }

    std::optional<Message> propertyCallbackWithoutBlockRegistry(Message message) { return toErrorReply(message, std::format("'{}' needs a block registry, and none is attached (attachBlockRegistry())", message::endpoint(message))); }

    std::optional<Message> propertyCallbackSchedulerInspect(Message message) {
        const std::expected<ValueMapView, Error> data          = message::data(message);
        const bool                               yamlSerialize = data.has_value() && data->get_if(message::key::kSerializationFormat).value_or(std::string_view{}) == "yaml";
        property_map                             payload;
        if (!yamlSerialize) {
            payload[std::pmr::string(serialization_fields::kBlockName)]       = std::string(this->name);
            payload[std::pmr::string(serialization_fields::kBlockUniqueName)] = std::string(this->unique_name);
            payload[std::pmr::string(serialization_fields::kBlockCategory)]   = std::string(gr::meta::enumName(blockCategory).value_or(""));

            if (const std::optional<Message> graphData = graph::inspectGraph(blockRegistry(), *_graph, {}); graphData.has_value()) {
                property_map serializedChildren;
                serializedChildren[std::pmr::string(_graph->unique_name)] = property_map(message::data(*graphData).value_or(ValueMapView{}));
                payload[std::pmr::string("children")]                     = std::move(serializedChildren);
            }
        } else {
            payload = property_map{{message::key::kYaml, saveGrc(*_graph, blockRegistry())}};
        }

        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kSchedulerInspected));
        return toReply(message, std::move(payload));
    }

    std::optional<Message> propertyCallbackListPlugins(Message message) {
#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kPluginsListed));
        return toReply(message, pluginsPayload());
#else
        return toErrorReply(message, "plugins need a hosted build with GR4_DYNAMIC_MODULES");
#endif
    }

    std::optional<Message> propertyCallbackSetPluginEnabled(Message message) {
#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
        const std::expected<ValueMapView, Error> data     = message::data(message);
        const std::string_view                   moduleId = data.has_value() ? data->get_if<std::string_view>(module::plugins::key::kModule).value_or(std::string_view{}) : std::string_view{};
        const bool*                              enabled  = data.has_value() ? data->get_if<bool>(module::plugins::key::kEnabled) : nullptr;
        if (moduleId.empty() || enabled == nullptr) {
            return toErrorReply(message, std::format("No module or enabled flag in the message {}", message));
        }
        BlockRegistry* registry = mutableBlockRegistry();
        if (registry == nullptr) {
            return toErrorReply(message, "plugins can only be enabled or disabled in the global block registry");
        }
        auto changed = *enabled ? module::plugins::enablePlugin(*registry, _pluginCatalog, moduleId) : module::plugins::disablePlugin(*registry, moduleId);
        if (!changed) {
            return toErrorReply(message, changed.error());
        }
        if (const auto subscribers = this->propertySubscriptions.find(std::string_view(scheduler::property::kListPlugins)); subscribers != this->propertySubscriptions.end()) {
            const std::array<std::pair<std::string_view, property_map>, 3UZ> notifications{{ {scheduler::property::kPluginsListed, pluginsPayload()}, {graph::property::kRegistryBlockTypes, graph::blockTypes(*registry)}, { graph::property::kRegistrySchedulerTypes, graph::schedulerTypes(*registry) } }};
            for (const auto& clientRequestID : subscribers->second) {
                for (const auto& [endpoint, payload] : notifications) {
                    this->emitMessage(endpoint, payload, clientRequestID);
                }
            }
        }
        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(scheduler::property::kPluginEnabledSet));
        return toReply(message, module::plugins::serializePlugin(*changed));
#else
        return toErrorReply(message, "plugins need a hosted build with GR4_DYNAMIC_MODULES");
#endif
    }

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)
    [[nodiscard]] property_map pluginsPayload() {
        const std::vector<module::plugins::PluginInfo> plugins = module::plugins::listPlugins(blockRegistry(), _pluginCatalog);
        Tensor<pmt::Value>                             list(plugins | std::views::transform([](const module::plugins::PluginInfo& plugin) { return pmt::Value(module::plugins::serializePlugin(plugin)); }));
        return property_map{{ module::plugins::key::kPlugins, list }};
    }

    // the registry plugins are attached to: only the global one, as a registry given to attachBlockRegistry() is const
    [[nodiscard]] BlockRegistry* mutableBlockRegistry() noexcept { return _blockRegistry == nullptr || _blockRegistry == std::addressof(globalBlockRegistry()) ? std::addressof(globalBlockRegistry()) : nullptr; }
#endif

    std::optional<Message> propertyCallbackInspectBlock(Message message) { return graph::inspectBlock(blockRegistry(), *_graph, message); }

    std::optional<Message> propertyCallbackReplaceBlock(Message message) {
        const ValueMapView     messageData = message::data(message).value_or(ValueMapView{});
        const std::string_view uniqueName  = messageData.get_if(message::key::kUniqueName).value_or(std::string_view{});
        const std::string_view type        = messageData.get_if(message::key::kType).value_or(std::string_view{});
        if (uniqueName.empty() || type.empty()) {
            return toErrorReply(message, std::format("No uniqueName or type in the message {}", message));
        }
        const std::optional<ValueMapView> givenProperties = messageData.get_if(message::key::kProperties);
        const property_map                properties      = givenProperties.has_value() ? property_map(*givenProperties) : property_map{};

        const EditTarget target = findEditTarget(messageData);

        if (target.graph == nullptr) {
            return toErrorReply(message, std::format("No target graph for the message {}", message));
        }

        WorkQuiescenceGuard quiescence(this, target.group);
        auto                replaceResult = target.graph->replaceBlock(uniqueName, type, properties, blockRegistry());
        if (!replaceResult) {
            return toErrorReply(message, replaceResult.error());
        }
        auto& [oldBlock, newBlockRaw] = *replaceResult;
        if (target.group == nullptr) {
            makeZombie(std::move(oldBlock));
        }

        property_map replaced = serializeBlock(newBlockRaw, BlockSerializationFlags::All, blockRegistry());
        replaced.insert_or_assign(std::string_view(message::key::kTargetGraph), target.name);
        replaced.insert_or_assign(std::string_view(message::key::kReplacedBlockUniqueName), std::string{uniqueName});
        return message::make(message::Command::Notify, {.endpoint = scheduler::property::kBlockReplaced}, std::move(replaced));
    }
};

template<ExecutionPolicy execution = ExecutionPolicy::singleThreaded, profiling::ProfilerLike TProfiler = profiling::null::Profiler>
struct Simple : SchedulerBase<Simple<execution, TProfiler>, execution, TProfiler> {
    using Description = Doc<R""(Simple loop based Scheduler, which iterates over all blocks in the order they have beein defined and emplaced definition in the graph.)"">;

    using SchedulerBase<Simple<execution, TProfiler>, execution, TProfiler>::SchedulerBase;

    void customInit() {
        [[maybe_unused]] const auto pe = this->_profilerHandler->startCompleteEvent("scheduler_simple.init");

        // generate job list
        const gr::Graph   flatGraph = graph::flatten(*this->_graph);
        const std::size_t nBlocks   = flatGraph.blocks().size();

        std::size_t n_batches = 1UZ;
        switch (this->executionPolicy()) {
        case ExecutionPolicy::singleThreaded:
        case ExecutionPolicy::singleThreadedBlocking:
        case ExecutionPolicy::externalStep: break; // single job list; the application drives step()
        case ExecutionPolicy::multiThreaded:
        case ExecutionPolicy::multiThreadedBlocking: n_batches = std::max(std::min(this->availableThreadCount(), nBlocks), 1UZ); break; // an empty graph keeps one worker for messages and its first block
        default:;
        }

        std::lock_guard lock(this->_executionOrderMutex);
        std::lock_guard guard(this->_adoptionBlocksMutex);
        this->_adoptionBlocks.clear();
        this->_adoptionBlocks.resize(n_batches);
        this->_exitedRunners.assign(n_batches, false);
        this->_executionOrder->clear();
        this->_executionOrder->reserve(n_batches);
        for (std::size_t i = 0; i < n_batches; i++) {
            // create job-set for thread
            auto& job = this->_executionOrder->emplace_back(std::vector<std::shared_ptr<BlockModel>>());
            job.reserve(nBlocks / n_batches + 1);
            for (std::size_t j = i; j < nBlocks; j += n_batches) {
                job.push_back(flatGraph.blocks()[j]);
            }
        }
    }

    // repopulate _executionOrder when restarting the graph because our graph contents may have changed while stopped
    void customReset() { customInit(); }
};

namespace detail {
inline JobLists batchBlocks(const std::vector<std::shared_ptr<BlockModel>>& blocks, std::size_t n_batches) {
    JobLists result(n_batches);
    for (std::size_t batch = 0UZ; batch < n_batches; ++batch) {
        result[batch].reserve(blocks.size() / n_batches + 1UZ);
        for (std::size_t i = batch; i < blocks.size(); i += n_batches) {
            result[batch].push_back(blocks[i]);
        }
    }
    return result;
}

inline void printExecutionOrder(const std::vector<std::vector<std::shared_ptr<BlockModel>>>& executionOrder) {
    std::size_t batchIndex = 0;
    for (const auto& batch : executionOrder) {
        std::print("Batch #{}:\n", batchIndex++);
        for (const auto& block : batch) {
            std::print("  - {} ({})\n", block->name(), block->uniqueName());
        }
    }
}

} // namespace detail

template<ExecutionPolicy execution = ExecutionPolicy::singleThreaded, profiling::ProfilerLike TProfiler = profiling::null::Profiler>
struct BreadthFirst : SchedulerBase<BreadthFirst<execution, TProfiler>, execution, TProfiler> {
    using Description = Doc<R""(Breadth First Scheduler which traverses the graph starting from the source blocks in a breath first fashion
detecting cycles and blocks which can be reached from several source blocks.)"">;

    static_assert(execution == ExecutionPolicy::singleThreaded || usesThreadPool(execution), "Unsupported execution policy");

    using SchedulerBase<BreadthFirst<execution, TProfiler>, execution, TProfiler>::SchedulerBase;

    void customInit() {
        /* implements Breadth-first search scheduling algorithm (https://en.wikipedia.org/wiki/Breadth-first_search)
         * 1. compute 'adjacencyList'
         * 2. determine all 'sourceBlocks' S (no incoming edges)
         * 3. initialise queue Q with S
         * 4. while Q not empty:
         *   - dequeue Block B
         *   - if B not visited:
         *     - mark visited
         *     - add B to result
         *   - for each outgoing edge from B:
         *     - if target not yet reached, enqueue target
         *
         * For more details see also:
         * [1] T. H. Cormen, C. E. Leiserson, R. L. Rivest, and C. Stein, "Introduction to Algorithms", 3rd ed., MIT Press, 2009, ch. 22.2.
         * [2] P. Morin, "Open Data Structures". [Online]. available at: https://opendatastructures.org/
         */
        using block_t                  = std::shared_ptr<BlockModel>;
        [[maybe_unused]] const auto pe = this->_profilerHandler->startCompleteEvent("breadth_first.init");

        gr::Graph                      flatGraph     = gr::graph::flatten(*this->_graph);
        const gr::graph::AdjacencyList adjacencyList = graph::computeAdjacencyList(flatGraph);
        const std::vector<block_t>     sourceBlocks  = graph::findSourceBlocks(adjacencyList);

        std::vector<block_t>        blockList;
        std::unordered_set<block_t> visited;
        std::queue<block_t>         queue;
        std::set<block_t>           reached;

        for (const auto& src : sourceBlocks) {
            if (reached.insert(src).second) {
                queue.push(src);
            }
        }

        while (!queue.empty()) {
            block_t current = queue.front();
            queue.pop();

            if (visited.insert(current).second) {
                blockList.push_back(current);
            }

            // enqueue outgoing neighbours, but only once
            if (adjacencyList.contains(current)) {
                for (const auto& edges : adjacencyList.at(current) | std::views::values) {
                    for (const auto* edge : edges) {
                        const auto& dst = edge->destinationBlock();
                        if (reached.insert(dst).second) {
                            queue.push(dst);
                        }
                    }
                }
            }
        }

        const std::size_t n_batches = usesThreadPool(execution) ? std::max(std::min(this->availableThreadCount(), blockList.size()), 1UZ) : 1UZ;

        std::lock_guard lock(this->_executionOrderMutex);
        std::lock_guard guard(this->_adoptionBlocksMutex);
        this->_adoptionBlocks.clear();
        this->_adoptionBlocks.resize(n_batches);
        this->_exitedRunners.assign(n_batches, false);
        *this->_executionOrder = detail::batchBlocks(blockList, n_batches);
    }

    // repopulate _executionOrder when restarting the graph because our graph contents may have changed while stopped
    void customReset() { customInit(); }
};

template<ExecutionPolicy execution = ExecutionPolicy::singleThreaded, profiling::ProfilerLike TProfiler = profiling::null::Profiler>
struct DepthFirst : SchedulerBase<DepthFirst<execution, TProfiler>, execution, TProfiler> {
    using Description = Doc<R""(Depth First Scheduler which traverses the graph starting from the source blocks in a depth-first manner.)"">;
    static_assert(execution == ExecutionPolicy::singleThreaded || usesThreadPool(execution), "Unsupported execution policy");

    using SchedulerBase<DepthFirst<execution, TProfiler>, execution, TProfiler>::SchedulerBase;

    void customInit() {
        /**
         * implements Depth-first search scheduling algorithm (https://en.wikipedia.org/wiki/Depth-first_search)
         * 1. compute 'adjacencyList'
         * 2. determine all `sourceBlocks' S (no incoming edges)
         * 3. initialise visited set
         * 4. for each source s in S:
         *   - recursively visit(s)
         * 5. visit(Block B):
         *   - if B visited: return
         *   - mark B visited
         *   - add B to result
         *   - for each outgoing edge from B:
         *     - recursively visit(destination)
         *
         * For more details see also:
         * [1] T. H. Cormen, C. E. Leiserson, R. L. Rivest, and C. Stein, "Introduction to Algorithms", 3rd ed., MIT Press, 2009, ch. 22.2.
         * [2] P. Morin, "Open Data Structures". [Online]. available at: https://opendatastructures.org/
         */
        using block_t                  = std::shared_ptr<BlockModel>;
        [[maybe_unused]] const auto pe = this->_profilerHandler->startCompleteEvent("depth_first.init");

        gr::Graph                  flatGraph     = gr::graph::flatten(*this->_graph);
        const graph::AdjacencyList adjacencyList = graph::computeAdjacencyList(flatGraph);
        const std::vector<block_t> sourceBlocks  = graph::findSourceBlocks(adjacencyList);

        std::vector<block_t> blockList;
        std::set<block_t>    visited;

        auto dfs = [&](this auto&& self, const block_t& node) -> void {
            if (!visited.insert(node).second) {
                return; // already visited
            }
            blockList.push_back(node);

            if (adjacencyList.contains(node)) {
                for (const auto& edges : adjacencyList.at(node) | std::views::values) {
                    for (const auto* edge : edges) {
                        self(edge->destinationBlock());
                    }
                }
            }
        };

        for (const auto& src : sourceBlocks) {
            dfs(src);
        }

        const std::size_t n_batches = usesThreadPool(execution) ? std::max(std::min(this->availableThreadCount(), blockList.size()), 1UZ) : 1UZ;

        std::lock_guard lock(this->_executionOrderMutex);
        std::lock_guard guard(this->_adoptionBlocksMutex);
        this->_adoptionBlocks.clear();
        this->_adoptionBlocks.resize(n_batches);
        this->_exitedRunners.assign(n_batches, false);
        *this->_executionOrder = detail::batchBlocks(blockList, n_batches);
    }

    // repopulate _executionOrder when restarting the graph because our graph contents may have changed while stopped
    void customReset() { customInit(); }
};

} // namespace gr::scheduler

#endif // GNURADIO_SCHEDULER_HPP
