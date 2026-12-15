#include "PluginLoadingFixture.hpp"
#include "plugins/lifetime_process_objects.hpp"

#include <atomic>
#include <format>

#include <dlfcn.h>

#include <boost/ut.hpp>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/SchedulerModel.hpp>

#if defined(__SANITIZE_ADDRESS__)
inline constexpr bool kAddressSanitizer = true; // interposes dlclose itself
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
inline constexpr bool kAddressSanitizer = true;
#else
inline constexpr bool kAddressSanitizer = false;
#endif
#else
inline constexpr bool kAddressSanitizer = false;
#endif

namespace {

std::atomic<int> gCloseCalls{0};

int (*realDlclose())(void*) {
    using Close              = int (*)(void*);
    static const Close close = reinterpret_cast<Close>(dlsym(RTLD_NEXT, "dlclose"));
    return close;
}

} // namespace

// the ground truth of how often gnuradio-core closed a library: the test executable's dlclose shadows libc's for the statically linked core
extern "C" [[gnu::visibility("default")]] int dlclose(void* handle) {
    gCloseCalls.fetch_add(1, std::memory_order_relaxed);
    return realDlclose()(handle);
}

namespace {

constexpr std::string_view kProbe = "lifetime::Probe";

[[nodiscard]] bool isMapped(std::string_view path) {
    void* const handle = dlopen(std::string(path).c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
        return false;
    }
    realDlclose()(handle);
    return true;
}

[[nodiscard]] int closesSince(int before) { return gCloseCalls.load(std::memory_order_relaxed) - before; }

void expectStillMapped(std::string_view path, int before) {
    using namespace boost::ut;
    if constexpr (!kAddressSanitizer) {
        expect(eq(closesSince(before), 0)) << "dlclose calls for " << path;
    }
    expect(isMapped(path)) << path << " is not mapped";
}

[[nodiscard]] const gr::module::Descriptor* attach(gr::BlockRegistry& registry, std::string_view path) {
    using namespace boost::ut;
    const auto attached = gr::module::attachFile(registry, path);
    expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
    expect(fatal(*attached != nullptr));
    return attached->get(); // the registry slot keeps the module
}

[[nodiscard]] std::shared_ptr<gr::BlockModel> createProbe(const gr::BlockRegistry& registry) {
    using namespace boost::ut;
    auto created = registry.create(kProbe, {});
    expect(fatal(created.has_value())) << [&] { return created ? std::string() : created.error().message; };
    return *created;
}

[[nodiscard]] std::string versionOf(gr::BlockModel& block) { // settings are active once the block is initialised
    if (block.state() == gr::lifecycle::State::IDLE) {
        block.init(std::make_shared<gr::Sequence>(), gr::thread_pool::kDefaultIoPoolId);
    }
    const std::optional<gr::Value> version = block.settings().get("module_version");
    return version ? version->value_or(std::string("<not a string>")) : std::string("<missing>");
}

struct CoreSink : gr::Block<CoreSink> {
    gr::PortIn<float> in;
    GR_MAKE_REFLECTABLE(CoreSink, in);
    void processOne(float) noexcept {}
};

struct CoreSource : gr::Block<CoreSource> {
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(CoreSource, out);
    [[nodiscard]] float processOne() noexcept { return 0.f; }
};

void wire(gr::Graph& graph, const std::shared_ptr<gr::BlockModel>& source, const std::shared_ptr<gr::BlockModel>& sink, std::string_view sinkPort, std::string_view sourcePort = "out") {
    using namespace boost::ut;
    expect(fatal(graph.connect(source, gr::PortDefinition(std::string(sourcePort)), sink, gr::PortDefinition(std::string(sinkPort))).has_value()));
    expect(fatal(graph.connectPendingEdges()));
}

template<typename TFunction>
auto callInMappedPlugin(std::string_view path, const char* symbol, auto&&... args) {
    using namespace boost::ut;
    void* const handle = dlopen(std::string(path).c_str(), RTLD_NOW | RTLD_NOLOAD);
    expect(fatal(handle != nullptr)) << path << " is not mapped";
    const auto function = reinterpret_cast<TFunction*>(dlsym(handle, symbol));
    expect(fatal(function != nullptr)) << symbol;
    const gr::on_scope_exit closeHandle{[handle] { realDlclose()(handle); }};
    return function(args...);
}

[[nodiscard]] std::array<const void*, lifetime::kProcessObjectCount> processObjectsOfPlugin(std::string_view path) {
    std::array<const void*, lifetime::kProcessObjectCount> objects{};
    callInMappedPlugin<void(const void**)>(path, "gr_lifetime_process_objects", objects.data());
    return objects;
}

struct CapturingBackend : gr::log::Backend {
    std::vector<std::string> texts;
    bool                     publish(const gr::log::LogRecord& record) noexcept override {
        texts.emplace_back(record.text, record.textLength);
        return true;
    }
};

const std::string kV1       = LIFETIME_PLUGIN_V1_PATH;
const std::string kV2       = LIFETIME_PLUGIN_V2_PATH;
const std::string kProvider = LIFETIME_PLUGIN_PROVIDER_PATH;

} // namespace

const boost::ut::suite<"module lifetime"> tests = [] {
    using namespace boost::ut;

    "a block outlives the detach of its module and still works"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry registry;
        const auto*       descriptor = attach(registry, kV1);
        auto              block      = createProbe(registry);

        expect(registry.detach(*descriptor).has_value());
        expect(!registry.contains(kProbe));
        expect(isMapped(kV1)) << "a plugin file stays mapped";
        expect(eq(closesSince(before), 0));
        expect(eq(versionOf(*block), std::string("1.0.0")));

        block.reset();
        expectStillMapped(kV1, before);
    };

    "one file attached to two registries is opened once and stays mapped after both detaches and all their blocks"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry first;
        gr::BlockRegistry second;
        const auto*       descriptorFirst  = attach(first, kV1);
        const auto*       descriptorSecond = attach(second, kV1);
        expect(descriptorFirst == descriptorSecond) << "one open file";
        auto blockFirst  = createProbe(first);
        auto blockSecond = createProbe(second);

        expect(first.detach(*descriptorFirst).has_value());
        expect(second.detach(*descriptorSecond).has_value());
        blockFirst.reset();
        expect(eq(closesSince(before), 0));
        expect(isMapped(kV1));

        blockSecond.reset();
        expectStillMapped(kV1, before);
    };

    "a newer version attached while an older block lives creates its blocks from the newer one"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry registry;
        const auto*       older    = attach(registry, kV1);
        auto              oldBlock = createProbe(registry);
        const auto*       newer    = attach(registry, kV2);
        auto              newBlock = createProbe(registry);

        expect(eq(versionOf(*newBlock), std::string("2.0.0")));
        expect(eq(versionOf(*oldBlock), std::string("1.0.0"))) << "the old block keeps its code";
        expect(registry.detach(*older).has_value());
        expect(eq(closesSince(before), 0));

        oldBlock.reset();
        expectStillMapped(kV1, before);
        expect(isMapped(kV2)) << "the newer version is attached";
        expect(eq(versionOf(*newBlock), std::string("2.0.0")));

        expect(registry.detach(*newer).has_value());
        newBlock.reset();
        expectStillMapped(kV2, before);
    };

    "a requires range below the newest attached version, pinned, creates the blocks of the older version"_test = [] {
        gr::BlockRegistry registry;
        std::ignore                           = attach(registry, kV1);
        std::ignore                           = attach(registry, kV2);
        constexpr std::string_view kGraphYaml = R"(
requires:
  - module: lifetime
    version: "<2"
blocks:
  - id: lifetime::Probe
    parameters:
      name: probe
connections: []
)";
        expect(!gr::loadGrc(kGraphYaml, registry).has_value()) << "the visible version 2.0.0 is outside the range";
        expect(fatal(registry.pin("lifetime", "1.0.0").has_value()));
        const auto graph = gr::loadGrc(kGraphYaml, registry);
        expect(fatal(graph.has_value())) << [&] { return graph ? std::string() : graph.error().message; };
        expect(fatal(eq((*graph)->blocks().size(), 1UZ)));
        expect(eq(versionOf(*(*graph)->blocks().front()), std::string("1.0.0")));
    };

    "a module attached again after its detach is served from the same mapped file"_test = [] {
        const int                     before          = gCloseCalls.load();
        const gr::module::Descriptor* firstDescriptor = nullptr;
        gr::BlockRegistry             registry;
        for (int round = 1; round <= 2; ++round) {
            const auto* descriptor = attach(registry, kV1);
            if (round == 1) {
                firstDescriptor = descriptor;
            }
            expect(descriptor == firstDescriptor) << "the open file is reused";
            auto block = createProbe(registry);
            expect(eq(versionOf(*block), std::string("1.0.0"))) << "round " << round;
            expect(registry.detach(*descriptor).has_value());
            expect(!registry.contains(kProbe));
            block.reset();
            expectStillMapped(kV1, before);
        }
    };

    "the host and two plugin files see one pool manager, watchdog, ring allocator, device registries and log backend"_test = [] {
        gr::BlockRegistry registry;
        const auto*       first  = attach(registry, kV1);
        const auto*       second = attach(registry, kV2);

        const auto hostObjects = lifetime::processObjects();
        expect(std::ranges::equal(processObjectsOfPlugin(kV1), hostObjects)) << "version 1 shares the host's objects";
        expect(std::ranges::equal(processObjectsOfPlugin(kV2), hostObjects)) << "version 2 shares the host's objects";

        expect(registry.detach(*first).has_value());
        expect(registry.detach(*second).has_value());
    };

    "a compute provider registered by a plugin is found by the host's registry"_test = [] {
        gr::BlockRegistry registry;
        const auto*       descriptor = attach(registry, kProvider);

        expect(gr::ComputeRegistry::instance().tryResolve(gr::ComputeDomain::parse("host:lifetime")) == std::pmr::new_delete_resource());
        expect(registry.detach(*descriptor).has_value());
    };

    "a log backend installed by the host receives a line logged from plugin code"_test = [] {
        gr::BlockRegistry       registry;
        const auto*             descriptor = attach(registry, kV1);
        CapturingBackend        backend;
        gr::log::Backend* const previous = gr::log::setBackend(&backend);

        callInMappedPlugin<void()>(kV1, "gr_lifetime_log_line");
        std::ignore = gr::log::setBackend(previous);

        expect(eq(backend.texts.size(), 1UZ));
        expect(!backend.texts.empty() && backend.texts.front() == "a line logged from plugin code");
        expect(registry.detach(*descriptor).has_value());
    };

    "a graph and a block of a plugin get unique names and ids distinct from the host's"_test = [] {
        gr::BlockRegistry registry;
        const auto*       descriptor = attach(registry, kV1);
        gr::Graph         hostGraph;
        const auto        hostSink = *gr::graph::findBlock(hostGraph, hostGraph.emplaceBlock<CoreSink>());
        auto              probe    = createProbe(registry);
        const std::string probeName(probe->uniqueName());
        hostGraph.addBlock(probe);

        const std::size_t pluginGraphId = callInMappedPlugin<std::size_t()>(kV1, "gr_lifetime_new_graph_unique_id");
        expect(pluginGraphId != hostGraph.unique_id.value()) << "the plugin's graph has its own id";

        expect(hostSink->uniqueName() != probeName);
        expect(probeName != hostGraph.unique_name.value());
        const auto found = gr::graph::findBlock(hostGraph, probeName);
        expect(fatal(found.has_value()));
        expect(found->get() == probe.get()) << "the plugin's name finds the plugin's block";
        expect(registry.detach(*descriptor).has_value());

        expect(hostGraph.removeBlockByName(probeName).has_value());
        expect(gr::graph::findBlock(hostGraph, hostSink->uniqueName())->get() == hostSink.get()) << "the host block is left";
    };

    "a plain block library is never closed"_test = [] {
        const int before = gCloseCalls.load();
        {
            gr::BlockRegistry registry;
            const auto        attached = gr::module::attachFile(registry, PLAIN_BLOCKLIB_PATH);
            expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
            expect(*attached == nullptr) << "a plain block library has no module";
            expect(fatal(gr::module::attachFile(registry, PLAIN_BLOCKLIB_PATH).has_value())) << "the second attach reuses it";
        }
        expect(gr::globalBlockRegistry().contains("gr::basic::SignalGenerator<float32>")) << "the library attached itself";
        expect(isMapped(PLAIN_BLOCKLIB_PATH));
        expect(eq(closesSince(before), 0));
    };

    "an Error created in a module names its file after the module's detach and the release of its last block"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry registry;
        const auto*       descriptor = attach(registry, kV1);
        auto              block      = createProbe(registry);
        block->init(std::make_shared<gr::Sequence>(), gr::thread_pool::kDefaultIoPoolId);
        const std::expected<void, gr::Error> started = block->changeStateTo(gr::lifecycle::State::RUNNING);
        expect(fatal(!started.has_value())) << "the probe's start() fails";
        const gr::Error error = started.error();

        expect(error.location().contains("lifetime_plugin.cpp")) << error.location();
        expect(std::format("{}", error).contains("lifetime_plugin.cpp"));

        expect(registry.detach(*descriptor).has_value());
        block.reset();
        expectStillMapped(kV1, before);
        expect(error.location().contains("lifetime_plugin.cpp")) << error.location();
        expect(error.message.contains("started a lifetime probe")) << "the message is the Error's own string";
    };

    "an exported output that also feeds a block inside the sub-graph is unexported once the parent edge is gone"_test = [] {
        gr::Graph         parent;
        auto              inner     = std::make_shared<gr::GraphWrapper<gr::Graph>>();
        const auto        source    = *gr::graph::findBlock(*inner->graph(), inner->graph()->emplaceBlock<CoreSource>());
        const auto        innerSink = *gr::graph::findBlock(*inner->graph(), inner->graph()->emplaceBlock<CoreSink>());
        const std::string name(source->uniqueName());
        wire(*inner->graph(), source, innerSink, "in");
        expect(fatal(inner->exportPort(true, name, gr::PortDirection::OUTPUT, "out", "outExp").has_value()));
        expect(inner->exportPort(false, name, gr::PortDirection::OUTPUT, "out", {}).has_value()) << "no parent edge yet";
        expect(fatal(inner->exportPort(true, name, gr::PortDirection::OUTPUT, "out", "outExp").has_value()));
        parent.addBlock(inner);
        const auto outerSink = *gr::graph::findBlock(parent, parent.emplaceBlock<CoreSink>());
        wire(parent, inner, outerSink, "in", "outExp");

        expect(!inner->exportPort(false, name, gr::PortDirection::OUTPUT, "out", {}).has_value());
        expect(parent.removeEdgeBySourceAndDestinationPorts(inner->uniqueName(), "outExp", outerSink->uniqueName(), "in").has_value());
        expect(inner->exportPort(false, name, gr::PortDirection::OUTPUT, "out", {}).has_value());
        expect(innerSink->dynamicInputPort(gr::PortDefinition("in")).value()->isConnected());
        expect(inner->graph()->removeBlockByName(name).has_value());
    };
};

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
