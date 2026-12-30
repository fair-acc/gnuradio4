#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <boost/ut.hpp>

#ifndef __EMSCRIPTEN__
#include <httplib.h>
#endif

#include <build_configure.hpp>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

#include "PluginLoadingFixture.hpp"
#include "message_utils.hpp"

namespace ut = boost::ut;

namespace test {

template<typename T>
struct Scale : gr::Block<Scale<T>> {
    gr::PortIn<T>  in;
    gr::PortOut<T> out;
    T              factor = static_cast<T>(1);

    GR_MAKE_REFLECTABLE(Scale, in, out, factor);

    [[nodiscard]] constexpr T processOne(T value) const noexcept { return value * factor; }
};

template<typename T>
struct CollectSink : gr::Block<CollectSink<T>> {
    gr::PortIn<T>            in;
    std::vector<T>           samples;
    std::atomic<std::size_t> nSamples{0UZ};

    GR_MAKE_REFLECTABLE(CollectSink, in);

    void processOne(T value) {
        samples.push_back(value);
        nSamples.fetch_add(1UZ, std::memory_order_release);
    }
};

} // namespace test

namespace {

const std::string kAssetsDir  = std::string(TESTS_SOURCE_PATH) + "/assets";
const std::string kServerBase = "http://127.0.0.1:" + std::to_string(HTTP_SERVER_PORT);
const std::string kCacheDir   = gr::module::detail::assetsCacheDir() + "/asset_cache";
const bool        kSkipRemote = std::getenv("GR_TEST_DISABLE_REMOTE") != nullptr;

[[maybe_unused]] void attachScaleBlocks(gr::BlockRegistry& registry) {
    boost::ut::expect(boost::ut::fatal(registry.insert<test::Scale<double>, "=test::Scale<float64>">().has_value()));
    boost::ut::expect(boost::ut::fatal(registry.insert<test::CollectSink<double>, "=test::CollectSink<float64>">().has_value()));
}

[[nodiscard]] std::vector<std::string> blockNames(const gr::BlockRegistry& registry) {
    std::vector<std::string> names;
    for (const gr::module::InstanceEntry& entry : registry.snapshot().blocks()) {
        names.emplace_back(entry.name);
    }
    std::ranges::sort(names);
    return names;
}

[[nodiscard]] std::string errorOf(const std::expected<gr::ModuleRef, gr::Error>& attached) { return attached ? std::string() : attached.error().message; }

#ifndef __EMSCRIPTEN__
[[nodiscard]] std::string definitionInformationOf(gr::BlockModel& block, std::string_view key) {
    const auto information = block.uiConstraints().find_value("yaml_definition_information");
    const auto map         = information ? information->get_if<gr::property_map>() : std::nullopt;
    const auto field       = map ? map->find_value(key) : std::nullopt;
    return field ? std::string(field->value_or(std::string_view{})) : std::string("<missing>");
}

[[nodiscard]] std::size_t innerBlockCount(gr::BlockModel& block) {
    const gr::Graph* graph = block.graph();
    return graph != nullptr ? graph->blocks().size() : 0UZ;
}
#endif

std::filesystem::path cachePathFor(std::string_view uri) { return std::filesystem::path(kCacheDir) / gr::module::detail::uriToCacheFilename(uri); }

void clearCache() { std::filesystem::remove_all(kCacheDir); }

[[nodiscard]] std::string subGraphDefinitionText(std::string_view blockType) {
    return std::format(R"(definition_metadata:
  block_type: {}
blocks:
  - id: SUBGRAPH
    parameters:
      name: cached
    graph:
      blocks:
        - id: test::Scale<float64>
          parameters:
            name: multiplier1
      exported_ports:
        - [multiplier1, INPUT, in, in]
        - [multiplier1, OUTPUT, out, out]
)",
        blockType);
}

} // namespace

// exportedInputPorts()/exportedOutputPorts() return a nested map:
//   { blockUniqueName -> { internalPortName -> { "exportedName" -> name } } }
// This helper collects all exported port names from that structure.
std::vector<std::string> collectExportedNames(const gr::property_map& portsMap) {
    std::vector<std::string> names;
    for (const auto& [_blockName, portInfoVal] : portsMap) {
        const auto portMap = portInfoVal.get_if<gr::property_map>();
        if (!portMap) {
            continue;
        }
        for (const auto& [_internalName, exportInfoVal] : *portMap) {
            const auto exportMap = exportInfoVal.get_if<gr::property_map>();
            if (!exportMap) {
                continue;
            }
            auto it = exportMap->find("exportedName");
            if (it != exportMap->end()) {
                names.emplace_back((*it).second.value_or(std::string_view{}));
            }
        }
    }
    return names;
}

const boost::ut::suite AssetsLoadingTests = [] {
    using namespace ut;
    using namespace ut::literals;
    using namespace std::string_literals;
    using namespace std::string_view_literals;

    // ── local tests ──────────────────────────────────────────────────────────

#ifndef __EMSCRIPTEN__
    // Local files are not supported in WASM
    "a bundle takes its id, version and license from index.yaml and lists its definitions"_test = [] {
        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a");

        expect(fatal(attached.has_value())) << errorOf(attached);
        expect(eq(std::string_view((*attached)->moduleId), "gr-test-assets-a"sv)); // bundle: of root_a/index.yaml
        expect(eq(std::string_view((*attached)->version), "1.0.0"sv));             // version: of root_a/index.yaml
        expect(eq(std::string_view((*attached)->spdxLicense), "LGPL-3.0"sv));      // license: of root_a/index.yaml
        const auto snapshot = registry.snapshot();
        auto       modules  = snapshot.modules();
        const auto record   = std::ranges::find(modules, attached->get(), &gr::ModuleRecord::descriptor);
        expect(fatal(record != modules.end()));
        expect((*record).origin == gr::ModuleOrigin::yamlBundle);
        expect(blockNames(registry) == std::vector<std::string>{"MyAlphaBlock", "MyBetaBlock", "MyNestedGammaBlock"}); // block_type: of the three assets
    };

    "multiple bundles: each contributes independent definitions"_test = [] {
        gr::BlockRegistry registry;
        expect(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value());
        expect(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_b").has_value());

        expect(blockNames(registry) == std::vector<std::string>{"MyAlphaBlock", "MyBetaBlock", "MyGammaBlock", "MyNestedGammaBlock"});
    };

    "an index.yaml that cannot be used is refused with an error naming the cause, and attaches nothing"_test = [] {
        struct Case {
            std::string root;
            std::string cause;
        };
        for (const Case& refused : {Case{"nonexistent_root", "cannot read"}, Case{"root_malformed", "malformed"}, Case{"root_no_files_key", "assets"}, Case{"root_no_bundle", "bundle"}, Case{"root_no_version", "version"}}) {
            gr::BlockRegistry registry;
            const auto        attached = gr::module::attachYamlBundle(registry, kAssetsDir + "/" + refused.root);
            expect(!attached.has_value()) << refused.root;
            expect(errorOf(attached).contains(refused.cause)) << refused.root << ": " << errorOf(attached);
            expect(errorOf(attached).contains("index.yaml")) << refused.root << ": " << errorOf(attached);
            expect(eq(std::ranges::distance(registry.snapshot().modules()), 0L)) << refused.root;
        }
    };

    "the highest version of a bundle id creates its blocks until another version is pinned or it is detached"_test = [] {
        gr::BlockRegistry registry;
        attachScaleBlocks(registry);
        const auto older = gr::module::attachYamlBundle(registry, kAssetsDir + "/root_version_1_2");
        const auto newer = gr::module::attachYamlBundle(registry, kAssetsDir + "/root_version_1_10");
        expect(fatal(older.has_value() && newer.has_value())) << errorOf(older) << errorOf(newer);
        const auto innerBlocksOfCreated = [&registry] {
            auto block = registry.create("MyAlphaBlock", {});
            expect(fatal(block.has_value()));
            return innerBlockCount(**block);
        };

        expect(eq(innerBlockCount(**registry.create("MyAlphaBlock", {})), 3UZ)) << "1.10.0 outranks 1.2.0 numerically";
        expect(registry.pin("gr-test-assets-versioned", "1.2.0").has_value());
        expect(eq(innerBlocksOfCreated(), 2UZ)) << "pinned 1.2.0";

        gr::BlockRegistry detached;
        attachScaleBlocks(detached);
        expect(gr::module::attachYamlBundle(detached, kAssetsDir + "/root_version_1_2").has_value());
        const auto highest = gr::module::attachYamlBundle(detached, kAssetsDir + "/root_version_1_10");
        expect(fatal(highest.has_value()));
        expect(detached.detach(**highest).has_value());
        expect(eq(innerBlockCount(**detached.create("MyAlphaBlock", {})), 2UZ)) << "1.2.0 once 1.10.0 is detached";
    };

    "a definition whose inner block type is not attached fails to create, naming that type"_test = [] {
        gr::BlockRegistry registry;
        expect(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value());

        const auto created = registry.create("MyAlphaBlock", {});
        expect(!created.has_value());
        expect(!created.has_value() && created.error().message.contains("test::Scale<float64>")) << (created ? std::string() : created.error().message);
    };

    // The definition embeds a SUBGRAPH with two chained multiply blocks whose exported ports are named 'in' and 'out'.
    "create: a YAML definition creates a composite block with exported ports"_test = [] {
        gr::BlockRegistry registry;
        attachScaleBlocks(registry);
        expect(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value());

        auto created = registry.create("MyAlphaBlock", {});
        expect(fatal(created.has_value())) << (created ? std::string() : created.error().message);
        const std::shared_ptr<gr::BlockModel> block = *created;

        const auto yamlMetaVal = block->uiConstraints().find_value("yaml_definition_information");
        expect(fatal(yamlMetaVal.has_value())) << "yaml_definition_information must be present";
        const auto yamlMeta = yamlMetaVal->get_if<gr::property_map>();
        expect(fatal(yamlMeta.has_value())) << "yaml_definition_information must be a map";
        expect(eq(definitionInformationOf(*block, "BLOCK_TYPE"), "MyAlphaBlock"s));
        expect(eq(definitionInformationOf(*block, "PLUGIN_NAME"), "gr-test-assets-a"s)) << "the bundle id";
        expect(eq(definitionInformationOf(*block, "PLUGIN_VERSION"), "1.0.0"s)) << "the bundle version";
        expect(yamlMeta->find_value("BLOCK_DEFINITION").has_value() && yamlMeta->find_value("BLOCK_DEFINITION")->is_map()) << "BLOCK_DEFINITION must be a map";

        const auto inputNames  = collectExportedNames(block->exportedInputPorts());
        const auto outputNames = collectExportedNames(block->exportedOutputPorts());
        expect(eq(inputNames.size(), 1uz)) << "expected one exported input port";
        expect(eq(outputNames.size(), 1uz)) << "expected one exported output port";
        expect(std::ranges::find(inputNames, "in") != inputNames.end()) << "exported input port must be named 'in'";
        expect(std::ranges::find(outputNames, "out") != outputNames.end()) << "exported output port must be named 'out'";
    };

    "a bundle entry of requires is met by the attached bundle, and saving its blocks writes no requires entry"_test = [] {
        gr::BlockRegistry registry;
        attachScaleBlocks(registry);
        expect(fatal(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value()));
        const auto yaml = [](std::string_view range) { return std::format("requires:\n  - bundle: gr-test-assets-a\n    version: \"{}\"\nblocks:\n  - id: MyAlphaBlock\n    parameters:\n      name: alpha\nconnections: []\n", range); };

        const auto graph = gr::loadGrc(yaml(">=1.0.0 <2"), registry);
        expect(fatal(graph.has_value())) << [&] { return graph ? std::string() : graph.error().message; };
        const auto refused = gr::loadGrc(yaml(">=2"), registry);
        expect(!refused.has_value());
        expect(eq(refused ? std::string() : refused.error().message, "requires[0] bundle 'gr-test-assets-a' \">=2\": attached versions 1.0.0 are outside the range"s));

        const std::string saved = gr::saveGrc(**graph, registry);
        const auto        map   = gr::pmt::yaml::deserialize(saved);
        expect(fatal(map.has_value()));
        expect(saved.contains("SUBGRAPH")) << "the bundle block is exported inline";
        expect(!map->contains("requires")) << "neither the bundle nor its built-in inner blocks are listed";
    };

    "nested sub-graph: gamma wraps alpha, both sub-graphs are created"_test = [] {
        gr::BlockRegistry registry;
        attachScaleBlocks(registry);
        expect(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value());

        auto created = registry.create("MyNestedGammaBlock", {});
        expect(fatal(created.has_value())) << (created ? std::string() : created.error().message);
        const std::shared_ptr<gr::BlockModel> block = *created;

        // The outer composite (gamma) must expose the forwarded alpha ports.
        const auto inputNames  = collectExportedNames(block->exportedInputPorts());
        const auto outputNames = collectExportedNames(block->exportedOutputPorts());
        expect(eq(inputNames.size(), 1uz)) << "nested gamma must have one exported input port";
        expect(eq(outputNames.size(), 1uz)) << "nested gamma must have one exported output port";
        expect(std::ranges::find(inputNames, "in") != inputNames.end()) << "exported input must be named 'in'";
        expect(std::ranges::find(outputNames, "out") != outputNames.end()) << "exported output must be named 'out'";

        // The outer sub-graph's internal graph must contain one block (the alpha instance).
        auto* graph = block->graph();
        expect(fatal(graph != nullptr)) << "nested gamma must expose an inner graph";
        expect(fatal(eq(graph->blocks().size(), 1uz))) << "inner graph must contain exactly one block (alpha_inner)";
        // The inner block is itself a sub-graph (MyAlphaBlock) with two chained multiply blocks.
        auto* innerGraph = graph->blocks().front()->graph();
        expect(fatal(innerGraph != nullptr)) << "alpha_inner must itself be a sub-graph";
        expect(eq(innerGraph->blocks().size(), 2uz)) << "alpha inner graph must contain two multiply blocks";
        expect(definitionInformationOf(*block, "BLOCK_DEFINITION_UPDATED_INFO").empty()) << "gamma embeds the version of alpha it is attached with";
    };

    // A stale version in yaml_definition_information must not prevent creation,
    // but the mismatch is recorded in BLOCK_DEFINITION_UPDATED_INFO.
    "nested sub-graph: stale embedded version records mismatch in BLOCK_DEFINITION_UPDATED_INFO"_test = [] {
        gr::BlockRegistry registry;
        attachScaleBlocks(registry);
        expect(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value());
        expect(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_stale").has_value());

        auto created = registry.create("MyStaleGammaBlock", {});
        expect(fatal(created.has_value())) << "creation must succeed even with a version mismatch: " << (created ? std::string() : created.error().message);

        const std::string updatedInfo = definitionInformationOf(**created, "BLOCK_DEFINITION_UPDATED_INFO");
        expect(updatedInfo.contains("MyAlphaBlock")) << "message must name the mismatched block: " << updatedInfo;
        expect(updatedInfo.contains("1.0.0")) << "message must include the version of the bundle holding the inner block: " << updatedInfo; // version: of root_a/index.yaml
        expect(updatedInfo.contains("1970-01-01")) << "message must include the embedded version: " << updatedInfo;                         // PLUGIN_VERSION of root_stale
    };
#endif

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__)
    "a flow graph using a YAML-defined block delivers the input scaled by the product of its factors"_test = [] {
        constexpr std::string_view kGrc = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: source
      event_count: !!uint32 10
  - id: MyAlphaBlock
    parameters:
      name: alpha
  - id: test::CollectSink<float64>
    parameters:
      name: sink
connections:
  - [source, out, alpha, in]
  - [alpha, out, sink, in]
)";
        gr::BlockRegistry          registry;
        attachScaleBlocks(registry);
        const auto source = gr::module::attachFile(registry, gr::testing::pluginPath("GoodBasePlugin"));
        expect(fatal(source.has_value())) << errorOf(source);
        expect(fatal(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value()));

        auto graph = gr::loadGrc(kGrc, registry);
        expect(fatal(graph.has_value())) << [&] { return graph ? std::string() : graph.error().message; };
        gr::scheduler::Simple<> scheduler;
        expect(fatal(scheduler.exchange(std::move(*graph)).has_value()));
        test::CollectSink<double>* sink = nullptr;
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(scheduler.graph(), [&sink](const std::shared_ptr<gr::BlockModel>& block) {
            if (block->name() == "sink") {
                sink = static_cast<test::CollectSink<double>*>(block->raw());
            }
        });
        expect(fatal(sink != nullptr));

        // the scheduler is stopped explicitly: a sub-graph in a flow graph does not report DONE when its source finishes
        auto       schedulerThread            = gr::test::thread_pool::executeScheduler("qa_SubGraphAssets::grc", scheduler);
        const auto stopAndJoinSchedulerThread = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThread);
        expect(fatal(gr::testing::awaitCondition(scheduler, [&sink] { return sink->nSamples.load(std::memory_order_acquire) >= 10UZ; }))) << "ten samples must reach the sink";
        scheduler.requestStop();
        std::ignore = schedulerThread.get();

        constexpr double          kFactorProduct = 2.0 * 3.0; // factor: of multiplier1 and multiplier2 in root_a/block_alpha.yaml
        const std::vector<double> expected{1. * kFactorProduct, 2. * kFactorProduct, 3. * kFactorProduct, 4. * kFactorProduct, 5. * kFactorProduct, 6. * kFactorProduct, 7. * kFactorProduct, 8. * kFactorProduct, 9. * kFactorProduct, 10. * kFactorProduct};
        const std::vector<double> delivered(sink->samples.begin(), sink->samples.begin() + 10);
        expect(delivered == expected);
    };
#endif

    // ── remote tests (server started by CMake fixture) ────────────────────────

    "remote: bundles are loaded via http from root_a and root_b"_test = [] {
        if (kSkipRemote) {
            return;
        }
        clearCache();
        gr::BlockRegistry registry;
        const auto        fromA = gr::module::attachYamlBundle(registry, kServerBase + "/root_a");
        expect(fatal(fromA.has_value())) << errorOf(fromA);
        expect(eq(std::string_view((*fromA)->moduleId), "gr-test-assets-a"sv));
        expect(blockNames(registry) == std::vector<std::string>{"MyAlphaBlock", "MyBetaBlock", "MyNestedGammaBlock"});

        expect(gr::module::attachYamlBundle(registry, kServerBase + "/root_b").has_value());
        expect(blockNames(registry) == std::vector<std::string>{"MyAlphaBlock", "MyBetaBlock", "MyGammaBlock", "MyNestedGammaBlock"});
    };

    "remote missing index.yaml: an error, nothing attached"_test = [] {
        if (kSkipRemote) {
            return;
        }
        clearCache();
        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachYamlBundle(registry, kServerBase + "/nonexistent_root");
        expect(!attached.has_value());
        expect(errorOf(attached).contains("index.yaml")) << errorOf(attached);
        expect(eq(std::ranges::distance(registry.snapshot().modules()), 0L));
    };

    // ── cache tests ───────────────────────────────────────────────────────────

    "cache: loading remote asset creates a cache file"_test = [] {
        if (kSkipRemote) {
            return;
        }
        clearCache();
        const std::string blockUri = kServerBase + "/root_cache/block_delta.yaml";

        gr::BlockRegistry registry;
        expect(gr::module::attachYamlBundle(registry, kServerBase + "/root_cache").has_value());

        expect(registry.contains("MyDeltaBlock"));
        expect(std::filesystem::exists(cachePathFor(blockUri)));
    };

    "cache: fresh cache is used instead of remote"_test = [] {
        if (kSkipRemote) {
            return;
        }
        clearCache();
        const std::string blockUri = kServerBase + "/root_cache/block_delta.yaml";

        // First load: populates cache.
        {
            gr::BlockRegistry first;
            expect(gr::module::attachYamlBundle(first, kServerBase + "/root_cache").has_value());
            expect(std::filesystem::exists(cachePathFor(blockUri)));
        }

        // Overwrite the cache file with a distinguishable block type, then set
        // its mtime to "now" (well after the 2020-06-15 modified stamp in index.yaml)
        // so that the cache is considered fresh on the next load.
        const auto cachePath = cachePathFor(blockUri);
        {
            std::ofstream f(cachePath);
            f << subGraphDefinitionText("CachedDeltaBlock");
        }
        std::filesystem::last_write_time(cachePath, std::filesystem::file_time_type::clock::now());

        gr::BlockRegistry registry;
        expect(gr::module::attachYamlBundle(registry, kServerBase + "/root_cache").has_value());

        // Should have read from cache, not remote.
        expect(registry.contains("CachedDeltaBlock"));
        expect(!registry.contains("MyDeltaBlock"));
    };

    "cache: stale cache is refreshed from remote"_test = [] {
        if (kSkipRemote) {
            return;
        }
        clearCache();
        const std::string blockUri = kServerBase + "/root_cache/block_delta.yaml";

        // Pre-seed cache with stale content.
        std::filesystem::create_directories(kCacheDir);
        const auto cachePath = cachePathFor(blockUri);
        {
            std::ofstream f(cachePath);
            f << subGraphDefinitionText("StaleBlock");
        }

        // Recommended portable version:
        std::chrono::sys_days sys_tp = std::chrono::year{2019} / std::chrono::January / std::chrono::day{1};

        // Convert sys_days → file_time_type without clock_cast
        auto staleTime = std::chrono::file_clock::from_sys(sys_tp);

        std::filesystem::last_write_time(cachePath, staleTime);

        gr::BlockRegistry registry;
        expect(gr::module::attachYamlBundle(registry, kServerBase + "/root_cache").has_value());

        // Stale cache should have been ignored; remote content loaded.
        expect(registry.contains("MyDeltaBlock"));
        expect(!registry.contains("StaleBlock"));
        // Cache should now be refreshed (mtime updated).
        expect(std::filesystem::last_write_time(cachePath) > staleTime);
    };
};

// needs a worker thread that reaches RUNNING, which this binary does not offer on Emscripten
#if !defined(__EMSCRIPTEN__)
struct IdleSource : gr::Block<IdleSource> {
    using Description = gr::Doc<"keeps a scheduler running, and serving messages, without producing samples">;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(IdleSource, out);

    gr::work::Status processBulk(gr::OutputSpanLike auto& output) noexcept {
        output.publish(0UZ);
        return gr::work::Status::OK;
    }
};

struct IdleSink : gr::Block<IdleSink> {
    using Description = gr::Doc<"consumes nothing, so its idle source upstream never finishes">;
    gr::PortIn<float> in;

    GR_MAKE_REFLECTABLE(IdleSink, in);

    gr::work::Status processBulk(gr::InputSpanLike auto& input) noexcept {
        std::ignore = input.consume(0UZ);
        return gr::work::Status::OK;
    }
};

[[nodiscard]] bool emplaceIdleSourceAndSink(gr::Graph& graph) { return graph.connect<"out", "in">(graph.emplaceBlock<IdleSource>(), graph.emplaceBlock<IdleSink>()).has_value(); }

const boost::ut::suite EmplaceBlockFromYamlAssetTests = [] {
    using namespace ut;
    using namespace ut::literals;
    using namespace std::string_literals;
    using namespace gr;
    using namespace gr::testing;
    using enum gr::message::Command;

    "kEmplaceBlock with YAML-defined block type creates a composite block"_test = [] {
        gr::BlockRegistry registry;
        attachScaleBlocks(registry);
        expect(fatal(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value()));

        gr::Graph graph;
        expect(emplaceIdleSourceAndSink(graph)) << fatal;
        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreadedBlocking> scheduler;
        scheduler.attachBlockRegistry(registry);
        if (auto ret = scheduler.exchange(std::move(graph)); !ret) {
            expect(fatal(false)) << std::format("failed to init scheduler: {}", ret.error());
            return;
        }

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThread            = gr::test::thread_pool::executeScheduler("qa_SubGraphAssets::emplace", scheduler);
        const auto stopAndJoinSchedulerThread = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThread);
        expect(awaitCondition(scheduler, [&] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler must reach RUNNING";

        // valid to access blocks() here because we have not sent the message yet and scheduler does not modify the graph in this case
        const std::size_t blocksBefore = scheduler.graph().blocks().size();

        auto reply = sendAndWaitForReply<Set>(toScheduler, fromScheduler, scheduler.unique_name, scheduler::property::kEmplaceBlock, //
            property_map{{gr::message::key::kType, "MyAlphaBlock"s}, {gr::message::key::kProperties, property_map{}}},               //
            [](const Message& msg) { return gr::message::endpoint(msg) == scheduler::property::kBlockEmplaced; });

        expect(reply.has_value()) << "kEmplaceBlock must succeed";
        // valid to access blocks() here because we waited to receive the message, indicating the scheduler is done modifying the graph
        expect(eq(scheduler.graph().blocks().size(), blocksBefore + 1UZ)) << "exactly one new block must be added";

        if (reply && gr::message::data(*reply).has_value()) {
            const gr::ValueMapView data = gr::message::data(*reply).value();
            expect(data.contains("id")) << "reply must contain id field";
        }

        scheduler.requestStop();
        std::ignore = schedulerThread.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
    };

    "kEmplaceBlock with YAML-defined block type has exported ports"_test = [] {
        gr::BlockRegistry registry;
        attachScaleBlocks(registry);
        expect(fatal(gr::module::attachYamlBundle(registry, kAssetsDir + "/root_a").has_value()));

        gr::Graph graph;
        expect(emplaceIdleSourceAndSink(graph)) << fatal;
        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> scheduler;
        scheduler.attachBlockRegistry(registry);
        if (auto ret = scheduler.exchange(std::move(graph)); !ret) {
            expect(fatal(false)) << std::format("failed to init scheduler: {}", ret.error());
            return;
        }

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());

        auto       schedulerThread            = gr::test::thread_pool::executeScheduler("qa_SubGraphAssets::ports", scheduler);
        const auto stopAndJoinSchedulerThread = gr::test::thread_pool::stopAndJoinAtExit(scheduler, schedulerThread);
        expect(awaitCondition(scheduler, [&] { return scheduler.state() == lifecycle::State::RUNNING; })) << "scheduler must reach RUNNING";

        auto reply = sendAndWaitForReply<Set>(toScheduler, fromScheduler, scheduler.unique_name, scheduler::property::kEmplaceBlock, //
            property_map{{gr::message::key::kType, "MyAlphaBlock"s}, {gr::message::key::kProperties, property_map{}}},               //
            [](const Message& msg) { return gr::message::endpoint(msg) == scheduler::property::kBlockEmplaced; });

        expect(reply.has_value()) << fatal << "kEmplaceBlock must succeed";
        if (reply && gr::message::data(*reply).has_value()) {
            const gr::ValueMapView data               = gr::message::data(*reply).value();
            const auto             newBlockUniqueName = gr::test::getValueOrFail<std::string>(data.find_value("unique_name").value());
            // valid to access blocks() here because we waited for the reply to emplaceblock above, so graph modifying operations are done happening on the scheduler thread
            const auto& blocks = scheduler.graph().blocks();
            auto        it     = std::ranges::find_if(blocks, [&](const auto& b) { return b->uniqueName() == newBlockUniqueName; });
            expect(it != blocks.end()) << "emplaced block must be in graph";
            if (it != blocks.end()) {
                const auto inputNames  = collectExportedNames((*it)->exportedInputPorts());
                const auto outputNames = collectExportedNames((*it)->exportedOutputPorts());
                expect(eq(inputNames.size(), 1UZ)) << "must have one exported input port";
                expect(eq(outputNames.size(), 1UZ)) << "must have one exported output port";
                expect(std::ranges::find(inputNames, "in") != inputNames.end()) << "exported input must be 'in'";
                expect(std::ranges::find(outputNames, "out") != outputNames.end()) << "exported output must be 'out'";
            }
        }

        scheduler.requestStop();
        std::ignore = schedulerThread.get();
        expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
    };
};
#endif

const boost::ut::suite<"plugin cache timestamps"> cacheTimestampTests = [] {
    using namespace boost::ut;

    "a cached file's timestamp is read as UTC seconds, and text off its layout is refused"_test = [] {
        const auto parsed = gr::module::detail::parseTimestamp("2024-02-29-13:45:30");
        expect(parsed.has_value() && parsed->time_since_epoch().count() == 1'709'214'330) << "date -u -d '2024-02-29 13:45:30' +%s";
        expect(!gr::module::detail::parseTimestamp("2024-02-29 13:45:30").has_value());
        expect(!gr::module::detail::parseTimestamp("2024-2-29-13:45:30").has_value()) << "two digits per field";
        expect(!gr::module::detail::parseTimestamp("2023-02-29-13:45:30").has_value()) << "2023 is no leap year";
        expect(!gr::module::detail::parseTimestamp("2024-02-29-24:00:00").has_value());
        expect(!gr::module::detail::parseTimestamp("").has_value());
    };
};

int main() {
#ifndef __EMSCRIPTEN__
    httplib::Server httpServer;
    httpServer.set_mount_point("/", kAssetsDir);
    auto serverThread = std::thread([&httpServer] { httpServer.listen("127.0.0.1", HTTP_SERVER_PORT); });
    httpServer.wait_until_ready();
#else
    // Poll the pre-js HTTP server until a known asset responds. This replaces a
    // blind sleep; Node's http.createServer().listen(...) has no synchronous
    // ready signal, so probing is the only deterministic option here.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < deadline) {
        if (auto reader = gr::algorithm::fileio::readAsync(kServerBase + "/root_a/index.yaml"); reader) {
            if (auto bytes = reader->get(); bytes && !bytes->empty()) {
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
#endif

    const int result = boost::ut::cfg<boost::ut::override>.run();

#ifndef __EMSCRIPTEN__
    httpServer.stop();
    serverThread.join();
#endif
    return result;
}
