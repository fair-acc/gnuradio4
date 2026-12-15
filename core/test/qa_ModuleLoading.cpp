#include "PluginLoadingFixture.hpp"

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#ifndef __EMSCRIPTEN__
#include <gnuradio-4.0/SharedLibrary.hpp>
#endif

#include <algorithm>
#include <filesystem>
#include <unistd.h>

#include <boost/ut.hpp>

namespace test {

template<typename T>
struct CollectSink : gr::Block<CollectSink<T>> {
    gr::PortIn<T>  in;
    std::vector<T> samples;

    GR_MAKE_REFLECTABLE(CollectSink, in);

    void processOne(T value) { samples.push_back(value); }
};

} // namespace test

namespace {
struct LoadedModule : gr::testing::SequentialLoad {
    LoadedModule() {
        boost::ut::expect(registry.insert<test::CollectSink<double>, "=test::CollectSink<float64>">().has_value());
        loadSequentially({gr::testing::pluginPath("GoodBasePlugin")});
    }
};
} // namespace

const boost::ut::suite<"module loading"> tests = [] {
    using namespace boost::ut;

    "a second request for a plugin file still being opened is refused at once instead of opening it twice"_test = [] {
        gr::BlockRegistry                           registry;
        std::vector<std::expected<void, gr::Error>> completions;
        std::atomic<std::size_t>                    nFinished{0UZ};
        const std::vector<std::string>              paths{gr::testing::pluginPath("NotBuiltPlugin")};
        gr::testing::runOnEventLoop([&] {
            for (int request = 0; request < 2; ++request) {
                gr::module::attachFilesAsync(registry, paths, [&](std::expected<void, gr::Error> result) {
                    completions.push_back(std::move(result));
                    nFinished.fetch_add(1UZ, std::memory_order_release);
                });
            }
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (nFinished.load(std::memory_order_acquire) < 2UZ && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        expect(fatal(eq(nFinished.load(std::memory_order_acquire), 2UZ))) << "both requests complete within the deadline";
        expect(fatal(!completions[0].has_value() && !completions[1].has_value())) << "the file does not exist";
#ifdef __EMSCRIPTEN__
        expect(completions[0].error().message.contains("still being opened")) << "the second request completes first: " << completions[0].error().message;
        expect(!completions[1].error().message.contains("still being opened")) << completions[1].error().message;
#else
        expect(!completions[0].error().message.contains("still being opened") && !completions[1].error().message.contains("still being opened")) << "a native open completes before the next request";
#endif
    };

    "a module loaded from its file creates its blocks by name"_test = [] {
        LoadedModule module;
        expect(fatal(module.waitForCompletion())) << "the module did not attach within the deadline";
        expect(fatal(module.completions.front().has_value())) << [&] { return module.completions.front() ? std::string() : module.completions.front().error().message; };
        const auto snapshot = module.registry.snapshot();
        expect(std::ranges::any_of(snapshot.modules(), [](const gr::ModuleRecord& record) { return std::string_view(record.descriptor->moduleId) == "gr-test-goodbase"; })) << "moduleId in the GoodBase block library CMake call";
        expect(std::ranges::any_of(snapshot.modules(), [](const gr::ModuleRecord& record) { return std::string_view(record.descriptor->moduleId) == "gr-test-goodbase" && std::string_view(record.descriptor->version) == GR_TEST_PROJECT_VERSION; })) << "the descriptor carries the project version";

        expect(module.registry.contains("good::fixed_source<float64>"));
        const auto source = module.registry.create("good::fixed_source<float64>", {});
        expect(fatal(source.has_value()));
        expect(eq(snapshot.registeredName((*source)->typeName()), std::string_view("good::fixed_source<float64>")));

#ifndef __EMSCRIPTEN__
        gr::SharedLibrary library;
        expect(fatal(library.load(gr::testing::pluginPath("GoodBasePlugin")).has_value()));
        expect(library.resolve<void(void**)>("gr_plugin_make").has_value() == false) << "the file offers only the descriptor entry point";
        expect(library.resolve<const gr::module::Descriptor*() noexcept>("gr_module_descriptor_v1").has_value());
#endif
    };

    constexpr std::string_view kBlocks = R"(
blocks:
  - id: good::fixed_source<float64>
    parameters:
      name: source
      event_count: !!uint32 10
  - id: test::CollectSink<float64>
    parameters:
      name: sink
connections:
  - [source, 0, sink, 0]
)";

    const auto expectDeliveredOneToTen = [](LoadedModule& module, std::string_view grc) {
        auto graph = gr::loadGrc(grc, module.registry);
        expect(fatal(graph.has_value())) << [&] { return graph ? std::string() : graph.error().message; };

        gr::scheduler::Simple<> scheduler;
        expect(fatal(scheduler.exchange(std::move(*graph)).has_value()));
        expect(scheduler.runAndWait().has_value());

        const std::vector<double> expected{1., 2., 3., 4., 5., 6., 7., 8., 9., 10.};
        std::vector<double>       delivered;
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(scheduler.graph(), [&](const std::shared_ptr<gr::BlockModel>& block) {
            if (block->name() == "sink") {
                delivered = static_cast<test::CollectSink<double>*>(block->raw())->samples;
            }
        });
        expect(delivered == expected);
    };

    "a flow graph naming module blocks runs on a scheduler and delivers the expected samples"_test = [&] {
        LoadedModule module;
        expect(fatal(module.waitForCompletion())) << "the module did not attach within the deadline";
        expectDeliveredOneToTen(module, kBlocks);
    };

    "a flow graph requiring the module of a loaded plugin file runs and delivers the expected samples"_test = [&] {
        LoadedModule module;
        expect(fatal(module.waitForCompletion())) << "the module did not attach within the deadline";
        expectDeliveredOneToTen(module, std::string("requires:\n  - module: gr-test-goodbase\n    version: \">=" GR_TEST_PROJECT_VERSION "\"\n") + std::string(kBlocks));
    };
};

#ifndef __EMSCRIPTEN__
namespace {

struct TempDirectory {
    std::filesystem::path path;

    explicit TempDirectory(std::string_view name) : path(std::filesystem::temp_directory_path() / std::format("qa_ModuleLoading_{}_{}", ::getpid(), name)) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDirectory() { std::filesystem::remove_all(path); }
    TempDirectory(const TempDirectory&)            = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;

    [[nodiscard]] std::string string() const { return path.string(); }
};

// the file of module `gr-test-versioned` built as `version` (core/test/plugins/CMakeLists.txt), which carries a metadata frame
std::string versionedPlugin(std::string_view version) { return std::format("{}/plugins/versioned_{}/libversioned_frame_plugin.so", TESTS_BINARY_PATH, version); }

void copyVersioned(std::string_view version, const TempDirectory& directory, std::string_view fileName = "libversioned.so") { std::filesystem::copy_file(versionedPlugin(version), directory.path / fileName); }

std::string requiresVersioned(std::string_view range, std::string_view uri = {}) { return std::format("requires:\n  - module: gr-test-versioned\n    version: \"{}\"\n{}", range, uri.empty() ? std::string() : std::format("    uri: \"{}\"\n", uri)); }

std::vector<std::string> attachedVersions(const gr::BlockRegistry& registry) {
    std::vector<gr::ModuleRecord> records;
    const auto                    snapshot = registry.snapshot();
    std::ranges::copy(snapshot.modules(), std::back_inserter(records));
    std::ranges::sort(records, {}, &gr::ModuleRecord::attachSequence);
    std::vector<std::string> versions;
    for (const gr::ModuleRecord& record : records) {
        versions.push_back(std::format("{} {}", record.descriptor->moduleId, record.descriptor->version));
    }
    return versions;
}

std::string visibleSource(const gr::BlockRegistry& registry) { return std::string(registry.snapshot().visibleModule("gr-test-versioned").sourceUri); }

std::string canonicalOf(const std::filesystem::path& path) { return std::filesystem::canonical(path).string(); }

} // namespace

const boost::ut::suite<"module loading: attachRequired"> requiresTests = [] {
    using namespace boost::ut;
    using gr::module::attachRequired;

    "an entry met by an attached module in range changes nothing"_test = [] {
        const TempDirectory            directory("met");
        const std::vector<std::string> directories{directory.string()};
        copyVersioned("1.2.0", directory);
        gr::BlockRegistry registry;
        expect(fatal(gr::module::attachFile(registry, versionedPlugin("1.5.0")).has_value()));
        const std::vector<std::string> before = attachedVersions(registry);

        const auto attached = attachRequired(registry, requiresVersioned(">=1 <2"), directories);
        expect(attached.has_value()) << [&attached] { return attached ? std::string() : attached.error().message; };
        expect(attachedVersions(registry) == before);
    };

    "an unmet entry is attached from its uri when that file names the module in range, not from the directories"_test = [] {
        const TempDirectory            directory("uri_dir");
        const TempDirectory            elsewhere("uri_file");
        const std::vector<std::string> directories{directory.string()};
        copyVersioned("1.2.0", directory);
        copyVersioned("1.5.0", elsewhere);
        const std::string uri = (elsewhere.path / "libversioned.so").string();

        gr::BlockRegistry registry;
        const auto        attached = attachRequired(registry, requiresVersioned(">=1 <2", uri), directories);
        expect(attached.has_value()) << [&attached] { return attached ? std::string() : attached.error().message; };
        expect(attachedVersions(registry) == std::vector<std::string>{"gr-test-versioned 1.5.0"});
        expect(eq(visibleSource(registry), canonicalOf(uri)));
    };

    "a uri whose file is out of range falls through to the directory search"_test = [] {
        const TempDirectory            directory("uri_out_of_range_dir");
        const TempDirectory            elsewhere("uri_out_of_range_file");
        const std::vector<std::string> directories{directory.string()};
        copyVersioned("1.2.0", directory);
        copyVersioned("2.0.0", elsewhere);

        gr::BlockRegistry registry;
        const auto        attached = attachRequired(registry, requiresVersioned(">=1 <2", (elsewhere.path / "libversioned.so").string()), directories);
        expect(attached.has_value()) << [&attached] { return attached ? std::string() : attached.error().message; };
        expect(attachedVersions(registry) == std::vector<std::string>{"gr-test-versioned 1.2.0"});
    };

    "the directory search attaches the highest version in range, of equal versions the earlier directory's"_test = [] {
        const TempDirectory first("search_first");
        const TempDirectory second("search_second");
        copyVersioned("1.2.0", first, "liblow.so");
        copyVersioned("2.0.0", first, "libtoohigh.so");
        copyVersioned("1.5.0", second);
        const std::vector<std::string> directories{first.string(), second.string()};

        gr::BlockRegistry registry;
        expect(attachRequired(registry, requiresVersioned(">=1 <2"), directories).has_value());
        expect(attachedVersions(registry) == std::vector<std::string>{"gr-test-versioned 1.5.0"}) << "1.2.0 is lower, 2.0.0 out of range";
        expect(eq(visibleSource(registry), canonicalOf(second.path / "libversioned.so")));

        const TempDirectory userCopy("tie_user");
        const TempDirectory systemCopy("tie_system");
        copyVersioned("1.5.0", userCopy);
        copyVersioned("1.5.0", systemCopy);
        gr::BlockRegistry userFirst;
        gr::BlockRegistry systemFirst;
        expect(attachRequired(userFirst, requiresVersioned(">=1 <2"), std::vector<std::string>{userCopy.string(), systemCopy.string()}).has_value());
        expect(attachRequired(systemFirst, requiresVersioned(">=1 <2"), std::vector<std::string>{systemCopy.string(), userCopy.string()}).has_value());
        expect(eq(visibleSource(userFirst), canonicalOf(userCopy.path / "libversioned.so")));
        expect(eq(visibleSource(systemFirst), canonicalOf(systemCopy.path / "libversioned.so")));
    };

    "an http uri is not fetched: the directories are searched, and without a match the error says so"_test = [] {
        const TempDirectory            directory("http");
        const std::vector<std::string> directories{directory.string()};
        copyVersioned("1.2.0", directory);
        const std::string yaml = requiresVersioned(">=1 <2", "https://example.invalid/libversioned.so");

        gr::BlockRegistry found;
        expect(attachRequired(found, yaml, directories).has_value());
        expect(attachedVersions(found) == std::vector<std::string>{"gr-test-versioned 1.2.0"});

        gr::BlockRegistry missing;
        const auto        refused = attachRequired(missing, yaml, {});
        expect(fatal(!refused.has_value()));
        expect(eq(refused.error().message, std::string{"requires[0] module 'gr-test-versioned' \">=1 <2\": not met: uri 'https://example.invalid/libversioned.so' is not fetched by this build; no plugin file in range in no directory"}));
        expect(attachedVersions(missing).empty());
    };

    "a bundle entry is attached from its local uri and is not searched in the directories"_test = [] {
        const std::string uri  = std::string(TESTS_SOURCE_PATH) + "/assets/root_a";
        const std::string yaml = std::format("requires:\n  - bundle: gr-test-assets-a\n    version: \">=1\"\n    uri: \"{}\"\n", uri);
        gr::BlockRegistry registry;
        const auto        attached = attachRequired(registry, yaml, {});
        expect(attached.has_value()) << [&attached] { return attached ? std::string() : attached.error().message; };
        expect(eq(std::string(registry.snapshot().visibleModule("gr-test-assets-a").sourceUri), uri));

        gr::BlockRegistry withoutUri;
        const auto        refused = attachRequired(withoutUri, "requires:\n  - bundle: gr-test-assets-a\n", std::vector<std::string>{std::string(TESTS_SOURCE_PATH) + "/assets"});
        expect(fatal(!refused.has_value()));
        expect(eq(refused.error().message, std::string{"requires[0] bundle 'gr-test-assets-a': not met: a bundle is attached from a local uri only"}));
    };

    "a bundle whose id differs from the entry is not met and stays detached"_test = [] {
        const std::string uri  = std::string(TESTS_SOURCE_PATH) + "/assets/root_a";
        const std::string yaml = std::format("requires:\n  - bundle: other-bundle\n    version: \">=1\"\n    uri: \"{}\"\n", uri);
        gr::BlockRegistry registry;
        const auto        refused = attachRequired(registry, yaml, {});
        expect(fatal(!refused.has_value()));
        expect(refused.error().message.contains("is bundle 'gr-test-assets-a'")) << refused.error().message;
        expect(eq(std::ranges::distance(registry.snapshot().modules()), 0));
    };

    "the first unmet entry is an error naming it and the directories, entries before it stay attached"_test = [] {
        const TempDirectory            directory("unmet");
        const std::vector<std::string> directories{directory.string()};
        copyVersioned("1.2.0", directory);
        const std::string yaml = "requires:\n  - module: gr-test-versioned\n    version: \">=1 <2\"\n  - module: nothere\n    version: \">=1\"\n    uri: \"/no/such/libnothere.so\"\n";

        gr::BlockRegistry registry;
        const auto        refused = attachRequired(registry, yaml, directories);
        expect(fatal(!refused.has_value()));
        expect(eq(refused.error().message, std::format("requires[1] module 'nothere' \">=1\": not met: plugin file '/no/such/libnothere.so': cannot open; no plugin file in range in {}", directory.string())));
        expect(attachedVersions(registry) == std::vector<std::string>{"gr-test-versioned 1.2.0"});
    };

    "a malformed requires list is an error before anything is attached"_test = [] {
        gr::BlockRegistry registry;
        const auto        refused = attachRequired(registry, "requires:\n  - module: a\n    platform: linux\n", {});
        expect(fatal(!refused.has_value()));
        expect(eq(refused.error().message, std::string{"requires[0]: key 'platform' is not supported by this build"}));
    };
};
#endif

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
