#include "PluginLoadingFixture.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iterator>
#include <mutex>
#include <print>
#include <thread>

#include <gnuradio-4.0/ModuleMetadata.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

#include <boost/ut.hpp>

using namespace std::string_literals;
using gr::testing::pluginPath;
using gr::testing::TempDirectory;

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)

namespace {

using gr::module::ModuleInfo;

constexpr gr::module::Tables     kNoTables{};
constexpr gr::module::Descriptor kBuiltinModule    = gr::module::makeDescriptor("gr-test-module-messages-builtin", "1.0.0", "LGPL-3.0-or-later", kNoTables);
constexpr gr::module::Descriptor kBuiltinVersioned = gr::module::makeDescriptor("gr-test-versioned", "9.0.0", "LGPL-3.0-or-later", kNoTables); // shadows every plugin file of that id

[[nodiscard]] std::string versionedPlugin(std::string_view version) { return std::format("{}/plugins/versioned_{}/libversioned_frame_plugin.so", TESTS_BINARY_PATH, version); }

void copyPlugin(const std::string& source, const TempDirectory& directory, std::string_view fileName) { std::filesystem::copy_file(source, directory.path / fileName); }

[[nodiscard]] gr::module::PluginCatalog catalogOf(const TempDirectory& directory) { return gr::module::PluginCatalog(std::vector<std::string>{directory.string()}); }

[[nodiscard]] std::vector<std::string> moduleIds(const std::vector<ModuleInfo>& infos) {
    std::vector<std::string> ids;
    std::ranges::transform(infos, std::back_inserter(ids), &ModuleInfo::module);
    return ids;
}

[[nodiscard]] const ModuleInfo* infoOf(const std::vector<ModuleInfo>& infos, std::string_view moduleId) {
    const auto found = std::ranges::find(infos, moduleId, &ModuleInfo::module);
    return found == infos.end() ? nullptr : std::to_address(found);
}

[[nodiscard]] std::ptrdiff_t moduleCount(const gr::BlockRegistry& registry) { return std::ranges::distance(registry.snapshot().modules()); }

[[nodiscard]] bool isVisible(const gr::BlockRegistry& registry, std::string_view moduleId) { return registry.snapshot().visibleModule(moduleId).descriptor != nullptr; }

[[nodiscard]] std::string visibleVersion(const gr::BlockRegistry& registry, std::string_view moduleId) {
    const gr::ModuleRecord visible = registry.snapshot().visibleModule(moduleId);
    return visible.descriptor == nullptr ? std::string() : std::string(visible.descriptor->version);
}

[[nodiscard]] const gr::module::ModuleVersion* versionOf(const ModuleInfo& info, std::string_view version) {
    const auto found = std::ranges::find(info.versions, version, &gr::module::ModuleVersion::version);
    return found == info.versions.end() ? nullptr : std::to_address(found);
}

} // namespace

const boost::ut::suite<"module messages"> moduleMessageTests = [] {
    using namespace boost::ut;
    using gr::module::PluginCatalog;

    "serializeModule has the module keys with the values given"_test = [] {
        const ModuleInfo       info{.module = "gr-spectrum", .version = "1.2.3", .license = "MIT", .description = "spectra", .file = "/plugins/libspectrum.so", .blocks = {"Fft", "Psd"}, .loaded = true};
        const gr::property_map map = gr::module::serializeModule(info);

        const std::vector<std::string> expectedKeys{"blocks", "description", "file", "license", "loaded", "module", "origin", "version", "versions"};
        std::vector<std::string>       keys;
        for (const auto& [key, value] : map) {
            keys.emplace_back(key);
        }
        std::ranges::sort(keys);
        expect(keys == expectedKeys);

        expect(eq(map.value_or<std::string>("module", ""), "gr-spectrum"s));
        expect(eq(map.value_or<std::string>("version", ""), "1.2.3"s));
        expect(eq(map.value_or<std::string>("license", ""), "MIT"s));
        expect(eq(map.value_or<std::string>("description", ""), "spectra"s));
        expect(eq(map.value_or<std::string>("file", ""), "/plugins/libspectrum.so"s));
        expect(map.value_or<bool>("loaded", false));
        expect(eq(map.value_or<std::string>("origin", ""), "file"s));
        expect(map.value_or<gr::Tensor<gr::pmt::Value>>("versions", gr::Tensor<gr::pmt::Value>{}).empty());
        const auto owned = map.value_or<gr::Tensor<gr::pmt::Value>>("blocks", gr::Tensor<gr::pmt::Value>{});
        expect(eq(owned.size(), 2UZ));
        expect(eq(owned[0].value_or(std::string{}), "Fft"s));
        expect(eq(owned[1].value_or(std::string{}), "Psd"s));
    };

    "listModules lists one entry per module id of the files not attached, the highest version across files and directories"_test = [] {
        const TempDirectory first("messages_scan_first");
        const TempDirectory second("messages_scan_second");
        copyPlugin(versionedPlugin("1.2.0"), first, "libversioned_a.so");
        copyPlugin(versionedPlugin("1.5.0"), first, "libversioned_b.so");
        copyPlugin(versionedPlugin("2.0.0"), second, "libversioned.so");
        copyPlugin(pluginPath("GoodBasePlugin"), second, "libgood.so");

        const gr::BlockRegistry noModules;
        const auto              available = gr::module::listModules(noModules, PluginCatalog(std::vector<std::string>{first.string(), second.string()}));

        expect(moduleIds(available) == std::vector<std::string>{"gr-test-goodbase", "gr-test-versioned"});
        const ModuleInfo* versioned = infoOf(available, "gr-test-versioned");
        expect(fatal(versioned != nullptr));
        expect(eq(versioned->version, "2.0.0"s));
        expect(std::filesystem::equivalent(versioned->file, second.path / "libversioned.so"));
        for (const ModuleInfo& info : available) {
            expect(!info.loaded) << info.module;
        }
    };

    "listModules takes licence, description and block families of a file not attached from its metadata frame"_test = [] {
        const TempDirectory directory("messages_scan_frame");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        const gr::BlockRegistry noModules;
        const auto              available = gr::module::listModules(noModules, catalogOf(directory));
        expect(fatal(eq(available.size(), 1UZ)));
        const ModuleInfo& info     = available.front();
        const auto        metadata = gr::module::readModuleMetadata(directory.path / "libgood.so");
        expect(fatal(metadata.has_value()));

        expect(eq(info.module, "gr-test-goodbase"s));
        expect(!info.license.empty());
        expect(metadata->contains(info.license)) << info.license;
        expect(info.description.contains("blocks the plugin tests load")) << info.description; // DESCRIPTION in core/test/plugins/CMakeLists.txt
        expect(!info.blocks.empty());
        for (const std::string& family : info.blocks) {
            expect(metadata->contains(family)) << family;
        }
        expect(eq(std::ranges::count(info.blocks, info.blocks.front()), 1)) << "families are distinct";
    };

    "listModules leaves out an unreadable file and an incompatible one"_test = [] {
        const TempDirectory directory("messages_scan_refused");
        copyPlugin(pluginPath("bad_plugin"), directory, "libunreadable.so");
        copyPlugin(pluginPath("foreign_frame_plugin"), directory, "libforeign.so");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        const gr::BlockRegistry noModules;
        const auto              available = gr::module::listModules(noModules, catalogOf(directory));

        expect(infoOf(available, "gr-test-goodbase") != nullptr);
        expect(infoOf(available, "gr-test-bad") == nullptr) << "no frame to read";
        const auto foreign = catalogOf(directory).scan().files;
        const auto frame   = std::ranges::find(foreign, "gr-test-foreign-frame", &gr::module::PluginFile::moduleId);
        expect(fatal(frame != foreign.end()));
        if (gr::module::checkAbiFingerprint(frame->moduleId, frame->abi).has_value()) {
            std::println(stderr, "NOTE: checkAbiFingerprint accepts the foreign frame; its absence from the scan is not exercised");
        } else {
            expect(infoOf(available, "gr-test-foreign-frame") == nullptr);
        }
    };

    "loadedModules is empty for an empty registry"_test = [] { expect(gr::module::loadedModules(gr::BlockRegistry{}).empty()); };

    "loadedModules lists every attached module with its origin, a plugin file with its path"_test = [] {
        const TempDirectory directory("messages_loaded");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        gr::BlockRegistry registry;
        expect(registry.attach(kBuiltinModule).has_value());
        expect(fatal(gr::module::attachYamlBundle(registry, std::string(TESTS_SOURCE_PATH) + "/assets/root_a").has_value()));
        const auto withoutFile = gr::module::loadedModules(registry);
        expect(fatal(eq(withoutFile.size(), 2UZ)));
        const ModuleInfo* builtin = infoOf(withoutFile, "gr-test-module-messages-builtin");
        expect(fatal(builtin != nullptr));
        expect(builtin->origin == gr::ModuleOrigin::builtin);
        expect(builtin->loaded);
        expect(std::ranges::any_of(withoutFile, [](const ModuleInfo& info) { return info.origin == gr::ModuleOrigin::yamlBundle; }));

        expect(fatal(gr::module::attachFile(registry, directory.path / "libgood.so").has_value()));
        const auto        loaded = gr::module::loadedModules(registry);
        const ModuleInfo* good   = infoOf(loaded, "gr-test-goodbase");
        expect(fatal(eq(loaded.size(), 3UZ) && good != nullptr));
        expect(good->loaded);
        expect(good->origin == gr::ModuleOrigin::file);
        expect(std::filesystem::equivalent(good->file, directory.path / "libgood.so"));
        expect(fatal(eq(good->versions.size(), 1UZ)));
        expect(good->versions.front().loaded && !good->versions.front().pinned);
    };

    "listModules lists each available and attached version of a module, only the attached ones loaded"_test = [] {
        const TempDirectory directory("messages_list_versions");
        copyPlugin(versionedPlugin("1.2.0"), directory, "libversioned_a.so");
        copyPlugin(versionedPlugin("2.0.0"), directory, "libversioned_b.so");

        gr::BlockRegistry registry;
        expect(fatal(gr::module::attachFile(registry, directory.path / "libversioned_a.so").has_value()));
        const auto        listed = gr::module::listModules(registry, catalogOf(directory));
        const ModuleInfo* info   = infoOf(listed, "gr-test-versioned");
        expect(fatal(info != nullptr));
        expect(info->loaded);
        expect(eq(info->version, "1.2.0"s)) << "the entry has the keys of the visible version";
        expect(fatal(eq(info->versions.size(), 2UZ))) << "the attached file is listed once";
        expect(fatal(versionOf(*info, "1.2.0") != nullptr && versionOf(*info, "2.0.0") != nullptr));
        expect(versionOf(*info, "1.2.0")->loaded);
        expect(!versionOf(*info, "2.0.0")->loaded);
    };

    "listModules has one entry per module id, loaded ones marked, sorted by module id"_test = [] {
        const TempDirectory directory("messages_list");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        copyPlugin(versionedPlugin("1.5.0"), directory, "libversioned.so");

        gr::BlockRegistry registry;
        expect(fatal(gr::module::attachFile(registry, directory.path / "libversioned.so").has_value()));
        const auto listed = gr::module::listModules(registry, catalogOf(directory));

        expect(moduleIds(listed) == std::vector<std::string>{"gr-test-goodbase", "gr-test-versioned"});
        expect(!listed[0].loaded);
        expect(listed[1].loaded) << "attached and in the directory, listed once";
    };

    "enableModule attaches an available module and is a no-op when it is attached already"_test = [] {
        const TempDirectory directory("messages_enable");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        const PluginCatalog catalog = catalogOf(directory);

        gr::BlockRegistry registry;
        const auto        enabled = gr::module::enableModule(registry, catalog, "gr-test-goodbase");
        expect(fatal(enabled.has_value())) << [&] { return enabled ? std::string() : enabled.error().message; };
        expect(enabled->loaded);
        expect(eq(enabled->module, "gr-test-goodbase"s));
        expect(isVisible(registry, "gr-test-goodbase"));
        const auto modulesBefore = moduleCount(registry);

        const auto again = gr::module::enableModule(registry, catalog, "gr-test-goodbase");
        expect(fatal(again.has_value()));
        expect(again->loaded);
        expect(eq(moduleCount(registry), modulesBefore)) << "nothing attached the second time";
    };

    "enableModule of an unknown id returns the error naming it"_test = [] {
        const TempDirectory directory("messages_enable_unknown");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        gr::BlockRegistry registry;
        const auto        enabled = gr::module::enableModule(registry, catalogOf(directory), "gr-test-nothing");
        expect(fatal(!enabled.has_value()));
        expect(eq(enabled.error().message, "no module 'gr-test-nothing' in the plugin directories"s));
        expect(eq(moduleCount(registry), 0));
    };

    "enableModule attaches the highest version of the directories"_test = [] {
        const TempDirectory directory("messages_enable_versions");
        copyPlugin(versionedPlugin("1.2.0"), directory, "libversioned_a.so");
        copyPlugin(versionedPlugin("2.0.0"), directory, "libversioned_b.so");
        copyPlugin(versionedPlugin("1.5.0"), directory, "libversioned_c.so");

        gr::BlockRegistry registry;
        const auto        enabled = gr::module::enableModule(registry, catalogOf(directory), "gr-test-versioned");
        expect(fatal(enabled.has_value()));
        expect(eq(enabled->version, "2.0.0"s));
        expect(eq(std::string(registry.snapshot().visibleModule("gr-test-versioned").descriptor->version), "2.0.0"s));
    };

    "enableModule with a range attaches its highest version and is a no-op while an attached version is in it"_test = [] {
        const TempDirectory directory("messages_enable_range");
        copyPlugin(versionedPlugin("1.2.0"), directory, "libversioned_a.so");
        copyPlugin(versionedPlugin("1.5.0"), directory, "libversioned_b.so");
        copyPlugin(versionedPlugin("2.0.0"), directory, "libversioned_c.so");
        const PluginCatalog catalog = catalogOf(directory);

        gr::BlockRegistry registry;
        const auto        inRange = gr::module::enableModule(registry, catalog, "gr-test-versioned", ">=1 <2");
        expect(fatal(inRange.has_value())) << [&] { return inRange ? std::string() : inRange.error().message; };
        expect(eq(visibleVersion(registry, "gr-test-versioned"), "1.5.0"s));
        const auto attachedOnce = moduleCount(registry);

        expect(fatal(gr::module::enableModule(registry, catalog, "gr-test-versioned", ">=1 <2").has_value()));
        expect(fatal(gr::module::enableModule(registry, catalog, "gr-test-versioned", "1.5.0").has_value())) << "a version from the versions list is a range";
        expect(eq(moduleCount(registry), attachedOnce)) << "an attached version in range: nothing attached";

        const auto above = gr::module::enableModule(registry, catalog, "gr-test-versioned", ">=2");
        expect(fatal(above.has_value()));
        expect(eq(moduleCount(registry), attachedOnce + 1)) << "the attached 1.5.0 is outside the range";
        expect(eq(visibleVersion(registry, "gr-test-versioned"), "2.0.0"s));
        expect(eq(above->versions.size(), 2UZ));

        const auto outside = gr::module::enableModule(registry, catalog, "gr-test-versioned", ">=3");
        expect(fatal(!outside.has_value()));
        expect(eq(outside.error().message, "no module 'gr-test-versioned' in range '>=3' in the plugin directories"s));
    };

    "enableModule with pin makes the version visible, also one that is attached already"_test = [] {
        const TempDirectory directory("messages_enable_pin");
        copyPlugin(versionedPlugin("1.5.0"), directory, "libversioned_a.so");
        copyPlugin(versionedPlugin("2.0.0"), directory, "libversioned_b.so");
        const PluginCatalog catalog = catalogOf(directory);

        gr::BlockRegistry registry;
        expect(fatal(gr::module::enableModule(registry, catalog, "gr-test-versioned").has_value()));
        expect(eq(visibleVersion(registry, "gr-test-versioned"), "2.0.0"s));

        const auto pinnedOlder = gr::module::enableModule(registry, catalog, "gr-test-versioned", "1.5.0", true);
        expect(fatal(pinnedOlder.has_value()));
        expect(eq(visibleVersion(registry, "gr-test-versioned"), "1.5.0"s)) << "the pinned version wins over a higher one";
        expect(eq(pinnedOlder->version, "1.5.0"s));
        expect(fatal(versionOf(*pinnedOlder, "1.5.0") != nullptr));
        expect(versionOf(*pinnedOlder, "1.5.0")->pinned);

        const auto attachedBefore = moduleCount(registry);
        expect(fatal(gr::module::enableModule(registry, catalog, "gr-test-versioned", "2.0.0", true).has_value()));
        expect(eq(visibleVersion(registry, "gr-test-versioned"), "2.0.0"s));
        expect(eq(moduleCount(registry), attachedBefore)) << "pinning an attached version attaches nothing";
    };

    "disableModule with a range detaches the attached plugin-file version in it, also behind a built-in of the same id"_test = [] {
        const TempDirectory directory("messages_disable_range");
        copyPlugin(versionedPlugin("1.5.0"), directory, "libversioned_a.so");
        copyPlugin(versionedPlugin("2.0.0"), directory, "libversioned_b.so");

        gr::BlockRegistry registry;
        expect(registry.attach(kBuiltinVersioned).has_value());
        expect(fatal(gr::module::attachFile(registry, directory.path / "libversioned_a.so").has_value()));
        expect(fatal(gr::module::attachFile(registry, directory.path / "libversioned_b.so").has_value()));
        expect(eq(visibleVersion(registry, "gr-test-versioned"), "9.0.0"s));

        const auto belowTwo = gr::module::disableModule(registry, "gr-test-versioned", "<2");
        expect(fatal(belowTwo.has_value())) << [&] { return belowTwo ? std::string() : belowTwo.error().message; };
        expect(eq(belowTwo->version, "1.5.0"s));
        const auto highestFile = gr::module::disableModule(registry, "gr-test-versioned");
        expect(fatal(highestFile.has_value())) << "the visible built-in is not a plugin file, so the highest attached file goes";
        expect(eq(highestFile->version, "2.0.0"s));

        const auto none = gr::module::disableModule(registry, "gr-test-versioned");
        expect(fatal(!none.has_value()));
        expect(eq(none.error().message, "module 'gr-test-versioned' is not loaded"s));
        expect(eq(moduleCount(registry), 1)) << "the built-in stays";
    };

    "isAllowedOrigin accepts a uri only under an allowed scheme and host, followed by a path"_test = [] {
        struct Row {
            std::string_view uri;
            bool             allowed;
        };
        const std::vector<std::string> origins{"https://plugins.example.org", "https://local.example.org:8443"};
        for (const Row& row : std::array{Row{"https://plugins.example.org/gr-math/1.0.0/math.wasm", true}, Row{"https://local.example.org:8443/math.wasm", true},             //
                 Row{"https://plugins.example.org", false}, Row{"https://plugins.example.org.evil.net/math.wasm", false}, Row{"http://plugins.example.org/math.wasm", false}, //
                 Row{"https://local.example.org/math.wasm", false}, Row{"/plugins.example.org/math.wasm", false}}) {
            expect(eq(gr::module::detail::isAllowedOrigin(row.uri, origins), row.allowed)) << row.uri;
        }
        expect(!gr::module::detail::isAllowedOrigin("https://plugins.example.org/math.wasm", std::vector<std::string>{"plugins.example.org"})) << "an origin without a scheme allows nothing";
    };

    "attachFile refuses a uri as a path"_test = [] {
        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachFile(registry, "https://plugins.example.org/libgood.so");
        expect(fatal(!attached.has_value()));
        expect(attached.error().message.contains("a URI is not a local path"));
    };

    "queueModuleRequest answers the requests in the order they were queued, with no scheduler"_test = [] {
        const TempDirectory directory("messages_queue");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        struct Answers {
            std::mutex                            mutex;
            std::vector<gr::module::ModuleAnswer> answers;
        };
        const auto answers = std::make_shared<Answers>();
        const auto collect = [answers](gr::module::ModuleAnswer answer) {
            const std::lock_guard<std::mutex> lock(answers->mutex);
            answers->answers.push_back(std::move(answer));
        };
        using enum gr::module::ModuleRequest::Action;
        gr::module::queueModuleRequest({.action = enable, .module = "gr-test-goodbase", .directories = {directory.string()}}, collect);
        gr::module::queueModuleRequest({.action = disable, .module = "gr-test-goodbase"}, collect);
        gr::module::queueModuleRequest({.action = enable, .module = "gr-test-goodbase", .uri = "https://plugins.example.org/libgood.so", .directories = {directory.string()}}, collect);
        gr::module::queueModuleRequest({.action = list, .directories = {directory.string()}}, collect);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            if (const std::lock_guard<std::mutex> lock(answers->mutex); answers->answers.size() == 4UZ) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const std::lock_guard<std::mutex> lock(answers->mutex);
        expect(fatal(eq(answers->answers.size(), 4UZ))) << "every queued request is answered within 30 s";
        const gr::module::ModuleAnswer& enabled  = answers->answers[0];
        const gr::module::ModuleAnswer& disabled = answers->answers[1];
        const gr::module::ModuleAnswer& byUri    = answers->answers[2];
        const gr::module::ModuleAnswer& listed   = answers->answers[3];
        expect(fatal(enabled.reply.has_value() && disabled.reply.has_value())) << "enable, then disable, in the order queued";
        expect(enabled.reply->value_or<bool>(gr::module::key::kLoaded, false));
        expect(!disabled.reply->value_or<bool>(gr::module::key::kLoaded, true));
        expect(enabled.modulesAfterChange.has_value() && disabled.modulesAfterChange.has_value()) << "a change carries the module list";
        expect(fatal(!byUri.reply.has_value()));
        expect(byUri.reply.error().message.contains("Emscripten only"));
        expect(fatal(listed.reply.has_value()));
        expect(!listed.modulesAfterChange.has_value()) << "a list changes nothing";
        expect(!isVisible(gr::globalBlockRegistry(), "gr-test-goodbase"));
    };

    "disableModule detaches an enabled module and names it as not loaded"_test = [] {
        const TempDirectory directory("messages_disable");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        const PluginCatalog catalog = catalogOf(directory);

        gr::BlockRegistry registry;
        expect(fatal(gr::module::enableModule(registry, catalog, "gr-test-goodbase").has_value()));
        const auto disabled = gr::module::disableModule(registry, "gr-test-goodbase");
        expect(fatal(disabled.has_value())) << [&] { return disabled ? std::string() : disabled.error().message; };
        expect(eq(disabled->module, "gr-test-goodbase"s));
        expect(!disabled->loaded);
        expect(!isVisible(registry, "gr-test-goodbase"));

        const auto twice = gr::module::disableModule(registry, "gr-test-goodbase");
        expect(fatal(!twice.has_value()));
        expect(eq(twice.error().message, "module 'gr-test-goodbase' is not loaded"s));
    };

    "disableModule of an unknown id or one never loaded returns the not-loaded error"_test = [] {
        const TempDirectory directory("messages_disable_unknown");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        gr::BlockRegistry registry;
        const auto        unknown = gr::module::disableModule(registry, "gr-test-nothing");
        expect(fatal(!unknown.has_value()));
        expect(eq(unknown.error().message, "module 'gr-test-nothing' is not loaded"s));

        expect(registry.attach(kBuiltinModule).has_value());
        const auto builtin = gr::module::disableModule(registry, "gr-test-module-messages-builtin");
        expect(fatal(!builtin.has_value())) << "a module that is not a plugin file is not a plugin";
        expect(eq(moduleCount(registry), 1));

        const auto available = gr::module::disableModule(registry, "gr-test-goodbase");
        expect(!available.has_value()) << "available in a directory, never loaded";
    };

    "listModules shows a module loaded after enable and not loaded after disable"_test = [] {
        const TempDirectory directory("messages_round_trip");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        const PluginCatalog catalog = catalogOf(directory);
        gr::BlockRegistry   registry;

        const auto loadedFlag = [&] {
            const auto        listed = gr::module::listModules(registry, catalog);
            const ModuleInfo* info   = infoOf(listed, "gr-test-goodbase");
            expect(fatal(info != nullptr));
            return info->loaded;
        };
        expect(!loadedFlag());
        expect(fatal(gr::module::enableModule(registry, catalog, "gr-test-goodbase").has_value()));
        expect(loadedFlag());
        expect(fatal(gr::module::disableModule(registry, "gr-test-goodbase").has_value()));
        expect(!loadedFlag());
    };
};

#endif // defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
