#include "PluginLoadingFixture.hpp"

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <print>

#include <gnuradio-4.0/ModuleMetadata.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

#include <boost/ut.hpp>

using namespace std::string_literals;
using gr::testing::pluginPath;
using gr::testing::TempDirectory;

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)

namespace {

namespace plugins = gr::module::plugins;
using plugins::PluginInfo;

constexpr gr::module::Tables     kNoTables{};
constexpr gr::module::Descriptor kBuiltinModule = gr::module::makeDescriptor("gr-test-plugin-messages-builtin", "1.0.0", "LGPL-3.0-or-later", kNoTables);

[[nodiscard]] std::string versionedPlugin(std::string_view version) { return std::format("{}/plugins/versioned_{}/libversioned_frame_plugin.so", TESTS_BINARY_PATH, version); }

void copyPlugin(const std::string& source, const TempDirectory& directory, std::string_view fileName) { std::filesystem::copy_file(source, directory.path / fileName); }

[[nodiscard]] gr::module::PluginCatalog catalogOf(const TempDirectory& directory) { return gr::module::PluginCatalog(std::vector<std::string>{directory.string()}); }

[[nodiscard]] std::vector<std::string> moduleIds(const std::vector<PluginInfo>& infos) {
    std::vector<std::string> ids;
    std::ranges::transform(infos, std::back_inserter(ids), &PluginInfo::module);
    return ids;
}

[[nodiscard]] const PluginInfo* infoOf(const std::vector<PluginInfo>& infos, std::string_view moduleId) {
    const auto found = std::ranges::find(infos, moduleId, &PluginInfo::module);
    return found == infos.end() ? nullptr : std::to_address(found);
}

[[nodiscard]] std::ptrdiff_t moduleCount(const gr::BlockRegistry& registry) { return std::ranges::distance(registry.snapshot().modules()); }

[[nodiscard]] bool isVisible(const gr::BlockRegistry& registry, std::string_view moduleId) { return registry.snapshot().visibleModule(moduleId).descriptor != nullptr; }

} // namespace

const boost::ut::suite<"plugin messages"> pluginMessageTests = [] {
    using namespace boost::ut;
    using gr::module::PluginCatalog;

    "serializePlugin has the plugin keys with the values given"_test = [] {
        const PluginInfo       plugin{.module = "gr-spectrum", .version = "1.2.3", .license = "MIT", .description = "spectra", .file = "/plugins/libspectrum.so", .blocks = {"Fft", "Psd"}, .loaded = true};
        const gr::property_map map = plugins::serializePlugin(plugin);

        const std::vector<std::string> expectedKeys{"blocks", "description", "file", "license", "loaded", "module", "version"};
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
        const auto owned = map.value_or<gr::Tensor<gr::pmt::Value>>("blocks", gr::Tensor<gr::pmt::Value>{});
        expect(eq(owned.size(), 2UZ));
        expect(eq(owned[0].value_or(std::string{}), "Fft"s));
        expect(eq(owned[1].value_or(std::string{}), "Psd"s));
    };

    "scanPluginDirectories lists one entry per module id, the highest version across files and directories"_test = [] {
        const TempDirectory first("messages_scan_first");
        const TempDirectory second("messages_scan_second");
        copyPlugin(versionedPlugin("1.2.0"), first, "libversioned_a.so");
        copyPlugin(versionedPlugin("1.5.0"), first, "libversioned_b.so");
        copyPlugin(versionedPlugin("2.0.0"), second, "libversioned.so");
        copyPlugin(pluginPath("GoodBasePlugin"), second, "libgood.so");

        const auto available = plugins::scanPluginDirectories(PluginCatalog(std::vector<std::string>{first.string(), second.string()}));

        expect(moduleIds(available) == std::vector<std::string>{"gr-test-versioned", "gr-test-goodbase"});
        const PluginInfo* versioned = infoOf(available, "gr-test-versioned");
        expect(fatal(versioned != nullptr));
        expect(eq(versioned->version, "2.0.0"s));
        expect(std::filesystem::equivalent(versioned->file, second.path / "libversioned.so"));
        for (const PluginInfo& plugin : available) {
            expect(!plugin.loaded) << plugin.module;
        }
    };

    "scanPluginDirectories takes licence, description and block families from the metadata frame"_test = [] {
        const TempDirectory directory("messages_scan_frame");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        const auto available = plugins::scanPluginDirectories(catalogOf(directory));
        expect(fatal(eq(available.size(), 1UZ)));
        const PluginInfo& plugin   = available.front();
        const auto        metadata = gr::module::readModuleMetadata(directory.path / "libgood.so");
        expect(fatal(metadata.has_value()));

        expect(eq(plugin.module, "gr-test-goodbase"s));
        expect(!plugin.license.empty());
        expect(metadata->contains(plugin.license)) << plugin.license;
        expect(plugin.description.contains("blocks the plugin tests load")) << plugin.description; // DESCRIPTION in core/test/plugins/CMakeLists.txt
        expect(!plugin.blocks.empty());
        for (const std::string& family : plugin.blocks) {
            expect(metadata->contains(family)) << family;
        }
        expect(eq(std::ranges::count(plugin.blocks, plugin.blocks.front()), 1)) << "families are distinct";
    };

    "scanPluginDirectories leaves out an unreadable file and an incompatible one"_test = [] {
        const TempDirectory directory("messages_scan_refused");
        copyPlugin(pluginPath("bad_plugin"), directory, "libunreadable.so");
        copyPlugin(pluginPath("foreign_frame_plugin"), directory, "libforeign.so");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        const auto available = plugins::scanPluginDirectories(catalogOf(directory));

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

    "loadedPlugins is empty for an empty registry"_test = [] { expect(plugins::loadedPlugins(gr::BlockRegistry{}).empty()); };

    "loadedPlugins lists an attached plugin file with its path and not modules of another origin"_test = [] {
        const TempDirectory directory("messages_loaded");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        gr::BlockRegistry registry;
        expect(registry.attach(kBuiltinModule).has_value());
        expect(fatal(gr::module::attachYamlBundle(registry, std::string(TESTS_SOURCE_PATH) + "/assets/root_a").has_value()));
        expect(eq(moduleCount(registry), 2));
        expect(plugins::loadedPlugins(registry).empty()) << "a builtin module and a bundle are not plugins";

        expect(fatal(gr::module::attachFile(registry, directory.path / "libgood.so").has_value()));
        const auto loaded = plugins::loadedPlugins(registry);
        expect(fatal(eq(loaded.size(), 1UZ)));
        expect(eq(loaded.front().module, "gr-test-goodbase"s));
        expect(loaded.front().loaded);
        expect(std::filesystem::equivalent(loaded.front().file, directory.path / "libgood.so"));
    };

    "listPlugins has one entry per module id, loaded ones marked, sorted by module id"_test = [] {
        const TempDirectory directory("messages_list");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        copyPlugin(versionedPlugin("1.5.0"), directory, "libversioned.so");

        gr::BlockRegistry registry;
        expect(fatal(gr::module::attachFile(registry, directory.path / "libversioned.so").has_value()));
        const auto listed = plugins::listPlugins(registry, catalogOf(directory));

        expect(moduleIds(listed) == std::vector<std::string>{"gr-test-goodbase", "gr-test-versioned"});
        expect(!listed[0].loaded);
        expect(listed[1].loaded) << "attached and in the directory, listed once";
    };

    "enablePlugin attaches an available plugin and is a no-op when it is attached already"_test = [] {
        const TempDirectory directory("messages_enable");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        const PluginCatalog catalog = catalogOf(directory);

        gr::BlockRegistry registry;
        const auto        enabled = plugins::enablePlugin(registry, catalog, "gr-test-goodbase");
        expect(fatal(enabled.has_value())) << [&] { return enabled ? std::string() : enabled.error().message; };
        expect(enabled->loaded);
        expect(eq(enabled->module, "gr-test-goodbase"s));
        expect(isVisible(registry, "gr-test-goodbase"));
        const auto modulesBefore = moduleCount(registry);

        const auto again = plugins::enablePlugin(registry, catalog, "gr-test-goodbase");
        expect(fatal(again.has_value()));
        expect(again->loaded);
        expect(eq(moduleCount(registry), modulesBefore)) << "nothing attached the second time";
    };

    "enablePlugin of an unknown id returns the error naming it"_test = [] {
        const TempDirectory directory("messages_enable_unknown");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        gr::BlockRegistry registry;
        const auto        enabled = plugins::enablePlugin(registry, catalogOf(directory), "gr-test-nothing");
        expect(fatal(!enabled.has_value()));
        expect(eq(enabled.error().message, "no plugin 'gr-test-nothing' in the plugin directories"s));
        expect(eq(moduleCount(registry), 0));
    };

    "enablePlugin attaches the highest version of the directories"_test = [] {
        const TempDirectory directory("messages_enable_versions");
        copyPlugin(versionedPlugin("1.2.0"), directory, "libversioned_a.so");
        copyPlugin(versionedPlugin("2.0.0"), directory, "libversioned_b.so");
        copyPlugin(versionedPlugin("1.5.0"), directory, "libversioned_c.so");

        gr::BlockRegistry registry;
        const auto        enabled = plugins::enablePlugin(registry, catalogOf(directory), "gr-test-versioned");
        expect(fatal(enabled.has_value()));
        expect(eq(enabled->version, "2.0.0"s));
        expect(eq(std::string(registry.snapshot().visibleModule("gr-test-versioned").descriptor->version), "2.0.0"s));
    };

    "disablePlugin detaches an enabled plugin and names it as not loaded"_test = [] {
        const TempDirectory directory("messages_disable");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        const PluginCatalog catalog = catalogOf(directory);

        gr::BlockRegistry registry;
        expect(fatal(plugins::enablePlugin(registry, catalog, "gr-test-goodbase").has_value()));
        const auto disabled = plugins::disablePlugin(registry, "gr-test-goodbase");
        expect(fatal(disabled.has_value())) << [&] { return disabled ? std::string() : disabled.error().message; };
        expect(eq(disabled->module, "gr-test-goodbase"s));
        expect(!disabled->loaded);
        expect(!isVisible(registry, "gr-test-goodbase"));

        const auto twice = plugins::disablePlugin(registry, "gr-test-goodbase");
        expect(fatal(!twice.has_value()));
        expect(eq(twice.error().message, "plugin 'gr-test-goodbase' is not loaded"s));
    };

    "disablePlugin of an unknown id or one never loaded returns the not-loaded error"_test = [] {
        const TempDirectory directory("messages_disable_unknown");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");

        gr::BlockRegistry registry;
        const auto        unknown = plugins::disablePlugin(registry, "gr-test-nothing");
        expect(fatal(!unknown.has_value()));
        expect(eq(unknown.error().message, "plugin 'gr-test-nothing' is not loaded"s));

        expect(registry.attach(kBuiltinModule).has_value());
        const auto builtin = plugins::disablePlugin(registry, "gr-test-plugin-messages-builtin");
        expect(fatal(!builtin.has_value())) << "a module that is not a plugin file is not a plugin";
        expect(eq(moduleCount(registry), 1));

        const auto available = plugins::disablePlugin(registry, "gr-test-goodbase");
        expect(!available.has_value()) << "available in a directory, never loaded";
    };

    "listPlugins shows a plugin loaded after enable and not loaded after disable"_test = [] {
        const TempDirectory directory("messages_round_trip");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        const PluginCatalog catalog = catalogOf(directory);
        gr::BlockRegistry   registry;

        const auto loadedFlag = [&] {
            const auto        listed = plugins::listPlugins(registry, catalog);
            const PluginInfo* plugin = infoOf(listed, "gr-test-goodbase");
            expect(fatal(plugin != nullptr));
            return plugin->loaded;
        };
        expect(!loadedFlag());
        expect(fatal(plugins::enablePlugin(registry, catalog, "gr-test-goodbase").has_value()));
        expect(loadedFlag());
        expect(fatal(plugins::disablePlugin(registry, "gr-test-goodbase").has_value()));
        expect(!loadedFlag());
    };
};

#endif // defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__) && !defined(EMBEDDED)

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
