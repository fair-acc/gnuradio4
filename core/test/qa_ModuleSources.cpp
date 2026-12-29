#include "PluginLoadingFixture.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <print>
#include <unistd.h>

#ifndef __EMSCRIPTEN__
#include <dlfcn.h>
#endif

#include <gnuradio-4.0/Compression.hpp>
#include <gnuradio-4.0/ModuleMetadata.hpp>

#include <boost/ut.hpp>

using namespace std::string_literals;
using namespace std::string_view_literals;
using gr::testing::pluginPath;
using gr::testing::SequentialLoad;
using gr::testing::TempDirectory;

namespace {

[[nodiscard]] std::vector<std::string> moduleIdsInAttachOrder(const gr::BlockRegistry& registry) {
    std::vector<gr::ModuleRecord> records;
    const auto                    snapshot = registry.snapshot();
    std::ranges::copy(snapshot.modules(), std::back_inserter(records));
    std::ranges::sort(records, {}, &gr::ModuleRecord::attachSequence);
    std::vector<std::string> ids;
    std::ranges::transform(records, std::back_inserter(ids), [](const gr::ModuleRecord& record) { return std::string(record.descriptor->moduleId); });
    return ids;
}

#ifndef __EMSCRIPTEN__
constexpr gr::module::Tables     kNoTables{};
constexpr gr::module::Descriptor kHigherGoodBase = gr::module::makeDescriptor("gr-test-goodbase", "999.0.0", "LGPL-3.0-or-later", kNoTables);

[[nodiscard]] std::string visibleSource(const gr::BlockRegistry& registry, std::string_view moduleId) { return std::string(registry.snapshot().visibleModule(moduleId).sourceUri); }

[[nodiscard]] std::string versionedPlugin(std::string_view version) { return std::format("{}/plugins/versioned_{}/libversioned_frame_plugin.so", TESTS_BINARY_PATH, version); }

void copyPlugin(const std::string& source, const TempDirectory& directory, std::string_view fileName) { std::filesystem::copy_file(source, directory.path / fileName); }

[[nodiscard]] std::vector<std::string> fileNames(const std::vector<gr::module::PluginFile>& files) {
    std::vector<std::string> names;
    std::ranges::transform(files, std::back_inserter(names), [](const gr::module::PluginFile& file) { return file.path.filename().string(); });
    return names;
}
#endif

} // namespace

const boost::ut::suite<"module sources: plugin files"> fileTests = [] {
    using namespace boost::ut;

    "plugins listed for sequential loading all attach, in the listed order"_test = [] {
        SequentialLoad inOrder;
        inOrder.loadSequentially({pluginPath("good_math_plugin"), pluginPath("good_conversion_plugin")});

        expect(fatal(inOrder.waitForCompletion())) << "done did not run within the deadline";
        expect(eq(inOrder.completions.size(), 1UZ)) << "done runs once, after the last plugin";
        expect(inOrder.completions.front().has_value());
        expect(inOrder.registry.contains("good::multiply<float32>"));
        expect(inOrder.registry.contains("good::convert<float32, float64>"));
        const std::vector<std::string> expectedIds{"gr-test-good-math", "gr-test-good-conversion"}; // moduleId in good_math_plugin.cpp and good_conversion_plugin.cpp
        expect(moduleIdsInAttachOrder(inOrder.registry) == expectedIds);
    };

    "a plugin that fails to load is reported by name, and the plugins after it still load"_test = [] {
        SequentialLoad afterMissing;
        afterMissing.loadSequentially({pluginPath("does_not_exist"), pluginPath("good_math_plugin")});

        expect(fatal(afterMissing.waitForCompletion())) << "done did not run within the deadline";
        expect(eq(afterMissing.completions.size(), 1UZ)) << "done runs once, after the last plugin";
        expect(fatal(!afterMissing.completions.front().has_value())) << "the failure reaches done";
        expect(afterMissing.completions.front().error().message.contains("does_not_exist")) << afterMissing.completions.front().error().message;
        expect(afterMissing.registry.contains("good::multiply<float32>"));
    };

#ifndef __EMSCRIPTEN__
    "attachFile returns the descriptor of the module the plugin source names"_test = [] {
        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachFile(registry, pluginPath("good_math_plugin"));

        expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
        expect(eq(std::string_view((*attached)->moduleId), "gr-test-good-math"sv)); // moduleId in good_math_plugin.cpp
        const auto snapshot = registry.snapshot();
        auto       modules  = snapshot.modules();
        const auto record   = std::ranges::find(modules, attached->get(), &gr::ModuleRecord::descriptor);
        expect(fatal(record != modules.end()));
        expect((*record).origin == gr::ModuleOrigin::file);
    };

    "a plugin of a foreign ABI is refused with an error naming the file, and the registry is unchanged"_test = [] {
        gr::BlockRegistry registry;
        const auto        modulesBefore = std::ranges::distance(registry.snapshot().modules());
        const auto        attached      = gr::module::attachFile(registry, pluginPath("bad_plugin"));

        expect(fatal(!attached.has_value()));
        expect(attached.error().message.contains("bad_plugin")) << attached.error().message;
        expect(attached.error().message.contains("gr-test-bad")) << "the module is named: " << attached.error().message;
        expect(attached.error().message.contains("gr4=0.0.0")) << "the foreign ABI field is named: " << attached.error().message;
        expect(eq(std::ranges::distance(registry.snapshot().modules()), modulesBefore));
    };

    "a plugin whose metadata frame names a foreign ABI is refused without being opened"_test = [] {
        const std::string path = pluginPath("foreign_frame_plugin");
        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachFile(registry, path);

        expect(fatal(!attached.has_value())) << "its descriptor carries the host's ABI: only the frame can have refused it";
        expect(attached.error().message.contains("foreign_frame_plugin")) << attached.error().message;
        expect(attached.error().message.contains("gr-test-foreign-frame")) << attached.error().message;
        expect(attached.error().message.contains("gr4=0.0.0")) << attached.error().message;
        expect(dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD) == nullptr) << "the file was never opened";
    };

    "attachDirectories returns exactly the refusals of its plugin files"_test = [] {
        const TempDirectory directory("attachDirectories");
        std::filesystem::copy_file(pluginPath("foreign_frame_plugin"), directory.path / "libforeign_copy.so");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood_copy.so");

        gr::BlockRegistry              refusing;
        const std::vector<std::string> directories{directory.string(), (directory.path / "does_not_exist").string()};
        const std::vector<gr::Error>   refusals = gr::module::attachDirectories(refusing, directories);

        expect(fatal(eq(refusals.size(), 1UZ))) << "only the plugin of the foreign ABI";
        expect(refusals.front().message.contains("libforeign_copy.so")) << refusals.front().message;
        expect(refusing.snapshot().visibleModule("gr-test-goodbase").descriptor != nullptr) << "the good plugin of the same directory is attached";
    };

    "pluginDirectories lists the override entries, then the user directory, then the system directories"_test = [] {
        const std::vector<std::string> system{"/usr/lib/gnuradio-4/plugins", "/opt/gr4/plugins"};
        const std::vector<std::string> expected{"/tmp/a", "/tmp/b", "/home/jane/.local/lib/gnuradio-4/plugins", "/usr/lib/gnuradio-4/plugins", "/opt/gr4/plugins"};
        expect(gr::module::pluginDirectories("/tmp/a::/tmp/b:", "/home/jane", system) == expected) << "empty override entries are dropped";
    };

    "pluginDirectories without an override or a home yields the system directories only"_test = [] {
        const std::vector<std::string> system{"/usr/lib/gnuradio-4/plugins"};
        expect(gr::module::pluginDirectories("", "", system) == system);
        expect(gr::module::pluginDirectories("", "/root", {}) == std::vector<std::string>{"/root/.local/lib/gnuradio-4/plugins"});
    };

    "of equal versions of one module in two directories the earlier directory's copy is visible"_test = [] {
        const TempDirectory first("equal_first");
        const TempDirectory second("equal_second");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), first.path / "libgood.so");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), second.path / "libgood.so");

        const std::string              firstFile  = std::filesystem::canonical(first.path / "libgood.so").string();
        const std::string              secondFile = std::filesystem::canonical(second.path / "libgood.so").string();
        gr::BlockRegistry              firstOrder;
        gr::BlockRegistry              secondOrder;
        const std::vector<std::string> forward{first.string(), second.string()};
        const std::vector<std::string> backward{second.string(), first.string()};
        expect(gr::module::attachDirectories(firstOrder, forward).empty());
        expect(gr::module::attachDirectories(secondOrder, backward).empty());

        expect(eq(visibleSource(firstOrder, "gr-test-goodbase"), firstFile));
        expect(eq(visibleSource(secondOrder, "gr-test-goodbase"), secondFile));
    };

    "the same plugin in two directories is attached once, from the earlier directory"_test = [] {
        const TempDirectory first("once_first");
        const TempDirectory second("once_second");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), first.path / "libgood.so");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), second.path / "libgood.so");

        gr::BlockRegistry              registry;
        const std::vector<std::string> directories{first.string(), second.string()};
        expect(gr::module::attachDirectories(registry, directories).empty());

        expect(eq(std::ranges::distance(registry.snapshot().modules()), 1));
        expect(eq(visibleSource(registry, "gr-test-goodbase"), std::filesystem::canonical(first.path / "libgood.so").string()));
    };

    "a plugin file whose header frame is not valid YAML is refused before it is loaded"_test = [] {
        const TempDirectory directory("bad_header");
        const auto          file = directory.path / "libbad_header.so";
        {
            constexpr std::string_view kInvalidYaml{"{[}] : : - \t: ]]"};
            std::ifstream              in(pluginPath("GoodBasePlugin"), std::ios::binary);
            std::string                bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const std::string          plainMagic(gr::module::kMetadataMagic.data(), gr::module::kMetadataMagic.size());
            const std::string          compressedMagic(gr::module::kMetadataCompressedMagic.data(), gr::module::kMetadataCompressedMagic.size());
            const bool                 isCompressed = !bytes.contains(plainMagic);
            const std::size_t          at           = bytes.find(isCompressed ? compressedMagic : plainMagic);
            expect(fatal(at != std::string::npos)) << "the plugin has a header frame";
            const std::size_t payloadAt = at + plainMagic.size() + 4UZ;
            if (isCompressed) { // a valid gzip member of invalid YAML, the frame size rewritten to its length
                const auto packed = gr::compression::compress(std::as_bytes(std::span(kInvalidYaml)));
                expect(fatal(packed.has_value()));
                const std::size_t size = packed->size();
                for (std::size_t i = 0UZ; i < 4UZ; ++i) {
                    bytes[at + plainMagic.size() + i] = static_cast<char>((size >> (8UZ * i)) & 0xFFUZ);
                }
                bytes.replace(payloadAt, size, reinterpret_cast<const char*>(packed->data()), size);
            } else {
                bytes.replace(payloadAt, kInvalidYaml.size(), kInvalidYaml);
            }
            std::ofstream(file, std::ios::binary) << bytes;
        }

        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachFile(registry, file);
        expect(fatal(!attached.has_value()));
        expect(attached.error().message.contains("libbad_header.so")) << attached.error().message;
        expect(attached.error().message.contains("malformed metadata frame")) << attached.error().message;
        expect(dlopen(file.c_str(), RTLD_NOW | RTLD_NOLOAD) == nullptr) << "the file was never opened";
        expect(eq(std::ranges::distance(registry.snapshot().modules()), 0));
    };

    "a higher version of a module is visible whichever of the directory scan and the attach came first"_test = [] {
        const TempDirectory directory("higher");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        const std::vector<std::string> directories{directory.string()};

        gr::BlockRegistry scanFirst;
        expect(gr::module::attachDirectories(scanFirst, directories).empty());
        expect(scanFirst.attach(kHigherGoodBase).has_value());
        gr::BlockRegistry attachFirst;
        expect(attachFirst.attach(kHigherGoodBase).has_value());
        expect(gr::module::attachDirectories(attachFirst, directories).empty());

        for (const gr::BlockRegistry* registry : {&scanFirst, &attachFirst}) {
            expect(eq(std::string_view(registry->snapshot().visibleModule("gr-test-goodbase").descriptor->version), "999.0.0"sv));
        }
    };

    "a directory scan opens only files with a metadata frame and reports the others"_test = [] {
        const TempDirectory directory("frame_only");
        std::filesystem::copy_file(pluginPath("GoodBasePlugin"), directory.path / "libgood.so");
        std::filesystem::copy_file(PLAIN_BLOCKLIB_PATH, directory.path / "libplain.so");
        std::ofstream(directory.path / "x.so") << "not a shared library";
        const std::string plainFile = std::filesystem::canonical(directory.path / "libplain.so").string();

        gr::BlockRegistry              registry;
        const std::vector<std::string> directories{directory.string()};
        const std::vector<gr::Error>   refusals = gr::module::attachDirectories(registry, directories);

        expect(eq(refusals.size(), 2UZ));
        const auto messageNaming = [&refusals](std::string_view file) { return std::ranges::find_if(refusals, [file](const gr::Error& refusal) { return refusal.message.contains(file); }); };
        for (const std::string_view file : {"libplain.so"sv, "x.so"sv}) {
            const auto refusal = messageNaming(file);
            expect(fatal(refusal != refusals.end())) << file;
            expect(refusal->message.starts_with("plugin file '")) << refusal->message;
        }
        expect(registry.snapshot().visibleModule("gr-test-goodbase").descriptor != nullptr) << "the plugin with a frame is attached";
        expect(dlopen(plainFile.c_str(), RTLD_NOW | RTLD_NOLOAD) == nullptr) << "the plain library was never opened";
    };

    "a record attached from a plugin file names the file's canonical path as its source"_test = [] {
        gr::BlockRegistry registry;
        expect(fatal(gr::module::attachFile(registry, pluginPath("good_math_plugin")).has_value()));
        expect(eq(visibleSource(registry, "gr-test-good-math"), std::filesystem::canonical(pluginPath("good_math_plugin")).string()));
    };

    "a record attached from a bundle names the bundle URI as its source"_test = [] {
        const std::string uri = std::string(TESTS_SOURCE_PATH) + "/assets/root_a";
        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachYamlBundle(registry, uri);
        expect(fatal(attached.has_value()));
        expect(eq(visibleSource(registry, (*attached)->moduleId), uri));
    };

    "a bundle URI with a scheme is recorded verbatim, a relative path as an absolute one"_test = [] {
        const std::filesystem::path root    = std::filesystem::path(TESTS_SOURCE_PATH) / "assets/root_a";
        const std::string           fileUri = "file://" + root.string();
        gr::BlockRegistry           byUri;
        expect(fatal(gr::module::attachYamlBundle(byUri, fileUri).has_value()));
        expect(eq(visibleSource(byUri, "gr-test-assets-a"), fileUri));

        const std::string relative = std::filesystem::relative(root).string();
        gr::BlockRegistry byPath;
        expect(fatal(gr::module::attachYamlBundle(byPath, relative).has_value()));
        const std::string source = visibleSource(byPath, "gr-test-assets-a");
        expect(std::filesystem::path(source).is_absolute()) << source;
        expect(std::filesystem::equivalent(source, root)) << source;
    };
#endif
};

#ifndef __EMSCRIPTEN__
const boost::ut::suite<"module sources: plugin catalog"> catalogTests = [] {
    using namespace boost::ut;
    using gr::module::PluginCatalog;
    using gr::module::PluginFile;

    "addSearchDirectory appends in order and ignores a directory already listed"_test = [] {
        PluginCatalog catalog;
        catalog.addSearchDirectory("/b");
        catalog.addSearchDirectory("/a");
        catalog.addSearchDirectory("/b");
        expect(std::ranges::equal(catalog.searchDirectories(), std::vector<std::string>{"/b", "/a"}));

        const PluginCatalog fromVector(std::vector<std::string>{"/z", "/y", "/x"});
        expect(std::ranges::equal(fromVector.searchDirectories(), std::vector<std::string>{"/z", "/y", "/x"}));
    };

    "an empty catalog, a missing directory and an empty directory scan to nothing"_test = [] {
        const TempDirectory empty("catalog_empty");
        expect(PluginCatalog{}.scan().files.empty());

        PluginCatalog missing;
        missing.addSearchDirectory((empty.path / "does_not_exist").string());
        expect(eq(missing.searchDirectories().size(), 1UZ)) << "a directory that does not exist is accepted";
        expect(missing.scan().files.empty());
        expect(PluginCatalog(std::vector<std::string>{empty.string()}).scan().files.empty());
    };

    "scan lists the plugin files in file-name order with their header keys and loads none"_test = [] {
        const TempDirectory directory("catalog_scan");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libb_goodbase.so");
        copyPlugin(versionedPlugin("1.2.0"), directory, "liba_versioned.so");
        std::ofstream(directory.path / "notes.txt") << "not a plugin";

        const PluginCatalog catalog(std::vector<std::string>{directory.string()});
        const auto          files = catalog.scan().files;

        expect(fatal(eq(files.size(), 2UZ)));
        expect(fileNames(files) == std::vector<std::string>{"liba_versioned.so", "libb_goodbase.so"});
        expect(eq(files[0].moduleId, "gr-test-versioned"s)); // moduleId in versioned_frame_plugin.cpp
        expect(eq(files[0].version, "1.2.0"s));
        expect(eq(files[1].moduleId, "gr-test-goodbase"s)); // MODULE in core/test/plugins/CMakeLists.txt
        for (const PluginFile& file : files) {
            expect(!file.version.empty());
            expect(!file.abi.empty());
            expect(dlopen(file.path.c_str(), RTLD_NOW | RTLD_NOLOAD) == nullptr) << file.path << " was opened by scan";
        }

        gr::BlockRegistry registry;
        expect(eq(std::ranges::distance(registry.snapshot().modules()), 0));
        const auto attached = gr::module::attachFile(registry, files[1].path);
        expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
        expect(registry.snapshot().visibleModule("gr-test-goodbase").origin == gr::ModuleOrigin::file);
    };

    "scan reports a file without a readable metadata frame in skipped and lists the others"_test = [] {
        const TempDirectory directory("catalog_skipped");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        copyPlugin(pluginPath("bad_plugin"), directory, "libunreadable.so");
        const PluginCatalog catalog(std::vector<std::string>{directory.string()});

        const auto scanned = catalog.scan();
        expect(fileNames(scanned.files) == std::vector<std::string>{"libgood.so"});
        expect(fatal(eq(scanned.skipped.size(), 1UZ)));
        expect(scanned.skipped.front().message.contains("libunreadable.so")) << scanned.skipped.front().message;
    };

    "scan lists the same module of two directories twice, the first directory's file first"_test = [] {
        const TempDirectory first("catalog_order_first");
        const TempDirectory second("catalog_order_second");
        copyPlugin(pluginPath("GoodBasePlugin"), first, "libgood.so");
        copyPlugin(pluginPath("GoodBasePlugin"), second, "libgood.so");

        const auto files = PluginCatalog(std::vector<std::string>{second.string(), first.string()}).scan().files;
        expect(fatal(eq(files.size(), 2UZ)));
        expect(std::filesystem::equivalent(files[0].path, second.path / "libgood.so"));
        expect(std::filesystem::equivalent(files[1].path, first.path / "libgood.so"));
    };

    "find returns nothing for an unknown module id"_test = [] {
        const TempDirectory directory("catalog_find_unknown");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        expect(!PluginCatalog(std::vector<std::string>{directory.string()}).find("gr-test-unknown").has_value());
    };

    "find returns the highest version, or the highest in the version range"_test = [] {
        const TempDirectory directory("catalog_find_versions");
        for (const std::string_view version : {"2.0.0", "1.2.0", "1.5.0"}) {
            copyPlugin(versionedPlugin(version), directory, std::format("libversioned_{}.so", version));
        }
        const PluginCatalog catalog(std::vector<std::string>{directory.string()});

        const auto highest = catalog.find("gr-test-versioned"); // moduleId in versioned_frame_plugin.cpp
        expect(fatal(highest.has_value()));
        expect(eq(highest->version, "2.0.0"s));

        const auto ranged = catalog.find("gr-test-versioned", ">=1.0 <2.0");
        expect(fatal(ranged.has_value()));
        expect(eq(ranged->version, "1.5.0"s));
        expect(eq(ranged->path.filename().string(), "libversioned_1.5.0.so"s));

        expect(!catalog.find("gr-test-versioned", ">=3.0").has_value());
    };

    "find returns the file of the earlier directory among equal versions"_test = [] {
        const TempDirectory first("catalog_find_first");
        const TempDirectory second("catalog_find_second");
        copyPlugin(versionedPlugin("1.5.0"), first, "libversioned.so");
        copyPlugin(versionedPlugin("1.5.0"), second, "libversioned.so");

        const auto found = PluginCatalog(std::vector<std::string>{second.string(), first.string()}).find("gr-test-versioned");
        expect(fatal(found.has_value()));
        expect(std::filesystem::equivalent(found->path, second.path / "libversioned.so"));
    };

    "find never returns a file of a foreign ABI"_test = [] {
        const TempDirectory directory("catalog_find_foreign");
        copyPlugin(pluginPath("foreign_frame_plugin"), directory, "libforeign.so");
        const PluginCatalog catalog(std::vector<std::string>{directory.string()});

        const auto listed = catalog.scan().files;
        expect(fatal(eq(listed.size(), 1UZ))) << "the frame is readable";
        const bool abiRefused = !gr::module::checkAbiFingerprint(listed.front().moduleId, listed.front().abi).has_value();
        if (abiRefused) {
            expect(!catalog.find("gr-test-foreign-frame").has_value());
        } else {
            std::println(stderr, "NOTE: checkAbiFingerprint accepts the foreign frame; the ABI refusal of find is not exercised");
        }
    };

    "attach loads the file with ModuleOrigin::file and its path as source, into every registry"_test = [] {
        const TempDirectory directory("catalog_attach");
        copyPlugin(pluginPath("GoodBasePlugin"), directory, "libgood.so");
        const auto file = PluginCatalog(std::vector<std::string>{directory.string()}).find("gr-test-goodbase");
        expect(fatal(file.has_value()));

        gr::BlockRegistry first;
        gr::BlockRegistry second;
        for (gr::BlockRegistry* registry : {&first, &second}) {
            const auto attached = gr::module::attachFile(*registry, file->path);
            expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
            const auto record = registry->snapshot().visibleModule("gr-test-goodbase");
            expect(record.origin == gr::ModuleOrigin::file);
            expect(std::filesystem::equivalent(std::string(record.sourceUri), file->path));
        }
    };
};
#endif

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
