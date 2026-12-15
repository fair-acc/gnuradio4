#include "PluginLoadingFixture.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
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
struct TempDirectory {
    std::filesystem::path path;

    explicit TempDirectory(std::string_view name) : path(std::filesystem::temp_directory_path() / std::format("qa_ModuleSources_{}_{}", ::getpid(), name)) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDirectory() { std::filesystem::remove_all(path); }
    TempDirectory(const TempDirectory&)            = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;

    [[nodiscard]] std::string string() const { return path.string(); }
};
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
        const std::filesystem::path directory = std::filesystem::temp_directory_path() / "qa_ModuleSources_attachDirectories";
        std::filesystem::remove_all(directory);
        std::filesystem::create_directories(directory);
        std::filesystem::copy_file(pluginPath("bad_plugin"), directory / "libbad_copy.so");
        std::filesystem::copy_file(pluginPath("good_math_plugin"), directory / "libgood_copy.so");

        gr::BlockRegistry              refusing;
        const std::vector<std::string> directories{directory.string(), (directory / "does_not_exist").string()};
        const std::vector<gr::Error>   refusals = gr::module::attachDirectories(refusing, directories);
        std::filesystem::remove_all(directory);

        expect(fatal(eq(refusals.size(), 1UZ))) << "only the plugin of the foreign ABI";
        expect(refusals.front().message.contains("libbad_copy.so")) << refusals.front().message;
        expect(refusing.contains("good::multiply<float32>")) << "the good plugin of the same directory is attached";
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
#endif
};

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
