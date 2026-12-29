#ifndef GNURADIO_MODULE_SOURCES_HPP
#define GNURADIO_MODULE_SOURCES_HPP

#include <chrono>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>

#if defined(EMBEDDED)
static_assert(false, "ModuleSources.hpp is not available under EMBEDDED: attach the compiled modules with BlockRegistry::attach");
#endif

/// Where modules come from besides the compiler: plugin files and YAML bundles.
/// A bundle is released when its last `ModuleRef` or block is; a plugin file, once opened, stays mapped for the life of the process.
/// One loading thread at a time: callers serialise the source functions; any thread natively, the main runtime thread on Emscripten.
namespace gr::module {

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__)
/// opens `path` (keyed by its canonical path) unless it is already open and attaches its module with `ModuleOrigin::file`; one open file serves every registry; a file whose metadata frame names a foreign ABI is refused without being opened;
/// a plain block library without `gr_module_descriptor_v1` stays loaded, attaches itself to the global registry and returns an empty `ModuleRef`
[[nodiscard]] std::expected<ModuleRef, Error> attachFile(BlockRegistry& registry, const std::filesystem::path& path);

/// attaches every plugin file of each directory, in file-name order; a file whose metadata frame cannot be read is not opened (a plain block library goes through `attachFile`); one `Error` per refused or skipped file
[[nodiscard]] std::vector<Error> attachDirectories(BlockRegistry& registry, std::span<const std::string> directories);

/// the search order for `attachDirectories`: the non-empty ':'-separated entries of `overridePath`, `<home>/.local/lib/gnuradio-4/plugins` (UAPI.9 user libraries) unless `home` is empty, then `systemDirectories`;
/// reads nothing but its arguments: hosts pass `GNURADIO4_PLUGIN_PATH`, `HOME` and the install directory; of equal versions of one module the earlier directory's wins
[[nodiscard]] std::vector<std::string> pluginDirectories(std::string_view overridePath, std::string_view home, std::span<const std::string> systemDirectories);

/// attaches what the `requires:` entries of `grcYaml` need and no attached module meets, in file order:
/// a `module:` from its `uri` if that is a local plugin file whose frame names the entry's id, a version in range and the host's ABI, else the highest in-range version among the frames of `directories` (of equal versions the earlier directory's);
/// a `bundle:` from its local `uri` (bundles are not searched); an http(s) `uri` is never fetched, a shadowed in-range version counts as met, nothing is pinned;
/// the first entry still unmet is an `Error` naming it, the `uri` tried and the directories searched, entries before it stay attached
[[nodiscard]] std::expected<void, Error> attachRequired(BlockRegistry& registry, std::string_view grcYaml, std::span<const std::string> directories);

/// a plugin file whose metadata frame was read: the keys of its header
struct PluginFile {
    std::filesystem::path path;
    std::string           moduleId;
    std::string           version;
    std::string           abi;
};

/// Directories to look for plugin files in, without loading any: the catalog only reads files, a plugin is attached on request.
/// A plain value, it holds no registry; the file rule is that of `attachDirectories` (a plugin file extension, in file-name order) and a file whose metadata frame cannot be read is not listed.
class PluginCatalog {
    std::vector<std::string> _directories;

public:
    PluginCatalog() = default;
    explicit PluginCatalog(std::vector<std::string> directories) : _directories(std::move(directories)) {}

    /// appends `directory` to the search order unless it is listed already; nothing is read
    void addSearchDirectory(std::string directory);

    [[nodiscard]] std::span<const std::string> searchDirectories() const noexcept { return _directories; }

    struct PluginScan {
        std::vector<PluginFile> files;
        std::vector<Error>      skipped;
    };
    /// the plugin files of every directory, in directory order and then file-name order
    [[nodiscard]] PluginScan scan() const;

    /// the file of the module `moduleId` with the highest version that is in `versionRange` (any, if empty) and has the host's ABI; of equal versions the earlier directory's
    [[nodiscard]] std::optional<PluginFile> find(std::string_view moduleId, std::string_view versionRange = {}) const;
};
#endif

#if defined(GR4_DYNAMIC_MODULES)
/// attaches the files one after the other, each open finishing before the next starts (a browser main thread must not instantiate several side modules at once);
/// `done` runs once after the last file, with the first error naming its file (`registry` must outlive it); files after a failure still load, a failed path is not retried
void attachFilesAsync(BlockRegistry& registry, std::span<const std::string> pathsOrUris, std::function<void(std::expected<void, Error>)> done);
#endif

/// the metadata frame of the plugin file `path` (the `.gr4meta` section of an ELF64 file, or the data section of a WASM module) as one YAML document: the module keys, then `blocks:`, `schedulers:` and `subgraphs:`;
/// the file is read, never loaded: the header frame and the fragment frames, joined in byte order, are one document; every offset is checked against the file size,
/// the section, the sum of the stored payloads and the sum of the inflated payloads are each capped at kMaxMetadataSize (a WASM data section holds all static data and is scanned in chunks),
/// frames of plain and compressed encoding in one file are refused; an `Error` names the file and the reason
[[nodiscard]] std::expected<std::string, Error> readModuleMetadata(const std::filesystem::path& path);

/// attaches the sub-graph definitions listed by `<uri>/index.yaml` (file or http, `uri` without trailing slash is joined with '/') as one module of `ModuleOrigin::yamlBundle`;
/// the index names the module with `bundle:` and `version:`, may name a `license:` and lists `assets:` (`file:`, `modified:`); the bundle is rebuilt, not reused, by each call
[[nodiscard]] std::expected<ModuleRef, Error> attachYamlBundle(BlockRegistry& registry, std::string_view uri);

/// an inner block of `definition` whose embedded `PLUGIN_VERSION` differs from the version of the module `registry` creates its type from is an `Error` naming it and `blockType`
[[nodiscard]] std::expected<void, Error> checkEmbeddedVersionConsistency(const BlockRegistry& registry, const property_map& definition, std::string_view blockType);

namespace detail {

[[nodiscard]] std::string assetsCacheDir();

[[nodiscard]] std::expected<std::string, pmt::yaml::ParseError> readUriToString(std::string_view uri);

/// "YYYY-MM-DD-HH:MM:SS" in UTC
[[nodiscard]] std::expected<std::chrono::sys_seconds, pmt::yaml::ParseError> parseTimestamp(const std::string& ts);

[[nodiscard]] std::string uriToCacheFilename(std::string_view uri);

} // namespace detail

} // namespace gr::module

#endif // GNURADIO_MODULE_SOURCES_HPP
