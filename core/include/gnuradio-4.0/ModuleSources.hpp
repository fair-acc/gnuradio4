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

#if defined(EMBEDDED)
static_assert(false, "ModuleSources.hpp is not available under EMBEDDED: attach the compiled modules with BlockRegistry::attach");
#endif

namespace gr::pmt::yaml {
struct ParseError;
}

/// Where modules come from besides the compiler: plugin files and YAML bundles.
/// A bundle is released when its last `ModuleRef` or block is; a plugin file, once opened, stays mapped for the life of the process.
/// Natively the source functions may be called from any thread and open and attach one file at a time; on Emscripten they run on the main runtime thread.
namespace gr::module {

namespace key {
inline constexpr std::string_view kModules     = "modules"; ///< `ListModules` reply: a list of module maps
inline constexpr std::string_view kModule      = "module";  ///< request and module map: the module id, e.g. gr-spectrum
inline constexpr std::string_view kVersion     = "version"; ///< module map: the visible version; `SetModuleEnabled` request: a version range, empty for any
inline constexpr std::string_view kLicense     = "license";
inline constexpr std::string_view kDescription = "description";
inline constexpr std::string_view kFile        = "file";
inline constexpr std::string_view kBlocks      = "blocks";   ///< module map: the block families it registers, if the file could be read
inline constexpr std::string_view kLoaded      = "loaded";   ///< module map: true when attached to the registry
inline constexpr std::string_view kEnabled     = "enabled";  ///< `SetModuleEnabled` request: true attaches the module, false detaches it
inline constexpr std::string_view kOrigin      = "origin";   ///< module map: `builtin`, `file` or `yamlBundle`, of the visible version
inline constexpr std::string_view kVersions    = "versions"; ///< module map: one map per attached version and per available plugin file
inline constexpr std::string_view kPinned      = "pinned";   ///< `SetModuleEnabled` request: true pins the attached or chosen version; version map: it is visible by a pin
inline constexpr std::string_view kUri         = "uri";      ///< `SetModuleEnabled` request on Emscripten: the side module to attach, under an allowed origin

// `RegistryTypeFacts` reply, a type's `TypeFacts`: an absent list or text is not stated, as for a YAML bundle, which states no ports or settings
inline constexpr std::string_view kSettings          = "settings";           ///< the settings the type declares, one map each
inline constexpr std::string_view kInheritedSettings = "inherited_settings"; ///< the settings every block inherits from gr::Block
inline constexpr std::string_view kName              = "name";               ///< setting and port map
inline constexpr std::string_view kValueType         = "type";               ///< setting and port map: the portable value type; `enum` for an enum
inline constexpr std::string_view kEnumType          = "enum_type";
inline constexpr std::string_view kEnumValues        = "enum_values";
inline constexpr std::string_view kDocumentation     = "documentation";
inline constexpr std::string_view kUnit              = "unit";
inline constexpr std::string_view kVisible           = "visible";
inline constexpr std::string_view kMin               = "min"; ///< setting map: in the setting's type, absent: no limit
inline constexpr std::string_view kMax               = "max";
inline constexpr std::string_view kStream            = "stream"; ///< port map: false for a message port
inline constexpr std::string_view kSynchronous       = "synchronous";
inline constexpr std::string_view kOptional          = "optional";
inline constexpr std::string_view kSize              = "size"; ///< port map of a port list: its ports, 0 for a list sized at run time
inline constexpr std::string_view kGlyph             = "glyph";
inline constexpr std::string_view kOutline           = "outline";
inline constexpr std::string_view kShape             = "shape";
inline constexpr std::string_view kDrawable          = "Drawable"; ///< a map of `Category` and `Toolkit`
inline constexpr std::string_view kGraphs            = "graphs";   ///< the type's flow graphs, one map of `role`, `name` and `yaml` each
inline constexpr std::string_view kRole              = "role";     ///< graph map: `Example`, `Test` or `Benchmark`
} // namespace key

struct ModuleVersion {
    std::string version{};
    std::string file{};
    bool        loaded = false;
    bool        pinned = false;
};

struct ModuleInfo {
    std::string                module{};
    std::string                version{};
    std::string                license{};
    std::string                description{};
    std::string                file{};
    ModuleOrigin               origin = ModuleOrigin::file;
    std::vector<std::string>   blocks{};
    std::vector<ModuleVersion> versions{};
    bool                       loaded = false;
};

[[nodiscard]] property_map serializeModule(const ModuleInfo& info);
/// the `ListModules` payload
[[nodiscard]] property_map serializeModules(std::span<const ModuleInfo> modules);

/// every module attached to `registry` but those of an empty id, one entry per id, sorted by it: the visible record's keys and every attached version
[[nodiscard]] std::vector<ModuleInfo> loadedModules(const BlockRegistry& registry);
/// detaches the attached plugin-file version of `moduleId` in `versionRange` (any, if empty): the visible one, else the highest; built-in and bundle modules are refused.
/// Blocks already created from it keep it alive until they are destroyed; the plugin file stays mapped
[[nodiscard]] std::expected<ModuleInfo, Error> disableModule(BlockRegistry& registry, std::string_view moduleId, std::string_view versionRange = {});

#if defined(GR4_DYNAMIC_MODULES)
/// a `ListModules` or `SetModuleEnabled` request as plain values, read on the scheduler's thread
struct ModuleRequest {
    enum class Action : std::uint8_t { list, enable, disable };
    Action                   action = Action::list;
    std::string              module{};
    std::string              versionRange{};
    std::string              uri{};
    bool                     pin = false;
    std::vector<std::string> directories{};    ///< the plugin catalog's search order
    std::vector<std::string> allowedOrigins{}; ///< where a `uri` may come from, each `scheme://host[:port]`
};

struct ModuleAnswer {
    std::expected<property_map, Error> reply;
    std::optional<property_map>        modulesAfterChange; ///< the `ListModules` payload, after a request that changed the registry
};

/// answers `request` against the global block registry off the caller's thread, after every request queued before it: on the I/O pool natively, on the main runtime thread on Emscripten;
/// `deliver` runs once, on that thread, also after the caller is gone
void queueModuleRequest(ModuleRequest request, std::function<void(ModuleAnswer)> deliver);
#endif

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

/// the loaded modules and the available plugin files with the host's ABI, one entry per module id, sorted by it: an id that is not attached has the keys of its highest available version
[[nodiscard]] std::vector<ModuleInfo> listModules(const BlockRegistry& registry, const PluginCatalog& catalog);
/// a no-op if a version of `moduleId` in `versionRange` (any, if empty) is attached, else attaches the file `PluginCatalog::find` chooses; `pin` then makes that version the visible one
[[nodiscard]] std::expected<ModuleInfo, Error> enableModule(BlockRegistry& registry, const PluginCatalog& catalog, std::string_view moduleId, std::string_view versionRange = {}, bool pin = false);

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

/// `uri` starts with one of `allowedOrigins` (each `scheme://host[:port]`) followed by '/'
[[nodiscard]] bool isAllowedOrigin(std::string_view uri, std::span<const std::string> allowedOrigins);

[[nodiscard]] std::string assetsCacheDir();

[[nodiscard]] std::expected<std::string, pmt::yaml::ParseError> readUriToString(std::string_view uri);

/// "YYYY-MM-DD-HH:MM:SS" in UTC
[[nodiscard]] std::expected<std::chrono::sys_seconds, pmt::yaml::ParseError> parseTimestamp(const std::string& ts);

[[nodiscard]] std::string uriToCacheFilename(std::string_view uri);

} // namespace detail

} // namespace gr::module

#endif // GNURADIO_MODULE_SOURCES_HPP
