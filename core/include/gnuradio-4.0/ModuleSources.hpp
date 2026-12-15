#ifndef GNURADIO_MODULE_SOURCES_HPP
#define GNURADIO_MODULE_SOURCES_HPP

#include <chrono>
#include <expected>
#include <filesystem>
#include <functional>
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

#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS) && !defined(__EMSCRIPTEN__)
/// opens `path` (keyed by its canonical path) unless it is already open and attaches its module with `ModuleOrigin::file`; one open file serves every registry;
/// a plain block library without `gr_module_descriptor_v1` stays loaded, attaches itself to the global registry and returns an empty `ModuleRef`
[[nodiscard]] std::expected<ModuleRef, Error> attachFile(BlockRegistry& registry, const std::filesystem::path& path);

/// attaches every plugin file of each directory, in file-name order; one `Error` per refused file
[[nodiscard]] std::vector<Error> attachDirectories(BlockRegistry& registry, std::span<const std::string> directories);

/// the search order for `attachDirectories`: the non-empty ':'-separated entries of `overridePath`, `<home>/.local/lib/gnuradio-4/plugins` (UAPI.9 user libraries) unless `home` is empty, then `systemDirectories`;
/// reads nothing but its arguments: hosts pass `GNURADIO4_PLUGIN_PATH`, `HOME` and the install directory; of equal versions of one module the earlier directory's wins
[[nodiscard]] std::vector<std::string> pluginDirectories(std::string_view overridePath, std::string_view home, std::span<const std::string> systemDirectories);
#endif

#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS)
/// attaches the files one after the other, each open finishing before the next starts (a browser main thread must not instantiate several side modules at once);
/// `done` runs once after the last file, with the first error naming its file (`registry` must outlive it); files after a failure still load, a failed path is not retried
void attachFilesAsync(BlockRegistry& registry, std::span<const std::string> pathsOrUris, std::function<void(std::expected<void, Error>)> done);
#endif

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
