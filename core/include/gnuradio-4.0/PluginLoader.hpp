#ifndef GNURADIO_PLUGIN_LOADER_HPP
#define GNURADIO_PLUGIN_LOADER_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <print>

#if defined(_LIBCPP_VERSION)
#endif

#include "BlockRegistry.hpp"

#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/PluginMetadata.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>

#ifdef INTERNAL_ENABLE_BLOCK_PLUGINS
#include <gnuradio-4.0/SharedLibrary.hpp>
#endif

#include <gnuradio-4.0/Profiler.hpp>

namespace gr {

using namespace std::string_literals;
using namespace std::string_view_literals;

// Forward declaration needed for instantiateBlockFromYamlDefinition before PluginLoader is fully defined.
class PluginLoader;

namespace detail {

using gr::pmt::yaml::ParseError;

template<typename R>
R optionalMapAt(const auto& map, std::string_view key, auto defaultResult) {
    if (auto it = map.find(std::string(key)); it != map.cend()) {
        return it->second;
    } else {
        return defaultResult;
    }
}

inline std::string joinUri(const std::string& base, const std::string& file) {
    return base.empty()          ? file        //
           : base.ends_with('/') ? base + file //
                                 : base + '/' + file;
}

// defined in PluginLoader.cpp: reading a URI needs the file/HTTP reader, whose HTTP arm is compiled against cpr and
// so requires exceptions -- keeping it out of this header lets an exception-free translation unit include core
[[nodiscard]] std::expected<std::string, ParseError> readUriToString(std::string_view uri);

inline std::expected<std::chrono::sys_seconds, ParseError> parseTimestamp(const std::string& ts) {
    // "YYYY-MM-DD-HH:MM:SS", field by field: libc++ has no `std::chrono::parse`
    constexpr std::string_view kLayout       = "0000-00-00-00:00:00";
    const auto                 matchesLayout = [](char c, char layout) { return layout == '0' ? c >= '0' && c <= '9' : c == layout; };
    const auto                 field         = [&ts](std::size_t at, std::size_t width) {
        unsigned value = 0U;
        std::from_chars(ts.data() + at, ts.data() + at + width, value);
        return value;
    };
    if (std::ranges::equal(ts, kLayout, matchesLayout)) {
        const std::chrono::year_month_day ymd{std::chrono::year{static_cast<int>(field(0UZ, 4UZ))}, std::chrono::month{field(5UZ, 2UZ)}, std::chrono::day{field(8UZ, 2UZ)}};
        const std::chrono::hours          hours{field(11UZ, 2UZ)};
        const std::chrono::minutes        minutes{field(14UZ, 2UZ)};
        const std::chrono::seconds        seconds{field(17UZ, 2UZ)};
        if (ymd.ok() && hours < std::chrono::days{1} && minutes < std::chrono::hours{1} && seconds <= std::chrono::minutes{1}) { // 60 s: a leap second
            return std::chrono::sys_days{ymd} + hours + minutes + seconds;
        }
    }
    return std::unexpected(ParseError{.message = std::format("Invalid timestamp {}", ts)});
}

inline std::string uriToCacheFilename(std::string_view uri) {
    // FNV-1a 64-bit: deterministic across runs, collision-resistant, NAME_MAX-safe.
    constexpr std::uint64_t fnvOffset = 0xcbf29ce484222325ULL;
    constexpr std::uint64_t fnvPrime  = 0x100000001b3ULL;
    std::uint64_t           hash      = fnvOffset;
    for (char c : uri) {
        hash ^= static_cast<std::uint8_t>(c);
        hash *= fnvPrime;
    }
    return std::format("{:016x}", hash);
}

struct YamlDefinitionsLoader {
    struct Definition {
        gr::property_map   definition;
        gr_plugin_metadata metadata;
    };

    static std::string assetsCacheDir() {
        if (const char* env = ::getenv("GR_DATA_CACHE_DIR"); env != nullptr) {
            return std::string(env);
        } else {
            return std::string(GR_DATA_CACHE_DIR);
        }
    }

    std::unordered_map<std::string, Definition> _definitionForBlockName;

    explicit YamlDefinitionsLoader(std::span<const std::string> uris) { loadBlockDefinitions(uris); }

    YamlDefinitionsLoader(const YamlDefinitionsLoader&)            = delete;
    YamlDefinitionsLoader& operator=(const YamlDefinitionsLoader&) = delete;

    void loadBlockDefinitions(std::span<const std::string> uris) {
        const auto      cacheDir = std::filesystem::path(assetsCacheDir()) / "asset_cache";
        std::error_code createEc;
        std::filesystem::create_directories(cacheDir, createEc);
        const bool cacheAvailable = !createEc && std::filesystem::is_directory(cacheDir);
        if (!cacheAvailable) {
            std::println("warning: plugin cache directory {} is not available; caching disabled", cacheDir.string());
        }

        auto getMapField = []<typename R>(const auto& map, const auto& key, const R& defaultValue) -> R {
            auto it = map.find(key);
            if (it == map.cend()) {
                return defaultValue;
            }
            // Tensor<Value> decode requires Value::_resource for sub-Value allocations.
            const gr::Value entry = (*it).second;
            if constexpr (std::same_as<R, gr::property_map>) {
                if (auto opt = entry.get_if<gr::property_map>()) {
                    return opt->owned(map.resource());
                }
                return defaultValue;
            } else {
                return entry.value_or(defaultValue);
            }
        };

        for (const auto& uriBase : uris) {
            // Note: If all this was expected-based, this could have been a chain of and_then calls
            const auto indexContent = readUriToString(joinUri(uriBase, "index.yaml"));
            if (!indexContent) {
                continue;
            }
            const auto indexMap = gr::pmt::yaml::deserialize(*indexContent);
            if (!indexMap) {
                continue;
            }
            const auto assetsList = getMapField(*indexMap, "assets", gr::Tensor<gr::Value>{});
            for (const gr::Value& assetEntry : assetsList) {
                const auto assetMap = assetEntry.get_if<gr::property_map>();
                if (!assetMap) {
                    continue;
                }
                const auto file = getMapField(*assetMap, "file", std::string());
                if (file.empty()) {
                    continue;
                }

                const auto blockUri = joinUri(uriBase, file);

                std::expected<std::string, ParseError> blockContent;
                if (cacheAvailable) {
                    const auto modified     = getMapField(*assetMap, "modified", "undefined"s);
                    const auto modifiedTime = parseTimestamp(modified);
                    const auto cachePath    = cacheDir / uriToCacheFilename(blockUri);
                    if (const bool cacheHit = modifiedTime && std::filesystem::exists(cachePath) && std::chrono::file_clock::to_sys(std::filesystem::last_write_time(cachePath)) >= *modifiedTime; cacheHit) {
                        blockContent = readUriToString(cachePath.string());
                    } else {
                        blockContent = readUriToString(blockUri);
                        if (blockContent) {
                            if (std::ofstream f(cachePath); f) {
                                f << *blockContent;
                            }
                        }
                    }
                } else {
                    blockContent = readUriToString(blockUri);
                }
                if (!blockContent) {
                    continue;
                }

                auto blockMap = gr::pmt::yaml::deserialize(*blockContent);
                if (!blockMap) {
                    continue;
                }

                const auto meta  = getMapField(*blockMap, "definition_metadata", gr::property_map{});
                auto       field = [&](const auto& key) -> std::string {
                    const auto it = meta.find(std::string_view{key});
                    return it != meta.end() ? std::string{(*it).second.value_or(std::string_view{})} : std::string{};
                };
                gr_plugin_metadata metadata{
                    .plugin_name    = field("plugin_name"),    //
                    .plugin_author  = field("plugin_author"),  //
                    .plugin_license = field("plugin_license"), //
                    .plugin_version = field("plugin_version"),
                    .block_type     = field("block_type"), //
                };

                if (metadata.block_type.empty()) {
                    continue;
                }

                auto blockType = metadata.block_type;
                _definitionForBlockName.insert_or_assign(std::move(blockType), Definition{std::move(*blockMap), std::move(metadata)});
            }
        }
    }

    std::optional<Definition> definitionForBlockName(std::string_view name) const { //
        return detail::optionalMapAt<std::optional<Definition>>(_definitionForBlockName, name, std::nullopt);
    }
};

[[nodiscard]] std::expected<void, gr::Error> checkEmbeddedVersionConsistency(const std::unordered_map<std::string, YamlDefinitionsLoader::Definition>& knownDefs, const YamlDefinitionsLoader::Definition& def);

std::expected<std::shared_ptr<gr::BlockModel>, gr::Error> instantiateBlockFromYamlDefinition(gr::PluginLoader& loader, const YamlDefinitionsLoader::Definition& def) noexcept;

} // namespace detail

#ifdef INTERNAL_ENABLE_BLOCK_PLUGINS

/// a loaded plugin file: owns the library and, once attached, the attachment of its module descriptor
namespace detail {
/// owns `library` until the process exits: a plain block library attaches itself to the global registry when loaded, and closing it would leave that registry pointing into unmapped memory
void keepLoadedUntilExit(SharedLibrary&& library);
} // namespace detail

class PluginHandler {
private:
    SharedLibrary             _library;
    const module::Descriptor* _descriptor = nullptr;
    BlockRegistry*            _attachedTo = nullptr;
    std::string               _status;

    [[nodiscard]] bool bindDescriptor() {
        const auto descriptorFn = _library.resolve<const module::Descriptor*() noexcept>("gr_module_descriptor_v1");
        if (!descriptorFn) {
            _status = "the plugin file does not export gr_module_descriptor_v1";
            detail::keepLoadedUntilExit(std::move(_library));
            return false;
        }
        _descriptor = (*descriptorFn)();
        if (_descriptor == nullptr) {
            _status     = "gr_module_descriptor_v1 returned no descriptor";
            std::ignore = _library.unload();
            return false;
        }
        return true;
    }

    void release() {
        if (_attachedTo != nullptr) {
            std::ignore = _attachedTo->detach(*_descriptor);
        }
        _attachedTo = nullptr;
        _descriptor = nullptr;
        std::ignore = _library.unload();
    }

public:
    PluginHandler() = default;

    /// Synchronous open (native). On Emscripten this fails — use loadAsync().
    explicit PluginHandler(const std::string& plugin_file) {
        auto open = _library.load(plugin_file);
        if (!open) {
            _status = open.error().message.empty() ? "Failed to load the plugin file" : open.error().message;
            return;
        }
        std::ignore = bindDescriptor();
    }

    PluginHandler(const PluginHandler&)            = delete;
    PluginHandler& operator=(const PluginHandler&) = delete;

    PluginHandler(PluginHandler&& other) noexcept : _library(std::move(other._library)), _descriptor(std::exchange(other._descriptor, nullptr)), _attachedTo(std::exchange(other._attachedTo, nullptr)), _status(std::move(other._status)) {}

    PluginHandler& operator=(PluginHandler&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        release();
        _library    = std::move(other._library);
        _descriptor = std::exchange(other._descriptor, nullptr);
        _attachedTo = std::exchange(other._attachedTo, nullptr);
        _status     = std::move(other._status);
        return *this;
    }

    ~PluginHandler() { release(); }

    /// Completes when the library is open and its descriptor is resolved.
    /// On native platforms done runs before loadAsync returns.
    void loadAsync(const std::string& plugin_file, std::function<void(std::expected<void, Error>)> done) {
        if (!done) {
            return;
        }
        release();

        _library.loadAsync(plugin_file, [this, done = std::move(done)](std::expected<void, Error> open) mutable {
            if (!open) {
                _status = open.error().message.empty() ? "Failed to load the plugin file" : open.error().message;
                done(std::unexpected(Error{_status}));
                return;
            }
            if (!bindDescriptor()) {
                done(std::unexpected(Error{_status}));
                return;
            }
            done({});
        });
    }

    /// attaches the descriptor as a file module; the handler detaches it again when it is destroyed
    [[nodiscard]] std::expected<void, Error> attachTo(BlockRegistry& registry) {
        auto attached = registry.attach(*_descriptor, ModuleOrigin::file);
        if (attached) {
            _attachedTo = &registry;
        }
        return attached;
    }

    explicit operator bool() const { return _descriptor != nullptr; }

    [[nodiscard]] const std::string& status() const { return _status; }

    [[nodiscard]] const module::Descriptor* descriptor() const { return _descriptor; }
};

#endif // INTERNAL_ENABLE_BLOCK_PLUGINS

class PluginLoader {
private:
    detail::YamlDefinitionsLoader _yamlRegistry;
    BlockRegistry*                _registry;

#ifdef INTERNAL_ENABLE_BLOCK_PLUGINS
    std::vector<PluginHandler>                   _pluginHandlers;
    std::unordered_map<std::string, std::string> _failedPlugins;
    std::unordered_set<std::string>              _loadedPluginFiles;
    std::vector<std::string>                     _pluginSearchPaths;

    std::expected<void, Error> registerHandler(PluginHandler&& handler, const std::string& fileString) {
        if (!handler) {
            _failedPlugins[fileString] = handler.status();
            return std::unexpected(Error{handler.status()});
        }
        if (auto attached = handler.attachTo(*_registry); !attached) {
            _failedPlugins[fileString] = attached.error().message;
            return attached;
        }
        _pluginHandlers.push_back(std::move(handler));
        return {};
    }

    void loadPluginFileSync(const std::filesystem::path& file) {
        const auto fileString = file.string();
        if (_loadedPluginFiles.contains(fileString)) {
            return;
        }
        _loadedPluginFiles.insert(fileString);
        std::ignore = registerHandler(PluginHandler(fileString), fileString);
    }
#endif

public:
    PluginLoader(BlockRegistry& registry, std::span<const std::string> paths)
        : _yamlRegistry(paths), _registry(&registry)
#ifdef INTERNAL_ENABLE_BLOCK_PLUGINS
          ,
          _pluginSearchPaths(paths.begin(), paths.end())
#endif
    {
#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS) && !defined(__EMSCRIPTEN__)
        // Native: directory scan + synchronous open (loadAsync completes inline).
        // Emscripten: open is asynchronous; use loadPluginAsync / loadPluginsAsync before expecting plugin block types.
        for (const auto& pathStr : _pluginSearchPaths) {
            const std::filesystem::path directory(pathStr);
            if (!std::filesystem::is_directory(directory)) {
                continue;
            }
            for (const auto& file : std::filesystem::directory_iterator{directory}) {
                if (file.is_regular_file() && detail::isPluginFileExtension(file.path())) {
                    loadPluginFileSync(file.path());
                }
            }
        }
#endif
    }

    BlockRegistry& registry() { return *_registry; }

#ifdef INTERNAL_ENABLE_BLOCK_PLUGINS
    const auto& plugins() const { return _pluginHandlers; }

    const auto& failedPlugins() const { return _failedPlugins; }

    /// Load a single plugin file or URL (Emscripten side module path/URL or native .so/.dll).
    void loadPluginAsync(std::string_view pathOrUri, std::function<void(std::expected<void, Error>)> done) {
        const std::string fileString(pathOrUri);
        if (_loadedPluginFiles.contains(fileString)) {
            if (done) {
                done({});
            }
            return;
        }
        _loadedPluginFiles.insert(fileString);

        // Heap-allocate so the PluginHandler outlives an asynchronous emscripten_dlopen.
        struct Pending {
            PluginHandler handler;
        };
        auto pending = std::make_shared<Pending>();
        pending->handler.loadAsync(fileString, [this, fileString, done = std::move(done), pending](std::expected<void, Error> result) mutable {
            if (!result || !pending->handler) {
                const std::string status   = pending->handler ? pending->handler.status() : (result ? "unknown plugin error" : result.error().message);
                _failedPlugins[fileString] = status;
                if (done) {
                    done(std::unexpected(Error{status}));
                }
                return;
            }
            std::expected<void, Error> registered = registerHandler(std::move(pending->handler), fileString);
            if (done) {
                done(std::move(registered));
            }
        });
    }

    /// Scan recorded plugin directories and load every matching plugin file asynchronously.
    /// On native platforms each open completes before the next starts and done runs at the end
    /// of this call. On Emscripten done runs after the last side module has been linked.
    /// Directory discovery does not work for browser URL layouts; prefer the explicit-path
    /// overload (and sequential=true on the main thread) for WASM hosts.
    void loadPluginsAsync(std::function<void(std::expected<void, Error>)> done) {
        std::vector<std::string> candidates;
        for (const auto& pathStr : _pluginSearchPaths) {
            const std::filesystem::path directory(pathStr);
            std::error_code             ec;
            if (!std::filesystem::is_directory(directory, ec)) {
                continue;
            }
            for (const auto& file : std::filesystem::directory_iterator{directory, ec}) {
                if (ec) {
                    break;
                }
                if (file.is_regular_file() && detail::isPluginFileExtension(file.path())) {
                    candidates.push_back(file.path().string());
                }
            }
        }
        loadPluginsAsync(candidates, std::move(done), /*sequential=*/false);
    }

    /// Load an explicit list of plugin files or URLs (Emscripten side-module paths or native .so/.dll).
    /// When sequential is true, each open finishes before the next starts — preferred on WASM
    /// where parallel SIDE_MODULE instantiate on the browser main thread freezes the UI.
    void loadPluginsAsync(std::span<const std::string> pathsOrUris, std::function<void(std::expected<void, Error>)> done, bool sequential = false) {
        if (pathsOrUris.empty()) {
            if (done) {
                done({});
            }
            return;
        }

        if (sequential) {
            struct State {
                std::vector<std::string>                        paths;
                std::size_t                                     index = 0;
                std::function<void(std::expected<void, Error>)> done;
                Error                                           firstError;
                bool                                            hasError = false;
            };
            auto state = std::make_shared<State>();
            state->paths.assign(pathsOrUris.begin(), pathsOrUris.end());
            state->done = std::move(done);

            auto loadNext = std::make_shared<std::function<void()>>();
            *loadNext     = [this, state, loadNext]() {
                if (state->index >= state->paths.size()) {
                    if (state->done) {
                        if (state->hasError) {
                            state->done(std::unexpected(state->firstError));
                        } else {
                            state->done({});
                        }
                    }
                    return;
                }
                const std::string path = state->paths[state->index++];
                loadPluginAsync(path, [state, loadNext](std::expected<void, Error> r) {
                    if (!r && !state->hasError) {
                        state->hasError   = true;
                        state->firstError = r.error();
                    }
                    (*loadNext)();
                });
            };
            (*loadNext)();
            return;
        }

        struct State {
            std::atomic<std::size_t>                        remaining{0};
            std::function<void(std::expected<void, Error>)> done;
            Error                                           firstError;
            std::atomic<bool>                               hasError{false};
        };
        auto state       = std::make_shared<State>();
        state->remaining = pathsOrUris.size();
        state->done      = std::move(done);

        for (const auto& path : pathsOrUris) {
            loadPluginAsync(path, [state](std::expected<void, Error> r) {
                if (!r) {
                    bool expected = false;
                    if (state->hasError.compare_exchange_strong(expected, true)) {
                        state->firstError = r.error();
                    }
                }
                if (state->remaining.fetch_sub(1) == 1 && state->done) {
                    if (state->hasError.load()) {
                        state->done(std::unexpected(state->firstError));
                    } else {
                        state->done({});
                    }
                }
            });
        }
    }

#endif // INTERNAL_ENABLE_BLOCK_PLUGINS

    std::vector<std::string> availableBlocks() const {
        std::vector<std::string> result;
        for (const module::InstanceEntry& entry : _registry->blocks()) {
            if (!entry.name.empty()) {
                result.emplace_back(entry.name);
            }
            result.emplace_back(entry.typeName);
        }
        std::ranges::copy(_yamlRegistry._definitionForBlockName | std::views::keys, std::back_inserter(result));
        std::ranges::sort(result);
        result.erase(std::ranges::unique(result).begin(), result.end());
        return result;
    }

    std::shared_ptr<gr::BlockModel> instantiate(std::string_view name, const property_map& params = property_map{}) {
        if (auto result = _registry->create(name, params)) {
            return std::move(*result);
        }

        if (const auto def = _yamlRegistry.definitionForBlockName(name)) {
            auto result = detail::instantiateBlockFromYamlDefinition(*this, *def);
            if (!result) {
                gr::log::error("YAML block instantiation failed for '{}': {} ({})", name, result.error().message, result.error().location());
                return {};
            }
            return *result;
        }

        gr::log::warning("block '{}' is neither in the registry nor a YAML definition", name);
        return {};
    }

    std::shared_ptr<gr::SchedulerModel> instantiateScheduler(std::string_view name, const property_map& params = property_map{}) {
        if (!_registry->containsScheduler(name)) {
            gr::log::warning("scheduler '{}' is not in the registry", name);
            return {};
        }
        auto result = _registry->createScheduler(name, params);
        if (!result) {
            gr::log::error("scheduler '{}' failed to instantiate: {}", name, result.error().message);
            return {};
        }
        return std::move(*result);
    }

    std::vector<std::string> availableSchedulers() const {
        std::vector<std::string> result;
        for (const module::InstanceEntry& entry : _registry->schedulers()) {
            result.emplace_back(entry.name.empty() ? entry.typeName : entry.name);
            result.emplace_back(entry.typeName);
        }
        std::ranges::sort(result);
        result.erase(std::ranges::unique(result).begin(), result.end());
        return result;
    }

    bool isBlockAvailable(std::string_view block) const { return _registry->contains(block); }

    bool isSchedulerAvailable(std::string_view scheduler) const { return _registry->containsScheduler(scheduler); }

    const auto& definitionForBlockName() const { return _yamlRegistry._definitionForBlockName; }
};

PluginLoader& globalPluginLoader();

} // namespace gr

#endif // GNURADIO_PLUGIN_LOADER_HPP
