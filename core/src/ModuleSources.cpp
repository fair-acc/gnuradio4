#include <gnuradio-4.0/ModuleSources.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <ranges>

#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>
#include <gnuradio-4.0/SharedLibrary.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>

namespace gr::module {

namespace detail {

std::string assetsCacheDir() {
    if (const char* env = ::getenv("GR_DATA_CACHE_DIR"); env != nullptr) {
        return std::string(env);
    } else {
        return std::string(GR_DATA_CACHE_DIR);
    }
}

std::expected<std::string, pmt::yaml::ParseError> readUriToString(std::string_view uri) {
    gr::algorithm::fileio::ReaderConfig config;
    auto                                readerExp = gr::algorithm::fileio::readAsync(uri, config);
    if (!readerExp) {
        return std::unexpected(pmt::yaml::ParseError{.message = "Failed to read URI"});
    }
    auto bytesExp = readerExp->get();
    if (!bytesExp) {
        return std::unexpected(pmt::yaml::ParseError{.message = "Failed to read URI"});
    }
    return std::string(bytesExp->begin(), bytesExp->end());
}

std::expected<std::chrono::sys_seconds, pmt::yaml::ParseError> parseTimestamp(const std::string& ts) {
    // "YYYY-MM-DD-HH:MM:SS", field by field: libc++ has no `std::chrono::parse`
    constexpr std::string_view kTimestampLayout = "0000-00-00-00:00:00";
    const auto                 matchesLayout    = [](char c, char layout) { return layout == '0' ? c >= '0' && c <= '9' : c == layout; };
    const auto                 field            = [&ts](std::size_t at, std::size_t width) {
        unsigned value = 0U;
        std::from_chars(ts.data() + at, ts.data() + at + width, value);
        return value;
    };
    if (std::ranges::equal(ts, kTimestampLayout, matchesLayout)) {
        const std::chrono::year_month_day ymd{std::chrono::year{static_cast<int>(field(0UZ, 4UZ))}, std::chrono::month{field(5UZ, 2UZ)}, std::chrono::day{field(8UZ, 2UZ)}};
        const std::chrono::hours          hours{field(11UZ, 2UZ)};
        const std::chrono::minutes        minutes{field(14UZ, 2UZ)};
        const std::chrono::seconds        seconds{field(17UZ, 2UZ)};
        if (ymd.ok() && hours < std::chrono::days{1} && minutes < std::chrono::hours{1} && seconds <= std::chrono::minutes{1}) { // 60 s: a leap second
            return std::chrono::sys_days{ymd} + hours + minutes + seconds;
        }
    }
    return std::unexpected(pmt::yaml::ParseError{.message = std::format("Invalid timestamp {}", ts)});
}

std::string uriToCacheFilename(std::string_view uri) {
    // FNV-1a 64-bit: deterministic across runs, collision-resistant, NAME_MAX-safe.
    constexpr std::uint64_t kFnvOffset = 0xcbf29ce484222325ULL;
    constexpr std::uint64_t kFnvPrime  = 0x100000001b3ULL;
    std::uint64_t           hash       = kFnvOffset;
    for (char c : uri) {
        hash ^= static_cast<std::uint8_t>(c);
        hash *= kFnvPrime;
    }
    return std::format("{:016x}", hash);
}

} // namespace detail

namespace {

struct YamlBundle : Descriptor {
    std::string                                   moduleIdText;
    std::string                                   versionText;
    std::string                                   licenseText;
    std::vector<std::string>                      blockTypes;
    std::vector<property_map>                     definitions; // parallel to `blockTypes` and `entries`
    std::vector<InstanceEntry>                    entries;
    std::array<std::span<const InstanceEntry>, 1> units;
    Tables                                        tables;
};

#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS)
struct LoadedFile {
    SharedLibrary     library;
    std::string       source;               // loadedFileKey of the path
    const Descriptor* descriptor = nullptr; // null: a plain block library
};

using Opened = std::expected<std::shared_ptr<LoadedFile>, Error>;
#endif

/// never destroyed: an opened plugin file stays mapped for the life of the process; not thread-safe: one loading thread at a time
struct LoadedSources {
#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS)
    std::map<std::string, std::shared_ptr<LoadedFile>, std::less<>> files;
#endif
};

LoadedSources& loadedSources() {
    static LoadedSources* const sources = new LoadedSources;
    return *sources;
}

std::unexpected<Error> refuse(std::string message) { return std::unexpected(Error{std::move(message)}); }

#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS)

std::string loadedFileKey(std::string_view path) {
#if defined(__EMSCRIPTEN__)
    return std::string(path);
#else
    std::error_code             ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
    return ec ? std::string(path) : canonical.string();
#endif
}

std::expected<const Descriptor*, Error> descriptorOf(SharedLibrary& library, const std::string& path) {
    const auto descriptorFn = library.resolve<const Descriptor*() noexcept>("gr_module_descriptor_v1");
    if (!descriptorFn) {
        return nullptr; // a plain block library
    }
    const Descriptor* descriptor = (*descriptorFn)();
    if (descriptor == nullptr) {
        return refuse(std::format("plugin file '{}': gr_module_descriptor_v1 returned no descriptor", path));
    }
    return descriptor;
}

// completes before `done` returns control on native platforms; on Emscripten from a later event-loop turn
void openFile(const std::string& path, std::function<void(const Opened&)> done) {
    LoadedSources&    sources = loadedSources();
    const std::string key     = loadedFileKey(path);
    if (const auto known = sources.files.find(key); known != sources.files.end()) {
        done(known->second);
        return;
    }
    auto file    = std::make_shared<LoadedFile>();
    file->source = key;
    file->library.loadAsync(path, [file, key, path, done = std::move(done)](std::expected<void, Error> open) {
        if (!open) {
            done(refuse(std::format("plugin file '{}' failed to load: {}", path, open.error().message)));
            return;
        }
        const std::expected<const Descriptor*, Error> descriptor = descriptorOf(file->library, path);
        if (!descriptor) {
            done(std::unexpected(descriptor.error()));
            return;
        }
        file->descriptor = *descriptor;
        loadedSources().files.insert_or_assign(key, file);
        done(file);
    });
}

std::expected<ModuleRef, Error> attachOpened(BlockRegistry& registry, const std::string& path, const Opened& opened) {
    if (!opened) {
        return std::unexpected(opened.error());
    }
    const std::shared_ptr<LoadedFile>& file = *opened;
    if (file->descriptor == nullptr) {
        return ModuleRef{};
    }
    const ModuleRef module(file, file->descriptor);
    if (const std::expected<void, Error> attached = registry.attach(module, ModuleOrigin::file, file->source); !attached) {
        return refuse(std::format("plugin file '{}': {}", path, attached.error().message));
    }
    log::info("attached module '{}' {} from '{}'", module->moduleId, module->version, path);
    return module;
}

struct AttachFilesState {
    BlockRegistry&                                  registry;
    std::vector<std::string>                        paths;
    std::size_t                                     next = 0UZ;
    std::optional<Error>                            firstError;
    std::function<void(std::expected<void, Error>)> done;
};

void attachNextFile(const std::shared_ptr<AttachFilesState>& state) {
    if (state->next == state->paths.size()) {
        if (state->done) {
            state->done(state->firstError ? std::expected<void, Error>(std::unexpected(*state->firstError)) : std::expected<void, Error>());
        }
        return;
    }
    const std::string path = state->paths[state->next++];
    openFile(path, [state, path](const Opened& opened) {
        if (const std::expected<ModuleRef, Error> attached = attachOpened(state->registry, path, opened); !attached && !state->firstError) {
            state->firstError = attached.error();
        }
        attachNextFile(state);
    });
}

#endif // INTERNAL_ENABLE_BLOCK_PLUGINS

template<typename R>
R mapField(const property_map& map, std::string_view key, const R& defaultValue) {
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
}

std::string joinUri(std::string_view base, std::string_view file) {
    return base.empty()          ? std::string(file)                     //
           : base.ends_with('/') ? std::string(base) + std::string(file) //
                                 : std::string(base) + '/' + std::string(file);
}

// the one block of a definition, if it is a sub-graph
std::optional<property_map> singleSubGraphBlock(const property_map& definition) {
    const auto blocksIt = definition.find("blocks");
    if (blocksIt == definition.cend()) {
        return std::nullopt;
    }
    const Value blocksValue = (*blocksIt).second;
    const auto  blocksView  = blocksValue.get_if<TensorView<Value>>();
    if (!blocksView || blocksView->size() != 1UZ) {
        return std::nullopt;
    }
    const Tensor<Value> blocks = blocksView->owned();
    const auto          block  = blocks[0UZ].get_if<property_map>();
    if (!block) {
        return std::nullopt;
    }
    property_map owned   = block->owned();
    const auto   graphIt = owned.find("graph");
    if (graphIt == owned.cend()) {
        return std::nullopt;
    }
    const Value graphValue = (*graphIt).second;
    if (!graphValue.get_if<property_map>()) {
        return std::nullopt;
    }
    return owned;
}

std::expected<BlockModel*, Error> createYamlBundleBlock(const CreateContext& context, const property_map&) noexcept {
    const auto&         bundle     = static_cast<const YamlBundle&>(context.module);
    const std::size_t   index      = static_cast<std::size_t>(&context.entry - bundle.entries.data());
    const std::string&  blockType  = bundle.blockTypes[index];
    const property_map& definition = bundle.definitions[index];

    const std::optional<property_map> subGraphBlock = singleSubGraphBlock(definition);
    if (!subGraphBlock) {
        return refuse(std::format("definition of '{}' in bundle '{}' is not a single sub-graph block", blockType, bundle.moduleIdText));
    }
    auto subGraph = gr::detail::createSubGraph(*subGraphBlock, context.registry);
    if (!subGraph) {
        return std::unexpected(std::move(subGraph).error());
    }
    const std::expected<void, Error> consistency = checkEmbeddedVersionConsistency(context.registry, definition, blockType);
    (*subGraph)->uiConstraints().insert_or_assign(std::string_view{"yaml_definition_information"}, property_map{
                                                                                                       //
                                                                                                       {"BLOCK_TYPE", blockType},                                                                   //
                                                                                                       {"PLUGIN_NAME", bundle.moduleIdText},                                                        //
                                                                                                       {"PLUGIN_VERSION", bundle.versionText},                                                      //
                                                                                                       {"BLOCK_DEFINITION", definition},                                                            //
                                                                                                       {"BLOCK_DEFINITION_UPDATED_INFO", consistency ? std::string() : consistency.error().message} //
                                                                                                   });
    return subGraph->release();
}

} // namespace

#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS) && !defined(__EMSCRIPTEN__)

std::expected<ModuleRef, Error> attachFile(BlockRegistry& registry, const std::filesystem::path& path) {
    const std::string pathText = path.string();
    Opened            opened   = refuse("plugin file was not opened");
    openFile(pathText, [&opened](const Opened& result) { opened = result; });
    return attachOpened(registry, pathText, opened);
}

std::vector<Error> attachDirectories(BlockRegistry& registry, std::span<const std::string> directories) {
    std::vector<Error> refusals;
    for (const std::string& directory : directories) {
        std::vector<std::filesystem::path> files;
        std::error_code                    ec;
        for (std::filesystem::directory_iterator entry{directory, ec}; !ec && entry != std::filesystem::directory_iterator{}; entry.increment(ec)) {
            if (entry->is_regular_file(ec) && gr::detail::isPluginFileExtension(entry->path())) {
                files.push_back(entry->path());
            }
        }
        std::ranges::sort(files);
        for (const std::filesystem::path& file : files) {
            if (auto attached = attachFile(registry, file); !attached) {
                refusals.push_back(std::move(attached).error());
            }
        }
    }
    return refusals;
}

std::vector<std::string> pluginDirectories(std::string_view overridePath, std::string_view home, std::span<const std::string> systemDirectories) {
    std::vector<std::string> directories;
    for (const auto entry : std::views::split(overridePath, ':')) {
        if (!entry.empty()) {
            directories.emplace_back(entry.begin(), entry.end());
        }
    }
    if (!home.empty()) {
        directories.push_back((std::filesystem::path(home) / ".local/lib/gnuradio-4/plugins").string());
    }
    directories.insert(directories.end(), systemDirectories.begin(), systemDirectories.end());
    return directories;
}

#endif

#if defined(INTERNAL_ENABLE_BLOCK_PLUGINS)

void attachFilesAsync(BlockRegistry& registry, std::span<const std::string> pathsOrUris, std::function<void(std::expected<void, Error>)> done) { attachNextFile(std::make_shared<AttachFilesState>(registry, std::vector<std::string>(pathsOrUris.begin(), pathsOrUris.end()), 0UZ, std::nullopt, std::move(done))); }

#endif

std::expected<ModuleRef, Error> attachYamlBundle(BlockRegistry& registry, std::string_view uri) {
    const std::string indexUri     = joinUri(uri, "index.yaml");
    const auto        indexContent = detail::readUriToString(indexUri);
    if (!indexContent) {
        return refuse(std::format("YAML bundle '{}': cannot read '{}'", uri, indexUri));
    }
    const auto indexMap = pmt::yaml::deserialize(*indexContent);
    if (!indexMap) {
        return refuse(std::format("YAML bundle '{}': malformed '{}': {} (line {})", uri, indexUri, indexMap.error().message, indexMap.error().line));
    }

    auto bundle          = std::make_shared<YamlBundle>();
    bundle->moduleIdText = mapField(*indexMap, "bundle", std::string());
    bundle->versionText  = mapField(*indexMap, "version", std::string());
    bundle->licenseText  = mapField(*indexMap, "license", std::string());
    if (bundle->moduleIdText.empty()) {
        return refuse(std::format("YAML bundle '{}': '{}' has no 'bundle' (the module id)", uri, indexUri));
    }
    if (bundle->versionText.empty()) {
        return refuse(std::format("YAML bundle '{}': '{}' has no 'version'", uri, indexUri));
    }
    if (indexMap->find("assets") == indexMap->cend()) {
        return refuse(std::format("YAML bundle '{}': '{}' has no 'assets' list", uri, indexUri));
    }
    const auto assetsList = mapField(*indexMap, "assets", gr::Tensor<gr::Value>{});

    const auto      cacheDir = std::filesystem::path(detail::assetsCacheDir()) / "asset_cache";
    std::error_code createEc;
    std::filesystem::create_directories(cacheDir, createEc);
    const bool cacheAvailable = !createEc && std::filesystem::is_directory(cacheDir);
    if (!cacheAvailable) {
        log::warning("plugin cache directory {} is not available; caching disabled", cacheDir.string());
    }

    for (const gr::Value& assetEntry : assetsList) {
        const auto assetMap = assetEntry.get_if<gr::property_map>();
        if (!assetMap) {
            return refuse(std::format("YAML bundle '{}': an entry of 'assets' in '{}' is not a map", uri, indexUri));
        }
        const auto file = mapField(*assetMap, "file", std::string());
        if (file.empty()) {
            return refuse(std::format("YAML bundle '{}': an entry of 'assets' in '{}' has no 'file'", uri, indexUri));
        }

        const auto blockUri = joinUri(uri, file);

        std::expected<std::string, pmt::yaml::ParseError> blockContent;
        if (cacheAvailable) {
            const auto modified     = mapField(*assetMap, "modified", "undefined"s);
            const auto modifiedTime = detail::parseTimestamp(modified);
            const auto cachePath    = cacheDir / detail::uriToCacheFilename(blockUri);
            if (const bool cacheHit = modifiedTime && std::filesystem::exists(cachePath) && std::chrono::file_clock::to_sys(std::filesystem::last_write_time(cachePath)) >= *modifiedTime; cacheHit) {
                blockContent = detail::readUriToString(cachePath.string());
            } else {
                blockContent = detail::readUriToString(blockUri);
                if (blockContent) {
                    if (std::ofstream f(cachePath); f) {
                        f << *blockContent;
                    }
                }
            }
        } else {
            blockContent = detail::readUriToString(blockUri);
        }
        if (!blockContent) {
            return refuse(std::format("YAML bundle '{}': cannot read '{}'", uri, blockUri));
        }

        auto blockMap = pmt::yaml::deserialize(*blockContent);
        if (!blockMap) {
            return refuse(std::format("YAML bundle '{}': malformed '{}': {} (line {})", uri, blockUri, blockMap.error().message, blockMap.error().line));
        }
        const auto metadata  = mapField(*blockMap, "definition_metadata", gr::property_map{});
        auto       blockType = mapField(metadata, "block_type", std::string());
        if (blockType.empty()) {
            return refuse(std::format("YAML bundle '{}': '{}' has no 'definition_metadata.block_type'", uri, blockUri));
        }
        if (!singleSubGraphBlock(*blockMap)) {
            return refuse(std::format("YAML bundle '{}': '{}' does not define exactly one sub-graph ('blocks' with one block holding a 'graph')", uri, blockUri));
        }
        bundle->blockTypes.push_back(std::move(blockType));
        bundle->definitions.push_back(std::move(*blockMap));
    }

    for (const std::string& blockType : bundle->blockTypes) {
        bundle->entries.push_back(InstanceEntry{blockType, blockType, &createYamlBundleBlock});
    }
    bundle->units                     = {std::span<const InstanceEntry>{bundle->entries}};
    bundle->tables                    = Tables{bundle->units, {}};
    static_cast<Descriptor&>(*bundle) = makeDescriptor(bundle->moduleIdText.c_str(), bundle->versionText.c_str(), bundle->licenseText.c_str(), bundle->tables);

    const ModuleRef module = bundle;
    if (const std::expected<void, Error> attached = registry.attach(module, ModuleOrigin::yamlBundle); !attached) {
        return refuse(std::format("YAML bundle '{}': {}", uri, attached.error().message));
    }
    return module;
}

std::expected<void, Error> checkEmbeddedVersionConsistency(const BlockRegistry& registry, const property_map& definition, std::string_view blockType) {
    const auto blocksIt = definition.find("blocks");
    if (blocksIt == definition.cend()) {
        return {};
    }
    const gr::pmt::Value blocksEntry = (*blocksIt).second;
    const auto           outerBlocks = blocksEntry.get_if<gr::TensorView<gr::pmt::Value>>();
    if (!outerBlocks) {
        return {};
    }

    const BlockRegistry::Snapshot snapshot = registry.snapshot();
    for (const gr::pmt::Value& outerBlockVal : *outerBlocks) {
        const auto graphMapOpt = outerBlockVal.get_if<gr::property_map>();
        if (!graphMapOpt) {
            continue;
        }
        const auto graphIt = graphMapOpt->find("graph");
        if (graphIt == graphMapOpt->cend()) {
            continue;
        }
        const gr::pmt::Value graphEntry = (*graphIt).second;
        const auto           graphPM    = graphEntry.get_if<gr::property_map>();
        if (!graphPM) {
            continue;
        }
        const auto innerBlocksIt = graphPM->find("blocks");
        if (innerBlocksIt == graphPM->cend()) {
            continue;
        }
        const gr::pmt::Value innerBlocksEntry = (*innerBlocksIt).second;
        const auto           innerBlocks      = innerBlocksEntry.get_if<gr::TensorView<gr::pmt::Value>>();
        if (!innerBlocks) {
            continue;
        }

        for (const gr::pmt::Value& innerBlockVal : *innerBlocks) {
            const auto innerType = getProperty<std::string>(innerBlockVal, "id");
            if (!innerType) {
                continue;
            }

            const auto embeddedVersion = getProperty<std::string>(innerBlockVal, "yaml_definition_information", "PLUGIN_VERSION");
            if (!embeddedVersion) {
                continue;
            }

            if (const module::Descriptor* const innerModule = snapshot.moduleOf(*innerType).descriptor; innerModule != nullptr) {
                const std::string_view currentVersion = innerModule->version;
                if (!currentVersion.empty() && *embeddedVersion != currentVersion) {
                    return refuse(std::format("warning: inner block '{}' in definition '{}' was authored against version '{}' but current version is '{}'", *innerType, blockType, *embeddedVersion, currentVersion));
                }
            }
        }
    }

    return {};
}

} // namespace gr::module
