#include <gnuradio-4.0/ModuleSources.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <deque>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <tuple>

#if defined(__linux__) || defined(__EMSCRIPTEN__)
#include <elf.h>
#endif

#include <gnuradio-4.0/Compression.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/ModuleMetadata.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>
#include <gnuradio-4.0/SharedLibrary.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

#if defined(__EMSCRIPTEN__)
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#endif

namespace gr::module {

namespace detail {

bool isAllowedOrigin(std::string_view uri, std::span<const std::string> allowedOrigins) {
    return std::ranges::any_of(allowedOrigins, [uri](const std::string& origin) { return origin.contains("://") && uri.size() > origin.size() && uri.starts_with(origin) && uri[origin.size()] == '/'; });
}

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
    std::string                                   source; // a local path made absolute, a URI kept verbatim
    std::string                                   moduleIdText;
    std::string                                   versionText;
    std::string                                   licenseText;
    std::vector<std::string>                      blockTypes;
    std::vector<property_map>                     definitions; // parallel to `blockTypes` and `entries`
    std::vector<InstanceEntry>                    entries;
    std::array<std::span<const InstanceEntry>, 1> units;
    Tables                                        ownTables;
};

#if defined(GR4_DYNAMIC_MODULES)
struct LoadedFile {
    SharedLibrary     library;
    std::string       source;               // loadedFileKey of the path
    const Descriptor* descriptor = nullptr; // null: a plain block library
};

using Opened = std::expected<std::shared_ptr<LoadedFile>, Error>;

/// never destroyed: an opened plugin file stays mapped for the life of the process; not thread-safe: one loading thread at a time
struct LoadedSources {
    std::map<std::string, std::shared_ptr<LoadedFile>, std::less<>> files;
};

LoadedSources& loadedSources() {
    static LoadedSources* const sources = new LoadedSources;
    return *sources;
}
#endif

std::unexpected<Error> refuse(std::string message) { return std::unexpected(Error{std::move(message)}); }

enum class MetadataPart { headerOnly, joined };

// `headerOnly` still checks every frame's bounds, the caps and the encoding, but reads and parses the payload of the header frame only
std::expected<std::string, Error> readMetadataFrames(const std::filesystem::path& path, MetadataPart part);

#if defined(GR4_DYNAMIC_MODULES)

struct ModuleHeader {
    std::string moduleId;
    std::string version;
    std::string abi;
};

std::expected<ModuleHeader, Error> parseModuleHeader(const std::filesystem::path& path, const std::string& headerText) {
    const auto document = pmt::yaml::deserialize(headerText);
    if (!document) {
        return refuse(std::format("plugin file '{}': malformed metadata frame: {}", path.string(), document.error().message));
    }
    return ModuleHeader{document->value_or<std::string>("module", std::string("<unnamed>")), document->value_or<std::string>("version", std::string()), document->value_or<std::string>("abi", std::string())};
}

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
    if (const auto frame = readMetadataFrames(path, MetadataPart::headerOnly)) { // a plain block library has none
        const auto header = parseModuleHeader(path, *frame);
        if (!header) {
            done(std::unexpected(header.error()));
            return;
        }
        if (!header->abi.empty()) {
            if (const auto compatible = checkAbiFingerprint(header->moduleId, header->abi); !compatible) {
                done(refuse(std::format("plugin file '{}': {}", path, compatible.error().message)));
                return;
            }
        }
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
    const std::string path       = state->paths[state->next++];
    const auto        recordNext = [state](const std::expected<ModuleRef, Error>& attached) {
        if (!attached && !state->firstError) {
            state->firstError = attached.error();
        }
        attachNextFile(state);
    };
#if defined(__EMSCRIPTEN__)
    openFile(path, [state, path, recordNext](const Opened& opened) { recordNext(attachOpened(state->registry, path, opened)); });
#else
    recordNext(attachFile(state->registry, path));
#endif
}

#endif // GR4_DYNAMIC_MODULES

std::string joinUri(std::string_view base, std::string_view file) {
    if (base.empty()) {
        return std::string(file);
    }
    return std::format("{}{}{}", base, base.ends_with('/') ? "" : "/", file);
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

bool isInRange(std::string_view version, std::string_view versionRange) { return module::checkVersion(version).has_value() && (versionRange.empty() || module::satisfies(version, versionRange).value_or(false)); }

// the licence, description and block families the metadata frame of `file` names, none if it cannot be read; the file is read, not loaded
ModuleInfo moduleInfoOf(std::string moduleId, std::string version, const std::filesystem::path& file) {
    ModuleInfo info{.module = std::move(moduleId), .version = std::move(version), .file = file.string()};
    const auto metadata = readModuleMetadata(file);
    if (!metadata) {
        return info;
    }
    const auto document = pmt::yaml::deserialize(*metadata);
    if (!document) {
        return info;
    }
    info.license                    = document->value_or<std::string>("license", "");
    info.description                = document->value_or<std::string>("description", "");
    const Tensor<pmt::Value> blocks = document->value_or<Tensor<pmt::Value>>("blocks", Tensor<pmt::Value>{});
    for (const pmt::Value& block : blocks) {
        std::string family = block.get_if<property_map>().value_or(property_map{}).value_or<std::string>("family", "");
        if (!family.empty() && !std::ranges::contains(info.blocks, family)) {
            info.blocks.push_back(std::move(family));
        }
    }
    return info;
}

} // namespace

#if defined(GR4_DYNAMIC_MODULES) && !defined(__EMSCRIPTEN__)

namespace {

std::expected<ModuleHeader, Error> readModuleHeader(const std::filesystem::path& path) {
    const auto frame = readMetadataFrames(path, MetadataPart::headerOnly);
    if (!frame) {
        return std::unexpected(frame.error());
    }
    return parseModuleHeader(path, *frame);
}

} // namespace

std::expected<ModuleRef, Error> attachFile(BlockRegistry& registry, const std::filesystem::path& path) {
    const std::string pathText = path.string();
    if (pathText.contains("://")) {
        return refuse(std::format("plugin file '{}': a URI is not a local path", pathText));
    }
    static std::mutex                 oneFileAtATime; // module requests attach on the I/O pool while a host may attach its own
    const std::lock_guard<std::mutex> lock(oneFileAtATime);
    Opened                            opened = refuse("plugin file was not opened");
    openFile(pathText, [&opened](const Opened& result) { opened = result; });
    return attachOpened(registry, pathText, opened);
}

namespace {

std::vector<std::filesystem::path> pluginFilesOf(const std::string& directory) {
    std::vector<std::filesystem::path> files;
    std::error_code                    ec;
    for (std::filesystem::directory_iterator entry{directory, ec}; !ec && entry != std::filesystem::directory_iterator{}; entry.increment(ec)) {
        if (entry->is_regular_file(ec) && gr::detail::isPluginFileExtension(entry->path())) {
            files.push_back(entry->path());
        }
    }
    std::ranges::sort(files);
    return files;
}

} // namespace

std::vector<Error> attachDirectories(BlockRegistry& registry, std::span<const std::string> directories) {
    std::vector<Error> refusals;
    for (const std::string& directory : directories) {
        for (const std::filesystem::path& file : pluginFilesOf(directory)) {
            const auto header = readModuleHeader(file);
            if (!header) {
                refusals.push_back(header.error());
                continue;
            }
            const bool                       hasVersion = module::checkVersion(header->version).has_value();
            const std::optional<std::string> twinSource = [&] { // the snapshot is released before `attachFile`
                const BlockRegistry::Snapshot snapshot = registry.snapshot();
                auto                          modules  = snapshot.modules();
                const auto                    isTwin   = [&](const ModuleRecord& record) { return hasVersion && record.descriptor->moduleId == header->moduleId && module::compareVersions(record.descriptor->version, header->version) == 0; };
                const auto                    twin     = std::ranges::find_if(modules, isTwin);
                return twin == std::ranges::end(modules) ? std::nullopt : std::optional<std::string>(std::string((*twin).sourceUri));
            }();
            if (twinSource) {
                log::info("plugin file '{}' skipped: module '{}' {} is attached from '{}'", file.string(), header->moduleId, header->version, *twinSource);
                continue;
            }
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

namespace {

// the highest attached version of `moduleId` in `versionRange`, of any origin
std::optional<std::string> attachedVersionInRange(const BlockRegistry& registry, std::string_view moduleId, std::string_view versionRange) {
    std::optional<std::string>    highest;
    const BlockRegistry::Snapshot snapshot = registry.snapshot();
    for (const ModuleRecord& record : snapshot.modules()) {
        const std::string_view version = record.descriptor->version;
        if (moduleId == record.descriptor->moduleId && isInRange(version, versionRange) && (!highest || module::compareVersions(version, *highest) > 0)) {
            highest = std::string(version);
        }
    }
    return highest;
}

// of each module, the file in `versionRange` with the host's ABI and the highest version, of equal versions the earlier one; in the order the modules first appear
std::vector<PluginFile> newestOfEachModule(std::vector<PluginFile> files, std::string_view versionRange) {
    std::vector<PluginFile> chosen;
    for (PluginFile& file : files) {
        if (!isInRange(file.version, versionRange) || !checkAbiFingerprint(file.moduleId, file.abi)) {
            continue;
        }
        const auto same = std::ranges::find(chosen, file.moduleId, &PluginFile::moduleId);
        if (same == chosen.end()) {
            chosen.push_back(std::move(file));
        } else if (module::compareVersions(file.version, same->version) > 0) {
            *same = std::move(file);
        }
    }
    return chosen;
}

} // namespace

void PluginCatalog::addSearchDirectory(std::string directory) {
    if (!std::ranges::contains(_directories, directory)) {
        _directories.push_back(std::move(directory));
    }
}

PluginCatalog::PluginScan PluginCatalog::scan() const {
    PluginScan result;
    for (const std::string& directory : _directories) {
        for (const std::filesystem::path& file : pluginFilesOf(directory)) {
            auto header = readModuleHeader(file);
            if (!header) {
                result.skipped.push_back(std::move(header).error());
                continue;
            }
            result.files.push_back(PluginFile{file, std::move(header->moduleId), std::move(header->version), std::move(header->abi)});
        }
    }
    return result;
}

std::optional<PluginFile> PluginCatalog::find(std::string_view moduleId, std::string_view versionRange) const {
    std::vector<PluginFile> newest = newestOfEachModule(scan().files, versionRange);
    const auto              found  = std::ranges::find(newest, moduleId, &PluginFile::moduleId);
    return found == newest.end() ? std::nullopt : std::optional<PluginFile>(std::move(*found));
}

std::vector<ModuleInfo> listModules(const BlockRegistry& registry, const PluginCatalog& catalog) {
    std::vector<ModuleInfo> modules = loadedModules(registry);
    std::vector<PluginFile> files   = catalog.scan().files;
    std::erase_if(files, [](const PluginFile& file) { return !isInRange(file.version, {}) || !checkAbiFingerprint(file.moduleId, file.abi); });
    for (const PluginFile& newest : newestOfEachModule(files, {})) {
        if (!std::ranges::contains(modules, newest.moduleId, &ModuleInfo::module)) {
            modules.push_back(moduleInfoOf(newest.moduleId, newest.version, newest.path));
        }
    }
    for (const PluginFile& file : files) {
        ModuleInfo& entry = *std::ranges::find(modules, file.moduleId, &ModuleInfo::module);
        if (!std::ranges::contains(entry.versions, file.version, &ModuleVersion::version)) {
            entry.versions.push_back(ModuleVersion{.version = file.version, .file = file.path.string()});
        }
    }
    std::ranges::sort(modules, {}, &ModuleInfo::module);
    return modules;
}

std::expected<ModuleInfo, Error> enableModule(BlockRegistry& registry, const PluginCatalog& catalog, std::string_view moduleId, std::string_view versionRange, bool pin) {
    const std::string          inRange = versionRange.empty() ? std::string() : std::format(" in range '{}'", versionRange);
    std::optional<std::string> version = attachedVersionInRange(registry, moduleId, versionRange);
    if (!version) {
        const std::optional<PluginFile> file = catalog.find(moduleId, versionRange);
        if (!file) {
            return std::unexpected(Error(std::format("no module '{}'{} in the plugin directories", moduleId, inRange)));
        }
        if (auto attached = attachFile(registry, file->path); !attached) {
            return std::unexpected(std::move(attached.error()));
        }
        version = file->version;
    }
    if (pin) {
        if (auto pinned = registry.pin(moduleId, *version); !pinned) {
            return std::unexpected(std::move(pinned.error()));
        }
    }
    std::vector<ModuleInfo> loaded = loadedModules(registry);
    const auto              entry  = std::ranges::find(loaded, moduleId, &ModuleInfo::module);
    if (entry == loaded.end()) {
        return std::unexpected(Error(std::format("the plugin file of module '{}'{} attached no module of that id", moduleId, inRange)));
    }
    return std::move(*entry);
}

std::expected<void, Error> attachRequired(BlockRegistry& registry, std::string_view grcYaml, std::span<const std::string> directories) {
    const auto requirements = parseRequires(grcYaml);
    if (!requirements) {
        return std::unexpected(requirements.error());
    }

    for (const Requirement& requirement : *requirements) {
        const auto inRange = [&requirement](std::string_view version) { return isInRange(version, requirement.versionRange); };
        const auto isMet   = [&] { return attachedVersionInRange(registry, requirement.id, requirement.versionRange).has_value(); };
        if (isMet()) {
            continue;
        }

        std::vector<std::string> reasons;
        bool                     attached = false;
        if (gr::algorithm::fileio::detail::isHttpUri(requirement.uri)) {
            reasons.push_back(std::format("uri '{}' is not fetched by this build", requirement.uri));
        } else if (requirement.kind == RequirementKind::bundle) {
            if (requirement.uri.empty()) {
                reasons.push_back("a bundle is attached from a local uri only");
            } else if (const auto bundle = attachYamlBundle(registry, requirement.uri); !bundle) {
                reasons.push_back(bundle.error().message);
            } else if ((*bundle)->moduleId != requirement.id || !inRange((*bundle)->version)) {
                reasons.push_back(std::format("uri '{}' is bundle '{}' {}", requirement.uri, (*bundle)->moduleId, (*bundle)->version));
                std::ignore = registry.detach(**bundle);
            } else {
                attached = true;
            }
        } else if (!requirement.uri.empty()) {
            const auto header = readModuleHeader(requirement.uri);
            if (!header) {
                reasons.push_back(header.error().message);
            } else if (header->moduleId != requirement.id) {
                reasons.push_back(std::format("plugin file '{}': names module '{}'", requirement.uri, header->moduleId));
            } else if (!inRange(header->version)) {
                reasons.push_back(std::format("plugin file '{}': version '{}' is outside the range", requirement.uri, header->version));
            } else if (const auto compatible = checkAbiFingerprint(header->moduleId, header->abi); !compatible) {
                reasons.push_back(compatible.error().message);
            } else if (const auto file = attachFile(registry, requirement.uri); !file) {
                reasons.push_back(file.error().message);
            } else {
                attached = true;
            }
        }

        if (!attached && requirement.kind == RequirementKind::module) {
            const std::optional<PluginFile> chosen = PluginCatalog(std::vector<std::string>(directories.begin(), directories.end())).find(requirement.id, requirement.versionRange);
            if (!chosen) {
                reasons.push_back(std::format("no plugin file in range in {}", directories.empty() ? std::string("no directory") : directories | std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>()));
            } else if (const auto file = attachFile(registry, chosen->path); !file) {
                reasons.push_back(file.error().message);
            } else {
                attached = true;
            }
        }
        if (!attached) {
            return refuse(std::format("{}: not met: {}", requirement, reasons | std::views::join_with(std::string_view{"; "}) | std::ranges::to<std::string>()));
        }
    }
    return {};
}

#endif

property_map serializeModule(const ModuleInfo& info) {
    Tensor<pmt::Value> blocks(info.blocks | std::views::transform([](const std::string& block) { return pmt::Value(block); }));
    Tensor<pmt::Value> versions(info.versions | std::views::transform([](const ModuleVersion& version) { //
        return pmt::Value(property_map{{std::string(key::kVersion), version.version}, {std::string(key::kFile), version.file}, {std::string(key::kLoaded), version.loaded}, {std::string(key::kPinned), version.pinned}});
    }));
    return property_map{{std::string(key::kModule), info.module}, {std::string(key::kVersion), info.version}, {std::string(key::kLicense), info.license}, {std::string(key::kDescription), info.description}, //
        {std::string(key::kFile), info.file}, {std::string(key::kOrigin), std::string(meta::enumName(info.origin).value_or(""))}, {std::string(key::kBlocks), blocks}, {std::string(key::kVersions), versions}, {std::string(key::kLoaded), info.loaded}};
}

property_map serializeModules(std::span<const ModuleInfo> modules) {
    Tensor<pmt::Value> list(modules | std::views::transform([](const ModuleInfo& info) { return pmt::Value(serializeModule(info)); }));
    return property_map{{std::string(key::kModules), list}};
}

std::vector<ModuleInfo> loadedModules(const BlockRegistry& registry) {
    std::vector<ModuleInfo>       modules;
    const BlockRegistry::Snapshot snapshot = registry.snapshot();
    for (const ModuleRecord& record : snapshot.modules()) {
        const std::string_view moduleId = record.descriptor == nullptr ? std::string_view{} : std::string_view(record.descriptor->moduleId);
        if (moduleId.empty()) {
            continue;
        }
        auto entry = std::ranges::find(modules, moduleId, &ModuleInfo::module);
        if (entry == modules.end()) {
            const ModuleRecord visible = snapshot.visibleModule(moduleId);
            ModuleInfo         info    = visible.origin == ModuleOrigin::file ? moduleInfoOf(std::string(moduleId), visible.descriptor->version, visible.sourceUri) : ModuleInfo{.module = std::string(moduleId), .version = visible.descriptor->version};
            info.file                  = std::string(visible.sourceUri);
            info.license               = visible.descriptor->spdxLicense;
            info.origin                = visible.origin;
            info.loaded                = true;
            entry                      = modules.insert(modules.end(), std::move(info));
        }
        entry->versions.push_back(ModuleVersion{.version = record.descriptor->version, .file = std::string(record.sourceUri), .loaded = true, .pinned = record.pinned});
    }
    std::ranges::sort(modules, {}, &ModuleInfo::module);
    return modules;
}

std::expected<ModuleInfo, Error> disableModule(BlockRegistry& registry, std::string_view moduleId, std::string_view versionRange) {
    const BlockRegistry::Snapshot snapshot    = registry.snapshot();
    const auto                    isCandidate = [&](const ModuleRecord& record) { return record.descriptor != nullptr && record.origin == ModuleOrigin::file && moduleId == record.descriptor->moduleId && isInRange(record.descriptor->version, versionRange); };
    std::optional<ModuleRecord>   chosen;
    if (const ModuleRecord visible = snapshot.visibleModule(moduleId); isCandidate(visible)) {
        chosen = visible;
    } else {
        for (const ModuleRecord& record : snapshot.modules() | std::views::filter(isCandidate)) {
            if (!chosen || module::compareVersions(record.descriptor->version, chosen->descriptor->version) > 0) {
                chosen = record;
            }
        }
    }
    if (!chosen) {
        return std::unexpected(Error(std::format("module '{}' is not loaded{}", moduleId, versionRange.empty() ? std::string() : std::format(" in range '{}'", versionRange))));
    }
    ModuleInfo info{.module = std::string(moduleId), .version = chosen->descriptor->version, .license = chosen->descriptor->spdxLicense, .file = std::string(chosen->sourceUri), .origin = ModuleOrigin::file, .loaded = false};
    if (auto detached = registry.detach(*chosen->descriptor); !detached) {
        return std::unexpected(std::move(detached.error()));
    }
    return info;
}

#if defined(GR4_DYNAMIC_MODULES)

void attachFilesAsync(BlockRegistry& registry, std::span<const std::string> pathsOrUris, std::function<void(std::expected<void, Error>)> done) { attachNextFile(std::make_shared<AttachFilesState>(registry, std::vector<std::string>(pathsOrUris.begin(), pathsOrUris.end()), 0UZ, std::nullopt, std::move(done))); }

namespace {

// answers on the calling thread, natively before it returns; an Emscripten attach answers from a later event-loop turn
void answerModuleRequest(ModuleRequest request, std::function<void(ModuleAnswer)> answered) {
    BlockRegistry& registry = globalBlockRegistry();
#if defined(__EMSCRIPTEN__)
    const auto listed = [&registry] { return serializeModules(loadedModules(registry)); };
#else
    const auto listed = [&registry, &request] { return serializeModules(listModules(registry, PluginCatalog(request.directories))); };
#endif
    const auto changed = [&listed](std::expected<ModuleInfo, Error> info) -> ModuleAnswer {
        if (!info) {
            return {std::unexpected(std::move(info.error())), std::nullopt};
        }
        return {serializeModule(*info), listed()};
    };
    switch (request.action) {
    case ModuleRequest::Action::list: answered({listed(), std::nullopt}); return;
    case ModuleRequest::Action::disable: answered(changed(disableModule(registry, request.module, request.versionRange))); return;
    case ModuleRequest::Action::enable: break;
    }
#if defined(__EMSCRIPTEN__)
    if (!detail::isAllowedOrigin(request.uri, request.allowedOrigins)) {
        answered({std::unexpected(Error(std::format("module '{}': uri '{}' is not under an allowed origin (allowPluginOrigins())", request.module, request.uri))), std::nullopt});
        return;
    }
    const std::string uri = request.uri;
    attachFilesAsync(registry, std::span(&uri, 1UZ), [request = std::move(request), answered = std::move(answered)](std::expected<void, Error> attached) {
        if (!attached) {
            answered({std::unexpected(std::move(attached.error())), std::nullopt});
            return;
        }
        BlockRegistry&                global      = globalBlockRegistry();
        const std::vector<ModuleInfo> loaded      = loadedModules(global);
        const auto                    entry       = std::ranges::find(loaded, request.module, &ModuleInfo::module);
        const bool                    holdsModule = entry != loaded.end() && std::ranges::any_of(entry->versions, [&request](const ModuleVersion& version) { return version.file == request.uri && isInRange(version.version, request.versionRange); });
        if (!holdsModule) {
            answered({std::unexpected(Error(std::format("uri '{}' holds no module '{}' in range '{}'", request.uri, request.module, request.versionRange))), std::nullopt});
            return;
        }
        const std::string version = std::ranges::find(entry->versions, request.uri, &ModuleVersion::file)->version;
        if (request.pin) {
            if (auto pinned = global.pin(request.module, version); !pinned) {
                answered({std::unexpected(std::move(pinned.error())), std::nullopt});
                return;
            }
        }
        const std::vector<ModuleInfo> afterPin = loadedModules(global);
        answered({serializeModule(*std::ranges::find(afterPin, request.module, &ModuleInfo::module)), serializeModules(afterPin)});
    });
#else
    if (!request.uri.empty()) {
        answered({std::unexpected(Error(std::format("module '{}': a uri is attached on Emscripten only; natively a module comes from the plugin directories", request.module))), std::nullopt});
        return;
    }
    answered(changed(enableModule(registry, PluginCatalog(request.directories), request.module, request.versionRange, request.pin)));
#endif
}

using ModuleJob = std::function<void(std::function<void()> done)>;

struct ModuleJobs {
    std::mutex            mutex;
    std::deque<ModuleJob> pending;
    bool                  running = false;
};

void runNextModuleJob(std::shared_ptr<ModuleJobs> jobs);

void dispatchModuleJobs(std::shared_ptr<ModuleJobs> jobs) {
#if defined(__EMSCRIPTEN__)
    auto owned = std::make_unique<std::shared_ptr<ModuleJobs>>(std::move(jobs));
    emscripten_proxy_async(emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(), [](void* argument) { runNextModuleJob(std::move(*std::unique_ptr<std::shared_ptr<ModuleJobs>>(static_cast<std::shared_ptr<ModuleJobs>*>(argument)))); }, owned.release());
#else
    thread_pool::Manager::defaultIoPool()->execute([jobs = std::move(jobs)] mutable { runNextModuleJob(std::move(jobs)); });
#endif
}

void runNextModuleJob(std::shared_ptr<ModuleJobs> jobs) {
    ModuleJob job;
    {
        const std::lock_guard<std::mutex> lock(jobs->mutex);
        if (jobs->pending.empty()) {
            jobs->running = false;
            return;
        }
        job = std::move(jobs->pending.front());
        jobs->pending.pop_front();
    }
#if defined(__EMSCRIPTEN__)
    job([jobs] { dispatchModuleJobs(jobs); });
#else
    job([] {}); // a job answers before it returns, so the next runs on this pool thread: asking the pool for itself, it may hold the pool's last reference at exit
    runNextModuleJob(std::move(jobs));
#endif
}

} // namespace

void queueModuleRequest(ModuleRequest request, std::function<void(ModuleAnswer)> deliver) {
    static const std::shared_ptr<ModuleJobs> jobs = std::make_shared<ModuleJobs>(); // each job holds it, so it outlives the static at exit
    bool                                     isIdle;
    {
        const std::lock_guard<std::mutex> lock(jobs->mutex);
        jobs->pending.push_back([request = std::move(request), deliver = std::move(deliver)](std::function<void()> done) mutable { //
            answerModuleRequest(std::move(request), [deliver = std::move(deliver), done = std::move(done)](ModuleAnswer answer) {
                deliver(std::move(answer));
                done();
            });
        });
        isIdle = !std::exchange(jobs->running, true);
    }
    if (isIdle) {
        dispatchModuleJobs(jobs);
    }
}

#endif

namespace {

std::expected<std::string, Error> readMetadataFrames(const std::filesystem::path& path, MetadataPart part) {
    constexpr std::string_view kElfSectionName{".gr4meta\0", 9UZ}; // with the terminating NUL
    constexpr std::size_t      kFrameHeaderSize = kMetadataMagic.size() + 4UZ;
    constexpr std::size_t      kScanChunkSize   = 64UZ * 1024UZ;
    constexpr std::size_t      kMaxLebSize      = 5UZ; // LEB128 of a u32
    constexpr std::uint8_t     kWasmDataSection = 11U;
    const std::string          pathText         = path.string();
    const auto                 fail             = [&pathText](std::string_view reason) { return refuse(std::format("plugin file '{}': {}", pathText, reason)); };

    std::error_code      ec;
    const std::uintmax_t fileSize = std::filesystem::file_size(path, ec);
    std::ifstream        in(path, std::ios::binary);
    if (ec || !in) {
        return fail("cannot open");
    }
    const auto readAt = [&](std::uint64_t offset, std::uint64_t size) -> std::expected<std::string, Error> {
        if (offset > fileSize || size > fileSize - offset) {
            return fail(std::format("range {}+{} beyond the file size {}", offset, size, fileSize));
        }
        std::string bytes(static_cast<std::size_t>(size), '\0');
        in.seekg(static_cast<std::streamoff>(offset));
        in.read(bytes.data(), static_cast<std::streamsize>(size));
        if (!in) {
            return fail("short read");
        }
        return bytes;
    };

    struct Region {
        std::uint64_t begin;
        std::uint64_t end;
    };
#if defined(__linux__) || defined(__EMSCRIPTEN__)
    const auto elfRegion = [&]() -> std::expected<Region, Error> {
        const auto headerBytes = readAt(0U, sizeof(Elf64_Ehdr));
        if (!headerBytes) {
            return std::unexpected(headerBytes.error());
        }
        Elf64_Ehdr header;
        std::memcpy(&header, headerBytes->data(), sizeof(header));
        if (header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_ident[EI_DATA] != ELFDATA2LSB || header.e_shentsize != sizeof(Elf64_Shdr)) {
            return fail("not a little-endian ELF64 file");
        }
        if (header.e_shstrndx >= header.e_shnum) {
            return fail(std::format("section name table {} is not among the {} sections", header.e_shstrndx, header.e_shnum));
        }
        const auto tableBytes = readAt(header.e_shoff, std::uint64_t{header.e_shnum} * sizeof(Elf64_Shdr));
        if (!tableBytes) {
            return std::unexpected(tableBytes.error());
        }
        std::vector<Elf64_Shdr> sections(header.e_shnum);
        std::memcpy(sections.data(), tableBytes->data(), tableBytes->size());
        const Elf64_Shdr& nameTable = sections[header.e_shstrndx];
        const auto        names     = readAt(nameTable.sh_offset, nameTable.sh_size);
        if (!names) {
            return std::unexpected(names.error());
        }
        const auto section = std::ranges::find_if(sections, [&](const Elf64_Shdr& candidate) { return candidate.sh_type == SHT_PROGBITS && candidate.sh_name < names->size() && std::string_view(*names).substr(candidate.sh_name, kElfSectionName.size()) == kElfSectionName; });
        if (section == sections.end()) {
            return fail("no .gr4meta section");
        }
        if (section->sh_size > kMaxMetadataSize) {
            return fail(std::format(".gr4meta of {} bytes exceeds {}", section->sh_size, kMaxMetadataSize));
        }
        return Region{section->sh_offset, section->sh_offset + section->sh_size};
    };
#else
    const auto elfRegion = [&]() -> std::expected<Region, Error> { return fail("ELF metadata is not read on this platform"); };
#endif
    const auto wasmRegion = [&]() -> std::expected<Region, Error> {
        for (std::uint64_t offset = 8U; offset < fileSize;) {
            const auto head = readAt(offset, std::min<std::uint64_t>(1UZ + kMaxLebSize, fileSize - offset)); // section id, LEB128 u32 size
            if (!head) {
                return std::unexpected(head.error());
            }
            std::uint64_t size = 0U;
            std::size_t   used = 1UZ;
            for (unsigned shift = 0U;; shift += 7U) {
                if (used > kMaxLebSize) {
                    return fail("WASM section size longer than 5 LEB128 bytes");
                }
                if (used >= head->size()) {
                    return fail("truncated WASM section header");
                }
                const auto byte = static_cast<std::uint8_t>((*head)[used++]);
                size |= std::uint64_t{byte & 0x7fU} << shift;
                if ((byte & 0x80U) == 0U) {
                    break;
                }
            }
            if (size > fileSize - offset - used) {
                return fail("WASM section beyond the file size");
            }
            if (static_cast<std::uint8_t>((*head)[0]) == kWasmDataSection) {
                return Region{offset + used, offset + used + size};
            }
            offset += used + size;
        }
        return fail("no WASM data section");
    };

    const auto fileMagic = readAt(0U, 4U);
    if (!fileMagic) {
        return std::unexpected(fileMagic.error());
    }
    const auto region = [&]() -> std::expected<Region, Error> {
        if (*fileMagic == "\x7f"
                          "ELF") {
            return elfRegion();
        }
        if (*fileMagic == std::string_view("\0asm", 4UZ)) {
            return wasmRegion();
        }
        return fail("neither an ELF nor a WASM file");
    }();
    if (!region) {
        return std::unexpected(region.error());
    }

    // every frame in the region: one header frame, any number of fragments; a file uses one encoding for all of them
    struct FrameKind {
        std::string_view magic;
        bool             isHeader;
        bool             isCompressed;
    };
    const std::array<FrameKind, 4UZ> kinds{{{{kMetadataMagic.data(), kMetadataMagic.size()}, true, false}, {{kFactsMagic.data(), kFactsMagic.size()}, false, false}, {{kMetadataCompressedMagic.data(), kMetadataCompressedMagic.size()}, true, true}, {{kFactsCompressedMagic.data(), kFactsCompressedMagic.size()}, false, true}}};
    const std::string_view           magicPrefix{kMetadataMagic.data(), 4UZ}; // "\x7fGR4", shared by the four magics
    std::optional<std::string>       header;
    std::vector<std::string>         fragments;
    std::optional<bool>              isCompressed;
    std::size_t                      storedBytes   = 0UZ;
    std::size_t                      inflatedBytes = 0UZ;
    for (std::uint64_t chunkBegin = region->begin; chunkBegin < region->end; chunkBegin += kScanChunkSize) {
        const auto chunk = readAt(chunkBegin, std::min<std::uint64_t>(kScanChunkSize + kMetadataMagic.size() - 1UZ, region->end - chunkBegin));
        if (!chunk) {
            return std::unexpected(chunk.error());
        }
        for (std::size_t at = chunk->find(magicPrefix); at < kScanChunkSize; at = chunk->find(magicPrefix, at + 1UZ)) { // npos ends the loop
            const auto kindIt = std::ranges::find_if(kinds, [&](const FrameKind& candidate) { return chunk->compare(at, candidate.magic.size(), candidate.magic) == 0; });
            if (kindIt == kinds.end()) {
                continue;
            }
            const FrameKind&    kind       = *kindIt;
            const std::uint64_t frameBegin = chunkBegin + at;
            if (region->end - frameBegin < kFrameHeaderSize) {
                continue;
            }
            const auto frameHeader = readAt(frameBegin + kind.magic.size(), 4UZ);
            if (!frameHeader) {
                return std::unexpected(frameHeader.error());
            }
            const auto        byteAt = [&frameHeader](std::size_t i) { return static_cast<std::size_t>(static_cast<std::uint8_t>((*frameHeader)[i])); };
            const std::size_t size   = byteAt(0UZ) | (byteAt(1UZ) << 8U) | (byteAt(2UZ) << 16U) | (byteAt(3UZ) << 24U);
            if (size > kMaxMetadataSize || size > region->end - frameBegin - kFrameHeaderSize) {
                continue;
            }
            if (isCompressed.value_or(kind.isCompressed) != kind.isCompressed) {
                return fail("frames of plain and compressed encoding in one file");
            }
            isCompressed = kind.isCompressed;
            storedBytes += size;
            if (storedBytes > kMaxMetadataSize) {
                return fail(std::format("metadata of {} bytes in the frames exceeds {}", storedBytes, kMaxMetadataSize));
            }
            if (part == MetadataPart::headerOnly && !kind.isHeader) {
                continue;
            }
            auto payload = readAt(frameBegin + kFrameHeaderSize, size);
            if (!payload) {
                return std::unexpected(payload.error());
            }
            if (kind.isCompressed) {
                const auto inflated = gr::compression::decompress(std::as_bytes(std::span(*payload)), gr::compression::Format::gzip, kMaxMetadataSize - inflatedBytes);
                if (!inflated) {
                    return fail(std::format("a compressed frame does not inflate within the cap of {} bytes", kMaxMetadataSize));
                }
                payload->assign(reinterpret_cast<const char*>(inflated->data()), inflated->size());
            }
            inflatedBytes += payload->size();
            if (!kind.isHeader) {
                fragments.push_back(std::move(*payload));
            } else if (header) {
                return fail("more than one module header frame");
            } else {
                header = std::move(*payload);
            }
        }
    }
    if (!header) {
        return fail("no metadata frame");
    }
    std::ranges::sort(fragments);
    for (const std::string& fragment : fragments) {
        *header += fragment;
    }
    return std::move(*header);
}

} // namespace

std::expected<std::string, Error> readModuleMetadata(const std::filesystem::path& path) { return readMetadataFrames(path, MetadataPart::joined); }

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

    auto bundle    = std::make_shared<YamlBundle>();
    bundle->source = std::string(uri);
    if (gr::algorithm::fileio::detail::classifyUri(uri) == gr::algorithm::fileio::detail::UriKind::LocalPath) {
        std::error_code             absoluteEc;
        const std::filesystem::path absolute = std::filesystem::absolute(std::filesystem::path(uri), absoluteEc);
        if (!absoluteEc) {
            bundle->source = absolute.string();
        }
    }
    bundle->moduleIdText = indexMap->value_or<std::string>("bundle", std::string());
    bundle->versionText  = indexMap->value_or<std::string>("version", std::string());
    bundle->licenseText  = indexMap->value_or<std::string>("license", std::string());
    if (bundle->moduleIdText.empty()) {
        return refuse(std::format("YAML bundle '{}': '{}' has no 'bundle' (the module id)", uri, indexUri));
    }
    if (bundle->versionText.empty()) {
        return refuse(std::format("YAML bundle '{}': '{}' has no 'version'", uri, indexUri));
    }
    if (const auto version = module::checkVersion(bundle->versionText); !version) {
        return refuse(std::format("YAML bundle '{}': '{}': {}", uri, indexUri, version.error().message));
    }
    if (indexMap->find("assets") == indexMap->cend()) {
        return refuse(std::format("YAML bundle '{}': '{}' has no 'assets' list", uri, indexUri));
    }
    const auto assetsList = indexMap->value_or<gr::Tensor<gr::Value>>("assets", gr::Tensor<gr::Value>{}, indexMap->resource());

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
        const auto file = assetMap->value_or<std::string>("file", std::string());
        if (file.empty()) {
            return refuse(std::format("YAML bundle '{}': an entry of 'assets' in '{}' has no 'file'", uri, indexUri));
        }

        const auto blockUri = joinUri(uri, file);

        std::expected<std::string, pmt::yaml::ParseError> blockContent;
        if (cacheAvailable) {
            const auto modified     = assetMap->value_or<std::string>("modified", "undefined"s);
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
        const auto metadata  = blockMap->value_or<gr::property_map>("definition_metadata", gr::property_map{}, blockMap->resource());
        auto       blockType = metadata.value_or<std::string>("block_type", std::string());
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
        static constexpr TypeFacts kUnstatedFacts{}; // a bundle file states no description, and its exported ports' types follow from blocks of other modules
        bundle->entries.push_back(InstanceEntry{.name = blockType, .typeName = blockType, .create = &createYamlBundleBlock, .facts = &kUnstatedFacts});
    }
    bundle->units                     = {std::span<const InstanceEntry>{bundle->entries}};
    bundle->ownTables                 = Tables{bundle->units, {}, {}};
    static_cast<Descriptor&>(*bundle) = makeDescriptor(bundle->moduleIdText.c_str(), bundle->versionText.c_str(), bundle->licenseText.c_str(), bundle->ownTables);

    const ModuleRef module = bundle;
    if (const std::expected<void, Error> attached = registry.attach(module, ModuleOrigin::yamlBundle, bundle->source); !attached) {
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
