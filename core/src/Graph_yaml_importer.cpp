#include <gnuradio-4.0/Graph_yaml_importer.hpp>

#include <algorithm>
#include <format>
#include <map>
#include <ranges>
#include <utility>
#include <vector>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>

namespace gr {

namespace detail {

namespace {
std::expected<void, gr::Error> loadBlockSettings(BlockModel& block, const property_map& blockData) {
    auto       parameters = blockData.value_or<property_map>("parameters", property_map{});
    const auto scheduler  = blockData.get_if<ValueMapView>("scheduler").value_or(ValueMapView{});
    // Use scheduler settings, but keep the outer block name.
    for (const auto& [key, value] : scheduler.get_if<ValueMapView>("parameters").value_or(ValueMapView{})) {
        parameters.insert_or_assign(key, value);
    }
    if (auto loaded = block.settings().loadParametersFromPropertyMap(parameters); !loaded.has_value()) {
        return loaded;
    }

    if (auto it = blockData.find("ctx_parameters"); it != blockData.end()) {
        const Value ctxParamsValue = (*it).second; // bind to lvalue so the TensorView aliases live storage
        auto        parametersCtx  = ctxParamsValue.get_if<TensorView<Value>>();
        if (!parametersCtx) {
            return std::unexpected(gr::Error("ctx_parameters is not a vector<Value>"));
        }

        for (const auto& ctxPmt : *parametersCtx) {
            const auto ctxPar = ctxPmt.get_if<property_map>();
            if (!ctxPar) {
                return std::unexpected(gr::Error("ctxPar is not a property_map"));
            }

            // bind to lvalues — string_view / get_if<>() pointers alias the Value's storage
            const auto findOrImpl = [&ctxPar](std::string_view key) -> Value {
                if (const auto entryIt = ctxPar->find(key); entryIt != ctxPar->end()) {
                    return (*entryIt).second;
                }
                return Value{};
            };
            const auto findOr = [&findOrImpl](const auto& key) -> Value {
                if (auto result = findOrImpl(key.key()); result) {
                    return result;
                }
                return findOrImpl(key.shortKey());
            };
            const Value ctxNameVal       = findOr(gr::tag::kContext);
            const Value ctxTimeVal       = findOr(gr::tag::kContextTime);
            const Value ctxParametersVal = findOrImpl("parameters");
            const auto  ctxName          = std::string(ctxNameVal.value_or(std::string_view{}));
            const auto  ctxTime          = ctxTimeVal.get_if<std::uint64_t>();
            const auto  ctxParameters    = ctxParametersVal.get_if<property_map>();

            if (ctxName.empty() || !ctxTime || !ctxParameters) {
                return std::unexpected(gr::Error("Missing context values for loadParametersFromPropertyMap"));
            }

            if (auto loaded = block.settings().loadParametersFromPropertyMap(*ctxParameters, SettingsCtx{*ctxTime, ctxName}); !loaded.has_value()) {
                return loaded;
            }
        }
    }

    if (const auto failed = block.settings().activateContext(); failed == std::nullopt) {
        return std::unexpected(gr::Error("Settings for context could not be activated"));
    }
    return {};
}
// loads the "graph" of `grcBlock` into the inner graph of `graphWrapper` and exports its ports
std::expected<void, gr::Error> fillSubGraph(const BlockRegistry& registry, BlockModel& graphWrapper, const gr::property_map& grcBlock, log::CallSite location) {
    const auto graphIt = grcBlock.find("graph");
    if (graphIt == grcBlock.end()) {
        return {};
    }
    const Value graphEntry   = (*graphIt).second;
    const auto  graphDataMap = graphEntry.get_if<property_map>();
    if (!graphDataMap) {
        return {};
    }
    const auto& graphData = *graphDataMap;
    gr::Graph&  graph     = *graphWrapper.graph();
    if (auto result = loadGraphFromMap(graph, graphData, registry); !result.has_value()) {
        return result;
    }

    const auto exportedPortsIt = graphData.find("exported_ports");
    // Tensor<Value> decode requires Value::_resource for sub-Value allocations.
    const Value exportedPortsValue = exportedPortsIt != graphData.end() ? Value{(*exportedPortsIt).second} : Value{};
    const auto  exportedPorts      = exportedPortsValue.value_or(Tensor<Value>{});
    for (const auto& exportedPortValue : exportedPorts) {
        auto exportedPort = exportedPortValue.get_if<TensorView<Value>>();
        if (!exportedPort || exportedPort->size() != 4) {
            return std::unexpected(gr::Error(std::format("Unable to parse exported port ({} instead of 4 elements)", exportedPort ? exportedPort->size() : -1UZ)));
        }

        // snapshot keeps Values alive so string_views from value_or<> don't dangle
        const auto fields              = exportedPort->owned();
        const auto requiredBlockName   = fields.data()[0].value_or(std::string_view{});
        const auto portDirectionString = fields.data()[1].value_or(std::string_view{});
        const auto internalPortName    = fields.data()[2].value_or(std::string_view{});
        const auto exportedPortName    = fields.data()[3].value_or(std::string_view{});
        if (requiredBlockName.data() == nullptr || portDirectionString.data() == nullptr || internalPortName.data() == nullptr || exportedPortName.data() == nullptr) {
            return std::unexpected(gr::Error("Required fields for exported ports missing"));
        }

        std::string blockUniqueName;
        for (const auto& b : graph.blocks()) {
            if (b->name() == requiredBlockName) {
                blockUniqueName = b->uniqueName();
            }
        }
        if (blockUniqueName.empty()) {
            return std::unexpected(gr::Error(std::format("Required Block {} not found in:\n{}", requiredBlockName, gr::graph::format(graph)), location));
        }

        if (auto result = graphWrapper.exportPort(true,                                        //
                blockUniqueName,                                                               //
                portDirectionString == "INPUT" ? PortDirection::INPUT : PortDirection::OUTPUT, //
                internalPortName,                                                              //
                exportedPortName);
            !result.has_value()) {
            return std::unexpected(std::move(result).error());
        }
    }
    return {};
}
} // namespace

std::expected<std::unique_ptr<BlockModel>, gr::Error> createSubGraph(const gr::property_map& grcBlock, const BlockRegistry& registry, log::CallSite location) {
    auto blockName = getProperty<std::string>(grcBlock, "parameters"sv, "name"sv);
    if (!blockName) {
        return std::unexpected(std::move(blockName).error());
    }
    auto subGraph = std::make_unique<GraphWrapper<gr::Graph>>();
    subGraph->setName(*blockName);
    if (auto result = loadBlockSettings(*subGraph, grcBlock); !result.has_value()) {
        return std::unexpected(std::move(result).error());
    }
    if (auto result = fillSubGraph(registry, *subGraph, grcBlock, location); !result.has_value()) {
        return std::unexpected(std::move(result).error());
    }
    return std::unique_ptr<BlockModel>(std::move(subGraph));
}

std::expected<void, gr::Error> loadGraphFromMap(gr::Graph& resultGraph, const gr::property_map& yaml, const BlockRegistry& registry, log::CallSite location) {
    std::map<std::string, std::shared_ptr<BlockModel>, std::less<>> createdBlocks;

    Tensor<Value> blks;
    if (auto it = yaml.find("blocks"); it != yaml.end()) {
        const Value blkValue = (*it).second; // ValueMap iter yields by value; bind to lvalue so view aliases live storage
        if (auto blkView = blkValue.get_if<TensorView<Value>>()) {
            blks = blkView->owned();
        }
    }

    for (const auto& blk : blks) {
        const auto grcBlockMap = blk.get_if<property_map>();
        if (!grcBlockMap) {
            continue;
        }
        const auto& grcBlock = *grcBlockMap;

        auto blockName = getProperty<std::string>(grcBlock, "parameters"sv, "name"sv);
        if (!blockName) {
            return std::unexpected(std::move(blockName).error());
        }

        auto blockType = getProperty<std::string>(grcBlock, "id"sv);
        if (!blockType) {
            return std::unexpected(std::move(blockType).error());
        }

        if (*blockType == "SUBGRAPH") {
            auto       schedulerIt = grcBlock.find("scheduler");
            const bool isManaged   = schedulerIt != grcBlock.end();

            if (isManaged) {
                const Value schedulerValue = (*schedulerIt).second; // bind to lvalue so the Map* below aliases live storage
                auto        schedulerPmt   = schedulerValue.get_if<property_map>();
                if (!schedulerPmt) {
                    return std::unexpected(gr::Error("scheduler is not a property_map"));
                }
                auto schedulerIdResult = getProperty<std::string>(*schedulerPmt, "id"sv);
                if (!schedulerIdResult) {
                    return std::unexpected(std::move(schedulerIdResult).error());
                }
                auto schedulerId = std::move(*schedulerIdResult);

                auto scheduler = registry.createScheduler(schedulerId, schedulerPmt->value_or<property_map>("parameters", property_map{}));
                if (!scheduler) {
                    return std::unexpected(std::move(scheduler).error());
                }

                auto schedulerBlock = SchedulerModel::asBlockModelPtr(*scheduler);
                if (auto result = loadBlockSettings(*schedulerBlock, grcBlock); !result.has_value()) {
                    return result;
                }
                std::ignore = schedulerBlock->settings().applyStagedParameters();
                resultGraph.addBlock(schedulerBlock);
                createdBlocks[*blockName] = schedulerBlock;
                schedulerBlock->setName(*blockName);

                if (auto result = fillSubGraph(registry, *schedulerBlock, grcBlock, location); !result.has_value()) {
                    return result;
                }

            } else {
                auto subGraph = createSubGraph(grcBlock, registry, location);
                if (!subGraph) {
                    return std::unexpected(std::move(subGraph).error());
                }
                std::shared_ptr<BlockModel> subGraphBlock = std::move(*subGraph);
                createdBlocks[*blockName]                 = resultGraph.addBlock(std::move(subGraphBlock));
            }
        } else {
            auto currentBlock = registry.create(*blockType, property_map{});
            if (!currentBlock) {
                return std::unexpected(std::move(currentBlock).error());
            }

            (*currentBlock)->setName(*blockName);

            if (auto result = loadBlockSettings(**currentBlock, grcBlock); !result.has_value()) {
                return result;
            }

            createdBlocks[*blockName] = resultGraph.addBlock(std::move(*currentBlock));
        }
    }

    Tensor<Value> connections;
    if (auto it = yaml.find("connections"); it != yaml.end()) {
        const Value connValue = (*it).second; // bind to lvalue so the TensorView aliases live storage
        if (auto connView = connValue.get_if<TensorView<Value>>()) {
            connections = connView->owned();
        }
    }

    for (const auto& conn : connections) {
        auto connectionView = conn.get_if<TensorView<Value>>();
        if (!connectionView || connectionView->size() < 4) {
            return std::unexpected(gr::Error(std::format("Unable to parse connection ({} instead of >=4 elements)", connectionView ? connectionView->size() : -1UZ)));
        }
        const auto& connection = *connectionView;

        struct ParsedBlockPort {
            decltype(createdBlocks)::iterator blockIt;
            PortDefinition                    portDefinition;
        };

        auto parseBlockPort = [&](const Value& blockField, const Value& portField) -> std::expected<ParsedBlockPort, gr::Error> {
            const auto blockName = blockField.value_or(std::string_view{});
            if (blockName.empty()) {
                return std::unexpected(gr::Error("Invalid blockField"));
            }
            auto block = createdBlocks.find(blockName);
            if (block == createdBlocks.end()) {
                return std::unexpected(gr::Error(std::format("Unknown block '{}'", blockName)));
            }

            if (portField.is_tensor()) { // collection port written as [topLevel, subIndex]
                const auto indices = pmt::convertTo<std::vector<std::int64_t>, pmt::ConversionPolicy::Safe>(portField);
                if (!indices) {
                    return std::unexpected(gr::Error(std::format("Port definition of type {}:{} is not a list of indices", portField.value_type(), portField.container_type())));
                }
                if (indices->size() != 2UZ) {
                    return std::unexpected(gr::Error(std::format("Port definition has invalid length ({} instead of 2)", indices->size())));
                }
                const std::int64_t topLevel = (*indices)[0UZ];
                const std::int64_t subIndex = (*indices)[1UZ];
                if (!std::in_range<std::size_t>(topLevel) || !std::in_range<std::size_t>(subIndex)) {
                    return std::unexpected(gr::Error(std::format("Port definition has out-of-range indices [{}, {}]", topLevel, subIndex)));
                }

                return ParsedBlockPort{block, {static_cast<std::size_t>(topLevel), static_cast<std::size_t>(subIndex)}};

            } else if (const auto portFieldString = portField.value_or(std::string_view{}); portFieldString.data()) {
                return ParsedBlockPort{block, {std::string(portFieldString)}};

            } else {
                const auto* index = portField.template get_if<std::int64_t>();
                if (index == nullptr) {
                    return std::unexpected(gr::Error(std::format("Port definition of type {}:{} is neither an index, an index pair, nor a port name", portField.value_type(), portField.container_type())));
                }
                if (!std::in_range<std::size_t>(*index)) {
                    return std::unexpected(gr::Error(std::format("Port definition has an out-of-range index {}", *index)));
                }
                return ParsedBlockPort{block, {static_cast<std::size_t>(*index)}};
            }
        };

        auto src = parseBlockPort(connection[0], connection[1]);
        if (!src) {
            return std::unexpected(std::move(src).error());
        }
        auto dst = parseBlockPort(connection[2], connection[3]);
        if (!dst) {
            return std::unexpected(std::move(dst).error());
        }

        if (connection.size() == 4) {
            if (auto r = resultGraph.connect(src->blockIt->second, src->portDefinition, dst->blockIt->second, dst->portDefinition, EdgeParameters{.minBufferSize = undefined_size, .weight = graph::defaultWeight}, location); !r.has_value()) {
                return std::unexpected(gr::Error(std::format("connection failed: {}", r.error().message)));
            }
        } else {
            std::size_t minBufferSize{};
            pmt::ValueVisitor([&minBufferSize]<typename TValue>(const TValue& value) {
                if constexpr (std::is_same_v<TValue, std::size_t>) {
                    minBufferSize = value;
                } else if constexpr (std::is_integral_v<TValue>) {
                    minBufferSize = static_cast<std::size_t>(value);
                } else {
                    minBufferSize = std::numeric_limits<std::size_t>::max();
                }
            }).visit(connection[4]);

            if (auto r = resultGraph.connect(src->blockIt->second, src->portDefinition, dst->blockIt->second, dst->portDefinition, EdgeParameters{.minBufferSize = minBufferSize, .weight = graph::defaultWeight}, location); !r.has_value()) {
                return std::unexpected(gr::Error(std::format("connection failed: {}", r.error().message)));
            }
        }
    }

    return {};
}

gr::property_map saveGraphToMap(const gr::Graph& rootGraph, const BlockRegistry& registry, int serializationFlags) {
    property_map result;

    {
        const std::size_t nBlocks = gr::graph::countBlocks<gr::block::Category::NormalBlock>(rootGraph);
        Tensor<Value>     serializedBlocks;
        serializedBlocks.reserve(nBlocks);
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(rootGraph, [&serializedBlocks, &registry, serializationFlags](const std::shared_ptr<BlockModel>& block) { serializedBlocks.emplace_back(serializeBlock(block, serializationFlags & ~BlockSerializationFlags::Icon, registry)); });
        result.insert_or_assign(std::string_view{"blocks"}, std::move(serializedBlocks));
    }

    {
        const std::size_t nEdges = gr::graph::countEdges<block::Category::NormalBlock>(rootGraph);
        Tensor<Value>     serializedConnections;
        serializedConnections.reserve(nEdges);
        graph::forEachEdge<block::Category::NormalBlock>(rootGraph, [&serializedConnections](const Edge& edge) { // NormalBlock -> perhaps can be modelled to 'ALL' for a cleaner sub-graph handling
            Tensor<Value> seq;
            seq.reserve(7);

            auto writePortDefinition = [&](const auto& definition) {
                if (auto* idx = std::get_if<PortDefinition::IndexBased>(&definition.definition)) {
                    if (idx->subIndex != meta::invalid_index) {
                        Tensor<Value> seqPort;
                        seqPort.reserve(2);
                        seqPort.push_back(std::int64_t(idx->topLevel));
                        seqPort.push_back(std::int64_t(idx->subIndex));
                        seq.push_back(std::move(seqPort));
                    } else {
                        seq.push_back(std::int64_t(idx->topLevel));
                    }
                } else {
                    auto& str = std::get<PortDefinition::StringBased>(definition.definition);
                    seq.push_back(str.name);
                }
            };

            seq.push_back(edge.sourceBlock()->name());
            writePortDefinition(edge.sourcePortDefinition());

            seq.push_back(edge.destinationBlock()->name());
            writePortDefinition(edge.destinationPortDefinition());

            if (edge.minBufferSize() != std::numeric_limits<std::size_t>::max()) {
                seq.push_back(static_cast<gr::Size_t>(edge.minBufferSize()));
            }

            serializedConnections.emplace_back(std::move(seq));
        });
        result.insert_or_assign(std::string_view{"connections"}, std::move(serializedConnections));
    }

    return result;
}

std::expected<property_map, gr::Error> parseYamlMap(std::string_view yaml, log::CallSite location) {
    auto parsed = pmt::yaml::deserialize(yaml);
    if (!parsed) {
        return std::unexpected(gr::Error(std::format("Could not parse yaml: {}", parsed.error().message), location));
    }
    return std::move(*parsed);
}

} // namespace detail

namespace {

constexpr std::string_view kRequiresKey = "requires";
constexpr std::string_view kModuleKey   = meta::enumName(RequirementKind::module).value();
constexpr std::string_view kBundleKey   = meta::enumName(RequirementKind::bundle).value();
constexpr std::string_view kVersionKey  = "version";
constexpr std::string_view kUriKey      = "uri";
constexpr std::string_view kSha256Key   = "sha256"; // reserved
constexpr std::string_view kIndexKey    = "index";  // reserved

std::expected<std::vector<Requirement>, Error> parseRequirements(const property_map& yaml, log::CallSite location) {
    const auto it = yaml.find(kRequiresKey);
    if (it == yaml.end()) {
        return std::vector<Requirement>{};
    }
    const Value listValue = (*it).second; // bind to lvalue so the view aliases live storage
    const auto  listView  = listValue.get_if<TensorView<Value>>();
    if (!listView) {
        return std::unexpected(Error("requires: not a list", location));
    }
    const Tensor<Value> list = listView->owned();

    std::vector<Requirement> requirements;
    for (std::size_t position = 0UZ; position < list.size(); ++position) {
        const auto entryMap = list[position].get_if<property_map>();
        if (!entryMap) {
            return std::unexpected(Error(std::format("requires[{}]: not a map", position), location));
        }
        Requirement requirement{position, RequirementKind::module, {}, {}, {}};
        std::size_t nIds       = 0UZ;
        bool        hasVersion = false;
        for (const auto& [key, value] : *entryMap) {
            const Value field      = value; // bind to lvalue so the string view aliases live storage
            const bool  isId       = key == kModuleKey || key == kBundleKey;
            const bool  isReserved = key == kSha256Key || key == kIndexKey;
            if (!isId && !isReserved && key != kVersionKey && key != kUriKey) {
                return std::unexpected(Error(std::format("requires[{}]: key '{}' is not supported by this build", position, key), location));
            }
            if (!field.is_string()) {
                return std::unexpected(Error(std::format("requires[{}]: '{}' is not a string (quote it)", position, key), location));
            }
            const std::string text(field.value_or(std::string_view{}));
            if (isId) {
                ++nIds;
                requirement.kind = key == kModuleKey ? RequirementKind::module : RequirementKind::bundle;
                requirement.id   = text;
            } else if (key == kUriKey) {
                requirement.uri = text;
            } else if (isReserved) {
                log::warning("requires[{}]: '{}' is neither verified nor fetched by this build", position, key);
            } else {
                hasVersion               = true;
                requirement.versionRange = text;
            }
        }
        if (nIds != 1UZ) {
            return std::unexpected(Error(std::format("requires[{}]: needs exactly one of 'module' or 'bundle'", position), location));
        }
        if (requirement.id.empty()) {
            return std::unexpected(Error(std::format("requires[{}]: the module or bundle name is empty", position), location));
        }
        if (hasVersion) {
            if (const auto syntax = module::satisfies("0", requirement.versionRange); !syntax) {
                return std::unexpected(Error(std::format("{}: {}", requirement, syntax.error().message), location));
            }
        }
        requirements.push_back(std::move(requirement));
    }
    return requirements;
}

struct Match {
    std::string visibleVersion;
    bool        visibleInRange;
    std::string highestInRangeVersion;
};

std::expected<Match, Error> matchRequirement(const BlockRegistry::Snapshot& snapshot, const Requirement& requirement, log::CallSite location) {
    const auto inRange    = [&requirement](const ModuleRecord& record) { return requirement.versionRange.empty() || module::satisfies(record.descriptor->version, requirement.versionRange).value_or(false); };
    const auto isOfId     = [&requirement](const ModuleRecord& record) { return std::string_view{record.descriptor->moduleId} == requirement.id; };
    auto       candidates = snapshot.modules() | std::views::filter(isOfId);
    if (std::ranges::empty(candidates)) {
        return std::unexpected(Error(std::format("{}: not attached", requirement), location));
    }

    const std::vector<ModuleRecord> inRangeRecords = candidates | std::views::filter(inRange) | std::ranges::to<std::vector>();
    if (inRangeRecords.empty()) {
        std::vector<std::string> versions = candidates | std::views::transform([](const ModuleRecord& record) { return std::string{record.descriptor->version}; }) | std::ranges::to<std::vector>();
        std::ranges::sort(versions, [](const std::string& a, const std::string& b) { return module::compareVersions(a, b) < 0; });
        return std::unexpected(Error(std::format("{}: attached versions {} are outside the range", requirement, versions | std::views::join_with(std::string_view{", "}) | std::ranges::to<std::string>()), location));
    }
    const auto          isLower = [](const ModuleRecord& a, const ModuleRecord& b) { return module::compareVersions(a.descriptor->version, b.descriptor->version) < 0; };
    const ModuleRecord& highest = *std::ranges::max_element(inRangeRecords, isLower); // of equal versions the first listed
    const ModuleRecord  visible = snapshot.visibleModule(requirement.id);
    return Match{visible.descriptor->version, inRange(visible), highest.descriptor->version};
}

} // namespace

std::expected<std::vector<Requirement>, gr::Error> parseRequires(std::string_view grcYaml, log::CallSite location) {
    const auto yaml = detail::parseYamlMap(grcYaml, location);
    if (!yaml) {
        return std::unexpected(yaml.error());
    }
    return parseRequirements(*yaml, location);
}

std::expected<gr::meta::indirect<gr::Graph>, gr::Error> loadGrc(std::string_view yamlSrc, const BlockRegistry& registry, log::CallSite location) {
    gr::meta::indirect<gr::Graph> resultGraph;
    const auto                    yaml = pmt::yaml::deserialize(yamlSrc);
    if (!yaml) {
        return std::unexpected(gr::Error(std::format("Could not parse yaml: {}:{}\n{}", yaml.error().message, yaml.error().line, yamlSrc)));
    }

    const auto requirements = parseRequirements(*yaml, location);
    if (!requirements) {
        return std::unexpected(requirements.error());
    }
    const std::uint32_t changesBefore = registry.changeCount();
    {
        const BlockRegistry::Snapshot snapshot = registry.snapshot();
        for (const Requirement& requirement : *requirements) {
            const auto match = matchRequirement(snapshot, requirement, location);
            if (!match) {
                return std::unexpected(match.error());
            }
            if (!match->visibleInRange) {
                return std::unexpected(Error(std::format("{}: visible version {} is outside the range, {} is attached: pin it with BlockRegistry::pin(\"{}\", \"{}\")", requirement, match->visibleVersion, match->highestInRangeVersion, requirement.id, match->highestInRangeVersion), location));
            }
        }
    }

    if (auto result = detail::loadGraphFromMap(*resultGraph, *yaml, registry, location); !result.has_value()) {
        return std::unexpected(std::move(result).error());
    }

    if (!requirements->empty() && registry.changeCount() != changesBefore) { // without a lock: a concurrent attach, detach or pin must not leave blocks of two module versions in one graph
        return std::unexpected(Error("modules were attached, detached or pinned while the graph was loaded", location));
    }
    return resultGraph;
}

std::string saveGrc(const gr::Graph& rootGraph, const BlockRegistry& registry) {
    property_map saved = detail::saveGraphToMap(rootGraph, registry, BlockSerializationFlags::All & ~BlockSerializationFlags::TagDrivenSettings);

    struct Entry {
        RequirementKind kind;
        std::string     range;
        std::string     uri;
    };
    std::map<std::string, Entry, std::less<>> entryById;
    {
        const BlockRegistry::Snapshot snapshot = registry.snapshot();
        gr::graph::forEachBlock<gr::block::Category::All>(rootGraph, [&](const std::shared_ptr<BlockModel>& block) {
            const ModuleRecord record = snapshot.moduleOf(block->typeName());
            if (record.descriptor != nullptr && record.origin != ModuleOrigin::builtin && *record.descriptor->moduleId != '\0') {
                const RequirementKind kind = record.origin == ModuleOrigin::yamlBundle ? RequirementKind::bundle : RequirementKind::module;
                entryById.try_emplace(record.descriptor->moduleId, Entry{kind, module::compatibleRange(record.descriptor->version), std::string(record.sourceUri)});
            }
        });
    }
    if (!entryById.empty()) {
        Tensor<Value> requiresList;
        for (const auto& [id, entryData] : entryById) {
            property_map entry;
            entry.insert_or_assign(entryData.kind == RequirementKind::bundle ? kBundleKey : kModuleKey, id);
            entry.insert_or_assign(kVersionKey, entryData.range);
            if (!entryData.uri.empty()) {
                entry.insert_or_assign(kUriKey, entryData.uri);
            }
            requiresList.emplace_back(std::move(entry));
        }
        saved.insert_or_assign(kRequiresKey, std::move(requiresList));
    }
    return pmt::yaml::serialize(saved);
}

} // namespace gr
