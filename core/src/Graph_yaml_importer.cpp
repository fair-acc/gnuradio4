#include <gnuradio-4.0/Graph_yaml_importer.hpp>

#include <map>
#include <ranges>
#include <utility>

#include <gnuradio-4.0/PluginLoader.hpp>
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
} // namespace

std::expected<void, gr::Error> loadGraphFromMap(PluginLoader& loader, gr::Graph& resultGraph, const gr::property_map& yaml, log::CallSite location) {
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
            auto loadGraph = [&grcBlock, &loader, &location](auto graphWrapper) -> std::expected<void, gr::Error> {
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
                gr::Graph&  graph     = *graphWrapper->graph();
                if (auto result = loadGraphFromMap(loader, graph, graphData); !result.has_value()) {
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

                    if (auto result = graphWrapper->exportPort(true,                                       //
                            blockUniqueName,                                                               //
                            portDirectionString == "INPUT" ? PortDirection::INPUT : PortDirection::OUTPUT, //
                            internalPortName,                                                              //
                            exportedPortName);
                        !result.has_value()) {
                        return std::unexpected(std::move(result).error());
                    }
                }
                return {};
            };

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

                auto scheduler = loader.instantiateScheduler(schedulerId, schedulerPmt->value_or<property_map>("parameters", property_map{}));
                if (!scheduler) {
                    return std::unexpected(gr::Error(std::format("Unable to create scheduler of type '{}'", schedulerId)));
                }

                auto schedulerBlock = SchedulerModel::asBlockModelPtr(scheduler);
                if (auto result = loadBlockSettings(*schedulerBlock, grcBlock); !result.has_value()) {
                    return result;
                }
                std::ignore = schedulerBlock->settings().applyStagedParameters();
                resultGraph.addBlock(schedulerBlock);
                createdBlocks[*blockName] = schedulerBlock;
                schedulerBlock->setName(*blockName);

                if (auto result = loadGraph(schedulerBlock); !result.has_value()) {
                    return result;
                }

            } else {
                auto subGraph = std::make_shared<GraphWrapper<gr::Graph>>();
                subGraph->setName(*blockName);
                if (auto result = loadBlockSettings(*subGraph, grcBlock); !result.has_value()) {
                    return result;
                }
                createdBlocks[*blockName] = resultGraph.addBlock(subGraph);

                if (auto result = loadGraph(subGraph.get()); !result.has_value()) {
                    return result;
                }
            }
        } else {
            auto currentBlock = loader.instantiate(*blockType);
            if (!currentBlock) {
                return std::unexpected(gr::Error(std::format("Unable to create block of type '{}'", *blockType)));
            }

            currentBlock->setName(*blockName);

            if (auto result = loadBlockSettings(*currentBlock, grcBlock); !result.has_value()) {
                return result;
            }

            createdBlocks[*blockName] = resultGraph.addBlock(std::move(currentBlock));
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
            if (auto r = resultGraph.connect(src->blockIt->second, src->portDefinition, dst->blockIt->second, dst->portDefinition, EdgeParameters{.minBufferSize = undefined_size, .weight = graph::defaultWeight, .name = graph::defaultEdgeName}, location); !r.has_value()) {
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

            if (auto r = resultGraph.connect(src->blockIt->second, src->portDefinition, dst->blockIt->second, dst->portDefinition, EdgeParameters{.minBufferSize = minBufferSize, .weight = graph::defaultWeight, .name = graph::defaultEdgeName}, location); !r.has_value()) {
                return std::unexpected(gr::Error(std::format("connection failed: {}", r.error().message)));
            }
        }
    }

    return {};
}

gr::property_map saveGraphToMap(PluginLoader& loader, const gr::Graph& rootGraph) {
    property_map result;

    {
        const std::size_t nBlocks = gr::graph::countBlocks<gr::block::Category::NormalBlock>(rootGraph);
        Tensor<Value>     serializedBlocks;
        serializedBlocks.reserve(nBlocks);
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(rootGraph, [&serializedBlocks, &loader](const std::shared_ptr<BlockModel>& block) { serializedBlocks.emplace_back(serializeBlock(loader, block, BlockSerializationFlags::All)); });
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

std::expected<gr::meta::indirect<gr::Graph>, gr::Error> loadGrc(PluginLoader& loader, std::string_view yamlSrc, log::CallSite location) {
    gr::meta::indirect<gr::Graph> resultGraph;
    const auto                    yaml = pmt::yaml::deserialize(yamlSrc);
    if (!yaml) {
        return std::unexpected(gr::Error(std::format("Could not parse yaml: {}:{}\n{}", yaml.error().message, yaml.error().line, yamlSrc)));
    }

    if (auto result = detail::loadGraphFromMap(loader, *resultGraph, *yaml, location); !result.has_value()) {
        return std::unexpected(std::move(result).error());
    }
    return resultGraph;
}

std::string saveGrc(PluginLoader& loader, const gr::Graph& rootGraph) { return pmt::yaml::serialize(detail::saveGraphToMap(loader, rootGraph)); }

std::expected<void, gr::Error> detail::checkEmbeddedVersionConsistency(const std::unordered_map<std::string, YamlDefinitionsLoader::Definition>& knownDefs, const YamlDefinitionsLoader::Definition& def) {
    const auto blocksIt = def.definition.find("blocks");
    if (blocksIt == def.definition.cend()) {
        return {};
    }
    const gr::pmt::Value blocksEntry = (*blocksIt).second;
    const auto           outerBlocks = blocksEntry.get_if<gr::TensorView<gr::pmt::Value>>();
    if (!outerBlocks) {
        return {};
    }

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
            const auto blockType = getProperty<std::string>(innerBlockVal, "id");
            if (!blockType) {
                continue;
            }

            const auto embeddedVersion = getProperty<std::string>(innerBlockVal, "yaml_definition_information", "PLUGIN_VERSION");
            if (!embeddedVersion) {
                continue;
            }

            if (auto knownIt = knownDefs.find(*blockType); knownIt != knownDefs.end()) {
                const auto& currentVersion = knownIt->second.metadata.plugin_version;
                if (!currentVersion.empty() && *embeddedVersion != currentVersion) {
                    return std::unexpected(gr::Error(std::format("warning: inner block '{}' in definition '{}' was authored against version '{}' but current version is '{}'", *blockType, def.metadata.block_type, *embeddedVersion, currentVersion)));
                }
            }
        }
    }

    return {};
}

std::expected<std::shared_ptr<gr::BlockModel>, gr::Error> detail::instantiateBlockFromYamlDefinition(PluginLoader& loader, const detail::YamlDefinitionsLoader::Definition& def) noexcept {
    auto      consistencyResult = detail::checkEmbeddedVersionConsistency(loader.definitionForBlockName(), def);
    gr::Graph tempGraph;
    if (auto result = detail::loadGraphFromMap(loader, tempGraph, def.definition); !result.has_value()) {
        return std::unexpected(std::move(result).error());
    }
    auto blocks = tempGraph.blocks();
    if (blocks.empty()) {
        return std::unexpected(gr::Error{"YAML definition produced no blocks"});
    }

    auto& result = blocks.front();

    result->uiConstraints().insert_or_assign(std::string_view{"yaml_definition_information"}, gr::property_map{
                                                                                                  //
                                                                                                  {"BLOCK_TYPE", def.metadata.block_type},                                                                             //
                                                                                                  {"PLUGIN_NAME", def.metadata.plugin_name},                                                                           //
                                                                                                  {"PLUGIN_VERSION", def.metadata.plugin_version},                                                                     //
                                                                                                  {"BLOCK_DEFINITION", def.definition},                                                                                //
                                                                                                  {"BLOCK_DEFINITION_UPDATED_INFO", consistencyResult.has_value() ? std::string() : consistencyResult.error().message} //
                                                                                              });

    return result;
}

} // namespace gr
