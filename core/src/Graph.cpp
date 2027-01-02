#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>
#include <gnuradio-4.0/meta/Format.hpp>

namespace gr {

Graph::Graph(property_map settings) : gr::Block<Graph>(std::move(settings)) {
    _blocks.reserve(100); // TODO: remove

    // nothing calls init() on a top-level graph, so the parameters it was constructed with would never reach its members
    reportRefusedSettings(this->settings().init());
    std::ignore = this->settings().applyStagedParameters();
}

std::expected<std::shared_ptr<BlockModel>, Error> Graph::emplaceBlock(std::string_view type, const property_map& initialSettings, const BlockRegistry& registry) {
    auto block = registry.create(type, initialSettings);
    if (block) {
        return addBlock(std::move(*block));
    }
    if (registry.containsSubGraph(type)) {
        auto subGraph = registry.createSubGraph(type, initialSettings);
        if (!subGraph) {
            return std::unexpected(std::move(subGraph).error());
        }
        return addBlock(std::move(*subGraph));
    }
    auto scheduler = registry.createScheduler(type, initialSettings);
    if (scheduler) {
        return addBlock(SchedulerModel::asBlockModelPtr(std::move(*scheduler)));
    }
    return std::unexpected(registry.containsScheduler(type) ? std::move(scheduler).error() : std::move(block).error());
}

std::expected<std::pair<std::shared_ptr<BlockModel>, std::shared_ptr<BlockModel>>, Error> Graph::replaceBlock(std::string_view uniqueName, std::string_view type, const property_map& properties, const BlockRegistry& registry) {
    const auto it = std::ranges::find_if(_blocks, [&uniqueName](const auto& block) { return block->uniqueName() == uniqueName; });
    if (it == _blocks.end()) {
        return std::unexpected(Error(gr::format("Block {} was not found in {}", uniqueName, this->unique_name)));
    }
    if (auto unexported = expectNoExportedPort(uniqueName); !unexported.has_value()) {
        return std::unexpected(unexported.error());
    }

    auto created = registry.create(type, properties);
    if (!created) {
        return std::unexpected(std::move(created).error());
    }
    std::shared_ptr<BlockModel> newBlock = std::move(*created);
    std::shared_ptr<BlockModel> oldBlock = *it;

    const auto        touchesOldBlock = [&oldBlock](const Edge& edge) { return edge._sourceBlock == oldBlock || edge._destinationBlock == oldBlock; };
    std::vector<Edge> inheritedEdges  = _edges | std::views::filter(touchesOldBlock) | std::ranges::to<std::vector>();
    eraseEdgesOf(oldBlock);
    for (Edge& edge : inheritedEdges) {
        if (edge._sourceBlock == oldBlock) {
            edge._sourceBlock = newBlock;
        }
        if (edge._destinationBlock == oldBlock) {
            edge._destinationBlock = newBlock;
        }
        edge._state = Edge::EdgeState::WaitingToBeConnected;
        _edges.push_back(std::move(edge));
    }

    newBlock->init(Block<Graph>::progress, this->compute_domain);
    {
        std::lock_guard lock(_blocksMutex);
        _blocks.erase(it);
        _blocks.push_back(newBlock);
    }

    return std::pair{std::move(oldBlock), newBlock};
}

namespace {
std::expected<std::string, Error> definedPortName(const std::shared_ptr<BlockModel>& block, PortDirection direction, const PortDefinition& definition, log::CallSite location) {
    constexpr static auto stringBased = [](const PortDefinition::StringBased& portdef) -> std::expected<std::string, Error> { return portdef.name; };
    const auto            indexBased  = [direction, &block, &location](const PortDefinition::IndexBased& portdef) -> std::expected<std::string, Error> {
        const auto& ports = direction == PortDirection::INPUT ? block->dynamicInputPorts() : block->dynamicOutputPorts();
        if (portdef.topLevel >= ports.size()) {
            return std::unexpected(Error(gr::format("port index {} out of range for block {}", portdef.topLevel, block->uniqueName()), location));
        }
        auto baseName = BlockModel::portName(ports[portdef.topLevel]);
        return portdef.subIndex == meta::invalid_index ? baseName : gr::format("{}#{}", baseName, portdef.subIndex);
    };
    return std::visit(meta::overloaded{stringBased, indexBased}, definition.definition);
}
} // namespace

std::expected<std::shared_ptr<BlockModel>, Error> Graph::groupBlocks(std::span<const std::shared_ptr<BlockModel>> targetBlocks, std::string_view schedulerTypename, const BlockRegistry& registry, const property_map& parameters, log::CallSite location) {
    if (targetBlocks.empty()) {
        return std::unexpected(Error("cannot group an empty set of blocks", location));
    }

    const auto isGrouped = [&targetBlocks](const std::shared_ptr<BlockModel>& block) { return std::ranges::contains(targetBlocks, block); };

    struct PortExport {
        std::shared_ptr<BlockModel> block;
        PortDirection               direction;
        std::string                 internalName;
        std::string                 exportedName;

        auto doExport(gr::BlockModel& subgraph, log::CallSite srcloc) const { return subgraph.exportPort(true, block->uniqueName(), direction, internalName, exportedName, srcloc); }
    };
    std::vector<PortExport> exportOperations;

    const auto findOrCreateExport = [&exportOperations](const std::shared_ptr<BlockModel>& block, PortDirection direction, std::string internalName) -> std::string {
        auto alreadyPlanned = std::ranges::find_if(exportOperations, [&](const PortExport& exportOperation) { return exportOperation.block == block && exportOperation.direction == direction && exportOperation.internalName == internalName; });
        if (alreadyPlanned != exportOperations.end()) {
            return alreadyPlanned->exportedName;
        }

        const auto  isTaken      = [&](std::string_view candidate) { return std::ranges::any_of(exportOperations, [&](const PortExport& exportOperation) { return exportOperation.direction == direction && exportOperation.exportedName == candidate; }); };
        std::string exportedName = gr::format("{}.{}", block->name(), internalName);
        for (std::size_t suffix = 1; isTaken(exportedName); ++suffix) {
            exportedName = gr::format("{}.{}_{}", block->name(), internalName, suffix);
        }
        exportOperations.emplace_back(block, direction, std::move(internalName), exportedName);
        return exportedName;
    };

    struct CrossingEdge {
        Edge        edge;
        std::string newPortName;
        bool        sourceBlockIsInSubgraph;
    };
    std::vector<Edge>         internalEdges;
    std::vector<CrossingEdge> crossingEdges;
    for (const Edge& edge : _edges) {
        const bool sourceGrouped      = isGrouped(edge.sourceBlock());
        const bool destinationGrouped = isGrouped(edge.destinationBlock());
        if (sourceGrouped && destinationGrouped) {
            internalEdges.push_back(edge);
        } else if (sourceGrouped || destinationGrouped) {
            const auto& [insideBlock, definition, direction] = sourceGrouped //
                                                                   ? std::tuple{edge.sourceBlock(), edge.sourcePortDefinition(), PortDirection::OUTPUT}
                                                                   : std::tuple{edge.destinationBlock(), edge.destinationPortDefinition(), PortDirection::INPUT};
            auto portName                                    = definedPortName(insideBlock, direction, definition, location);
            if (!portName.has_value()) {
                return std::unexpected(portName.error());
            }
            crossingEdges.emplace_back(edge, findOrCreateExport(insideBlock, direction, portName.value()), sourceGrouped);
        }
    }

    constexpr std::string_view  kPlainSubGraphType = "gr::Graph";
    const std::string_view      containerType      = schedulerTypename.empty() ? kPlainSubGraphType : schedulerTypename;
    std::shared_ptr<BlockModel> subGraphModel;
    if (containerType == kPlainSubGraphType || registry.containsSubGraph(containerType)) {
        auto subGraph = registry.createSubGraph(containerType, parameters);
        if (!subGraph) {
            return std::unexpected(std::move(subGraph).error());
        }
        subGraphModel = std::move(*subGraph);
    } else if (auto scheduler = registry.createScheduler(containerType, parameters)) {
        subGraphModel = SchedulerModel::asBlockModelPtr(std::move(*scheduler));
    } else {
        return std::unexpected(std::move(scheduler).error());
    }
    gr::Graph* subGraph = subGraphModel->graph();

    // move all edges and blocks into the subgraphs
    std::erase_if(_edges, [&isGrouped](const Edge& edge) { return isGrouped(edge.sourceBlock()) || isGrouped(edge.destinationBlock()); });
    for (auto& block : targetBlocks) {
        subGraph->addBlock(block, false);
    }
    for (Edge& edge : internalEdges) {
        std::ignore = subGraph->addEdge(std::move(edge), location);
    }

    for (const PortExport& exportOperation : exportOperations) {
        if (auto result = exportOperation.doExport(*subGraphModel, location); !result.has_value()) {
            return std::unexpected(result.error());
        }
    }

    subGraphModel->init(Block<Graph>::progress, this->compute_domain);
    {
        std::lock_guard lock(_blocksMutex);
        std::erase_if(_blocks, isGrouped);
        _blocks.push_back(subGraphModel);
    }
    for (const CrossingEdge& crossover : crossingEdges) {
        const Edge&    edge = crossover.edge;
        EdgeParameters edgeParameters{.minBufferSize = edge.minBufferSize(), .weight = edge.weight(), .name = std::string(edge.name())};
        auto           connectResult = crossover.sourceBlockIsInSubgraph //
                                           ? connect(subGraphModel, PortDefinition(crossover.newPortName), edge.destinationBlock(), edge.destinationPortDefinition(), std::move(edgeParameters), location)
                                           : connect(edge.sourceBlock(), edge.sourcePortDefinition(), subGraphModel, PortDefinition(crossover.newPortName), std::move(edgeParameters), location);
        if (!connectResult.has_value()) {
            return std::unexpected(connectResult.error());
        }
    }

    return subGraphModel;
}

std::expected<void, Error> Graph::ungroupBlocks(std::shared_ptr<BlockModel> subgraphBlock, log::CallSite location) {
    assert(subgraphBlock->blockCategory() == block::Category::ScheduledBlockGroup || subgraphBlock->blockCategory() == block::Category::TransparentBlockGroup);
    gr::Graph* subGraph = subgraphBlock->graph();
    if (subGraph == nullptr) {
        return std::unexpected(Error(gr::format("sub-graph '{}' does not expose its graph", subgraphBlock->uniqueName()), location));
    }

    struct InternalPort {
        std::shared_ptr<BlockModel> block;
        std::string                 portName;
    };
    using ExportedPortMap = std::unordered_map<std::string, InternalPort>;

    // mapping from the exported port name that the outer graph sees to the
    // inner block and its port that it represents
    const auto mapExternalNameToPort = [&subGraph, &location](property_map exportedPorts) -> std::expected<ExportedPortMap, Error> {
        ExportedPortMap map;
        for (const auto& [blockUniqueName, portEntries] : exportedPorts) {
            const auto ports = portEntries.get_if<property_map>();
            if (!ports.has_value()) {
                continue;
            }

            const auto innerBlock = graph::findBlock(*subGraph, std::string_view(blockUniqueName), location);
            if (!innerBlock.has_value()) {
                return std::unexpected(innerBlock.error());
            }

            for (const auto& [internalName, exportEntry] : *ports) {
                const auto exportInfo = exportEntry.get_if<property_map>();
                if (!exportInfo.has_value()) {
                    continue;
                }

                const auto exportedName = exportInfo->value_or<std::string_view>("exportedName", std::string_view{});
                if (!exportedName.empty()) {
                    map.emplace(std::string(exportedName), InternalPort{innerBlock.value(), std::string(internalName)});
                }
            }
        }
        return map;
    };

    const auto exportedInputs  = mapExternalNameToPort(subgraphBlock->exportedInputPorts());
    const auto exportedOutputs = mapExternalNameToPort(subgraphBlock->exportedOutputPorts());
    if (!exportedInputs.has_value()) {
        return std::unexpected(exportedInputs.error());
    }
    if (!exportedOutputs.has_value()) {
        return std::unexpected(exportedOutputs.error());
    }

    // search for all the connections to the subgraph first to avoid failing in the middle of the ungrouping operation due to an invalid name
    struct ConnectedEdge {
        std::size_t  edgeIndex;
        InternalPort correspondingInnerPort;
        bool         connectedToOutputs;
    };
    std::vector<ConnectedEdge> connectedEdges;
    for (std::size_t edgeIndex = 0UZ; edgeIndex < _edges.size(); ++edgeIndex) {
        const Edge& edge = _edges[edgeIndex];
        for (const bool connectedToOutputs : {true, false}) {
            if ((connectedToOutputs ? edge.sourceBlock() : edge.destinationBlock()) != subgraphBlock) {
                continue;
            }

            const PortDirection direction    = connectedToOutputs ? PortDirection::OUTPUT : PortDirection::INPUT;
            auto                exportedName = definedPortName(subgraphBlock, direction, connectedToOutputs ? edge.sourcePortDefinition() : edge.destinationPortDefinition(), location);
            if (!exportedName.has_value()) {
                return std::unexpected(exportedName.error());
            }

            const ExportedPortMap& exportedPorts = connectedToOutputs ? exportedOutputs.value() : exportedInputs.value();
            const auto             exportedIt    = exportedPorts.find(exportedName.value());
            if (exportedIt == exportedPorts.end()) {
                return std::unexpected(Error(gr::format("edge references non-exported port '{}' of sub-graph '{}'", exportedName.value(), subgraphBlock->uniqueName()), location));
            }

            connectedEdges.emplace_back(edgeIndex, exportedIt->second, connectedToOutputs);
        }
    }

    // move the blocks and internal edges into this graph
    {
        std::lock_guard lock(_blocksMutex);
        std::erase(_blocks, subgraphBlock);
        _blocks.append_range(subGraph->blocks());
    }
    for (Edge& edge : subGraph->edges()) {
        std::ignore = addEdge(std::move(edge), location);
    }

    for (const ConnectedEdge& oldEdgeDescription : connectedEdges) {
        Edge& edge = _edges[oldEdgeDescription.edgeIndex];
        if (oldEdgeDescription.connectedToOutputs) {
            edge = Edge(oldEdgeDescription.correspondingInnerPort.block,            //
                PortDefinition(oldEdgeDescription.correspondingInnerPort.portName), //
                edge.destinationBlock(), edge.destinationPortDefinition(),          //
                edge.minBufferSize(), edge.weight(), std::string(edge.name()));
        } else {
            edge = Edge(edge.sourceBlock(), edge.sourcePortDefinition(),            //
                oldEdgeDescription.correspondingInnerPort.block,                    //
                PortDefinition(oldEdgeDescription.correspondingInnerPort.portName), //
                edge.minBufferSize(), edge.weight(), std::string(edge.name()));
        }
    }

    subGraph->_edges.clear(); // moved into this graph, still connected
    subGraph->clear();
    return {};
}

namespace graph {
namespace {
property_map serializeTypes(auto&& entries) {
    std::vector<std::string> names;
    for (const module::InstanceEntry& entry : entries) {
        names.emplace_back(entry.name.empty() ? entry.typeName : entry.name);
    }
    std::ranges::sort(names);
    names.erase(std::ranges::unique(names).begin(), names.end());
    Tensor<Value> types(names | std::views::transform([](const std::string& type) { return Value(type); }));
    return property_map{{message::key::kTypes, types}};
}
} // namespace

property_map blockTypes(const BlockRegistry& registry) { return serializeTypes(registry.snapshot().blocks()); }

property_map schedulerTypes(const BlockRegistry& registry) { return serializeTypes(registry.snapshot().schedulers()); }

std::optional<Message> listBlockTypes(const BlockRegistry& registry, Message request) { return toReply(request, blockTypes(registry)); }

std::optional<Message> listSchedulerTypes(const BlockRegistry& registry, Message request) { return toReply(request, schedulerTypes(registry)); }

std::optional<Message> describeType(const BlockRegistry& registry, Message request) {
    namespace key                                 = module::key;
    const std::expected<ValueMapView, Error> data = message::data(request);
    const std::string_view                   type = data.has_value() ? data->get_if(message::key::kType).value_or(std::string_view{}) : std::string_view{};
    if (type.empty()) {
        return toErrorReply(request, "RegistryTypeFacts needs the 'type' to describe");
    }
    const BlockRegistry::Snapshot snapshot = registry.snapshot(); // the facts are views into a module: it stays attached until the reply is built
    const module::InstanceEntry*  entry    = snapshot.entry(type, BlockRegistry::EntryKind::block);
    entry                                  = entry != nullptr ? entry : snapshot.entry(type, BlockRegistry::EntryKind::scheduler);
    if (entry == nullptr) {
        return toErrorReply(request, std::format("no block or scheduler type '{}' is registered", type));
    }
    const auto insertText = [](property_map& map, std::string_view textKey, std::string_view text) {
        if (!text.empty()) {
            map.insert_or_assign(std::string(textKey), std::string(text));
        }
    };
    const auto insertSettings = [&](property_map& map, std::string_view listKey, std::span<const settings::SettingFacts> settings) {
        if (settings.empty()) {
            return;
        }
        Tensor<Value> list(settings | std::views::transform([&](const settings::SettingFacts& setting) {
            property_map facts{{std::string(key::kName), std::string(setting.name)}, {std::string(key::kValueType), std::string(setting.enumType.empty() ? setting.valueType : "enum")}, {std::string(key::kVisible), setting.visible}};
            insertText(facts, key::kEnumType, setting.enumType);
            if (!setting.enumValues.empty()) {
                facts.insert_or_assign(std::string(key::kEnumValues), Tensor<Value>(setting.enumValues | std::views::transform([](std::string_view name) { return Value(std::string(name)); })));
            }
            insertText(facts, key::kDescription, setting.description);
            insertText(facts, key::kDocumentation, setting.documentation);
            insertText(facts, key::kUnit, setting.unit);
            for (const auto& [limitKey, limit] : {std::pair{key::kMin, setting.min}, std::pair{key::kMax, setting.max}}) {
                std::visit(meta::overloaded{[](std::monostate) {}, [&](auto bound) { facts.insert_or_assign(std::string(limitKey), bound); }}, limit);
            }
            return Value(std::move(facts));
        }));
        map.insert_or_assign(std::string(listKey), std::move(list));
    };

    const module::TypeFacts& facts = *entry->facts;
    property_map             reply{{message::key::kType, std::string(type)}};
    insertText(reply, key::kDescription, facts.description);
    insertText(reply, key::kGlyph, entry->glyph);
    insertText(reply, key::kOutline, entry->outline);
    if (entry->outline.empty() && entry->shape != BlockShape::rectangle) {
        reply.insert_or_assign(std::string(key::kShape), std::string(meta::enumName(entry->shape).value_or("")));
    }
    if (facts.drawableCategory != UICategory::None) {
        reply.insert_or_assign(std::string(key::kDrawable), property_map{{"Category", std::string(meta::enumName(facts.drawableCategory).value_or(""))}, {"Toolkit", std::string(facts.drawableToolkit)}});
    }
    property_map inputs;
    property_map outputs;
    for (const module::PortFacts& port : facts.ports) {
        property_map portFacts{{std::string(key::kName), std::string(port.name)}, {std::string(key::kValueType), std::string(port.valueType)}, //
            {std::string(key::kStream), any(port.mask, port::BitMask::Stream)}, {std::string(key::kSynchronous), any(port.mask, port::BitMask::Synchronous)}, {std::string(key::kOptional), any(port.mask, port::BitMask::Optional)}};
        if (port.count != 1UZ) {
            portFacts.insert_or_assign(std::string(key::kSize), static_cast<gr::Size_t>(port.count));
        }
        (any(port.mask, port::BitMask::Input) ? inputs : outputs).insert_or_assign(std::string(port.name), std::move(portFacts));
    }
    if (!inputs.empty()) {
        reply.insert_or_assign(std::string(serialization_fields::kBlockInputPorts), std::move(inputs));
    }
    if (!outputs.empty()) {
        reply.insert_or_assign(std::string(serialization_fields::kBlockOutputPorts), std::move(outputs));
    }
    insertSettings(reply, key::kSettings, facts.settings);
    insertSettings(reply, key::kInheritedSettings, module::inheritedSettingFacts());
    std::vector<Value> graphs;
    for (const module::GraphFacts& graph : facts.graphs) {
        std::expected<std::string, Error> yaml = module::graphYaml(graph);
        if (!yaml.has_value()) {
            return toErrorReply(request, yaml.error().message);
        }
        graphs.emplace_back(property_map{{std::string(key::kRole), std::string(meta::enumName(graph.role).value_or(""))}, {std::string(key::kName), std::string(graph.name)}, {std::string(message::key::kYaml), std::move(*yaml)}});
    }
    if (!graphs.empty()) {
        reply.insert_or_assign(std::string(key::kGraphs), Tensor<Value>(graphs));
    }
    return toReply(request, std::move(reply));
}

std::optional<Message> inspectBlock(const BlockRegistry& registry, const Graph& graph, const Message& request) {
    Message                                  reply = message::make(message::Command::Notify, {.endpoint = graph::property::kBlockInspected});
    const std::expected<ValueMapView, Error> data  = message::data(request);
    if (!data.has_value()) {
        return toErrorReply(reply, "Invalid block specification");
    }
    const std::string_view uniqueName = data->get_if(message::key::kUniqueName).value_or(std::string_view{});
    if (uniqueName.empty()) {
        return toErrorReply(reply, "Invalid block specification");
    }

    const std::expected<std::shared_ptr<BlockModel>, Error> block = graph::findBlock(graph, uniqueName);
    if (!block.has_value()) {
        return toErrorReply(reply, block.error());
    }

    if (data->get_if(message::key::kSerializationFormat).value_or(std::string_view{}) == "yaml") {
        return toReply(reply, property_map{{message::key::kYaml, pmt::yaml::serialize(serializeBlock(*block, BlockSerializationFlags::SavedGraph, registry))}});
    }
    return toReply(reply, serializeBlock(*block, BlockSerializationFlags::All, registry));
}

std::optional<Message> inspectGraph(const BlockRegistry& registry, const Graph& graph, Message request) {
    const std::expected<ValueMapView, Error> data          = message::data(request);
    const bool                               yamlSerialize = data.has_value() && data->get_if(message::key::kSerializationFormat).value_or(std::string_view{}) == "yaml";
    property_map                             payload;
    if (!yamlSerialize) {
        payload = [&] {
            property_map serializedGraph;
            auto&        result = serializedGraph;

            result[std::pmr::string(serialization_fields::kBlockName)]       = std::string(graph.name);
            result[std::pmr::string(serialization_fields::kBlockUniqueName)] = std::string(graph.unique_name);

            property_map serializedChildren;
            for (const auto& child : graph.blocks()) {
                serializedChildren[std::pmr::string(child->uniqueName())] = serializeBlock(child, BlockSerializationFlags::All, registry);
            }
            result[std::pmr::string("children")] = std::move(serializedChildren);

            property_map serializedEdges;
            std::size_t  index = 0UZ;
            for (const auto& edge : graph.edges()) {
                serializedEdges[convert_string_domain(std::to_string(index))] = serializeEdge(edge);
                index++;
            }
            result[std::pmr::string(serialization_fields::kBlockEdges)] = std::move(serializedEdges);
            return result;
        }();
    } else {
        payload = property_map{{message::key::kYaml, saveGrc(graph, registry)}};
    }

    request.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(graph::property::kGraphInspected));
    return toReply(request, std::move(payload));
}
} // namespace graph
} // namespace gr
