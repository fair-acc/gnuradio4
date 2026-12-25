#include <string>

#include <gnuradio-4.0/BlockModel.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>

namespace {
void serializeBlockSettings(gr::property_map& output, gr::BlockModel& block, int flags) {
    using namespace gr;
    const bool  withTagDrivenSettings = (flags & BlockSerializationFlags::TagDrivenSettings) != 0;
    const auto& stored                = block.settings().getStoredAll();
    const auto  dropTagDriven         = [&](property_map parameters, const SettingsCtx& ctx) {
        if (!withTagDrivenSettings) {
            for (const std::string_view followsTag : block.settings().autoUpdateParameters(ctx)) {
                if (followsTag != "name") {
                    parameters.erase(followsTag);
                }
            }
        }
        return parameters;
    };

    output.emplace(serialization_fields::kBlockParameters, dropTagDriven(block.settings().get(), block.settings().activeContext()));

    Tensor<Value> ctxParamsSeq;
    ctxParamsSeq.reserve(stored.size());
    for (const auto& [ctx, ctxParameters] : stored) {
        if (ctx.empty()) { // skip default context
            continue;
        }
        for (const SettingsBase::CtxSettingsPair& version : ctxParameters) {
            property_map ctxParam;
            ctxParam.emplace(std::string_view{gr::tag::kContext}, version.context.context);
            ctxParam.emplace(std::string_view{gr::tag::kContextTime}, version.timed ? version.context.time : std::uint64_t{0}); // 0: untimed, stamped again on load
            ctxParam.emplace(serialization_fields::kBlockParameters, dropTagDriven(version.settings, version.context));
            ctxParamsSeq.emplace_back(std::move(ctxParam));
        }
    }
    output.emplace("ctx_parameters", std::move(ctxParamsSeq));
}

void appendSerializedExportedPorts(gr::Tensor<gr::Value>& destination, const gr::Graph& subgraph, const gr::property_map& exportedPorts, std::string_view direction) {
    for (const auto& [blockUniqueName, portMappings_] : exportedPorts) {
        const auto portMappings = portMappings_.get_if<gr::property_map>();
        if (!portMappings) {
            continue;
        }

        auto block = gr::graph::findBlock(subgraph, std::string_view(blockUniqueName));
        if (!block) {
            continue;
        }

        for (const auto& [internalPortName, exportInfo_] : *portMappings) {
            const gr::Value exportInfoValue = exportInfo_;
            const auto      exportInfo      = exportInfoValue.get_if<gr::property_map>();
            if (!exportInfo) {
                continue;
            }

            auto exportedNameIt = exportInfo->find("exportedName");
            if (exportedNameIt == exportInfo->end()) {
                continue;
            }

            const auto exportedName = exportedNameIt->second.value_or(std::string_view{});
            if (exportedName.data() == nullptr) {
                continue;
            }

            destination.emplace_back(gr::Tensor<gr::Value>(gr::data_from, {
                                                                              gr::Value(std::string(block.value()->name())),
                                                                              gr::Value(std::string(direction)),
                                                                              gr::Value(std::string(internalPortName)),
                                                                              gr::Value(std::string(exportedName)),
                                                                          }));
        }
    }
}
} // namespace

namespace gr {
property_map serializeBlockImpl(const std::shared_ptr<BlockModel>& block, int flags, const BlockRegistry& registry) {
    using namespace std::string_literals;

    const BlockRegistry::Snapshot snapshot = registry.snapshot();
    property_map                  result;
    result.emplace(serialization_fields::kBlockId, std::string(snapshot.registeredName(block->typeName())));
    result.emplace(serialization_fields::kBlockUniqueName, std::string(block->uniqueName()));
    result.emplace(serialization_fields::kBlockName, std::string(block->name()));
    result.emplace(serialization_fields::kBlockCategory, std::string(gr::meta::enumName(block->blockCategory()).value_or("")));

    if (!block->metaInformation().empty()) {
        result.emplace(serialization_fields::kBlockMetaInformation, block->metaInformation());
    }

    if (flags & BlockSerializationFlags::Settings) {
        serializeBlockSettings(result, *block, flags);
    }

    if (flags & BlockSerializationFlags::Icon) {
        const auto isOwnType = [typeName = block->typeName()](const module::InstanceEntry& entry) { return entry.typeName == typeName; };
        auto       entries   = snapshot.blocks();
        const auto it        = std::ranges::find_if(entries, isOwnType);
        const bool isFound   = it != std::ranges::end(entries);
        if (isFound && !(isInertSvg((*it).glyph) && isSquareGlyph((*it).glyph) && isInertSvg((*it).outline))) [[unlikely]] { // an entry not made by gr::BlockIcon, as a plugin may hand-build one
            log::warning("block type '{}': its icon SVG fails gr::isInertSvg or gr::isSquareGlyph and is left out of its serialised data", block->typeName());
        } else if (isFound) {
            const module::InstanceEntry& entry = *it;
            property_map                 icon;
            if (!entry.glyph.empty()) {
                icon.emplace("glyph", std::string(entry.glyph));
            }
            if (!entry.outline.empty()) {
                icon.emplace("outline", std::string(entry.outline));
            } else if (entry.shape != BlockShape::rectangle) {
                icon.emplace("shape", std::string(gr::meta::enumName(entry.shape).value_or("")));
            }
            if (!icon.empty()) {
                result.emplace("icon", std::move(icon));
            }
        }
    }

    if (flags & BlockSerializationFlags::Ports) {
        auto serializePortOrCollection = [](const auto& portOrCollection) {
            // TODO: Type names can be mangled. We need proper type names...
            if (auto* port = std::get_if<gr::DynamicPort>(&portOrCollection)) {
                return property_map{
                    {"name", std::string(port->metaInfo.name)}, //
                    {"type", port->typeName()}                  //
                };
            } else {
                auto& coll = std::get<BlockModel::NamedPortCollection>(portOrCollection);
                return property_map{
                    {"name", std::string(coll.name)},                                                    //
                    {"size", static_cast<gr::Size_t>(coll.ports.size())},                                //
                    {"type", coll.ports.empty() ? std::string() : std::string(coll.ports[0].typeName())} //
                };
            }
        };

        property_map inputPorts;
        for (const auto& portOrCollection : block->dynamicInputPorts()) {
            inputPorts[convert_string_domain(BlockModel::portName(portOrCollection))] = serializePortOrCollection(portOrCollection);
        }
        result.emplace(serialization_fields::kBlockInputPorts, std::move(inputPorts));

        property_map outputPorts;
        for (const auto& portOrCollection : block->dynamicOutputPorts()) {
            outputPorts[convert_string_domain(BlockModel::portName(portOrCollection))] = serializePortOrCollection(portOrCollection);
        }
        result.emplace(serialization_fields::kBlockOutputPorts, std::move(outputPorts));
    }

    return result;
}

property_map serializeBlock(const std::shared_ptr<BlockModel>& block, int flags, const BlockRegistry& registry) {
    property_map map;

    if (const gr::Graph* subgraph = block->graph()) {
        map = serializeBlockImpl(block, flags, registry);
        map.insert_or_assign(serialization_fields::kBlockId, "SUBGRAPH");

        {
            property_map subgraphMap;

            if (flags & BlockSerializationFlags::Children) {
                subgraphMap = detail::saveGraphToMap(*subgraph, registry, flags);
            }

            Tensor<Value> exportedPortsData;
            appendSerializedExportedPorts(exportedPortsData, *subgraph, block->exportedInputPorts(), "INPUT");
            appendSerializedExportedPorts(exportedPortsData, *subgraph, block->exportedOutputPorts(), "OUTPUT");

            subgraphMap.insert_or_assign(std::string_view{"exported_ports"}, std::move(exportedPortsData));
            map.insert_or_assign(std::string_view{"graph"}, std::move(subgraphMap));
        }

        if (const auto* schedulerModel = gr::scheduler::detail::asSchedulerModel(*block); schedulerModel != nullptr) {
            property_map           schedulerMap;
            const std::string_view typeName = block->typeName();
            schedulerMap.insert_or_assign(std::string_view{serialization_fields::kBlockId}, std::string{registry.snapshot().registeredName(typeName)});
            if (flags & BlockSerializationFlags::Settings) {
                serializeBlockSettings(schedulerMap, *block, flags);
            }
            map.insert_or_assign(std::string_view{"scheduler"}, std::move(schedulerMap));
        }

    } else {
        map = serializeBlockImpl(block, flags, registry);
    }

    return map;
}
} // namespace gr
