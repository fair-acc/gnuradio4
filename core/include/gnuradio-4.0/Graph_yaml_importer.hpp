#ifndef GNURADIO_GRAPH_YAML_IMPORTER_H
#define GNURADIO_GRAPH_YAML_IMPORTER_H

#include <expected>
#include <memory>
#include <string>
#include <string_view>

#include <gnuradio-4.0/meta/indirect.hpp>

#include "Graph.hpp"

namespace gr {

// declarations only: the YAML parser, `std::regex` and the registry stay in `Graph_yaml_importer.cpp`, out of every unit that includes the scheduler
struct BlockRegistry;

namespace detail {
std::expected<void, gr::Error> loadGraphFromMap(gr::Graph& resultGraph, const gr::property_map& yaml, const BlockRegistry& registry, log::CallSite location = {});
/// the block of a `blocks:` entry holding a `graph:` and no `scheduler:`: a sub-graph with the settings and the exported ports of `grcBlock`, its inner blocks created by `registry`
std::expected<std::unique_ptr<BlockModel>, gr::Error> createSubGraph(const gr::property_map& grcBlock, const BlockRegistry& registry, log::CallSite location = {});
gr::property_map                                      saveGraphToMap(const gr::Graph& rootGraph, const BlockRegistry& registry);
std::expected<property_map, gr::Error>                parseYamlMap(std::string_view yaml, log::CallSite location = {});
} // namespace detail

std::expected<gr::meta::indirect<gr::Graph>, gr::Error> loadGrc(std::string_view yamlSrc, const BlockRegistry& registry = globalBlockRegistry(), log::CallSite location = {});
std::string                                             saveGrc(const gr::Graph& rootGraph, const BlockRegistry& registry = globalBlockRegistry());

} // namespace gr

#endif // include guard
