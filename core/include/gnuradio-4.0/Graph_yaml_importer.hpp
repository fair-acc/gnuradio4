#ifndef GNURADIO_GRAPH_YAML_IMPORTER_H
#define GNURADIO_GRAPH_YAML_IMPORTER_H

#include <expected>
#include <string>
#include <string_view>

#include <gnuradio-4.0/meta/indirect.hpp>

#include "Graph.hpp"

namespace gr {

// declarations only: the YAML parser, `std::regex` and the plugin loader stay in `Graph_yaml_importer.cpp`, out of every unit that includes the scheduler
class PluginLoader;
PluginLoader& globalPluginLoader();

namespace detail {
std::expected<void, gr::Error>         loadGraphFromMap(PluginLoader& loader, gr::Graph& resultGraph, const gr::property_map& yaml, log::CallSite location = {});
gr::property_map                       saveGraphToMap(PluginLoader& loader, const gr::Graph& rootGraph);
std::expected<property_map, gr::Error> parseYamlMap(std::string_view yaml, log::CallSite location = {});
} // namespace detail

std::expected<gr::meta::indirect<gr::Graph>, gr::Error> loadGrc(PluginLoader& loader, std::string_view yamlSrc, log::CallSite location = {});
std::string                                             saveGrc(PluginLoader& loader, const gr::Graph& rootGraph);

} // namespace gr

#endif // include guard
