#ifndef GNURADIO_GRAPH_YAML_IMPORTER_H
#define GNURADIO_GRAPH_YAML_IMPORTER_H

#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/meta/indirect.hpp>

#include "Graph.hpp"

namespace gr {

// declarations only: the YAML parser, `std::regex` and the registry stay in `Graph_yaml_importer.cpp`, out of every unit that includes the scheduler
struct BlockRegistry;

namespace detail {
std::expected<void, gr::Error> loadGraphFromMap(gr::Graph& resultGraph, const gr::property_map& yaml, const BlockRegistry& registry, log::CallSite location = {});
/// the block of a `blocks:` entry holding a `graph:` and no `scheduler:`: a sub-graph with the settings and the exported ports of `grcBlock`, its inner blocks created by `registry`
std::expected<std::unique_ptr<BlockModel>, gr::Error> createSubGraph(const gr::property_map& grcBlock, const BlockRegistry& registry, log::CallSite location = {});
gr::property_map                                      saveGraphToMap(const gr::Graph& rootGraph, const BlockRegistry& registry, int serializationFlags);
std::expected<property_map, gr::Error>                parseYamlMap(std::string_view yaml, log::CallSite location = {});
} // namespace detail

/// a top-level `requires:` entry (`module:` or `bundle:` id, optional `version:` range, optional `uri:`) that no visible attached module meets is an `Error` naming it; nothing is attached, pinned or read: `uri:` is ignored here (see `module::attachRequired`)
std::expected<gr::meta::indirect<gr::Graph>, gr::Error> loadGrc(std::string_view yamlSrc, const BlockRegistry& registry = globalBlockRegistry(), log::CallSite location = {});
/// writes a `requires:` entry for every non-built-in module of a block: `module:` (`bundle:` for a YAML bundle), `version: >=<version> <next major>` and, when the attach named one, `uri:` of its source
std::string saveGrc(const gr::Graph& rootGraph, const BlockRegistry& registry = globalBlockRegistry());

enum class RequirementKind : std::uint8_t { module, bundle };

/// one entry of the top-level `requires:` list; formats as `requires[<position>] <kind> '<id>' "<range>"`
struct Requirement {
    std::size_t     position;
    RequirementKind kind;
    std::string     id;
    std::string     versionRange; // empty: any version
    std::string     uri;          // empty: none given
};

/// the `requires:` entries of a flow-graph file in file order, reading nothing else; a malformed entry is an `Error` naming its position and key;
/// the keys `sha256` and `index` are reserved: read as strings, logged as neither verified nor fetched by this build, otherwise ignored
[[nodiscard]] std::expected<std::vector<Requirement>, gr::Error> parseRequires(std::string_view grcYaml, log::CallSite location = {});

} // namespace gr

template<>
struct std::formatter<gr::Requirement> {
    constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }

    auto format(const gr::Requirement& requirement, std::format_context& ctx) const {
        const std::string range = requirement.versionRange.empty() ? std::string{} : std::format(" \"{}\"", requirement.versionRange);
        return std::format_to(ctx.out(), "requires[{}] {} '{}'{}", requirement.position, gr::meta::enumName(requirement.kind).value_or(""), requirement.id, range);
    }
};

#endif // include guard
