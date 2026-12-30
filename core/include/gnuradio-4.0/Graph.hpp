#ifndef GNURADIO_GRAPH_HPP
#define GNURADIO_GRAPH_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockModel.hpp>
#include <gnuradio-4.0/Buffer.hpp>
#include <gnuradio-4.0/CircularBuffer.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Sequence.hpp>
#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>
#include <gnuradio-4.0/meta/typelist.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

#include <algorithm>
#include <map>
#include <tuple>
#include <variant>

#if !__has_include(<source_location> )
#define HAVE_SOURCE_LOCATION 0
#else

#include <source_location>

#if defined __cpp_lib_source_location && __cpp_lib_source_location >= 201907L
#define HAVE_SOURCE_LOCATION 1
#else
#define HAVE_SOURCE_LOCATION 0
#endif
#endif

namespace gr {
template<typename T>
concept GraphLike = requires(T t, const T& tc) {
    { tc.blocks() } -> std::same_as<std::span<const std::shared_ptr<BlockModel>>>;
    { t.blocks() } -> std::same_as<std::span<std::shared_ptr<BlockModel>>>;
    { tc.edges() } -> std::same_as<std::span<const Edge>>;
    { t.edges() } -> std::same_as<std::span<Edge>>;
};

using namespace std::string_literals;

struct BlockRegistry;

namespace graph::property {
inline const char* const kInspectBlock   = "InspectBlock";
inline const char* const kBlockInspected = "BlockInspected";
inline const char* const kGraphInspect   = "GraphInspect";
inline const char* const kGraphInspected = "GraphInspected";

inline const char* const kRegistryBlockTypes     = "RegistryBlockTypes";
inline const char* const kRegistrySchedulerTypes = "RegistrySchedulerTypes";
inline const char* const kRegistryTypeFacts      = "RegistryTypeFacts";

inline const char* const kSubgraphExportPort   = "SubgraphExportPort";
inline const char* const kSubgraphExportedPort = "SubgraphExportedPort";
} // namespace graph::property

namespace detail {
struct PortNameIndexPair {
    std::string_view portName;
    std::size_t      portIndex = 0;
};

constexpr PortNameIndexPair parsePort(std::string_view portString) {
    std::size_t pos = portString.find("#");
    if (pos == std::string_view::npos) {
        return {portString, meta::invalid_index};
    }

    std::string_view name = portString.substr(0, pos);
    std::string_view tail = portString.substr(pos + 1);

    std::size_t num = 0UZ;

    for (char c : tail) {
        if (c >= '0' && c <= '9') {
            num = num * 10 + static_cast<std::size_t>(c - '0');
        } else {
            break;
        }
    }
    return {name, num};
}

template<fixed_string Name>
struct for_name {
    static constexpr std::size_t endPos = Name.find_char('#');
    static constexpr std::size_t size   = endPos < Name.size ? endPos : Name.size;

    template<typename TPort>
    static consteval bool matcherImpl() {
        return typename TPort::NameT{} == std::string_view(Name.data(), size);
    }

    template<typename TPort>
    struct matches : std::bool_constant<matcherImpl<TPort>()> {};
};

} // namespace detail

namespace graph {
inline static constexpr std::size_t  defaultMinBufferSize(bool isArithmeticLike) { return isArithmeticLike ? 65536UZ : 64UZ; }
inline static constexpr std::int32_t defaultWeight = 0;

inline std::string format(GraphLike auto const& graph) {
    std::string out;
    for (const auto& block : graph.blocks()) {
        gr::formatTo(out, "   -block: {} ({})\n", block->name(), block->uniqueName());
    }
    for (const auto& edge : graph.edges()) {
        gr::formatTo(out, "   -edge: {}\n", edge);
    }
    return out;
}

std::expected<std::shared_ptr<BlockModel>, Error> findBlock(GraphLike auto const& graph, BlockLike auto const& what, log::CallSite location = {}) noexcept {
    if (auto it = std::ranges::find_if(graph.blocks(), [&](const auto& block) { return block->uniqueName() == what.unique_name; }); it != graph.blocks().end()) {
        return *it;
    }
    return std::unexpected(Error(gr::format("Block '{}' ({}) not in this graph:\n{}", what.name, what.unique_name, format(graph)), location));
}

std::expected<std::shared_ptr<BlockModel>, Error> findBlock(const GraphLike auto& graph, const std::shared_ptr<BlockModel>& what, log::CallSite location = {}) noexcept {
    if (auto it = std::ranges::find_if(graph.blocks(), [&](const auto& block) { return block.get() == std::addressof(*what); }); it != graph.blocks().end()) {
        return *it;
    }
    return std::unexpected(Error(gr::format("Block '{}' ({}) not in this graph:\n{}", what->name(), what->uniqueName(), format(graph)), location));
}

std::expected<std::shared_ptr<BlockModel>, Error> findBlock(const GraphLike auto& graph, std::string_view uniqueBlockName, log::CallSite location = {}) noexcept {
    for (const auto& block : graph.blocks()) {
        if (block->uniqueName() == uniqueBlockName) {
            return block;
        }
    }
    return std::unexpected(Error(gr::format("Block '{}' not found in:\n{}", uniqueBlockName, format(graph)), location));
}

template<std::convertible_to<std::string_view> SVConvertible>
std::expected<std::vector<std::shared_ptr<BlockModel>>, Error> findBlocks(const GraphLike auto& graph, const std::vector<SVConvertible>& blockUniqueNames, log::CallSite location = {}) noexcept {
    std::vector<std::shared_ptr<BlockModel>> output;
    output.reserve(blockUniqueNames.size());
    for (const auto& uniqueName : blockUniqueNames) {
        std::expected<std::shared_ptr<BlockModel>, Error> block = graph::findBlock(graph, uniqueName, location);
        if (!block.has_value()) {
            return std::unexpected(block.error());
        }
        output.emplace_back(std::move(*block));
    }
    return output;
}

std::expected<gr::Edge, Error> findEdge(const GraphLike auto& graph, std::string_view edgeName, log::CallSite location = {}) noexcept {
    for (const auto& edge : graph.edges()) {
        if (edge.name() == edgeName) {
            return edge;
        }
    }
    return std::unexpected(Error(gr::format("Edge '{}' not found in:\n{}", edgeName, format(graph)), location));
}

std::expected<std::size_t, Error> blockIndex(const GraphLike auto& graph, std::string_view uniqueBlockName, log::CallSite location = {}) noexcept {
    std::size_t index = 0UZ;
    for (const auto& block : graph.blocks()) {
        if (block->uniqueName() == uniqueBlockName) {
            return index;
        }
        index++;
    }
    return std::unexpected(Error(gr::format("Block {} not found in:\n{}", uniqueBlockName, format(graph)), location));
}

std::expected<std::size_t, Error> blockIndex(const GraphLike auto& graph, const std::shared_ptr<BlockModel>& what, log::CallSite location = {}) noexcept { return blockIndex(graph, what->uniqueName(), location); }

// forward declaration
template<block::Category traverseCategory, typename Fn>
void forEachEdge(const GraphLike auto& root, Fn&& function, Edge::EdgeState filterCallable = Edge::EdgeState::Unknown);

struct MandatoryPort {
    std::string       name; // `in`, or `out#1` for the second port of the collection `out`
    gr::PortDirection direction;
    bool              connected;
};

inline std::vector<MandatoryPort> mandatoryStreamPorts(BlockModel& block) {
    std::vector<MandatoryPort> mandatory;
    const auto                 collectIfMandatory = [&mandatory](gr::DynamicPort& port, std::string portName) {
        const gr::port::BitMask mask = port.portMaskInfo();
        if (gr::port::decodePortType(mask) == gr::PortType::STREAM && !port.isOptional() && port.typeName() != gr::meta::type_name<gr::property_map_view>()) {
            mandatory.push_back({.name = std::move(portName), .direction = gr::port::decodeDirection(mask), .connected = port.isConnected()});
        }
    };
    block.initDynamicPorts();
    for (BlockModel::DynamicPorts* ports : {&block.dynamicInputPorts(), &block.dynamicOutputPorts()}) {
        for (auto& portOrCollection : *ports) {
            std::visit(
                [&collectIfMandatory]<typename TEntry>(TEntry& entry) {
                    if constexpr (std::is_same_v<TEntry, gr::DynamicPort>) {
                        collectIfMandatory(entry, std::string(entry.metaInfo.name.value));
                    } else {
                        for (std::size_t portIndex = 0UZ; portIndex < entry.ports.size(); portIndex++) {
                            collectIfMandatory(entry.ports[portIndex], std::format("{}#{}", entry.name, portIndex));
                        }
                    }
                },
                portOrCollection);
        }
    }
    return mandatory;
}

} // namespace graph

struct ExportedPortName {
    std::string   blockUniqueName;
    PortDirection direction;
    std::string   internalName;
    std::string   exportedName;
};

template<typename TSelf, typename TSubGraph = TSelf>
class GraphWrapper : public BlockWrapper<TSelf> {
protected:
    static std::optional<Message> subgraphExportHandler(void* context, Message message) {
        auto*                                 wrapper             = static_cast<GraphWrapper*>(context);
        const ValueMapView                    data                = message::data(message).value_or(ValueMapView{});
        const std::optional<std::string_view> uniqueBlockName     = data.get_if(message::key::kUniqueName);
        const std::optional<std::string_view> portDirectionString = data.get_if(message::key::kPortDirection);
        const std::optional<std::string_view> portName            = data.get_if(message::key::kPortName);
        const bool*                           exportFlag          = data.get_if(message::key::kExportFlag);
        if (!uniqueBlockName.has_value() || !portDirectionString.has_value() || !portName.has_value() || exportFlag == nullptr) {
            return toErrorReply(message, gr::format("Invalid definition for the kSubgraphExportPort message {}", message));
        }

        const auto portDirection = *portDirectionString == "input" ? PortDirection::INPUT : PortDirection::OUTPUT;

        std::string_view exportedName;
        if (*exportFlag) {
            const std::optional<std::string_view> exportedNameText = data.get_if(message::key::kExportedName);
            if (!exportedNameText.has_value()) {
                return toErrorReply(message, gr::format("Invalid definition for exportName in the kSubgraphExportPort message {}", message));
            }
            exportedName = *exportedNameText;
        }
        const std::expected<void, Error> exported = wrapper->exportPort(*exportFlag, *uniqueBlockName, portDirection, *portName, exportedName);
        message.insert_or_assign(std::string_view(message::key::kEndpoint), std::string_view(graph::property::kSubgraphExportedPort)); // after the last read of `data`, which views `message`
        return exported.has_value() ? std::move(message) : toErrorReply(message, exported.error());
    }

    static void rebindExportedPorts(BlockModel* base) { // an exported port refers into its inner block's port list, which may have moved or shrunk since
        auto* wrapper = static_cast<GraphWrapper*>(base);
        std::erase_if(wrapper->wrappedGraph()._exportedPorts, [wrapper](const ExportedPortName& exported) {
            auto&                                                   portCollection = exported.direction == PortDirection::INPUT ? wrapper->_dynamicInputPorts : wrapper->_dynamicOutputPorts;
            const auto                                              entry          = std::ranges::find_if(portCollection, [&exported](const auto& portOrCollection) {
                const auto* port = std::get_if<DynamicPort>(&portOrCollection);
                return port != nullptr && port->metaInfo.name == exported.exportedName;
            });
            const std::expected<std::shared_ptr<BlockModel>, Error> innerBlock     = graph::findBlock(wrapper->wrappedGraph(), exported.blockUniqueName);
            if (entry == portCollection.end() || !innerBlock.has_value()) {
                return false;
            }
            const std::expected<DynamicPort*, Error> inner = exported.direction == PortDirection::INPUT ? (*innerBlock)->dynamicInputPort(exported.internalName) : (*innerBlock)->dynamicOutputPort(exported.internalName);
            if (!inner.has_value()) {
                gr::log::warning("{} no longer exports '{}': {}", wrapper->uniqueName(), exported.exportedName, inner.error().message);
                portCollection.erase(entry);
                return true;
            }
            if (DynamicPort& exportedPort = std::get<DynamicPort>(*entry); exportedPort != *inner.value()) {
                exportedPort               = inner.value()->weakRef();
                exportedPort.metaInfo.name = exported.exportedName;
            }
            return false;
        });
    }

    void initExportPorts() {
        this->_dynamicPortsLoader.fn       = &GraphWrapper::rebindExportedPorts; // the exported ports are this wrapper's port table
        this->_dynamicPortsLoader.instance = this;

        // Register the handler for subgraph export port messages on the inner block
        // (works for both Graph and Scheduler wrapped types via BlockBase fields)
        this->_block._subgraphExportHandler                                  = &GraphWrapper::subgraphExportHandler;
        this->_block._subgraphExportContext                                  = this;
        this->_block.propertyCallbacks[graph::property::kSubgraphExportPort] = &BlockBase::propertyCallbackSubgraphExport;
    }

public:
    GraphWrapper(gr::property_map params = gr::property_map{}) : BlockWrapper<TSelf>(std::move(params)) { initExportPorts(); }

    GraphWrapper(TSubGraph&& original) : BlockWrapper<TSelf>(std::move(original)) { initExportPorts(); }

    ~GraphWrapper() override { // an exported port is an accessor of the inner block's module, which closes with the inner block
        this->_dynamicInputPorts.clear();
        this->_dynamicOutputPorts.clear();
    }

    [[nodiscard]] std::expected<void, Error> exportPort(bool exportFlag, std::string_view uniqueBlockName, PortDirection portDirection, std::string_view portName, std::string_view exportedName, log::CallSite location = {}) noexcept override {
        auto&      exportedPorts = wrappedGraph()._exportedPorts;
        const auto infoIt        = std::ranges::find_if(exportedPorts, [&](const ExportedPortName& exported) { return exported.blockUniqueName == uniqueBlockName && exported.direction == portDirection && exported.internalName == portName; });
        if ((infoIt != exportedPorts.end()) == exportFlag) {
            return std::unexpected(Error(gr::format("Port {} in block {} export status already as desired {}", portName, uniqueBlockName, exportFlag)));
        }

        auto port = findPortInBlock(uniqueBlockName, portDirection, portName, location);
        if (!port.has_value()) {
            return std::unexpected(port.error());
        }

        auto& portCollection = portDirection == PortDirection::INPUT ? this->_dynamicInputPorts : this->_dynamicOutputPorts;
        if (exportFlag) {
            exportedPorts.push_back(ExportedPortName{std::string(uniqueBlockName), portDirection, std::string(portName), std::string(exportedName)});
            auto& createdDynamicPort                                    = portCollection.emplace_back(gr::DynamicPort(port.value()->weakRef()));
            std::get<gr::DynamicPort>(createdDynamicPort).metaInfo.name = exportedName;
        } else {
            const DynamicPort* innerPort     = port.value();
            const auto         usesInnerPort = [&](const Edge& edge) { return edge.state() == Edge::EdgeState::Connected && (portDirection == PortDirection::INPUT ? edge.destinationPort() : edge.sourcePort()) == innerPort; };
            const std::size_t  nInnerEdges   = static_cast<std::size_t>(std::ranges::count_if(wrappedGraph().edges(), usesInnerPort));
            const std::size_t  nConnections  = portDirection == PortDirection::INPUT ? innerPort->nWriters() : innerPort->nReaders();
            if (nConnections > nInnerEdges) {
                return std::unexpected(Error(gr::format("Port {} of block {} stays exported as {}: an edge outside {} is connected to it; remove that edge first", portName, uniqueBlockName, infoIt->exportedName, this->uniqueName()), location));
            }
            auto exportedPortName = infoIt->exportedName;
            exportedPorts.erase(infoIt);
            auto portIt = std::ranges::find_if(portCollection, [&exportedPortName](const auto& portOrCollection) { return BlockModel::portName(portOrCollection) == exportedPortName; });
            if (portIt != portCollection.end()) {
                portCollection.erase(portIt);
            } else {
                return std::unexpected(Error("Port was not exported, while it is registered as such"));
            }
        }

        return {};
    }

    [[nodiscard]] std::span<const std::shared_ptr<BlockModel>> blocks() const noexcept override { return this->blockRef().blocks(); }
    [[nodiscard]] std::span<std::shared_ptr<BlockModel>>       blocks() noexcept override { return this->blockRef().blocks(); }
    /// a group runs no kernel itself -- its MEMBERS do, each answering for its own residency -- so the wrapper
    /// must not report the enclosing graph type's answer, which would put every group-to-group edge on the host
    [[nodiscard]] bool                  offersDevicePath() const noexcept override { return true; }
    [[nodiscard]] std::span<const Edge> edges() const noexcept override { return this->blockRef().edges(); }
    [[nodiscard]] std::span<Edge>       edges() noexcept override { return this->blockRef().edges(); }

    [[nodiscard]] gr::Graph* graph() noexcept final { return std::addressof(wrappedGraph()); }

    [[nodiscard]] gr::property_map exportedPortsFor(PortDirection direction) {
        gr::property_map result;
        for (const ExportedPortName& exported : wrappedGraph()._exportedPorts) {
            if (exported.direction != direction) {
                continue;
            }
            const auto       blockKey                               = convert_string_domain(exported.blockUniqueName);
            gr::property_map portNames                              = result.value_or<gr::property_map>(blockKey, gr::property_map{});
            portNames[convert_string_domain(exported.internalName)] = gr::property_map{{"exportedName", exported.exportedName}};
            result[blockKey]                                        = std::move(portNames);
        }
        return result;
    }
    [[nodiscard]] gr::property_map exportedInputPorts() noexcept final { return exportedPortsFor(PortDirection::INPUT); }
    [[nodiscard]] gr::property_map exportedOutputPorts() noexcept final { return exportedPortsFor(PortDirection::OUTPUT); }

private:
    [[nodiscard]] auto& wrappedGraph() noexcept {
        if constexpr (requires { this->blockRef().graph(); }) {
            return this->blockRef().graph();
        } else {
            return this->blockRef();
        }
    }

    std::expected<DynamicPort*, Error> findPortInBlock(std::string_view uniqueBlockName, PortDirection portDirection, std::string_view portName, log::CallSite location = {}) {
        std::expected<std::shared_ptr<BlockModel>, Error> block = graph::findBlock(wrappedGraph(), uniqueBlockName, location);
        if (!block.has_value()) {
            return std::unexpected(Error(block.error().message, location));
        }

        return portDirection == PortDirection::INPUT ? block.value()->dynamicInputPort(portName) : block.value()->dynamicOutputPort(portName);
    }
};

/**
 * A ring is freed by code of the module whose port created it,
 * so before a graph drops a block, and before it is destroyed, every port sharing a ring with that block leaves it.
 */
struct Graph : Block<Graph> {
    // PMR-backed against mechanics — vector growth lands on the configured arena, not global new.
    std::pmr::vector<Edge>                        _edges{std::pmr::polymorphic_allocator<Edge>{this->_resources.mechanicsResource()}};
    std::pmr::vector<std::shared_ptr<BlockModel>> _blocks{std::pmr::polymorphic_allocator<std::shared_ptr<BlockModel>>{this->_resources.mechanicsResource()}};

    bool _ownSettingsApplied = false;
    bool _ownsEdges          = true; // false: a view of another graph's blocks and edges, which leaves their wiring alone

    // the ports of this graph's blocks that the wrapper of this graph exports, in export order
    std::vector<ExportedPortName> _exportedPorts;

    // _subgraphExportHandler and _subgraphExportContext are on BlockBase

public:
    Annotated<bool, "auto_size_edges_to_chunks", Doc<"raise every edge to the chunk sizes the blocks it joins declare, instead of refusing a chunk that cannot fit">> auto_size_edges_to_chunks = false;

    // one chunk of ring lets no stage begin before the one ahead of it ends; measured, that costs a device chain a factor of five
    static constexpr std::size_t kChunksPerEdge = 2UZ;

    GR_MAKE_REFLECTABLE(Graph, auto_size_edges_to_chunks);

    constexpr static block::Category blockCategory = block::Category::TransparentBlockGroup;

    Graph(ResourceProfile resources, property_map settings = property_map{}) : Graph(ResourceProfileScope{resources}, std::move(settings)) {}

private:
    // scope temporary stays alive across the delegated construction, so _edges/_blocks read `resources` from currentTls() at member-init
    Graph(ResourceProfileScope&&, property_map settings) : Graph(std::move(settings)) {}

public:
    Graph(property_map settings = property_map{});

    Graph(Graph&& other) noexcept
        : gr::Block<gr::Graph>(std::move(other)),                             //
          _edges(std::move(other._edges)), _blocks(std::move(other._blocks)), //
          _ownsEdges(other._ownsEdges),                                       //
          _exportedPorts(std::move(other._exportedPorts)),                    //
          auto_size_edges_to_chunks(std::move(other.auto_size_edges_to_chunks)) {
        Block<Graph>::progress = other.Block<Graph>::progress; // the counter its blocks were given; copied, as a moved-from graph may still change state
    }

    Graph(Graph&)                   = delete; // there can be only one owner of Graph
    Graph& operator=(Graph&)        = delete; // there can be only one owner of Graph
    Graph& operator=(Graph&& other) = delete;
    ~Graph() { releaseRings(); }

    [[nodiscard]] std::span<const std::shared_ptr<BlockModel>> blocks() const noexcept { return _blocks; }
    [[nodiscard]] std::span<std::shared_ptr<BlockModel>>       blocks() noexcept { return _blocks; }
    [[nodiscard]] std::span<const Edge>                        edges() const noexcept { return _edges; }
    [[nodiscard]] std::span<Edge>                              edges() noexcept { return _edges; }

    void clear() {
        releaseRings();
        _blocks.clear();
        _edges.clear();
    }

    /**
     * @return atomic sequence counter that indicates if any block could process some data or messages
     */
    [[nodiscard]] const Sequence&           progress() const noexcept { return *Block<Graph>::progress; }
    [[nodiscard]] std::shared_ptr<Sequence> progressHandle() const noexcept { return Block<Graph>::progress; }

    void shareProgress(const std::shared_ptr<Sequence>& schedulerProgress) noexcept {
        for (const std::shared_ptr<BlockModel>& block : _blocks) {
            block->shareProgress(schedulerProgress);
        }
        if (Block<Graph>::progress != schedulerProgress) {
            Block<Graph>::progress = schedulerProgress;
        }
    }

    std::shared_ptr<BlockModel> const& addBlock(std::shared_ptr<BlockModel> block, bool initBlock = true) {
        const std::shared_ptr<BlockModel>& newBlock = _blocks.emplace_back(block);
        if (initBlock) {
            newBlock->init(Block<Graph>::progress, this->compute_domain);
        }
        return newBlock;
    }

    template<BlockLike TBlock>
    requires std::is_constructible_v<TBlock, property_map>
    TBlock& emplaceBlock(gr::property_map initialSettings = gr::property_map()) {
        return emplaceBlockImpl<TBlock>(this->_resources, false, std::move(initialSettings)); // graph-wide resources; no block-level override
    }

    // a block-level resource outranks per-edge and graph settings (precedence: device > block > edge > graph)
    template<BlockLike TBlock>
    requires std::is_constructible_v<TBlock, property_map>
    TBlock& emplaceBlock(ResourceProfile resources, gr::property_map initialSettings) {
        return emplaceBlockImpl<TBlock>(std::move(resources), true, std::move(initialSettings));
    }

private:
    template<BlockLike TBlock>
    requires std::is_constructible_v<TBlock, property_map>
    TBlock& emplaceBlockImpl(ResourceProfile resources, bool markExplicit, gr::property_map initialSettings) {
        static_assert(std::is_same_v<TBlock, std::remove_reference_t<TBlock>>);
        ResourceProfileScope                                  scope(resources);
        std::pmr::polymorphic_allocator<BlockWrapper<TBlock>> alloc(resources.mechanicsResource());
        auto                                                  wrapper     = std::allocate_shared<BlockWrapper<TBlock>>(alloc, std::move(initialSettings));
        const std::shared_ptr<BlockModel>&                    newBlock    = _blocks.emplace_back(std::move(wrapper));
        TBlock*                                               rawBlockRef = static_cast<TBlock*>(newBlock->raw());
        rawBlockRef->init(Block<Graph>::progress, this->compute_domain); // read once, here: a domain set on the graph afterwards does not reach a block already emplaced
        if (markExplicit) {
            rawBlockRef->_explicitResources = resources;
        }
        return *rawBlockRef;
    }

public:
    std::expected<std::shared_ptr<BlockModel>, Error> emplaceBlock(std::string_view type, const property_map& initialSettings, const BlockRegistry& registry = globalBlockRegistry());

    bool containsEdge(const Edge& edge) const {
        return std::ranges::any_of(_edges, [&](const Edge& e) { return e == edge; });
    }

    template<typename T>
    requires std::same_as<std::remove_cvref_t<T>, Edge>
    [[nodiscard]] std::expected<std::reference_wrapper<Edge>, Error> addEdge(T&& edge, log::CallSite location = {}) {
        if (containsEdge(edge)) {
            return std::unexpected(Error(gr::format("Edge already exists in graph:\n{}", edge), location));
        }
        return std::ref(_edges.emplace_back(std::forward<T>(edge)));
    }

    [[maybe_unused]] bool removeEdge(const Edge& edge) {
        return std::erase_if(_edges, [&edge](const Edge& e) { return e == edge; });
    }

    std::expected<std::shared_ptr<BlockModel>, Error> removeBlockByName(std::string_view uniqueName) {
        auto it = std::ranges::find_if(_blocks, [&uniqueName](const auto& block) { return block->uniqueName() == uniqueName; });

        if (it == _blocks.end()) {
            return std::unexpected(Error(gr::format("Block {} was not found in {}", uniqueName, this->unique_name)));
        }
        if (auto unexported = expectNoExportedPort(uniqueName); !unexported.has_value()) {
            return std::unexpected(unexported.error());
        }

        eraseEdgesOf(*it);

        std::shared_ptr<BlockModel> removedBlock = *it;
        _blocks.erase(it);

        return removedBlock;
    }

    [[nodiscard]] std::expected<std::pair<std::shared_ptr<BlockModel>, std::shared_ptr<BlockModel>>, Error> replaceBlock(std::string_view uniqueName, std::string_view type, const property_map& properties, const BlockRegistry& registry = globalBlockRegistry());

    /// an empty schedulerTypename groups into a plain, unmanaged gr::Graph sub-graph; a scheduler name into a sub-graph that scheduler manages, created with `parameters`
    [[nodiscard]] std::expected<std::shared_ptr<BlockModel>, Error> groupBlocks(std::span<const std::shared_ptr<BlockModel>> targetBlocks, std::string_view schedulerTypename, const BlockRegistry& registry = globalBlockRegistry(), const property_map& parameters = {}, log::CallSite location = {});

    /// Take blocks in a subgraph and move them into this graph, and delete the subgraph block. Does not touch blocks or ports at all, it only modifies the contents
    /// of _blocks and _edges of this graph and the subgraph. Some edges are left in a WaitingToBeConnected state.
    [[nodiscard]] std::expected<void, Error> ungroupBlocks(std::shared_ptr<BlockModel> subgraphBlock, log::CallSite location = {});

    [[nodiscard]] std::expected<void, Error> emplaceEdge(std::string_view sourceBlock, std::string sourcePort, std::string_view destinationBlock, //
        std::string destinationPort, [[maybe_unused]] const std::size_t minBufferSize, [[maybe_unused]] const std::int32_t weight, std::string_view edgeName) {
        auto sourceBlockIt = std::ranges::find_if(_blocks, [&sourceBlock](const auto& block) { return block->uniqueName() == sourceBlock; });
        if (sourceBlockIt == _blocks.end()) {
            return std::unexpected(Error(gr::format("Block {} was not found in {}", sourceBlock, this->unique_name)));
        }

        auto destinationBlockIt = std::ranges::find_if(_blocks, [&destinationBlock](const auto& block) { return block->uniqueName() == destinationBlock; });
        if (destinationBlockIt == _blocks.end()) {
            return std::unexpected(Error(gr::format("Block {} was not found in {}", destinationBlock, this->unique_name)));
        }

        const PortListGrowthOrError sourceGrowth      = growPortListFor(*sourceBlockIt, PortDirection::OUTPUT, PortDefinition(sourcePort)); // both ends before either port is resolved: a self-loop shares one block's port table
        const PortListGrowthOrError destinationGrowth = growPortListFor(*destinationBlockIt, PortDirection::INPUT, PortDefinition(destinationPort));
        bool                        connected         = false;
        const gr::on_scope_exit     undoGrowthUnlessConnected{[&] {
            if (!connected) {
                undoPortListGrowth(destinationGrowth);
                undoPortListGrowth(sourceGrowth);
            }
        }};
        if (!sourceGrowth || !destinationGrowth) {
            return std::unexpected(!sourceGrowth ? sourceGrowth.error() : destinationGrowth.error());
        }

        auto srcPortResult = (*sourceBlockIt)->dynamicOutputPort(std::string_view(sourcePort));
        if (!srcPortResult) {
            return std::unexpected(srcPortResult.error());
        }
        auto dstPortResult = (*destinationBlockIt)->dynamicInputPort(std::string_view(destinationPort));
        if (!dstPortResult) {
            return std::unexpected(dstPortResult.error());
        }
        auto& sourcePortRef      = *srcPortResult.value();
        auto& destinationPortRef = *dstPortResult.value();

        if (sourcePortRef.typeName() != destinationPortRef.typeName()) {
            return std::unexpected(Error(gr::format("{}.{} can not be connected to {}.{} -- different types", sourceBlock, sourcePort, destinationBlock, destinationPort)));
        }

        const bool        isArithmeticLike       = sourcePortRef.isArithmeticLikeValueType();
        const std::size_t sanitizedMinBufferSize = minBufferSize == undefined_size ? graph::defaultMinBufferSize(isArithmeticLike) : minBufferSize;
        Edge&             edge                   = _edges.emplace_back(*sourceBlockIt, sourcePort, *destinationBlockIt, destinationPort, sanitizedMinBufferSize, weight, std::string(edgeName));
        if (applyEdgeConnection(edge) != Edge::EdgeState::Connected) {
            // wiring may already have displaced a source or merged two buses, so the edge stays listed with why it failed
            gr::log::warning("emplaceEdge({}.{} -> {}.{}): {}", sourceBlock, sourcePort, destinationBlock, destinationPort, gr::meta::enumName(edge.state()).value_or(std::string_view{"unknown"}));
            return std::unexpected(Error(gr::format("{}.{} can not be connected to {}.{}: {}", sourceBlock, sourcePort, destinationBlock, destinationPort, gr::meta::enumName(edge.state()).value_or(std::string_view{"unknown"}))));
        }
        connected = true;
        supersedeEdgesSharingDestination(edge);
        std::erase_if(_edges, [](const Edge& candidate) { return candidate._state == Edge::EdgeState::Overridden; });
        for (const PortListGrowthOrError& growth : {sourceGrowth, destinationGrowth}) { // a grown list, or a partner the block sized with it, holds outputs no edge reaches
            if (growth->has_value()) {
                materialiseUnconnectedOutputs((*growth)->block);
            }
        }
        return {};
    }

    std::expected<void, Error> removeEdgesBySourcePort(std::string_view sourceBlock, std::string_view sourcePort) {
        auto sourceBlockIt = std::ranges::find_if(_blocks, [&sourceBlock](const auto& block) { return block->uniqueName() == sourceBlock; });
        if (sourceBlockIt == _blocks.end()) {
            return std::unexpected(Error(gr::format("Block {} was not found in {}", sourceBlock, this->unique_name)));
        }

        auto srcPortResult = (*sourceBlockIt)->dynamicOutputPort(sourcePort);
        if (!srcPortResult) {
            return std::unexpected(srcPortResult.error());
        }
        const DynamicPort* sourcePortRef = srcPortResult.value();
        eraseEdgesWhere([&](const Edge& edge) { return edge.sourceBlock() == *sourceBlockIt && edge.sourcePort() == sourcePortRef; });
        return {};
    }

    std::expected<void, Error> removeEdgesByDestinationPort(std::string_view destinationBlock, std::string_view destinationPort) {
        auto destinationBlockIt = std::ranges::find_if(_blocks, [&destinationBlock](const auto& block) { return block->uniqueName() == destinationBlock; });
        if (destinationBlockIt == _blocks.end()) {
            return std::unexpected(Error(std::format("Block {} was not found in {}", destinationBlock, this->unique_name)));
        }

        auto dstPortResult = (*destinationBlockIt)->dynamicInputPort(destinationPort);
        if (!dstPortResult.has_value()) {
            return std::unexpected(dstPortResult.error());
        }
        const DynamicPort* destinationPortRef = dstPortResult.value();
        eraseEdgesWhere([&](const Edge& edge) { return edge.destinationBlock() == *destinationBlockIt && edge.destinationPort() == destinationPortRef; });
        return {};
    }

    /// Removes a specific edge given both its source and destination ports. In the event that the input (destination) port is a multi-consumer,
    /// that port is cleared and then sibling edges have to be reconnected, potentially causing some dropped samples
    std::expected<void, Error> removeEdgeBySourceAndDestinationPorts(std::string_view sourceBlock, std::string_view sourcePort, std::string_view destinationBlock, std::string_view destinationPort) {
        auto sourceBlockIt = std::ranges::find_if(_blocks, [&sourceBlock](const auto& block) { return block->uniqueName() == sourceBlock; });
        if (sourceBlockIt == _blocks.end()) {
            return std::unexpected(Error(std::format("Block {} was not found in {}", sourceBlock, this->unique_name)));
        }
        auto destinationBlockIt = std::ranges::find_if(_blocks, [&destinationBlock](const auto& block) { return block->uniqueName() == destinationBlock; });
        if (destinationBlockIt == _blocks.end()) {
            return std::unexpected(Error(std::format("Block {} was not found in {}", destinationBlock, this->unique_name)));
        }

        auto srcPortResult = (*sourceBlockIt)->dynamicOutputPort(sourcePort);
        if (!srcPortResult.has_value()) {
            return std::unexpected(srcPortResult.error());
        }
        auto dstPortResult = (*destinationBlockIt)->dynamicInputPort(destinationPort);
        if (!dstPortResult.has_value()) {
            return std::unexpected(dstPortResult.error());
        }
        DynamicPort& sourcePortRef      = *srcPortResult.value();
        DynamicPort& destinationPortRef = *dstPortResult.value();

        auto edgeIt = std::ranges::find_if(_edges, [&sourcePortRef, &destinationPortRef](const Edge& edge) { //
            return edge.state() == Edge::EdgeState::Connected && edge.sourcePort() == std::addressof(sourcePortRef) && edge.destinationPort() == std::addressof(destinationPortRef);
        });
        if (edgeIt == _edges.end()) {
            return std::unexpected(Error(std::format("No connected edge from {}.{} to {}.{} in {}", sourceBlock, sourcePort, destinationBlock, destinationPort, this->unique_name)));
        }

        return eraseConnectedEdge(edgeIt);
    }

    [[nodiscard]] std::expected<void, Error> connect(std::shared_ptr<BlockModel> sourceBlock, PortDefinition sourcePort, //
        std::shared_ptr<BlockModel> destinationBlock, PortDefinition destinationPort,                                    //
        EdgeParameters                 parameters = {},                                                                  //
        [[maybe_unused]] log::CallSite location   = {}) {

        auto       srcPortResult    = sourceBlock->dynamicOutputPort(sourcePort);
        const bool isArithmeticLike = srcPortResult ? srcPortResult.value()->isArithmeticLikeValueType() : true;
        parameters.minBufferSize    = parameters.minBufferSize == undefined_size ? graph::defaultMinBufferSize(isArithmeticLike) : parameters.minBufferSize;

        _edges.emplace_back(sourceBlock, std::move(sourcePort), //
            destinationBlock, std::move(destinationPort),       //
            std::move(parameters));

        return {};
    }

    template<gr::BlockLike SourceBlock, gr::BlockLike DestinationBlock>
    [[nodiscard]] std::expected<void, Error> connect(SourceBlock& sourceBlock, PortDefinition sourcePort, //
        DestinationBlock& destinationBlock, PortDefinition destinationPort,                               //
        EdgeParameters parameters = {},                                                                   //
        log::CallSite  location   = {}) {

        std::expected<std::shared_ptr<BlockModel>, Error> sourceBlockModel      = graph::findBlock(*this, sourceBlock, location);
        std::expected<std::shared_ptr<BlockModel>, Error> destinationBlockModel = graph::findBlock(*this, destinationBlock, location);

        if (!sourceBlockModel.has_value() || !destinationBlockModel.has_value()) {
            return std::unexpected(Error(gr::format("Source {} and/or destination {} do not belong to this graph", sourceBlock.name, destinationBlock.name), location));
        }

        return connect(*sourceBlockModel, std::move(sourcePort), *destinationBlockModel, std::move(destinationPort), std::move(parameters), location);
    }

    template<fixed_string SourcePort, fixed_string DestinationPort, gr::BlockLike SourceBlock, gr::BlockLike DestinationBlock>
    [[nodiscard]] std::expected<void, Error> connect(SourceBlock& sourceBlock,      //
        DestinationBlock&                                         destinationBlock, //
        EdgeParameters                                            parameters = {},  //
        log::CallSite                                             location   = {}) {

        std::expected<std::shared_ptr<BlockModel>, Error> sourceBlockModel      = graph::findBlock(*this, sourceBlock, location);
        std::expected<std::shared_ptr<BlockModel>, Error> destinationBlockModel = graph::findBlock(*this, destinationBlock, location);

        if (!sourceBlockModel.has_value() || !destinationBlockModel.has_value()) {
            return std::unexpected(Error(gr::format("Source {} and/or destination {} do not belong to this graph", sourceBlock.name, destinationBlock.name), location));
        }

        using SourcePortDescriptor      = typename traits::block::all_output_ports<SourceBlock>::template find_or_default<detail::for_name<SourcePort>::template matches, void>;
        using DestinationPortDescriptor = typename traits::block::all_input_ports<DestinationBlock>::template find_or_default<detail::for_name<DestinationPort>::template matches, void>;

        static_assert(!std::is_same_v<void, SourcePortDescriptor>);
        static_assert(!std::is_same_v<void, DestinationPortDescriptor>);
        static_assert(std::is_same_v<typename SourcePortDescriptor::inner_value_type, typename DestinationPortDescriptor::inner_value_type>);

        struct Result {
            PortDefinition definition;
            bool           isArithmeticLike;
        };

        auto getPortDefinition = [&](const auto& ports, std::string_view portString) -> std::expected<Result, Error> {
            auto info = detail::parsePort(portString);

            std::size_t                  currentIndex = 0UZ;
            std::expected<Result, Error> result       = std::unexpected(Error("Not found"));

            gr::meta::tuple_for_each(
                [&currentIndex, &result, &info]<typename PortOrCollection>(const PortOrCollection& portOrCollection) {
                    if constexpr (traits::port::is_port_v<PortOrCollection>) {
                        if (portOrCollection.metaInfo.name == info.portName) {
                            if (info.portIndex != meta::invalid_index) {
                                result = std::unexpected(Error("This is a port, not a collection of ports"));

                            } else {
                                result = Result{
                                    PortDefinition(currentIndex, meta::invalid_index), //
                                    portOrCollection.kIsArithmeticLikeValueType,       //
                                };
                            }
                        }
                    } else if constexpr (traits::block::detail::array_traits<PortOrCollection>::is_array) {
                        constexpr std::size_t arraySize = traits::block::detail::array_traits<PortOrCollection>::size;
                        if constexpr (arraySize > 0) {
                            assert(!portOrCollection[0].metaInfo.name.value.empty());
                            if (portOrCollection[0].metaInfo.name == info.portName) {
                                if (info.portIndex < arraySize) {
                                    result = Result{
                                        PortDefinition(currentIndex, info.portIndex),   //
                                        portOrCollection[0].kIsArithmeticLikeValueType, //
                                    };
                                } else {
                                    result = std::unexpected(Error("Index out of range"));
                                }
                            }
                        }

                    } else if constexpr (meta::is_instantiation_of<PortOrCollection, std::vector>) {
                        meta::print_types<meta::message_type<"Vector size is not known at compile-time, you need to use the dynamic connect function variant">, PortOrCollection>{};

                    } else {
                        meta::print_types<meta::message_type<"This is not a port or a collection of ports">, PortOrCollection>{};
                    }
                    currentIndex++;
                },
                ports);

            return result;
        };

        const auto sourcePortDefinition      = getPortDefinition(outputPorts<PortType::ANY>(&sourceBlock), SourcePort);
        const auto destinationPortDefinition = getPortDefinition(inputPorts<PortType::ANY>(&destinationBlock), DestinationPort);

        if (!sourcePortDefinition) {
            return std::unexpected(sourcePortDefinition.error());
        }
        if (!destinationPortDefinition) {
            return std::unexpected(destinationPortDefinition.error());
        }

        const bool        isArithmeticLike       = sourcePortDefinition->isArithmeticLike;
        const std::size_t sanitizedMinBufferSize = parameters.minBufferSize == undefined_size ? graph::defaultMinBufferSize(isArithmeticLike) : parameters.minBufferSize;

        parameters.minBufferSize = sanitizedMinBufferSize;
        _edges.emplace_back(sourceBlockModel.value(), sourcePortDefinition->definition, //
            destinationBlockModel.value(), destinationPortDefinition->definition,       //
            std::move(parameters));

        return {};
    }

    using Block<Graph>::processMessages;

    template<typename Anything>
    void processMessages(MsgPortInFromChildren& /*port*/, std::span<const Anything> /*input*/) {
        static_assert(meta::always_false<Anything>, "This is not called, children are processed in processScheduledMessages");
    }

    struct PortListGrowth {
        std::shared_ptr<BlockModel> block;
        std::string                 list;
        std::size_t                 previousSize;
    };
    using PortListGrowthOrError = std::expected<std::optional<PortListGrowth>, Error>;

    /// grows the port list `definition` names past its end to hold that port; what grew, to undo should the edge not connect
    static PortListGrowthOrError growPortListFor(const std::shared_ptr<BlockModel>& block, PortDirection direction, const PortDefinition& definition) {
        const BlockModel::DynamicPorts& ports        = direction == PortDirection::INPUT ? block->dynamicInputPorts() : block->dynamicOutputPorts();
        const auto                      collectionAt = [&ports](std::size_t topLevel) { return topLevel < ports.size() ? std::get_if<BlockModel::NamedPortCollection>(&ports[topLevel]) : nullptr; };
        const auto [listName, index]                 = std::visit(meta::overloaded{[](const PortDefinition::StringBased& named) {
                                                                       const detail::PortNameIndexPair parsed = detail::parsePort(named.name);
                                                                       return std::pair{parsed.portName, parsed.portIndex};
                                                                   },
                                                      [&collectionAt](const PortDefinition::IndexBased& indexed) {
                                                          const BlockModel::NamedPortCollection* collection = collectionAt(indexed.topLevel);
                                                          return collection != nullptr ? std::pair{collection->name, indexed.subIndex} : std::pair{std::string_view{}, meta::invalid_index};
                                                      }},
                            definition.definition);
        const auto        collection                 = std::ranges::find_if(ports, [listName](const BlockModel::DynamicPortOrCollection& entry) {
            const auto* named = std::get_if<BlockModel::NamedPortCollection>(&entry);
            return named != nullptr && named->name == listName;
        });
        const std::size_t previousSize               = collection != ports.end() ? std::get<BlockModel::NamedPortCollection>(*collection).ports.size() : 0UZ;
        if (index == meta::invalid_index || collection == ports.end() || index < previousSize) {
            return std::nullopt;
        }
        PortListGrowth growth{block, std::string(listName), previousSize};
        if (std::expected<void, Error> grown = block->resizePortList(listName, index + 1UZ); !grown) {
            return std::unexpected(grown.error());
        }
        return growth;
    }

    static void undoPortListGrowth(const PortListGrowthOrError& growth) {
        if (!growth.has_value() || !growth->has_value()) {
            return;
        }
        const PortListGrowth& grown = **growth;
        if (std::expected<void, Error> undone = grown.block->resizePortList(grown.list, grown.previousSize); !undone) {
            gr::log::warning("block '{}' keeps its grown port list '{}': {}", grown.block->uniqueName(), grown.list, undone.error().message);
        }
    }

    Edge::EdgeState applyEdgeConnection(Edge& edge) {
        const PortListGrowthOrError sourceGrowth      = growPortListFor(edge._sourceBlock, PortDirection::OUTPUT, edge._sourcePortDefinition); // both ends before either port is resolved: a self-loop shares one block's port table
        const PortListGrowthOrError destinationGrowth = growPortListFor(edge._destinationBlock, PortDirection::INPUT, edge._destinationPortDefinition);
        const gr::on_scope_exit     undoGrowthUnlessConnected{[&] {
            if (edge._state != Edge::EdgeState::Connected) {
                undoPortListGrowth(destinationGrowth);
                undoPortListGrowth(sourceGrowth);
            }
        }};
        if (!sourceGrowth || !destinationGrowth) {
            gr::log::warning("applyEdgeConnection({}): {}", edge, (!sourceGrowth ? sourceGrowth.error() : destinationGrowth.error()).message);
            edge._state = Edge::EdgeState::PortNotFound;
            return edge._state;
        }

        auto srcPortResult = edge._sourceBlock->dynamicOutputPort(edge._sourcePortDefinition);
        auto dstPortResult = edge._destinationBlock->dynamicInputPort(edge._destinationPortDefinition);

        if (!srcPortResult || !dstPortResult) {
            const auto& err = !srcPortResult ? srcPortResult.error() : dstPortResult.error();
            gr::log::warning("applyEdgeConnection({}): {}", edge, err.message);
            edge._state = Edge::EdgeState::PortNotFound;
            return edge._state;
        }
        const auto byName = [](BlockModel::DynamicPorts& ports, const PortDefinition& definition) { // an index moves when the block exports or drops another port, a name does not
            const auto* index = std::get_if<PortDefinition::IndexBased>(&definition.definition);
            if (index == nullptr) {
                return definition;
            }
            return std::visit(meta::overloaded{[](const DynamicPort& port) { return PortDefinition(std::string(port.metaInfo.name)); }, //
                                  [index](const BlockModel::NamedPortCollection& collection) { return PortDefinition(std::format("{}#{}", collection.name, index->subIndex)); }},
                ports[index->topLevel]);
        };
        edge._sourcePortDefinition      = byName(edge._sourceBlock->dynamicOutputPorts(), edge._sourcePortDefinition);
        edge._destinationPortDefinition = byName(edge._destinationBlock->dynamicInputPorts(), edge._destinationPortDefinition);

        // auto-populate edge domain from block compute_domain if edge domain is still host (default)
        if (edge._domain.kind == "host" && edge._dataResource == nullptr) {
            auto blockComputeDomain = [](const BlockModel& block) -> std::string {
                const auto& staged    = block.settings().stagedParameters();
                auto        domainStr = std::string();
                if (auto it = staged.find(std::string_view{"compute_domain"}); it != staged.end()) {
                    auto sv = (*it).second.value_or(std::string_view{});
                    if (sv.data()) {
                        domainStr = std::string(sv);
                    }
                }
                if (domainStr.empty()) {
                    if (auto active = block.settings().get("compute_domain")) {
                        auto sv = active->value_or(std::string_view{});
                        if (sv.data()) {
                            domainStr = std::string(sv);
                        }
                    }
                }
                // a block whose type has no device path will fall back to the host when it starts, so naming its
                // domain here would size the edge for a device and hand host code device-only memory to read
                return block.offersDevicePath() && ComputeDomain::parse(domainStr).isDevice() ? domainStr : std::string{}; // the grammar already maps every pool spelling to the host
            };
            const std::string sourceDomain           = blockComputeDomain(*edge._sourceBlock);
            const std::string destinationDomain      = blockComputeDomain(*edge._destinationBlock);
            const bool        samplesMayLiveOnDevice = srcPortResult.value()->hasTriviallyCopyableSamples();
            if (const std::string& chosen = sourceDomain.empty() ? destinationDomain : sourceDomain; !chosen.empty() && samplesMayLiveOnDevice) {
                edge._domainStr                       = std::make_shared<const std::string>(chosen);
                edge._domain                          = ComputeDomain::parse(*edge._domainStr);
                const std::string sourceDevice        = ComputeRegistry::instance().resolvedDomainName(sourceDomain);
                const bool        sameDevice          = sourceDevice == ComputeRegistry::instance().resolvedDomainName(destinationDomain);
                const auto        everyReaderOnDevice = [&] { // the edges leaving one output port share its buffer: one reader on the host keeps it host-visible
                    return std::ranges::all_of(_edges, [&](const Edge& other) {
                        const auto otherSource = other._sourceBlock->dynamicOutputPort(other._sourcePortDefinition);
                        return !otherSource || otherSource.value() != srcPortResult.value() || ComputeRegistry::instance().resolvedDomainName(blockComputeDomain(*other._destinationBlock)) == sourceDevice;
                    });
                };
                const auto eventRingStaysOnDevice = [&] {
                    if (srcPortResult.value()->typeName() != meta::type_name<property_map_view>()) {
                        return false;
                    }
                    return std::ranges::all_of(_edges, [&](const Edge& other) {
                        const auto otherSource      = other._sourceBlock->dynamicOutputPort(other._sourcePortDefinition);
                        const auto otherDestination = other._destinationBlock->dynamicInputPort(other._destinationPortDefinition);
                        return !otherSource || !otherDestination || otherSource.value() == srcPortResult.value() || otherDestination.value() != dstPortResult.value();
                    });
                };
                const bool singleWriterRing = !srcPortResult.value()->admitsSeveralSources() || [&] {
                    ComputeDomain deviceOnly = edge._domain;
                    deviceOnly.access        = Access::DeviceOnly;
                    return eventRingStaysOnDevice() && gr::isDeviceOnly(ComputeRegistry::instance().tryResolve(deviceOnly, deviceOnly.user));
                }();
                if (edge._domain.isDevice() && sameDevice && singleWriterRing && everyReaderOnDevice()) {
                    edge._domain.access = Access::DeviceOnly;
                } else if (edge._domain.isDevice()) {
                    // a boundary edge is written by one side and READ by the other, which is what shared USM is worst at
                    edge._domain.access = Access::HostOnly;
                }
            }
        }
        // precedence per data/tag axis: non-host domain USM > explicit block resource > EdgeParameters > Graph-ctor
        // profile > none, which leaves the ring its own default. Device memory is authoritative, so nothing can point a device edge at host memory.
        // Host edges skip the USM tier. The block tier is the SOURCE block's explicit override; a default block
        // inherits the graph profile but leaves `_explicitResources` unset, so it never shadows an edge setting.
        // edge._dataResource/_tagResource hold the EdgeParameters value; nullptr ⇒ caller set none.
        std::pmr::memory_resource* const edgeParamData = edge._dataResource; // preserve before overwrite
        std::pmr::memory_resource* const edgeParamTag  = edge._tagResource;
        ComputeDomain                    tagDomain     = edge._domain; // string_views point into the shared spelling, which outlives this
        tagDomain.access                               = Access::Shared;
        // `isDevice()`, not `kind != "host"`: `host:sycl` is a SYCL device domain whose memory is host-resident, so
        // it must still resolve USM. Comparing the kind left its edges on plain heap while the access mode above had
        // already marked them device, and every dispatch then staged through scratch and copied back.
        const bool                       isDeviceDomain = edge._domain.isDevice();
        std::pmr::memory_resource* const domainMrData   = isDeviceDomain                                                                //
                                                              ? ComputeRegistry::instance().tryResolve(edge._domain, edge._domain.user) // device USM, nullptr if unresolved
                                                              : nullptr;
        std::pmr::memory_resource* const domainMrTag    = isDeviceDomain ? ComputeRegistry::instance().tryResolve(tagDomain, tagDomain.user) : nullptr;
        // the edge buffer is the source port's output ring, so ownership follows the producer
        const ResourceProfile blockExplicit = edge._sourceBlock ? edge._sourceBlock->explicitResources() : ResourceProfile{};

        auto resolveAxis = [](std::pmr::memory_resource* domainMr, std::pmr::memory_resource* blockOverride, std::pmr::memory_resource* edgeParam, std::pmr::memory_resource* graphProfile) noexcept -> std::pmr::memory_resource* {
            if (domainMr != nullptr) {
                return domainMr; // a) non-host domain USM — device memory is authoritative for a device edge
            }
            if (blockOverride != nullptr) {
                return blockOverride; // b) explicit per-block resource
            }
            if (edgeParam != nullptr) {
                return edgeParam; // c) Edge/Connection EdgeParameters
            }
            if (graphProfile != nullptr) {
                return graphProfile; // d) Graph ctor ResourceProfile
            }
            return nullptr; // e) none: the ring's own default
        };
        edge._dataResource = resolveAxis(domainMrData, blockExplicit.data, edgeParamData, this->_resources.data);
        edge._tagResource  = resolveAxis(domainMrTag, blockExplicit.tag, edgeParamTag, this->_resources.tag);

        auto& sourcePort      = *srcPortResult.value();
        auto& destinationPort = *dstPortResult.value();

        if (sourcePort.typeName() != destinationPort.typeName()) {
            edge._state = Edge::EdgeState::IncompatiblePorts;
        } else {
            // a source joining a bus writes into the ring that bus already has, so sizing its own ring would be discarded
            const bool joinsExistingBus = destinationPort.isConnected() && destinationPort.admitsSeveralSources();
            bool       resizeResult     = true;
            if (sourcePort.nReaders() == 0UZ && !joinsExistingBus) {
                const std::size_t bufferSize = calculateStreamBufferSize(edge);
                resizeResult                 = sourcePort.resizeBuffer(bufferSize, edge._dataResource, edge._tagResource).has_value();
            } else if (joinsExistingBus && edge._minBufferSize != undefined_size) {
                gr::log::warning("applyEdgeConnection({}): the bus already has a ring, so this edge's buffer size and resources do not apply", edge);
            }

            const bool sharesRing = sourcePort.bufferIdentity() == destinationPort.bufferIdentity();
            if (destinationPort.isConnected() && !destinationPort.admitsSeveralSources() && !sharesRing) {
                std::ignore = destinationPort.disconnect();
            } else if (destinationPort.isConnected() && sourcePort.isConnected() && destinationPort.admitsSeveralSources() && !sharesRing) {
                if (auto merged = mergeBuses(sourcePort, destinationPort); !merged) {
                    gr::log::warning("applyEdgeConnection({}): {}", edge, merged.error().message);
                }
            }
            const bool connectionResult = sourcePort.connect(destinationPort).has_value();
            edge._state                 = connectionResult && resizeResult ? Edge::EdgeState::Connected : Edge::EdgeState::ErrorConnecting;
            edge._actualBufferSize      = sourcePort.bufferSize();
            edge._edgeType              = port::decodePortType(sourcePort.portMaskInfo());
        }

        return edge._state;
    }

    std::size_t calculateStreamBufferSize(const Edge& refEdge) const {
        // if one of the edge with the same source port is already connected -> use already existing buffer size
        for (const Edge& e : _edges) {
            if (refEdge.hasSameSourcePort(e) && e._state == Edge::EdgeState::Connected) {
                return e.bufferSize();
            }
        }

        std::size_t maxSize = 0UZ;
        graph::forEachEdge<block::Category::All>(*this, [this, &refEdge, &maxSize](const Edge& e) {
            if (refEdge.hasSameSourcePort(e)) {
                std::size_t minBufferSize = e.minBufferSize();
                if (minBufferSize != undefined_size) {
                    maxSize = std::max(maxSize, e.minBufferSize());
                }
                if (auto_size_edges_to_chunks) {
                    maxSize = std::max({maxSize, kChunksPerEdge * declaredChunkSize(e.sourceBlock(), &gr::Ratio::denominator), kChunksPerEdge * declaredChunkSize(e.destinationBlock(), &gr::Ratio::numerator)});
                }
            }
        });
        assert(maxSize != undefined_size);
        return maxSize;
    }

    [[nodiscard]] static std::size_t declaredChunkSize(const std::shared_ptr<BlockModel>& block, std::int32_t gr::Ratio::*chunkSide) { return block == nullptr ? 0UZ : static_cast<std::size_t>(std::max(block->resamplingRatio().*chunkSide, std::int32_t{0})); }

    void disconnectAllEdges() {
        for (auto& edge : _edges) {
            if (edge.state() != Edge::EdgeState::Connected) {
                edge._state = Edge::EdgeState::WaitingToBeConnected;
                continue;
            }

            const auto& targetBlock = edge.destinationBlock();
            targetBlock->initDynamicPorts();
            const auto findTargetPortResult = targetBlock->dynamicInputPort(edge.destinationPortDefinition());
            if (!findTargetPortResult) {
                edge._state = Edge::EdgeState::PortNotFound;
                continue;
            }

            // TODO: it is possible the port we are disconnecting here is actually the port of a block inside a
            // subgraph. The user may have connected something to it, overwriting our connection in a way we
            // can't observe. If that happened, this operation will disconnect their connection. A potential
            // solution could be to disallow making connections to exported input ports. Or, have input ports
            // keep track of some identifying information about who is connected to them so they can refuse
            // disconnects from things they are not connected to.
            std::ignore = (*findTargetPortResult)->disconnect();
            edge._state = Edge::EdgeState::WaitingToBeConnected;
        }
    }

    bool reconnectAllEdges() {
        disconnectAllEdges();
        return connectPendingEdges();
    }

    /// a graph is the one block nobody else initialises, so it applies its own settings before it needs them
    void applyOwnSettingsOnce() {
        if (std::exchange(_ownSettingsApplied, true)) {
            return;
        }
        reportRefusedSettings(settings().init());
        std::ignore = settings().applyStagedParameters();
    }

    /// edges name their ports by index or by name, so the port itself is the identity, not how it was spelled
private:
    void supersedeEdgesSharingDestination(const Edge& winner) {
        const DynamicPort* claimedInput = winner.destinationPort();
        if (claimedInput == nullptr || claimedInput->admitsSeveralSources()) { // an event or message input is a bus: its sources accumulate rather than displace one another
            return;
        }
        for (Edge& other : _edges) {
            if (std::addressof(other) == std::addressof(winner) || other._state != Edge::EdgeState::Connected || other.destinationPort() != claimedInput) {
                continue;
            }
            gr::log::warning("edge {} is superseded by {} and has been removed: a stream input carries one source", other, winner);
            other._state = Edge::EdgeState::Overridden;
        }
    }

    [[nodiscard]] std::vector<std::pair<DynamicPort*, PortDirection>> portsOnRing(const void* ring) {
        std::vector<std::pair<DynamicPort*, PortDirection>> members;
        const auto                                          collect = [&members, ring](DynamicPort* port, PortDirection direction) {
            if (port == nullptr || port->bufferIdentity() != ring) {
                return;
            }
            if (std::ranges::none_of(members, [port](const auto& seen) { return seen.first == port; })) {
                members.emplace_back(port, direction);
            }
        };
        for (Edge& edge : _edges) {
            if (edge.state() == Edge::EdgeState::Connected) {
                collect(edge.sourcePort(), PortDirection::OUTPUT);
                collect(edge.destinationPort(), PortDirection::INPUT);
            }
        }
        return members;
    }

    /// the larger bus survives, and what the moving ports had not yet read is lost with their old cursors
    [[nodiscard]] std::expected<void, Error> mergeBuses(DynamicPort& oneSide, DynamicPort& otherSide) {
        auto movingMembers    = portsOnRing(oneSide.bufferIdentity());
        auto survivingMembers = portsOnRing(otherSide.bufferIdentity());
        if (movingMembers.size() > survivingMembers.size()) {
            std::swap(movingMembers, survivingMembers);
        }

        const auto findSurvivorFacing = [&survivingMembers](PortDirection direction) -> DynamicPort* {
            const auto member = std::ranges::find_if(survivingMembers, [direction](const auto& candidate) { return candidate.second == direction; });
            return member == survivingMembers.end() ? nullptr : member->first;
        };
        // a receiver that finished drops its input while its edge stays listed, so a ring can be left carrying producers only
        DynamicPort* survivingConsumer = findSurvivorFacing(PortDirection::INPUT);
        DynamicPort* survivingProducer = findSurvivorFacing(PortDirection::OUTPUT);
        if (survivingConsumer == nullptr || survivingProducer == nullptr) {
            return std::unexpected(Error(gr::format("cannot merge two event buses: the surviving one has no {}", survivingConsumer == nullptr ? "consumer" : "producer")));
        }

        for (auto& [port, direction] : movingMembers) {
            std::ignore = port->disconnect();
            if (auto rejoined = direction == PortDirection::OUTPUT ? port->connect(*survivingConsumer) : survivingProducer->connect(*port); !rejoined) {
                return std::unexpected(Error(gr::format("merging two event buses left a port unattached, and the ports moved before it stay on the surviving bus: {}", rejoined.error().message)));
            }
        }
        return {};
    }

    /// the destination leaves the ring before the edge is forgotten; on a bus every port leaves it and the other edges
    /// into that destination are connected again, which may drop samples
    std::expected<void, Error> eraseConnectedEdge(std::pmr::vector<Edge>::iterator edgeIt) {
        DynamicPort* destinationPort = edgeIt->destinationPort();
        if (destinationPort == nullptr) {
            Error destinationGone(std::format("the destination port of {} no longer exists in {}", *edgeIt, this->unique_name));
            _edges.erase(edgeIt);
            return std::unexpected(std::move(destinationGone));
        }
        DynamicPort& destination = *destinationPort;
        if (!destination.admitsSeveralSources()) {
            _edges.erase(edgeIt);
            std::ignore = destination.disconnect(); // a block that finished has disconnected its input already
            return {};
        }

        const void* ringBuffer   = destination.bufferIdentity();
        const auto  portsToLeave = portsOnRing(ringBuffer); // before the erase: an erased edge no longer names its ports
        const Edge  erased       = *edgeIt;
        _edges.erase(edgeIt);
        const auto isIncomingEdge = [ringBuffer](const auto& edge) {
            const DynamicPort* port = edge.state() == Edge::EdgeState::Connected ? edge.destinationPort() : nullptr;
            return port != nullptr && port->bufferIdentity() == ringBuffer;
        };
        const std::vector<Edge*> incomingEdges = _edges | std::views::filter(isIncomingEdge) | //
                                                 std::views::transform([](auto& edge) { return std::addressof(edge); }) | std::ranges::to<std::vector>();
        for (const auto& [port, _] : portsToLeave) {
            std::ignore = port->disconnect();
        }
        std::size_t nUnconnectedEdges = 0UZ;
        for (Edge* edge : incomingEdges) {
            if (applyEdgeConnection(*edge) != Edge::EdgeState::Connected) {
                ++nUnconnectedEdges;
            }
        }
        if (nUnconnectedEdges > 0UZ) {
            return std::unexpected(Error(std::format("removing the edge {} worked but there was an error reconnecting {} other sibling edges", erased, nUnconnectedEdges)));
        }
        return {};
    }

    /// an exported port is an accessor the wrapper of this graph holds and an edge of the parent graph may use
    std::expected<void, Error> expectNoExportedPort(std::string_view uniqueName) const {
        std::string exported;
        for (const PortDirection direction : {PortDirection::INPUT, PortDirection::OUTPUT}) {
            for (const ExportedPortName& names : _exportedPorts) {
                if (names.blockUniqueName == uniqueName && names.direction == direction) {
                    gr::formatTo(exported, "{}{} (as {})", exported.empty() ? "" : ", ", names.internalName, names.exportedName);
                }
            }
        }
        if (exported.empty()) {
            return {};
        }
        return std::unexpected(Error(gr::format("Block {} stays in {}: its ports {} are exported; remove the edges at the exported ports, unexport them, then remove the block", uniqueName, this->unique_name, exported)));
    }

    void eraseEdgesOf(const std::shared_ptr<BlockModel>& block) {
        eraseEdgesWhere([&block](const Edge& edge) { return edge.sourceBlock() == block || edge.destinationBlock() == block; });
    }

    void eraseEdgesWhere(const auto& selects) {
        for (auto edgeIt = std::ranges::find_if(_edges, selects); edgeIt != _edges.end(); edgeIt = std::ranges::find_if(_edges, selects)) {
            if (edgeIt->state() == Edge::EdgeState::Connected) {
                std::ignore = eraseConnectedEdge(edgeIt);
            } else {
                _edges.erase(edgeIt);
            }
        }
    }

    void releaseRings() noexcept {
        if (!_ownsEdges) {
            return;
        }
        disconnectAllEdges();
        for (const Edge& edge : _edges) {
            if (DynamicPort* source = edge.sourcePort(); source != nullptr) {
                std::ignore = source->disconnect();
            }
        }
    }

public:
    /// an output no edge reaches gets a buffer, so the scheduler's per-port available() does not hold work at 0
    /// on a zero-capacity placeholder (default-constructed ports have none, to keep merge-API and embedded paths heap-free)
    void materialiseUnconnectedOutputs(const std::shared_ptr<BlockModel>& block) {
        const std::size_t outputChunksBufferSize = kChunksPerEdge * declaredChunkSize(block, &gr::Ratio::denominator);
        const auto        materialiseUnconnected = [this, outputChunksBufferSize](gr::DynamicPort& port) {
            if (port.bufferSize() != 0UZ) {
                return;
            }
            port.materialiseDefaultBuffer(this->_resources.data, this->_resources.tag); // raw nullable: nullptr → unchanged mmap default; set only on an explicit profile
            if (port.bufferSize() < outputChunksBufferSize) {
                std::ignore = port.resizeBuffer(outputChunksBufferSize, this->_resources.data, this->_resources.tag);
            }
        };
        for (auto& entry : block->dynamicOutputPorts()) {
            std::visit(meta::overloaded{materialiseUnconnected, [&materialiseUnconnected](BlockModel::NamedPortCollection& collection) { std::ranges::for_each(collection.ports, materialiseUnconnected); }}, entry);
        }
    }

    bool connectPendingEdges() {
        applyOwnSettingsOnce(); // the edge sizing below reads a setting the ctor may have been given
        bool allConnected = true;
        for (Edge& edge : _edges) {
            if (edge.state() != Edge::EdgeState::WaitingToBeConnected) {
                continue;
            }
            applyEdgeConnection(edge);
            const bool wasConnected = edge.state() == Edge::EdgeState::Connected;
            if (wasConnected) {
                supersedeEdgesSharingDestination(edge);
            } else {
                gr::log::warning("Edge could not be connected {}", edge);
            }
            allConnected = allConnected && wasConnected;
        }
        std::erase_if(_edges, [](const Edge& edge) { return edge._state == Edge::EdgeState::Overridden; });
        std::ranges::for_each(_blocks, [this](const std::shared_ptr<BlockModel>& block) { materialiseUnconnectedOutputs(block); });
        return allConnected;
    }
};

static_assert(BlockLike<Graph>);

namespace graph {
// replies to the inspection and registry requests addressed to a graph; the scheduler that serves the graph answers them with its block registry,
// so a program that runs no scheduler links neither the registry nor the serialisation
std::optional<Message> inspectBlock(const BlockRegistry& registry, const Graph& graph, const Message& request);
std::optional<Message> inspectGraph(const BlockRegistry& registry, const Graph& graph, Message request);
/// the sorted, distinct block and scheduler type names of `registry` as the payload of `RegistryBlockTypes` and `RegistrySchedulerTypes`
property_map           blockTypes(const BlockRegistry& registry);
property_map           schedulerTypes(const BlockRegistry& registry);
std::optional<Message> listBlockTypes(const BlockRegistry& registry, Message request);
std::optional<Message> listSchedulerTypes(const BlockRegistry& registry, Message request);
/// the `TypeFacts` of the block or scheduler type the request's `type` names, as the payload of `RegistryTypeFacts`, keys `gr::module::key`
std::optional<Message> describeType(const BlockRegistry& registry, Message request);
} // namespace graph

/*******************************************************************************************************/
/**************************** Graph helper functions ***************************************************/
/*******************************************************************************************************/

namespace graph {
namespace detail {
template<block::Category traverseCategory, typename Fn>
void traverseSubgraphs(GraphLike auto const& root, Fn&& visitGraph) {
    using enum block::Category;

    auto recurse = [&visitGraph](const GraphLike auto& graph, auto& self) -> void {
        visitGraph(graph);

        for (const auto& block : graph.blocks()) {
            const auto cat = block->blockCategory();
            if constexpr (traverseCategory == All) {
                if (cat == TransparentBlockGroup || cat == ScheduledBlockGroup) { // block is a sub-graph
                    self(*block, self);
                }
            } else if (cat == traverseCategory) {
                self(*block, self);
            }
        }
    };
    recurse(root, recurse);
}

} // namespace detail

template<block::Category traverseCategory, typename Fn>
void forEachBlock(GraphLike auto const& root, Fn&& function, block::Category filter = block::Category::All) {
    using enum block::Category;

    detail::traverseSubgraphs<traverseCategory>(root, [&function, filter](const GraphLike auto& graph) {
        for (auto& block : graph.blocks()) {
            const block::Category cat = block->blockCategory();
            if (filter == All || cat == filter) {
                function(block);
            }
        }
    });
}

template<block::Category traverseCategory>
[[nodiscard]] std::size_t countBlocks(GraphLike auto const& root, block::Category filter = block::Category::All) {
    std::size_t n = 0;
    forEachBlock<traverseCategory>(root, [&n](auto const&) { n++; }, filter);
    return n;
}

template<block::Category traverseCategory, typename Fn>
void forEachEdge(GraphLike auto const& root, Fn&& function, Edge::EdgeState filter) {
    using enum Edge::EdgeState;

    detail::traverseSubgraphs<traverseCategory>(root, [&function, filter](const GraphLike auto& graph) {
        for (auto& edge : graph.edges()) {
            if (filter == Unknown || edge._state == filter) {
                function(edge);
            }
        }
    });
}

template<block::Category traverseCategory>
[[nodiscard]] std::size_t countEdges(GraphLike auto const& root, Edge::EdgeState filter = Edge::EdgeState::Unknown) {
    std::size_t n = 0;
    forEachEdge<traverseCategory>(root, [&n](auto const&) { n++; }, filter);
    return n;
}

template<gr::block::Category traverseCategory = gr::block::Category::TransparentBlockGroup>
gr::Graph flatten(GraphLike auto const& root, log::CallSite location = {}) {
    using enum block::Category;

    gr::Graph flattenedGraph;
    gr::graph::forEachBlock<traverseCategory>(root, [&flattenedGraph](const std::shared_ptr<BlockModel>& block) { flattenedGraph.addBlock(block, false); });
    std::ranges::for_each(root.edges(), [&flattenedGraph, &location](const Edge& edge) { std::ignore = flattenedGraph.addEdge(edge, location); }); // add edges from root graph

    // add edges related to blocks in flattened Graph; a group not traversed keeps its interior edges, its scheduler's own
    gr::graph::forEachBlock<traverseCategory>(root, [&flattenedGraph, &location](const std::shared_ptr<BlockModel>& block) {
        if (traverseCategory != All && block->blockCategory() == ScheduledBlockGroup) {
            return;
        }
        std::ranges::for_each(block->edges(), [&flattenedGraph, &location](const Edge& edge) { std::ignore = flattenedGraph.addEdge(edge, location); });
    });

    flattenedGraph._ownsEdges = false;
    return flattenedGraph;
}

using AdjacencyList = std::unordered_map<std::shared_ptr<gr::BlockModel>, //
    std::unordered_map<gr::PortDefinition, std::vector<const gr::Edge*>>>;

AdjacencyList computeAdjacencyList(const GraphLike auto& root) {
    AdjacencyList result;
    for (const gr::Edge& edge : root.edges()) {
        std::vector<const gr::Edge*>& srcMapPort = result[edge.sourceBlock()][edge.sourcePortDefinition()];
        srcMapPort.push_back(std::addressof(edge));
    }
    return result;
}

std::vector<gr::Graph> weaklyConnectedComponents(const GraphLike auto& graph) {
    const auto        blocksSpan = graph.blocks();
    const std::size_t N          = blocksSpan.size();

    std::unordered_map<const gr::BlockModel*, std::size_t> indexOf;
    indexOf.reserve(N);
    for (std::size_t i = 0; i < N; ++i) {
        indexOf.emplace(blocksSpan[i].get(), i);
    }

    std::vector<std::vector<std::size_t>> adjacencyList(N);
    adjacencyList.reserve(N);
    for (const gr::Edge& e : graph.edges()) {
        const auto* sb  = e.sourceBlock().get();
        const auto* db  = e.destinationBlock().get();
        auto        sit = indexOf.find(sb);
        auto        dit = indexOf.find(db);
        if (sit != indexOf.end() && dit != indexOf.end()) {
            const auto s = sit->second;
            const auto d = dit->second;
            adjacencyList[s].push_back(d);
            adjacencyList[d].push_back(s);
        }
    }

    // BFS component labelling and collecting node lists
    std::vector<int>                      compId(N, -1);
    std::vector<std::vector<std::size_t>> comps;
    comps.reserve(N);

    for (std::size_t s = 0; s < N; ++s) {
        if (compId[s] != -1) {
            continue;
        }

        std::vector<std::size_t> comp;
        comp.reserve(8);
        std::deque<std::size_t> q;
        q.push_back(s);
        compId[s] = static_cast<int>(comps.size());

        while (!q.empty()) {
            const auto v = q.front();
            q.pop_front();
            comp.push_back(v);

            for (auto u : adjacencyList[v]) {
                if (compId[u] == -1) {
                    compId[u] = compId[v];
                    q.push_back(u);
                }
            }
        }
        comps.push_back(std::move(comp));
    }

    // sort components according to size (i.e. number of blocks)
    std::vector<std::size_t> order(comps.size());
    std::iota(order.begin(), order.end(), 0UZ);
    std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return comps[a].size() > comps[b].size(); });

    std::vector<std::size_t> compRank(comps.size());
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
        compRank[order[rank]] = rank;
    }

    std::vector<gr::Graph> result(order.size());
    for (std::size_t rank = 0; rank < order.size(); ++rank) {
        const auto cid = order[rank];
        auto&      g   = result[rank];
        g._ownsEdges   = false;
        g.clear();
        for (auto idx : comps[cid]) {
            g.addBlock(blocksSpan[idx], /*initBlock=*/false);
        }
    }

    // add only edges that are exclusively in the same component
    for (const gr::Edge& e : graph.edges()) {
        const auto itS = indexOf.find(e.sourceBlock().get());
        const auto itD = indexOf.find(e.destinationBlock().get());
        if (itS == indexOf.end() || itD == indexOf.end()) {
            continue;
        }

        const auto cidS = compId[itS->second];
        const auto cidD = compId[itD->second];
        if (cidS >= 0 && cidS == cidD) {
            const auto rank = compRank[static_cast<std::size_t>(cidS)];
            std::ignore     = result[rank].addEdge(e); // shallow edge copy: same blocks/ports
        }
    }

    return result;
}

inline std::span<const gr::Edge* const> outgoingEdges(const AdjacencyList& adj, const std::shared_ptr<gr::BlockModel>& block, const gr::PortDefinition& port) {
    if (auto it = adj.find(block); it != adj.end()) {
        if (auto pit = it->second.find(port); pit != it->second.end()) {
            return std::span(pit->second);
        }
    }
    return {};
}

inline std::vector<std::shared_ptr<BlockModel>> findSourceBlocks(const AdjacencyList& adj) {
    std::vector<std::shared_ptr<BlockModel>> sources;
    std::set<std::shared_ptr<BlockModel>>    destinations;

    for (const auto& [src, ports] : adj) {
        sources.push_back(src);
        for (const auto& [_, edges] : ports) {
            for (const auto* edge : edges) {
                destinations.insert(edge->destinationBlock());
            }
        }
    }

    sources.erase(std::remove_if(sources.begin(), sources.end(), [&](const auto& b) { return destinations.contains(b); }), sources.end());
    std::sort(sources.begin(), sources.end(), [](const auto& a, const auto& b) { return a->name() < b->name(); });
    return sources;
}

struct FeedbackLoop {
    std::vector<Edge> edges;
};

std::vector<FeedbackLoop> detectFeedbackLoops(const GraphLike auto& graph) {
    enum class VisitState { Unvisited, Gray, Black };

    std::unordered_map<std::shared_ptr<BlockModel>, VisitState> visited;
    std::vector<FeedbackLoop>                                   loops;
    std::vector<std::shared_ptr<BlockModel>>                    path;
    std::vector<Edge>                                           pathEdges;

    const AdjacencyList adjList = computeAdjacencyList(graph);

    forEachBlock<block::Category::All>(graph, [&visited](const auto& block) { visited[block] = VisitState::Unvisited; });

    auto dfs = [&](this auto&& self, auto& current) -> void {
        visited[current] = VisitState::Gray;
        path.push_back(current);

        if (auto it = adjList.find(current); it != adjList.end()) {
            for (const auto& [_, edges] : it->second) {
                for (const Edge* edge : edges) {
                    auto next = edge->destinationBlock();
                    pathEdges.push_back(*edge);

                    if (visited[next] == VisitState::Gray) { // back-edge found - extract cycle
                        auto cycleStart = std::ranges::find(path, next);
                        if (cycleStart != path.end()) {
                            FeedbackLoop loop;
                            auto         startIdx = std::distance(path.begin(), cycleStart);

                            // copy cycle edges in order
                            std::ranges::copy(pathEdges | std::views::drop(startIdx), std::back_inserter(loop.edges));
                            loops.push_back(std::move(loop));
                        }
                    } else if (visited[next] == VisitState::Unvisited) {
                        self(next);
                    }

                    pathEdges.pop_back();
                }
            }
        }

        path.pop_back();
        visited[current] = VisitState::Black;
    };

    forEachBlock<block::Category::All>(graph, [&visited, &dfs](auto& block) {
        if (visited[block] == VisitState::Unvisited) {
            dfs(block);
        }
    });

    return loops;
}

[[nodiscard]] inline std::expected<std::size_t, Error> calculateLoopPrimingSize(const FeedbackLoop& loop, log::CallSite location = {}) {
    if (loop.edges.empty()) {
        return 0UZ;
    }

    // step 1: check for feedback loop rate consistency
    std::int32_t cumulativeNumerator{1};
    std::int32_t cumulativeDenominator{1};
    for (const auto& edge : loop.edges) {
        auto ratio = edge.destinationBlock()->resamplingRatio();
        cumulativeNumerator *= ratio.numerator;
        cumulativeDenominator *= ratio.denominator;
    }
    if (cumulativeNumerator != cumulativeDenominator) { // stable feedback, net transformation must be 1:1
        return std::unexpected(Error(gr::format("feedback loop has unstable rate transformation: {}:{} (net gain: {:.3f})", cumulativeNumerator, cumulativeDenominator, static_cast<double>(cumulativeDenominator) / cumulativeNumerator), location));
    }

    // step 2: calculate minimum samples needed
    std::size_t samplesNeeded = 1UZ;

    std::size_t edgeIdx = 0UZ;
    for (const auto& edge : loop.edges) {
        auto destBlock   = edge.destinationBlock();
        auto destPortDef = edge.destinationPortDefinition();

        std::size_t destPortIdx;
        if (auto* idx = std::get_if<PortDefinition::IndexBased>(&destPortDef.definition)) {
            destPortIdx = idx->topLevel;
        } else {
            auto& str    = std::get<PortDefinition::StringBased>(destPortDef.definition);
            auto  parsed = gr::detail::parsePort(str.name);
            destPortIdx  = destBlock->dynamicInputPortIndex(std::string(parsed.portName)).value_or(meta::invalid_index);
        }

        // known invariant at this stage: loop is rate-stable
        if (edgeIdx == 0UZ) {
            auto sourceRatio = edge.sourceBlock()->resamplingRatio();
            if (sourceRatio.denominator > 0) {
                std::size_t sourceInputNeeded = (samplesNeeded * static_cast<std::size_t>(sourceRatio.numerator)) / static_cast<std::size_t>(sourceRatio.denominator);
                samplesNeeded                 = std::max(samplesNeeded, sourceInputNeeded);
            }

            if (edge.sourceBlock()->stride() > 0) {
                samplesNeeded = std::max(samplesNeeded, static_cast<std::size_t>(edge.sourceBlock()->stride()));
            }
        }
        edgeIdx++;

        auto destRatio = destBlock->resamplingRatio();
        auto destMinIn = destBlock->minInputRequirements();

        if (destPortIdx < destMinIn.size() && destMinIn[destPortIdx] > 0) {
            samplesNeeded = std::max(samplesNeeded, destMinIn[destPortIdx]);
        }

        if (destRatio.numerator > 0) {
            samplesNeeded = std::max(samplesNeeded, static_cast<std::size_t>(destRatio.numerator));
        }

        if (destBlock->stride() > 0) {
            samplesNeeded = std::max(samplesNeeded, static_cast<std::size_t>(destBlock->stride()));
        }
    }

    return samplesNeeded;
}

[[nodiscard]] inline std::expected<std::size_t, Error> primeLoop(const FeedbackLoop& loop, std::size_t nSamples, log::CallSite location = {}) {
    if (loop.edges.empty()) {
        return std::unexpected(Error("empty feedback loop cannot be primed", location));
    }
    // need to inject in the last edge where the feedback loop is closed
    const auto& closingEdge   = loop.edges.back();
    auto        portIdxResult = gr::absolutePortIndex<gr::PortDirection::INPUT>(closingEdge.destinationBlock(), closingEdge.destinationPortDefinition());
    if (!portIdxResult) {
        return std::unexpected(Error(gr::format("failed to prime loop: {}", portIdxResult.error().message), location));
    }
    return closingEdge.destinationBlock()->primeInputPort(portIdxResult.value(), nSamples, location);
}

inline void printFeedbackLoop(const FeedbackLoop& loop, std::size_t loopIdx = 0UZ, log::CallSite location = {}) {
    gr::println("Feedback Loop #{} ({} edges):", loopIdx, loop.edges.size());

    std::size_t edgeIdx = 0UZ;
    for (const auto& edge : loop.edges) {
        gr::println("  [{}] {} -> {} (buffer: {}, weight: {})", edgeIdx++, edge.sourceBlock()->name(), edge.destinationBlock()->name(), edge.minBufferSize(), edge.weight());
    }

    gr::println("  Recommended priming: {} samples\n", calculateLoopPrimingSize(loop, location));
}

} // namespace graph
} // namespace gr

template<>
struct std::formatter<gr::graph::AdjacencyList> {
    char formatSpecifier = 's'; // 's' = short name, 'l' = long (unique) name

    constexpr auto parse(std::format_parse_context& ctx) {
        auto it = ctx.begin();
        if (it != ctx.end() && (*it == 's' || *it == 'l')) {
            formatSpecifier = *it++;
        } else if (it != ctx.end() && *it != '}') {
            gr::rejectFormatSpecifier("gr::AdjacencyList ('s' or 'l')");
        }
        return it;
    }

    template<typename FormatContext>
    auto format(const gr::graph::AdjacencyList& adj, FormatContext& ctx) const {
        auto       out     = ctx.out();
        const auto getName = [this](const std::shared_ptr<gr::BlockModel>& block) { return (formatSpecifier == 'l') ? block->uniqueName() : block->name(); };

        for (const auto& [srcBlock, portMap] : adj) {
            for (const auto& [srcPort, edges] : portMap) {
                out = std::format_to(out, "{}:{}\n", getName(srcBlock), srcPort);
                for (const gr::Edge* edge : edges) {
                    if (formatSpecifier == 'l') {
                        out = std::format_to(out, "    → {:l}\n", *edge);
                    } else {
                        out = std::format_to(out, "    → {:s}\n", *edge);
                    }
                }
            }
        }
        return out;
    }
};

namespace gr {

inline std::ostream& operator<<(std::ostream& os, const PortType& value) { return os << static_cast<int>(value); }

inline std::ostream& operator<<(std::ostream& os, const PortDirection& value) { return os << static_cast<int>(value); }

template<PortDomainLike T>
inline std::ostream& operator<<(std::ostream& os, const T& value) {
    return os << value.Name;
}
} // namespace gr

#endif // GNURADIO_GRAPH_HPP
