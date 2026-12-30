#ifndef GNURADIO_BLOCK_MODEL_HPP
#define GNURADIO_BLOCK_MODEL_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/ComputeDomain.hpp>
#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/LifeCycle.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Settings.hpp>
#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

#include <charconv>
#include <memory_resource>
#include <mutex>
#include <source_location>

namespace gr {
class BlockModel;
class SchedulerModel;
struct Graph;

struct PortDefinition {
    struct IndexBased {
        std::size_t topLevel;
        std::size_t subIndex;

        bool operator==(const IndexBased& other) const { return (topLevel == other.topLevel) && (subIndex == other.subIndex); }
    };

    struct StringBased {
        std::string name;

        bool operator==(const StringBased& other) const { return (name == other.name); }
    };

    std::variant<IndexBased, StringBased> definition;

    constexpr PortDefinition(std::size_t _topLevel, std::size_t _subIndex = meta::invalid_index) : definition(IndexBased{_topLevel, _subIndex}) {}

    constexpr PortDefinition(std::string name) : definition(StringBased(std::move(name))) {}

    template<std::convertible_to<std::string_view> StringLike>
    constexpr PortDefinition(const StringLike& name) : definition(StringBased(std::string(name))) {}

    bool operator==(const PortDefinition& other) const { return (definition == other.definition); }
};
} // namespace gr

namespace std { // needs to be defined in std namespace to be used e.g. in std::unordered_map
template<>
struct hash<gr::PortDefinition> {
    std::size_t operator()(const gr::PortDefinition& p) const noexcept {
        if (auto* idx = std::get_if<gr::PortDefinition::IndexBased>(&p.definition)) {
            std::size_t h1 = std::hash<std::size_t>{}(idx->topLevel);
            std::size_t h2 = std::hash<std::size_t>{}(idx->subIndex);
            return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2)); // hash_combine
        } else {
            return std::hash<std::string>{}(std::get<gr::PortDefinition::StringBased>(p.definition).name);
        }
    }
};
} // namespace std

namespace gr {

struct EdgeParameters {
    std::size_t                minBufferSize = undefined_size;
    std::int32_t               weight        = 0;
    std::string                name          = "unnamed edge";
    std::pmr::memory_resource* dataResource  = nullptr; // nullptr ⇒ unset; inherits per applyEdgeConnection precedence
    std::pmr::memory_resource* tagResource   = nullptr;

    ComputeDomain domain = ComputeDomain::host(); // resolution: explicit domain > block compute_domain > host; resolved in applyEdgeConnection()
};

struct Edge {
    enum class EdgeState { WaitingToBeConnected, Connected, Overridden, ErrorConnecting, PortNotFound, IncompatiblePorts, Unknown };

    // Member variables that are controlled by the graph and scheduler
    std::shared_ptr<BlockModel> _sourceBlock;
    std::shared_ptr<BlockModel> _destinationBlock;
    PortDefinition              _sourcePortDefinition;
    PortDefinition              _destinationPortDefinition;
    EdgeState                   _state            = EdgeState::WaitingToBeConnected;
    std::size_t                 _actualBufferSize = -1UZ;
    PortType                    _edgeType         = PortType::ANY;

    // User-controlled member variables
    std::size_t                _minBufferSize;
    std::int32_t               _weight       = 0;
    std::string                _name         = "unnamed edge"; // custom edge name
    std::pmr::memory_resource* _dataResource = nullptr;        // nullptr ⇒ none chosen, also once applyEdgeConnection resolved it: the ring's own default
    std::pmr::memory_resource* _tagResource  = nullptr;
    ComputeDomain              _domain       = ComputeDomain::host();
    // the spelling `_domain`'s string_views point into, held by shared_ptr so that neither a copy nor a move
    // can invalidate them: the characters live on the heap and outlive every Edge that refers to them. A plain
    // std::string cannot do this -- a short spelling sits in the SSO buffer INSIDE the object, so a defaulted
    // move would leave the views aimed at the moved-from Edge, and `std::pmr::vector<Edge>` reallocation moves.
    std::shared_ptr<const std::string> _domainStr;

    std::shared_ptr<property_map> _uiConstraints{std::make_shared<property_map>()}; // used to store UI and other non-dsp related meta-information

    Edge() = delete;

    // rule of zero: nothing here owns a raw resource and `_domainStr` keeps `_domain`'s views valid on its own
    Edge(const Edge&)                = default;
    Edge& operator=(const Edge&)     = default;
    Edge(Edge&&) noexcept            = default;
    Edge& operator=(Edge&&) noexcept = default;
    ~Edge()                          = default;

    explicit Edge(std::shared_ptr<BlockModel> sourceBlock, PortDefinition sourcePortDefinition,               //
        std::shared_ptr<BlockModel> destinationBlock, PortDefinition destinationPortDefinition,               //
        std::size_t minBufferSize, std::int32_t weight, std::string name) noexcept                            //
        : _sourceBlock(sourceBlock), _destinationBlock(destinationBlock),                                     //
          _sourcePortDefinition(sourcePortDefinition), _destinationPortDefinition(destinationPortDefinition), //
          _minBufferSize(minBufferSize), _weight(weight), _name(std::move(name)) {}

    explicit Edge(std::shared_ptr<BlockModel> sourceBlock, PortDefinition sourcePortDefinition,               //
        std::shared_ptr<BlockModel> destinationBlock, PortDefinition destinationPortDefinition,               //
        EdgeParameters parameters) noexcept                                                                   //
        : _sourceBlock(sourceBlock), _destinationBlock(destinationBlock),                                     //
          _sourcePortDefinition(sourcePortDefinition), _destinationPortDefinition(destinationPortDefinition), //
          _minBufferSize(parameters.minBufferSize), _weight(parameters.weight), _name(std::move(parameters.name)), _dataResource(parameters.dataResource), _tagResource(parameters.tagResource), _domain(parameters.domain) {
        anchorDomain();
    }

    /// copy `_domain`'s spellings into one owned block and re-aim its views there.
    ///
    /// A caller's `ComputeDomain` points at the caller's own storage, which need not outlive the edge that took
    /// it -- `ComputeDomain::parse(localString)` is the obvious trap. Everything that is not a view carries by
    /// value, `user` and `required` included, which is what a re-parse would have destroyed.
    void anchorDomain() noexcept {
        if (_domain.kind.empty() && _domain.backend.empty() && _domain.tag.empty()) {
            return;
        }
        auto packed = std::make_shared<std::string>();
        packed->reserve(_domain.kind.size() + _domain.backend.size() + _domain.tag.size() + 2UZ);
        packed->append(_domain.kind).push_back('\0');
        packed->append(_domain.backend).push_back('\0');
        packed->append(_domain.tag);

        const char* cursor = packed->data();
        _domain.kind       = std::string_view{cursor, _domain.kind.size()};
        cursor += _domain.kind.size() + 1UZ;
        _domain.backend = std::string_view{cursor, _domain.backend.size()};
        cursor += _domain.backend.size() + 1UZ;
        _domain.tag = std::string_view{cursor, _domain.tag.size()};
        _domainStr  = std::move(packed);
    }

    [[nodiscard]] constexpr const std::shared_ptr<BlockModel>& sourceBlock() const noexcept { return _sourceBlock; }
    [[nodiscard]] constexpr const std::shared_ptr<BlockModel>& destinationBlock() const noexcept { return _destinationBlock; }
    [[nodiscard]] PortDefinition                               sourcePortDefinition() const noexcept { return _sourcePortDefinition; }
    [[nodiscard]] PortDefinition                               destinationPortDefinition() const noexcept { return _destinationPortDefinition; }
    [[nodiscard]] constexpr EdgeState                          state() const noexcept { return _state; }

    [[nodiscard]] constexpr std::size_t      minBufferSize() const noexcept { return _minBufferSize; }
    [[nodiscard]] constexpr std::int32_t     weight() const noexcept { return _weight; }
    [[nodiscard]] constexpr std::string_view name() const noexcept { return _name; }

    constexpr void setMinBufferSize(std::size_t minBufferSize) { _minBufferSize = minBufferSize; }
    constexpr void setWeight(std::int32_t weight) { _weight = weight; }
    constexpr void setName(std::string name) { _name = std::move(name); }

    constexpr std::size_t             bufferSize() const { return _actualBufferSize; }
    [[nodiscard]] DynamicPort*        sourcePort() const; // nullptr: the block no longer has that port
    [[nodiscard]] DynamicPort*        destinationPort() const;
    std::size_t                       nReaders() const;
    std::size_t                       nWriters() const;
    constexpr PortType                edgeType() const { return _edgeType; }
    [[nodiscard]] property_map&       uiConstraints() noexcept { return *_uiConstraints; }
    [[nodiscard]] const property_map& uiConstraints() const { return *_uiConstraints; }

    [[nodiscard]] bool hasSameSourcePort(const Edge& other) const; // the same port, whether named by index or by name
    [[nodiscard]] bool operator==(const Edge& other) const;
};
static_assert(std::is_copy_constructible_v<Edge>);
static_assert(std::is_move_constructible_v<Edge>);
} // namespace gr

namespace std {
template<>
struct hash<gr::Edge> {
#if SIZE_MAX > 0xFFFFFFFF
    static constexpr std::size_t kPhi = 0x9e3779b97f4a7c15ULL;
#else
    static constexpr std::size_t kPhi = 0x9e3779b9UL;
#endif

    static void combine(std::size_t& seed, std::size_t v) noexcept { seed ^= v + kPhi + (seed << 6) + (seed >> 2); }

    static constexpr std::size_t forbid_zero_max(std::size_t x) noexcept {
        if (x == 0) {
            return kPhi;
        }
        if (x == std::numeric_limits<std::size_t>::max()) {
            return std::numeric_limits<std::size_t>::max() - kPhi;
        }
        return x;
    }

    std::size_t operator()(const gr::Edge& e) const noexcept {
        std::size_t seed = 0;
        combine(seed, std::hash<std::shared_ptr<gr::BlockModel>>{}(e.sourceBlock()));
        combine(seed, std::hash<gr::PortDefinition>{}(e.sourcePortDefinition()));
        combine(seed, std::hash<std::shared_ptr<gr::BlockModel>>{}(e.destinationBlock()));
        combine(seed, std::hash<gr::PortDefinition>{}(e.destinationPortDefinition()));
        combine(seed, kPhi); // one more stir
        return forbid_zero_max(seed);
    }
};
} // namespace std

namespace gr {

class BlockModel {
public:
    struct NamedPortCollection {
        std::string_view             name;
        std::vector<gr::DynamicPort> ports;
        const void*                  source = nullptr; // the block's port storage these refer to; a list that moved since is reloaded

        [[nodiscard]] std::expected<void, Error> disconnect() {
            for (auto& port : ports) {
                auto result = port.disconnect();
                if (!result) {
                    return result;
                }
            }
            return {};
        }
    };

    using DynamicPortOrCollection = std::variant<gr::DynamicPort, NamedPortCollection>;
    using DynamicPorts            = std::vector<DynamicPortOrCollection>;

protected:
    struct DynamicPortsLoader { // runs on every access to the port table: loads it, or reloads it after a port list moved
        using LoaderFn = void (*)(BlockModel*);

        LoaderFn    fn       = nullptr;
        BlockModel* instance = nullptr;

        void operator()() const {
            if (instance) {
                fn(instance);
            }
        }
    };

    mutable gr::AtomicMutex<> _dynamicPortsInitLock;
    DynamicPortsLoader        _dynamicPortsLoader;
    DynamicPorts              _dynamicInputPorts;
    DynamicPorts              _dynamicOutputPorts;

    BlockModel() = default;

    [[nodiscard]] std::expected<gr::DynamicPort*, Error> dynamicPortFromName(DynamicPorts& what, std::string_view name, log::CallSite location = {}) {
        initDynamicPorts();

        auto it = std::ranges::find_if(what, [name](const DynamicPortOrCollection& portOrCollection) { // first: a group exports a collection member as a plain port named `block.port#k`
            const auto* port = std::get_if<gr::DynamicPort>(&portOrCollection);
            return port && port->metaInfo.name == name;
        });
        if (it != what.end()) {
            return &std::get<gr::DynamicPort>(*it);
        }
        if (auto separatorIt = std::ranges::find(name, '#'); separatorIt == name.end()) {
            return std::unexpected(Error(gr::format("dynamicPortFromName([{}]) - Port {} not found in {}", what.size(), name, uniqueName()), location));
        } else {
            const std::string_view base(name.begin(), separatorIt);
            const std::string_view indexString(separatorIt + 1, name.end());
            std::size_t            index = -1UZ;
            auto [_, ec]                 = std::from_chars(indexString.data(), indexString.data() + indexString.size(), index);
            if (ec != std::errc()) {
                return std::unexpected(Error(gr::format("dynamicPortFromName([{}]) - Invalid index {} specified, needs to be an integer", what.size(), indexString), location));
            }

            auto collectionIt = std::ranges::find_if(what, [&base](const DynamicPortOrCollection& portOrCollection) {
                const auto* collection = std::get_if<NamedPortCollection>(&portOrCollection);
                return collection && collection->name == base;
            });

            if (collectionIt == what.cend()) {
                return std::unexpected(Error(gr::format("dynamicPortFromName([{}]) - Invalid name specified name={}, base={}", what.size(), name, base), location));
            }

            auto& collection = std::get<NamedPortCollection>(*collectionIt);

            if (index >= collection.ports.size()) {
                return std::unexpected(Error(gr::format("dynamicPortFromName([{}]) - Invalid index {} specified, out of range. Number of ports is {}", what.size(), index, collection.ports.size()), location));
            }

            return &collection.ports[index];
        }
    }

    template<PortDirection direction, typename PortsVec>
    std::expected<DynamicPort*, Error> dynamicPortByIndexImpl(PortsVec& portsVec, std::size_t topIndex, std::size_t subIndex, log::CallSite loc) {
        using namespace std::string_view_literals;
        constexpr std::string_view which = (direction == PortDirection::INPUT ? "Input"sv : "Output"sv);
        initDynamicPorts();

        if (topIndex >= portsVec.size()) {
            return std::unexpected(Error(gr::format("dynamic{}Port(index: {}, subIndex: {}) - specified topIndex {} is out of range [0, {}]", which, topIndex, subIndex, topIndex, portsVec.size()), loc));
        }
        auto& entry = portsVec.at(topIndex);

        if (auto* collection = std::get_if<NamedPortCollection>(&entry)) {
            if (subIndex == meta::invalid_index) {
                return std::unexpected(Error(gr::format("invalid_argument: dynamic{}Port(index: {}, subIndex: {}) - Need to specify the index in the port collection for {} in {}", which, topIndex, subIndex, collection->name, uniqueName()), loc));
            }
            if (subIndex >= collection->ports.size()) {
                return std::unexpected(Error(gr::format("out_of_range: dynamic{}Port(index: {}, subIndex: {}) - sub-index out of range for {} (size={})", which, topIndex, subIndex, collection->name, collection->ports.size()), loc));
            }
            return &collection->ports[subIndex];
        }

        auto* single = std::get_if<gr::DynamicPort>(&entry);
        if (!single) {
            return std::unexpected(Error("variant construction failed", loc));
        }

        if (subIndex != meta::invalid_index) {
            return std::unexpected(Error(gr::format("invalid_argument: dynamic{}Port(index: {}, subIndex: {}) - specified sub-index for a normal port {}", which, topIndex, subIndex, single->metaInfo.name), loc));
        }
        return single;
    }

public:
    BlockModel(const BlockModel&)             = delete;
    BlockModel& operator=(const BlockModel&)  = delete;
    BlockModel(BlockModel&& other)            = delete;
    BlockModel& operator=(BlockModel&& other) = delete;

    void initDynamicPorts() const {
        std::lock_guard lock(_dynamicPortsInitLock);
        _dynamicPortsLoader();
    }

    MsgPortInBuiltin*  msgIn;
    MsgPortOutBuiltin* msgOut;

    static std::string portName(const DynamicPortOrCollection& portOrCollection) {
        if (auto* port = std::get_if<gr::DynamicPort>(&portOrCollection)) {
            return std::string(port->metaInfo.name);
        } else {
            return std::string(std::get<NamedPortCollection>(portOrCollection).name);
        }
    }

    [[nodiscard]] virtual std::span<std::shared_ptr<BlockModel>>       blocks() noexcept       = 0;
    [[nodiscard]] virtual std::span<const std::shared_ptr<BlockModel>> blocks() const noexcept = 0;
    [[nodiscard]] virtual std::span<Edge>                              edges() noexcept        = 0;
    [[nodiscard]] virtual std::span<const Edge>                        edges() const noexcept  = 0;

    DynamicPorts& dynamicInputPorts() {
        initDynamicPorts();
        return _dynamicInputPorts;
    }
    DynamicPorts& dynamicOutputPorts() {
        initDynamicPorts();
        return _dynamicOutputPorts;
    }

    [[nodiscard]] std::expected<gr::DynamicPort*, Error> dynamicInputPort(std::size_t index, std::size_t subIndex = meta::invalid_index, log::CallSite loc = {}) { return dynamicPortByIndexImpl<PortDirection::INPUT>(_dynamicInputPorts, index, subIndex, std::move(loc)); }
    [[nodiscard]] std::expected<gr::DynamicPort*, Error> dynamicOutputPort(std::size_t index, std::size_t subIndex = meta::invalid_index, log::CallSite loc = {}) { return dynamicPortByIndexImpl<PortDirection::OUTPUT>(_dynamicOutputPorts, index, subIndex, std::move(loc)); }

    [[nodiscard]] std::expected<gr::DynamicPort*, Error> dynamicInputPort(PortDefinition definition, log::CallSite location = {}) {
        if (auto* idx = std::get_if<PortDefinition::IndexBased>(&definition.definition)) {
            return dynamicInputPort(idx->topLevel, idx->subIndex, location);
        } else {
            auto& str = std::get<PortDefinition::StringBased>(definition.definition);
            return dynamicPortFromName(_dynamicInputPorts, std::string_view(str.name), location);
        }
    }

    [[nodiscard]] std::expected<gr::DynamicPort*, Error> dynamicOutputPort(PortDefinition definition, log::CallSite location = {}) {
        if (auto* idx = std::get_if<PortDefinition::IndexBased>(&definition.definition)) {
            return dynamicOutputPort(idx->topLevel, idx->subIndex, location);
        } else {
            auto& str = std::get<PortDefinition::StringBased>(definition.definition);
            return dynamicPortFromName(_dynamicOutputPorts, std::string_view(str.name), location);
        }
    }

    [[nodiscard]] std::size_t dynamicInputPortsSize(std::size_t parentIndex = meta::invalid_index) const {
        initDynamicPorts();
        if (parentIndex == meta::invalid_index) {
            return _dynamicInputPorts.size();
        } else {
            if (auto* portCollection = std::get_if<NamedPortCollection>(&_dynamicInputPorts.at(parentIndex))) {
                return portCollection->ports.size();
            } else {
                return meta::invalid_index;
            }
        }
    }

    [[nodiscard]] std::size_t dynamicOutputPortsSize(std::size_t parentIndex = meta::invalid_index) const {
        initDynamicPorts();
        if (parentIndex == meta::invalid_index) {
            return _dynamicOutputPorts.size();
        } else {
            if (auto* portCollection = std::get_if<NamedPortCollection>(&_dynamicOutputPorts.at(parentIndex))) {
                return portCollection->ports.size();
            } else {
                return meta::invalid_index;
            }
        }
    }

    std::expected<std::size_t, Error> dynamicInputPortIndex(const std::string& name, log::CallSite location = {}) const {
        initDynamicPorts();
        for (std::size_t i = 0UZ; i < _dynamicInputPorts.size(); ++i) {
            if (auto* portCollection = std::get_if<NamedPortCollection>(&_dynamicInputPorts.at(i))) {
                if (portCollection->name == name) {
                    return i;
                }
            } else if (auto* port = std::get_if<gr::DynamicPort>(&_dynamicInputPorts.at(i))) {
                if (port->metaInfo.name == name) {
                    return i;
                }
            }
        }

        return std::unexpected(Error(gr::format("Port {} does not exist", name), location));
    }

    std::expected<std::size_t, Error> dynamicOutputPortIndex(const std::string& name, log::CallSite location = {}) const {
        initDynamicPorts();
        for (std::size_t i = 0UZ; i < _dynamicOutputPorts.size(); ++i) {
            if (auto* portCollection = std::get_if<NamedPortCollection>(&_dynamicOutputPorts.at(i))) {
                if (portCollection->name == name) {
                    return i;
                }
            } else if (auto* port = std::get_if<gr::DynamicPort>(&_dynamicOutputPorts.at(i))) {
                if (port->metaInfo.name == name) {
                    return i;
                }
            }
        }

        return std::unexpected(Error(gr::format("Port {} does not exist", name), location));
    }

    virtual ~BlockModel() = default;

    /**
     * @brief to be called by scheduler->graph to initialise block
     */
    virtual void init(std::shared_ptr<gr::Sequence> progress, std::string_view ioThreadPool) noexcept = 0;

    /**
     * @brief returns scheduling hint that invoking the work(...) function may block on IO or system-calls
     */
    [[nodiscard]] virtual constexpr bool isBlocking() const noexcept = 0;

    /**
     * @brief change Block state (N.B. IDLE, INITIALISED, RUNNING, REQUESTED_STOP, REQUESTED_PAUSE, STOPPED, PAUSED, ERROR)
     * See enum description for details.
     */
    [[nodiscard]] virtual std::expected<void, Error> changeStateTo(lifecycle::State newState) noexcept = 0;

    /**
     * @brief Block state (N.B. IDLE, INITIALISED, RUNNING, REQUESTED_STOP, REQUESTED_PAUSE, STOPPED, PAUSED, ERROR)
     * See enum description for details.
     */
    [[nodiscard]] virtual lifecycle::State state() const noexcept = 0;

    /**
     * @brief user defined name
     */
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

    /**
     * @brief the type of the node as a string
     */
    [[nodiscard]] virtual std::string_view typeName() const noexcept = 0;

    /**
     * @brief user-defined name
     * N.B. may not be unique -> ::uniqueName
     */
    virtual void setName(std::string name) noexcept = 0;

    /**
     * @brief used to store non-graph-processing information like UI block position etc.
     */
    [[nodiscard]] virtual property_map& uiConstraints() noexcept = 0;

    [[nodiscard]] virtual const property_map& uiConstraints() const noexcept = 0;

    /**
     * @brief process-wide unique name
     * N.B. can be used to disambiguate in case user provided the same 'name()' for several blocks.
     */
    [[nodiscard]] virtual std::string_view uniqueName() const noexcept = 0;

    [[nodiscard]] virtual SettingsBase& settings() noexcept = 0;

    [[nodiscard]] virtual const SettingsBase& settings() const noexcept = 0;

    /// Where the scheduler parks the context it resolved for this block, so that handing it to every `work()` call
    /// costs a pointer read rather than a registry lookup. It stands for the whole run, and defaults to the host so
    /// that a block driven directly -- by a test or a benchmark -- is callable with no scheduler at all.
    device::DeviceContext* _computeBackend = std::addressof(device::hostBackend());

    [[nodiscard]] device::DeviceContext& computeBackend() const noexcept { return *_computeBackend; }

    /// The backend is the caller's to keep alive for the call, and carries whatever specialisation, chunking and
    /// device state the scheduler decided for this block. It is passed rather than defaulted here on purpose: a
    /// default argument on a virtual is taken from the static type of the call, so a default here and a different
    /// one on the concrete block would let the same call select different backends through different references.
    [[nodiscard]] virtual work::Result work(std::size_t requestedWork, device::DeviceContext& computeBackend) noexcept = 0;

    [[nodiscard]] virtual work::Status draw(const property_map& config = {}) noexcept = 0;

    [[nodiscard]] virtual block::Category blockCategory() const noexcept { return block::Category::NormalBlock; }

    virtual void processScheduledMessages() noexcept = 0;

    virtual void houseKeeping(HouseKeepPolicy /*policy*/ = HouseKeepPolicy::Normal, HouseKeepDepth /*depth*/ = HouseKeepDepth::Deep) noexcept {}

    [[nodiscard]] virtual UICategory uiCategory() const noexcept { return UICategory::None; }

    // port and sample information
    /**
     * @brief returns the input_chunk_size to output_chunk_size ratio for the block
     */
    [[nodiscard]] virtual gr::Ratio resamplingRatio() const noexcept = 0;

    /**
     * @brief returns the input stride
     */
    [[nodiscard]] virtual gr::Size_t stride() const noexcept = 0;

    /**
     * @brief Bit-mask description of each *input* stream port.
     * @see gr::port::BitMask -> enum class : uint8_t { None = 0U, Input = 1, Stream = 2, Synchronous = 4, Optional = 8, Connected = 16 };
     */
    [[nodiscard]] virtual std::span<const gr::port::BitMask> blockInputTypes() noexcept = 0;

    /**
     * @brief Bit-mask description of each *output* stream port.
     * @see gr::port::BitMask -> enum class : uint8_t { None = 0U, Input = 1, Stream = 2, Synchronous = 4, Optional = 8, Connected = 16 };
     */
    [[nodiscard]] virtual std::span<const gr::port::BitMask> blockOutputTypes() noexcept = 0;

    /**
     * @brief currently available/readable samples per input port.
     * @param reset  if true, forces a fresh read from the ports.
     */
    [[nodiscard]] virtual std::span<const std::size_t> availableInputSamples(bool reset = false) noexcept = 0;

    /**
     * @brief currently available/writeable samples per output port.
     * @param reset  if true, forces a fresh read from the ports.
     */
    [[nodiscard]] virtual std::span<const std::size_t> availableOutputSamples(bool reset = false) noexcept = 0;

    [[nodiscard]] virtual std::span<const std::size_t> minInputRequirements() noexcept  = 0;
    [[nodiscard]] virtual std::span<const std::size_t> maxInputRequirements() noexcept  = 0;
    [[nodiscard]] virtual std::span<const std::size_t> minOutputRequirements() noexcept = 0;
    [[nodiscard]] virtual std::span<const std::size_t> maxOutputRequirements() noexcept = 0;

    [[nodiscard]] virtual bool hasAsyncInputPorts() noexcept  = 0;
    [[nodiscard]] virtual bool hasAsyncOutputPorts() noexcept = 0;

    [[nodiscard]] virtual std::vector<gr::PortMetaInfo> inputMetaInfos(bool reset = true) noexcept  = 0;
    [[nodiscard]] virtual std::vector<gr::PortMetaInfo> outputMetaInfos(bool reset = true) noexcept = 0;

    /**
     * @brief primes/injects dedicated number of samples into input port
     * @param portIdx port index [0, blockInputTypes().size()[
     * @param nSamples number of samples to be primed/injected
     * @return number of samples actually primed (may be < count) or an Error.
     * @pre no work() of this block runs concurrently: before the start, or under the scheduler's work quiescence
     */
    [[nodiscard]] virtual std::expected<std::size_t, gr::Error> primeInputPort(std::size_t portIdx, std::size_t nSamples, log::CallSite loc = {}) noexcept = 0;

    [[nodiscard]] virtual void* raw() noexcept = 0;

    // Common interface between managed and unmanaged graphs
    [[nodiscard]] virtual gr::Graph*       graph() noexcept               = 0;
    [[nodiscard]] virtual gr::property_map exportedInputPorts() noexcept  = 0;
    [[nodiscard]] virtual gr::property_map exportedOutputPorts() noexcept = 0;

    [[nodiscard]] virtual std::expected<void, Error> exportPort(bool exportFlag, std::string_view uniqueBlockName, PortDirection portDirection, std::string_view portName, std::string_view exportedName, log::CallSite location = {}) noexcept = 0;

    // New virtuals are appended at the end of the virtual list on purpose: mid-list insertion shifts every
    // downstream index and crashes shared-library callers (libgnuradio-blocklib-core) compiled against the
    // prior layout (lesson from the DynamicPort vtable trap during the zero-cap-Port commit).
    [[nodiscard]] virtual ResourceProfile resources() const noexcept = 0;
    // non-null iff a scheduler wrapper; RTTI-free access to the SchedulerModel base (twin of graph())
    [[nodiscard]] virtual SchedulerModel* asSchedulerModel() noexcept { return nullptr; }
    // appended LAST per the vtable-ABI note above: an explicitly-placed block's resource override (all-nullptr ⇒ none)
    [[nodiscard]] virtual ResourceProfile explicitResources() const noexcept { return {}; }
    /// Commit whatever is staged, now, rather than at this block's own next `work()`. A group that wants one
    /// settings change to land on the same chunk for every member has to do it for all of them before any of them
    /// runs; a block applying its own at the top of its own `work()` puts the change on a different chunk per member.
    /// Appended after `explicitResources()` for the same vtable-ABI reason.
    virtual void applyStagedSettings() noexcept = 0;
    /// Virtual because the block itself needs this before it starts, not merely before its first `work()`: starting
    /// is when residency is decided, so the wrapper records the choice for the call and passes it down as well.
    /// Appended last, per the vtable-ABI note above.
    virtual void setComputeBackend(device::DeviceContext& backend) noexcept { _computeBackend = std::addressof(backend); }
    /// Whether the wrapped block type could reach a device at all, asked while the edges are still being sized --
    /// before any block has decided its residency. Appended last, per the vtable-ABI note above.
    [[nodiscard]] virtual bool offersDevicePath() const noexcept { return true; }
    /// Appended last, per the vtable-ABI note above.
    virtual void isolateAfterError() noexcept { std::ignore = changeStateTo(lifecycle::State::REQUESTED_STOP); }
    /// Appended last, per the vtable-ABI note above.
    [[nodiscard]] virtual bool stoppedForLackOfReaders() const noexcept { return false; }
    /// Points this block, every block nested in it and every nested scheduler at the one counter the root scheduler's workers wait on;
    /// writes nothing already pointing there, so a running block's own threads never see the pointer change. Appended last, per the vtable-ABI note above.
    virtual void shareProgress(const std::shared_ptr<gr::Sequence>& schedulerProgress) noexcept = 0;
    /// sizes the port list `name` to `n` ports, as connecting an edge past its end does; the caller holds the block still. Appended last, per the vtable-ABI note above.
    [[nodiscard]] virtual std::expected<void, Error> resizePortList(std::string_view name, std::size_t n) = 0;
};

namespace serialization_fields {
using namespace std::string_view_literals;
using namespace std::string_literals;

constexpr auto kBlockId         = "id"sv;
constexpr auto kBlockName       = "name"sv;
constexpr auto kBlockUniqueName = "unique_name"sv;
constexpr auto kBlockParameters = "parameters"sv;

constexpr auto kBlockInputPorts  = "input_ports"sv;
constexpr auto kBlockOutputPorts = "output_ports"sv;
constexpr auto kBlockEdges       = "edges"sv;

constexpr auto kEdgeSourceBlock      = "source_block"sv;
constexpr auto kEdgeSourcePort       = "source_port"sv;
constexpr auto kEdgeDestinationBlock = "destination_block"sv;
constexpr auto kEdgeDestinationPort  = "destination_port"sv;

constexpr auto kEdgeWeight        = "weight"sv;
constexpr auto kEdgeMinBufferSize = "min_buffer_size"sv;
constexpr auto kEdgeName          = "edge_name"sv;

} // namespace serialization_fields

inline DynamicPort* Edge::sourcePort() const { return _sourceBlock->dynamicOutputPort(_sourcePortDefinition).value_or(nullptr); }
inline DynamicPort* Edge::destinationPort() const { return _destinationBlock->dynamicInputPort(_destinationPortDefinition).value_or(nullptr); }

inline bool Edge::hasSameSourcePort(const Edge& other) const {
    if (sourceBlock() != other.sourceBlock()) {
        return false;
    }
    const DynamicPort* port = sourcePort();
    return port != nullptr ? port == other.sourcePort() : _sourcePortDefinition.definition == other._sourcePortDefinition.definition; // a port not found compares as spelled
}

inline bool Edge::operator==(const Edge& other) const {
    if (!hasSameSourcePort(other) || destinationBlock() != other.destinationBlock()) {
        return false;
    }
    const DynamicPort* port = destinationPort();
    return port != nullptr ? port == other.destinationPort() : _destinationPortDefinition.definition == other._destinationPortDefinition.definition;
}

inline std::size_t Edge::nReaders() const {
    const DynamicPort* port = _state == EdgeState::Connected ? sourcePort() : nullptr;
    return port ? port->nReaders() : -1UZ;
}
inline std::size_t Edge::nWriters() const {
    const DynamicPort* port = _state == EdgeState::Connected ? destinationPort() : nullptr;
    return port ? port->nWriters() : -1UZ;
}

property_map serializeEdge(const auto& edge) {
    using namespace std::string_literals;
    property_map result;
    auto         serializePortDefinition = [&](std::string_view key, const PortDefinition& portDefinition) {
        if (const auto* _definition = std::get_if<PortDefinition::IndexBased>(&portDefinition.definition)) {
            const auto& definition = *_definition;
            result.emplace(std::string(key) + ".top_level", static_cast<gr::Size_t>(definition.topLevel));
            result.emplace(std::string(key) + ".sub_index", static_cast<gr::Size_t>(definition.subIndex));

        } else {
            const auto& definition = std::get<PortDefinition::StringBased>(portDefinition.definition);
            result.emplace(key, definition.name);
        }
    };

    result.emplace(serialization_fields::kEdgeSourceBlock, std::string(edge.sourceBlock()->uniqueName()));
    serializePortDefinition(serialization_fields::kEdgeSourcePort, edge.sourcePortDefinition());
    result.emplace(serialization_fields::kEdgeDestinationBlock, std::string(edge.destinationBlock()->uniqueName()));
    serializePortDefinition(serialization_fields::kEdgeDestinationPort, edge.destinationPortDefinition());

    result.emplace(serialization_fields::kEdgeWeight, edge.weight());
    result.emplace(serialization_fields::kEdgeMinBufferSize, static_cast<gr::Size_t>(edge.minBufferSize()));
    result.emplace(serialization_fields::kEdgeName, std::string(edge.name()));

    result.emplace("buffer_size", static_cast<gr::Size_t>(edge.bufferSize()));
    result.emplace("edge_state", std::string(gr::meta::enumName(edge.state()).value_or("")));
    result.emplace("n_readers", static_cast<gr::Size_t>(edge.nReaders()));
    result.emplace("n_writers", static_cast<gr::Size_t>(edge.nWriters()));
    result.emplace("type", std::string(gr::meta::enumName(edge.edgeType()).value_or("")));

    return result;
}

namespace BlockSerializationFlags {
enum Flags : int {
    Data              = 1,  //
    StaticData        = 2,  //
    Ports             = 4,  //
    Settings          = 8,  //
    Children          = 16, //
    TagDrivenSettings = 64,
    All               = 0xFF,
    SavedGraph        = All & ~(TagDrivenSettings | Ports) // what a graph file holds: the ports follow from the block's type and settings
};
}

struct BlockRegistry;

/// the process-wide registry; the one declaration, here because the headers that only use a registry include this one and not `BlockRegistry.hpp`
GNURADIO_EXPORT
BlockRegistry& globalBlockRegistry(std::source_location location = std::source_location::current());

property_map serializeBlockImpl(const std::shared_ptr<BlockModel>& block, int flags, const BlockRegistry& registry);
property_map serializeBlock(const std::shared_ptr<BlockModel>& block, int flags, const BlockRegistry& registry = globalBlockRegistry());

namespace detail {
template<typename T, typename... Ts>
constexpr bool contains_type = (std::is_same_v<T, Ts> || ...);
}

template<BlockLike T, typename Ownership = std::true_type>
class BlockWrapper : public BlockModel {
    static constexpr bool kOwning = Ownership::value;

protected:
    static_assert(std::is_same_v<T, std::remove_reference_t<T>>);
    std::conditional_t<kOwning, T, T*> _block;
    std::string_view                   _type_name = gr::meta::type_name<T>(); // points to static consteval storage

    void initMessagePorts() {
        msgIn  = std::addressof(blockRef().msgIn);
        msgOut = std::addressof(blockRef().msgOut);
    }

    void dynamicPortsLoader() {
        auto processPort = []<typename TPort>(auto& where, TPort& port) -> auto& {
            where.push_back(gr::DynamicPort(port, DynamicPort::non_owned_reference_tag{}));
            return where.back();
        };

        using TBlock = std::remove_cvref_t<decltype(blockRef())>;
        if constexpr (TBlock::blockCategory == block::Category::NormalBlock) {
            if (!_dynamicInputPorts.empty() || !_dynamicOutputPorts.empty()) {
                bool listMoved      = false;
                auto checkListMoved = [this, &listMoved]<gr::detail::PortDescription CurrentPortType>(const DynamicPorts& loaded, auto index, CurrentPortType*) noexcept {
                    if constexpr (CurrentPortType::kIsDynamicCollection) {
                        const auto&                live       = CurrentPortType::getPortObject(blockRef());
                        const NamedPortCollection& collection = std::get<NamedPortCollection>(loaded[index]);
                        listMoved                             = listMoved || collection.source != live.data() || collection.ports.size() != live.size();
                    }
                };
                traits::block::all_input_ports<TBlock>::for_each(checkListMoved, _dynamicInputPorts);
                traits::block::all_output_ports<TBlock>::for_each(checkListMoved, _dynamicOutputPorts);
                if (!listMoved) {
                    return;
                }
                _dynamicInputPorts.clear();
                _dynamicOutputPorts.clear();
            }
            auto registerPort = [this, processPort]<gr::detail::PortDescription CurrentPortType>(DynamicPorts& where, auto, CurrentPortType*) noexcept {
                constexpr std::string_view portName = CurrentPortType::Name.view(); // NamedPortCollection::name is a view: it must outlive this scope
                if constexpr (CurrentPortType::kIsDynamicCollection || CurrentPortType::kIsStaticCollection) {
                    auto&               collection = CurrentPortType::getPortObject(blockRef());
                    NamedPortCollection result;
                    result.name   = portName;
                    result.source = std::ranges::data(collection);
                    for (auto& port : collection) {
                        port.metaInfo.name = portName;
                        processPort(result.ports, port);
                    }
                    where.push_back(std::move(result));
                } else {
                    auto& port         = CurrentPortType::getPortObject(blockRef());
                    port.metaInfo.name = portName;
                    processPort(where, port);
                }
            };

            traits::block::all_input_ports<TBlock>::for_each(registerPort, _dynamicInputPorts);
            traits::block::all_output_ports<TBlock>::for_each(registerPort, _dynamicOutputPorts);
        }
    }

    static void blockWrapperDynamicPortsLoader(BlockModel* base) {
        auto* wrapper = static_cast<BlockWrapper*>(base);
        wrapper->dynamicPortsLoader();
    }

public:
    explicit BlockWrapper(gr::property_map initParameter = {})
    requires(kOwning && std::is_constructible_v<T, property_map>)
        : _block(std::move(initParameter)) {
        initMessagePorts();
        _dynamicPortsLoader.fn       = &BlockWrapper::blockWrapperDynamicPortsLoader;
        _dynamicPortsLoader.instance = this;
    }

    explicit BlockWrapper(T&& original)
    requires kOwning
        : _block(std::move(original)) {
        initMessagePorts();
        _dynamicPortsLoader.fn       = &BlockWrapper::blockWrapperDynamicPortsLoader;
        _dynamicPortsLoader.instance = this;
    }

    explicit BlockWrapper(T& ref)
    requires(!kOwning)
        : _block(std::addressof(ref)) {
        initMessagePorts();
        _dynamicPortsLoader.fn       = &BlockWrapper::blockWrapperDynamicPortsLoader;
        _dynamicPortsLoader.instance = this;
    }

    BlockWrapper(const BlockWrapper& other)            = delete;
    BlockWrapper(BlockWrapper&& other)                 = delete;
    BlockWrapper& operator=(const BlockWrapper& other) = delete;
    BlockWrapper& operator=(BlockWrapper&& other)      = delete;
    ~BlockWrapper() override                           = default;

    void init(std::shared_ptr<gr::Sequence> progress, std::string_view ioThreadPool = gr::thread_pool::kDefaultIoPoolId) noexcept override {
        if constexpr (requires { blockRef().init(progress, ioThreadPool); }) {
            if (auto initialised = blockRef().invokeCatchingExceptions([&] { blockRef().init(progress, ioThreadPool); }); !initialised) [[unlikely]] {
                gr::log::error("Block '{}': init() failed: {}", uniqueName(), initialised.error().message);
                std::ignore = blockRef().changeStateTo(lifecycle::State::ERROR);
            }
        }
    }

    [[nodiscard]] constexpr const auto& blockRef() const noexcept {
        if constexpr (requires { *_block; }) {
            return *_block;
        } else {
            return _block;
        }
    }

    [[nodiscard]] constexpr auto& blockRef() noexcept {
        if constexpr (requires { *_block; }) {
            return *_block;
        } else {
            return _block;
        }
    }

    void setComputeBackend(device::DeviceContext& backend) noexcept override {
        BlockModel::setComputeBackend(backend);
        if constexpr (requires { blockRef().setComputeBackend(backend); }) {
            blockRef().setComputeBackend(backend);
        }
    }

    [[nodiscard]] constexpr work::Result work(std::size_t requestedWork, device::DeviceContext& computeBackend) noexcept override {
        if constexpr (noexcept(blockRef().work(requestedWork, computeBackend))) {
            return blockRef().work(requestedWork, computeBackend);
        } else {
            work::Result result{.requested_work = requestedWork, .performed_work = 0UZ, .status = work::Status::ERROR};
            blockRef().invokeUserProvidedFunction("work()", [&] { result = blockRef().work(requestedWork, computeBackend); });
            return result;
        }
    }

    constexpr work::Status draw(const property_map& config = {}) noexcept override {
        if constexpr (requires { blockRef().draw(config); }) {
            work::Status status = work::Status::ERROR;
            blockRef().invokeUserProvidedFunction("draw()", [&] { status = blockRef().draw(config); });
            return status;
        }
        return work::Status::ERROR;
    }

    [[nodiscard]] block::Category blockCategory() const noexcept override { return T::blockCategory; }

    [[nodiscard]] UICategory uiCategory() const noexcept override { return T::DrawableControl::kCategory; }

    [[nodiscard]] gr::Ratio  resamplingRatio() const noexcept override { return {static_cast<std::int32_t>(blockRef().input_chunk_size), static_cast<std::int32_t>(blockRef().output_chunk_size)}; }
    [[nodiscard]] gr::Size_t stride() const noexcept override { return blockRef().stride; }

    [[nodiscard]] std::span<const port::BitMask> blockInputTypes() noexcept override { return blockRef().inputStreamCache.types(); }
    [[nodiscard]] std::span<const port::BitMask> blockOutputTypes() noexcept override { return blockRef().outputStreamCache.types(); }
    [[nodiscard]] std::span<const std::size_t>   availableInputSamples(bool reset = false) noexcept override { return blockRef().inputStreamCache.availableSamples(reset); }
    [[nodiscard]] std::span<const std::size_t>   availableOutputSamples(bool reset = false) noexcept override { return blockRef().outputStreamCache.availableSamples(reset); }
    [[nodiscard]] std::span<const std::size_t>   minInputRequirements() noexcept override { return blockRef().inputStreamCache.minSamples(); }
    [[nodiscard]] std::span<const std::size_t>   maxInputRequirements() noexcept override { return blockRef().inputStreamCache.maxSamples(); }
    [[nodiscard]] std::span<const std::size_t>   minOutputRequirements() noexcept override { return blockRef().outputStreamCache.minSamples(); }
    [[nodiscard]] std::span<const std::size_t>   maxOutputRequirements() noexcept override { return blockRef().outputStreamCache.maxSamples(); }
    [[nodiscard]] bool                           hasAsyncInputPorts() noexcept override { return blockRef().inputStreamCache.hasASyncAvailable(); }
    [[nodiscard]] bool                           hasAsyncOutputPorts() noexcept override { return blockRef().outputStreamCache.hasASyncAvailable(); }
    [[nodiscard]] std::vector<gr::PortMetaInfo>  inputMetaInfos(bool reset = true) noexcept override { return blockRef().inputStreamCache.metaInfos(reset); }
    [[nodiscard]] std::vector<gr::PortMetaInfo>  outputMetaInfos(bool reset = true) noexcept override { return blockRef().outputStreamCache.metaInfos(reset); }

    [[nodiscard]] std::expected<std::size_t, gr::Error> primeInputPort(std::size_t portIdx, std::size_t nSamples, log::CallSite loc = {}) noexcept override { return blockRef().inputStreamCache.primePort(portIdx, nSamples, loc); }

    void processScheduledMessages() noexcept override {
        blockRef().invokeUserProvidedFunction("processScheduledMessages()", [this] { blockRef().processScheduledMessages(); });
    }

    void houseKeeping(HouseKeepPolicy policy = HouseKeepPolicy::Normal, HouseKeepDepth depth = HouseKeepDepth::Deep) noexcept override { blockRef().houseKeeping(policy, depth); }

    // For blocks that contain nested blocks (Graphs, Schedulers)
    [[nodiscard]] std::span<std::shared_ptr<BlockModel>> blocks() noexcept override {
        if constexpr (requires { blockRef().blocks(); }) {
            return blockRef().blocks();
        } else {
            return {};
        }
    }

    [[nodiscard]] std::span<const std::shared_ptr<BlockModel>> blocks() const noexcept override {
        if constexpr (requires { blockRef().blocks(); }) {
            return blockRef().blocks();
        } else {
            return {};
        }
    }

    // For blocks that contain nested blocks (Graphs, Schedulers)
    [[nodiscard]] std::span<Edge> edges() noexcept override {
        if constexpr (requires { blockRef().edges(); }) {
            return blockRef().edges();
        } else {
            return {};
        }
    }

    [[nodiscard]] std::span<const Edge> edges() const noexcept override {
        if constexpr (requires { blockRef().edges(); }) {
            return blockRef().edges();
        } else {
            return {};
        }
    }

    [[nodiscard]] constexpr bool isBlocking() const noexcept override { return blockRef().isBlocking(); }

    [[nodiscard]] std::expected<void, Error> changeStateTo(lifecycle::State newState) noexcept override { return blockRef().changeStateTo(newState); }
    [[nodiscard]] lifecycle::State           state() const noexcept override { return blockRef().state(); }
    [[nodiscard]] std::string_view           name() const noexcept override { return blockRef().name; }
    void                                     setName(std::string name) noexcept override { blockRef().name = std::move(name); }
    [[nodiscard]] std::string_view           typeName() const noexcept override { return _type_name; }
    [[nodiscard]] property_map&              uiConstraints() noexcept override { return blockRef().ui_constraints; }
    [[nodiscard]] const property_map&        uiConstraints() const noexcept override { return blockRef().ui_constraints; }
    [[nodiscard]] std::string_view           uniqueName() const noexcept override { return blockRef().unique_name; }
    [[nodiscard]] SettingsBase&              settings() noexcept override { return blockRef().settings(); }
    [[nodiscard]] const SettingsBase&        settings() const noexcept override { return blockRef().settings(); }
    void                                     applyStagedSettings() noexcept override { blockRef().applyChangedSettings(); }
    [[nodiscard]] void*                      raw() noexcept override { return std::addressof(blockRef()); }

    // Common interface between managed and unmanaged graphs
    [[nodiscard]] gr::Graph*                 graph() noexcept override { return nullptr; }
    [[nodiscard]] gr::property_map           exportedInputPorts() noexcept override { return gr::property_map{}; }
    [[nodiscard]] gr::property_map           exportedOutputPorts() noexcept override { return gr::property_map{}; }
    [[nodiscard]] std::expected<void, Error> exportPort(bool, std::string_view, PortDirection, std::string_view, std::string_view, log::CallSite = {}) noexcept override { return {}; }

    [[nodiscard]] ResourceProfile resources() const noexcept override { return blockRef().resources(); }
    [[nodiscard]] ResourceProfile explicitResources() const noexcept override { return blockRef().explicitResources(); }
    [[nodiscard]] bool            offersDevicePath() const noexcept override { return std::remove_cvref_t<decltype(blockRef())>::offersDevicePath(); }

    void isolateAfterError() noexcept override {
        blockRef().emitErrorMessage("isolateAfterError()", gr::Error(gr::format("{} stopped after its work() failed; its downstream branch ends", blockRef().name.value)));
        std::ignore = blockRef().changeStateTo(lifecycle::State::REQUESTED_STOP);
        blockRef().publishEoS();
    }

    [[nodiscard]] bool stoppedForLackOfReaders() const noexcept override { return blockRef()._stoppedForLackOfReaders; }

    void shareProgress(const std::shared_ptr<gr::Sequence>& schedulerProgress) noexcept override {
        if constexpr (requires { blockRef().shareProgress(schedulerProgress); }) { // a graph, region or scheduler also re-points what it holds
            blockRef().shareProgress(schedulerProgress);
        } else if (blockRef().progress != schedulerProgress) {
            blockRef().progress = schedulerProgress;
        }
    }

    [[nodiscard]] std::expected<void, Error> resizePortList(std::string_view name, std::size_t n) override { return blockRef().resizePortList(name, n); }
};

namespace detail {
[[nodiscard]] constexpr inline std::pair<std::string_view, std::size_t> portBaseNameAndOffset(std::string_view portName, const gr::PortDefinition& portDefinition) noexcept {
    // split "name#n" -> { "name", n }, else { "name", nullopt }
    constexpr auto splitPortNameAtHash = [](std::string_view s) -> std::pair<std::string_view, std::optional<std::size_t>> {
        const auto hash = std::ranges::find(s, '#');
        const auto head = s.substr(0UZ, static_cast<std::size_t>(hash - s.begin()));
        if (hash == s.end()) {
            return {head, std::nullopt};
        }
        const auto tail = s.substr(head.size() + 1UZ);

        std::size_t v{};
        const char* first = std::to_address(tail.cbegin());
        const char* last  = std::to_address(tail.cend());
        if (auto [ptr, ec] = std::from_chars(first, last, v); ec == std::errc{} && ptr == last) {
            return {head, v};
        }
        return {head, std::nullopt};
    };

    auto [baseName, idx]        = splitPortNameAtHash(portName);
    std::size_t localPortOffset = idx.value_or(0UZ);

    if (auto* d = std::get_if<gr::PortDefinition::IndexBased>(&portDefinition.definition)) {
        if (d->subIndex != gr::meta::invalid_index) {
            localPortOffset = d->subIndex;
        }
        return {baseName, localPortOffset};
    }

    if (const auto* d = std::get_if<gr::PortDefinition::StringBased>(&portDefinition.definition)) {
        auto [b2, idx2] = splitPortNameAtHash(d->name);

        if (std::ranges::find(d->name, '#') != d->name.end()) {
            if (idx2.has_value()) { // clean "#n"
                baseName        = b2;
                localPortOffset = *idx2;
            } else {
                baseName        = b2;
                localPortOffset = gr::meta::invalid_index; // found '#' but failed to parse tail (e.g. "in2#1 ", "in2#abc") -> poison offset
            }
            return {baseName, localPortOffset};
        }
        return {baseName, localPortOffset}; // no '#' in portName
    }
    return {baseName, localPortOffset}; // fallback
}
} // namespace detail

template<gr::PortDirection direction>
[[nodiscard]] std::expected<std::size_t, gr::Error> absolutePortIndex(const std::shared_ptr<gr::BlockModel>& block, const gr::PortDefinition& portDefinition, log::CallSite loc = {}) {
    constexpr bool        isInput            = direction == gr::PortDirection::INPUT;
    constexpr static auto portCollectionSize = [](const std::shared_ptr<gr::BlockModel>& b, std::size_t idx = gr::meta::invalid_index) -> std::size_t {
        if constexpr (isInput) {
            return b->dynamicInputPortsSize(idx);
        } else {
            return b->dynamicOutputPortsSize(idx);
        }
    };
    constexpr static auto countPortsPrior = [](const std::shared_ptr<gr::BlockModel>& b, std::size_t idx) -> std::expected<std::size_t, gr::Error> {
        const std::size_t nTopLevel = portCollectionSize(b);
        if (idx >= nTopLevel) {
            return std::unexpected(gr::Error(gr::format("Block '{}'({}) has no input port at index {} [0, {}]", b->name(), b->uniqueName(), idx, nTopLevel)));
        }
        std::size_t nPortsPrior = 0UZ;
        for (std::size_t i = 0UZ; i < idx; ++i) {
            std::size_t nPortsInCollection = 0UZ;
            if constexpr (isInput) {
                nPortsInCollection = b->dynamicInputPortsSize(i);
            } else {
                nPortsInCollection = b->dynamicOutputPortsSize(i);
            }
            const bool isNonCollectionPort = nPortsInCollection == gr::meta::invalid_index;
            nPortsPrior += isNonCollectionPort ? 1UZ : nPortsInCollection;
        }
        return nPortsPrior;
    };

    if (const auto* idx = std::get_if<gr::PortDefinition::IndexBased>(&portDefinition.definition)) {
        if (idx->subIndex != gr::meta::invalid_index) {
            if (idx->subIndex >= portCollectionSize(block, idx->topLevel)) {
                return std::unexpected(gr::Error(gr::format("Block '{}'({}) has no input port at index {} [0, {}]", block->name(), block->uniqueName(), idx->subIndex, portCollectionSize(block, idx->topLevel)), loc));
            }
            auto priorResult = countPortsPrior(block, idx->topLevel);
            if (!priorResult) {
                return std::unexpected(priorResult.error());
            }
            return priorResult.value() + idx->subIndex;
        }
        if (idx->topLevel == 0UZ) {
            return 0UZ;
        }
        return countPortsPrior(block, idx->topLevel);
    }

    if (const auto idx = std::get_if<gr::PortDefinition::StringBased>(&portDefinition.definition); idx) {
        auto portResult = isInput ? block->dynamicInputPort(std::string_view(idx->name), loc) : block->dynamicOutputPort(std::string_view(idx->name), loc);
        if (!portResult) {
            return std::unexpected(portResult.error());
        }
        const auto [baseName, portOffset] = detail::portBaseNameAndOffset(portResult.value()->metaInfo.name, portDefinition);
        auto baseIdxResult                = isInput ? block->dynamicInputPortIndex(std::string(baseName), loc) : block->dynamicOutputPortIndex(std::string(baseName), loc);
        if (!baseIdxResult) {
            return std::unexpected(baseIdxResult.error());
        }
        const std::size_t baseIdx = baseIdxResult.value();
        if (baseIdx == gr::meta::invalid_index) {
            return gr::meta::invalid_index;
        }
        if (portOffset >= portCollectionSize(block, baseIdx)) {
            return std::unexpected(gr::Error(gr::format("Block {} port offset {} out of bounds [0, {}]", block->uniqueName(), portOffset, portCollectionSize(block)), loc));
        }
        auto priorResult = countPortsPrior(block, baseIdx);
        if (!priorResult) {
            return std::unexpected(priorResult.error());
        }
        return priorResult.value() + portOffset;
    }

    return gr::meta::invalid_index;
}

inline void appendText(std::string& out, const PortDefinition& port) {
    if (const auto* index = std::get_if<PortDefinition::IndexBased>(&port.definition)) {
        appendText(out, index->topLevel);
        if (index->subIndex != meta::invalid_index) {
            out.push_back('#');
            appendText(out, index->subIndex);
        }
    } else {
        out.append(std::get<PortDefinition::StringBased>(port.definition).name);
    }
}

namespace detail {
inline void appendEdgeText(std::string& out, const Edge& edge, std::string_view source, std::string_view destination) {
    out.append(source).append("/");
    appendText(out, edge._sourcePortDefinition);
    gr::formatTo(out, " ⟶ (name: '{}', size: {:2}, weight: {:2}, state: {}) ⟶ {}/", edge._name, edge._minBufferSize, edge._weight, meta::enumName(edge._state).value_or(""), destination);
    appendText(out, edge._destinationPortDefinition);
}
} // namespace detail

inline void appendText(std::string& out, const Edge& edge) { detail::appendEdgeText(out, edge, edge._sourceBlock->name(), edge._destinationBlock->name()); }

} // namespace gr

template<>
struct std::formatter<gr::PortDefinition> {
    constexpr auto parse(std::format_parse_context& ctx) {
        return ctx.begin(); // no format-spec yet
    }

    template<typename FormatContext>
    auto format(const gr::PortDefinition& port, FormatContext& ctx) const {
        std::string text;
        gr::appendText(text, port);
        return std::ranges::copy(text, ctx.out()).out;
    }
};

template<>
struct std::formatter<gr::Edge> {
    char formatSpecifier = 's';

    constexpr auto parse(std::format_parse_context& ctx) {
        auto it = ctx.begin();
        if (it != ctx.end() && (*it == 's' || *it == 'l')) {
            formatSpecifier = *it++;
        } else if (it != ctx.end() && *it != '}') {
            gr::rejectFormatSpecifier("gr::Edge");
        }
        return it;
    }

    template<typename FormatContext>
    auto format(const gr::Edge& e, FormatContext& ctx) const {
        std::string text;
        if (formatSpecifier == 'l') {
            gr::detail::appendEdgeText(text, e, e._sourceBlock->uniqueName(), e._destinationBlock->uniqueName());
        } else {
            gr::appendText(text, e);
        }
        return std::ranges::copy(text, ctx.out()).out;
    }
};

#endif // GNURADIO_BLOCK_MODEL_HPP
