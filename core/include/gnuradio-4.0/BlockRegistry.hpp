#ifndef GNURADIO_BLOCK_REGISTRY_HPP
#define GNURADIO_BLOCK_REGISTRY_HPP

#include <expected>
#include <memory>
#include <string>
#include <string_view>

#include <gnuradio-4.0/config.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#include <gnuradio-4.0/BlockModel.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/SchedulerModel.hpp>

#include <gnuradio-4.0/Export.hpp>

/**
 *  namespace gr {
 *  template<typename T> struct AlgoImpl1 {};
 *  template<typename T> struct AlgoImpl2 {};
 *
 *  // register block with arbitrary NTTPs (here: 3UZ) and expand T in [float,double], U in [short, int, long, long long]
 *  GR_REGISTER_BLOCK(gr::basic::BlockN, ([T], [U], 3UZ), [ float, double ], [ short, int, long, long long ])
 *  // register block with arbitrary NTTPs (here: 4UZ) and expand T for [short], U for [short] only
 *  GR_REGISTER_BLOCK("CustomBlockNameN", gr::basic::BlockN, ([T], [U], 4UZ, gr::basic::AlgoImpl2<[T]>), [ short ], [ short ])
 *
 *  template<typename T, typename U, std::size_t N, typename Alog = AlgoImpl1<T>>
 *  struct BlockN : public gr::IBlock { ... };
 *
 *  } // namespace gr::basic
 *
 * other macro variants options:
 * GR_REGISTER_BLOCK("MyBlockName", gr::basic::Block1, ([T], [U]), [ float, double ], [int])
 * GR_REGISTER_BLOCK(gr::basic::Block0)
 * GR_REGISTER_BLOCK("blockN.hpp", gr::basic::BlockN, ([T],[U],3UZ,SomeAlgo<[T]>), [ short, int], [double])
 */
#define GR_REGISTER_BLOCK(...) /* Marker macro for parse_registrations */

namespace gr {

using namespace std::string_literals;
using namespace std::string_view_literals;

template<typename TModel, template<typename...> typename TWrapper>
class GeneralRegistry {
    using this_t  = GeneralRegistry<TModel, TWrapper>;
    using Factory = std::expected<TModel*, Error> (*)(const property_map&) noexcept;

    template<typename TBlock>
    static std::expected<TModel*, Error> defaultFactory(const property_map& params) noexcept {
        return new TWrapper<TBlock>(params);
    }

    struct TTypeHandler {
        std::string alias;
        Factory     createFunction = nullptr;
    };

    std::map<std::string, TTypeHandler, std::less<>> _blockTypeHandlers;

public:
    GeneralRegistry()                               = default;
    GeneralRegistry(const this_t& other)            = delete;
    GeneralRegistry& operator=(const this_t& other) = delete;

    GeneralRegistry(this_t&& other) noexcept : _blockTypeHandlers(std::exchange(other._blockTypeHandlers, {})) {}
    GeneralRegistry& operator=(this_t&& other) noexcept {
        auto tmp = std::move(other);
        std::swap(_blockTypeHandlers, tmp._blockTypeHandlers);
        return *this;
    }
    ~GeneralRegistry() = default;

    template<BlockLike TBlock>
    requires std::is_constructible_v<TBlock, property_map>
    bool insert(std::string_view alias = "", std::string_view aliasParameters = "") {
        return insert(gr::meta::type_name<TBlock>(), module::registeredName(alias, aliasParameters), &defaultFactory<TBlock>);
    }

#ifdef GR_ENABLE_BLOCK_REGISTRY
    bool insert(std::string_view typeName, std::string_view alias, Factory factory) {
        auto handler = TTypeHandler{.alias = std::string(alias), .createFunction = factory};

        auto resName = _blockTypeHandlers.insert_or_assign(std::string(typeName), handler);

        bool aliasInserted = false;
        if (!alias.empty()) {
            handler.alias.clear();
            _blockTypeHandlers[std::string(alias)] = handler;
            auto resAlias                          = _blockTypeHandlers.insert_or_assign(std::string(alias), handler);
            aliasInserted                          = resAlias.second;
        }

        return resName.second || aliasInserted;
    }
#else
    bool insert([[maybe_unused]] std::string_view typeName, [[maybe_unused]] std::string_view alias, [[maybe_unused]] Factory factory) {
        return false;
        // disables plugin system in favour of faster compile-times and when runtime or Python wrapping APIs are not requrired
        // e.g. for compile-time only flow-graphs or for CI runners
    }
#endif

    [[nodiscard]] std::unique_ptr<TModel> create(std::string_view blockName, property_map blockParams) const {
        if (auto blockIt = _blockTypeHandlers.find(blockName); blockIt != _blockTypeHandlers.end()) {
            auto created = blockIt->second.createFunction(blockParams);
            return created ? std::unique_ptr<TModel>(*created) : nullptr;
        }

        return nullptr;
    }

    [[nodiscard]] std::vector<std::string> keys() const {
        auto view = _blockTypeHandlers | std::views::keys;
        return {view.begin(), view.end()};
    }

    [[nodiscard]] bool contains(std::string_view blockName) const { return _blockTypeHandlers.contains(blockName); }

    std::string typeName(const std::shared_ptr<BlockModel>& block) {
        auto name = block->typeName();
        auto it   = _blockTypeHandlers.find(name);
        if (it != _blockTypeHandlers.end() && !it->second.alias.empty()) {
            return it->second.alias;
        }
        return std::string(name);
    }

    void merge(this_t& anotherRegistry) {
        if (this == std::addressof(anotherRegistry)) {
            return;
        }

        _blockTypeHandlers.insert(anotherRegistry._blockTypeHandlers.cbegin(), anotherRegistry._blockTypeHandlers.cend());
    }
};

class BlockRegistry : public GeneralRegistry<BlockModel, BlockWrapper> {
public:
    /// inserts every entry of every unit of `descriptor`; a refused ABI adds nothing and returns the checkAbi error unchanged
    [[nodiscard]] std::expected<void, Error> attach(const module::Descriptor& descriptor) noexcept {
        if (auto abi = module::checkAbi(descriptor); !abi) {
            return abi;
        }
        for (const std::span<const module::InstanceEntry> unit : static_cast<const module::Tables*>(descriptor.tables)->units) {
            for (const module::InstanceEntry& entry : unit) {
                insert(entry.typeName, entry.name, entry.create);
            }
        }
        return {};
    }

    friend BlockRegistry& globalBlockRegistry(std::source_location location);
};

class SchedulerRegistry : public GeneralRegistry<SchedulerModel, SchedulerWrapper> {
    friend SchedulerRegistry& globalSchedulerRegistry(std::source_location location);
};

GNURADIO_EXPORT
BlockRegistry& globalBlockRegistry(std::source_location location = std::source_location::current());

GNURADIO_EXPORT
SchedulerRegistry& globalSchedulerRegistry(std::source_location location = std::source_location::current());

namespace module {

/// attaches `descriptor` to `registry` and logs a refusal, naming the module id and the error
inline bool attachLogged(BlockRegistry& registry, const Descriptor& descriptor) noexcept {
    const std::expected<void, Error> attached = registry.attach(descriptor);
    if (!attached) [[unlikely]] {
        log::error("module '{}' not registered: {}", descriptor.moduleId, attached.error());
    }
    return attached.has_value();
}

} // namespace module

} // namespace gr

/// registers the module of `descriptorFn` (a `const gr::module::Descriptor*()` function) into `gr::globalBlockRegistry()` at load time
#if defined(EMBEDDED)
#define GR_AUTO_REGISTER_MODULE(descriptorFn) static_assert(false, "GR_AUTO_REGISTER_MODULE is not available under EMBEDDED: list the module in GR4_BUILTIN_MODULES")
#else
#define GR_AUTO_REGISTER_MODULE(descriptorFn) [[maybe_unused]] static const bool grAutoRegisteredModule_##descriptorFn = gr::module::attachLogged(gr::globalBlockRegistry(), *descriptorFn())
#endif

extern "C" {
GNURADIO_EXPORT
gr::BlockRegistry* grGlobalBlockRegistry(std::source_location location = std::source_location::current());

GNURADIO_EXPORT
gr::SchedulerRegistry* grGlobalSchedulerRegistry(std::source_location location = std::source_location::current());
}

#endif // GNURADIO_BLOCK_REGISTRY_HPP
