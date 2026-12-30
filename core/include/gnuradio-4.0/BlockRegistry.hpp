#ifndef GNURADIO_BLOCK_REGISTRY_HPP
#define GNURADIO_BLOCK_REGISTRY_HPP

#include <array>
#include <atomic>
#include <bitset>
#include <cstdint>
#include <expected>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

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
 * GR_REGISTER_SCHEDULER and GR_REGISTER_SUBGRAPH take the same arguments for a scheduler and a sub-graph type;
 * their instantiations are created by BlockRegistry::createScheduler and BlockRegistry::createSubGraph
 *
 * other macro variants options:
 * GR_REGISTER_BLOCK("MyBlockName", gr::basic::Block1, ([T], [U]), [ float, double ], [int])
 * GR_REGISTER_BLOCK(gr::basic::Block0)
 * GR_REGISTER_BLOCK("blockN.hpp", gr::basic::BlockN, ([T],[U],3UZ,SomeAlgo<[T]>), [ short, int], [double])
 */
#define GR_REGISTER_BLOCK(...)     /* Marker macro for parse_registrations */
#define GR_REGISTER_SCHEDULER(...) /* Marker macro for parse_registrations */
#define GR_REGISTER_SUBGRAPH(...)  /* Marker macro for parse_registrations */
/// `GR_BLOCK_GRAPH(type or template name, gr::module::GraphRole, "file.grc")`, the file relative to the header, next to its `GR_REGISTER_BLOCK`
#define GR_BLOCK_GRAPH(...) /* Marker macro for parse_registrations */

namespace gr {

using namespace std::string_literals;
using namespace std::string_view_literals;

/// a module's descriptor with the owner that keeps its code and tables alive; builtin modules have an empty owner
using ModuleRef = std::shared_ptr<const module::Descriptor>;

/**
 * The block and scheduler types of the attached module descriptors, looked up by `InstanceEntry::name` or `typeName`.
 * Per module id one record is visible: the pinned one, else the highest version (module::compareVersions),
 * a tie going to `ModuleOrigin::builtin`, then to the earlier attach; the others are shadowed.
 * Records with an empty module id (`insert<T, Name>()`) are never shadowed; of equal names in different modules the earliest attached wins.
 * Lock-free: every read is safe against concurrent attach, detach and pin from any thread; attaching the same descriptor concurrently is the caller's to serialise.
 * A snapshot holds the modules of one moment: it pins again while an attach, detach or pin finishes during its pass.
 * A created block keeps its module attached until it is destroyed; a detached module's slot is free at once.
 * Modules receive registries and never own one.
 */
struct GNURADIO_EXPORT BlockRegistry {
    enum class EntryKind : std::uint8_t { block, scheduler, subgraph };

private:
    /// `state`: phase in 2 bits (free, claimed, live, retired), reader pins in the upper 30.
    /// attach: free -> claimed (fields written, no reader) -> live; readers pin a live slot, read its fields, unpin;
    /// detach: live -> retired; the unpin that leaves a retired slot unpinned makes it claimed, releases `module`, then frees it.
    struct Slot {
        std::atomic<std::uint32_t> state{0U};
        ModuleRef                  module;
        std::uint32_t              attachSequence = 0U;
        ModuleOrigin               origin         = ModuleOrigin::builtin;
        std::atomic<std::uint32_t> pinDecision{0U}; // `pinSequence << 1 | pinned` of the latest pin of this module id that reached the slot
        std::string_view           sourceUri;
    };

public:
    /// pins every module attached when it is reached, so views, names and descriptors stay valid until it ends; never keep a view past it
    struct GNURADIO_EXPORT Snapshot {
    private:
        friend struct BlockRegistry;

        struct Found {
            const module::InstanceEntry* entry = nullptr;
            const Slot*                  slot  = nullptr;
        };

        const BlockRegistry&     _registry;
        std::bitset<kMaxModules> _held;

        [[nodiscard]] static const module::Tables& tablesOf(const Slot& slot) noexcept;
        [[nodiscard]] auto                         heldSlots() const noexcept;
        [[nodiscard]] auto                         visibleSlots() const noexcept;
        [[nodiscard]] const Slot*                  visibleSlotOf(std::string_view moduleId) const noexcept;
        [[nodiscard]] bool                         isVisible(const Slot& slot) const noexcept;
        [[nodiscard]] Found                        find(std::string_view nameOrTypeName, EntryKind kind) const noexcept;

        /// the inline views below reach a slot only through these two, so module code compiled against this header reads no `Slot` field
        [[nodiscard]] const module::Tables* visibleTablesAt(std::size_t slotIndex) const noexcept;
        [[nodiscard]] ModuleRecord          recordAt(std::size_t slotIndex) const noexcept;
        void                                pinLiveSlots() noexcept;
        void                                unpinHeld() noexcept;

        [[nodiscard]] auto heldIndices() const noexcept {
            constexpr int kEnd = static_cast<int>(kMaxModules); // iota over int: its difference type is long, not __int128
            return std::views::iota(0, kEnd) | std::views::transform([](int i) { return static_cast<std::size_t>(i); }) | std::views::filter([this](std::size_t i) { return _held.test(i); });
        }
        [[nodiscard]] auto visibleTables() const noexcept {
            return heldIndices() | std::views::transform([this](std::size_t i) { return visibleTablesAt(i); }) | std::views::filter([](const module::Tables* tables) { return tables != nullptr; });
        }

    public:
        explicit Snapshot(const BlockRegistry& registry) noexcept;
        ~Snapshot();
        Snapshot(const Snapshot&)            = delete;
        Snapshot& operator=(const Snapshot&) = delete;
        Snapshot(Snapshot&&)                 = delete;
        Snapshot& operator=(Snapshot&&)      = delete;

        [[nodiscard]] auto blocks() const noexcept {
            return visibleTables() | std::views::transform([](const module::Tables* tables) { return tables->units; }) | std::views::join | std::views::join;
        }
        [[nodiscard]] auto schedulers() const noexcept {
            return visibleTables() | std::views::transform([](const module::Tables* tables) { return tables->schedulers; }) | std::views::join;
        }
        [[nodiscard]] auto subgraphs() const noexcept {
            return visibleTables() | std::views::transform([](const module::Tables* tables) { return tables->subgraphs; }) | std::views::join;
        }
        [[nodiscard]] auto modules() const noexcept {
            return heldIndices() | std::views::transform([this](std::size_t i) { return recordAt(i); });
        }

        /// the record `create` uses for `moduleId`: the pinned one, else the highest version; `descriptor` is null if none or `moduleId` is empty
        [[nodiscard]] ModuleRecord visibleModule(std::string_view moduleId) const noexcept;
        /// the record whose block entry, else scheduler entry, `create` and `createScheduler` use for `nameOrTypeName`; `descriptor` is null if none
        [[nodiscard]] ModuleRecord moduleOf(std::string_view nameOrTypeName) const noexcept;

        /// the registered name of the block or scheduler of C++ type `typeName`, else `typeName`
        [[nodiscard]] std::string_view registeredName(std::string_view typeName) const noexcept;

        /// the entry `create` uses for `nameOrTypeName`, null if none; its type's facts are `entry->facts`
        [[nodiscard]] const module::InstanceEntry* entry(std::string_view nameOrTypeName, EntryKind kind) const noexcept { return find(nameOrTypeName, kind).entry; }
    };
    static_assert(sizeof(Snapshot) == sizeof(const BlockRegistry*) + sizeof(std::bitset<kMaxModules>), "the fingerprint's `modules` field covers the snapshot's size only while it holds exactly these two members");

    BlockRegistry()                                = default;
    BlockRegistry(const BlockRegistry&)            = delete;
    BlockRegistry& operator=(const BlockRegistry&) = delete;
    BlockRegistry(BlockRegistry&&)                 = delete;
    BlockRegistry& operator=(BlockRegistry&&)      = delete;

    [[nodiscard]] Snapshot snapshot() const noexcept { return Snapshot{*this}; }

    /// the same descriptor again is a no-op; a refused ABI or malformed descriptor adds nothing; `moduleRef` is released when detached and no block created from it is left
    /// `sourceUri`: where the module came from (empty if unknown); the view must stay valid as long as `moduleRef` does, normally because that owner holds the text
    [[nodiscard]] std::expected<void, Error> attach(ModuleRef moduleRef, ModuleOrigin origin, std::string_view sourceUri = {}) noexcept;
    /// `descriptor` and its tables must have static storage duration
    [[nodiscard]] std::expected<void, Error> attach(const module::Descriptor& descriptor, ModuleOrigin origin = ModuleOrigin::builtin) noexcept { return attach(ModuleRef(std::shared_ptr<void>{}, &descriptor), origin); }
    /// compares addresses only: `descriptor` may already be freed
    [[nodiscard]] std::expected<void, Error> detach(const module::Descriptor& descriptor) noexcept;
    /// makes the attached record of `moduleId` and `version` the visible one, and unpins the other records of that id; of concurrent pins the later started wins
    [[nodiscard]] std::expected<void, Error> pin(std::string_view moduleId, std::string_view version) noexcept;
    /// bumped after every attach, detach and pin: an equal count before and after a sequence of reads means no module changed in between
    [[nodiscard]] std::uint32_t changeCount() const noexcept;

    /// attaches a one-entry module of an empty id: a block, or a scheduler for a SchedulerLike `T`; `Name` as in module::instanceEntry
    template<typename T, gr::meta::fixed_string Name = "">
    [[nodiscard]] std::expected<void, Error> insert() noexcept {
        return attach(module::detail::SingleEntryModule<T, Name>::kDescriptor);
    }

    /// the block keeps its module alive until it is destroyed
    [[nodiscard]] std::expected<std::shared_ptr<BlockModel>, Error>     create(std::string_view nameOrTypeName, const property_map& parameters) const noexcept;
    [[nodiscard]] std::expected<std::shared_ptr<SchedulerModel>, Error> createScheduler(std::string_view nameOrTypeName, const property_map& parameters) const noexcept;
    [[nodiscard]] std::expected<std::shared_ptr<BlockModel>, Error>     createSubGraph(std::string_view nameOrTypeName, const property_map& parameters) const noexcept;
    /// the module whose block entry `create` uses for `nameOrTypeName`; empty if none
    [[nodiscard]] ModuleRef moduleOf(std::string_view nameOrTypeName) const noexcept;
    [[nodiscard]] bool      contains(std::string_view nameOrTypeName) const noexcept;
    [[nodiscard]] bool      containsScheduler(std::string_view nameOrTypeName) const noexcept;
    [[nodiscard]] bool      containsSubGraph(std::string_view nameOrTypeName) const noexcept;

private:
    mutable std::array<Slot, kMaxModules> _slots{};
    std::atomic<std::uint32_t>            _nextAttachSequence{1U};
    std::atomic<std::uint32_t>            _nextPinSequence{1U};
    std::atomic<std::uint32_t>            _changeCount{0U};

    [[nodiscard]] std::expected<std::shared_ptr<BlockModel>, Error> createEntry(std::string_view nameOrTypeName, EntryKind kind, const property_map& parameters) const noexcept;
    void                                                            unpin(Slot& slot) const noexcept;
};

namespace module {

inline bool attachLogged(BlockRegistry& registry, const Descriptor& descriptor) noexcept {
    const std::expected<void, Error> attached = registry.attach(descriptor);
    if (!attached) [[unlikely]] {
        log::error("module '{}' not registered: {}", descriptor.moduleId, attached.error());
    }
    return attached.has_value();
}

} // namespace module

} // namespace gr

/// `descriptorFn`: a `const gr::module::Descriptor*()` function; a refusal is logged, not thrown
#if defined(EMBEDDED)
#define GR_AUTO_REGISTER_MODULE(descriptorFn) static_assert(false, "GR_AUTO_REGISTER_MODULE is not available under EMBEDDED: list the module in GR4_BUILTIN_MODULES")
#else
#define GR_AUTO_REGISTER_MODULE(descriptorFn) [[maybe_unused]] static const bool grAutoRegisteredModule_##descriptorFn = gr::module::attachLogged(gr::globalBlockRegistry(), *descriptorFn())
#endif

extern "C" {
GNURADIO_EXPORT
gr::BlockRegistry* grGlobalBlockRegistry(std::source_location location = std::source_location::current());
}

#endif // GNURADIO_BLOCK_REGISTRY_HPP
