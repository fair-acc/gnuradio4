#include <gnuradio-4.0/BlockRegistry.hpp>

#include <algorithm>
#include <format>
#include <ranges>
#include <utility>

#include <gnuradio-4.0/Logger.hpp>

namespace gr {

namespace {

constexpr std::uint32_t kPhaseMask = 3U;
constexpr std::uint32_t kFree      = 0U;
constexpr std::uint32_t kClaimed   = 1U;
constexpr std::uint32_t kLive      = 2U;
constexpr std::uint32_t kRetired   = 3U;
constexpr std::uint32_t kOnePin    = 4U;
constexpr std::uint32_t kRetireBit = kRetired ^ kLive;
constexpr std::uint32_t kPinnedBit = 1U;

std::unexpected<Error> refuse(std::string message) { return std::unexpected(Error{std::move(message)}); }

} // namespace

BlockRegistry::Snapshot::Snapshot(const BlockRegistry& registry) noexcept : _registry(registry) {
    for (std::uint32_t changes = registry._changeCount.load(std::memory_order_acquire);;) {
        pinLiveSlots();
        const std::uint32_t changesAfterPass = registry._changeCount.load(std::memory_order_acquire);
        if (changesAfterPass == changes) {
            return;
        }
        unpinHeld(); // the pass may hold the new version of an upgrade but have missed the old one, or neither
        changes = changesAfterPass;
    }
}

BlockRegistry::Snapshot::~Snapshot() { unpinHeld(); }

void BlockRegistry::Snapshot::pinLiveSlots() noexcept {
    for (std::size_t i = 0UZ; i < kMaxModules; ++i) {
        std::atomic<std::uint32_t>& state = _registry._slots[i].state;
        std::uint32_t               seen  = state.load(std::memory_order_acquire);
        while ((seen & kPhaseMask) == kLive) { // retried only when another thread changed the word
            if (state.compare_exchange_weak(seen, seen + kOnePin, std::memory_order_acquire, std::memory_order_acquire)) {
                _held.set(i);
                break;
            }
        }
    }
}

void BlockRegistry::Snapshot::unpinHeld() noexcept {
    for (std::size_t i = 0UZ; i < kMaxModules; ++i) {
        if (_held.test(i)) {
            _registry.unpin(_registry._slots[i]);
        }
    }
    _held.reset();
}

const module::Tables& BlockRegistry::Snapshot::tablesOf(const Slot& slot) noexcept { return *static_cast<const module::Tables*>(slot.module->tables); }

auto BlockRegistry::Snapshot::heldSlots() const noexcept { // `_slots` is mutable: BlockRegistry stores through these references
    return heldIndices() | std::views::transform([this](std::size_t i) -> Slot& { return _registry._slots[i]; });
}

auto BlockRegistry::Snapshot::visibleSlots() const noexcept {
    return heldSlots() | std::views::filter([this](const Slot& slot) { return isVisible(slot); });
}

const module::Tables* BlockRegistry::Snapshot::visibleTablesAt(std::size_t slotIndex) const noexcept {
    const Slot& slot = _registry._slots[slotIndex];
    return isVisible(slot) ? &tablesOf(slot) : nullptr;
}

ModuleRecord BlockRegistry::Snapshot::recordAt(std::size_t slotIndex) const noexcept {
    const Slot& slot = _registry._slots[slotIndex];
    return ModuleRecord{slot.module.get(), slot.attachSequence, slot.origin, (slot.pinDecision.load(std::memory_order_relaxed) & kPinnedBit) != 0U, slot.sourceUri};
}

const BlockRegistry::Slot* BlockRegistry::Snapshot::visibleSlotOf(std::string_view moduleId) const noexcept {
    const auto isPinned    = [](const Slot& slot) { return (slot.pinDecision.load(std::memory_order_relaxed) & kPinnedBit) != 0U; };
    const auto isPreferred = [&isPinned](const Slot& a, const Slot& b) {
        if (const bool aPinned = isPinned(a); aPinned != isPinned(b)) {
            return aPinned;
        }
        if (const std::strong_ordering order = module::compareVersions(a.module->version, b.module->version); order != 0) {
            return order > 0;
        }
        if (a.origin != b.origin) {
            return a.origin == ModuleOrigin::builtin;
        }
        return a.attachSequence < b.attachSequence;
    };

    const Slot* visible = nullptr;
    for (const Slot& slot : heldSlots()) {
        if (std::string_view(slot.module->moduleId) == moduleId && (visible == nullptr || isPreferred(slot, *visible))) {
            visible = &slot;
        }
    }
    return visible;
}

bool BlockRegistry::Snapshot::isVisible(const Slot& slot) const noexcept {
    const std::string_view moduleId = slot.module->moduleId;
    return moduleId.empty() || visibleSlotOf(moduleId) == &slot;
}

BlockRegistry::Snapshot::Found BlockRegistry::Snapshot::find(std::string_view nameOrTypeName, EntryKind kind) const noexcept {
    const auto matches = [nameOrTypeName](const module::InstanceEntry& entry) { return entry.name == nameOrTypeName || entry.typeName == nameOrTypeName; };

    Found found;
    for (const Slot& slot : visibleSlots()) {
        if (found.entry != nullptr && slot.attachSequence > found.slot->attachSequence) {
            continue;
        }
        const module::Tables&        tables   = tablesOf(slot);
        const module::InstanceEntry* inRecord = nullptr;
        if (kind != EntryKind::block) {
            const std::span<const module::InstanceEntry> flat = kind == EntryKind::scheduler ? tables.schedulers : tables.subgraphs;
            const auto                                   it   = std::ranges::find_if(flat, matches);
            inRecord                                          = it != flat.end() ? &*it : nullptr;
        } else {
            for (const std::span<const module::InstanceEntry> unit : tables.units) {
                if (const auto it = std::ranges::find_if(unit, matches); it != unit.end()) {
                    inRecord = &*it;
                    break;
                }
            }
        }
        if (inRecord != nullptr) {
            found = {inRecord, &slot};
        }
    }
    return found;
}

ModuleRecord BlockRegistry::Snapshot::visibleModule(std::string_view moduleId) const noexcept {
    const Slot* const slot = moduleId.empty() ? nullptr : visibleSlotOf(moduleId);
    return slot != nullptr ? recordAt(static_cast<std::size_t>(slot - _registry._slots.data())) : ModuleRecord{};
}

ModuleRecord BlockRegistry::Snapshot::moduleOf(std::string_view nameOrTypeName) const noexcept {
    Found found = find(nameOrTypeName, EntryKind::block);
    if (found.entry == nullptr) {
        found = find(nameOrTypeName, EntryKind::scheduler);
    }
    return found.entry != nullptr ? recordAt(static_cast<std::size_t>(found.slot - _registry._slots.data())) : ModuleRecord{};
}

std::string_view BlockRegistry::Snapshot::registeredName(std::string_view typeName) const noexcept {
    const auto isAliasOf    = [typeName](const module::InstanceEntry& entry) { return entry.typeName == typeName && !entry.name.empty() && entry.name != typeName; };
    auto       blockEntries = blocks();
    if (const auto alias = std::ranges::find_if(blockEntries, isAliasOf); alias != std::ranges::end(blockEntries)) {
        return (*alias).name;
    }
    auto schedulerEntries = schedulers();
    if (const auto alias = std::ranges::find_if(schedulerEntries, isAliasOf); alias != std::ranges::end(schedulerEntries)) {
        return (*alias).name;
    }
    return typeName;
}

void BlockRegistry::unpin(Slot& slot) const noexcept {
    const std::uint32_t before = slot.state.fetch_sub(kOnePin, std::memory_order_acq_rel);
    if (before != (kRetired | kOnePin)) { // not the last pin of a detached slot
        return;
    }
    std::uint32_t expected = kRetired;
    if (slot.state.compare_exchange_strong(expected, kClaimed, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        const ModuleRef released = std::move(slot.module); // may be the last owner: released after the slot is free again
        slot.state.store(kFree, std::memory_order_release);
    }
}

std::expected<void, Error> BlockRegistry::attach(ModuleRef moduleRef, ModuleOrigin origin, std::string_view sourceUri) noexcept {
    if (moduleRef == nullptr) [[unlikely]] {
        return refuse("a null module is not attached");
    }
    const module::Descriptor& descriptor = *moduleRef;
    if (auto abi = module::checkAbi(descriptor); !abi) {
        return abi;
    }
    const std::string_view                                        name = descriptor.moduleId != nullptr ? descriptor.moduleId : "<unnamed>";
    const std::array<std::pair<const void*, std::string_view>, 3> required{{{descriptor.tables, "tables"}, {descriptor.moduleId, "module id"}, {descriptor.version, "version"}}};
    if (const auto missing = std::ranges::find(required, nullptr, &std::pair<const void*, std::string_view>::first); missing != required.end()) {
        return refuse(std::format("module '{}' has a descriptor without {}", name, missing->second));
    }
    if (const auto version = module::checkVersion(descriptor.version); !version) {
        return refuse(std::format("module '{}': {}", name, version.error().message));
    }
    const auto isRefused = [origin](const module::InstanceEntry& entry) { // a built-in icon was checked at compile time by `gr::BlockIcon`
        const bool isSafeIcon = isInertSvg(entry.glyph) && isSquareGlyph(entry.glyph) && isInertSvg(entry.outline);
        return entry.facts == nullptr || (origin != ModuleOrigin::builtin && !isSafeIcon);
    };
    const module::Tables&                                                          moduleTables = *static_cast<const module::Tables*>(descriptor.tables);
    const std::array<std::span<const module::InstanceEntry>, 2UZ>                  groupTables{moduleTables.schedulers, moduleTables.subgraphs};
    const std::array<std::span<const std::span<const module::InstanceEntry>>, 2UZ> allTables{moduleTables.units, groupTables}; // no heap: attaching stays allocation-free
    auto                                                                           moduleEntries = allTables | std::views::join | std::views::join;
    if (const auto refused = std::ranges::find_if(moduleEntries, isRefused); refused != moduleEntries.end()) {
        return refuse(std::format("module '{}': the entry of type '{}' has no type facts, or an icon SVG that fails gr::isInertSvg or gr::isSquareGlyph", name, (*refused).typeName));
    }
    const Snapshot before(*this);
    if (std::ranges::any_of(before.heldSlots(), [&descriptor](const Slot& slot) { return slot.module.get() == &descriptor; })) {
        return {};
    }
    const Slot* const previouslyVisible = name.empty() ? nullptr : before.visibleSlotOf(name);

    const auto isFree = [](Slot& slot) {
        std::uint32_t expected = kFree;
        return slot.state.compare_exchange_strong(expected, kClaimed, std::memory_order_acq_rel, std::memory_order_relaxed);
    };
    const auto freeSlot = std::ranges::find_if(_slots, isFree);
    if (freeSlot == _slots.end()) {
        return refuse(std::format("module '{}' not attached: the registry holds at most {} modules (kMaxModules)", name, kMaxModules));
    }
    freeSlot->module         = moduleRef;
    freeSlot->attachSequence = _nextAttachSequence.fetch_add(1U, std::memory_order_relaxed);
    freeSlot->origin         = origin;
    freeSlot->sourceUri      = sourceUri;
    freeSlot->pinDecision.store(0U, std::memory_order_relaxed);
    freeSlot->state.store(kLive, std::memory_order_release);
    _changeCount.fetch_add(1U, std::memory_order_release);

    const Snapshot after(*this);
    auto           afterSlots = after.heldSlots();
    const auto     newcomer   = std::ranges::find(afterSlots, &descriptor, [](const Slot& slot) { return slot.module.get(); });
    if (newcomer == afterSlots.end()) { // detached again meanwhile
        return {};
    }
    if (previouslyVisible != nullptr) {
        const Slot& visible  = *after.visibleSlotOf(name);
        const Slot& shadowed = &visible == &*newcomer ? *previouslyVisible : *newcomer;
        log::info("module '{}': version {} ({}) is visible, version {} ({}) is shadowed", name, visible.module->version, meta::enumName(visible.origin).value_or(""), shadowed.module->version, meta::enumName(shadowed.origin).value_or(""));
    }

    if (!name.empty() && after.isVisible(*newcomer)) {
        std::size_t      nDuplicates = 0UZ;
        std::string_view firstName;
        std::string_view firstProvider;
        const auto       countProvidedElsewhere = [&](std::span<const module::InstanceEntry> entries, EntryKind kind) { // lookups, not an index of the names: `attach` allocates nothing (qa_Embedded)
            for (const module::InstanceEntry& entry : entries) {
                for (const std::string_view key : {entry.name, entry.typeName}) {
                    const Snapshot::Found  found      = key.empty() ? Snapshot::Found{} : after.find(key, kind);
                    const std::string_view providerId = found.slot != nullptr && found.slot != &*newcomer ? found.slot->module->moduleId : std::string_view{};
                    if (providerId.empty() || providerId == name) {
                        continue;
                    }
                    if (nDuplicates++ == 0UZ) {
                        firstName     = key;
                        firstProvider = providerId;
                    }
                    break;
                }
            }
        };
        const module::Tables& tables = Snapshot::tablesOf(*newcomer);
        for (const std::span<const module::InstanceEntry> unit : tables.units) {
            countProvidedElsewhere(unit, EntryKind::block);
        }
        countProvidedElsewhere(tables.schedulers, EntryKind::scheduler);
        countProvidedElsewhere(tables.subgraphs, EntryKind::subgraph);
        if (nDuplicates > 0UZ) [[unlikely]] {
            log::warning("module '{}' registers {} name(s) already provided by module '{}', the first being '{}'; the earliest attached is used", name, nDuplicates, firstProvider, firstName);
        }
    }
    return {};
}

std::expected<void, Error> BlockRegistry::detach(const module::Descriptor& descriptor) noexcept {
    const Snapshot snapshot(*this);
    auto           slots = snapshot.heldSlots();
    const auto     slot  = std::ranges::find(slots, &descriptor, [](const Slot& held) { return held.module.get(); });
    if (slot == slots.end() || ((*slot).state.fetch_or(kRetireBit, std::memory_order_acq_rel) & kPhaseMask) != kLive) {
        return refuse(std::format("module descriptor at {} is not attached", static_cast<const void*>(&descriptor)));
    }
    _changeCount.fetch_add(1U, std::memory_order_release);
    return {};
}

std::expected<void, Error> BlockRegistry::pin(std::string_view moduleId, std::string_view version) noexcept {
    const Snapshot snapshot(*this);
    auto           slots  = snapshot.heldSlots();
    const auto     hasId  = [moduleId](const Slot& slot) { return std::string_view(slot.module->moduleId) == moduleId; };
    const auto     target = std::ranges::find_if(slots, [&](const Slot& slot) { return hasId(slot) && std::string_view(slot.module->version) == version; });
    if (target == slots.end()) {
        return refuse(std::format("no attached module '{}' of version '{}' to pin", moduleId, version));
    }
    const std::uint32_t pinSequence = _nextPinSequence.fetch_add(1U, std::memory_order_relaxed);
    for (Slot& slot : slots | std::views::filter(hasId)) {
        const std::uint32_t decision = pinSequence << 1U | (&slot == &*target ? kPinnedBit : 0U);
        std::uint32_t       seen     = slot.pinDecision.load(std::memory_order_relaxed);
        while ((seen >> 1U) < pinSequence) { // an earlier pin never overwrites a later one's decision
            if (slot.pinDecision.compare_exchange_weak(seen, decision, std::memory_order_relaxed)) {
                break;
            }
        }
    }
    _changeCount.fetch_add(1U, std::memory_order_release);
    return {};
}

std::uint32_t BlockRegistry::changeCount() const noexcept { return _changeCount.load(std::memory_order_acquire); }

ModuleRef BlockRegistry::moduleOf(std::string_view nameOrTypeName) const noexcept {
    const Snapshot snapshot(*this);
    const auto     found = snapshot.find(nameOrTypeName, EntryKind::block);
    return found.entry != nullptr ? found.slot->module : ModuleRef{};
}

bool BlockRegistry::contains(std::string_view nameOrTypeName) const noexcept { return Snapshot(*this).find(nameOrTypeName, EntryKind::block).entry != nullptr; }

bool BlockRegistry::containsScheduler(std::string_view nameOrTypeName) const noexcept { return Snapshot(*this).find(nameOrTypeName, EntryKind::scheduler).entry != nullptr; }

bool BlockRegistry::containsSubGraph(std::string_view nameOrTypeName) const noexcept { return Snapshot(*this).find(nameOrTypeName, EntryKind::subgraph).entry != nullptr; }

std::expected<std::shared_ptr<BlockModel>, Error> BlockRegistry::createEntry(std::string_view nameOrTypeName, EntryKind kind, const property_map& parameters) const noexcept {
    ModuleRef                    moduleRef;
    const module::InstanceEntry* entry = nullptr;
    {
        const Snapshot snapshot(*this);
        const auto     found = snapshot.find(nameOrTypeName, kind);
        if (found.entry == nullptr) {
            return refuse(std::format("{} '{}' is not registered", meta::enumName(kind).value_or(""), nameOrTypeName));
        }
        moduleRef = found.slot->module;
        entry     = found.entry;
    } // the module's create runs outside the pin: it may create recursively (YAML bundles)

    const module::CreateContext             context{*this, *moduleRef, *entry};
    const std::expected<BlockModel*, Error> created = entry->create(context, parameters);
    if (!created) {
        return std::unexpected(created.error());
    }
    return std::shared_ptr<BlockModel>(*created, [moduleRef = std::move(moduleRef)](BlockModel* block) mutable {
        delete block;
        moduleRef.reset(); // also while weak_ptrs keep the control block alive
    });
}

std::expected<std::shared_ptr<BlockModel>, Error> BlockRegistry::create(std::string_view nameOrTypeName, const property_map& parameters) const noexcept { return createEntry(nameOrTypeName, EntryKind::block, parameters); }

std::expected<std::shared_ptr<BlockModel>, Error> BlockRegistry::createSubGraph(std::string_view nameOrTypeName, const property_map& parameters) const noexcept { return createEntry(nameOrTypeName, EntryKind::subgraph, parameters); }

std::expected<std::shared_ptr<SchedulerModel>, Error> BlockRegistry::createScheduler(std::string_view nameOrTypeName, const property_map& parameters) const noexcept {
    std::expected<std::shared_ptr<BlockModel>, Error> created = createEntry(nameOrTypeName, EntryKind::scheduler, parameters);
    if (!created) {
        return std::unexpected(created.error());
    }
    SchedulerModel* scheduler = (*created)->asSchedulerModel();
    if (scheduler == nullptr) {
        return refuse(std::format("'{}' is registered as a scheduler but does not create one", nameOrTypeName));
    }
    return std::shared_ptr<SchedulerModel>(std::move(*created), scheduler);
}

} // namespace gr

extern "C" {
GNURADIO_EXPORT
gr::BlockRegistry* grGlobalBlockRegistry([[maybe_unused]] std::source_location location) {
    static gr::BlockRegistry* const registry = new gr::BlockRegistry; // never destroyed: at exit it would release bundles and modules (and log) while statics are being torn down
    return registry;
}
}

namespace gr {
BlockRegistry& globalBlockRegistry(std::source_location location) { return *grGlobalBlockRegistry(location); }
} // namespace gr
