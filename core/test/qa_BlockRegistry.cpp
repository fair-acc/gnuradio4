#include <boost/ut.hpp>

#include <array>
#include <atomic>
#include <format>
#include <latch>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/SchedulerModel.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>

#include "TestBlockRegistryContext.hpp"

using namespace gr;
using namespace gr::module;

namespace registry_test {

struct First : Block<First> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(First, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

struct Second : Block<Second> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(Second, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

struct Third : Block<Third> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(Third, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

constexpr std::string_view kSharedName = "registry_test::Shared";

template<typename TBlock, meta::fixed_string Id, meta::fixed_string Version, meta::fixed_string Name = "=registry_test::Shared">
using BlockModule = gr::testing::SingleBlockModule<TBlock, Name, Id, Version>;

struct SchedulerModule {
    static constexpr std::array<InstanceEntry, 1> kSchedulers{instanceEntry<scheduler::Simple<>, "=registry_test::Scheduler">()};
    static constexpr Tables                       kTables{{}, kSchedulers, {}};
    static constexpr Descriptor                   kDescriptor = makeDescriptor("scheduler-module", "1.0.0", "LGPL-3.0-or-later", kTables);
};

struct ThreeTablesModule {
    static constexpr std::array<InstanceEntry, 1>                  kBlocks{instanceEntry<First, "=registry_test::ThreeBlock">()};
    static constexpr std::array<std::span<const InstanceEntry>, 1> kUnits{std::span<const InstanceEntry>{kBlocks}};
    static constexpr std::array<InstanceEntry, 1>                  kSchedulers{instanceEntry<scheduler::Simple<>, "=registry_test::ThreeScheduler">()};
    static constexpr std::array<InstanceEntry, 1>                  kSubgraphs{instanceEntry<gr::Graph, "=registry_test::ThreeSubGraph">()};
    static constexpr Tables                                        kTables{kUnits, kSchedulers, kSubgraphs};
    static constexpr Descriptor                                    kDescriptor = makeDescriptor("three-tables-module", "1.0.0", "LGPL-3.0-or-later", kTables);
};

struct RecordedContext {
    const BlockRegistry* registry = nullptr;
    const Descriptor*    module   = nullptr;
    const InstanceEntry* entry    = nullptr;
};

inline RecordedContext gRecordedFirst;
inline RecordedContext gRecordedSecond;

template<RecordedContext& Record>
std::expected<BlockModel*, Error> createRecording(const CreateContext& context, const property_map& parameters) noexcept {
    Record = RecordedContext{&context.registry, &context.module, &context.entry};
    return createBlock<First>(context, parameters);
}

struct RecordingModule {
    static constexpr std::array<InstanceEntry, 2>                  kEntries{InstanceEntry{.name = "registry_test::RecordedFirst", .typeName = "registry_test::First", .create = &createRecording<gRecordedFirst>, .facts = &kTypeFacts<First>}, InstanceEntry{.name = "registry_test::RecordedSecond", .typeName = "registry_test::First", .create = &createRecording<gRecordedSecond>, .facts = &kTypeFacts<First>}};
    static constexpr std::array<std::span<const InstanceEntry>, 1> kUnits{std::span<const InstanceEntry>{kEntries}};
    static constexpr Tables                                        kTables{kUnits, {}, {}};
    static constexpr Descriptor                                    kDescriptor = makeDescriptor("recording-module", "1.0.0", "LGPL-3.0-or-later", kTables);
};

inline int gCountedSchedulerDestructions = 0;

struct CountedSchedulerWrapper : SchedulerWrapper<scheduler::Simple<>> {
    using SchedulerWrapper<scheduler::Simple<>>::SchedulerWrapper;
    ~CountedSchedulerWrapper() override { ++gCountedSchedulerDestructions; }
};

std::expected<BlockModel*, Error> createCountedScheduler(const CreateContext&, const property_map& parameters) noexcept { return new CountedSchedulerWrapper(parameters); }

struct CountedSchedulerModule {
    static constexpr std::array<InstanceEntry, 1> kSchedulers{InstanceEntry{.name = "registry_test::CountedScheduler", .typeName = "registry_test::CountedSchedulerType", .create = &createCountedScheduler, .facts = &kTypeFacts<scheduler::Simple<>>}};
    static constexpr Tables                       kTables{{}, kSchedulers, {}};
    static constexpr Descriptor                   kDescriptor = makeDescriptor("counted-scheduler-module", "1.0.0", "LGPL-3.0-or-later", kTables);
};

std::string visibleTypeName(const BlockRegistry& registry, std::string_view name = kSharedName) {
    const auto block = registry.create(name, {});
    return block ? std::string((*block)->typeName()) : std::string{};
}

struct CapturingBackend : gr::log::Backend {
    std::vector<std::pair<gr::log::Level, std::string>> lines;

    bool publish(const gr::log::LogRecord& record) noexcept override {
        lines.emplace_back(record.level, std::string(record.text, record.textLength));
        return true;
    }

    [[nodiscard]] std::vector<std::string> warnings() const {
        std::vector<std::string> texts;
        for (const auto& [level, text] : lines) {
            if (level == gr::log::Level::warning) {
                texts.push_back(text);
            }
        }
        return texts;
    }
};

std::size_t countOf(auto&& range) { return static_cast<std::size_t>(std::ranges::distance(range)); }

struct ModuleCounters {
    std::atomic<int> allocated{0};
    std::atomic<int> released{0};
};

struct CountedDescriptor {
    ModuleCounters& counters;
    std::string     version;
    Descriptor      descriptor;

    CountedDescriptor(ModuleCounters& counters_, const Descriptor& source, std::string_view version_) : counters(counters_), version(version_), descriptor(source) {
        descriptor.version = version.c_str();
        ++counters.allocated;
    }
    ~CountedDescriptor() { ++counters.released; }
};

/// a heap copy of `source` of the given version, owned by the returned reference; its release is counted
ModuleRef makeCounted(ModuleCounters& counters, const Descriptor& source, std::string_view version) {
    const auto counted = std::make_shared<CountedDescriptor>(counters, source, version);
    return ModuleRef(counted, &counted->descriptor);
}

} // namespace registry_test

using namespace registry_test;

namespace {
using FirstMinor9   = BlockModule<First, "versioned", "1.9.0">;
using SecondMinor10 = BlockModule<Second, "versioned", "1.10.0">;
using ThirdMinor11  = BlockModule<Third, "versioned", "1.11.0">;
} // namespace

const boost::ut::suite<"BlockRegistry version resolution"> versionTests = [] {
    using namespace boost::ut;
    using enum ModuleOrigin;

    "the highest version of a module id is visible, compared as semantic versions"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::Second"))) << "1.10.0 outranks 1.9.0";
        expect(registry.attach(ThirdMinor11::kDescriptor).has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::Third"))) << "1.11.0 outranks 1.10.0";
        expect(eq(countOf(registry.snapshot().blocks()), 1UZ)) << "the shadowed versions list no block";
        expect(eq(countOf(registry.snapshot().modules()), 3UZ)) << "the shadowed versions stay attached";
    };

    "a pin overrides the version order and moves with the next pin"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());

        expect(registry.pin("versioned", "1.9.0").has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::First"))) << "the pinned older version wins";
        expect(registry.pin("versioned", "1.10.0").has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::Second")));
        expect(eq(countOf(registry.snapshot().modules() | std::views::filter([](const ModuleRecord& record) { return record.pinned; })), 1UZ)) << "only one record of an id stays pinned";
    };

    "every attach, detach and pin changes the change count, a refused one does not"_test = [] {
        BlockRegistry       registry;
        const std::uint32_t initial = registry.changeCount();
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());
        expect(eq(registry.changeCount(), initial + 2U));
        expect(registry.attach(FirstMinor9::kDescriptor).has_value()) << "attaching the same descriptor again is a no-op";
        expect(!registry.pin("versioned", "9.9.9").has_value());
        expect(eq(registry.changeCount(), initial + 2U));
        expect(registry.pin("versioned", "1.9.0").has_value());
        expect(registry.detach(SecondMinor10::kDescriptor).has_value());
        expect(!registry.detach(SecondMinor10::kDescriptor).has_value());
        expect(eq(registry.changeCount(), initial + 4U));
    };

    "of pins racing between two versions exactly one record stays pinned, and it is the visible one"_test = [] {
        constexpr std::size_t kPinsPerThread = 2000UZ;
        BlockRegistry         registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());

        std::latch startTogether(2UZ);
        {
            std::vector<std::jthread> threads;
            for (const std::string_view version : {"1.9.0"sv, "1.10.0"sv}) {
                threads.emplace_back([&registry, &startTogether, version] {
                    startTogether.arrive_and_wait();
                    for (std::size_t i = 0UZ; i < kPinsPerThread; ++i) {
                        std::ignore = registry.pin("versioned", version);
                    }
                });
            }
        }
        {
            const BlockRegistry::Snapshot snapshot = registry.snapshot();
            const auto                    pinned   = snapshot.modules() | std::views::filter([](const ModuleRecord& record) { return record.pinned; }) | std::ranges::to<std::vector>();
            expect(fatal(eq(pinned.size(), 1UZ))) << "neither none nor both";
            expect(snapshot.visibleModule("versioned").descriptor == pinned.front().descriptor);
        }
        expect(registry.pin("versioned", "1.9.0").has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::First"))) << "a pin after the race still moves the visible version";
    };

    "pinning a module or version that is not attached is an error"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        const auto unknownVersion = registry.pin("versioned", "9.9.9");
        expect(!unknownVersion.has_value());
        expect(!registry.pin("not-attached", "1.9.0").has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::First")));
    };

    "equal versions: a built-in module wins over a file module whichever attached first"_test = [] {
        using FileFirst     = BlockModule<First, "tie", "2.0.0">;
        using BuiltinSecond = BlockModule<Second, "tie", "2.0.0">;
        BlockRegistry registry;
        expect(registry.attach(FileFirst::kDescriptor, file).has_value());
        expect(registry.attach(BuiltinSecond::kDescriptor, builtin).has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::Second")));
    };

    "equal versions of two file modules: the earlier attach wins"_test = [] {
        using Earlier = BlockModule<First, "tie-file", "2.0.0">;
        using Later   = BlockModule<Second, "tie-file", "2.0.0">;
        BlockRegistry registry;
        expect(registry.attach(Earlier::kDescriptor, file).has_value());
        expect(registry.attach(Later::kDescriptor, file).has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::First")));
    };

    "detaching the visible module makes the next one visible"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());
        expect(registry.detach(SecondMinor10::kDescriptor).has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::First")));
        expect(registry.detach(FirstMinor9::kDescriptor).has_value());
        expect(!registry.contains(kSharedName));
        expect(!registry.detach(FirstMinor9::kDescriptor).has_value()) << "a second detach finds nothing";
    };

    "different module ids with the same block name: the earliest attached wins, also in a reused slot"_test = [] {
        using IdA = BlockModule<First, "id-a", "1.0.0">;
        using IdB = BlockModule<Second, "id-b", "9.0.0">;
        using IdC = BlockModule<Third, "id-c", "1.0.0">;
        BlockRegistry registry;
        expect(registry.attach(IdA::kDescriptor).has_value());
        expect(registry.attach(IdB::kDescriptor).has_value());
        expect(eq(visibleTypeName(registry), std::string("registry_test::First"))) << "the version of another id is no reason to win";

        expect(registry.detach(IdA::kDescriptor).has_value());
        expect(registry.attach(IdC::kDescriptor).has_value()) << "takes the slot IdA left";
        expect(eq(visibleTypeName(registry), std::string("registry_test::Second"))) << "IdB was attached before IdC although IdC sits in the lower slot";
    };
};

const boost::ut::suite<"BlockRegistry attach and detach"> attachTests = [] {
    using namespace boost::ut;

    "a record names the source its module was attached with, and is empty without one"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(ModuleRef(std::shared_ptr<void>{}, &FirstMinor9::kDescriptor), ModuleOrigin::file, "file:///opt/gr4/first.so").has_value());
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());

        const BlockRegistry::Snapshot snapshot = registry.snapshot();
        for (const ModuleRecord& record : snapshot.modules()) {
            const std::string expected = record.descriptor == &FirstMinor9::kDescriptor ? "file:///opt/gr4/first.so" : "";
            expect(eq(std::string(record.sourceUri), expected)) << record.descriptor->version;
        }
    };

    "a module that registers a name of another module id logs one warning naming both, a second version of one id logs none"_test = [] {
        using Provider = BlockModule<First, "dup-provider", "1.0.0">;
        using Clash    = BlockModule<Second, "dup-clash", "1.0.0">;
        using SameV1   = BlockModule<First, "dup-same", "1.0.0">;
        using SameV2   = BlockModule<Second, "dup-same", "2.0.0">;

        CapturingBackend        backend;
        gr::log::Backend* const previous = gr::log::setBackend(&backend);
        BlockRegistry           registry;
        expect(registry.attach(Provider::kDescriptor).has_value());
        const std::vector<std::string> afterProvider = backend.warnings();
        expect(registry.attach(Clash::kDescriptor).has_value());
        const std::vector<std::string> afterClash = backend.warnings();

        backend.lines.clear();
        BlockRegistry versions;
        expect(versions.attach(SameV1::kDescriptor).has_value());
        expect(versions.attach(SameV2::kDescriptor).has_value());
        const std::vector<std::string> afterVersions = backend.warnings();
        std::ignore                                  = gr::log::setBackend(previous);

        expect(afterProvider.empty());
        expect(eq(afterClash.size(), 1UZ));
        expect(!afterClash.empty() && afterClash.front() == "module 'dup-clash' registers 1 name(s) already provided by module 'dup-provider', the first being 'registry_test::Shared'; the earliest attached is used");
        expect(afterVersions.empty()) << "two versions of one id are not a clash";
    };

    "a module that registers the type of another module under another name logs one warning naming the type"_test = [] {
        using Provider = BlockModule<First, "dup-type-provider", "1.0.0">;
        using Alias    = BlockModule<First, "dup-type-alias", "1.0.0", "=registry_test::Alias">;

        CapturingBackend        backend;
        gr::log::Backend* const previous = gr::log::setBackend(&backend);
        BlockRegistry           registry;
        expect(registry.attach(Provider::kDescriptor).has_value());
        expect(registry.attach(Alias::kDescriptor).has_value());
        const std::vector<std::string> warnings = backend.warnings();
        std::ignore                             = gr::log::setBackend(previous);

        expect(eq(warnings.size(), 1UZ));
        expect(!warnings.empty() && warnings.front() == "module 'dup-type-alias' registers 1 name(s) already provided by module 'dup-type-provider', the first being 'registry_test::First'; the earliest attached is used") << (warnings.empty() ? std::string() : warnings.front());
    };

    "the block and scheduler type lists hold each registered name once, the type name only where none is registered"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(ThreeTablesModule::kDescriptor).has_value());
        expect(registry.insert<Second>().has_value());
        expect(registry.insert<scheduler::Simple<>, "=registry_test::Plain">().has_value());

        const auto typesOf = [](std::optional<Message> reply) {
            expect(fatal(reply.has_value()));
            return gr::test::getValueOrFail<std::vector<std::string>>(gr::message::data(*reply).value().find_value(gr::message::key::kTypes).value());
        };
        expect(eq(typesOf(graph::listBlockTypes(registry, Message{})), std::vector<std::string>{"registry_test::Second", "registry_test::ThreeBlock"}));
        expect(eq(typesOf(graph::listSchedulerTypes(registry, Message{})), std::vector<std::string>{"registry_test::Plain", "registry_test::ThreeScheduler"}));
    };

    "attaching the same descriptor again is a no-op"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(eq(countOf(registry.snapshot().modules()), 1UZ));
        expect(registry.detach(FirstMinor9::kDescriptor).has_value());
        expect(eq(countOf(registry.snapshot().modules()), 0UZ));
    };

    "a foreign ABI is refused and adds nothing"_test = [] {
        static const Descriptor foreign = [] {
            Descriptor descriptor     = FirstMinor9::kDescriptor;
            descriptor.abiFingerprint = "gr4=foreign;compiler=other";
            return descriptor;
        }();
        BlockRegistry registry;
        const auto    attached = registry.attach(foreign);
        expect(!attached.has_value());
        expect(attached.error().message.contains("gr4=foreign")) << attached.error().message;
        expect(eq(countOf(registry.snapshot().modules()), 0UZ));
        expect(!registry.contains(kSharedName));
    };

    "a descriptor without tables, module id or version is refused"_test = [] {
        static const Descriptor noTables = [] {
            Descriptor descriptor = FirstMinor9::kDescriptor;
            descriptor.tables     = nullptr;
            return descriptor;
        }();
        static const Descriptor noId = [] {
            Descriptor descriptor = FirstMinor9::kDescriptor;
            descriptor.moduleId   = nullptr;
            return descriptor;
        }();
        static const Descriptor noVersion = [] {
            Descriptor descriptor = FirstMinor9::kDescriptor;
            descriptor.version    = nullptr;
            return descriptor;
        }();
        BlockRegistry registry;
        for (const Descriptor* descriptor : {&noTables, &noId, &noVersion}) {
            expect(!registry.attach(*descriptor).has_value());
        }
        expect(eq(countOf(registry.snapshot().modules()), 0UZ));
    };

    "a full registry refuses the next module naming the limit, and reuses a freed slot"_test = [] {
        static const std::array<Descriptor, kMaxModules + 1UZ> bulk = [] {
            std::array<Descriptor, kMaxModules + 1UZ> copies;
            copies.fill(FirstMinor9::kDescriptor);
            return copies;
        }();
        BlockRegistry registry;
        for (std::size_t i = 0UZ; i < kMaxModules; ++i) {
            expect(registry.attach(bulk[i]).has_value()) << i;
        }
        const auto refused = registry.attach(bulk[kMaxModules]);
        expect(!refused.has_value());
        expect(refused.error().message.contains("kMaxModules")) << refused.error().message;

        expect(registry.detach(bulk[3]).has_value());
        expect(registry.attach(bulk[kMaxModules]).has_value()) << "the freed slot is reused";
        expect(eq(countOf(registry.snapshot().modules()), kMaxModules));
    };

    "a module keeps its descriptor and attach sequence while other modules come and go"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        const ModuleRecord first = *registry.snapshot().modules().begin();
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());
        expect(registry.attach(ThirdMinor11::kDescriptor).has_value());
        expect(registry.detach(SecondMinor10::kDescriptor).has_value());
        const auto snapshot = registry.snapshot();
        auto       modules  = snapshot.modules();
        const auto found    = std::ranges::find(modules, &FirstMinor9::kDescriptor, &ModuleRecord::descriptor);
        expect(fatal(found != modules.end()));
        expect(eq((*found).attachSequence, first.attachSequence));
        expect(first.descriptor == &FirstMinor9::kDescriptor);
    };
};

const boost::ut::suite<"BlockRegistry lookup"> lookupTests = [] {
    using namespace boost::ut;

    "an entry's create receives the registry, module and entry it was reached through"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(RecordingModule::kDescriptor).has_value());

        expect(registry.create("registry_test::RecordedFirst", {}).has_value());
        expect(gRecordedFirst.registry == &registry);
        expect(gRecordedFirst.module == &RecordingModule::kDescriptor);
        expect(gRecordedFirst.entry == &RecordingModule::kEntries[0]);

        expect(registry.create("registry_test::RecordedSecond", {}).has_value());
        expect(gRecordedSecond.registry == &registry);
        expect(gRecordedSecond.module == &RecordingModule::kDescriptor);
        expect(gRecordedSecond.entry == &RecordingModule::kEntries[1]) << "each entry sees itself, not its sibling";
    };

    "moduleOf names the visible module of a block name or type name, following version resolution"_test = [] {
        BlockRegistry registry;
        expect(registry.moduleOf(kSharedName) == nullptr);
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.moduleOf(kSharedName).get() == &FirstMinor9::kDescriptor);
        expect(registry.moduleOf("registry_test::First").get() == &FirstMinor9::kDescriptor) << "by type name";
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());
        expect(registry.moduleOf(kSharedName).get() == &SecondMinor10::kDescriptor) << "the higher version";
        expect(registry.moduleOf("registry_test::First") == nullptr) << "the shadowed version is not visible";
        expect(registry.pin("versioned", "1.9.0").has_value());
        expect(registry.moduleOf(kSharedName).get() == &FirstMinor9::kDescriptor) << "the pinned version";
        expect(registry.moduleOf("registry_test::Unknown") == nullptr);
    };

    "visibleModule returns the record create uses: the highest version, the pinned one, none for an unknown or empty id"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor, ModuleOrigin::file).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor, ModuleOrigin::file).has_value());
        expect(registry.attach(ThirdMinor11::kDescriptor, ModuleOrigin::file).has_value());
        const auto visible = [&registry](std::string_view id) { return registry.snapshot().visibleModule(id); };

        expect(visible("versioned").descriptor == &ThirdMinor11::kDescriptor) << "the highest";
        expect(visible("versioned").origin == ModuleOrigin::file);
        expect(!visible("versioned").pinned);
        expect(registry.pin("versioned", "1.9.0").has_value());
        expect(visible("versioned").descriptor == &FirstMinor9::kDescriptor) << "the pinned one";
        expect(visible("versioned").pinned);
        expect(registry.detach(FirstMinor9::kDescriptor).has_value());
        expect(visible("versioned").descriptor == &ThirdMinor11::kDescriptor) << "the highest again once the pinned one is gone";
        expect(visible("unknown").descriptor == nullptr);
        expect(visible("").descriptor == nullptr);
    };

    "Snapshot::moduleOf gives the record of the visible module of a block or scheduler name, none for a shadowed one"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor, ModuleOrigin::file).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor, ModuleOrigin::yamlBundle).has_value());
        expect(registry.attach(SchedulerModule::kDescriptor, ModuleOrigin::file).has_value());
        expect(registry.insert<Third>().has_value());
        const BlockRegistry::Snapshot snapshot = registry.snapshot();

        const ModuleRecord byName = snapshot.moduleOf(kSharedName);
        expect(byName.descriptor == &SecondMinor10::kDescriptor);
        expect(byName.origin == ModuleOrigin::yamlBundle);
        expect(snapshot.moduleOf("registry_test::Second").descriptor == &SecondMinor10::kDescriptor) << "by type name";
        expect(snapshot.moduleOf("registry_test::First").descriptor == nullptr) << "the name only the shadowed version has";
        expect(snapshot.moduleOf("registry_test::Scheduler").descriptor == &SchedulerModule::kDescriptor) << "a scheduler entry";
        expect(snapshot.moduleOf("registry_test::Scheduler").origin == ModuleOrigin::file);
        expect(snapshot.moduleOf("registry_test::Unknown").descriptor == nullptr);

        const ModuleRecord inserted = snapshot.moduleOf("registry_test::Third");
        expect(inserted.descriptor != nullptr);
        expect(inserted.descriptor != nullptr && std::string_view{inserted.descriptor->moduleId}.empty()) << "an insert<> block has no module id";
    };

    "a created scheduler has one owner and is destroyed with it"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(CountedSchedulerModule::kDescriptor).has_value());
        gCountedSchedulerDestructions = 0;
        {
            auto scheduler = registry.createScheduler("registry_test::CountedScheduler", {});
            expect(fatal(scheduler.has_value()));
            expect(eq(scheduler->use_count(), 1L));
            expect(eq(gCountedSchedulerDestructions, 0));
        }
        expect(eq(gCountedSchedulerDestructions, 1));
    };

    "a block is found by its registered name and by its type name"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());

        for (const std::string_view key : {kSharedName, std::string_view("registry_test::First")}) {
            expect(registry.contains(key)) << key;
            expect(eq(visibleTypeName(registry, key), std::string("registry_test::First"))) << key;
        }
        const auto snapshot = registry.snapshot();
        expect(eq(snapshot.registeredName("registry_test::First"), kSharedName)) << "the type name maps to the registered name";
        expect(eq(snapshot.registeredName(kSharedName), kSharedName));
        expect(eq(snapshot.registeredName("registry_test::Unknown"), std::string_view("registry_test::Unknown"))) << "an unknown name is returned as given";
    };

    "creating an unregistered block fails naming it"_test = [] {
        BlockRegistry registry;
        const auto    missing = registry.create("registry_test::Missing", {});
        expect(!missing.has_value());
        expect(missing.error().message.contains("registry_test::Missing")) << missing.error().message;
        expect(!registry.contains("registry_test::Missing"));
    };

    "a scheduler is created by name and by type name, and is not a block"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(SchedulerModule::kDescriptor).has_value());
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());

        for (const std::string_view key : {std::string_view("registry_test::Scheduler"), SchedulerModule::kSchedulers[0].typeName}) {
            expect(registry.containsScheduler(key)) << key;
            auto scheduler = registry.createScheduler(key, {});
            expect(fatal(scheduler.has_value())) << key;
            expect(fatal((*scheduler)->asBlockModel() != nullptr));
            expect((*scheduler)->asBlockModel()->typeName().contains("Simple")) << (*scheduler)->asBlockModel()->typeName();
        }
        expect(!registry.contains("registry_test::Scheduler")) << "a scheduler is no block";
        expect(!registry.create("registry_test::Scheduler", {}).has_value());
        expect(!registry.containsScheduler(kSharedName)) << "a block is no scheduler";
        const auto notAScheduler = registry.createScheduler(kSharedName, {});
        expect(!notAScheduler.has_value());
        expect(notAScheduler.error().message.contains(kSharedName)) << notAScheduler.error().message;
        const auto missing = registry.createScheduler("registry_test::Missing", {});
        expect(!missing.has_value());
        expect(missing.error().message.contains("registry_test::Missing")) << missing.error().message;
        expect(eq(countOf(registry.snapshot().schedulers()), 1UZ));
        expect(eq(countOf(registry.snapshot().blocks()), 1UZ));
    };

    "insert registers the plain sub-graph as a sub-graph"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<gr::Graph>().has_value());
        expect(registry.containsSubGraph("gr::Graph"));
        expect(!registry.contains("gr::Graph"));
        expect(!registry.containsScheduler("gr::Graph"));
        const auto subGraph = registry.createSubGraph("gr::Graph", {});
        expect(fatal(subGraph.has_value()));
        expect((*subGraph)->graph() != nullptr);
        expect((*subGraph)->asSchedulerModel() == nullptr);
        expect(eq((*subGraph)->typeName(), std::string("gr::Graph")));
        expect(eq(countOf(registry.snapshot().subgraphs()), 1UZ));
    };

    "a registry without the entry refuses the plain sub-graph, naming it"_test = [] {
        BlockRegistry registry;
        expect(!registry.containsSubGraph("gr::Graph"));
        const auto refused = registry.createSubGraph("gr::Graph", {});
        expect(!refused.has_value());
        expect(refused.error().message.contains("gr::Graph")) << refused.error().message;
    };

    "a module's three tables are found only as their own kind"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(ThreeTablesModule::kDescriptor).has_value());
        expect(registry.contains("registry_test::ThreeBlock") && !registry.containsScheduler("registry_test::ThreeBlock") && !registry.containsSubGraph("registry_test::ThreeBlock"));
        expect(registry.containsScheduler("registry_test::ThreeScheduler") && !registry.contains("registry_test::ThreeScheduler") && !registry.containsSubGraph("registry_test::ThreeScheduler"));
        expect(registry.containsSubGraph("registry_test::ThreeSubGraph") && !registry.contains("registry_test::ThreeSubGraph") && !registry.containsScheduler("registry_test::ThreeSubGraph"));
        expect(registry.createSubGraph("registry_test::ThreeSubGraph", {}).has_value());
        expect(!registry.createSubGraph("registry_test::ThreeScheduler", {}).has_value());
        expect(!registry.createScheduler("registry_test::ThreeSubGraph", {}).has_value());
        expect(eq(countOf(registry.snapshot().blocks()), 1UZ));
        expect(eq(countOf(registry.snapshot().schedulers()), 1UZ));
        expect(eq(countOf(registry.snapshot().subgraphs()), 1UZ));
    };

    "the views list the entries of visible modules only"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        expect(registry.attach(SecondMinor10::kDescriptor).has_value());
        const std::vector<std::string> typeNames = registry.snapshot().blocks() | std::views::transform([](const InstanceEntry& entry) { return std::string(entry.typeName); }) | std::ranges::to<std::vector>();
        expect(typeNames == std::vector<std::string>{"registry_test::Second"});
    };
};

const boost::ut::suite<"BlockRegistry runtime insertion"> insertTests = [] {
    using namespace boost::ut;

    "insert registers one block under its type name, or under an override name"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<First>().has_value());
        expect(registry.insert<Second, "=registry_test::Short">().has_value());
        expect(registry.contains("registry_test::First"));
        expect(registry.contains("registry_test::Short"));
        expect(eq(visibleTypeName(registry, "registry_test::Short"), std::string("registry_test::Second")));
        expect(registry.insert<First>().has_value()) << "the same block twice is a no-op";
        expect(eq(countOf(registry.snapshot().modules()), 2UZ));
    };

    "inserted blocks have no module id and are never shadowed: the earliest of a name wins"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<First, "=registry_test::Shared">().has_value());
        expect(registry.insert<Second, "=registry_test::Shared">().has_value());
        expect(eq(countOf(registry.snapshot().modules()), 2UZ));
        expect(eq(visibleTypeName(registry), std::string("registry_test::First")));
        expect(registry.contains("registry_test::Second")) << "the second block stays reachable by its type name";
    };

    "insert registers a scheduler type as a scheduler"_test = [] {
        BlockRegistry registry;
        expect(registry.insert<scheduler::Simple<>, "=registry_test::InsertedScheduler">().has_value());
        expect(registry.containsScheduler("registry_test::InsertedScheduler"));
        expect(!registry.contains("registry_test::InsertedScheduler"));
        expect(registry.createScheduler("registry_test::InsertedScheduler", {}).has_value());
    };
};

const boost::ut::suite<"BlockRegistry module lifetime"> lifetimeTests = [] {
    using namespace boost::ut;

    static const std::array<Descriptor, kMaxModules + 1UZ> filler = [] {
        std::array<Descriptor, kMaxModules + 1UZ> copies;
        copies.fill(FirstMinor9::kDescriptor);
        return copies;
    }();

    "a snapshot held across detach keeps the module alive and its slot taken until the last unpin"_test = [] {
        ModuleCounters counters;
        BlockRegistry  registry;
        ModuleRef      counted    = makeCounted(counters, FirstMinor9::kDescriptor, "1.0.0");
        const auto     descriptor = counted.get();
        expect(registry.attach(std::move(counted), ModuleOrigin::file).has_value());
        for (std::size_t i = 1UZ; i < kMaxModules; ++i) {
            expect(registry.attach(filler[i]).has_value()) << i;
        }

        std::optional<BlockRegistry::Snapshot> held;
        held.emplace(registry);
        expect(registry.detach(*descriptor).has_value());
        const auto refused = registry.detach(*descriptor);
        expect(!refused.has_value()) << "a second detach is refused";
        expect(eq(counters.released.load(), 0)) << "the snapshot keeps the module alive";
        expect(eq(std::string_view(descriptor->version), "1.0.0"sv)) << "its descriptor stays readable";
        expect(std::ranges::none_of(registry.snapshot().modules(), [descriptor](const ModuleRecord& record) { return record.descriptor == descriptor; })) << "a new snapshot does not list it";
        const auto full = registry.attach(filler[kMaxModules]);
        expect(!full.has_value()) << "the retired slot is not reusable while pinned";

        held.reset();
        expect(eq(counters.released.load(), 1)) << "the last unpin releases the module";
        expect(registry.attach(filler[kMaxModules]).has_value()) << "the slot is reused afterwards";
        expect(eq(counters.allocated.load(), 1));
    };

    "a heap module is released once, after both its detach and its last block are gone"_test = [] {
        ModuleCounters counters;
        BlockRegistry  registry;
        ModuleRef      first      = makeCounted(counters, FirstMinor9::kDescriptor, "1.0.0");
        const auto     descriptor = first.get();
        expect(registry.attach(std::move(first), ModuleOrigin::file).has_value());

        auto block = registry.create(kSharedName, {});
        expect(fatal(block.has_value()));
        const std::weak_ptr<BlockModel> observer = *block;
        expect(registry.detach(*descriptor).has_value());
        expect(eq(counters.released.load(), 0)) << "a live block holds the module";
        expect(!registry.contains(kSharedName));
        block->reset();
        expect(eq(counters.released.load(), 1)) << "released with the block although a weak_ptr keeps its control block";
        expect(observer.expired());

        ModuleRef  second           = makeCounted(counters, FirstMinor9::kDescriptor, "1.0.1");
        const auto secondDescriptor = second.get();
        expect(registry.attach(std::move(second), ModuleOrigin::file).has_value());
        expect(registry.create(kSharedName, {}).has_value()) << "the block is gone at the end of the statement";
        expect(eq(counters.released.load(), 1)) << "attached: the registry still holds it";
        expect(registry.detach(*secondDescriptor).has_value());
        expect(eq(counters.released.load(), 2)) << "no block left: released by the detach";
        expect(eq(counters.allocated.load(), 2));
    };

    "a module attached to two registries is released after the last detach and the last block"_test = [] {
        ModuleCounters counters;
        BlockRegistry  registryA;
        BlockRegistry  registryB;
        ModuleRef      shared     = makeCounted(counters, FirstMinor9::kDescriptor, "1.0.0");
        const auto     descriptor = shared.get();
        expect(registryA.attach(shared, ModuleOrigin::file).has_value());
        expect(registryB.attach(shared, ModuleOrigin::file).has_value());
        shared.reset();

        auto blockA = registryA.create(kSharedName, {});
        auto blockB = registryB.create(kSharedName, {});
        expect(fatal(blockA.has_value() && blockB.has_value()));
        expect(registryA.detach(*descriptor).has_value());
        expect(registryB.detach(*descriptor).has_value());
        expect(eq(counters.released.load(), 0));
        blockA->reset();
        expect(eq(counters.released.load(), 0)) << "the block of the other registry still holds it";
        blockB->reset();
        expect(eq(counters.released.load(), 1)) << "exactly once";
        expect(eq(counters.allocated.load(), 1));
    };

    "a scheduler created from a heap module keeps it until the scheduler is gone"_test = [] {
        ModuleCounters counters;
        BlockRegistry  registry;
        ModuleRef      counted    = makeCounted(counters, SchedulerModule::kDescriptor, "1.0.0");
        const auto     descriptor = counted.get();
        expect(registry.attach(std::move(counted), ModuleOrigin::file).has_value());

        auto scheduler = registry.createScheduler("registry_test::Scheduler", {});
        expect(fatal(scheduler.has_value()));
        expect(registry.detach(*descriptor).has_value());
        expect(eq(counters.released.load(), 0)) << "the scheduler holds the module";
        scheduler->reset();
        expect(eq(counters.released.load(), 1));
    };

    "the reference of a built-in module has no owner"_test = [] {
        BlockRegistry registry;
        expect(registry.attach(FirstMinor9::kDescriptor).has_value());
        const ModuleRef attached = registry.moduleOf(kSharedName);
        expect(fatal(attached != nullptr));
        expect(eq(attached.use_count(), 0L)) << "an aliasing pointer of an empty owner: no control block";
        expect(registry.insert<Second>().has_value());
        expect(eq(registry.moduleOf("registry_test::Second").use_count(), 0L));
    };

    "concurrent creates meet no missing module while another thread attaches, upgrades and detaches"_test = [] {
        using Always                            = BlockModule<First, "mt-always", "1.0.0", "=registry_test::Always">;
        using Upgraded                          = BlockModule<Second, "mt-upgraded", "1.0.0", "=registry_test::Upgraded">;
        using Flapping                          = BlockModule<Third, "mt-flapping", "1.0.0", "=registry_test::Flapping">;
        constexpr std::size_t kCreators         = 4UZ;
        constexpr std::size_t kCreatesPerThread = 3000UZ;
        constexpr std::size_t kKeepEvery        = 5UZ;
        constexpr std::size_t kChurnRounds      = 300UZ;

        ModuleCounters   counters;
        BlockRegistry    registry;
        std::atomic<int> missing{0};
        std::atomic<int> churnRefused{0};

        ModuleRef         always           = makeCounted(counters, Always::kDescriptor, "1.0.0");
        const Descriptor* alwaysDescriptor = always.get();
        ModuleRef         upgraded         = makeCounted(counters, Upgraded::kDescriptor, "1.0.0");
        const Descriptor* newestUpgraded   = upgraded.get();
        expect(registry.attach(std::move(always), ModuleOrigin::file).has_value());
        expect(registry.attach(std::move(upgraded), ModuleOrigin::file).has_value());

        std::latch                startTogether(kCreators + 1UZ);
        std::vector<std::jthread> threads;
        for (std::size_t creator = 0UZ; creator < kCreators; ++creator) {
            threads.emplace_back([&] {
                std::vector<std::shared_ptr<BlockModel>> kept;
                startTogether.arrive_and_wait();
                for (std::size_t i = 0UZ; i < kCreatesPerThread; ++i) {
                    for (const std::string_view name : {"registry_test::Always"sv, "registry_test::Upgraded"sv}) {
                        auto block = registry.create(name, {});
                        if (!block) {
                            ++missing;
                        } else if (i % kKeepEvery == 0UZ) {
                            kept.push_back(std::move(*block));
                        }
                    }
                    [[maybe_unused]] const auto flapping = registry.create("registry_test::Flapping", {}); // present or not: only its lifetime counts
                }
            });
        }
        threads.emplace_back([&] {
            startTogether.arrive_and_wait();
            for (std::size_t round = 1UZ; round <= kChurnRounds; ++round) {
                ModuleRef         newer           = makeCounted(counters, Upgraded::kDescriptor, std::format("1.0.{}", round));
                const Descriptor* newerDescriptor = newer.get();
                churnRefused += registry.attach(std::move(newer), ModuleOrigin::file).has_value() ? 0 : 1;
                churnRefused += registry.detach(*std::exchange(newestUpgraded, newerDescriptor)).has_value() ? 0 : 1;

                ModuleRef         flapping           = makeCounted(counters, Flapping::kDescriptor, "1.0.0");
                const Descriptor* flappingDescriptor = flapping.get();
                churnRefused += registry.attach(std::move(flapping), ModuleOrigin::file).has_value() ? 0 : 1;
                churnRefused += registry.detach(*flappingDescriptor).has_value() ? 0 : 1;
            }
        });
        threads.clear();

        expect(eq(missing.load(), 0)) << "an always-attached or upgraded module was reported missing";
        expect(eq(churnRefused.load(), 0));
        expect(eq(counters.allocated.load(), static_cast<int>(2UZ + 2UZ * kChurnRounds)));
        expect(ge(counters.allocated.load(), counters.released.load()));
        expect(registry.detach(*alwaysDescriptor).has_value());
        expect(registry.detach(*newestUpgraded).has_value());
        expect(eq(counters.released.load(), counters.allocated.load())) << "every counted module is released exactly once";
    };
};

namespace {
using std::declval;

static_assert(noexcept(declval<BlockRegistry&>().attach(declval<const Descriptor&>())));
static_assert(noexcept(declval<BlockRegistry&>().attach(declval<const Descriptor&>(), declval<ModuleOrigin&>())));
static_assert(noexcept(declval<BlockRegistry&>().attach(declval<ModuleRef>(), declval<ModuleOrigin&>())));
static_assert(noexcept(declval<BlockRegistry&>().detach(declval<const Descriptor&>())));
static_assert(noexcept(declval<BlockRegistry&>().pin(declval<std::string_view&>(), declval<std::string_view&>())));
static_assert(noexcept(declval<BlockRegistry&>().insert<First, "=x">()));
static_assert(noexcept(declval<const BlockRegistry&>().create(declval<std::string_view&>(), declval<const property_map&>())));
static_assert(noexcept(declval<const BlockRegistry&>().createScheduler(declval<std::string_view&>(), declval<const property_map&>())));
static_assert(noexcept(declval<const BlockRegistry&>().contains(declval<std::string_view&>())));
static_assert(noexcept(declval<const BlockRegistry&>().containsScheduler(declval<std::string_view&>())));
static_assert(noexcept(declval<const BlockRegistry&>().containsSubGraph(declval<std::string_view&>())));
static_assert(noexcept(declval<const BlockRegistry&>().snapshot()));
static_assert(noexcept(declval<const BlockRegistry&>().moduleOf(declval<std::string_view&>())));
static_assert(noexcept(declval<const BlockRegistry::Snapshot&>().registeredName(declval<std::string_view&>())));
static_assert(noexcept(declval<const BlockRegistry::Snapshot&>().visibleModule(declval<std::string_view&>())));
static_assert(noexcept(declval<const BlockRegistry::Snapshot&>().moduleOf(declval<std::string_view&>())));
static_assert(noexcept(declval<const BlockRegistry::Snapshot&>().blocks()));
static_assert(noexcept(declval<const BlockRegistry::Snapshot&>().schedulers()));
static_assert(noexcept(declval<const BlockRegistry::Snapshot&>().subgraphs()));
static_assert(noexcept(declval<const BlockRegistry::Snapshot&>().modules()));
static_assert(!std::is_copy_constructible_v<BlockRegistry::Snapshot> && !std::is_move_constructible_v<BlockRegistry::Snapshot>);
static_assert(noexcept(module::compareVersions(declval<std::string_view&>(), declval<std::string_view&>())));
} // namespace

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
