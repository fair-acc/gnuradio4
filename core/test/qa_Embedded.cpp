#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <memory_resource>
#include <new>
#include <string_view>
#include <tuple>
#include <vector>

#include <boost/ut.hpp>

#include <gnuradio-4.0/BlockMerging.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/BlockTraits.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/MemoryAllocators.hpp>
#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/PluginLoader.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

#include "EmbeddedDemoBlocks.hpp"

using namespace boost::ut;
using namespace gr::testing::embedded;

// armed-window counter over ::operator new — tests scope-arm the sentinel so boost::ut's own
// reporting allocations don't poison the delta.
namespace {
std::atomic<std::size_t> gGlobalNewCount{0UZ};
std::atomic<bool>        gGlobalNewArmed{false};

struct GlobalNewSentinel {
    std::size_t baseline;
    explicit GlobalNewSentinel() noexcept : baseline(gGlobalNewCount.load(std::memory_order_relaxed)) { gGlobalNewArmed.store(true, std::memory_order_release); }
    ~GlobalNewSentinel() { gGlobalNewArmed.store(false, std::memory_order_release); }

    GlobalNewSentinel(const GlobalNewSentinel&)            = delete;
    GlobalNewSentinel& operator=(const GlobalNewSentinel&) = delete;
    GlobalNewSentinel(GlobalNewSentinel&&)                 = delete;
    GlobalNewSentinel& operator=(GlobalNewSentinel&&)      = delete;

    [[nodiscard]] std::size_t delta() const noexcept { return gGlobalNewCount.load(std::memory_order_relaxed) - baseline; }
};
} // namespace

// noinline keeps the operator-new / operator-delete pair from folding into a raw malloc → free
// chain at -Os, which would otherwise trip -Wmismatched-new-delete.
[[gnu::noinline]] void* operator new(std::size_t n) {
    void* p = std::malloc(n == 0UZ ? 1UZ : n);
    if (gGlobalNewArmed.load(std::memory_order_acquire)) {
        gGlobalNewCount.fetch_add(1UZ, std::memory_order_relaxed);
    }
    if (p == nullptr) {
        std::abort(); // -fno-exceptions: cannot throw std::bad_alloc
    }
    return p;
}

[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }

// every demo block must be noexcept on its processing path — the AOT build cannot
// catch user-block throws, so the no-exception promise is locked in at compile time.
static_assert(gr::HasNoexceptProcessFunction<scale<int, 2>>);
static_assert(gr::HasNoexceptProcessFunction<scale<int, -1>>);
static_assert(gr::HasNoexceptProcessFunction<adder<int>>);
static_assert(gr::HasNoexceptProcessFunction<duplicate<int>>);
static_assert(gr::HasNoexceptProcessFunction<CountSource<int>>);
static_assert(gr::HasNoexceptProcessFunction<ExpectSink<int>>);

// observable sink for the MCU run-loop test: counts consumed samples through a file-local atomic so the
// fused (merge-composed) terminator's work() execution can be verified from outside the block.
namespace {
std::atomic<long long> gMcuSinkCount{0};

struct EmbeddedLogSnapshot {
    std::array<gr::log::LogRecord, gr::log::HistoryLoggerBackend::kCapacity> records{};
    std::size_t                                                              count{};
};

void collectEmbeddedLog(const gr::log::LogRecord& record, void* user) noexcept {
    auto& snapshot = *static_cast<EmbeddedLogSnapshot*>(user);
    if (snapshot.count < snapshot.records.size()) {
        snapshot.records[snapshot.count++] = record;
    }
}

EmbeddedLogSnapshot snapshot(gr::log::HistoryLoggerBackend& backend) noexcept {
    EmbeddedLogSnapshot result;
    std::ignore = backend.snapshot(collectEmbeddedLog, &result);
    return result;
}

gr::log::LogRecord embeddedLogRecord(gr::log::Level level, std::string_view text, std::uint32_t line) noexcept {
    gr::log::LogRecord record{};
    auto               store = []<std::size_t N>(char(&dst)[N], std::uint16_t& length, std::string_view value) noexcept {
        const std::size_t n = std::min(value.size(), N - 1UZ);
        if (n > 0UZ) {
            std::copy_n(value.data(), n, dst);
        }
        dst[n] = '\0';
        length = static_cast<std::uint16_t>(n);
        return value.size() > n;
    };

    record.level             = level;
    record.line              = line;
    record.timestampNanos    = 1'725'000'000'000'000'000ULL;
    record.textTruncated     = store(record.text, record.textLength, text);
    record.locationTruncated = store(record.location, record.locationLength, "qa_Embedded.cpp");
    return record;
}

struct ScopedEmbeddedLogBackend {
    gr::log::Backend* previous;

    explicit ScopedEmbeddedLogBackend(gr::log::Backend& backend) noexcept : previous(gr::log::setBackend(&backend)) {}
    ~ScopedEmbeddedLogBackend() { std::ignore = gr::log::setBackend(previous); }
};
} // namespace

template<typename T>
struct McuCountSink : gr::Block<McuCountSink<T>> {
    gr::PortIn<T> in;

    GR_MAKE_REFLECTABLE(McuCountSink, in);

    constexpr void processOne(T) noexcept { gMcuSinkCount.fetch_add(1, std::memory_order_relaxed); }
};
static_assert(gr::HasNoexceptProcessFunction<McuCountSink<int>>);

const boost::ut::suite<"Embedded freestanding (compiled with -fno-rtti)"> _embedded = [] {
    // info/debug/trace are compiled out unless kDebugBuild — there is no runtime level threshold
    "gr::log front-end publishes without RTTI or exceptions"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedEmbeddedLogBackend      scoped(capture);

        gr::log::failure("embedded failure");
        gr::log::error("embedded error");
        gr::log::warning("embedded warning");
        gr::log::info("embedded info");
        gr::log::debug("embedded debug");
        gr::log::trace("embedded trace");

        constexpr std::size_t expectedRecords = gr::meta::kDebugBuild ? 6UZ : 3UZ;
        const auto            records         = snapshot(capture);
        expect(eq(records.count, expectedRecords));
        constexpr std::uint64_t expectedPublished = expectedRecords;
        expect(eq(capture.published(), expectedPublished));
        expect(records.records[0].level == gr::log::Level::failure);
        expect(records.records[1].level == gr::log::Level::error);
        expect(records.records[2].level == gr::log::Level::warning);
        expect(std::string_view{records.records[2].location, records.records[2].locationLength}.contains(std::string_view{"qa_Embedded.cpp"}));
        if constexpr (gr::meta::kDebugBuild) {
            expect(records.records[3].level == gr::log::Level::info);
            expect(records.records[4].level == gr::log::Level::debug);
            expect(records.records[5].level == gr::log::Level::trace);
        }
    };

    "merge-API: 2x in -> adder -> scale-by-2 -> scale-by-minus1"_test = [] {
        auto merged = gr::MergeByIndex<scale<int, -1>, 0, //
            gr::MergeByIndex<scale<int, 2>, 0, adder<int>, 0>, 0>();

        std::array<int, 4> a = {1, 2, 3, 4};
        std::array<int, 4> b = {10, 10, 10, 10};

        int r = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            r += merged.processOne(a[i], b[i]);
        }
        expect(eq(r, 20)) << "Σ (-2(a + b)) for a=[1,2,3,4], b=[10,10,10,10]";
    };

    "merge-API: duplicate -> scale-by-2 (port-index resolution)"_test = [] {
        auto merged = gr::MergeByIndex<duplicate<int>, 0, scale<int, 2>, 0>();
        static_assert(std::same_as<decltype(merged)::ReturnType, std::tuple<int, int>>);

        std::array<int, 4> a = {1, 2, 3, 4};
        for (std::size_t i = 0; i < 4; ++i) {
            auto [r1, r2] = merged.processOne(a[i]);
            expect(eq(r1, a[i])) << "duplicate's remaining output (tuple element 0)";
            expect(eq(r2, a[i] * 2)) << "scaled output (tuple element 1)";
        }
    };

    "merge-API: scale-by-2 -> adder (named-port resolution)"_test = [] {
        auto merged = gr::Merge<scale<int, 2>, "scaled", adder<int>, "addend1">();

        std::array<int, 4> a = {1, 2, 3, 4};
        std::array<int, 4> b = {10, 10, 10, 10};

        int r = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            r += merged.processOne(a[i], b[i]);
        }
        expect(eq(r, 60)) << "Σ (2a + b) for a=[1,2,3,4], b=[10,10,10,10]";
    };

    "merge-API: nested duplicate -> scale + scale (chain reuse)"_test = [] {
        auto merged = gr::Merge<                                          //
            gr::Merge<duplicate<int>, "out0", scale<int, 2>, "original">, //
            "out1", scale<int, 2>, "original">();

        std::array<int, 4> a = {1, 2, 3, 4};
        for (std::size_t i = 0; i < 4; ++i) {
            auto [r1, r2] = merged.processOne(a[i]);
            expect(eq(r1, a[i] * 2)) << "first scaled output";
            expect(eq(r2, a[i] * 2)) << "second scaled output";
        }
    };

    "merge-API: CountSource -> ExpectSink (source-to-sink terminator)"_test = [] {
        auto merged = gr::MergeByIndex<CountSource<int>, 0, ExpectSink<int>, 0>();
        merged.processOne();
        expect(true) << "graph executes without throwing or allocating";
    };

    "merge-API: CountSource -> scale-by-2"_test = [] {
        auto merged = gr::Merge<CountSource<int>, "random", scale<int, 2>, "original">();
        expect(eq(merged.processOne(), 84)) << "42 * 2";
    };

    "PMR-backed run: arena + CountingResource + std::pmr::vector results sink"_test = [] {
        // 4 KiB static arena — embedded SRAM budget. CountingResource wraps it so we can
        // assert the test path's allocations stayed inside the arena and produced no leak.
        gr::pmr::OwnedStaticArenaResource<4096UZ> arena;
        gr::allocator::pmr::CountingResource      counter;
        counter.upstream = &arena;

        auto                  merged = gr::Merge<scale<int, 2>, "scaled", adder<int>, "addend1">();
        std::pmr::vector<int> results{&counter};
        results.reserve(64UZ);

        const std::size_t bytesAfterReserve = arena.used();
        expect(eq(bytesAfterReserve, 64UZ * sizeof(int))) << "reserve(64) consumes exactly int[64]";
        expect(eq(counter.allocCount, 1UZ));

        for (int i = 0; i < 64; ++i) {
            results.push_back(merged.processOne(i, 10));
        }
        expect(eq(results.size(), 64UZ));
        expect(eq(arena.used(), bytesAfterReserve)) << "no reallocation inside reserved capacity";
        expect(eq(counter.allocCount, 1UZ)) << "still one allocation total";
        expect(eq(results[0], 10)) << "(2*0) + 10";
        expect(eq(results[63], 136)) << "(2*63) + 10";
    };
};

const boost::ut::suite<"merge-API zero global-heap (qa-local ::operator new sentinel)"> _noHeap = [] {
    "HistoryLoggerBackend publish snapshot drain is heap-free"_test = [] {
        EmbeddedLogSnapshot snapshotState;
        EmbeddedLogSnapshot drainedState;
        std::size_t         snapshotCount = 0UZ;
        std::size_t         drainedCount  = 0UZ;

        {
            GlobalNewSentinel             sentinel;
            gr::log::HistoryLoggerBackend history;

            for (std::size_t i = 0UZ; i < gr::log::HistoryLoggerBackend::kCapacity + 3UZ; ++i) {
                const auto record = embeddedLogRecord(gr::log::Level::warning, "history heap-free", static_cast<std::uint32_t>(100UZ + i));
                expect(history.publish(record));
            }
            snapshotCount = history.snapshot(collectEmbeddedLog, &snapshotState);
            drainedCount  = history.drain(collectEmbeddedLog, &drainedState);
            history.clear();

            expect(eq(sentinel.delta(), 0UZ)) << "HistoryLoggerBackend must not reach ::operator new";
        }

        expect(eq(snapshotCount, gr::log::HistoryLoggerBackend::kCapacity));
        expect(eq(drainedCount, gr::log::HistoryLoggerBackend::kCapacity));
        expect(eq(snapshotState.count, gr::log::HistoryLoggerBackend::kCapacity));
        expect(eq(drainedState.count, gr::log::HistoryLoggerBackend::kCapacity));
        expect(eq(snapshotState.records[0].line, 103U));
        expect(eq(std::string_view{snapshotState.records[0].text, snapshotState.records[0].textLength}, std::string_view{"history heap-free"}));
    };

    // proves the buffer layer is allocation-free for size 0.
    "CircularBuffer(0) over a CountingResource hits neither PMR nor global new"_test = [] {
        gr::allocator::pmr::CountingResource counter;
        GlobalNewSentinel                    sentinel;
        gr::CircularBuffer<int>              empty(0UZ, std::pmr::polymorphic_allocator<int>(&counter));
        auto                                 w = empty.new_writer();
        auto                                 r = empty.new_reader();
        std::ignore                            = w;
        std::ignore                            = r;
        expect(eq(counter.allocCount, 0UZ)) << "PMR resource untouched";
        expect(eq(sentinel.delta(), 0UZ)) << "global new untouched";
    };

#ifdef GR_ENABLE_BLOCK_REGISTRY
    "attaching a module descriptor and looking its blocks up allocates nothing"_test = [] {
        gr::BlockRegistry registry;
        bool              attached  = false;
        bool              found     = false;
        bool              typeKnown = false;
        std::string_view  registered;
        GlobalNewSentinel sentinel;
        attached  = registry.insert<CountSource<int>, "=count_source">().has_value();
        found     = registry.contains("count_source");
        typeKnown = registry.contains(gr::meta::type_name<CountSource<int>>());
        {
            const gr::BlockRegistry::Snapshot snapshot = registry.snapshot();
            registered                                 = snapshot.registeredName(gr::meta::type_name<CountSource<int>>());
        }
        expect(eq(sentinel.delta(), 0UZ)) << "attach and lookup must not reach ::operator new";
        expect(attached && found && typeKnown);
        expect(eq(registered, std::string_view{"count_source"}));
    };
#endif

    // construction may still hit global new (Block ctor std::format) — arm the sentinel
    // only across the steady-state loop.
    "merge-API steady-state loop is heap-free (construction excluded)"_test = [] {
        gr::pmr::OwnedStaticArenaResource<4096UZ> arena;
        std::pmr::vector<int>                     results{&arena};
        results.reserve(64UZ);

        auto merged = gr::Merge<scale<int, 2>, "scaled", adder<int>, "addend1">();

        {
            GlobalNewSentinel sentinel;
            for (int i = 0; i < 64; ++i) {
                results.push_back(merged.processOne(i, 10));
            }
            expect(eq(sentinel.delta(), 0UZ)) << "merge-API processOne loop must never reach ::operator new";
        }

        expect(eq(results.size(), 64UZ));
        expect(eq(results[0], 10));
        expect(eq(results[63], 136));
    };

    // NoHeapResource as the default — aborts on any consumer of get_default_resource() in
    // the loop body. Construction stays on the process default; the swap is scoped.
    "merge-API steady-state under NoHeapResource as default"_test = [] {
        gr::pmr::OwnedStaticArenaResource<4096UZ> arena;
        std::pmr::vector<int>                     results{&arena};
        results.reserve(64UZ);

        auto merged = gr::Merge<scale<int, 2>, "scaled", adder<int>, "addend1">();

        gr::allocator::pmr::NoHeapResource        noHeap;
        gr::allocator::pmr::ScopedDefaultResource scoped(&noHeap);
        for (int i = 0; i < 64; ++i) {
            results.push_back(merged.processOne(i, 10));
        }
        expect(eq(results.size(), 64UZ));
        expect(eq(results[63], 136));
    };

    // PortMetaInfo::auto_update routes ~20 tree nodes through std::pmr::get_default_resource();
    // installing the arena before construction keeps ::operator new untouched.
    "default-constructed Port allocates nothing globally (arena-as-default)"_test = [] {
        gr::pmr::OwnedStaticArenaResource<8192UZ> arena;
        gr::allocator::pmr::ScopedDefaultResource scoped(&arena);
        GlobalNewSentinel                         sentinel;
        gr::PortIn<int>                           in;
        gr::PortOut<int>                          out;
        expect(eq(in.bufferSize(), 0UZ));
        expect(eq(out.bufferSize(), 0UZ));
        expect(eq(sentinel.delta(), 0UZ)) << "zero-capacity Port default ctor must not touch global new";
        expect(gt(arena.used(), 0UZ)) << "auto_update's tree nodes must have landed on the arena";
    };

    // construction + steady-state under an arena default: zero global new (pmr-backed strings/settings/type-names).
    "merge-API construction + steady-state run never hits ::operator new"_test = [] {
        gr::pmr::OwnedStaticArenaResource<65536UZ> arena;
        std::pmr::vector<int>                      results{&arena};
        results.reserve(64UZ);

        gr::allocator::pmr::ScopedDefaultResource scoped(&arena);
        GlobalNewSentinel                         sentinel;
        auto                                      merged = gr::Merge<scale<int, 2>, "scaled", adder<int>, "addend1">();
        for (int i = 0; i < 64; ++i) {
            results.push_back(merged.processOne(i, 10));
        }
        const std::size_t hits = sentinel.delta(); // capture before std::format allocates
        gr::log::info("merge-API global-new hits: {}", hits);
#ifndef __EMSCRIPTEN__ // emscripten libc++ does a few non-pmr allocations during block construction; invariant holds on native/MCU targets
        expect(eq(hits, 0UZ)) << "merge-API construction + steady-state must not reach ::operator new";
#endif
        expect(eq(results.size(), 64UZ));
        expect(eq(results[0], 10));
        expect(eq(results[63], 136));
    };

    // MCU superloop: setup may allocate, but steady-state must touch neither global new nor the (non-reclaiming) arena.
    // freestanding analogue of the gr::Graph + scheduler::Simple proof in qa_NoHeapScheduler.cpp.
    "MCU superloop: 10k-cycle merge-API steady-state allocates neither global heap nor arena"_test = [] {
        gr::pmr::OwnedStaticArenaResource<1UZ << 18U> arena;
        gr::allocator::pmr::ScopedDefaultResource     scoped(&arena);

        std::pmr::vector<int> results{&arena};
        results.reserve(10'000UZ);
        auto merged = gr::Merge<scale<int, 2>, "scaled", adder<int>, "addend1">();

        results.push_back(merged.processOne(0, 10)); // prime: settle first-touch state on the arena
        const std::size_t usedAfterPrime = arena.used();

        {
            GlobalNewSentinel sentinel;
            for (int cycle = 1; cycle < 10'000; ++cycle) {
                results.push_back(merged.processOne(cycle, 10));
            }
            expect(eq(sentinel.delta(), 0UZ)) << "steady-state superloop must not reach ::operator new";
        }
        expect(eq(arena.used(), usedAfterPrime)) << "steady-state superloop must not grow the bump arena";
        expect(eq(results.size(), 10'000UZ));
        expect(eq(results[0], 10));
        expect(eq(results[9999], 20008)); // (2 * 9999) + 10
    };
};

const boost::ut::suite<"MCU run-loop (work + periodic processScheduledMessages)"> _mcuRunLoop = [] {
    "10k-cycle work() + processScheduledMessages() superloop allocates nothing in steady state"_test = [] {
        gr::pmr::OwnedStaticArenaResource<1UZ << 18U> arena;
        gr::allocator::pmr::ScopedDefaultResource     scoped(&arena);

        auto            merged = gr::MergeByIndex<CountSource<int>, 0, McuCountSink<int>, 0>();
        const long long before = gMcuSinkCount.load(std::memory_order_relaxed);

        std::ignore = merged.work(64UZ); // prime: settle first-touch state on the arena
        merged.processScheduledMessages();
        const std::size_t usedAfterPrime = arena.used();

        {
            GlobalNewSentinel sentinel;
            for (int cycle = 0; cycle < 10'000; ++cycle) {
                std::ignore = merged.work(64UZ);
                merged.processScheduledMessages(); // periodic message processing (MCU run() also services other tasks)
            }
            expect(eq(sentinel.delta(), 0UZ)) << "MCU work()+processScheduledMessages() loop must not reach ::operator new";
        }
        expect(eq(arena.used(), usedAfterPrime)) << "MCU loop must not grow the bump arena";
        expect(gt(gMcuSinkCount.load(std::memory_order_relaxed) - before, 0LL)) << "work() must actually execute the blocks (sink consumed samples)";
    };
};

const boost::ut::suite<"MCU superloop on real gr::Graph + Simple<externalStep>"> _mcuRealGraph = [] {
    using enum gr::lifecycle::State;
    "10k-cycle Graph + Simple<externalStep> step() superloop allocates nothing in steady state"_test = [] {
        auto                arena = std::make_unique<gr::pmr::OwnedStaticArenaResource<1UZ << 23U>>(); // 8 MiB: setup headroom (steady-state is what is measured)
        gr::ResourceProfile profile{.data = arena.get(), .tag = arena.get(), .mechanics = arena.get()};

        gr::Graph graph(profile);
        auto&     src = graph.emplaceBlock<CountSource<int>>();
        auto&     snk = graph.emplaceBlock<ExpectSink<int>>();
        expect(graph.connect<"random", "sink">(src, snk, {.minBufferSize = 4096UZ}).has_value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.changeStateTo(INITIALISED).has_value());
        expect(sched.changeStateTo(RUNNING).has_value()) << "externalStep start() must prime to RUNNING without spawning a worker";

        gr::allocator::pmr::ScopedDefaultResource scoped(arena.get());
        for (int i = 0; i < 8; ++i) { // warm-up: settle first-touch lazy state before measuring
            std::ignore = sched.step();
        }
        const std::size_t usedAfterWarmup = arena->used();

        std::size_t hits      = 0UZ;
        std::size_t performed = 0UZ;
        {
            GlobalNewSentinel sentinel;
            for (int cycle = 0; cycle < 10'000; ++cycle) {
                performed += sched.step().performed_work;
            }
            hits = sentinel.delta();
        }
        const std::size_t growth = arena->used() - usedAfterWarmup;
        gr::log::info("real-graph steady-state global-new hits: {}, arena growth: {} bytes", hits, growth);
        expect(gt(performed, 0UZ)) << "superloop must actually execute work";
        expect(eq(hits, 0UZ)) << "steady-state superloop must not reach ::operator new";
        expect(eq(growth, 0UZ)) << "steady-state superloop must not grow the bump arena";

        std::ignore = sched.changeStateTo(REQUESTED_STOP);
        std::ignore = sched.changeStateTo(STOPPED);
    };
};

const boost::ut::suite<"message-driven settings (no exceptions)"> _messageSettings = [] {
    using namespace gr;
    using enum gr::lifecycle::State;

    "a Settings message changes a block's setting between two steps of a running externalStep scheduler"_test = [] {
        gr::Graph graph;
        auto&     source = graph.emplaceBlock<CountSource<int>>();
        auto&     sink   = graph.emplaceBlock<ExpectSink<int>>();
        expect(graph.connect<"random", "sink">(source, sink).has_value());
        const std::string sourceName(source.unique_name.value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.changeStateTo(INITIALISED).has_value());
        expect(sched.changeStateTo(RUNNING).has_value());

        gr::MsgPortOut toScheduler;
        expect(toScheduler.connect(sched.msgIn).has_value());
        gr::emit<message::Command::Set>(toScheduler, property_map{{"name", "renamed"}}, {.endpoint = block::property::kSetting, .serviceName = sourceName});

        std::ignore = sched.step(); // the scheduler forwards the message to the block, which stages it
        std::ignore = sched.step(); // the block applies it before its next work
        expect(source.name.value == "renamed") << "the staged setting is applied within two steps";

        std::ignore = sched.changeStateTo(REQUESTED_STOP);
        std::ignore = sched.changeStateTo(STOPPED);
    };
};

// block registry is needed to resolve typenames
#ifdef GR_ENABLE_BLOCK_REGISTRY
namespace {
gr::PluginLoader makeEmbeddedLoader(gr::BlockRegistry& registry) {
    expect(registry.insert<CountSource<int>, "=count_source">().has_value()) << "failed to register count_source";
    expect(registry.insert<ExpectSink<int>, "=expect_sink">().has_value()) << "failed to register expect_sink";
    expect(registry.insert<scale<int, 2>, "=scale_by_2">().has_value()) << "failed to register scale_by_2";
    expect(registry.insert<scale<int, 3>, "=scale_by_3">().has_value()) << "failed to register scale_by_3";
    static const std::vector<std::string> noPlugins;
    return gr::PluginLoader(registry, noPlugins);
}
} // namespace

const boost::ut::suite<"yaml import + scheduler graph-mutation (no exceptions)"> _yamlImport = [] {
    using namespace gr;
    using enum gr::lifecycle::State;

    "loadGrc parses a two-block graph from a raw string"_test = [] {
        BlockRegistry registry;
        PluginLoader  loader = makeEmbeddedLoader(registry);

        constexpr std::string_view yaml = R"(
blocks:
  - id: count_source
    parameters:
      name: source
  - id: expect_sink
    parameters:
      name: sink
connections:
  - [source, [0, 0], sink, [0, 0]]
)";

        auto graphResult = gr::loadGrc(loader, yaml);
        expect(graphResult.has_value()) << [&] { return graphResult ? std::string{} : graphResult.error().message; };
        if (!graphResult) {
            return;
        }

        auto& graph = *graphResult; // gr::meta::indirect<gr::Graph>
        expect(eq(graph->blocks().size(), 2UZ)) << "source + sink emplaced from yaml";
        expect(eq(graph->edges().size(), 1UZ)) << "single source->sink edge parsed from yaml";
    };

    "emplaceBlock message adds a block to a running externalStep scheduler"_test = [] {
        BlockRegistry registry;
        PluginLoader  loader = makeEmbeddedLoader(registry);

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> sched;
        sched.attachBlockLoader(loader);
        expect(sched.exchange(gr::Graph()).has_value());
        expect(sched.changeStateTo(INITIALISED).has_value());
        expect(sched.changeStateTo(RUNNING).has_value()) << "externalStep start() primes to RUNNING without a worker";
        expect(eq(sched.graph().blocks().size(), 0UZ)) << "graph starts empty";

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(sched.msgIn).has_value()) << "connect client -> scheduler.msgIn";
        expect(sched.msgOut.connect(fromScheduler).has_value()) << "connect scheduler.msgOut -> client";

        gr::emit<message::Command::Set>(toScheduler, //
            property_map{{"type", "count_source"}, {"properties", property_map{}}}, {.endpoint = scheduler::property::kEmplaceBlock, .serviceName = sched.unique_name});

        sched.processScheduledMessages();

        expect(eq(sched.graph().blocks().size(), 1UZ)) << "emplaceBlock message added one block";
        expect(sched.graph().blocks()[0]->state() == RUNNING) << "the scheduler adopts and starts the emplaced block";
        std::ignore = sched.step();
        expect(sched.graph().blocks()[0]->state() == STOPPED) << "step() works the block once: with nothing downstream it stops itself (disconnect_on_done)";

        const auto available = fromScheduler.streamReader().available();
        expect(gt(available, 0UZ)) << "scheduler must reply to the emplace request";
        ReaderSpanLike auto replies  = fromScheduler.streamReader().get(available);
        const bool          emplaced = std::ranges::any_of(replies, [](const Message& reply) { return reply.endpoint == scheduler::property::kBlockEmplaced; });
        expect(replies.consume(replies.size()));
        expect(emplaced) << "reply endpoint is BlockEmplaced";

        std::ignore = sched.changeStateTo(REQUESTED_STOP);
        std::ignore = sched.changeStateTo(STOPPED);
    };

#if defined(EMBEDDED)
    "without a block loader, an emplaceBlock message is answered with an error"_test = [] {
        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> sched;
        expect(sched.exchange(gr::Graph()).has_value());
        expect(sched.changeStateTo(INITIALISED).has_value());
        expect(sched.changeStateTo(RUNNING).has_value());

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(sched.msgIn).has_value());
        expect(sched.msgOut.connect(fromScheduler).has_value());
        gr::emit<message::Command::Set>(toScheduler, property_map{{"type", "count_source"}, {"properties", property_map{}}}, {.endpoint = scheduler::property::kEmplaceBlock, .serviceName = sched.unique_name});
        sched.processScheduledMessages();

        expect(eq(sched.graph().blocks().size(), 0UZ));
        const auto          available = fromScheduler.streamReader().available();
        ReaderSpanLike auto replies   = fromScheduler.streamReader().get(available);
        const bool          refused   = std::ranges::any_of(replies, [](const Message& reply) { return reply.endpoint == scheduler::property::kEmplaceBlock && !reply.data.has_value() && reply.data.error().message.contains("attachBlockLoader"); });
        expect(replies.consume(replies.size()));
        expect(refused) << "the requester gets an error reply instead of waiting for one";

        std::ignore = sched.changeStateTo(REQUESTED_STOP);
        std::ignore = sched.changeStateTo(STOPPED);
    };
#endif

    "a ReplaceBlock message swaps a block in the graph of a running externalStep scheduler"_test = [] {
        BlockRegistry registry;
        PluginLoader  loader = makeEmbeddedLoader(registry);

        gr::Graph graph;
        auto&     source  = graph.emplaceBlock<CountSource<int>>();
        auto&     doubler = graph.emplaceBlock<scale<int, 2>>();
        auto&     sink    = graph.emplaceBlock<ExpectSink<int>>();
        expect(graph.connect<"random", "original">(source, doubler).has_value());
        expect(graph.connect<"scaled", "sink">(doubler, sink).has_value());
        const std::string replacedName(doubler.unique_name.value());

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> sched;
        sched.attachBlockLoader(loader);
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.changeStateTo(INITIALISED).has_value());
        expect(sched.changeStateTo(RUNNING).has_value());

        gr::MsgPortOut toScheduler;
        gr::MsgPortIn  fromScheduler;
        expect(toScheduler.connect(sched.msgIn).has_value());
        expect(sched.msgOut.connect(fromScheduler).has_value());
        gr::emit<message::Command::Set>(toScheduler, property_map{{"uniqueName", replacedName}, {"type", "scale_by_3"}, {"properties", property_map{}}}, {.endpoint = scheduler::property::kReplaceBlock, .serviceName = sched.unique_name});
        sched.processScheduledMessages();

        ReaderSpanLike auto replies  = fromScheduler.streamReader().get(fromScheduler.streamReader().available());
        const bool          replaced = std::ranges::any_of(replies, [](const Message& reply) { return reply.endpoint == scheduler::property::kBlockReplaced; });
        expect(replies.consume(replies.size()));
        expect(replaced) << "reply endpoint is BlockReplaced";
        expect(std::ranges::none_of(sched.graph().blocks(), [&replacedName](const auto& block) { return block->uniqueName() == replacedName; })) << "the old block left the graph";

        expect(std::ranges::any_of(sched.graph().blocks(), [](const auto& block) { return block->typeName().contains("scale<int32, 3>"); })) << "the replacement is in the graph";
        expect(eq(sched.graph().edges().size(), 2UZ)) << "the graph's edges name the replacement";

        std::ignore = sched.changeStateTo(REQUESTED_STOP);
        std::ignore = sched.changeStateTo(STOPPED);
    };
};
#endif

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
