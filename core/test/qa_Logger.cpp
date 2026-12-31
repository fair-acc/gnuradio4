#include <algorithm>
#include <array>
#include <atomic>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <semaphore>
#include <source_location>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include <boost/ut.hpp>

#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/device/DeviceContext.hpp>
#include <gnuradio-4.0/device/DeviceLog.hpp>
#include <gnuradio-4.0/test/AbortsWith.hpp>

using namespace boost::ut;
using namespace std::string_view_literals;

namespace {

struct Snapshot {
    std::array<gr::log::LogRecord, gr::log::HistoryLoggerBackend::kCapacity> records{};
    std::size_t                                                              count{};
};

void collectRecord(const gr::log::LogRecord& record, void* user) noexcept {
    auto& state = *static_cast<Snapshot*>(user);
    if (state.count < state.records.size()) {
        state.records[state.count++] = record;
    }
}

void discardRecord(const gr::log::LogRecord&, void*) noexcept {}

Snapshot snapshot(gr::log::HistoryLoggerBackend& backend) noexcept {
    Snapshot state;
    std::ignore = backend.snapshot(collectRecord, &state);
    return state;
}

struct CountingBackend final : gr::log::Backend {
    std::atomic<std::size_t> published{0UZ};
    std::atomic<std::size_t> flushed{0UZ};

    bool publish(const gr::log::LogRecord&) noexcept override {
        ++published;
        return true;
    }
    std::size_t flush() noexcept override {
        ++flushed;
        return 0UZ;
    }
};

gr::log::LogRecord recordOf(std::string_view text) noexcept {
    gr::log::LogRecord record{};
    std::ignore = gr::log::storeBounded(record.text, record.textLength, text);
    return record;
}

void collectText(const gr::log::LogRecord& record, void* user) noexcept { static_cast<std::vector<std::string>*>(user)->emplace_back(record.text, record.textLength); }

struct ScopedBackend {
    gr::log::Backend* previous;

    explicit ScopedBackend(gr::log::Backend& backend) : previous(gr::log::setBackend(&backend)) {}
    ~ScopedBackend() { std::ignore = gr::log::setBackend(previous); }
};

} // namespace

static_assert(std::same_as<decltype(gr::log::warning(std::string_view{})), void>);
static_assert(std::same_as<decltype(gr::log::error(std::string_view{})), void>);
static_assert(std::same_as<decltype(gr::log::failure(std::string_view{})), void>);

const boost::ut::suite<"gr::log"> _fatal = [] {
#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
    "fatal ends the program with its message, plain or formatted"_test = [] {
        expect(gr::test::abortsWith("oops", [] { gr::log::fatal("oops"); }));
        expect(gr::test::abortsWith("fatal 42", [] { gr::log::fatal("fatal {}", 42); }));
    };

    "fatal publishes its record with the formatted message and the caller's location before aborting"_test = [] {
        // in the forked child, a backend ends the process normally on the expected record, before fatal can abort:
        // aborts(...) is false exactly when that record was published
        struct ExitOnExpectedRecord : gr::log::Backend {
            bool publish(const gr::log::LogRecord& record) noexcept override {
                const std::string_view text{record.text, record.textLength};
                const std::string_view location{record.location, record.locationLength};
                std::_Exit(record.level == gr::log::Level::fatal && text == "fatal 42" && location.contains("qa_Logger.cpp") ? 0 : 1);
            }
        };
        expect(!aborts([] {
            std::ignore = std::freopen("/dev/null", "w", stderr);
            ExitOnExpectedRecord backend;
            std::ignore = gr::log::setBackend(&backend);
            gr::log::fatal("fatal {}", 42);
        })) << "the child must end on the fatal record, not in the abort after it";
    };
#endif

    "gr::exception carries the supplied message"_test = [] {
        const gr::exception e("specific-error-string");
        expect(eq(e.message, "specific-error-string"sv));
    };

    "gr::exception captures its call site by default"_test = [] {
        const auto [e, constructionLine] = std::pair{gr::exception("loc test"), std::source_location::current().line()};
        expect(std::string_view{e.callSite.file}.contains("qa_Logger.cpp"sv));
        expect(eq(e.callSite.line, constructionLine));
    };

    "gr::exception accepts an explicit source_location"_test = [] {
        const auto          loc = std::source_location::current();
        const gr::exception e("explicit loc", loc);
        expect(eq(e.callSite.line, loc.line()));
        expect(eq(std::string_view{e.callSite.file}, std::string_view{loc.file_name()}));
    };

    "gr::exception what() includes message and location"_test = [] {
        const gr::exception    e("what-test");
        const std::string_view rendered = e.what();
        expect(rendered.contains("what-test"sv));
        expect(rendered.contains("qa_Logger.cpp"sv));
    };

    "gr::exception permits an empty message"_test = [] {
        const gr::exception e(std::string_view{});
        expect(eq(e.message, ""sv));
    };

    "warning publishes message + source_location"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::warning("warn-msg");
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(records.records[0].level == gr::log::Level::warning);
        expect(std::string_view{records.records[0].location, records.records[0].locationLength}.contains("qa_Logger.cpp"sv));
        expect(std::string_view{records.records[0].text, records.records[0].textLength}.contains("warn-msg"sv));
    };

    "a record keeps the file and line of the log call, also through a format string"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        const std::uint32_t plainLine = __LINE__ + 1U;
        gr::log::warning("plain");
        const std::uint32_t formatLine = __LINE__ + 1U;
        gr::log::warning("formatted {}", 42);
        const auto records = snapshot(capture);
        expect(eq(records.records[0].line, plainLine));
        expect(eq(records.records[1].line, formatLine));
        expect(std::string_view{records.records[1].location, records.records[1].locationLength}.contains("qa_Logger.cpp"sv));
    };

    "warning honours explicit source_location"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        const auto loc = std::source_location::current();
        gr::log::warning("with-loc", loc);
        const auto records = snapshot(capture);
        expect(eq(records.records[0].line, loc.line()));
    };

    "error publishes message + source_location"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::error("err-msg");
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(records.records[0].level == gr::log::Level::error);
        expect(std::string_view{records.records[0].location, records.records[0].locationLength}.contains("qa_Logger.cpp"sv));
        expect(std::string_view{records.records[0].text, records.records[0].textLength}.contains("err-msg"sv));
    };

    "error(fmt, args...) formats through gr::log front-end"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::error("e {}", 2);
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(records.records[0].level == gr::log::Level::error);
        expect(eq(std::string_view{records.records[0].text, records.records[0].textLength}, "e 2"sv));
    };

    "warning/error are not [[noreturn]] — caller continues"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        int reached = 0;
        gr::log::warning("non-fatal warn");
        ++reached;
        gr::log::error("non-fatal err");
        ++reached;
        expect(eq(reached, 2));
    };

    "format-string API renders through gr::log front-end"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::warning("value={} name={}", 42, "alpha");
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(eq(std::string_view{records.records[0].text, records.records[0].textLength}, "value=42 name=alpha"sv));
    };

    "runtime format strings must be explicit"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        const std::string fmt = "runtime {}";
        gr::log::error(gr::log::runtime(fmt), "message");
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(eq(std::string_view{records.records[0].text, records.records[0].textLength}, "runtime message"sv));
    };

    "warning(runtime(fmt), args...) formats through gr::log front-end"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::warning(gr::log::runtime("w {}"), 1);
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(records.records[0].level == gr::log::Level::warning);
        expect(eq(std::string_view{records.records[0].text, records.records[0].textLength}, "w 1"sv));
    };

#if __cpp_exceptions // without exceptions, a malformed run-time format string ends the program
    "runtime format failure yields diagnostic record instead of throwing"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::error(gr::log::runtime("{:d}"), "not-an-int");
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(records.records[0].level == gr::log::Level::error);
        expect(std::string_view{records.records[0].text, records.records[0].textLength}.starts_with("<log format failed"sv));
    };
#endif

    "failure publishes formatted failure records"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::failure("failure {}", 7);
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(records.records[0].level == gr::log::Level::failure);
        expect(eq(std::string_view{records.records[0].text, records.records[0].textLength}, "failure 7"sv));
        expect(std::string_view{records.records[0].location, records.records[0].locationLength}.contains("qa_Logger.cpp"sv));
    };

    "bounded log record truncates long text"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        const std::string longMessage(gr::log::kLogTextCapacity + 32UZ, 'x');
        gr::log::warning(longMessage);
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(records.records[0].textTruncated);
        expect(eq(records.records[0].textLength, static_cast<std::uint16_t>(gr::log::kLogTextCapacity - 1UZ)));
        expect(eq(records.records[0].text[records.records[0].textLength], '\0'));
    };

    "info debug trace follow debug-build policy"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::info("info {}", 1);
        gr::log::debug("debug {}", 2);
        gr::log::trace("trace {}", 3);
        const auto records = snapshot(capture);
        if constexpr (gr::meta::kDebugBuild) {
            expect(eq(records.count, 3UZ));
        } else {
            expect(eq(records.count, 0UZ));
        }
    };

    "visual default-console formatting examples"_test = [] {
        auto* previous = gr::log::setBackend(nullptr);
        std::ignore    = gr::log::drain(discardRecord);

        gr::log::detail::publish(gr::log::Level::failure, "\"visual failure - device=sycl queue=0\"");
        gr::log::detail::publish(gr::log::Level::error, "\"visual error   - block=fft_backend status=-17\"");
        gr::log::detail::publish(gr::log::Level::warning, "\"visual warning - dropped=128 total=4096\"");
        gr::log::detail::publish(gr::log::Level::info, "\"visual info    - scheduler=default_cpu workers=4\"");
        gr::log::detail::publish(gr::log::Level::debug, "\"visual debug   - span=[0, 1024) rate=1.0\"");

        Snapshot   state;
        const auto drained = gr::log::drain(collectRecord, &state);
        std::ignore        = gr::log::setBackend(previous);

        expect(drained >= 5UZ);
        expect(eq(state.count, 5UZ));
        expect(state.records[0].level == gr::log::Level::failure);
        expect(state.records[1].level == gr::log::Level::error);
        expect(state.records[2].level == gr::log::Level::warning);
        expect(state.records[3].level == gr::log::Level::info);
        expect(state.records[4].level == gr::log::Level::debug);
    };

    "default backend writes through — nothing pending after publish"_test = [] {
        auto* previous = gr::log::setBackend(nullptr); // compiled default: write-through console
        std::ignore    = gr::log::drain(discardRecord);
        std::ignore    = gr::log::flush(); // clear any console backlog

        gr::log::warning("\"visual warning - write-through probe\"");
        const std::size_t pending = gr::log::flush();

        std::ignore = gr::log::setBackend(previous);
        expect(eq(pending, 0UZ)) << "publish must flush the console ring on the same thread — no external pump";
    };

    "history backend keeps newest records and drains once"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        for (std::size_t i = 0UZ; i < gr::log::HistoryLoggerBackend::kCapacity + 5UZ; ++i) {
            gr::log::warning("recent {}", i);
        }

        auto records = snapshot(capture);
        expect(eq(capture.size(), gr::log::HistoryLoggerBackend::kCapacity));
        constexpr std::uint64_t expectedPublished = gr::log::HistoryLoggerBackend::kCapacity + std::uint64_t{5};
        expect(eq(capture.published(), expectedPublished));
        expect(eq(records.count, gr::log::HistoryLoggerBackend::kCapacity));
        expect(eq(std::string_view{records.records[0].text, records.records[0].textLength}, "recent 5"sv));
        expect(eq(std::string_view{records.records[records.count - 1UZ].text, records.records[records.count - 1UZ].textLength}, "recent 24"sv));

        Snapshot drained;
        expect(eq(capture.drain(collectRecord, &drained), gr::log::HistoryLoggerBackend::kCapacity));
        expect(eq(capture.drain(collectRecord, &drained), 0UZ));
    };

    "bounded log record truncates long location"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::warning("short location message");
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        const auto& record = records.records[0];
        expect(lt(record.locationLength, static_cast<std::uint16_t>(gr::log::kLogLocationCapacity)));
        expect(!record.locationTruncated) << "qa_Logger.cpp is far shorter than kLogLocationCapacity";
        expect(eq(record.location[record.locationLength], '\0'));

        gr::log::LogRecord overflow{};
        overflow.level = gr::log::Level::warning;
        const std::string     longLocation(gr::log::kLogLocationCapacity + 16UZ, 'L');
        constexpr std::size_t kMaxLocationLength = gr::log::kLogLocationCapacity - 1UZ;
        std::copy_n(longLocation.data(), kMaxLocationLength, overflow.location);
        overflow.location[kMaxLocationLength] = '\0';
        overflow.locationLength               = static_cast<std::uint16_t>(kMaxLocationLength);
        overflow.locationTruncated            = true;

        gr::log::HistoryLoggerBackend overflowCapture;
        expect(overflowCapture.publish(overflow));
        const auto overflowRecords = snapshot(overflowCapture);
        expect(eq(overflowRecords.count, 1UZ));
        expect(overflowRecords.records[0].locationTruncated);
        expect(eq(overflowRecords.records[0].locationLength, static_cast<std::uint16_t>(kMaxLocationLength)));
        expect(eq(overflowRecords.records[0].location[overflowRecords.records[0].locationLength], '\0'));
    };

    "history backend records carry droppedBefore after overflow"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        constexpr std::size_t overflowCount = 5UZ;
        for (std::size_t i = 0UZ; i < gr::log::HistoryLoggerBackend::kCapacity + overflowCount; ++i) {
            gr::log::warning("overflow {}", i);
        }

        const auto records = snapshot(capture);
        expect(eq(records.count, gr::log::HistoryLoggerBackend::kCapacity));

        for (std::size_t i = 0UZ; i + overflowCount < records.count; ++i) {
            expect(eq(records.records[i].droppedBefore, std::uint64_t{0})) << "records retained from before capacity was reached must not report drops";
        }
        for (std::size_t i = 0UZ; i < overflowCount; ++i) {
            const auto& record = records.records[records.count - overflowCount + i];
            expect(eq(record.droppedBefore, i + 1UZ)) << "each overflow record reports how many earlier records it displaced";
        }
    };

    "Backend base-class drain and flush are inert defaults"_test = [] {
        struct PublishOnlyBackend : gr::log::Backend {
            bool publish(const gr::log::LogRecord&) noexcept override { return true; }
        };

        PublishOnlyBackend backend;
        ScopedBackend      scoped(backend);

        gr::log::warning("into inert backend");
        expect(eq(gr::log::drain(discardRecord), 0UZ));
        expect(eq(gr::log::flush(), 0UZ));
    };

    "setBackend returns the previously active backend"_test = [] {
        gr::log::HistoryLoggerBackend backendA;
        gr::log::HistoryLoggerBackend backendB;

        auto* original                = gr::log::setBackend(&backendA);
        auto* returnedWhenInstallingB = gr::log::setBackend(&backendB);
        expect(eq(returnedWhenInstallingB, &backendA));

        std::ignore = gr::log::setBackend(original);
    };

    "empty format arguments render literal text"_test = [] {
        gr::log::HistoryLoggerBackend capture;
        ScopedBackend                 scoped(capture);

        gr::log::warning<>("plain literal");
        const auto records = snapshot(capture);
        expect(eq(records.count, 1UZ));
        expect(eq(std::string_view{records.records[0].text, records.records[0].textLength}, "plain literal"sv));
    };

    "defaultBackend() returns a stable singleton"_test = [] { expect(&gr::log::defaultBackend() == &gr::log::defaultBackend()); };

    "visual console dropped-count formatting example"_test = [] {
        gr::log::LogRecord     record{};
        const std::string_view text = "\"visual warning - droppedBefore rendering\"";
        record.level                = gr::log::Level::warning;
        record.timestampNanos       = 1'725'000'000'000'000'000ULL;
        record.droppedBefore        = std::uint64_t{3};
        std::copy_n(text.data(), text.size(), record.text);
        record.textLength = static_cast<std::uint16_t>(text.size());

        expect(gr::log::defaultBackend().publish(record));
    };

    "history publish under contention counts the dropped record"_test = [] {
        gr::log::HistoryLoggerBackend backend;

        gr::log::LogRecord first{};
        expect(backend.publish(first)) << "first publish on an idle backend succeeds";

        struct Sync {
            std::binary_semaphore inside{0};
            std::binary_semaphore resume{0};
        } sync;

        auto park = [](const gr::log::LogRecord&, void* user) noexcept {
            auto& state = *static_cast<Sync*>(user);
            state.inside.release();
            state.resume.acquire();
        };

        std::thread reader([&] { std::ignore = backend.snapshot(park, &sync); });

        sync.inside.acquire(); // reader now holds _busy inside the consumer
        gr::log::LogRecord contended{};
        expect(!backend.publish(contended)) << "publish while the backend is busy is rejected";
        sync.resume.release();
        reader.join();

        gr::log::LogRecord retained{};
        expect(backend.publish(retained)) << "publish after contention succeeds";

        const auto records = snapshot(backend);
        expect(eq(records.records[records.count - 1UZ].droppedBefore, std::uint64_t{1})) << "the retained record folds in the single contention drop";
    };

    "a history passes every record and flush on to the backend it is in front of, and keeps them in order"_test = [] {
        CountingBackend               console;
        gr::log::HistoryLoggerBackend history(&console);
        for (const std::string_view text : {"first", "second", "third"}) {
            std::ignore = history.publish(recordOf(text));
        }
        expect(eq(console.published.load(), 3UZ));
        std::vector<std::string> texts;
        std::ignore = history.snapshot(collectText, &texts);
        expect(texts == std::vector<std::string>{"first", "second", "third"});
        std::ignore = history.flush();
        expect(eq(console.flushed.load(), 1UZ)) << "flush is passed on";
    };

    "recordsAfter hands out only the records published after a count, at most as many as asked, skipping those pushed out"_test = [] {
        gr::log::HistoryLoggerBackend history;
        const auto                    publish = [&history](std::size_t from, std::size_t to) {
            for (std::size_t i = from; i < to; ++i) {
                std::ignore = history.publish(recordOf(std::format("{}", i)));
            }
        };
        std::vector<std::string> texts;
        const auto               after = [&history, &texts](std::uint64_t count, std::size_t maxRecords) {
            texts.clear();
            return history.recordsAfter(count, maxRecords, collectText, &texts);
        };
        publish(0UZ, 5UZ);
        const std::uint64_t first = after(0U, 3UZ);
        expect(texts == std::vector<std::string>{"0", "1", "2"} && eq(first, 3U)) << "the oldest three, and where to go on";
        const std::uint64_t rest = after(first, 64UZ);
        expect(texts == std::vector<std::string>{"3", "4"} && eq(rest, 5U));
        expect(eq(after(rest, 64UZ), rest) && texts.empty()) << "nothing new";

        publish(5UZ, 5UZ + gr::log::HistoryLoggerBackend::kCapacity + 10UZ);
        const std::uint64_t late = after(rest, 1UZ);
        expect(fatal(eq(texts.size(), 1UZ)));
        expect(eq(texts.front(), std::string{"15"})) << "the 10 records already pushed out of the history are skipped";

        history.clear();
        publish(0UZ, 1UZ);
        expect(eq(after(late, 64UZ), 1U) && texts == std::vector<std::string>{"0"}) << "a count beyond the history after clear() starts from its first record";
    };

    "records published from several threads all reach the backend behind a history"_test = [] {
        CountingBackend               console;
        gr::log::HistoryLoggerBackend history(&console);
        constexpr std::size_t         kThreads   = 4UZ;
        constexpr std::size_t         kPerThread = 1000UZ;
        std::vector<std::thread>      threads;
        for (std::size_t t = 0UZ; t < kThreads; ++t) {
            threads.emplace_back([&history, t] {
                for (std::size_t i = 0UZ; i < kPerThread; ++i) {
                    std::ignore = history.publish(recordOf(std::format("{}:{}", t, i)));
                }
            });
        }
        for (std::size_t i = 0UZ; i < 100UZ; ++i) {
            std::ignore = history.snapshot(discardRecord);
        }
        for (auto& thread : threads) {
            thread.join();
        }
        expect(eq(console.published.load(), kThreads * kPerThread)) << "a busy history does not hold a record back from the backend behind it";
        expect(le(history.published(), std::uint64_t{kThreads * kPerThread}));
    };

    "the process-wide history sits once in front of the active backend and sees gr::log records"_test = [] {
        gr::log::BasicHistoryLoggerBackend<256UZ>& history = gr::log::history();
        expect(&gr::log::activeBackend() == &history);
        history.clear();
        gr::log::warning("status bar test {}", 42);
        std::vector<std::string> texts;
        std::ignore = history.snapshot(collectText, &texts);
        expect(texts == std::vector<std::string>{"status bar test 42"});
        expect(&gr::log::history() == &history) << "installed once";
    };
};

static_assert(std::is_trivially_copyable_v<gr::log::DeviceLogSlab>);
static_assert(std::is_trivially_copyable_v<gr::log::DeviceLogger>); // a kernel captures it by value

namespace {

// stores the rendered records so the expected message text can be compared
struct RecordSink : gr::log::Backend {
    std::array<gr::log::LogRecord, 8UZ> records{};
    std::size_t                         count{};

    bool publish(const gr::log::LogRecord& record) noexcept override {
        if (count < records.size()) {
            records[count++] = record;
        }
        return true;
    }

    [[nodiscard]] std::string_view text(std::size_t index) const noexcept { return {records[index].text, records[index].textLength}; }
    [[nodiscard]] std::string_view file(std::size_t index) const noexcept { return {records[index].location, records[index].locationLength}; }
};

// the CPU-fallback kernel body: identical to what a SYCL kernel runs
void emitRecords(const gr::log::DeviceLogger& log, std::size_t count) noexcept {
    for (std::size_t i = 0UZ; i < count; ++i) {
        log.warning("record {}", i);
    }
}

} // namespace

const boost::ut::suite<"gr::log::DeviceLogger"> _deviceLog = [] {
    "renders arguments and format specifications host-side"_test = [] {
        gr::device::DeviceContextCpu    context;
        RecordSink                      sink;
        gr::device::DeviceLoggerBackend backend(context, 8UZ, sink);
        const gr::log::DeviceLogger     log = backend.deviceLogger();
        expect(backend.valid());

        log.warning("processed {} items", 42UZ);
        log.warning("v={:.2f} ok={}", 1.5, true);
        log.error("{} and {} and {}", -7, 8UZ, "str"sv);
        context.wait(); // the device produces; the host decodes only after this barrier

        expect(eq(backend.flush(), 3UZ));
        expect(eq(sink.count, 3UZ));
        expect(eq(sink.text(0), "processed 42 items"sv));
        expect(eq(sink.text(1), "v=1.50 ok=true"sv));
        expect(eq(sink.text(2), "-7 and 8 and str"sv));
        expect(sink.records[2].level == gr::log::Level::error);
    };

    "captures the emitting call site"_test = [] {
        gr::device::DeviceContextCpu    context;
        RecordSink                      sink;
        gr::device::DeviceLoggerBackend backend(context, 8UZ, sink);

        backend.deviceLogger().warning("call site");
        context.wait();

        expect(eq(backend.flush(), 1UZ));
        expect(eq(sink.file(0), "qa_Logger.cpp"sv));
        expect(neq(sink.records[0].line, 0U));
    };

    "a full slab drops instead of blocking"_test = [] {
        gr::device::DeviceContextCpu    context;
        RecordSink                      sink;
        gr::device::DeviceLoggerBackend backend(context, 4UZ, sink);

        emitRecords(backend.deviceLogger(), 10UZ);
        context.wait();

        expect(eq(backend.droppedDeviceRecords(), std::uint64_t{6}));
        expect(eq(backend.flush(), 4UZ));
        expect(eq(sink.count, 4UZ));
    };

    "the slab is reusable after a flush"_test = [] {
        gr::device::DeviceContextCpu    context;
        RecordSink                      sink;
        gr::device::DeviceLoggerBackend backend(context, 4UZ, sink);

        emitRecords(backend.deviceLogger(), 2UZ);
        context.wait();
        expect(eq(backend.flush(), 2UZ));

        emitRecords(backend.deviceLogger(), 2UZ);
        context.wait();
        expect(eq(backend.flush(), 2UZ));
        expect(eq(sink.count, 4UZ));
    };

    "host records bypass the device slab"_test = [] {
        gr::device::DeviceContextCpu    context;
        RecordSink                      sink;
        gr::device::DeviceLoggerBackend backend(context, 8UZ, sink);

        gr::log::Backend* previous = gr::log::setBackend(&backend);
        gr::log::warning("host record");
        std::ignore = gr::log::setBackend(previous);

        expect(eq(backend.flush(), 0UZ)) << "the slab stayed empty";
        expect(eq(sink.count, 1UZ));
        expect(eq(sink.text(0), "host record"sv));
    };

    "an unallocated logger is a safe no-op"_test = [] {
        const gr::log::DeviceLogger log{};
        RecordSink                  sink;

        expect(not log.valid());
        log.warning("must not crash {}", 1);
        log.error("must not crash");

        expect(eq(gr::log::drainDeviceLog(log.slab, sink), 0UZ));
        expect(eq(sink.count, 0UZ));
    };

    "static slab storage needs no allocator"_test = [] {
        gr::log::StaticDeviceLogSlab<2> storage;
        const gr::log::DeviceLogger     log{.slab = storage.view()};
        RecordSink                      sink;

        expect(log.valid());
        log.warning("static {}", 5);

        expect(eq(gr::log::drainDeviceLog(storage.view(), sink), 1UZ));
        expect(eq(sink.text(0), "static 5"sv));
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
