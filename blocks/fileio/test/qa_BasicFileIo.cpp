#include <boost/ut.hpp>

#include <gnuradio-4.0/fileio/BasicFileIo.hpp>

#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>

#include <httplib.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <optional>
#include <ranges>
#include <system_error>

namespace {
using namespace std::chrono_literals;
template<typename Scheduler>
auto createWatchdog(Scheduler& sched, std::chrono::seconds timeOut = 2s, std::chrono::milliseconds pollingPeriod = 40ms) {
    auto externalInterventionNeeded = std::make_shared<std::atomic_bool>(false);

    std::thread watchdogThread([&sched, externalInterventionNeeded, timeOut, pollingPeriod]() {
        auto timeout = std::chrono::steady_clock::now() + timeOut;
        while (std::chrono::steady_clock::now() < timeout) {
            if (sched.state() == gr::lifecycle::State::STOPPED) {
                return;
            }
            std::this_thread::sleep_for(pollingPeriod);
        }
        std::println("watchdog kicked in");
        externalInterventionNeeded->store(true, std::memory_order_relaxed);
        sched.requestStop();
        std::println("requested scheduler to stop");
    });

    return std::make_pair(std::move(watchdogThread), externalInterventionNeeded);
}

template<typename Scheduler>
std::expected<void, gr::Error> runSchedulerAndWait(Scheduler& sched) {
#ifdef __EMSCRIPTEN__
    std::optional<std::expected<void, gr::Error>> result;
    std::thread                                   worker([&sched, &result]() { result = sched.runAndWait(); });
    worker.join();
    return std::move(*result);
#else
    return sched.runAndWait();
#endif
}

template<typename DataType>
void runTest(const gr::blocks::fileio::Mode mode) {
    using namespace boost::ut;
    using namespace gr::blocks::fileio;
    using namespace gr::testing;
    using scheduler = gr::scheduler::Simple<>;

    constexpr gr::Size_t nSamples    = 1024U;
    const gr::Size_t     maxFileSize = mode == gr::blocks::fileio::Mode::multi ? 256U : 0U;
    std::string          modeName{magic_enum::enum_name(mode)};
    std::string          fileName = std::format("/tmp/gr4_file_sink_test/TestFileName_{}.bin", modeName);
    gr::blocks::fileio::detail::deleteFilesContaining(fileName);

    "BasicFileSink"_test = [&] { // NOSONAR capture all
        std::string testCaseName = std::format("BasicFileSink: failed for type '{}' and '{}", gr::meta::type_name<DataType>(), modeName);
        gr::Graph   flow;

        auto& source   = flow.emplaceBlock<ConstantSource<DataType>>({{"n_samples_max", nSamples}});
        auto& fileSink = flow.emplaceBlock<BasicFileSink<DataType>>({{"file_name", fileName}, {"mode", modeName}, {"max_bytes_per_file", maxFileSize}});
        expect(flow.connect<"out", "in">(source, fileSink).has_value());

        scheduler sched;
        if (auto ret = sched.exchange(std::move(flow)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        auto [watchdogThread, externalInterventionNeeded] = createWatchdog(sched, 2s);
        expect(runSchedulerAndWait(sched).has_value()) << testCaseName;

        if (watchdogThread.joinable()) {
            watchdogThread.join();
        }
        expect(!externalInterventionNeeded->load(std::memory_order_relaxed)) << testCaseName;
        expect(eq(source.count, nSamples)) << testCaseName;
        expect(eq(fileSink._totalBytesWritten / sizeof(DataType), nSamples)) << testCaseName;

        const std::expected<std::vector<std::filesystem::path>, gr::Error> listed = gr::blocks::fileio::detail::getSortedFilesContaining(fileName);
        expect(listed.has_value()) << testCaseName << fatal;
        const std::vector<std::filesystem::path>& files = *listed;
        if (mode == gr::blocks::fileio::Mode::multi) {
            // greater-equal 'ge' because files can be legitimally zero-sized
            expect(ge(files.size(), (nSamples * sizeof(DataType)) / maxFileSize)) << testCaseName;
        } else {
            expect(eq(files.size(), 1U)) << testCaseName;
        }
        for (const auto& file : files) {
            const std::uintmax_t fileSize = std::filesystem::file_size(file);
            if (mode == gr::blocks::fileio::Mode::multi) {
                // less-equal 'le' because files can be legitimally zero-sized
                expect(le(fileSize, maxFileSize)) << testCaseName;
            } else {
                expect(eq(fileSize, nSamples * sizeof(DataType))) << testCaseName;
            }
        }
    };

    // N.B. test directory contains the output files from the previous sink test
    "BasicFileSource"_test = [&] { // NOSONAR capture all
        std::string testCaseName = std::format("BasicFileSource: failed for type '{}' and '{}", gr::meta::type_name<DataType>(), modeName);
        gr::Graph   flow;
        auto&       fileSource = flow.emplaceBlock<BasicFileSource<DataType>>({{"file_name", fileName}, {"mode", modeName}});
        auto&       sink       = flow.emplaceBlock<CountingSink<DataType>>();

        expect(flow.connect<"out", "in">(fileSource, sink).has_value());

        scheduler schedRead;
        if (auto ret = schedRead.exchange(std::move(flow)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        auto [watchdogThreadRead, externalInterventionNeededRead] = createWatchdog(schedRead, 2s);
        expect(runSchedulerAndWait(schedRead).has_value()) << testCaseName;

        if (watchdogThreadRead.joinable()) {
            watchdogThreadRead.join();
        }
        expect(!externalInterventionNeededRead->load(std::memory_order_relaxed)) << testCaseName;
        expect(eq(sink.count, nSamples)) << testCaseName;
        expect(eq(fileSource._totalBytesRead, nSamples * sizeof(DataType))) << testCaseName;
    };

    // Test for `offset` and `length` parameters
    "BasicFileSource with offset and length"_test = [&] { // NOSONAR capture all
        constexpr gr::Size_t offsetSamples = 8U;
        constexpr gr::Size_t lengthSamples = 8U;
        std::string          testCaseName  = std::format("BasicFileSource with offset and length: failed for type '{}' and '{}", gr::meta::type_name<DataType>(), modeName);
        gr::Graph            flow;
        auto&                fileSource = flow.emplaceBlock<BasicFileSource<DataType>>({{"file_name", fileName}, {"mode", modeName}, {"offset", offsetSamples}, {"length", lengthSamples}});
        auto&                sink       = flow.emplaceBlock<CountingSink<DataType>>();

        expect(flow.connect<"out", "in">(fileSource, sink).has_value());

        scheduler schedRead;
        if (auto ret = schedRead.exchange(std::move(flow)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        auto [watchdogThreadRead, externalInterventionNeededRead] = createWatchdog(schedRead, 2s);
        expect(runSchedulerAndWait(schedRead).has_value()) << testCaseName;

        if (watchdogThreadRead.joinable()) {
            watchdogThreadRead.join();
        }
        expect(!externalInterventionNeededRead->load(std::memory_order_relaxed)) << testCaseName;

        const std::expected<std::vector<std::filesystem::path>, gr::Error> listed = gr::blocks::fileio::detail::getSortedFilesContaining(fileName);
        expect(listed.has_value()) << testCaseName << fatal;
        auto nonEmptyFileCount = static_cast<gr::Size_t>(std::ranges::count_if(*listed, [](const auto& file) { return std::filesystem::file_size(file) > 0; }));
        expect(eq(sink.count, nonEmptyFileCount * lengthSamples)) << testCaseName;
        expect(eq(fileSource._totalBytesRead, nonEmptyFileCount * lengthSamples * sizeof(DataType))) << testCaseName;
    };

    expect(!gr::blocks::fileio::detail::deleteFilesContaining(fileName).empty());
}

struct TempFolder {
    std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("gr4-file-folder-{}", std::chrono::steady_clock::now().time_since_epoch().count());
    TempFolder() { std::filesystem::create_directories(path); }
    ~TempFolder() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    void publish(std::string_view name, const std::vector<float>& values) const { // written aside, then renamed, so a listing never sees half a file
        const auto    staging = path.parent_path() / std::format("{}-{}", path.filename().string(), name);
        std::ofstream file(staging, std::ios::binary);
        file.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
        file.close();
        std::filesystem::rename(staging, path / name);
    }
};

struct WatchedSink : gr::Block<WatchedSink> {
    gr::PortIn<float> in;

    GR_MAKE_REFLECTABLE(WatchedSink, in);

    std::vector<float> samples;
    gr::Sequence       largestSample{0};
    gr::Sequence       sampleCount{0};

    void processOne(float x) {
        samples.push_back(x);
        sampleCount.incrementAndGet();
        if (x > static_cast<float>(largestSample.value())) {
            largestSample.setValue(static_cast<std::size_t>(x));
        }
    }
};

bool waitUntil(auto&& condition, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!condition() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    return condition();
}

} // anonymous namespace

const boost::ut::suite<"basic file IO tests"> basicFileIOTests = [] {
    using namespace std::chrono_literals;
    using namespace boost::ut;
    using namespace gr;

    constexpr auto kArithmeticTypes = std::tuple<uint8_t, uint16_t, uint32_t, uint64_t, int8_t, int16_t, int32_t, int64_t, float, double, gr::UncertainValue<float>, gr::UncertainValue<double>, std::complex<float>, std::complex<double>>();

    using enum gr::blocks::fileio::Mode;
    "overwrite mode"_test = []<typename T>(const T&) { runTest<T>(overwrite); } | kArithmeticTypes;

    "append mode"_test = []<typename T>(const T&) { runTest<T>(append); } | kArithmeticTypes;

    "create new mode"_test = []<typename T>(const T&) { runTest<T>(multi); } | kArithmeticTypes;

    "a repeating multi-file BasicFileSource waits on an empty folder and plays the files written while it runs"_test = [] {
        const TempFolder folder;
        gr::Graph        graph;
        auto&            source = graph.emplaceBlock<gr::blocks::fileio::BasicFileSource<float>>({{"file_name", (folder.path / "take").string()}, {"mode", "multi"}, {"repeat", true}});
        auto&            sink   = graph.emplaceBlock<WatchedSink>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << fatal;
        auto runner = std::thread([&sched] { std::ignore = sched.runAndWait(); });

        expect(waitUntil([&source] { return source.state() == gr::lifecycle::State::RUNNING; }, 5s)) << "the source did not start";
        expect(!waitUntil([&source] { return source.state() != gr::lifecycle::State::RUNNING; }, 3 * gr::blocks::fileio::kFolderRelistPeriod)) << "an empty folder ended the source";
        folder.publish("take-1.bin", {1.f, 2.f, 3.f});
        expect(waitUntil([&sink] { return sink.largestSample.value() >= 3UZ; }, 5s)) << "the first file written into the empty folder was not played";
        folder.publish("take-2.bin", {7.f, 8.f, 9.f});
        expect(waitUntil([&sink] { return sink.largestSample.value() >= 9UZ; }, 5s)) << "a file written during the replay did not join at the next wrap";
        sched.requestStop();
        runner.join();

        expect(std::ranges::equal(sink.samples | std::views::take(3), std::vector{1.f, 2.f, 3.f}));
        expect(!std::ranges::search(sink.samples, std::vector{1.f, 2.f, 3.f, 7.f, 8.f, 9.f}).empty()) << "the files play in sorted order";
    };

    "a multi-file BasicFileSource without repeat ends on an empty folder"_test = [] {
        const TempFolder folder;
        gr::Graph        graph;
        auto&            source = graph.emplaceBlock<gr::blocks::fileio::BasicFileSource<float>>({{"file_name", (folder.path / "take").string()}, {"mode", "multi"}});
        auto&            sink   = graph.emplaceBlock<WatchedSink>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << fatal;
        auto       runner = std::async(std::launch::async, [&sched] { return sched.runAndWait(); });
        const bool ended  = runner.wait_for(5s) == std::future_status::ready;
        expect(ended) << "the source kept running on an empty folder";
        if (!ended) {
            sched.requestStop();
        }
        expect(runner.get().has_value());
        expect(sink.samples.empty());
    };

#ifndef __EMSCRIPTEN__
    "a repeating BasicFileSource reads a web file once with cache and on every pass without"_test = [] {
        const std::vector<float> values{1.f, 2.f, 3.f};
        const std::string        body(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
        for (const bool cache : {false, true}) {
            std::atomic<std::size_t> requests{0UZ};
            httplib::Server          server;
            server.Get("/take.bin", [&body, &requests](const httplib::Request&, httplib::Response& response) {
                requests.fetch_add(1UZ);
                response.set_content(body, "application/octet-stream");
            });
            const int port = server.bind_to_any_port("localhost");
            expect(port > 0);
            if (port <= 0) {
                return;
            }
            auto serverThread = std::thread{[&server] { server.listen_after_bind(); }};
            server.wait_until_ready();

            gr::Graph graph;
            auto&     source = graph.emplaceBlock<gr::blocks::fileio::BasicFileSource<float>>({{"file_name", std::format("http://localhost:{}/take.bin", port)}, {"repeat", true}, {"cache", cache}});
            auto&     sink   = graph.emplaceBlock<WatchedSink>();
            expect(graph.connect<"out", "in">(source, sink).has_value());
            gr::scheduler::Simple<> sched;
            expect(sched.exchange(std::move(graph)).has_value()) << fatal;
            auto       runner      = std::thread([&sched] { std::ignore = sched.runAndWait(); });
            const bool threePasses = waitUntil([&sink] { return sink.sampleCount.value() >= 9UZ; }, 5s);
            sched.requestStop();
            runner.join();
            server.stop();
            serverThread.join();

            expect(threePasses) << "cache:" << cache;
            expect(std::ranges::equal(sink.samples | std::views::take(9), std::vector{1.f, 2.f, 3.f, 1.f, 2.f, 3.f, 1.f, 2.f, 3.f})) << "cache:" << cache;
            if (cache) {
                expect(eq(requests.load(), 1UZ)) << "a cached file was fetched again";
            } else {
                expect(ge(requests.load(), 3UZ)) << "each pass fetches the file";
            }
        }
    };
#endif

    "a file that cannot be opened refuses the start and puts the block into ERROR"_test = [] {
        using gr::lifecycle::State;
        const std::string regularFile = "/tmp/gr4_file_sink_test/not_a_directory.bin";
        std::error_code   ignored;
        std::filesystem::create_directories("/tmp/gr4_file_sink_test", ignored);
        if (std::FILE* file = std::fopen(regularFile.c_str(), "wb"); file != nullptr) {
            std::fclose(file);
        }

        const auto startRefused = [](auto& block) {
            block.settings().init();
            std::ignore = block.settings().applyStagedParameters();
            expect(block.changeStateTo(State::INITIALISED).has_value()) << fatal;
            const std::expected<void, gr::Error> started = block.changeStateTo(State::RUNNING);
            expect(!started.has_value());
            expect(block.state() == State::ERROR);
        };
        gr::blocks::fileio::BasicFileSink<float> sink({{"file_name", regularFile + "/below_a_file.bin"}, {"mode", "overwrite"}});
        startRefused(sink);
        gr::blocks::fileio::BasicFileSource<float> noDirectory({{"file_name", std::string("/tmp/gr4_no_such_directory/missing.bin")}, {"mode", "overwrite"}});
        startRefused(noDirectory);
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
