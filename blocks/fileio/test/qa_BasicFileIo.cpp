#include <boost/ut.hpp>

#include <gnuradio-4.0/fileio/BasicFileIo.hpp>

#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>

#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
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
