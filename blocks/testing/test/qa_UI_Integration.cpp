#include "boost/ut.hpp"

#include "gnuradio-4.0/Block.hpp"
#include "gnuradio-4.0/Graph.hpp"
#include "gnuradio-4.0/Scheduler.hpp"
#include "gnuradio-4.0/Tag.hpp"

#include "gnuradio-4.0/algorithm/ImChart.hpp"
#include "gnuradio-4.0/basic/ClockSource.hpp"
#include "gnuradio-4.0/basic/FunctionGenerator.hpp"
#include "gnuradio-4.0/meta/UnitTestHelper.hpp"
#include "gnuradio-4.0/testing/ImChartMonitor.hpp"
#include "gnuradio-4.0/testing/TagMonitors.hpp"

#include <chrono>
#include <cstdio>

#include <unistd.h>

const boost::ut::suite TagTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::basic;
    using namespace gr::testing;

    constexpr static auto initClockSource = [](auto& clockSrc) {
        auto addTimeTagEntry = []<typename T>(gr::basic::ClockSource<T>& clockSource, std::uint64_t timeInNanoseconds, const std::string& value) {
            clockSource.tag_times.value.push_back(timeInNanoseconds);
            clockSource.tag_values.value.push_back(value);
        };

        // all times are in nanoseconds
        constexpr std::uint64_t ms = 1'000'000; // ms -> ns conversion factor (wish we had a proper C++ units-lib integration)
        addTimeTagEntry(clockSrc, 10 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1");
        addTimeTagEntry(clockSrc, 100 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2");
        addTimeTagEntry(clockSrc, 300 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=3");
        addTimeTagEntry(clockSrc, 350 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=4");
        addTimeTagEntry(clockSrc, 550 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=5");
        addTimeTagEntry(clockSrc, 650 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=6");
        addTimeTagEntry(clockSrc, 800 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=7");
        addTimeTagEntry(clockSrc, 850 * ms, "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=8");
        clockSrc.repeat_period      = 1000 * ms;
        clockSrc.do_zero_order_hold = true;
    };

    constexpr static auto initFunctionGenerator = [](auto& funcGen) {
        using namespace function_generator;

        const auto now = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 5.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=1"}).empty());
        expect(funcGen.settings().set(createLinearRampPropertyMap("CMD_BP_START", 5.f, 30.f, .2f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=2"}).empty());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 30.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=3"}).empty());
        expect(funcGen.settings().set(createParabolicRampPropertyMap("CMD_BP_START", 30.f, 20.f, .1f, 0.02f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=4"}).empty());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 20.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=5"}).empty());
        expect(funcGen.settings().set(createCubicSplinePropertyMap("CMD_BP_START", 20.f, 10.f, .1f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=6"}).empty());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 10.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=7"}).empty());
        expect(funcGen.settings().set(createImpulseResponsePropertyMap("CMD_BP_START", 10.f, 20.f, .02f, .06f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=8"}).empty());
    };

    "FunctionGenerator + ClockSource FAIR test"_test = [] {
        using namespace function_generator;
        constexpr std::uint64_t lengthSeconds = 10;
        constexpr std::uint32_t N             = 1000 * lengthSeconds;
        constexpr float         sample_rate   = 1'000.f;

        Graph testGraph;
        auto& clockSrc = testGraph.emplaceBlock<gr::basic::ClockSource<std::uint8_t>>({{"sample_rate", sample_rate}, {"n_samples_max", N}, {"name", "ClockSource"}, {"verbose_console", false}});
        initClockSource(clockSrc);

        auto& funcGen = testGraph.emplaceBlock<FunctionGenerator<float>>({{"sample_rate", sample_rate}, {"name", "FunctionGenerator"}});
        initFunctionGenerator(funcGen);

        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "SampleGeneratorSink"}});

        auto& uiSink = testGraph.emplaceBlock<testing::ImChartMonitor<float>>({{"name", "BasicImChartSink"}});
        expect(gr::module::kTypeFacts<testing::ImChartMonitor<float>>.drawableCategory != UICategory::None) << "drawable";

        expect(testGraph.connect<"out", "clk">(clockSrc, funcGen).has_value());
        expect(testGraph.connect<"out", "in">(funcGen, sink).has_value());
        expect(testGraph.connect<"out", "in">(funcGen, uiSink).has_value());

        scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }

        std::thread uiLoop([&uiSink]() {
            std::println("start UI thread");
            while (uiSink.draw({{"reset_view", true}}) != work::Status::DONE) { // mocks UI update loop with 25 Hz repetition
                std::this_thread::sleep_for(std::chrono::milliseconds(40));     // 25 Hz <-> 40 ms period
            }
            std::println("asked to finish UI thread");
            std::this_thread::sleep_for(std::chrono::seconds(2)); // wait for another 2 seconds before closing down
            std::println("finished UI thread");
        });
        expect(sched.runAndWait().has_value());
        expect(eq(N, static_cast<std::uint32_t>(sink._samples.size()))) << "Number of samples does not match";
        uiLoop.join();
    };

    "FunctionGenerator + ClockSource FAIR test - Console Debug"_test = [] {
        using namespace function_generator;
        constexpr std::uint64_t lengthSeconds = 10;
        constexpr std::uint32_t N             = 1000 * lengthSeconds;
        constexpr float         sample_rate   = 1'000.f;

        Graph testGraph;
        auto& clockSrc = testGraph.emplaceBlock<gr::basic::ClockSource<std::uint8_t>>({{"sample_rate", sample_rate}, {"n_samples_max", N}, {"name", "ClockSource"}, {"verbose_console", false}});
        initClockSource(clockSrc);

        auto& funcGen = testGraph.emplaceBlock<FunctionGenerator<float>>({{"sample_rate", sample_rate}, {"name", "FunctionGenerator"}});
        initFunctionGenerator(funcGen);

        auto& uiSink = testGraph.emplaceBlock<testing::ImChartMonitor<float, false>>({{"reset_view", true}, {"plot_graph", true}, {"plot_timing", true}, {"timeout_ms", static_cast<gr::Size_t>(400)}});

        expect(testGraph.connect<"out", "clk">(clockSrc, funcGen).has_value());
        expect(testGraph.connect<"out", "in">(funcGen, uiSink).has_value());

        scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());
    };

    "an ImChartMonitor takes signal_index and chart_height as settings"_test = [] {
        testing::ImChartMonitor<float> monitor({{"signal_index", 2}, {"chart_height", gr::Size_t{12U}}});
        monitor.init(monitor.progress);
        expect(eq(monitor.signal_index.value, 2));
        expect(eq(monitor.chart_height.value, gr::Size_t{12U}));
        expect(monitor.settings().get().contains("signal_index")) << "reflected, so a flow graph can set it";
    };

    "an ImChartMonitor refuses a history length of zero and keeps the previous one"_test = [] {
        testing::ImChartMonitor<float> monitor({{"n_history", gr::Size_t{0U}}, {"n_tag_history", gr::Size_t{0U}}});
        monitor.init(monitor.progress);
        expect(eq(monitor.n_history.value, gr::Size_t{1000U}));
        expect(eq(monitor.n_tag_history.value, gr::Size_t{20U}));
        expect(eq(monitor._historyBufferX.capacity(), 1000UZ));
        expect(eq(monitor._historyTags.capacity(), 20UZ));
    };

    "a chart that stdout cannot take costs the monitor its frame, not the process"_test = [] {
        std::FILE* const full       = std::fopen("/dev/full", "w"); // every write fails, with ENOSPC
        const bool       writesFail = full != nullptr && (std::fputs("probe", full) == EOF || std::fflush(full) != 0);
        if (!writesFail) { // Emscripten's file system, for one, makes /dev/full an ordinary file
            if (full != nullptr) {
                std::fclose(full);
            }
            boost::ut::log << "skipped: this platform has no /dev/full that refuses writes";
            return;
        }
        std::clearerr(full);
        constexpr gr::Size_t                  kTimingLines = 2000U; // about 120 KB, more than any stdio buffer: a `println` that no longer fits flushes and fails
        testing::ImChartMonitor<float, false> monitor({{"timeout_ms", gr::Size_t{0U}}, {"plot_graph", false}, {"plot_timing", true}, {"n_tag_history", kTimingLines}});
        monitor.init(monitor.progress);
        for (std::size_t i = 0UZ; i < kTimingLines; ++i) {
            monitor._historyTags.push_back({.timestamp = std::chrono::system_clock::now(), .map = {}, .index = i});
        }
        gr::log::HistoryLoggerBackend capture;
        gr::work::Status              drawn = gr::work::Status::OK;
        {
            auto* const previousBackend = gr::log::setBackend(&capture);
            std::fflush(stdout);
            const int               savedStdout = ::dup(::fileno(stdout));
            const gr::on_scope_exit restore{[&] {
                std::fflush(stdout);
                std::clearerr(stdout);
                ::dup2(savedStdout, ::fileno(stdout));
                ::close(savedStdout);
                std::fclose(full);
                std::ignore = gr::log::setBackend(previousBackend);
            }};
            ::dup2(::fileno(full), ::fileno(stdout));
            for (int frame = 0; frame < 4; ++frame) {
                drawn = monitor.draw();
            }
        }

        std::size_t warnings = 0UZ;
        std::ignore          = capture.drain(
            [](const gr::log::LogRecord& record, void* user) noexcept {
                const std::string_view text{record.text, record.textLength};
                *static_cast<std::size_t*>(user) += record.level == gr::log::Level::warning && text.contains("could not be written") ? 1UZ : 0UZ;
            },
            &warnings);
        expect(drawn == gr::work::Status::OK) << "the monitor carries on";
        expect(eq(warnings, 1UZ)) << "the failure is reported once, not per frame";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
