#include <boost/ut.hpp>

#include <memory>
#include <string>
#include <vector>

#include <gnuradio-4.0/DataSet.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/device/DeviceContextRegistry.hpp>
#include <gnuradio-4.0/test/DeviceTestHelper.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>
#include <gnuradio-4.0/testing/PerformanceMonitor.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace {
using namespace boost::ut;
using gr::testing::PerformanceMonitor;
using Fixture = gr::testing::GraphFixture<gr::scheduler::Simple<>>;
using Rates   = gr::testing::TagSink<double, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

constexpr std::string_view kCountingDomain = "gpu:counting:0";

struct DispatchCounter : gr::Block<DispatchCounter> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(DispatchCounter, in, out);

    gr::device::DeviceContext* _context = gr::device::DeviceContextRegistry::instance().tryResolve(kCountingDomain);

    [[nodiscard]] float processOne(float x) {
        _context->gpuDispatches.fetch_add(1U, std::memory_order_relaxed);
        return x;
    }
};

struct PassOnDevice : gr::Block<PassOnDevice> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(PassOnDevice, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

const auto tests = [] {
    "a rate is the count over the interval in seconds, and 0 over an empty interval"_test = [] {
        expect(eq(gr::testing::details::perSecond(10U, 2'000'000), 5.)) << "10 items in 2 s";
        expect(eq(gr::testing::details::perSecond(3U, 500), 6000.)) << "3 items in 0.5 ms";
        expect(eq(gr::testing::details::perSecond(7U, 0), 0.));
        expect(eq(gr::testing::details::perSecond(7U, -1), 0.)) << "a clock that went back";
    };

    "a DataSet stream is counted in data sets, one rate per evaluate_perf_rate of them"_test = [] {
        Fixture fixture;
        auto&   source  = fixture.emplace<gr::testing::ConstantSource<gr::DataSet<float>>>({{"n_samples_max", gr::Size_t{50U}}});
        auto&   monitor = fixture.emplace<PerformanceMonitor<gr::DataSet<float>>>({{"evaluate_perf_rate", gr::Size_t{10U}}, {"publish_rate", 1000.f}});
        auto&   rates   = fixture.emplace<Rates>({{"log_samples", true}});
        expect(fixture.connect<"out", "in">(source, monitor).has_value());
        expect(fixture.connect<"outRate", "in">(monitor, rates).has_value());
        expect(fixture.run().has_value());

        expect(eq(rates._samples.size(), 5UZ)) << "50 data sets, one evaluation per 10";
        expect(std::ranges::all_of(rates._samples, [](double rate) { return rate > 0.; })) << "data sets per second";
        expect(eq(monitor.n_updates_rate, gr::Size_t{5U}));
    };

    "input tags end at the monitor, since its outputs carry metrics, not the input signal"_test = [] {
        Fixture fixture;
        auto&   source  = fixture.emplace<gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{1000U}}, {"repeat_tags", true}, {"verbose_console", false}});
        auto&   monitor = fixture.emplace<PerformanceMonitor<float>>({{"publish_rate", 0.f}});
        auto&   rates   = fixture.emplace<Rates>({{"log_samples", true}, {"verbose_console", false}});
        source._tags    = {{0UZ, gr::property_map{{"trigger_name", "tick"}}}}; // repeated: a tag on every sample
        expect(fixture.connect<"out", "in">(source, monitor).has_value());
        expect(fixture.connect<"outRate", "in">(monitor, rates).has_value());
        expect(fixture.run().has_value());

        expect(ge(rates._samples.size(), 1UZ)) << "the rates still arrive";
        expect(rates._tags.empty()) << "none of the 1000 input tags reaches a metric output";
    };

    "a stream slower than evaluate_perf_rate still reports, every publish_rate seconds"_test = [] {
        Fixture fixture;
        auto&   source  = fixture.emplace<gr::testing::ConstantSource<float>>({{"n_samples_max", gr::Size_t{1000U}}});
        auto&   monitor = fixture.emplace<PerformanceMonitor<float>>({{"publish_rate", 0.f}}); // the default evaluate_perf_rate, 1'000'000, is never reached
        auto&   rates   = fixture.emplace<Rates>({{"log_samples", true}});
        expect(fixture.connect<"out", "in">(source, monitor).has_value());
        expect(fixture.connect<"outRate", "in">(monitor, rates).has_value());
        expect(fixture.run().has_value());

        expect(ge(rates._samples.size(), 1UZ)) << "an interval of 0 s has elapsed at every call";
    };

    "device rates are the device_domain context's counter increments per second, and stay 0 for what it does not count"_test = [] {
        std::ignore = gr::device::DeviceContextRegistry::instance().registerContext(kCountingDomain, std::make_unique<gr::device::DeviceContextCpu>());
        Fixture fixture;
        auto&   source     = fixture.emplace<gr::testing::ConstantSource<float>>({{"n_samples_max", gr::Size_t{4000U}}});
        auto&   counter    = fixture.emplace<DispatchCounter>();
        auto&   monitor    = fixture.emplace<PerformanceMonitor<float>>({{"evaluate_perf_rate", gr::Size_t{1000U}}, {"publish_rate", 1000.f}, {"device_domain", std::string(kCountingDomain)}});
        auto&   dispatches = fixture.emplace<Rates>({{"log_samples", true}});
        auto&   toHost     = fixture.emplace<Rates>({{"log_samples", true}});
        expect(fixture.connect<"out", "in">(source, counter).has_value());
        expect(fixture.connect<"out", "in">(counter, monitor).has_value());
        expect(fixture.connect<"outDeviceDispatchRate", "in">(monitor, dispatches).has_value());
        expect(fixture.connect<"outDeviceToHostRate", "in">(monitor, toHost).has_value());
        expect(fixture.run().has_value());

        expect(eq(gr::device::DeviceContextRegistry::instance().tryResolve(kCountingDomain)->gpuDispatches.load(), std::uint64_t{4000U})) << "one dispatch per sample";
        expect(eq(dispatches._samples.size(), 4UZ)) << "4000 samples, one evaluation per 1000";
        // the counter may run ahead of the monitor, so the increments can fall into any of the intervals, but into one at least
        expect(std::ranges::all_of(dispatches._samples, [](double rate) { return rate >= 0.; }) && std::ranges::any_of(dispatches._samples, [](double rate) { return rate > 0.; }));
        expect(std::ranges::all_of(toHost._samples, [](double rate) { return rate == 0.; })) << "no bytes were counted";
    };

    "the memory figures leave on their own ports at each evaluation"_test = [] {
        Fixture fixture;
        auto&   source   = fixture.emplace<gr::testing::ConstantSource<float>>({{"n_samples_max", gr::Size_t{3000U}}});
        auto&   monitor  = fixture.emplace<PerformanceMonitor<float>>({{"evaluate_perf_rate", gr::Size_t{1000U}}, {"publish_rate", 1000.f}});
        auto&   resident = fixture.emplace<Rates>({{"log_samples", true}});
        auto&   address  = fixture.emplace<Rates>({{"log_samples", true}});
        expect(fixture.connect<"out", "in">(source, monitor).has_value());
        expect(fixture.connect<"outRes", "in">(monitor, resident).has_value());
        expect(fixture.connect<"outVirt", "in">(monitor, address).has_value());
        expect(fixture.run().has_value());

        expect(resident._samples.size() == 3UZ && address._samples.size() == 3UZ) << "3000 samples, one evaluation per 1000";
        for (std::size_t i = 0UZ; i < std::min(resident._samples.size(), address._samples.size()); ++i) {
            expect(address._samples[i] > 0.) << "the virtual size, or the wasm memory under Emscripten";
            expect(address._samples[i] >= resident._samples[i]) << "the resident pages are part of it";
        }
    };

    "an unknown device_domain reports zero device rates and the item rate as before"_test = [] {
        Fixture fixture;
        auto&   source     = fixture.emplace<gr::testing::ConstantSource<float>>({{"n_samples_max", gr::Size_t{2000U}}});
        auto&   monitor    = fixture.emplace<PerformanceMonitor<float>>({{"evaluate_perf_rate", gr::Size_t{1000U}}, {"publish_rate", 1000.f}, {"device_domain", std::string("gpu:absent")}});
        auto&   rates      = fixture.emplace<Rates>({{"log_samples", true}});
        auto&   dispatches = fixture.emplace<Rates>({{"log_samples", true}});
        expect(fixture.connect<"out", "in">(source, monitor).has_value());
        expect(fixture.connect<"outRate", "in">(monitor, rates).has_value());
        expect(fixture.connect<"outDeviceDispatchRate", "in">(monitor, dispatches).has_value());
        expect(fixture.run().has_value());

        expect(eq(rates._samples.size(), 2UZ));
        expect(eq(dispatches._samples.size(), 2UZ)) << "the dispatch rate is reported, as 0";
        expect(std::ranges::all_of(dispatches._samples, [](double rate) { return rate == 0.; }));
    };

    "a CSV file that cannot be opened refuses the start and puts the monitor into ERROR"_test = [] {
        PerformanceMonitor<float> monitor({{"output_csv_file_path", std::string("/nonexistent-directory/performance.csv")}});
        monitor.init(monitor.progress);
        const std::expected<void, gr::Error> started = monitor.changeStateTo(gr::lifecycle::State::RUNNING);
        expect(!started.has_value()) << fatal;
        expect(started.error().message.contains("failed to open file '/nonexistent-directory/performance.csv'"));
        expect(monitor.state() == gr::lifecycle::State::ERROR);
    };
};
const auto deviceTests = [] {
    using gr::testing::operator""_domain_test;

    "the device rate is its context's synchronisations per second, or on WebGPU, which queues launches without waiting, its dispatches"_domain_test = [](auto& fixture, std::string_view domain) {
        gr::device::DeviceContext* const context        = gr::device::DeviceContextRegistry::instance().tryResolve(domain);
        const bool                       queuesLaunches = std::ranges::contains(gr::testing::kWebGpuDomainNames, domain);
        const auto                       counted        = [&] { return queuesLaunches ? context->gpuDispatches.load() : context->syncCount(); };
        const std::uint64_t              countedBefore  = counted();
        auto&                            source         = fixture.template emplace<gr::testing::ConstantSource<float>>({{"n_samples_max", gr::Size_t{4000U}}});
        auto&                            pass           = fixture.template emplace<PassOnDevice>({{"gr:compute_domain", std::string(domain)}});
        auto&                            monitor        = fixture.template emplace<PerformanceMonitor<float>>({{"evaluate_perf_rate", gr::Size_t{1000U}}, {"publish_rate", 1000.f}, {"device_domain", std::string(domain)}});
        auto&                            rates          = fixture.template emplace<Rates>({{"log_samples", true}});
        const std::string                ratePort       = queuesLaunches ? "outDeviceDispatchRate" : "outDeviceSyncRate";
        expect(fixture.template connect<"out", "in">(source, pass).has_value());
        expect(fixture.template connect<"out", "in">(pass, monitor).has_value());
        expect(fixture.graph.connect(monitor, gr::PortDefinition{ratePort}, rates, gr::PortDefinition{std::string("in")}).has_value());
        expect(fixture.run().has_value()) << domain;

        expect(gt(counted(), countedBefore)) << domain << ": the dispatches synchronised, or ran on the adapter";
        expect(eq(rates._samples.size(), 4UZ)) << domain;
        expect(std::ranges::all_of(rates._samples, [](double rate) { return rate >= 0.; }) && std::ranges::any_of(rates._samples, [](double rate) { return rate > 0.; })) << domain;
    } | gr::testing::overGraphs(gr::testing::kOffloadDomains);
};
} // namespace

int main() {
    "PerformanceMonitor"_test                               = tests;
    "PerformanceMonitor on every served device domain"_test = deviceTests;
    return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0;
}
