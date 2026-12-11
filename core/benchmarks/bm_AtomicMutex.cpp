#include <benchmark.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <tuple>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/WaitStrategy.hpp>
#include <gnuradio-4.0/test/ApplySettings.hpp>

namespace {
constexpr std::chrono::microseconds kDesignTime{200};

struct SlowDesign : gr::Block<SlowDesign> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    gr::Annotated<float, "gain"> gain = 1.f;

    GR_MAKE_REFLECTABLE(SlowDesign, in, out, gain);

    static inline std::atomic<std::uint32_t> designsStarted{0U};

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x * gain; }

    void settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& /*newSettings*/) const noexcept {
        designsStarted.fetch_add(1U, std::memory_order_release);
        designsStarted.notify_one();
        const auto designed = std::chrono::steady_clock::now() + kDesignTime;
        while (std::chrono::steady_clock::now() < designed) {
        }
    }
};
} // namespace

inline const boost::ut::suite<"AtomicMutex"> _atomicMutex = [] {
    using namespace benchmark;
    constexpr std::size_t kRepetitions = 10UZ;

    {
        constexpr std::size_t kLocks = 10'000'000UZ;
        gr::AtomicMutex<>     mutex;
        "uncontended lock and unlock"_benchmark.repeat<kRepetitions>(kLocks) = [&mutex] {
            for (std::size_t i = 0UZ; i < kLocks; ++i) {
                std::lock_guard lock(mutex);
            }
        };
    }

    {
        constexpr std::size_t      kReads = 200UZ;
        SlowDesign                 block;
        std::atomic<std::uint32_t> readRequests{0U};
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();
        std::jthread designer([&block, &readRequests](std::stop_token stop) {
            std::stop_callback wakeDesigner(stop, [&readRequests] {
                readRequests.fetch_add(1U, std::memory_order_release);
                readRequests.notify_one();
            });
            std::uint32_t      served = 0U;
            for (float gain = 1.f; !stop.stop_requested(); gain += 1.f) {
                readRequests.wait(served, std::memory_order_acquire);
                served      = readRequests.load(std::memory_order_acquire);
                std::ignore = gr::testing::applySettings(block, {{"gain", gain}});
            }
        });
        "settings read blocked by one 200 us change in another thread"_benchmark.repeat<kRepetitions>(kReads) = [&block, &readRequests] {
            for (std::size_t i = 0UZ; i < kReads; ++i) {
                const std::uint32_t started = SlowDesign::designsStarted.load(std::memory_order_acquire);
                readRequests.fetch_add(1U, std::memory_order_release);
                readRequests.notify_one();
                SlowDesign::designsStarted.wait(started, std::memory_order_acquire);
                std::ignore = block.settings().get(std::string("gain"));
            }
        };
    }

    {
        constexpr std::size_t kReads = 20UZ;
        SlowDesign            block;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();
        std::jthread designer([&block](std::stop_token stop) {
            for (float gain = 1.f; !stop.stop_requested(); gain += 1.f) {
                std::ignore = gr::testing::applySettings(block, {{"gain", gain}});
            }
        });
        "settings read while another thread applies 200 us changes back to back"_benchmark.repeat<kRepetitions>(kReads) = [&block] {
            for (std::size_t i = 0UZ; i < kReads; ++i) {
                SlowDesign::designsStarted.wait(SlowDesign::designsStarted.load(std::memory_order_acquire), std::memory_order_acquire);
                std::ignore = block.settings().get(std::string("gain"));
            }
        };
    }
};

int main() { /* not needed by the UT framework */ }
