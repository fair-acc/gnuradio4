#ifndef GNURADIO_WAITSTRATEGY_HPP
#define GNURADIO_WAITSTRATEGY_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "Logger.hpp"
#include "Sequence.hpp"
#include <gnuradio-4.0/meta/InlineHints.hpp>

#ifdef __EMSCRIPTEN__
#include <emscripten/threading.h>
#endif

namespace gr {
// clang-format off
/**
 * Wait for the given sequence to be available.  It is possible for this method to return a value less than the sequence number supplied depending on the implementation of the WaitStrategy.
 * A common use for this is to signal a timeout.Any EventProcessor that is using a WaitStrategy to get notifications about message becoming available should remember to handle this case.
 * The BatchEventProcessor<T> explicitly handles this case and will signal a timeout if required.
 *
 * \param sequence sequence to be waited on.
 * \param cursor Ring buffer cursor on which to wait.
 * \param dependentSequence on which to wait.
 * \param barrier barrier the IEventProcessor is waiting on.
 * \returns the sequence that is available which may be greater than the requested sequence.
 */
template<typename T>
inline constexpr bool isWaitStrategy = requires(T /*const*/ t, const std::size_t sequence, const Sequence &cursor, std::vector<std::shared_ptr<Sequence>> &dependentSequences) {
    { t.waitFor(sequence, cursor, dependentSequences) } -> std::same_as<std::size_t>;
};
static_assert(!isWaitStrategy<int>);

template<typename T>
concept WaitStrategyLike = isWaitStrategy<T>;



/**
 * Busy Spin strategy that uses a busy spin loop for IEventProcessor's waiting on a barrier.
 * This strategy will use CPU resource to avoid syscalls which can introduce latency jitter.
 * It is best used when threads can be bound to specific CPU cores.
 */
struct BusySpinWaitStrategy {
    std::size_t waitFor(const std::size_t sequence, const Sequence & /*cursor*/, const std::vector<std::shared_ptr<Sequence>> &dependentSequences) const {
        std::size_t availableSequence;
        while ((availableSequence = detail::getMinimumSequence(dependentSequences)) < sequence) {
            // optional: barrier check alert
        }
        return availableSequence;
    }
};
static_assert(WaitStrategyLike<BusySpinWaitStrategy>);

/**
 * Sleeping strategy that initially spins, then uses a std::this_thread::yield(), and eventually sleep. T
 * his strategy is a good compromise between performance and CPU resource.
 * Latency spikes can occur after quiet periods.
 */
class SleepingWaitStrategy {
    static const std::int32_t _defaultRetries = 200;
    std::int32_t              _retries        = 0;

public:
    explicit SleepingWaitStrategy(std::int32_t retries = _defaultRetries)
        : _retries(retries) {
    }

    std::size_t waitFor(const std::size_t sequence, const Sequence & /*cursor*/, const std::vector<std::shared_ptr<Sequence>> &dependentSequences) const {
        auto       counter    = _retries;
        const auto waitMethod = [&counter]() {
            // optional: barrier check alert

            if (counter > 100) {
                --counter;
            } else if (counter > 0) {
                --counter;
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(0));
            }
        };

        std::size_t availableSequence;
        while ((availableSequence = detail::getMinimumSequence(dependentSequences)) < sequence) {
            waitMethod();
        }

        return availableSequence;
    }
};
static_assert(WaitStrategyLike<SleepingWaitStrategy>);

/**
 * Yielding strategy that uses a Thread.Yield() for IEventProcessors waiting on a barrier after an initially spinning.
 * This strategy is a good compromise between performance and CPU resource without incurring significant latency spikes.
 */
class YieldingWaitStrategy {
    const std::size_t _spinTries = 100;

public:
    std::size_t waitFor(const std::size_t sequence, const Sequence & /*cursor*/, const std::vector<std::shared_ptr<Sequence>> &dependentSequences) const {
        auto       counter    = _spinTries;
        const auto waitMethod = [&counter]() {
            // optional: barrier check alert

            if (counter == 0) {
                std::this_thread::yield();
            } else {
                --counter;
            }
        };

        std::size_t availableSequence;
        while ((availableSequence = detail::getMinimumSequence(dependentSequences)) < sequence) {
            waitMethod();
        }

        return availableSequence;
    }
};
static_assert(WaitStrategyLike<YieldingWaitStrategy>);

struct NoWaitStrategy {
    std::size_t waitFor(const std::size_t sequence, const Sequence & /*cursor*/, const std::vector<std::shared_ptr<Sequence>> & /*dependentSequences*/) const {
        // wait for nothing
        return sequence;
    }
};
static_assert(WaitStrategyLike<NoWaitStrategy>);

inline void relaxCpu() noexcept {
#if defined(__aarch64__) || defined(__arm__) || defined(_M_ARM) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

/**
 *
 * SpinWait is meant to be used as a tool for waiting in situations where the thread is not allowed to block.
 *
 * In order to get the maximum performance, the implementation first spins for `YIELD_THRESHOLD` times, and then
 * alternates between yielding, spinning and putting the thread to sleep, to allow other threads to be scheduled
 * by the kernel to avoid potential CPU contention.
 *
 * The number of spins, yielding, and sleeping for either '0 ms' or '1 ms' is controlled by the NTTP constants
 * @tparam YIELD_THRESHOLD
 * @tparam SLEEP_0_EVERY_HOW_MANY_TIMES
 * @tparam SLEEP_1_EVERY_HOW_MANY_TIMES
 */
template<std::int32_t YIELD_THRESHOLD = 10, std::int32_t SLEEP_0_EVERY_HOW_MANY_TIMES = 5, std::int32_t SLEEP_1_EVERY_HOW_MANY_TIMES = 20>
class SpinWait {
    using Clock         = std::conditional_t<std::chrono::high_resolution_clock::is_steady, std::chrono::high_resolution_clock, std::chrono::steady_clock>;
    std::int32_t _count = 0;
    static void  spinWaitInternal(std::int32_t iterationCount) noexcept {
        for (auto i = 0; i < iterationCount; i++) {
#ifdef __EMSCRIPTEN__
            // pthreads proxy their output and file access to the main thread, and a caller polling there after a hand-off relies on these sleeps to run them
            if (emscripten_is_main_runtime_thread()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
#endif
            relaxCpu();
        }
    }

public:
    SpinWait() = default;

    [[nodiscard]] std::int32_t count() const noexcept { return _count; }
    [[nodiscard]] bool         nextSpinWillYield() const noexcept { return _count > YIELD_THRESHOLD; }

    void                       spinOnce() {
        if (nextSpinWillYield()) {
            auto num = _count >= YIELD_THRESHOLD ? _count - 10 : _count;
            if (num % SLEEP_1_EVERY_HOW_MANY_TIMES == SLEEP_1_EVERY_HOW_MANY_TIMES - 1) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } else {
                if (num % SLEEP_0_EVERY_HOW_MANY_TIMES == SLEEP_0_EVERY_HOW_MANY_TIMES - 1) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(0));
                } else {
                    std::this_thread::yield();
                }
            }
        } else {
            spinWaitInternal(4 << _count);
        }

        if (_count == std::numeric_limits<std::int32_t>::max()) {
            _count = YIELD_THRESHOLD;
        } else {
            ++_count;
        }
    }

    void reset() noexcept { _count = 0; }

    template<typename T>
    requires std::is_nothrow_invocable_r_v<bool, T>
    bool
    spinUntil(const T &condition) const { return spinUntil(condition, -1); }

    template<typename T>
    requires std::is_nothrow_invocable_r_v<bool, T>
    bool
    spinUntil(const T &condition, std::int64_t millisecondsTimeout) const {
        if (millisecondsTimeout < -1) [[unlikely]] {
            gr::log::fatal("WaitStrategy::spinUntil: timeout {} ms is out of range, -1 waits forever", millisecondsTimeout);
        }

        std::int64_t num = 0;
        if (millisecondsTimeout != 0 && millisecondsTimeout != -1) {
            num = getTickCount();
        }

        SpinWait spinWait;
        while (!condition()) {
            if (millisecondsTimeout == 0) {
                return false;
            }

            spinWait.spinOnce();

            if (millisecondsTimeout != 1 && spinWait.nextSpinWillYield() && millisecondsTimeout <= (getTickCount() - num)) {
                return false;
            }
        }

        return true;
    }

    [[nodiscard]] static std::int64_t getTickCount() { return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }
};

/**
 * Spin strategy that uses a SpinWait for IEventProcessors waiting on a barrier.
 * This strategy is a good compromise between performance and CPU resource.
 * Latency spikes can occur after quiet periods.
 */
struct SpinWaitWaitStrategy {
    std::size_t waitFor(const std::size_t sequence, const Sequence & /*cursor*/, const std::vector<std::shared_ptr<Sequence>> &dependentSequence) const {
        std::size_t availableSequence;

        SpinWait     spinWait;
        while ((availableSequence = detail::getMinimumSequence(dependentSequence)) < sequence) {
            // optional: barrier check alert
            spinWait.spinOnce();
        }

        return availableSequence;
    }
};
static_assert(WaitStrategyLike<SpinWaitWaitStrategy>);

#if __cpp_lib_atomic_wait
struct AtomicWaitSleep {
    static void sleep(const std::atomic<std::uint32_t> &state, std::uint32_t lockedValue, std::size_t /*attempt*/) noexcept { state.wait(lockedValue, std::memory_order_relaxed); }
    static void wake(std::atomic<std::uint32_t> &state) noexcept { state.notify_one(); }
};
#endif

struct BackoffSleep {
    static constexpr std::size_t kMaxBackoffShift = 10UZ;

    static void sleep(const std::atomic<std::uint32_t> & /*state*/, std::uint32_t /*lockedValue*/, std::size_t attempt) noexcept {
        const std::size_t iterations = 1UZ << std::min(attempt, kMaxBackoffShift);
        for (std::size_t i = 0UZ; i < iterations; ++i) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
    }
};

#if __cpp_lib_atomic_wait
using DefaultMutexSleep = AtomicWaitSleep;
#else
using DefaultMutexSleep = BackoffSleep;
#endif

/**
 * A mutex in one atomic word that needs no thread library (U. Drepper, "Futexes Are Tricky", 2011, mutex3, as in Rust's futex mutex).
 * `TSleep::sleep(state, lockedValue, attempt)` returns after a while or once `state` is not `lockedValue`; the unlock calls `TSleep::wake(state)` if it exists.
 */
template<typename TSleep = DefaultMutexSleep>
class AtomicMutex {
    static constexpr std::uint32_t kUnlocked            = 0U;
    static constexpr std::uint32_t kLocked              = 1U;
    static constexpr std::uint32_t kLockedWithSleeper   = 2U;
    static constexpr std::size_t   kSpinsBeforeSleeping = 100UZ;

    std::atomic<std::uint32_t> _state{kUnlocked};

    [[nodiscard]] std::uint32_t spinWhileLocked() const noexcept {
        std::uint32_t state = _state.load(std::memory_order_relaxed);
        for (std::size_t spin = 0UZ; state == kLocked && spin < kSpinsBeforeSleeping; ++spin) {
            relaxCpu();
            state = _state.load(std::memory_order_relaxed);
        }
        return state;
    }

    neverinline void lockContended() noexcept {
        std::uint32_t state = spinWhileLocked();
        if (state == kUnlocked && _state.compare_exchange_strong(state, kLocked, std::memory_order_acquire, std::memory_order_relaxed)) {
            return;
        }
        for (std::size_t attempt = 0UZ; state == kLockedWithSleeper || _state.exchange(kLockedWithSleeper, std::memory_order_acquire) != kUnlocked; ++attempt) {
            TSleep::sleep(_state, kLockedWithSleeper, attempt);
            state = spinWhileLocked();
        }
    }

public:
    AtomicMutex()                               = default;
    AtomicMutex(const AtomicMutex &)            = delete;
    AtomicMutex &operator=(const AtomicMutex &) = delete;

    void lock() noexcept {
        std::uint32_t expected = kUnlocked;
        if (!_state.compare_exchange_strong(expected, kLocked, std::memory_order_acquire, std::memory_order_relaxed)) [[unlikely]] {
            lockContended();
        }
    }

    void unlock() noexcept {
        if constexpr (requires { TSleep::wake(_state); }) {
            if (_state.exchange(kUnlocked, std::memory_order_release) == kLockedWithSleeper) [[unlikely]] {
                TSleep::wake(_state);
            }
        } else {
            _state.store(kUnlocked, std::memory_order_release);
        }
    }
};

// clang-format on
} // namespace gr

#endif // GNURADIO_WAITSTRATEGY_HPP
