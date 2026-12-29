#ifndef GNURADIO_LIFECYCLE_HPP
#define GNURADIO_LIFECYCLE_HPP

#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#include <gnuradio-4.0/AtomicRef.hpp>
#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/meta/InlineHints.hpp>

#include <expected>
#include <string>
#include <type_traits>

// including windows.h sets a macro ERROR to 0.  This causes compile errors with
// LIfeCycle.hpp.  If we undefine it, this builds properly.
#ifdef _WIN32
#undef ERROR
#endif

namespace gr::lifecycle {
/**
 * @enum lifecycle::State enumerates the possible states of a `Scheduler` lifecycle.
 *
 * Transition between the following states is triggered by specific actions or events:
 * - `IDLE`: The initial state before the scheduler has been initialized.
 * - `INITIALISED`: The scheduler has been initialized and is ready to start running.
 * - `RUNNING`: The scheduler is actively running.
 * - `REQUESTED_PAUSE`: A pause has been requested, and the scheduler is in the process of pausing.
 * - `PAUSED`: The scheduler is paused and can be resumed or stopped.
 * - `REQUESTED_STOP`: A stop has been requested, and the scheduler is in the process of stopping.
 * - `STOPPED`: The scheduler has been stopped and can be reset or re-initialized.
 * - `ERROR`: An error state that can be reached from any state at any time, requiring a reset.
 *
 * @note All `Block<T>`-derived classes can optionally implement any subset of the lifecycle methods
 * (`start()`, `stop()`, `reset()`, `pause()`, `resume()`) to handle state changes of the `Scheduler`.
 *
 * State diagram:
 *
 *                 Block<T>()              can be reached from
 *                    │                   anywhere and anytime.
 *              ┌─────┴────┐                   ┌────┴────┐
 * ┌────────────┤   IDLE   │                   │  ERROR  │
 * │            └────┬─────┘                   └────┬────┘
 * │                 │ init()                       │ reset()
 * │                 v                              │
 * │         ┌───────┴───────┐                      │
 * ├<────────┤  INITIALISED  ├<─────────────────────┤
 * │         └───────┬───────┘                      │
 * │                 │ start()                      │
 * │                 v                              │
 * │   stop() ┌──────┴──────┐                       │  ╓
 * │ ┌────────┤   RUNNING   ├<──────────┐           │  ║
 * │ │        └─────┬───────┘           │           │  ║
 * │ │              │ pause()           │           │  ║  isActive(lifecycle::State) ─> true
 * │ │              v                   │ resume()  │  ║
 * │ │    ┌─────────┴─────────┐   ┌─────┴─────┐     │  ║
 * │ │    │  REQUESTED_PAUSE  ├──>┤  PAUSED   │     │  ║
 * │ │    └──────────┬────────┘   └─────┬─────┘     │  ╙
 * │ │               │ stop()           │ stop()    │
 * │ │               v                  │           │
 * │ │     ┌─────────┴────────┐         │           │  ╓
 * │ └────>┤  REQUESTED_STOP  ├<────────┘           │  ║
 * │       └────────┬─────────┘                     │  ║
 * │                │                               │  ║  isShuttingDown(lifecycle::State) ─> true
 * │                v                               │  ║
 * │          ┌─────┴─────┐ reset()                 │  ║
 * └─────────>│  STOPPED  ├─────────────────────────┘  ║
 *            └─────┬─────┘                            ╙
 *                  │
 *                  v
 *              ~Block<T>()
 */
enum class State : char { IDLE, INITIALISED, RUNNING, REQUESTED_PAUSE, PAUSED, REQUESTED_STOP, STOPPED, ERROR };
using enum State;

} // namespace gr::lifecycle

// Compile-time performance override; phased out with C++26 reflection.
namespace gr::meta::detail {
template<>
struct EnumTraits<gr::lifecycle::State> {
    static constexpr std::array<std::pair<gr::lifecycle::State, std::string_view>, 8> entries = {{
        {gr::lifecycle::State::IDLE, "IDLE"},
        {gr::lifecycle::State::INITIALISED, "INITIALISED"},
        {gr::lifecycle::State::RUNNING, "RUNNING"},
        {gr::lifecycle::State::REQUESTED_PAUSE, "REQUESTED_PAUSE"},
        {gr::lifecycle::State::PAUSED, "PAUSED"},
        {gr::lifecycle::State::REQUESTED_STOP, "REQUESTED_STOP"},
        {gr::lifecycle::State::STOPPED, "STOPPED"},
        {gr::lifecycle::State::ERROR, "ERROR"},
    }};
};
} // namespace gr::meta::detail

namespace gr::lifecycle {

inline constexpr bool isActive(lifecycle::State state) noexcept { return state == RUNNING || state == REQUESTED_PAUSE || state == PAUSED; }

inline constexpr bool isShuttingDown(lifecycle::State state) noexcept { return state == REQUESTED_STOP || state == STOPPED; }

constexpr bool isValidTransition(const State from, const State to) noexcept {
    if (to == State::ERROR || from == to) {
        // can transit to ERROR from any state
        return true;
    }
    switch (from) {
    case State::IDLE: return to == State::INITIALISED || to == State::REQUESTED_STOP || to == State::STOPPED;
    case State::INITIALISED: return to == State::RUNNING || to == State::REQUESTED_STOP || to == State::STOPPED;
    case State::RUNNING: return to == State::REQUESTED_PAUSE || to == State::REQUESTED_STOP;
    case State::REQUESTED_PAUSE: return to == State::PAUSED;
    case State::PAUSED: return to == State::RUNNING || to == State::REQUESTED_STOP;
    case State::REQUESTED_STOP: return to == State::STOPPED;
    case State::STOPPED: return to == State::INITIALISED;
    case State::ERROR: return to == State::INITIALISED;
    default: return false;
    }
}

enum class StorageType { ATOMIC, NON_ATOMIC };

/**
 * @brief StateMachine class template that manages the lifecycle states of a Scheduler or Block.
 * It is designed to be inherited by blocks (TDerived) to safely and effectively manage their lifecycle state transitions.
 *
 * If implemented in TDerived, the following specific lifecycle methods are called:
 * - `init()`   when transitioning from IDLE to INITIALISED
 * - `start()`  when transitioning from INITIALISED to RUNNING
 * - `stop()`   when transitioning from any `isActive(State)` to REQUESTED_STOP
 * - `pause()`  when transitioning from RUNNING to REQUESTED_PAUSE
 * - `resume()` when transitioning from PAUSED to RUNNING
 * - `reset()`  when transitioning from any state (typically ERROR or STOPPED) to INITIALISED.
 * Each may return `std::expected<void, Error>`: an error, or an exception it throws, puts the StateMachine into ERROR and is returned by `changeStateTo`.
 *
 * To react to state changes, TDerived can implement the `stateChanged(State newState)` method.
 *
 * @tparam TDerived The derived class type implementing specific lifecycle methods.
 * @tparam storageType Specifies the storage type for the state, allowing for atomic operations
 *         for thread-safe state changes. Defaults to ATOMIC.
 */
template<typename TDerived, StorageType storageType = StorageType::ATOMIC>
class StateMachine {
protected:
    mutable State _state{lifecycle::State::IDLE};

    void setAndNotifyState(State newState) {
        if constexpr (storageType == StorageType::ATOMIC) {
            gr::atomic_ref(_state).store_release(newState);
            gr::atomic_ref(_state).notify_all();
        } else {
            _state = newState;
        }
        notifyStateChanged(newState);
    }

    // on failure 'oldState' holds the state another thread set meanwhile
    [[nodiscard]] bool claimTransition(State& oldState, State newState) noexcept {
        if constexpr (storageType == StorageType::ATOMIC) {
            if (!gr::atomic_ref(_state).compare_exchange(oldState, newState)) {
                return false;
            }
            gr::atomic_ref(_state).notify_all();
        } else {
            _state = newState;
        }
        return true;
    }

    void notifyStateChanged(State newState) {
        if constexpr (requires(TDerived d) { d.stateChanged(newState); }) {
            static_cast<TDerived*>(this)->stateChanged(newState);
        }
        if constexpr (requires(TDerived& d) { d.notifyProgress(); }) {
            if (newState != State::INITIALISED) { // a parked worker re-reads the states it waits on; none waits for INITIALISED
                static_cast<TDerived*>(this)->notifyProgress();
            }
        }
    }

    std::string getBlockName() {
        if constexpr (requires(TDerived d) { d.uniqueName(); }) {
            return std::string{static_cast<TDerived*>(this)->uniqueName()};
        } else if constexpr (requires(TDerived d) { d.unique_name; }) {
            return std::string{static_cast<TDerived*>(this)->unique_name};
        } else {
            return "unknown block/item";
        }
    }

    template<typename TMethod>
    std::expected<void, Error> invokeLifecycleMethod(TMethod method, [[maybe_unused]] log::CallSite location) {
        const auto callMethod = [this, method]() -> std::expected<void, Error> {
            if constexpr (std::is_void_v<std::invoke_result_t<TMethod, TDerived&>>) {
                (static_cast<TDerived*>(this)->*method)();
                return {};
            } else if (std::expected<void, Error> done = (static_cast<TDerived*>(this)->*method)(); !done) {
                return std::unexpected(Error{gr::format("Block '{}': {}", getBlockName(), done.error().message), done.error().callSite, done.error().errorTime});
            }
            return {};
        };
#if __cpp_exceptions
        std::expected<void, Error> done = [&]() -> std::expected<void, Error> {
            try {
                return callMethod();
            } catch (const gr::exception& e) {
                return std::unexpected(Error{gr::format("Block '{}' throws: {}", getBlockName(), e.what()), e.callSite, e.errorTime});
            } catch (const std::exception& e) {
                return std::unexpected(Error{gr::format("Block '{}' throws: {}", getBlockName(), e.what()), location});
            } catch (...) {
                return std::unexpected(Error{gr::format("Block '{}' throws: {}", getBlockName(), "unknown unnamed error"), location});
            }
        }();
#else
        std::expected<void, Error> done = callMethod();
#endif
        if (!done) [[unlikely]] {
            setAndNotifyState(State::ERROR);
        }
        return done;
    }

public:
    StateMachine() noexcept {
        if constexpr (storageType == StorageType::ATOMIC) {
            gr::atomic_ref(_state).store_release(State::IDLE);
        }
    }

    StateMachine(StateMachine&& other) noexcept { *this = std::move(other); }
    ~StateMachine()                              = default;
    StateMachine(const StateMachine&)            = delete;
    StateMachine& operator=(const StateMachine&) = delete;

    StateMachine& operator=(StateMachine&& other) noexcept {
        // _other's state is put in STOPPED, so that a moved-from ~Block() becomes a no-op
        if (this != &other) {
            if constexpr (storageType == StorageType::ATOMIC) {
                gr::atomic_ref(_state).store_release(gr::atomic_ref(other._state).load_acquire());
                gr::atomic_ref(other._state).store_release(State::STOPPED);
            } else {
                _state       = other._state;
                other._state = State::STOPPED;
            }
        }
        return *this;
    }

    [[nodiscard]] neverinline std::expected<void, Error> changeStateTo(State newState, log::CallSite location = {}) {
        State oldState = state();
        do {
            if (oldState == newState || (oldState == STOPPED && newState == REQUESTED_STOP) || (oldState == PAUSED && newState == REQUESTED_PAUSE)) {
                return {};
            }
            if (!isValidTransition(oldState, newState)) {
                return std::unexpected(Error{gr::format("Block '{}' invalid state transition in {} from {} -> to {}", //
                                                 getBlockName(), gr::meta::type_name<TDerived>(),                     //
                                                 gr::meta::enumName(oldState).value_or(""), gr::meta::enumName(newState).value_or("")),
                    location});
            }
        } while (!claimTransition(oldState, newState));
        notifyStateChanged(newState);

        if constexpr (std::is_same_v<TDerived, void>) {
            return {};
        } else {
            if constexpr (requires(TDerived& d) { d.init(); }) {
                if (oldState == State::IDLE && newState == State::INITIALISED) {
                    return invokeLifecycleMethod(&TDerived::init, location);
                }
            }
            if constexpr (requires(TDerived& d) { d.start(); }) {
                if (oldState == State::INITIALISED && newState == State::RUNNING) {
                    return invokeLifecycleMethod(&TDerived::start, location);
                }
            }
            if constexpr (requires(TDerived& d) { d.stop(); }) {
                if (newState == State::REQUESTED_STOP) {
                    return invokeLifecycleMethod(&TDerived::stop, location);
                }
            }
            if constexpr (requires(TDerived& d) { d.pause(); }) {
                if (newState == State::REQUESTED_PAUSE) {
                    return invokeLifecycleMethod(&TDerived::pause, location);
                }
            }
            if constexpr (requires(TDerived& d) { d.resume(); }) {
                if ((oldState == State::REQUESTED_PAUSE || oldState == State::PAUSED) && newState == State::RUNNING) {
                    return invokeLifecycleMethod(&TDerived::resume, location);
                }
            }
            if constexpr (requires(TDerived& d) { d.reset(); }) {
                if (oldState != State::IDLE && newState == State::INITIALISED) {
                    return invokeLifecycleMethod(&TDerived::reset, location);
                }
            }

            return {};
        }
    }

    [[nodiscard]] State state() const noexcept {
        if constexpr (storageType == StorageType::ATOMIC) {
            return gr::atomic_ref(_state).load_acquire();
        } else {
            return _state;
        }
    }

    void waitOnState(State oldState)
    requires(storageType == StorageType::ATOMIC)
    {
        gr::atomic_ref(_state).wait(oldState);
    }
};

} // namespace gr::lifecycle

#endif // GNURADIO_LIFECYCLE_HPP
