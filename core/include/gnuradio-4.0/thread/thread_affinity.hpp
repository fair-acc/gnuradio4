#ifndef THREADAFFINITY_HPP
#define THREADAFFINITY_HPP

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <expected>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#if !defined(_WIN32) && (defined(__unix__) || defined(__unix) || (defined(__APPLE__) && defined(__MACH__))) || defined(__MINGW32__) // UNIX-style OS
#include <unistd.h>
#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__)
#include <pthread.h>
#include <sched.h>
#endif
#endif

#if defined(__EMSCRIPTEN__)
#include <cstdlib> // for atoi()
#include <emscripten.h>
#else
#if !defined(_WIN32)
#include <sys/resource.h>
#endif
#endif

namespace gr::thread_pool::thread {

constexpr size_t THREAD_MAX_NAME_LENGTH = 16; // gr:ignore public API

template<class type>
#if __cpp_lib_jthread >= 201911L
concept thread_type = std::is_same_v<type, std::thread> || std::is_same_v<type, std::jthread>;
#else
concept thread_type = std::is_same_v<type, std::thread>;
#endif

namespace detail {
#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
template<typename Tp, typename... Us>
constexpr decltype(auto) firstElement(Tp&& t, Us&&...) noexcept {
    return std::forward<Tp>(t);
}

inline constexpr pthread_t getPosixHandler(thread_type auto&... t) noexcept {
    if constexpr (sizeof...(t) > 0) {
        return firstElement(t...).native_handle();
    } else {
        return pthread_self();
    }
}

inline std::string getThreadName(const pthread_t& handle) {
    if (handle == 0U) {
        return "uninitialised thread";
    }
    char threadName[THREAD_MAX_NAME_LENGTH];
    if (int rc = pthread_getname_np(handle, threadName, THREAD_MAX_NAME_LENGTH); rc != 0) {
        return "unknown thread name";
    }
    return std::string{threadName, strnlen(threadName, THREAD_MAX_NAME_LENGTH)};
}

inline int getPid() { return getpid(); }
#else
inline int getPid() { return 0; }
#endif
} // namespace detail

#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
inline std::string getProcessName(const int pid = detail::getPid()) {
    std::FILE* const comm = std::fopen(gr::format("/proc/{}/comm", pid).c_str(), "r");
    if (comm == nullptr) {
        return "unknown_process";
    }
    const gr::on_scope_exit closeComm{[comm] { std::fclose(comm); }};
    std::array<char, 64UZ>  name{};
    if (std::fgets(name.data(), static_cast<int>(name.size()), comm) == nullptr) {
        return "unknown_process";
    }
    const std::string_view line{name.data()};
    return std::string(line.substr(0UZ, line.find('\n')));
}
#else
inline std::string getProcessName(const int /*pid*/ = -1) { return "unknown_process"; }
#endif

#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
inline std::string getThreadName(thread_type auto&... thread) { return detail::getThreadName(detail::getPosixHandler(thread...)); } // gr:ignore public API
#else
inline std::string getThreadName(thread_type auto&... /*thread*/) { return "unknown thread name"; }
#endif

#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<void, Error> setProcessName(const std::string_view& processName, int pid = detail::getPid()) { // gr:ignore public API
    std::FILE* const comm = std::fopen(gr::format("/proc/{}/comm", pid).c_str(), "w");
    if (comm == nullptr) {
        return std::unexpected(Error(gr::format("setProcessName({},{})", processName, pid)));
    }
    const std::string_view name    = processName.substr(0UZ, 15UZ);
    const bool             written = std::fwrite(name.data(), 1UZ, name.size(), comm) == name.size();
    if (std::fclose(comm) != 0 || !written) {
        return std::unexpected(Error(gr::format("setProcessName({},{}): the name was not written", processName, pid)));
    }
    return {};
}
#else
[[nodiscard]] inline std::expected<void, Error> setProcessName(const std::string_view& /*processName*/, int /*pid*/ = -1) { return {}; }
#endif

#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
inline void setThreadName(const std::string_view& threadName, thread_type auto&... thread) {
    const pthread_t handle = detail::getPosixHandler(thread...);
    if (handle == 0U) {
        gr::log::warning("setThreadName({}) named nothing: the thread is not running", threadName);
        return;
    }
    std::array<char, THREAD_MAX_NAME_LENGTH> truncatedName{};
    std::ranges::copy(threadName.substr(0UZ, THREAD_MAX_NAME_LENGTH - 1UZ), truncatedName.begin());
    if (int rc = pthread_setname_np(handle, truncatedName.data()); rc != 0) {
        gr::log::warning("setThreadName({}) kept the old name: error code {}", threadName, rc);
    }
}
#else
inline void setThreadName(const std::string_view& /*threadName*/, thread_type auto&... /*thread*/) {}
#endif

#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
namespace detail {
inline std::vector<bool> getAffinityMask(const cpu_set_t& cpuSet) {
    std::vector<bool> bitMask(std::min(sizeof(cpu_set_t), static_cast<size_t>(std::thread::hardware_concurrency())));
    for (size_t i = 0; i < bitMask.size(); i++) {
        bitMask[i] = CPU_ISSET(i, &cpuSet);
    }
    return bitMask;
}

template<class T>
requires requires(T value) { value[0]; }
inline constexpr cpu_set_t getAffinityMask(const T& threadMap) {
    cpu_set_t cpuSet;
    CPU_ZERO(&cpuSet);
    size_t nMax = std::min(threadMap.size(), static_cast<size_t>(std::thread::hardware_concurrency()));
    for (size_t i = 0; i < nMax; i++) {
        if (threadMap[i]) {
            CPU_SET(i, &cpuSet);
        } else {
            CPU_CLR(i, &cpuSet);
        }
    }
    return cpuSet;
}
} // namespace detail
#endif

#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<std::vector<bool>, Error> getThreadAffinity(thread_type auto&... thread) { // gr:ignore public API
    const pthread_t handle = detail::getPosixHandler(thread...);
    if (handle == 0U) {
        return std::unexpected(Error("getThreadAffinity(thread_type) -- the thread is not running"));
    }
    cpu_set_t cpuSet;
    if (int rc = pthread_getaffinity_np(handle, sizeof(cpu_set_t), &cpuSet); rc != 0) {
        return std::unexpected(Error(gr::format("getThreadAffinity({}) - pthread_getaffinity_np return code: {}", detail::getThreadName(handle), rc)));
    }
    return detail::getAffinityMask(cpuSet);
}
#else
[[nodiscard]] inline std::expected<std::vector<bool>, Error> getThreadAffinity(thread_type auto&...) {
    return std::vector<bool>(std::thread::hardware_concurrency()); // cannot set affinity for non-posix threads
}
#endif

template<class T>
requires requires(T value) { value[0]; }
#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<void, Error> setThreadAffinity(const T& threadMap, thread_type auto&... thread) { // gr:ignore public API
    const pthread_t handle = detail::getPosixHandler(thread...);
    if (handle == 0U) {
        return std::unexpected(Error(gr::format("setThreadAffinity(std::vector<bool, {}> = {{{}}}, thread_type) -- the thread is not running", threadMap.size(), gr::join(threadMap, ", "))));
    }
    cpu_set_t cpuSet = detail::getAffinityMask(threadMap);
    if (int rc = pthread_setaffinity_np(handle, sizeof(cpu_set_t), &cpuSet); rc != 0) {
        return std::unexpected(Error(gr::format("setThreadAffinity(std::vector<bool, {}> = {{{}}}, {}) - pthread_setaffinity_np return code: {}", threadMap.size(), gr::join(threadMap, ", "), detail::getThreadName(handle), rc)));
    }
    return {};
}
#else
[[nodiscard]] inline std::expected<void, Error> setThreadAffinity(const T& /*threadMap*/, thread_type auto&...) {
    return std::unexpected(Error("thread affinity is not supported on this platform"));
}
#endif

#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<std::vector<bool>, Error> getProcessAffinity(const int pid = detail::getPid()) { // gr:ignore public API
    if (pid <= 0) {
        return std::unexpected(Error(gr::format("getProcessAffinity({}) -- invalid pid", pid)));
    }
    cpu_set_t cpuSet;
    if (int rc = sched_getaffinity(pid, sizeof(cpu_set_t), &cpuSet); rc != 0) {
        return std::unexpected(Error(gr::format("getProcessAffinity({}) - sched_getaffinity error {}: {}", pid, errno, std::system_category().message(errno))));
    }
    return detail::getAffinityMask(cpuSet);
}
#else
[[nodiscard]] inline std::expected<std::vector<bool>, Error> getProcessAffinity(const int /*pid*/ = -1) {
    return std::vector<bool>(std::thread::hardware_concurrency()); // cannot set affinity for non-posix threads
}
#endif

/// the CPUs the calling thread, and so each thread it starts, may run on (its affinity mask, as `taskset` or a cgroup cpuset narrows it);
/// `hardware_concurrency()` where no mask is known
[[nodiscard]] inline std::size_t available_cpu_count() {
#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
    if (cpu_set_t allowed; sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        return static_cast<std::size_t>(CPU_COUNT(&allowed));
    }
#endif
    return std::max(1UZ, static_cast<std::size_t>(std::thread::hardware_concurrency()));
}

#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
template<class T>
requires requires(T value) { std::get<0>(value); }
[[nodiscard]] inline std::expected<void, Error> setProcessAffinity(const T& threadMap, const int pid = detail::getPid()) { // gr:ignore public API
    if (pid <= 0) {
        return std::unexpected(Error(gr::format("setProcessAffinity(std::vector<bool, {}> = {{{}}}, {}) -- invalid pid", threadMap.size(), gr::join(threadMap, ", "), pid)));
    }
    cpu_set_t cpuSet = detail::getAffinityMask(threadMap);
    if (int rc = sched_setaffinity(pid, sizeof(cpu_set_t), &cpuSet); rc != 0) {
        return std::unexpected(Error(gr::format("setProcessAffinity(std::vector<bool, {}> = {{{}}}, {}) - sched_setaffinity error {}: {}", threadMap.size(), gr::join(threadMap, ", "), pid, errno, std::system_category().message(errno))));
    }
    return {};
}
#else
template<class T>
requires requires(T value) { std::get<0>(value); }
[[nodiscard]] inline std::expected<void, Error> setProcessAffinity(const T& /*threadMap*/, const int /*pid*/ = -1) {
    return std::unexpected(Error("process affinity is not supported on this platform"));
}
#endif
enum Policy : int { UNKNOWN = -1, OTHER = 0, FIFO = 1, ROUND_ROBIN = 2 }; // gr:ignore public API
} // namespace gr::thread_pool::thread

template<>
struct std::formatter<gr::thread_pool::thread::Policy> {
    using Policy = gr::thread_pool::thread::Policy;

    template<typename ParseContext>
    constexpr auto parse(ParseContext& ctx) {
        return ctx.begin();
    }

    template<typename FormatContext>
    auto format(Policy policy, FormatContext& ctx) const {
        std::string policy_name;
        switch (policy) {
        case Policy::UNKNOWN: policy_name = "UNKNOWN"; break;
        case Policy::OTHER: policy_name = "OTHER"; break;
        case Policy::FIFO: policy_name = "FIFO"; break;
        case Policy::ROUND_ROBIN: policy_name = "ROUND_ROBIN"; break;
        default: policy_name = "INVALID_POLICY"; break;
        }
        return std::format_to(ctx.out(), "{}", policy_name);
    }
};

namespace gr::thread_pool::thread {

struct SchedulingParameter {
    Policy policy; // e.g. SCHED_OTHER, SCHED_RR, FSCHED_FIFO
    int    priority;
};

namespace detail {
inline Policy getEnumPolicy(const int policy) {
    switch (policy) {
#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
    case SCHED_FIFO: return Policy::FIFO;
    case SCHED_RR: return Policy::ROUND_ROBIN;
    case SCHED_OTHER: return Policy::OTHER;
#endif
    default: return Policy::UNKNOWN;
    }
}
} // namespace detail

#if defined(_POSIX_VERSION) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<SchedulingParameter, Error> getProcessSchedulingParameter(const int pid = detail::getPid()) { // gr:ignore public API
    if (pid <= 0) {
        return std::unexpected(Error(gr::format("getProcessSchedulingParameter({}) -- invalid pid", pid)));
    }
    struct sched_param param;
    const int          policy = sched_getscheduler(pid);
    if (int rc = sched_getparam(pid, &param); rc != 0) {
        return std::unexpected(Error(gr::format("getProcessSchedulingParameter({}) - sched_getparam return code: {}", pid, rc)));
    }
    return SchedulingParameter{.policy = detail::getEnumPolicy(policy), .priority = param.sched_priority};
}
#else
[[nodiscard]] inline std::expected<SchedulingParameter, Error> getProcessSchedulingParameter(const int /*pid*/ = -1) { return SchedulingParameter{}; }
#endif

#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<void, Error> setProcessSchedulingParameter(Policy scheduler, int priority, const int pid = detail::getPid()) { // gr:ignore public API
    if (pid <= 0) {
        return std::unexpected(Error(gr::format("setProcessSchedulingParameter({}, {}, {}) -- invalid pid", scheduler, priority, pid)));
    }
    const int minPriority = sched_get_priority_min(scheduler);
    const int maxPriority = sched_get_priority_max(scheduler);
    if (priority < minPriority || priority > maxPriority) {
        return std::unexpected(Error(gr::format("setProcessSchedulingParameter({}, {}, {}) -- requested priority out-of-range [{}, {}]", scheduler, priority, pid, minPriority, maxPriority)));
    }

    struct sched_param param {
        .sched_priority = priority
    };

    if (int rc = sched_setscheduler(pid, scheduler, &param); rc != 0) {
        return std::unexpected(Error(gr::format("setProcessSchedulingParameter({}, {}, {}) - sched_setscheduler return code: {}", scheduler, priority, pid, rc)));
    }
    return {};
}
#else
[[nodiscard]] inline std::expected<void, Error> setProcessSchedulingParameter(Policy /*scheduler*/, int /*priority*/, const int /*pid*/ = -1) { return {}; }
#endif

#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<SchedulingParameter, Error> getThreadSchedulingParameter(thread_type auto&... thread) { // gr:ignore public API
    const pthread_t handle = detail::getPosixHandler(thread...);
    if (handle == 0U) {
        return std::unexpected(Error("getThreadSchedulingParameter(thread_type) -- the thread is not running"));
    }
    struct sched_param param;
    int                policy;
    if (int rc = pthread_getschedparam(handle, &policy, &param); rc != 0) {
        return std::unexpected(Error(gr::format("getThreadSchedulingParameter({}) - pthread_getschedparam return code: {}", detail::getThreadName(handle), rc)));
    }
    return SchedulingParameter{.policy = detail::getEnumPolicy(policy), .priority = param.sched_priority};
}
#else
[[nodiscard]] inline std::expected<SchedulingParameter, Error> getThreadSchedulingParameter(thread_type auto&... /*thread*/) { return SchedulingParameter{}; }
#endif

#if defined(_POSIX_THREADS) && not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
[[nodiscard]] inline std::expected<void, Error> setThreadSchedulingParameter(Policy scheduler, int priority, thread_type auto&... thread) { // gr:ignore public API
    const pthread_t handle = detail::getPosixHandler(thread...);
    if (handle == 0U) {
        return std::unexpected(Error(gr::format("setThreadSchedulingParameter({}, {}, thread_type) -- the thread is not running", scheduler, priority)));
    }
    const int minPriority = sched_get_priority_min(scheduler);
    const int maxPriority = sched_get_priority_max(scheduler);
    if (priority < minPriority || priority > maxPriority) {
        return std::unexpected(Error(gr::format("setThreadSchedulingParameter({}, {}, {}) -- requested priority out-of-range [{}, {}]", scheduler, priority, detail::getThreadName(handle), minPriority, maxPriority)));
    }

    struct sched_param param {
        .sched_priority = priority
    };

    if (int rc = pthread_setschedparam(handle, scheduler, &param); rc != 0) {
        return std::unexpected(Error(gr::format("setThreadSchedulingParameter({}, {}, {}) - pthread_setschedparam return code: {}", scheduler, priority, detail::getThreadName(handle), rc)));
    }
    return {};
}
#else
[[nodiscard]] inline std::expected<void, Error> setThreadSchedulingParameter(Policy /*scheduler*/, int /*priority*/, thread_type auto&... /*thread*/) { return {}; }
#endif

inline constexpr std::size_t kThreadLimitFallback = 50'000UZ;

/// retrieve getThreadLimit()
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
namespace detail {
inline std::size_t getUserProcessLimit() {
    struct rlimit rl;
    if (getrlimit(RLIMIT_NPROC, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        return rl.rlim_cur;
    }
    return kThreadLimitFallback;
}

inline std::size_t getKernelThreadLimit() {
    std::FILE* const file = std::fopen("/proc/sys/kernel/threads-max", "r");
    if (file == nullptr) {
        return kThreadLimitFallback;
    }
    const gr::on_scope_exit closeFile{[file] { std::fclose(file); }};
    std::size_t             val = 0UZ;
    return std::fscanf(file, "%zu", &val) == 1 ? val : kThreadLimitFallback;
}
} // namespace detail
#endif

inline std::size_t getThreadLimit() {
    static const std::size_t limit = []() -> std::size_t {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
        // native Linux: use kernel/user process limits
        return std::min({detail::getUserProcessLimit(), detail::getKernelThreadLimit(), kThreadLimitFallback});
#elif defined(__EMSCRIPTEN__)
#ifdef GR_MAX_WASM_THREAD_COUNT
        // WASM: use compile-time override if defined
        return GR_MAX_WASM_THREAD_COUNT;
#else
        // WASM: query browser thread count dynamically
        return static_cast<std::size_t>(EM_ASM_INT({ return navigator.hardwareConcurrency || 2; }));
#endif
#elif defined(_WIN32) || defined(__APPLE__)
        return kThreadLimitFallback;
#else
#ifdef GR_MAX_WASM_THREAD_COUNT
        // Embedded/non-POSIX: use compile-time override
        return GR_MAX_WASM_THREAD_COUNT;
#else
        // Embedded/non-POSIX: fallback to 0 (unknown concurrency)
        return 0UZ;
#endif
#endif
    }();
    return limit;
}

} // namespace gr::thread_pool::thread

#endif // THREADAFFINITY_HPP
