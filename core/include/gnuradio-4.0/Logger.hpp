#ifndef GNURADIO_LOGGER_HPP
#define GNURADIO_LOGGER_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <format>
#include <source_location>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

namespace gr {

namespace log {

enum class Level : std::uint8_t { fatal, failure, error, warning, info, debug, trace };

/// file and line of a call; no function name, which no record stores
struct CallSite {
    const char*   file{""};
    std::uint32_t line{};

    // the line comes first, so a string passed where a call site is expected does not compile
    constexpr CallSite(int callerLine = __builtin_LINE(), const char* callerFile = __builtin_FILE()) noexcept : file(callerFile), line(static_cast<std::uint32_t>(callerLine)) {}
    constexpr CallSite(const std::source_location& location) noexcept : file(location.file_name()), line(location.line()) {}
};

inline constexpr std::size_t kLogTextCapacity     = 512UZ;
inline constexpr std::size_t kLogLocationCapacity = 96UZ;

struct LogRecord {
    Level         level{};
    std::uint16_t textLength{};
    std::uint16_t locationLength{};
    std::uint32_t line{};
    std::uint32_t column{};
    std::uint64_t timestampNanos{};
    std::uint64_t droppedBefore{};
    bool          textTruncated{};
    bool          locationTruncated{};
    char          location[kLogLocationCapacity]{};
    char          text[kLogTextCapacity]{};
};

/// Fills one of LogRecord's fixed arrays, reporting whether the text had to be cut. Lives here because the arrays
/// and their capacities are LogRecord's own: a producer that had to reach in and populate them itself would be
/// coupled to a layout it does not own.
template<std::size_t N>
[[nodiscard]] inline bool storeBounded(char (&destination)[N], std::uint16_t& length, std::string_view text) noexcept {
    const std::size_t n = std::min(text.size(), N - 1UZ);
    std::copy_n(text.data(), n, destination);
    destination[n] = '\0';
    length         = static_cast<std::uint16_t>(n);
    return text.size() > n;
}

static_assert(std::is_trivially_copyable_v<LogRecord>);

using RecordConsumer = void (*)(const LogRecord&, void*) noexcept;

class Backend {
public:
    virtual ~Backend() = default;

    virtual bool        publish(const LogRecord& record) noexcept = 0;
    virtual std::size_t drain(RecordConsumer consumer, void* user) noexcept;
    virtual std::size_t flush() noexcept;
};

/**
 * @brief Bounded, non-blocking, best-effort store of the most recent `capacity` log records, passing each record on to `next` too.
 *
 * `publish()` never blocks and never allocates: when the backend is busy (a concurrent
 * `publish`/`snapshot`/`drain`/`clear` holds it) it returns `false` and counts the loss.
 * `droppedBefore` on a retained record is a lower bound of records known to have been lost
 * before it, covering both capacity overwrites and contention drops. `clear()` is likewise
 * best-effort and no-ops when busy.
 */
template<std::size_t capacity>
class BasicHistoryLoggerBackend final : public Backend {
public:
    static constexpr std::size_t kCapacity = capacity;

    explicit BasicHistoryLoggerBackend(Backend* next = nullptr) noexcept;

    bool                      publish(const LogRecord& record) noexcept override;
    [[nodiscard]] std::size_t snapshot(RecordConsumer consumer, void* user = nullptr) noexcept;
    /// up to `maxRecords` of the records published after the first `count`, oldest first, skipping those no longer held (after `clear()`, from its first); returns the count to ask after next time
    [[nodiscard]] std::uint64_t recordsAfter(std::uint64_t count, std::size_t maxRecords, RecordConsumer consumer, void* user = nullptr) noexcept;
    [[nodiscard]] std::size_t   drain(RecordConsumer consumer, void* user = nullptr) noexcept override;
    std::size_t                 flush() noexcept override;
    void                        clear() noexcept;
    [[nodiscard]] std::size_t   size() noexcept;
    [[nodiscard]] std::uint64_t published() noexcept;

private:
    struct Read {
        std::uint64_t next;
        std::size_t   n;
    };

    Backend*                         _next;
    std::array<LogRecord, kCapacity> _records{};
    std::uint64_t                    _published{};
    std::uint64_t                    _drained{};
    std::uint64_t                    _droppedContended{};
    bool                             _busy{};

    [[nodiscard]] Read read(std::uint64_t after, std::size_t maxRecords, RecordConsumer consumer, void* user, bool consume) noexcept;
};

extern template class BasicHistoryLoggerBackend<20UZ>;
extern template class BasicHistoryLoggerBackend<256UZ>;

using HistoryLoggerBackend = BasicHistoryLoggerBackend<20UZ>;

namespace detail {

[[nodiscard]] Backend& defaultBackend() noexcept;
Backend*               setBackend(Backend* backend) noexcept;
[[nodiscard]] Backend& activeBackend() noexcept;

// the one process-wide slot, shared by every module that links the core statically; its default is the exporting module's `defaultBackend()`
GNURADIO_EXPORT inline Backend*& activeBackendStorage() noexcept {
    static Backend* backend = &defaultBackend();
    return backend;
}

void                      publish(Level level, std::string_view message, CallSite loc = {}) noexcept;
[[nodiscard]] std::size_t drain(RecordConsumer consumer, void* user = nullptr) noexcept;
[[nodiscard]] std::size_t flush() noexcept;
[[nodiscard]] std::string formatMessage(std::string_view fmt, gr::FormatArgs args) noexcept;
void                      publishFormatted(Level level, std::string_view fmt, gr::FormatArgs args, CallSite loc) noexcept;

} // namespace detail

template<typename... Args>
class FormatString {
    std::format_string<std::type_identity_t<Args>...> _format;
    CallSite                                          _location;

public:
    template<std::size_t N>
    consteval FormatString(const char (&format)[N], CallSite location = {}) : _format(format), _location(location) {}

    [[nodiscard]] constexpr std::string_view text() const noexcept { return _format.get(); }
    [[nodiscard]] constexpr CallSite         location() const noexcept { return _location; }
};

struct RuntimeFormatString {
    std::string_view format;
    CallSite         location;
};

[[nodiscard]] constexpr RuntimeFormatString runtime(std::string_view format, CallSite location = {}) noexcept { return {format, location}; }

[[nodiscard]] inline Backend& defaultBackend() noexcept { return detail::defaultBackend(); }

[[nodiscard]] inline Backend& activeBackend() noexcept { return detail::activeBackend(); }

inline Backend* setBackend(Backend* backend) noexcept { return detail::setBackend(backend); }

/// the latest 256 records since its first use, which puts it in front of the backend active then; one per process, as `activeBackendStorage()`
GNURADIO_EXPORT inline BasicHistoryLoggerBackend<256UZ>& history() noexcept {
    static BasicHistoryLoggerBackend<256UZ>& store = []() -> BasicHistoryLoggerBackend<256UZ>& {
        static BasicHistoryLoggerBackend<256UZ> installed{&activeBackend()};
        std::ignore = setBackend(&installed);
        return installed;
    }();
    return store;
}

[[nodiscard]] inline std::size_t drain(RecordConsumer consumer, void* user = nullptr) noexcept { return detail::drain(consumer, user); }

[[nodiscard]] inline std::size_t flush() noexcept { return detail::flush(); }

} // namespace log

/// thrown by user code (block callbacks, work functions) only; the core reports through `gr::Error`; `what()` is "{message} at {file}:{line}"
struct exception : std::exception {
    std::string                           message;
    log::CallSite                         callSite;
    std::chrono::system_clock::time_point errorTime = std::chrono::system_clock::now();

    mutable std::string _formattedMessage;

    exception(std::string_view msg = "unknown exception", log::CallSite location = {}) noexcept;

    [[nodiscard]] const char* what() const noexcept override;
};

/// message, call site and time of a failure: the error type of `std::expected<T, gr::Error>` and of `gr::log` records;
/// constructible from `gr::exception` or any `std::exception`, so a catch boundary keeps the call site
struct Error {
    std::string                           message;
    log::CallSite                         callSite;
    std::chrono::system_clock::time_point errorTime = std::chrono::system_clock::now();

    Error(std::string_view msg = "unknown error", log::CallSite location = {}, std::chrono::system_clock::time_point time = std::chrono::system_clock::now()) noexcept;

    explicit Error(const std::exception& ex, log::CallSite location = {}) noexcept;

    explicit Error(const gr::exception& ex) noexcept;

    [[nodiscard]] std::string location() const noexcept;
    [[nodiscard]] std::string timeText() const noexcept; // ISO date and time; `EMBEDDED`: nanoseconds since the epoch
};

static_assert(std::is_default_constructible_v<Error>);
static_assert(!std::is_trivially_copyable_v<Error>); // because of std::string

/// "{file}:{line}: {message}", the default form of `std::formatter<gr::Error>`
inline void appendText(std::string& out, const Error& error) { out.append(error.location()).append(": ").append(error.message); }

namespace log {

/// publishes a best-effort `Level::fatal` record and aborts, in every build: a broken invariant is not a failure a caller can handle;
/// a recoverable failure is a `std::expected`, a `gr::log::error`, or for a memory resource `gr::pmr::fail_allocation`
[[noreturn]] inline void fatal(std::string_view msg, CallSite loc = {}) noexcept {
    detail::publish(Level::fatal, msg, loc);
    std::abort();
}
/// an explicit `std::source_location` stays the record's location; without this overload a string literal plus a location would bind to the format overload
[[noreturn]] inline void fatal(std::string_view msg, const std::source_location& loc) noexcept { fatal(msg, CallSite{loc}); }

template<typename... Args>
[[noreturn]] inline void fatal(FormatString<std::type_identity_t<Args>...> fmt, Args&&... args) {
    std::string message = detail::formatMessage(fmt.text(), gr::makeFormatArgs(args...));
    fatal(message, fmt.location());
}

template<typename... Args>
[[noreturn]] inline void fatal(RuntimeFormatString fmt, Args&&... args) {
    std::string message = detail::formatMessage(fmt.format, gr::makeFormatArgs(args...));
    fatal(message, fmt.location);
}

/**
 * @brief non-fatal warning record sink
 */
inline void warning(std::string_view msg, CallSite loc = {}) noexcept { detail::publish(Level::warning, msg, loc); }
inline void warning(std::string_view msg, const std::source_location& loc) noexcept { warning(msg, CallSite{loc}); }

template<typename... Args>
inline void warning(FormatString<std::type_identity_t<Args>...> fmt, Args&&... args) {
    detail::publishFormatted(Level::warning, fmt.text(), gr::makeFormatArgs(args...), fmt.location());
}

template<typename... Args>
inline void warning(RuntimeFormatString fmt, Args&&... args) {
    detail::publishFormatted(Level::warning, fmt.format, gr::makeFormatArgs(args...), fmt.location);
}

/**
 * @brief recoverable-error record sink
 */
inline void error(std::string_view msg, CallSite loc = {}) noexcept { detail::publish(Level::error, msg, loc); }
inline void error(std::string_view msg, const std::source_location& loc) noexcept { error(msg, CallSite{loc}); }

template<typename... Args>
inline void error(FormatString<std::type_identity_t<Args>...> fmt, Args&&... args) {
    detail::publishFormatted(Level::error, fmt.text(), gr::makeFormatArgs(args...), fmt.location());
}

template<typename... Args>
inline void error(RuntimeFormatString fmt, Args&&... args) {
    detail::publishFormatted(Level::error, fmt.format, gr::makeFormatArgs(args...), fmt.location);
}

inline void failure(std::string_view msg, CallSite loc = {}) noexcept { detail::publish(Level::failure, msg, loc); }
inline void failure(std::string_view msg, const std::source_location& loc) noexcept { failure(msg, CallSite{loc}); }

template<typename... Args>
inline void failure(FormatString<std::type_identity_t<Args>...> fmt, Args&&... args) {
    detail::publishFormatted(Level::failure, fmt.text(), gr::makeFormatArgs(args...), fmt.location());
}

template<typename... Args>
inline void failure(RuntimeFormatString fmt, Args&&... args) {
    detail::publishFormatted(Level::failure, fmt.format, gr::makeFormatArgs(args...), fmt.location);
}

inline void info(std::string_view msg, CallSite loc = {}) noexcept {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publish(Level::info, msg, loc);
    }
}
inline void info(std::string_view msg, const std::source_location& loc) noexcept { info(msg, CallSite{loc}); }

template<typename... Args>
inline void info(FormatString<std::type_identity_t<Args>...> fmt, Args&&... args) {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publishFormatted(Level::info, fmt.text(), gr::makeFormatArgs(args...), fmt.location());
    }
}

template<typename... Args>
inline void info(RuntimeFormatString fmt, Args&&... args) {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publishFormatted(Level::info, fmt.format, gr::makeFormatArgs(args...), fmt.location);
    }
}

inline void debug(std::string_view msg, CallSite loc = {}) noexcept {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publish(Level::debug, msg, loc);
    }
}
inline void debug(std::string_view msg, const std::source_location& loc) noexcept { debug(msg, CallSite{loc}); }

template<typename... Args>
inline void debug(FormatString<std::type_identity_t<Args>...> fmt, Args&&... args) {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publishFormatted(Level::debug, fmt.text(), gr::makeFormatArgs(args...), fmt.location());
    }
}

template<typename... Args>
inline void debug(RuntimeFormatString fmt, Args&&... args) {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publishFormatted(Level::debug, fmt.format, gr::makeFormatArgs(args...), fmt.location);
    }
}

inline void trace(std::string_view msg, CallSite loc = {}) noexcept {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publish(Level::trace, msg, loc);
    }
}
inline void trace(std::string_view msg, const std::source_location& loc) noexcept { trace(msg, CallSite{loc}); }

template<typename... Args>
inline void trace(FormatString<std::type_identity_t<Args>...> fmt, Args&&... args) {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publishFormatted(Level::trace, fmt.text(), gr::makeFormatArgs(args...), fmt.location());
    }
}

template<typename... Args>
inline void trace(RuntimeFormatString fmt, Args&&... args) {
    if constexpr (gr::meta::kDebugBuild) {
        detail::publishFormatted(Level::trace, fmt.format, gr::makeFormatArgs(args...), fmt.location);
    }
}

} // namespace log

} // namespace gr

#endif // GNURADIO_LOGGER_HPP
