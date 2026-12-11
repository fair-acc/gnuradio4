#ifndef GNURADIO_PROFILER_HPP
#define GNURADIO_PROFILER_HPP

#include "CircularBuffer.hpp"

#include <chrono>
#include <cstdio>
#include <format>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>

#include <unistd.h>

#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/thread/thread_affinity.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

namespace gr::profiling {

using arg_value = std::pair<std::string, std::variant<std::string, int, double>>;

namespace detail {
using clock      = std::chrono::high_resolution_clock;
using time_point = clock::time_point;

enum class EventType {
    DurationBegin = 'B', // Duration Event (begin).
    DurationEnd   = 'E', // Duration Event (end).
    Complete      = 'X', // Complete Event.
    Instant       = 'I', // Instant Event.
    Counter       = 'C', // Counter Event.
    AsyncStart    = 'b', // Async Event (start).
    AsyncStep     = 'n', // Async Event (step).
    AsyncEnd      = 'e', // Async Event (end).
    FlowStart     = 's', // Flow Event (start).
    FlowStep      = 't', // Flow Event (step).
    FlowEnd       = 'f'  // Flow Event (end).
};

inline std::string format_args(const std::vector<arg_value>& args) {
    if (args.empty()) {
        return "{}";
    }
    std::string r = "{";
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i > 0) {
            r += ",";
        }
        if (std::holds_alternative<std::string>(args[i].second)) {
            r += std::format("\"{}\":\"{}\"", args[i].first, std::get<std::string>(args[i].second));
        } else if (std::holds_alternative<double>(args[i].second)) {
            r += std::format("\"{}\":{}", args[i].first, std::get<double>(args[i].second));
        } else {
            r += std::format("\"{}\":{}", args[i].first, std::get<int>(args[i].second));
        }
    }
    r += "}";
    return r;
}

struct alignas(256) TraceEvent { // fills up to power of 2 size, see static_assert below. unaligned size is 152
    std::thread::id           thread_id;
    std::string               name;   // Event name.
    EventType                 type;   // Event type.
    std::chrono::microseconds ts;     // Timestamp
    std::chrono::microseconds dur;    // Duration of the event, for 'X' type.
    int                       id = 0; // ID for matching async or flow events.
    std::string               cat;    // Event categories.
    std::vector<arg_value>    args;   // Event arguments.

    // Function to format a TraceEvent into JSON format.
    std::string toJSON(int pid, int tid) const {
        using enum EventType;
        switch (type) {
        case DurationBegin:
        case DurationEnd:
        case Counter:
        case Instant: return std::format(R"({{"name": "{}", "ph": "{}", "ts": {}, "pid": {}, "tid": {}, "cat": "{}", "args": {}}})", name, static_cast<char>(type), ts.count(), pid, tid, cat, format_args(args));
        case Complete: return std::format(R"({{"name": "{}", "ph": "X", "ts": {}, "pid": {}, "tid": {}, "dur": {}, "cat": "{}", "args": {}}})", name, ts.count(), pid, tid, dur.count(), cat, format_args(args));
        case AsyncStart:
        case AsyncStep:
        case AsyncEnd: return std::format(R"({{"name": "{}", "ph": "{}", "ts": {}, "pid": {}, "tid": {}, "id": "{}", "cat": "{}", "args": {}}})", name, static_cast<char>(type), ts.count(), pid, tid, id, cat, format_args(args));
        default: // TODO
            return std::format(R"({{"name": "{}", "ph": "{}", "ts": {}, "pid": {}, "tid": {}, "cat": "{}", "args": {}}})", name, static_cast<char>(type), ts.count(), pid, tid, cat, format_args(args));
        }

        return {};
    }
};

// size of TraceEvent must be power of 2, otherwise circular_buffer doesn't work correctly
static_assert(std::has_single_bit(sizeof(TraceEvent)));

} // namespace detail

template<typename T>
concept SimpleEvent = requires(T e) {
    { e.finish() } -> std::same_as<void>;
};

template<typename T>
concept StepEvent = requires(T e) {
    { e.finish() } -> std::same_as<void>;
    { e.step() } -> std::same_as<void>;
};

template<typename T>
concept ProfilerHandlerLike = requires(T h, std::string_view name, std::string_view categories, std::initializer_list<arg_value> args) {
    { h->startCompleteEvent(name, categories, args) } -> SimpleEvent;
    { h->startAsyncEvent(name, categories, args) } -> StepEvent;
    { h->instantEvent(name, categories, args) } -> std::same_as<void>;
    { h->counterEvent(name, categories, args) } -> std::same_as<void>;
};

template<typename T>
concept ProfilerLike = requires(T p) {
    { p.reset() } -> std::same_as<void>;
    { p.forThisThread() } -> ProfilerHandlerLike;
};

enum class OutputMode { StdOut, File };

struct Options {
    std::string               output_file{};
    OutputMode                output_mode = OutputMode::File;
    std::chrono::milliseconds update_period{100};
    std::size_t               buffer_size{524288};

    auto operator<=>(const Options&) const = default;
};

namespace null {
struct StepEvent {
    constexpr void step() const noexcept {}
    constexpr void finish() const noexcept {}
};

struct SimpleEvent {
    constexpr void finish() const noexcept {}
};

class Handler {
public:
    constexpr void                      instantEvent(std::string_view /*name*/, std::string_view /*categories*/ = {}, std::initializer_list<arg_value> /*args*/ = {}) const noexcept {}
    constexpr void                      counterEvent(std::string_view /*name*/, std::string_view /*categories*/ = {}, std::initializer_list<arg_value> /*args*/ = {}) const noexcept {}
    [[nodiscard]] constexpr SimpleEvent startCompleteEvent(std::string_view /*name*/, std::string_view /*categories*/ = {}, std::initializer_list<arg_value> /*args*/ = {}) const noexcept { return {}; }
    [[nodiscard]] constexpr StepEvent   startAsyncEvent(std::string_view /*name*/, std::string_view /*categories*/ = {}, std::initializer_list<arg_value> /*args*/ = {}) const noexcept { return {}; }
};

class Profiler {
    Handler _handler;

public:
    constexpr explicit Profiler(const Options& = {}) {}
    constexpr void     reset() const {}
    constexpr Handler* forThisThread() { return &_handler; }
};

} // namespace null

template<typename Handler>
struct CompleteEvent {
    Handler&               _handler;
    std::string            _name;
    std::string            _categories;
    std::vector<arg_value> _args;
    bool                   _finished = false;
    detail::time_point     _start    = detail::clock::now();

    explicit CompleteEvent(Handler& handler, std::string_view name, std::string_view categories, std::initializer_list<arg_value> args) : _handler{handler}, _name{name}, _categories{categories}, _args{args} {}

    ~CompleteEvent() { finish(); }

    CompleteEvent(const CompleteEvent&)                = delete;
    CompleteEvent& operator=(const CompleteEvent&)     = delete;
    CompleteEvent(CompleteEvent&&) noexcept            = default;
    CompleteEvent& operator=(CompleteEvent&&) noexcept = default;

    void finish() noexcept {
        if (_finished) {
            return;
        }
        const auto elapsed = detail::clock::now() - _start;
        auto       r       = _handler.reserveEvent();
        while (r.size() == 0) {
            std::this_thread::yield();
            r = _handler.reserveEvent();
        }
        r[0].name = _name;
        r[0].type = detail::EventType::Complete;
        r[0].ts   = std::chrono::duration_cast<std::chrono::microseconds>(_start - _handler.Profiler().start());
        r[0].dur  = std::chrono::duration_cast<std::chrono::microseconds>(elapsed);
        r[0].cat  = _categories;
        r[0].args = _args;
        r.publish(1);
        _finished = true;
    }
};

template<typename Handler>
class AsyncEvent {
    Handler&    _handler;
    bool        _finished = false;
    int         _id;
    std::string _name;

public:
    explicit AsyncEvent(Handler& handler, std::string_view name, int id, std::string_view categories = {}, std::initializer_list<arg_value> args = {}) : _handler(handler), _id{id}, _name{name} { postEvent(detail::EventType::AsyncStart, categories, args); }

    ~AsyncEvent() { finish(); }

    AsyncEvent(const AsyncEvent&)                = delete;
    AsyncEvent& operator=(const AsyncEvent&)     = delete;
    AsyncEvent(AsyncEvent&&) noexcept            = default;
    AsyncEvent& operator=(AsyncEvent&&) noexcept = default;

    void step() noexcept { postEvent(detail::EventType::AsyncStep); }

    void finish() noexcept {
        if (_finished) {
            return;
        }
        postEvent(detail::EventType::AsyncEnd);
        _finished = true;
    }

private:
    void postEvent(detail::EventType type, std::string_view categories = {}, std::initializer_list<arg_value> args = {}) noexcept {
        auto r = _handler.reserveEvent();
        while (r.size() == 0) {
            std::this_thread::yield();
            r = _handler.reserveEvent();
        }
        r[0].name = _name;
        r[0].type = type;
        r[0].id   = _id;
        r[0].cat  = categories;
        r[0].args = args;
        r.publish(1);
    }
};

template<typename TProfiler, typename TWriterType>
class Handler {
    using this_t = Handler<TProfiler, TWriterType>;
    TProfiler&  _profiler;
    TWriterType _writer;
    int         _nextId = 1;

public:
    explicit Handler(TProfiler& profiler, TWriterType&& writer) : _profiler(profiler), _writer{std::move(writer)} {}

    Handler(const this_t&)               = delete;
    this_t& operator=(const this_t&)     = delete;
    Handler(this_t&&) noexcept           = delete;
    this_t& operator=(this_t&&) noexcept = delete;

    const TProfiler& Profiler() const { return _profiler; }

    auto reserveEvent() noexcept {
        const auto elapsed = detail::clock::now() - _profiler.start();
        auto       r       = _writer.reserve(1);
        if (r.size() > 0) {
            r[0].thread_id = std::this_thread::get_id();
            r[0].ts        = std::chrono::duration_cast<std::chrono::microseconds>(elapsed);
        }
        return r;
    }

    void instantEvent(std::string_view name, std::string_view categories = {}, std::initializer_list<arg_value> args = {}) noexcept {
        auto r = reserveEvent();
        while (r.size() == 0) {
            std::this_thread::yield();
            r = reserveEvent();
        }
        r[0].name = name;
        r[0].type = detail::EventType::Instant;
        r[0].cat  = categories;
        r[0].args = args;
        r.publish(1);
    }

    void counterEvent(std::string_view name, std::string_view categories, std::initializer_list<arg_value> args = {}) noexcept {
        auto r = reserveEvent();
        while (r.size() == 0) {
            std::this_thread::yield();
            r = reserveEvent();
        }
        r[0].name = name;
        r[0].type = detail::EventType::Counter;
        r[0].cat  = std::string{categories};
        r[0].args = args;
        r.publish(1);
    }

    [[nodiscard]] CompleteEvent<this_t> startCompleteEvent(std::string_view name, std::string_view categories = {}, std::initializer_list<arg_value> args = {}) noexcept { return CompleteEvent<this_t>{*this, name, categories, args}; }

    [[nodiscard]] AsyncEvent<this_t> startAsyncEvent(std::string_view name, std::string_view categories = {}, std::initializer_list<arg_value> args = {}) noexcept {
        const auto id = _nextId;
        ++_nextId;
        return AsyncEvent<this_t>{*this, name, id, categories, args};
    }
};

class Profiler {
    using BufferType = gr::CircularBuffer<detail::TraceEvent, std::dynamic_extent, ProducerType::Multi>;
    BufferType _buffer;
    using WriterType  = decltype(_buffer.new_writer());
    using HandlerType = Handler<Profiler, WriterType>;
    std::mutex                             _handlers_lock;
    std::map<std::thread::id, HandlerType> _handlers;
    bool                                   _finished      = false;
    bool                                   _consumer_done = false;
    decltype(_buffer.new_reader())         _reader        = _buffer.new_reader();
    detail::time_point                     _start         = detail::clock::now();

public:
    explicit Profiler(const Options& options = {}) : _buffer(options.buffer_size) {
        auto io_pool = thread_pool::Manager::defaultIoPool();
        io_pool->execute([options, &reader = _reader, &finished = _finished, &consumer_done = _consumer_done]() {
            gr::thread_pool::thread::setThreadName(gr::meta::shorten_type_name(gr::meta::type_name<Profiler>()));
            auto       fileName = options.output_file;
            std::FILE* outFile  = nullptr;
            if (options.output_mode == OutputMode::File) {
                if (fileName.empty()) {
                    static int counter = 0;
                    fileName           = std::format("profile.{}.{}.trace", getpid(), gr::atomic_ref(counter).fetch_add(1));
                }
                outFile = std::fopen(fileName.c_str(), "wb");
            }
            const gr::on_scope_exit closeOutFile{[outFile] {
                if (outFile != nullptr) {
                    std::fclose(outFile);
                }
            }};

            std::FILE* const outStream = options.output_mode == OutputMode::File ? outFile : stdout;
            if (outStream == nullptr) {
                gr::log::warning("Profiler: cannot open '{}', the trace is discarded", fileName);
            }
            const auto write = [outStream]<typename... Args>(std::format_string<Args...> format, Args&&... args) {
                if (outStream != nullptr) {
                    gr::print(outStream, format, std::forward<Args>(args)...);
                }
            };
            const int pid = getpid();

            // assign numerical values to threads as we see them
            std::unordered_map<std::thread::id, int> mapped_threads;
            bool                                     seen_finished = false;

            write("[\n");
            bool is_first = true;
            while (!seen_finished) {
                const auto iteration_start = detail::clock::now();
                seen_finished              = gr::atomic_ref(finished).load_acquire();

                while (reader.available() > 0) {
                    ReaderSpanLike auto event = reader.get(1);
                    auto                it    = mapped_threads.find(event[0].thread_id);
                    if (it == mapped_threads.end()) {
                        it = mapped_threads.emplace(event[0].thread_id, static_cast<int>(mapped_threads.size())).first;
                    }
                    if (!is_first) {
                        write(",\n{}", event[0].toJSON(pid, it->second));
                    } else {
                        write("{}", event[0].toJSON(pid, it->second));
                    }
                    is_first    = false;
                    std::ignore = event.consume(1);
                }

                if (!seen_finished) {
                    const auto elapsed   = detail::clock::now() - iteration_start;
                    const auto sleep_for = options.update_period - std::chrono::duration_cast<std::chrono::milliseconds>(elapsed);
                    if (sleep_for > std::chrono::milliseconds::zero()) {
                        std::this_thread::sleep_for(sleep_for);
                    }
                }
            }
            write("\n]\n");
            gr::atomic_ref(consumer_done).store_release(true);
            gr::atomic_ref(consumer_done).notify_all();
        });

        reset();
    }

    ~Profiler() {
        gr::atomic_ref(_finished).store_release(true);
        gr::atomic_ref(_consumer_done).wait(false);
    }

    Profiler(const Profiler&)            = delete;
    Profiler& operator=(const Profiler&) = delete;
    Profiler(Profiler&&)                 = delete;
    Profiler& operator=(Profiler&&)      = delete;

    detail::time_point start() const { return _start; }

    void reset() noexcept { _start = detail::clock::now(); }

    Handler<Profiler, WriterType>* forThisThread() {
        const auto            this_id = std::this_thread::get_id();
        const std::lock_guard lock{_handlers_lock};
        auto                  it = _handlers.find(this_id);
        if (it == _handlers.end()) {
            it = _handlers.try_emplace(this_id, *this, _buffer.new_writer()).first;
        }

        return &it->second;
    }
};

} // namespace gr::profiling

#endif // include guard GNURADIO_PROFILER_HPP
