#ifndef FILEIO_HPP
#define FILEIO_HPP

#include <gnuradio-4.0/CircularBuffer.hpp>
#include <gnuradio-4.0/Compression.hpp>
#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIoEmscriptenHelper.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIoHelpers.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if !defined(__EMSCRIPTEN__) && GR_HTTP_ENABLED
#include <cpr/cpr.h>
#endif
#if __EMSCRIPTEN__
#include <emscripten.h>
#include <emscripten/emscripten.h>
#include <emscripten/fetch.h>
#include <emscripten/html5.h>
#include <emscripten/threading.h>
#endif

/*  File I/O helpers for gnuradio.
 *
 *  It implements a unified Reader/Writer abstractions for:
 *    - Local files via file:/ URIs (native + MEMFS under Emscripten)
 *    - HTTP(S) GET / long-polling via http:// and https://
 *    - In-memory sources (readAsync(span<const uint8_t>))
 *    - dialog:/ URIs (open file dialog -> memory or local file)
 *    - download:/ URIs (WASM "download to disk")
 *
 *  Reader:
 *    - ReaderConfig controls chunkBytes, offset, httpTimeoutNanos, longPolling and (native HTTP) optional retry.
 *    - readAsync(uri, config) returns a Reader backed by a CircularBuffer.
 *    - poll(cb, maxSize, doWait) delivers chunks or errors via PollResult, where cb is called with either data or an error, and a final message.
 *      maxSize should typically be set to number of free bytes in the caller’s output buffer. This guarantees that all data reported by a single poll()
 *      call can be written directly without intermediate storage. The default is std::numeric_limits<std::size_t>::max(), meaning "no explicit limit".
 *      If a queued chunk exceeds maxSize, PollResult::requiredOutputSize is set and the queued message is left unconsumed so the caller can retry later with
 *      a larger output buffer. The caller should handle this condition explicitly; otherwise user code may end up in an infinite loop.
 *    - get() is a convenience: it blocks on a worker thread and concatenates all data into a single std::vector<uint8_t>.
 *    - cancel() requests a soft cancel; for Emscripten this is best-effort (we cannot synchronously abort emscripten_fetch on another thread).
 *
 *    Example (local file):
 *      using namespace gr::algorithm::fileio;
 *      auto rExp = readAsync("file:/tmp/test.bin", {.chunkBytes = 4096});
 *      if (!rExp) throw std::runtime_error(rExp.error().message);
 *       // collect whole file
 *      auto dataExp = rExp->get();
 *      // OR poll individual chunks
 *      rExp->poll([](const Reader::PollResult& res) {
 *          if (res.data) {
 *              // process res.data.value()
 *          } else {
 *              std::println("Error: {}", res.data.error().message);
 *          }
 *      }, maxSize, doWait);
 *
 *  Writer side:
 *    - WriterConfig supports WriteMode::overwrite, WriteMode::append and WriteMode::patch (append and patch are only valid for local files, not HTTP;
 *      patch writes uncompressed bytes at WriterConfig::offset into an existing file and keeps the others).
 *    - writeAsync(uri, bytes, config) runs on a worker pool and returns a Writer with wait() + result().
 *    - write(uri, bytes, config) is a synchronous convenience wrapper.
 *    - For local files, WriteResult always has httpStatus=0 and an empty body.
 *
 *  Native HTTP implementation:
 *    - Enabled when GR_HTTP_ENABLED=1, using CPR::Session.
 *    - Long-polling is handled by repeatedly calling runHttpGetNativeOnce().
 *    - HTTP errors (status >= 400) or CPR errors are reported as gr::Error.
 *    - Optional ReaderConfig::retry / WriterConfig::retry (native only; GET does not retry after payload was published).
 *
 *  CMake controls for native HTTP (CPR + libcurl):
 *    - GR_ENABLE_HTTP=ON: Require libcurl. If libcurl is found, CPR is enabled and GR_HTTP_ENABLED=1; otherwise CMake fails with an error.
 *    - GR_ENABLE_HTTP=OPTIONAL: Enable CPR only if system libcurl is found. If libcurl is missing, GR_HTTP_ENABLED=0 and HTTP(S) operations are treated as "disabled at build time".
 *    - GR_ENABLE_HTTP = OFF: CPR is never fetched; GR_HTTP_ENABLED=0 and all HTTP(S) operations return "disabled at build time".
 *
 *  Emscripten implementation:
 *    - Uses emscripten_fetch + callbacks for GET/POST, with optional longPolling (recursive re-fetch).
 *    - ReaderConfig::emscriptenRunOnMainThread / WriterConfig::emscriptenRunOnMainThread let callers force HTTP requests
 *      onto a worker thread when the main runtime thread may be blocked by the caller. This is mainly a unit-test issue;
 *      normal Emscripten applications should keep the default main-thread path.
 *    - Blocking wait() / write() is explicitly forbidden on the main WASM runtime thread; attempts are detected and return an error/warning.
 *    - download:/ URIs trigger a JS "download" in the browser.
 */

namespace gr::algorithm::fileio {

// Read from file and http GET

namespace detail {
inline constexpr std::string_view kMessageDataKey       = "data";
inline constexpr std::size_t      defaultMinBufferSize  = 1024uz;
inline constexpr std::size_t      defaultCodecChunkSize = 64uz * 1024uz;
} // namespace detail

/// `automatic` inflates a `.gz` source but never deflates on write; ask for `gzip` explicitly to compress
enum class CompressionMode : std::uint8_t { automatic, none, gzip };

#if !defined(__EMSCRIPTEN__) && GR_HTTP_ENABLED
struct RetryPolicy {
    std::uint64_t                                           initialDelayNs       = 0; // sleep between attempts
    std::vector<long>                                       retryableStatusCodes = {408, 429, 500, 502, 503, 504};
    std::function<bool(long httpStatus, cpr::ErrorCode ec)> shouldRetry          = {}; // optional override
    std::uint8_t                                            maxAttempts          = 1;  // 1 = no retry
};
#endif

struct ReaderConfig {
    // Note about chunkBytes: When using Reader::poll(cb, maxSize, doWait) - the caller should ensure that chunkBytes <= maxSize; otherwise an error is returned,
    // and if that error is not handled correctly in cb, user code may end up in an infinite loop.
    std::size_t                        chunkBytes                = std::numeric_limits<std::size_t>::max();
    std::size_t                        chunkAlignmentBytes       = 1uz; // align non-final data messages to this size when possible
    std::optional<std::size_t>         offset                    = std::nullopt;
    CompressionMode                    compression               = CompressionMode::automatic;
    std::size_t                        maxDecompressedBytes      = gr::compression::kDefaultMaxDecompressedSize;
    std::uint64_t                      httpTimeoutNanos          = 30'000'000'000;               // 30 s time-out for http(s)
    std::size_t                        bufferMinSize             = detail::defaultMinBufferSize; // one gr::Message per slot; 0 means "use defaultMinBufferSize"
    bool                               longPolling               = false;
    std::map<std::string, std::string> httpHeaders               = {};
    bool                               tlsVerifyPeer             = true; // for native https
    bool                               emscriptenRunOnMainThread = true; // primarily for unit tests
#if !defined(__EMSCRIPTEN__) && GR_HTTP_ENABLED
    std::optional<RetryPolicy> retry = std::nullopt;
#endif
};

namespace detail {
inline void normalizeReaderConfig(ReaderConfig& config) noexcept {
    if (config.bufferMinSize == 0uz) {
        config.bufferMinSize = defaultMinBufferSize;
    }
    if (config.chunkAlignmentBytes == 0uz) {
        config.chunkAlignmentBytes = 1uz;
    }
    if (config.chunkBytes != std::numeric_limits<std::size_t>::max() && config.chunkBytes < config.chunkAlignmentBytes) {
        config.chunkBytes = config.chunkAlignmentBytes;
    }
}

[[nodiscard]] inline bool hasGzipSuffix(std::string_view uri) {
    const auto end  = uri.find_first_of("?#");
    const auto path = uri.substr(0UZ, end == std::string_view::npos ? uri.size() : end);
    return path.size() >= 3UZ && ciEquals(path.substr(path.size() - 3UZ), ".gz");
}

/// reading auto-detects a `.gz` suffix, because inflating gives the caller the bytes it asked for
[[nodiscard]] inline bool decodeGzipOnRead(std::string_view uri, CompressionMode mode) { return mode == CompressionMode::gzip || (mode == CompressionMode::automatic && hasGzipSuffix(uri)); }

/// writing never compresses unless asked: a `.gz` file name alone must not silently change the bytes written
[[nodiscard]] inline bool encodeGzipOnWrite(CompressionMode mode) noexcept { return mode == CompressionMode::gzip; }

[[nodiscard]] inline std::optional<long> parseHttpStatusLine(std::string_view header) noexcept {
    if (!header.starts_with("HTTP/")) {
        return std::nullopt;
    }
    const auto firstSpace = header.find(' ');
    if (firstSpace == std::string_view::npos) {
        return std::nullopt;
    }
    const auto statusStart = header.find_first_not_of(' ', firstSpace);
    if (statusStart == std::string_view::npos) {
        return std::nullopt;
    }

    auto statusEnd = statusStart;
    while (statusEnd < header.size() && header[statusEnd] >= '0' && header[statusEnd] <= '9') {
        ++statusEnd;
    }
    if (statusEnd - statusStart != 3UZ) {
        return std::nullopt;
    }

    int        status = 0;
    const auto parsed = std::from_chars(header.data() + statusStart, header.data() + statusEnd, status);
    if (parsed.ec != std::errc{} || parsed.ptr != header.data() + statusEnd) {
        return std::nullopt;
    }
    return static_cast<long>(status);
}

[[nodiscard]] inline std::size_t sourceReadChunkBytes(const ReaderConfig& config) noexcept {
    if (config.chunkBytes == std::numeric_limits<std::size_t>::max()) {
        return defaultCodecChunkSize;
    }
    return std::max<std::size_t>(1UZ, config.chunkBytes);
}

[[nodiscard]] inline std::size_t codecChunkBytes(const ReaderConfig& config) noexcept {
    if (config.chunkBytes == std::numeric_limits<std::size_t>::max()) {
        return defaultCodecChunkSize;
    }
    return std::max<std::size_t>({1UZ, config.chunkBytes, config.chunkAlignmentBytes});
}

[[nodiscard]] inline std::string compressionErrorMessage(gr::compression::Error error) { return std::format("gzip codec error {}", static_cast<unsigned>(error)); }
} // namespace detail

struct ReaderState {
    std::string  uri;
    ReaderConfig config;

    gr::CircularBuffer<gr::Message>                    buffer;
    decltype(buffer.new_writer())                      bufferWriter;
    decltype(buffer.new_reader())                      bufferReader;
    std::vector<std::uint8_t>                          pendingBytes;
    std::vector<std::uint8_t>                          codecBuffer;
    std::vector<std::uint8_t>                          codecPending; /// source bytes the decoder rewound past and needs offered again
    std::optional<gr::compression::StreamDecompressor> gzipDecoder;
    std::size_t                                        decodedOffsetRemaining{};
    std::size_t                                        sourceBytesSeen{};

    std::atomic<std::size_t> updateCounter{0};
    std::atomic<bool>        cancelRequested{false};
    std::atomic<bool>        finalPublished{false};

    std::unique_ptr<DialogOpenHandle> dialogHandle; // Present only for dialog:/ readers

    ReaderState(std::string uri_, ReaderConfig config_) //
        : uri(std::move(uri_)), config(std::move(config_)), buffer(config.bufferMinSize), bufferWriter(buffer.new_writer()), bufferReader(buffer.new_reader()) {
        if (detail::decodeGzipOnRead(uri, config.compression)) {
            gzipDecoder.emplace(gr::compression::Format::gzip, config.maxDecompressedBytes);
            decodedOffsetRemaining = config.offset.value_or(0UZ);
        }
    }

#ifndef NDEBUG
    ~ReaderState() {
        if (!finalPublished.load(std::memory_order_acquire)) {
            std::puts("ReaderState destroyed without final message");
        }
    }
#endif
};

struct Reader {

    struct PollResult {
        std::expected<std::span<const std::uint8_t>, gr::Error> data = std::span<const std::uint8_t>{}; // span is valid only during callback
        bool                                                    isFinal{false};
        std::optional<std::size_t>                              requiredOutputSize{}; // in poll (): if a queued chunk exceeds maxSize, PollResult::requiredOutputSize is set
    };

private:
    std::shared_ptr<ReaderState> _state;

public:
    Reader() = default;
    explicit Reader(std::shared_ptr<ReaderState> state) : _state(std::move(state)) {}

    [[nodiscard]] bool cancelRequested() const { return _state && _state->cancelRequested.load(std::memory_order_acquire); }

    // Note for Emscripten: we do a "soft" cancel. emscripten_fetch_close() is not reliably
    // usable from another thread, so cancellation is best-effort and not immediate.
    // A final message (either success or error) will always be published.
    void cancel() {
        if (_state != nullptr) {
            _state->cancelRequested.store(true, std::memory_order_release);
            _state->updateCounter.fetch_add(1, std::memory_order_release);
            _state->updateCounter.notify_all();
        }
    }

    void wait() {
        if (_state == nullptr) {
            return;
        }

#if __EMSCRIPTEN__
        // Do NOT block main WASM thread.
        if (emscripten_is_main_runtime_thread()) {
            std::puts("fileio wait() on main WASM thread is not allowed; returning immediately");
            return;
        }
#endif

        while (true) {
            auto expected = _state->updateCounter.load(std::memory_order_acquire);
            if (_state->bufferReader.available() > 0) {
                return;
            }
            if (_state->cancelRequested.load(std::memory_order_acquire)) {
                return;
            }
            if (_state->finalPublished.load(std::memory_order_acquire)) {
                return;
            }
            _state->updateCounter.wait(expected, std::memory_order_acquire);
        }
    }

    // Note: If a queued chunk exceeds maxSize, PollResult::requiredOutputSize is set and the queued message is
    // left unconsumed so the caller can retry later with a larger output buffer.
    template<typename TCallback>
    requires std::invocable<TCallback, PollResult> && std::same_as<std::invoke_result_t<TCallback, PollResult>, void>
    void poll(TCallback&& callback, std::size_t maxSize = std::numeric_limits<std::size_t>::max(), bool doWait = false) {
        if (doWait) {
            wait();
        }

        if (_state == nullptr || _state->bufferReader.available() == 0) {
            return;
        }

        auto span = _state->bufferReader.get(1);
        if (span.empty()) {
            return;
        }

        auto&      msg = span[0];
        PollResult res;
        res.isFinal = (gr::message::cmd(msg) == gr::message::Command::Final);

        const std::expected<ValueMapView, gr::Error> payload = gr::message::data(msg);
        if (!payload.has_value()) {
            res.data = std::unexpected(payload.error());
            std::invoke(std::forward<TCallback>(callback), std::move(res));
            std::ignore = span.consume(1);
            return;
        }

        if (auto it = payload->find(detail::kMessageDataKey); it != payload->end()) {
            const gr::Value bytesEntry = (*it).second; // ValueMap iter yields ValueView; TensorView<u8> works on ValueView (non-Value element)
            if (auto bytes = bytesEntry.get_if<TensorView<std::uint8_t>>()) {
                if (bytes->size() <= maxSize) {
                    res.data = std::span<const std::uint8_t>(bytes->data(), bytes->size());
                    std::invoke(std::forward<TCallback>(callback), std::move(res));
                    std::ignore = span.consume(1);
                    return;
                } else {
                    res.requiredOutputSize = bytes->size();
                    res.data               = std::unexpected{gr::Error{std::format("message data size ({}) exceeds max requested size ({})", bytes->size(), maxSize)}};
                    std::invoke(std::forward<TCallback>(callback), std::move(res));
                    std::ignore = span.consume(0);
                    return;
                }
            }
        }

        std::invoke(std::forward<TCallback>(callback), std::move(res));
        std::ignore = span.consume(1);
    }

    std::expected<std::vector<std::uint8_t>, gr::Error> get() {
#if __EMSCRIPTEN__
        // wait() cannot block here, so an empty buffer would spin the loop below forever
        if (emscripten_is_main_runtime_thread()) {
            return std::unexpected(gr::Error{"fileio::get() cannot block on the main WASM runtime thread; poll() incrementally or read from a worker"});
        }
#endif
        bool                      finished = false;
        std::vector<std::uint8_t> allData;
        std::optional<gr::Error>  firstError;
        while (!finished) {
            poll(
                [&finished, &allData, &firstError](const auto& res) {
                    finished = res.isFinal;
                    if (res.data.has_value()) {
                        auto data = res.data.value();
                        if (!data.empty()) {
                            allData.insert(allData.end(), data.begin(), data.end());
                        }
                    } else {
                        const auto& err = res.data.error();
                        if (!firstError) {
                            firstError = err;
                        }
                    }
                },
                std::numeric_limits<std::size_t>::max(), true);
        }
        if (firstError) {
            return std::unexpected(*firstError);
        }
        return allData;
    }
};

// `push*` methods take raw pointer to `ReadState` to satisfy Emscripten’s interface and unify the API across implementations.
inline void publishMessage(ReaderState* state, gr::Message&& m) {
    if (state == nullptr) {
        return;
    }

    {
        auto span = state->bufferWriter.template reserve<gr::SpanReleasePolicy::ProcessNone>(1);
        span[0]   = std::move(m);
        span.publish(1);
    }
    state->updateCounter.fetch_add(1, std::memory_order_release);
    state->updateCounter.notify_all();
}

inline void publishDataMessage(ReaderState* state, Tensor<std::uint8_t>&& values) {
    if (state == nullptr || state->cancelRequested.load(std::memory_order_acquire) || values.empty()) {
        return;
    }

    publishMessage(state, gr::message::make(gr::message::Command::Notify, {.endpoint = state->uri}, gr::property_map{{std::pmr::string(detail::kMessageDataKey), std::move(values)}}));
}

inline void publishPendingBytes(ReaderState* state) {
    if (state == nullptr || state->pendingBytes.empty() || state->cancelRequested.load(std::memory_order_acquire)) {
        return;
    }

    publishDataMessage(state, Tensor<std::uint8_t>(state->pendingBytes.begin(), state->pendingBytes.end()));
    state->pendingBytes.clear();
}

inline void pushData(ReaderState* state, std::span<const std::uint8_t> data) {
    if (state == nullptr || data.empty() || state->cancelRequested.load(std::memory_order_acquire)) {
        return;
    }

    const std::size_t align = std::max<std::size_t>(1uz, state->config.chunkAlignmentBytes);
    const std::size_t chunk = state->config.chunkBytes == std::numeric_limits<std::size_t>::max() ? std::numeric_limits<std::size_t>::max() : std::max<std::size_t>(align, state->config.chunkBytes);

    if (!state->pendingBytes.empty()) {
        const std::size_t total = state->pendingBytes.size() + data.size();
        if (total < align) {
            state->pendingBytes.insert(state->pendingBytes.end(), data.begin(), data.end());
            return;
        }

        std::size_t firstChunkSize = chunk == std::numeric_limits<std::size_t>::max() ? total : std::min(chunk, total);
        firstChunkSize             = std::min(firstChunkSize, static_cast<std::size_t>(gr::pmt::kMaxTensorElements)); // same cap as the loop below: the merged first chunk is a Tensor too
        firstChunkSize -= firstChunkSize % align;
        if (firstChunkSize <= state->pendingBytes.size()) {
            state->pendingBytes.insert(state->pendingBytes.end(), data.begin(), data.end()); // an alignment coarser than the cap leaves no room to merge into
            return;
        }

        std::vector<std::uint8_t> merged;
        merged.reserve(firstChunkSize);
        merged.insert(merged.end(), state->pendingBytes.begin(), state->pendingBytes.end());

        const std::size_t takeFromRemaining = firstChunkSize - state->pendingBytes.size();
        merged.insert(merged.end(), data.begin(), data.begin() + static_cast<std::ptrdiff_t>(takeFromRemaining));

        publishDataMessage(state, Tensor<std::uint8_t>(merged.begin(), merged.end()));
        state->pendingBytes.clear();
        data = data.subspan(takeFromRemaining);
    }

    while (data.size() >= align) {
        std::size_t n = chunk == std::numeric_limits<std::size_t>::max() ? data.size() : std::min(chunk, data.size());
        // a data message carries its payload as one Tensor<uint8_t>, and gr::pmt refuses to encode a
        // tensor beyond kMaxTensorElements -- so an unbounded chunk (the default) aborts on any
        // source larger than that. Split instead: get() concatenates, so callers see no difference.
        n = std::min(n, static_cast<std::size_t>(gr::pmt::kMaxTensorElements));
        n -= n % align;
        if (n == 0) {
            break;
        }

        publishDataMessage(state, Tensor<std::uint8_t>(data.begin(), data.begin() + static_cast<std::ptrdiff_t>(n)));
        data = data.subspan(n);
    }

    if (!data.empty()) {
        state->pendingBytes.insert(state->pendingBytes.end(), data.begin(), data.end());
    }
}

inline void pushError(ReaderState* state, std::string_view msg) {
    if (state == nullptr) {
        return;
    }
    publishMessage(state, gr::message::make(gr::message::Command::Notify, {.endpoint = state->uri}, gr::Error{msg}));
}

inline void pushFinal(ReaderState* state, bool publishPending = true) {
    if (state == nullptr) {
        return;
    }

    if (publishPending) {
        publishPendingBytes(state);
    } else {
        state->pendingBytes.clear();
    }

    bool expected = false;
    if (!state->finalPublished.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        gr::log::fatal("pushFinal called more than once on the same ReadState");
    }

    publishMessage(state, gr::message::make(gr::message::Command::Final, {.endpoint = state->uri}));
}

inline void pushErrorFinal(ReaderState* state, std::string_view msg) {
    pushError(state, msg);
    pushFinal(state, false);
}

inline void pushDecodedData(ReaderState* state, std::span<const std::uint8_t> data) {
    if (state == nullptr || data.empty()) {
        return;
    }
    if (state->decodedOffsetRemaining >= data.size()) {
        state->decodedOffsetRemaining -= data.size();
        return;
    }
    if (state->decodedOffsetRemaining != 0UZ) {
        data                          = data.subspan(state->decodedOffsetRemaining);
        state->decodedOffsetRemaining = 0UZ;
    }
    pushData(state, data);
}

[[nodiscard]] inline bool pushSourceData(ReaderState* state, std::span<const std::uint8_t> data, gr::compression::Flush flush = gr::compression::Flush::none) {
    if (state == nullptr) {
        return false;
    }
    if (state->cancelRequested.load(std::memory_order_acquire)) {
        return true;
    }
    if (!state->gzipDecoder.has_value()) {
        pushData(state, data);
        return true;
    }

    state->sourceBytesSeen += data.size();
    if (flush == gr::compression::Flush::finish && state->sourceBytesSeen == 0UZ) {
        return true;
    }

    const auto outputSize = detail::codecChunkBytes(state->config);
    if (state->codecBuffer.size() != outputSize) {
        state->codecBuffer.resize(outputSize);
    }

    // the decoder rewinds to a symbol boundary when it runs out of bits, so unconsumed bytes must be offered again
    state->codecPending.insert(state->codecPending.end(), data.begin(), data.end());

    std::size_t consumed = 0UZ;
    while (true) {
        const auto input  = std::span<const std::uint8_t>(state->codecPending).subspan(consumed);
        const auto output = std::span<std::uint8_t>(state->codecBuffer);
        const auto result = state->gzipDecoder->process(std::as_bytes(input), std::as_writable_bytes(output), flush);
        if (!result) {
            pushErrorFinal(state, std::format("gzip decode failed for {}: {}", state->uri, detail::compressionErrorMessage(result.error())));
            return false;
        }

        consumed += result->consumed;
        pushDecodedData(state, output.first(result->produced));
        if (result->finished()) {
            state->codecPending.clear();
            return true;
        }
        if (result->status == gr::compression::StreamStatus::needInput) {
            if (flush == gr::compression::Flush::finish) {
                pushErrorFinal(state, std::format("gzip decode stalled for {}", state->uri));
                return false;
            }
            break;
        }
    }
    state->codecPending.erase(state->codecPending.begin(), state->codecPending.begin() + static_cast<std::ptrdiff_t>(consumed));
    return true;
}

[[nodiscard]] inline bool finishSourceData(ReaderState* state) { return pushSourceData(state, {}, gr::compression::Flush::finish); }

inline void runReadMemorySource(ReaderState* state, std::span<const std::uint8_t> bytes) {
    if (state == nullptr) {
        return;
    }

    const bool        gzip   = state->gzipDecoder.has_value();
    const std::size_t offset = gzip ? 0UZ : state->config.offset.value_or(0);
    if (offset >= bytes.size()) {
        pushFinal(state);
        return;
    }

    if (!pushSourceData(state, bytes.subspan(offset))) {
        return;
    }
    if (!finishSourceData(state)) {
        return;
    }
    pushFinal(state);
}

inline void runReadMemorySource(std::shared_ptr<ReaderState> state, std::span<const std::uint8_t> bytes) { runReadMemorySource(state.get(), bytes); }

inline void runReadLocalFile(std::shared_ptr<ReaderState> state) {
    namespace fs = std::filesystem;

    if (state == nullptr) {
        return;
    }

    fs::path path = state->uri;

    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) {
        pushErrorFinal(state.get(), std::format("file not found or not a regular file: {}", state->uri));
        return;
    }

    const auto fileSize = fs::file_size(path, ec);
    if (ec) {
        pushErrorFinal(state.get(), std::format("failed to get file size: {} (ec={})", state->uri, ec.value()));
        return;
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        pushErrorFinal(state.get(), std::format("failed to open file: {}", state->uri));
        return;
    }

    const bool        gzip   = state->gzipDecoder.has_value();
    const std::size_t offset = gzip ? 0UZ : state->config.offset.value_or(0);
    if (offset >= fileSize) {
        pushFinal(state.get());
        return;
    }
    if (offset > 0) {
        in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!in) {
            pushErrorFinal(state.get(), std::format("seek failed to offset {} in file: {}", offset, state->uri));
            return;
        }
    }

    const std::size_t chunk     = gzip ? detail::sourceReadChunkBytes(state->config) : std::max<std::size_t>(1UZ, state->config.chunkBytes);
    std::size_t       remaining = static_cast<std::size_t>(fileSize) - offset;
    while (!state->cancelRequested.load(std::memory_order_acquire)) {
        const std::size_t         thisChunk = std::min(chunk, remaining);
        std::vector<std::uint8_t> values(thisChunk);

        in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(thisChunk));
        const std::streamsize nRead = in.gcount();
        if (nRead <= 0) {
            break;
        }
        const std::size_t nReadSize = static_cast<std::size_t>(nRead);
        if (!pushSourceData(state.get(), std::span<const std::uint8_t>(values.data(), nReadSize))) {
            return;
        }
        if (in.eof()) {
            break;
        }
        if (nReadSize < remaining) {
            remaining -= nReadSize;
        } else {
            break;
        }
    }
    if (in.bad()) {
        in.close();
        pushErrorFinal(state.get(), std::format("I/O error while reading file: {}", state->uri));
    } else {
        in.close();
        if (!state->cancelRequested.load(std::memory_order_acquire) && !finishSourceData(state.get())) {
            return;
        }
        pushFinal(state.get(), !state->cancelRequested.load(std::memory_order_acquire));
    }
}

#if !defined(__EMSCRIPTEN__) && GR_HTTP_ENABLED
namespace detail {

[[nodiscard]] inline std::uint8_t effectiveMaxAttempts(const std::optional<RetryPolicy>& retry) noexcept {
    if (!retry.has_value() || retry->maxAttempts == 0) {
        return 1;
    }
    return retry->maxAttempts;
}

[[nodiscard]] inline bool isRetryable(const RetryPolicy& policy, long httpStatus, cpr::ErrorCode ec) {
    if (policy.shouldRetry) {
        return policy.shouldRetry(httpStatus, ec);
    }
    if (std::find(policy.retryableStatusCodes.begin(), policy.retryableStatusCodes.end(), httpStatus) != policy.retryableStatusCodes.end()) {
        return true;
    }
    return ec != cpr::ErrorCode::OK;
}

/// returns false if cancelled (cancel mid-sleep is best-effort)
[[nodiscard]] inline bool sleepForRetry(std::uint64_t delayNs, const std::atomic<bool>& cancelRequested) {
    if (cancelRequested.load(std::memory_order_acquire)) {
        return false;
    }
    if (delayNs != 0ull) {
        std::this_thread::sleep_for(std::chrono::nanoseconds(delayNs));
    }
    return !cancelRequested.load(std::memory_order_acquire);
}

} // namespace detail

[[nodiscard]] inline bool runHttpGetNativeOnce(std::shared_ptr<ReaderState> state) {
    if (state == nullptr) {
        return false;
    }

    const std::uint8_t maxAttempts = detail::effectiveMaxAttempts(state->config.retry);
    for (std::uint8_t attempt = 0; attempt < maxAttempts; ++attempt) {
        if (state->cancelRequested.load(std::memory_order_acquire)) {
            return false;
        }

        bool                dataReceived     = false;
        bool                payloadPublished = false;
        bool                decodeFailed     = false;
        std::optional<long> responseStatus;
        cpr::Session        session;
        session.SetUrl(cpr::Url{state->uri});
        session.SetTimeout(cpr::Timeout{static_cast<std::int32_t>(state->config.httpTimeoutNanos / 1'000'000ull)});
        if (!state->config.httpHeaders.empty()) {
            cpr::Header header;
            for (const auto& [k, v] : state->config.httpHeaders) {
                header.emplace(k, v);
            }
            session.SetHeader(std::move(header));
        }
        session.SetVerifySsl(cpr::VerifySsl{state->config.tlsVerifyPeer});
        session.SetHeaderCallback(cpr::HeaderCallback{[state, &responseStatus](std::string_view header, intptr_t) -> bool {
            if (auto status = detail::parseHttpStatusLine(header); status.has_value()) {
                responseStatus = *status;
            }
            return !state->cancelRequested.load(std::memory_order_acquire);
        }});
        session.SetWriteCallback(cpr::WriteCallback{[state, &dataReceived, &payloadPublished, &decodeFailed, &responseStatus](std::string_view chunk, intptr_t) -> bool {
            if (state->cancelRequested.load(std::memory_order_acquire)) {
                return false;
            }
            if (!chunk.empty()) {
                dataReceived = true;
                if (state->gzipDecoder.has_value() && responseStatus.has_value() && *responseStatus >= 400) {
                    return true;
                }
                payloadPublished = true;
                if (!pushSourceData(state.get(), std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(chunk.data()), chunk.size()))) {
                    decodeFailed = true;
                    return false;
                }
            }
            return true;
        }});

        auto response = session.Get();

        if (decodeFailed) {
            return false;
        }

        if (state->cancelRequested.load(std::memory_order_acquire)) {
            return false;
        }

        const bool httpError      = response.status_code >= 400;
        const bool transportError = !dataReceived && response.error.code != cpr::ErrorCode::OK;
        if (!httpError && !transportError) {
            return true;
        }

        if (!payloadPublished && attempt + 1 < maxAttempts && state->config.retry.has_value() && detail::isRetryable(*state->config.retry, response.status_code, response.error.code)) {
            if (!detail::sleepForRetry(state->config.retry->initialDelayNs, state->cancelRequested)) {
                return false;
            }
            continue;
        }

        if (httpError) {
            pushError(state.get(), std::format("HTTP {} (body size: {})", response.status_code, response.text.size()));
        } else {
            // dataReceived check is a workaround, cpr always ends with r.error.code == 1000
            pushError(state.get(), std::format("cpr error code:{}, cpr error message:{}, response status_code:{}", response.error.code, response.error.message, response.status_code));
        }
        return false;
    }

    return false;
}

inline void runHttpGetNative(std::shared_ptr<ReaderState> state) {
    if (state == nullptr) {
        return;
    }

    if (!state->config.longPolling) {
        const bool ok = runHttpGetNativeOnce(state);
        if (!ok) {
            if (!state->finalPublished.load(std::memory_order_acquire)) {
                pushFinal(state.get(), !state->cancelRequested.load(std::memory_order_acquire));
            }
            return;
        }
        if (!state->cancelRequested.load(std::memory_order_acquire) && !finishSourceData(state.get())) {
            return;
        }
        pushFinal(state.get(), !state->cancelRequested.load(std::memory_order_acquire));
    } else { // long polling
        while (!state->cancelRequested.load(std::memory_order_acquire)) {
            const bool ok = runHttpGetNativeOnce(state);
            if (!ok) {
                break; // cancel or error after retries exhausted
            }
        }
        if (state->finalPublished.load(std::memory_order_acquire)) {
            return;
        }
        if (!state->cancelRequested.load(std::memory_order_acquire) && !finishSourceData(state.get())) {
            return;
        }
        pushFinal(state.get(), !state->cancelRequested.load(std::memory_order_acquire));
    }
}

#endif

#if __EMSCRIPTEN__

namespace detail {
// Emscripten fetch stores only raw `void* userData`.
// These context objects keep ReaderState safe even if the user drops Reader before completion.
struct ReaderFetchContext {
    std::weak_ptr<ReaderState>          weakState;
    std::shared_ptr<ReaderFetchContext> keepAlive;
};

inline void releaseReaderFetchContext(ReaderFetchContext* context) {
    if (context != nullptr) {
        context->weakState.reset();
        context->keepAlive.reset();
    }
}
} // namespace detail

inline void runHttpGetEmscriptenImpl(detail::ReaderFetchContext* context) {
    if (context == nullptr) {
        return;
    }

    auto state = context->weakState.lock();
    if (state == nullptr) {
        detail::releaseReaderFetchContext(context);
        return;
    }

    emscripten_fetch_attr_t attr;
    emscripten_fetch_attr_init(&attr);
    std::strcpy(attr.requestMethod, "GET");
    attr.attributes   = EMSCRIPTEN_FETCH_LOAD_TO_MEMORY;
    attr.userData     = context;
    attr.timeoutMSecs = 0; // non-zero currently causes immediate onerror

    std::vector<const char*> headers;
    if (!state->config.httpHeaders.empty()) {
        headers.reserve(state->config.httpHeaders.size() * 2 + 1);
        for (const auto& [k, v] : state->config.httpHeaders) {
            headers.push_back(k.c_str());
            headers.push_back(v.c_str());
        }
        headers.push_back(nullptr);
        attr.requestHeaders = headers.data();
    } else {
        attr.requestHeaders = nullptr;
    }

    attr.onsuccess = [](emscripten_fetch_t* fetch) {
        auto* ctx         = fetch != nullptr ? static_cast<detail::ReaderFetchContext*>(fetch->userData) : nullptr;
        auto  stateShared = ctx != nullptr ? ctx->weakState.lock() : nullptr;
        if (ctx == nullptr || stateShared == nullptr) {
            if (fetch != nullptr) {
                emscripten_fetch_close(fetch);
            }
            detail::releaseReaderFetchContext(ctx);
            return;
        }

        auto*      st          = stateShared.get();
        const bool longPolling = st->config.longPolling;

        bool ok = true;
        if (!st->cancelRequested.load(std::memory_order_acquire) && fetch->data != nullptr && fetch->numBytes > 0) {
            ok = pushSourceData(st, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(fetch->data), static_cast<std::size_t>(fetch->numBytes)));
        }

        if (!ok) {
            emscripten_fetch_close(fetch);
            detail::releaseReaderFetchContext(ctx);
        } else if (!longPolling || st->cancelRequested.load(std::memory_order_acquire)) {
            if (!st->cancelRequested.load(std::memory_order_acquire)) {
                ok = finishSourceData(st);
            }
            if (ok) {
                pushFinal(st, !st->cancelRequested.load(std::memory_order_acquire));
            }
            emscripten_fetch_close(fetch);
            detail::releaseReaderFetchContext(ctx);
        } else {
            emscripten_fetch_close(fetch);
            runHttpGetEmscriptenImpl(ctx);
        }
    };

    attr.onerror = [](emscripten_fetch_t* fetch) {
        auto* ctx         = fetch != nullptr ? static_cast<detail::ReaderFetchContext*>(fetch->userData) : nullptr;
        auto  stateShared = ctx != nullptr ? ctx->weakState.lock() : nullptr;
        if (ctx == nullptr || stateShared == nullptr) {
            if (fetch != nullptr) {
                emscripten_fetch_close(fetch);
            }
            detail::releaseReaderFetchContext(ctx);
            return;
        }

        auto* st = stateShared.get();
        if (st->cancelRequested.load(std::memory_order_acquire)) {
            pushError(st, std::format("fetch error (status {}). Cancelled by a user", fetch != nullptr ? fetch->status : -1));
        } else {
            pushError(st, std::format("fetch error (status {})", fetch != nullptr ? fetch->status : -1));
        }
        pushFinal(st, false);
        emscripten_fetch_close(fetch);
        detail::releaseReaderFetchContext(ctx);
    };

    // clang-format off
    int hasFetch = EM_ASM_INT({ return (typeof globalThis.fetch === 'function') ? 1 : 0; });
    // clang-format on
    if (hasFetch == 0) {
        if (auto currentState = context->weakState.lock(); currentState != nullptr) {
            pushErrorFinal(currentState.get(), "fetch is not available on this JS context");
        }
        detail::releaseReaderFetchContext(context);
        return;
    }
    emscripten_fetch_t* tmpFetch = emscripten_fetch(&attr, state->uri.c_str());
    if (tmpFetch == nullptr) {
        if (auto currentState = context->weakState.lock(); currentState != nullptr) {
            pushErrorFinal(currentState.get(), "emscripten_fetch returned null emscripten_fetch_t");
        }
        detail::releaseReaderFetchContext(context);
        return;
    }
}

template<bool runOnMainThread = true>
void runHttpGetEmscripten(std::shared_ptr<ReaderState> state) {
    if (state == nullptr) {
        return;
    }
    auto context       = std::make_shared<detail::ReaderFetchContext>();
    context->weakState = state;
    context->keepAlive = context;
    if constexpr (runOnMainThread) {
        if (emscripten_is_main_runtime_thread()) {
            runHttpGetEmscriptenImpl(context.get());
        } else {
            emscripten_async_run_in_main_runtime_thread(
                EM_FUNC_SIG_IP,
                +[](void* ctx) {
                    runHttpGetEmscriptenImpl(static_cast<detail::ReaderFetchContext*>(ctx));
                    return 0;
                },
                context.get());
        }
    } else {
        // Primarily used in Emscripten unit tests.
        // Launch from a dedicated detached thread: under Emscripten/Node + Server/Client, callbacks have been
        // unreliable when emscripten_fetch() starts on a reusable pool worker. ReaderFetchContext owns the async lifetime.
        std::thread([ctx = context.get()]() mutable { runHttpGetEmscriptenImpl(ctx); }).detach();
    }
}

#endif

// Lifetime note:
// - For HTTP(S) Readers under Emscripten, dropping the returned `Reader` is memory-safe; pending HTTP callbacks
//   stop publishing new data/final events once the Reader state expires.
// - For `dialog:/` Readers, the caller must keep the returned `Reader` alive until the registered
//   DialogOpenCallback completes with exactly one terminal callback: completeWithMemory(...), completeWithFile(...), or fail(...).
[[nodiscard]] inline std::expected<Reader, gr::Error> readAsync(std::string_view uri, ReaderConfig config = {}) {
    detail::normalizeReaderConfig(config);
    const auto uriKind = detail::classifyUri(uri);

    if (uriKind == detail::UriKind::DialogUri) {
        auto& dialogCallback = detail::dialogOpenCallback();
        if (!dialogCallback) {
            return std::unexpected(gr::Error{"dialog:/open used but no DialogOpenCallback registered"});
        }

        auto                       state = std::make_shared<ReaderState>(std::string(uri), std::move(config));
        std::weak_ptr<ReaderState> weakState{state};

        state->dialogHandle      = std::make_unique<DialogOpenHandle>();
        DialogOpenHandle& handle = *state->dialogHandle;

        handle.completeWithMemory = [weakState](std::span<const std::uint8_t> bytes) {
            if (auto st = weakState.lock()) {
                runReadMemorySource(st, bytes);
            }
        };
        handle.completeWithFile = [weakState](std::string path) {
            if (auto st = weakState.lock()) {
                st->uri = std::move(path);
                gr::thread_pool::Manager::defaultIoPool()->execute([st = std::move(st)]() mutable { runReadLocalFile(st); });
            }
        };
        handle.fail = [weakState](std::string_view msg) {
            if (auto st = weakState.lock()) {
                pushErrorFinal(st.get(), msg);
            }
        };

        dialogCallback(handle);
        return Reader{state};
    }

#if __EMSCRIPTEN__
    if (uriKind == detail::UriKind::LocalPath || uriKind == detail::UriKind::FileUri) {
        const auto pathExp = detail::toLocalPath(uri);
        if (!pathExp.has_value()) {
            return std::unexpected(pathExp.error());
        }
        auto state = std::make_shared<ReaderState>(pathExp.value(), std::move(config));
        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { runReadLocalFile(state); });
        return Reader{state};
    } else if (uriKind == detail::UriKind::HttpUri) {
        auto state = std::make_shared<ReaderState>(std::string(uri), std::move(config));
        if (state->config.emscriptenRunOnMainThread) {
            runHttpGetEmscripten(state);
        } else {
            runHttpGetEmscripten<false>(state);
        }
        return Reader{state};
    } else {
        return std::unexpected(gr::Error{std::format("Unsupported URI scheme for readAsync(): {}", uri)});
    }
#else
    if (uriKind == detail::UriKind::LocalPath || uriKind == detail::UriKind::FileUri) {
        const auto pathExp = detail::toLocalPath(uri);
        if (!pathExp.has_value()) {
            return std::unexpected(pathExp.error());
        }
        auto state = std::make_shared<ReaderState>(pathExp.value(), std::move(config));
        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { runReadLocalFile(state); });
        return Reader{state};
    } else if (uriKind == detail::UriKind::HttpUri) {
#if GR_HTTP_ENABLED
        auto state = std::make_shared<ReaderState>(std::string(uri), std::move(config));
        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { runHttpGetNative(state); });
        return Reader{state};
#else
        return std::unexpected(gr::Error{"HTTP(S) disabled at build time. See GR_HTTP_ENABLED for details."});
#endif
    } else {
        return std::unexpected(gr::Error{std::format("Unsupported URI scheme for readAsync(): {}", uri)});
    }
#endif
}

namespace detail {
[[nodiscard]] inline std::size_t requiredMemoryReadSlots(const std::size_t totalBytes, const ReaderConfig& config, bool usesGzipDecoder) noexcept {
    const std::size_t offset = config.offset.value_or(0);
    if (offset >= totalBytes) {
        return 1uz; // final only
    }
    const std::size_t chunk     = usesGzipDecoder ? codecChunkBytes(config) : std::max<std::size_t>(1, config.chunkBytes);
    const std::size_t effective = totalBytes - offset;
    const std::size_t dataSlots = (effective / chunk) + ((effective % chunk) != 0 ? 1uz : 0uz);
    return dataSlots + 1uz; // + final
}
} // namespace detail

// Note: For in-memory Readers, all data and the final message are pushed synchronously inside readAsync(). There is no ongoing background
// work after readAsync() returns; cancel() has no effect in this case.
// If bufferMinSize cannot hold all produced data chunks plus the final message, readAsync returns an error instead of blocking.
[[nodiscard]] inline std::expected<Reader, gr::Error> readAsync(std::span<const std::uint8_t> data, ReaderConfig config = {}, std::string_view logicalUri = "<memory>") {
    detail::normalizeReaderConfig(config);

    const bool               usesGzipDecoder = detail::decodeGzipOnRead(logicalUri, config.compression);
    std::optional<gr::Error> gzipError;
    std::size_t              decodedSize = data.size();
    if (usesGzipDecoder) {
        if (data.empty()) {
            decodedSize = 0UZ;
        } else if (const auto size = gr::compression::decompressedSize(std::as_bytes(data), gr::compression::Format::gzip, config.maxDecompressedBytes); size) {
            decodedSize = *size;
        } else {
            gzipError   = gr::Error{std::format("gzip decode failed for {}: {}", logicalUri, detail::compressionErrorMessage(size.error()))};
            decodedSize = 0UZ;
        }
    }

    if (const std::size_t requiredSlots = gzipError ? 2UZ : detail::requiredMemoryReadSlots(decodedSize, config, usesGzipDecoder); requiredSlots > config.bufferMinSize) {
        return std::unexpected(gr::Error{std::format("Failed to readAsync: bufferMinSize ({}) too small, requires at least {} slots", config.bufferMinSize, requiredSlots)});
    }

    auto state = std::make_shared<ReaderState>(std::string(logicalUri), std::move(config));
    if (gzipError) {
        pushErrorFinal(state.get(), gzipError->message);
        return Reader{state};
    }
    runReadMemorySource(state, data); // write all data directly to CircularBuffer, no extra copy
    return Reader{state};
}

[[nodiscard]] inline std::expected<Reader, gr::Error> readAsync(const std::uint8_t* ptr, std::size_t len, ReaderConfig config = {}, std::string_view logicalUri = "<memory>") { //
    if (ptr == nullptr) {
        return std::unexpected(gr::Error{"Failed to readAsync, data ptr == nullptr"});
    }

    return readAsync(std::span<const std::uint8_t>(ptr, len), std::move(config), logicalUri);
}

// Write to file and http POST

enum class WriteMode { overwrite, append, patch };

struct WriterConfig {
    WriteMode                          mode                      = WriteMode::overwrite;
    std::size_t                        offset                    = 0UZ; // patch: position of the first byte written
    CompressionMode                    compression               = CompressionMode::automatic;
    gr::compression::CompressionLevel  compressionLevel          = gr::compression::CompressionLevel::balanced;
    std::uint64_t                      httpTimeoutNanos          = 30'000'000'000; // 30 s time-out for http(s)
    std::map<std::string, std::string> httpHeaders               = {};
    bool                               tlsVerifyPeer             = true; // for native https
    bool                               emscriptenRunOnMainThread = true; // primarily for unit tests
#if !defined(__EMSCRIPTEN__) && GR_HTTP_ENABLED
    std::optional<RetryPolicy> retry = std::nullopt;
#endif
};

namespace detail {
[[nodiscard]] inline std::expected<std::vector<std::uint8_t>, gr::Error> prepareWriteData(std::string_view uri, std::span<const std::uint8_t> data, const WriterConfig& config) {
#if __cpp_exceptions
    try {
#endif
        if (data.empty() || !encodeGzipOnWrite(config.compression)) {
            return std::vector<std::uint8_t>{data.begin(), data.end()};
        }
        const auto compressed = gr::compression::compress(std::as_bytes(data), gr::compression::Format::gzip, config.compressionLevel);
        if (!compressed) {
            return std::unexpected(gr::Error{std::format("gzip encode failed for {}: {}", uri, compressionErrorMessage(compressed.error()))});
        }
        std::vector<std::uint8_t> result(compressed->size());
        std::ranges::transform(*compressed, result.begin(), [](std::byte byte) { return std::to_integer<std::uint8_t>(byte); });
        return result;
#if __cpp_exceptions
    } catch (const std::bad_alloc&) {
        return std::unexpected(gr::Error{std::format("write payload preparation failed for {}: allocation failed", uri)});
    } catch (const std::length_error&) {
        return std::unexpected(gr::Error{std::format("write payload preparation failed for {}: allocation failed", uri)});
    }
#endif // -fno-exceptions: an allocation failure faults hard instead of reporting a write-preparation error
}
} // namespace detail

struct WriteResult {
    // For local files, responseBody stays empty and httpStatus stays 0.
    std::string httpResponseBody; // HTTP response body (if any); empty for file writes
    long        httpStatus{0};    // HTTP status for POST; 0 for local file writes
};

struct WriterState {
    std::string               uri;
    std::string               compressionUri;
    WriterConfig              config;
    std::vector<std::uint8_t> data;
    bool                      dataPrepared{false};

    std::atomic<bool>                     done{false};
    std::atomic<bool>                     cancelRequested{false};
    std::atomic<std::size_t>              updateCounter{0};
    std::expected<WriteResult, gr::Error> result; // Result is available when done == true

    WriterState(std::string uri_, WriterConfig config_, std::string compressionUri_) : uri(std::move(uri_)), compressionUri(std::move(compressionUri_)), config(std::move(config_)) {}

#ifndef NDEBUG
    ~WriterState() {
        if (!done.load(std::memory_order_acquire)) {
            std::puts("WriterState destroyed without final message");
        }
    }
#endif

    void setResult(std::expected<WriteResult, gr::Error> r) {
        result = std::move(r);
        done.store(true, std::memory_order_release);
        updateCounter.fetch_add(1, std::memory_order_release);
        updateCounter.notify_all();
    }
};

namespace detail {

[[nodiscard]] inline std::expected<void, gr::Error> prepareWriterData(WriterState& state) {
    if (state.dataPrepared) {
        return {};
    }

    auto payload = prepareWriteData(state.compressionUri, state.data, state.config);
    if (!payload) {
        return std::unexpected(payload.error());
    }
    state.data         = std::move(*payload);
    state.dataPrepared = true;
    return {};
}

template<typename TWrite>
inline void runPreparedWrite(std::shared_ptr<WriterState> state, TWrite&& write) {
    if (state == nullptr) {
        return;
    }

    std::expected<WriteResult, gr::Error> r;
    if (state->cancelRequested.load(std::memory_order_acquire)) {
        r = std::unexpected(gr::Error{"cancelled by user"});
    } else if (auto prepared = prepareWriterData(*state); !prepared) {
        r = std::unexpected(prepared.error());
    } else {
        r = std::invoke(std::forward<TWrite>(write));
        if (state->cancelRequested.load(std::memory_order_acquire)) {
            r = std::unexpected(gr::Error{"cancelled by user"});
        }
    }
    state->setResult(std::move(r));
}

template<typename TStart>
inline void prepareThenStartWrite(std::shared_ptr<WriterState> state, TStart&& start) {
    if (state == nullptr) {
        return;
    }
    if (state->cancelRequested.load(std::memory_order_acquire)) {
        state->setResult(std::unexpected(gr::Error{"cancelled by user"}));
        return;
    }
    if (auto prepared = prepareWriterData(*state); !prepared) {
        state->setResult(std::unexpected(prepared.error()));
        return;
    }
    if (state->cancelRequested.load(std::memory_order_acquire)) {
        state->setResult(std::unexpected(gr::Error{"cancelled by user"}));
        return;
    }
    std::invoke(std::forward<TStart>(start));
}

} // namespace detail

struct Writer {
    std::shared_ptr<WriterState> _state;

    Writer() = default;
    explicit Writer(std::shared_ptr<WriterState> state) : _state(std::move(state)) {}

    [[nodiscard]] bool finished() const { return _state == nullptr || _state->done.load(std::memory_order_acquire); }

    void cancel() {
        if (_state == nullptr) {
            return;
        }
        _state->cancelRequested.store(true, std::memory_order_release);
        _state->updateCounter.fetch_add(1, std::memory_order_release);
        _state->updateCounter.notify_all();
    }

    void wait() const {
        if (_state == nullptr) {
            return;
        }

#if __EMSCRIPTEN__
        // Do NOT block main WASM thread.
        if (emscripten_is_main_runtime_thread()) {
            std::println("fileio::Writer::wait() on main WASM thread is not allowed; returning immediately");
            return;
        }
#endif

        while (true) {
            if (_state->done.load(std::memory_order_acquire)) {
                return;
            }
            auto expected = _state->updateCounter.load(std::memory_order_acquire);
            _state->updateCounter.wait(expected, std::memory_order_acquire);
        }
    }

    // Non-blocking: if not finished, returns unexpected(...)
    [[nodiscard]] std::expected<WriteResult, gr::Error> result() const {
        if (_state == nullptr) {
            return std::unexpected(gr::Error{"Writer: no state"});
        }
        if (!_state->done.load(std::memory_order_acquire)) {
            return std::unexpected(gr::Error{"Writer: resultAsync() called before completion"});
        }
        return _state->result;
    }
};

#if !defined(__EMSCRIPTEN__) && GR_HTTP_ENABLED
[[nodiscard]] inline std::expected<WriteResult, gr::Error> runHttpPostNative(std::shared_ptr<WriterState> state) {
    if (state == nullptr) {
        return std::unexpected(gr::Error{"runHttpPostNative: state is nullptr"});
    }

    if (!detail::isHttpUri(state->uri)) {
        return std::unexpected(gr::Error{std::format("runHttpPostNative: URI is not HTTP(S): {}", state->uri)});
    }

    const std::uint8_t maxAttempts = detail::effectiveMaxAttempts(state->config.retry);
    gr::Error          lastError{"runHttpPostNative: no attempts performed"};

    for (std::uint8_t attempt = 0; attempt < maxAttempts; ++attempt) {
        if (state->cancelRequested.load(std::memory_order_acquire)) {
            return std::unexpected(gr::Error{"runHttpPostNative: cancelled by user"});
        }

        cpr::Session session;
        session.SetUrl(cpr::Url{state->uri});
        session.SetTimeout(cpr::Timeout{static_cast<std::int32_t>(state->config.httpTimeoutNanos / 1'000'000ull)});
        if (!state->config.httpHeaders.empty()) {
            cpr::Header header;
            for (const auto& [k, v] : state->config.httpHeaders) {
                header.emplace(k, v);
            }
            session.SetHeader(std::move(header));
        }
        session.SetVerifySsl(cpr::VerifySsl{state->config.tlsVerifyPeer});
        session.SetOption(cpr::BodyView{reinterpret_cast<const char*>(state->data.data()), state->data.size()});
        session.SetProgressCallback(cpr::ProgressCallback{[state](auto /*dlTotal*/, auto /*dlNow*/, auto /*ulTotal*/, auto /*ulNow*/, auto /*userData*/) { //
            return !state->cancelRequested.load(std::memory_order_acquire);
        }});

        auto response = session.Post();
        if (state->cancelRequested.load(std::memory_order_acquire)) {
            return std::unexpected(gr::Error{"runHttpPostNative: cancelled by user"});
        }

        if (response.status_code >= 400) {
            lastError = gr::Error{std::format("runHttpPostNative: HTTP {} (response size: {})", response.status_code, response.text.size())};
        } else if (response.text.empty() && response.error.code != cpr::ErrorCode::OK) {
            // response.text.empty() check is a workaround, cpr always ends with r.error.code == 1000
            lastError = gr::Error{std::format("runHttpPostNative: cpr POST error code:{}, message:{}, http_status:{}", response.error.code, response.error.message, response.status_code)};
        } else {
            WriteResult res;
            res.httpStatus       = response.status_code;
            res.httpResponseBody = std::move(response.text);
            return res;
        }

        if (attempt + 1 >= maxAttempts || !state->config.retry.has_value() || !detail::isRetryable(*state->config.retry, response.status_code, response.error.code)) {
            return std::unexpected(std::move(lastError));
        }
        if (!detail::sleepForRetry(state->config.retry->initialDelayNs, state->cancelRequested)) {
            return std::unexpected(gr::Error{"runHttpPostNative: cancelled by user"});
        }
    }

    return std::unexpected(std::move(lastError));
}
#endif

namespace detail {
[[nodiscard]] inline std::expected<std::shared_ptr<WriterState>, gr::Error> makeWriterState(std::string target, std::string_view uri, std::span<const std::uint8_t> data, const WriterConfig& config) {
#if __cpp_exceptions
    try {
#endif
        auto state = std::make_shared<WriterState>(std::move(target), config, std::string(uri));
        state->data.assign(data.begin(), data.end());
        return state;
#if __cpp_exceptions
    } catch (const std::bad_alloc&) {
        return std::unexpected(gr::Error{"writeAsync: failed to allocate write buffer"});
    } catch (const std::length_error&) {
        return std::unexpected(gr::Error{"writeAsync: failed to allocate write buffer"});
    }
#endif // -fno-exceptions: an allocation failure faults hard instead of reporting a buffer-allocation error
}
} // namespace detail

[[nodiscard]] inline std::expected<WriteResult, gr::Error> runWriteLocalFile(std::shared_ptr<WriterState> state) {
    namespace fs = std::filesystem;
    if (state->config.mode == WriteMode::patch && detail::encodeGzipOnWrite(state->config.compression)) {
        return std::unexpected(gr::Error{std::format("runWriteLocalFile: a patch is never compressed: {}", state->uri)});
    }

    const fs::path  path{state->uri};
    const fs::path  parent = path.parent_path();
    std::error_code ec;
    if (!parent.empty()) {
        fs::create_directories(parent, ec);
        if (ec) {
            return std::unexpected(gr::Error{std::format("runWriteLocalFile: failed to create directory '{}': ec={}", parent.string(), ec.value())});
        }
    }

    if (state->config.mode == WriteMode::append) {
        if (fs::exists(path, ec) && !ec) {
            if (!fs::is_regular_file(path, ec) || ec) {
                return std::unexpected(gr::Error{std::format("runWriteLocalFile: path is not a regular file: {}", path.string())});
            }
        }
    }

    std::ios::openmode flags = std::ios::binary;
    switch (state->config.mode) {
    case WriteMode::overwrite: flags |= std::ios::trunc; break;
    case WriteMode::append: flags |= std::ios::app; break;
    case WriteMode::patch: flags |= std::ios::in | std::ios::out; break;
    }

    std::ofstream out(path, flags);
    if (!out) {
        return std::unexpected(gr::Error{std::format("runWriteLocalFile: failed to open file for writing: {}", path.string())});
    }
    if (state->config.mode == WriteMode::patch && !out.seekp(static_cast<std::streamoff>(state->config.offset))) {
        return std::unexpected(gr::Error{std::format("runWriteLocalFile: failed to seek to byte {} in {}", state->config.offset, path.string())});
    }

    if (!state->data.empty()) {
        out.write(reinterpret_cast<const char*>(state->data.data()), static_cast<std::streamsize>(state->data.size()));
        if (!out) {
            return std::unexpected(gr::Error{std::format("runWriteLocalFile: failed to write {} bytes to file: {}", state->data.size(), path.string())});
        }
    }

    out.close();
    return WriteResult{}; // For local files, responseBody stays empty and httpStatus stays 0.
}

#if __EMSCRIPTEN__
namespace detail {

// Emscripten fetch stores only raw `void* userData`.
// These context objects keep WriterState safe even if the user drops Writer before completion.
struct WriterFetchContext {
    std::shared_ptr<WriterState>        state;
    std::shared_ptr<WriterFetchContext> keepAlive;
};

inline void releaseWriterFetchContext(WriterFetchContext* context) {
    if (context != nullptr) {
        context->state.reset();
        context->keepAlive.reset();
    }
}

inline void runHttpPostEmscriptenImpl(WriterFetchContext* context) {
    if (context == nullptr) {
        return;
    }

    auto state = context->state;
    if (state == nullptr) {
        releaseWriterFetchContext(context);
        return;
    }

    emscripten_fetch_attr_t attr;
    emscripten_fetch_attr_init(&attr);
    std::strcpy(attr.requestMethod, "POST");
    attr.attributes   = EMSCRIPTEN_FETCH_LOAD_TO_MEMORY;
    attr.timeoutMSecs = 0; // non-zero currently causes immediate onerror in our tests
    attr.userData     = context;

    std::vector<const char*> headers;
    if (!state->config.httpHeaders.empty()) {
        headers.reserve(state->config.httpHeaders.size() * 2 + 1);
        for (const auto& [k, v] : state->config.httpHeaders) {
            headers.push_back(k.c_str());
            headers.push_back(v.c_str());
        }
        headers.push_back(nullptr);
        attr.requestHeaders = headers.data();
    } else {
        attr.requestHeaders = nullptr;
    }

    attr.requestData     = state->data.empty() ? nullptr : reinterpret_cast<char*>(state->data.data());
    attr.requestDataSize = state->data.size();

    attr.onsuccess = [](emscripten_fetch_t* fetch) {
        auto* ctx         = fetch != nullptr ? static_cast<WriterFetchContext*>(fetch->userData) : nullptr;
        auto  stateShared = ctx != nullptr ? ctx->state : nullptr;
        if (ctx == nullptr || stateShared == nullptr) {
            if (fetch != nullptr) {
                emscripten_fetch_close(fetch);
            }
            releaseWriterFetchContext(ctx);
            return;
        }
        auto* st     = stateShared.get();
        int   status = fetch != nullptr ? fetch->status : -1;

        std::expected<WriteResult, gr::Error> r;
        if (status < 200 || status >= 400) {
            r = std::unexpected(gr::Error{std::format("httpUploadPost (WASM): HTTP POST failed with status {}", status)});
        } else {
            WriteResult res;
            res.httpStatus = status;
            if (fetch != nullptr && fetch->data != nullptr && fetch->numBytes > 0) {
                res.httpResponseBody.assign(fetch->data, fetch->data + fetch->numBytes);
            }
            r = std::move(res);
        }

        if (st->cancelRequested.load(std::memory_order_acquire)) {
            r = std::unexpected(gr::Error{"writeAsync: cancelled by user"});
        }

        st->setResult(std::move(r));
        emscripten_fetch_close(fetch);
        releaseWriterFetchContext(ctx);
    };

    attr.onerror = [](emscripten_fetch_t* fetch) {
        auto* ctx         = fetch != nullptr ? static_cast<WriterFetchContext*>(fetch->userData) : nullptr;
        auto  stateShared = ctx != nullptr ? ctx->state : nullptr;
        if (ctx == nullptr || stateShared == nullptr) {
            if (fetch != nullptr) {
                emscripten_fetch_close(fetch);
            }
            releaseWriterFetchContext(ctx);
            return;
        }
        auto* st     = stateShared.get();
        int   status = fetch != nullptr ? fetch->status : -1;
        auto  r      = std::unexpected(gr::Error{std::format("httpUploadPost (WASM): fetch error, status {}", status)});

        if (st->cancelRequested.load(std::memory_order_acquire)) {
            r = std::unexpected(gr::Error{"writeAsync: cancelled by user"});
        }

        st->setResult(std::move(r));
        emscripten_fetch_close(fetch);
        releaseWriterFetchContext(ctx);
    };

    // clang-format off
    int hasFetch = EM_ASM_INT({ return (typeof globalThis.fetch === 'function') ? 1 : 0; });
    // clang-format on
    if (hasFetch == 0) {
        if (context->state != nullptr) {
            auto r = std::unexpected(gr::Error{"httpUploadPost (WASM): fetch is not available in this JS context"});
            context->state->setResult(std::move(r));
        }
        releaseWriterFetchContext(context);
        return;
    }

    emscripten_fetch_t* tmpFetch = emscripten_fetch(&attr, state->uri.c_str());
    if (tmpFetch == nullptr) {
        if (context->state != nullptr) {
            auto r = std::unexpected(gr::Error{"httpUploadPost (WASM): emscripten_fetch returned null emscripten_fetch_t"});
            context->state->setResult(std::move(r));
        }
        releaseWriterFetchContext(context);
        return;
    }
}

template<bool runOnMainThread = true>
inline void runHttpPostEmscripten(std::shared_ptr<WriterState> state) {
    if (state == nullptr) {
        return;
    }
    auto context       = std::make_shared<WriterFetchContext>();
    context->state     = std::move(state);
    context->keepAlive = context;

    if constexpr (runOnMainThread) {
        if (emscripten_is_main_runtime_thread()) {
            runHttpPostEmscriptenImpl(context.get());
        } else {
            emscripten_async_run_in_main_runtime_thread(
                EM_FUNC_SIG_IP,
                +[](void* ctx) {
                    runHttpPostEmscriptenImpl(static_cast<WriterFetchContext*>(ctx));
                    return 0;
                },
                context.get());
        }
    } else {
        // Primarily used in Emscripten unit tests.
        // Launch from a dedicated detached thread: under Emscripten/Node + Server/Client, callbacks have been
        // unreliable when emscripten_fetch() starts on a reusable pool worker. WriterFetchContext owns the async lifetime.
        std::thread([ctx = context.get()]() mutable { runHttpPostEmscriptenImpl(ctx); }).detach();
    }
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdollar-in-identifier-extension"
// Browser "download to disk"
inline void runDownloadEmscriptenImpl(WriterState* st) {
    if (st == nullptr) {
        return;
    }

    const auto len = static_cast<int>(st->data.size());
    if (len <= 0) {
        st->setResult(WriteResult{});
        return;
    }

    // clang-format off
    EM_ASM(
        {
            const filename = UTF8ToString($0);
            const ptr      = $1 >>> 0;
            const len      = $2 >>> 0;

            const array = new Uint8Array(len);
            array.set(HEAPU8.subarray(ptr, ptr + len));

            const blob = new Blob([array], {
                type:
                    'application/octet-stream'
            });
            const link    = document.createElement('a');
            link.href     = URL.createObjectURL(blob);
            link.download = filename;
            document.body.appendChild(link);

            try {
                link.click();
            } catch (e) {
                console.error("gr::fileio: download link.click() failed:", e);
            }

            try {
                document.body.removeChild(link);
            } catch (e) {
                console.error("gr::fileio: download removeChild failed:", e);
            }

            try {
                URL.revokeObjectURL(link.href);
            } catch (e) {
                console.error("gr::fileio: download revokeObjectURL failed:", e);
            }
        },
        st->uri.c_str(), st->data.data(), len);
    // clang-format on

    st->setResult(WriteResult{});
}
#pragma GCC diagnostic pop

inline void runDownloadEmscripten(std::shared_ptr<WriterState> state) {
    if (state == nullptr) {
        return;
    }

    if (isMainThread()) {
        runDownloadEmscriptenImpl(state.get());
    } else {
        auto context       = std::make_shared<WriterFetchContext>();
        context->state     = std::move(state);
        context->keepAlive = context;

        emscripten_async_run_in_main_runtime_thread(
            EM_FUNC_SIG_IP,
            +[](void* p) {
                auto* ctx         = static_cast<WriterFetchContext*>(p);
                auto  stateShared = ctx != nullptr ? ctx->state : nullptr;
                if (stateShared != nullptr) {
                    runDownloadEmscriptenImpl(stateShared.get());
                }
                releaseWriterFetchContext(ctx);
                return 0;
            },
            context.get());
    }
}

} // namespace detail
#endif // __EMSCRIPTEN__

[[nodiscard]] inline std::expected<Writer, gr::Error> writeAsync(std::string_view uri, std::span<const std::uint8_t> data, const WriterConfig& config = {}) {
    const auto uriKind = detail::classifyUri(uri);
    if (config.mode == WriteMode::patch && uriKind != detail::UriKind::LocalPath && uriKind != detail::UriKind::FileUri) {
        return std::unexpected(gr::Error{std::format("patch mode needs a local file: {}", uri)});
    }
    const auto makeState = [&](std::string target) { return detail::makeWriterState(std::move(target), uri, data, config); };

#if __EMSCRIPTEN__
    if (uriKind == detail::UriKind::HttpUri) {
        if (config.mode != WriteMode::overwrite) {
            return std::unexpected(gr::Error{"append mode is not supported for HTTP(S) URIs"});
        }
        auto stateExp = makeState(std::string(uri));
        if (!stateExp.has_value()) {
            return std::unexpected(stateExp.error());
        }
        auto state = std::move(stateExp.value());
        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable {
            if (state->config.emscriptenRunOnMainThread) {
                detail::prepareThenStartWrite(state, [state]() mutable { detail::runHttpPostEmscripten(state); });
            } else {
                detail::prepareThenStartWrite(state, [state]() mutable { detail::runHttpPostEmscripten<false>(state); });
            }
        });
        return Writer{state};
    } else if (uriKind == detail::UriKind::DownloadUri) {
        const auto filename = detail::stripDownloadUri(uri);
        if (!filename.has_value()) {
            return std::unexpected(filename.error());
        }

        auto stateExp = makeState(filename.value());
        if (!stateExp.has_value()) {
            return std::unexpected(stateExp.error());
        }
        auto state = std::move(stateExp.value());

        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { detail::prepareThenStartWrite(state, [state]() mutable { detail::runDownloadEmscripten(state); }); });
        return Writer{state};

    } else if (uriKind == detail::UriKind::LocalPath || uriKind == detail::UriKind::FileUri) {
        const auto pathExp = detail::toLocalPath(uri);
        if (!pathExp.has_value()) {
            return std::unexpected(pathExp.error());
        }
        auto stateExp = makeState(pathExp.value());
        if (!stateExp.has_value()) {
            return std::unexpected(stateExp.error());
        }
        auto state = std::move(stateExp.value());
        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { detail::runPreparedWrite(state, [state]() mutable { return runWriteLocalFile(state); }); });
        return Writer{state};
    } else {
        return std::unexpected(gr::Error{std::format("Unsupported URI scheme for writeAsync(): {}", uri)});
    }
#else

    if (uriKind == detail::UriKind::HttpUri) {
#if GR_HTTP_ENABLED
        if (config.mode != WriteMode::overwrite) {
            return std::unexpected(gr::Error{"append mode is not supported for HTTP(S) URIs"});
        }
        auto stateExp = makeState(std::string(uri));
        if (!stateExp.has_value()) {
            return std::unexpected(stateExp.error());
        }
        auto state = std::move(stateExp.value());
        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { detail::runPreparedWrite(state, [state]() mutable { return runHttpPostNative(state); }); });
        return Writer{state};
#else
        return std::unexpected(gr::Error{"HTTP(S) disabled at build time. See GR_HTTP_ENABLED for details."});
#endif
    } else if (uriKind == detail::UriKind::DownloadUri) {
        const auto filenameExp = detail::stripDownloadUri(uri);
        if (!filenameExp.has_value()) {
            return std::unexpected(filenameExp.error());
        }

        const auto path     = detail::resolveDownloadPath(filenameExp.value());
        auto       stateExp = makeState(path);
        if (!stateExp.has_value()) {
            return std::unexpected(stateExp.error());
        }
        auto state = std::move(stateExp.value());

        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { detail::runPreparedWrite(state, [state]() mutable { return runWriteLocalFile(state); }); });
        return Writer{state};

    } else if (uriKind == detail::UriKind::LocalPath || uriKind == detail::UriKind::FileUri) {
        const auto pathExp = detail::toLocalPath(uri);
        if (!pathExp.has_value()) {
            return std::unexpected(pathExp.error());
        }
        auto stateExp = makeState(pathExp.value());
        if (!stateExp.has_value()) {
            return std::unexpected(stateExp.error());
        }
        auto state = std::move(stateExp.value());
        gr::thread_pool::Manager::defaultIoPool()->execute([state]() mutable { detail::runPreparedWrite(state, [state]() mutable { return runWriteLocalFile(state); }); });
        return Writer{state};
    } else {
        return std::unexpected(gr::Error{std::format("Unsupported URI scheme for writeAsync(): {}", uri)});
    }
#endif
}

[[nodiscard]] inline std::expected<WriteResult, gr::Error> write(std::string_view uri, std::span<const std::uint8_t> data, const WriterConfig& config = {}) {
    if (const auto uriKind = detail::classifyUri(uri); uriKind == detail::UriKind::LocalPath || uriKind == detail::UriKind::FileUri) { // written in place, so also on the main WASM thread
        const auto prepareState = [&](std::string path) { return detail::makeWriterState(std::move(path), uri, data, config); };
        const auto writeInPlace = [](std::shared_ptr<WriterState> state) {
            detail::runPreparedWrite(state, [state] { return runWriteLocalFile(state); });
            return state->result;
        };
        return detail::toLocalPath(uri).and_then(prepareState).and_then(writeInPlace);
    }

#if __EMSCRIPTEN__
    // Do NOT block main WASM thread.
    if (emscripten_is_main_runtime_thread()) {
        return std::unexpected(gr::Error{"fileio::write() can not be called from main thread, it is not allowed to block main WASM thread"});
    }
#endif

    auto writerExp = writeAsync(uri, data, config);
    if (!writerExp.has_value()) {
        return std::unexpected(writerExp.error());
    }
    auto writer = std::move(writerExp.value());
    writer.wait();
    return writer.result();
}

} // namespace gr::algorithm::fileio
#endif // FILEIO_HPP
