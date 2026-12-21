#ifndef GNURADIO_HTTP_BLOCK_HPP
#define GNURADIO_HTTP_BLOCK_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>

#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#ifdef __GNUC__
#pragma GCC diagnostic push
#ifndef __clang__
#pragma GCC diagnostic ignored "-Wuseless-cast"
#endif
#pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
#include <magic_enum.hpp>
#include <magic_enum_utility.hpp>
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

using namespace gr;

namespace gr::http {

namespace fileio = gr::algorithm::fileio;

enum class SourceMode : char {
    GET       = 1,
    SUBSCRIBE = 2,
};

GR_REGISTER_BLOCK(gr::http::HttpSource)
struct HttpSource : Block<HttpSource> {
    using Description = Doc<R""(
Read data from an HTTP endpoint.

GET reads one response.
SUBSCRIBE keeps polling and publishes each new response.

Each output item is a PMT map with:
- status: HTTP status code
- raw-data: response body bytes
- mime-type: response content type

Internally this uses FileIo.
)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kHttp, gr::BlockShape::source>;

    PortOut<gr::property_map> out;

    gr::Annotated<std::string, "URI">                                                                                              url;
    gr::Annotated<gr::http::SourceMode, "type", gr::Doc<"GET, SUBSCRIBE">>                                                         type                   = gr::http::SourceMode::GET;
    gr::Annotated<gr::Size_t, "chunk_bytes", gr::Doc<"Chunk size in bytes, 0 = no limits">>                                        chunk_bytes            = 0U;
    gr::Annotated<fileio::CompressionMode, "compression", gr::Doc<"automatic: decompress .gz, none: raw, gzip: force decompress">> compression            = fileio::CompressionMode::automatic;
    gr::Annotated<gr::Size_t, "max_decompressed_bytes", gr::Doc<"gzip decoded size limit">>                                        max_decompressed_bytes = gr::compression::kDefaultMaxDecompressedSize;

    GR_MAKE_REFLECTABLE(HttpSource, out, url, type, chunk_bytes, compression, max_decompressed_bytes);

    fileio::Reader _reader;
    bool           _emscriptenRunOnMainThread = true; // used in Emscripten unit-tests only

    ~HttpSource() {
        // cancel before ~Block() runs — derived members are destroyed before the CRTP base destructor
        _reader.cancel();
        if (lifecycle::isActive(this->state())) {
            std::ignore = this->changeStateTo(lifecycle::State::REQUESTED_STOP);
            std::ignore = this->changeStateTo(lifecycle::State::STOPPED);
        }
    }

    [[nodiscard]] static gr::property_map makeResultValue(std::span<const std::uint8_t> rawData, int status = 200, std::string_view mimeType = "text/plain") {
        gr::property_map result;
        result.insert_or_assign(std::string_view{"mime-type"}, std::string(mimeType));
        result.insert_or_assign(std::string_view{"status"}, status);
        result.insert_or_assign(std::string_view{"raw-data"}, gr::Tensor<std::uint8_t>(rawData.begin(), rawData.end()));
        return result;
    }

    [[nodiscard]] fileio::ReaderConfig readerConfig() const {
        fileio::ReaderConfig config;
        if (chunk_bytes.value != 0U) {
            config.chunkBytes = static_cast<std::size_t>(chunk_bytes.value);
        }
        config.longPolling               = type.value == SourceMode::SUBSCRIBE;
        config.compression               = compression.value;
        config.maxDecompressedBytes      = static_cast<std::size_t>(max_decompressed_bytes.value);
        config.emscriptenRunOnMainThread = _emscriptenRunOnMainThread;
        return config;
    }

    [[nodiscard]] std::expected<void, gr::Error> openReader() {
        auto readerExp = fileio::readAsync(url.value, readerConfig());
        if (!readerExp.has_value()) {
            return std::unexpected(std::move(readerExp.error()));
        }
        _reader.cancel();
        _reader = std::move(*readerExp);
        return {};
    }

    std::expected<void, gr::Error> start() { return openReader(); }

    void stop() { _reader.cancel(); }

    std::expected<void, gr::Error> settingsChanged(const property_map& oldSettings, const property_map& newSettings) {
        if (lifecycle::isActive(this->state()) && (gr::settings::changesValue(oldSettings, newSettings, "url") || gr::settings::changesValue(oldSettings, newSettings, "type") || gr::settings::changesValue(oldSettings, newSettings, "chunk_bytes") || gr::settings::changesValue(oldSettings, newSettings, "compression") || gr::settings::changesValue(oldSettings, newSettings, "max_decompressed_bytes"))) {
            return openReader();
        }
        return {};
    }

    [[nodiscard]] work::Status processBulk(OutputSpanLike auto& outSpan) {
        if (outSpan.empty()) {
            return work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }

        bool                            finished = false;
        std::optional<gr::property_map> result;
        std::optional<gr::Error>        error;
        std::size_t                     nSamplesToPublish = 0U;

        _reader.poll(
            [&](const auto& res) {
                finished = res.isFinal;

                if (res.data.has_value()) {
                    const auto bytes = res.data.value();
                    if (!bytes.empty()) {
                        result            = makeResultValue(bytes);
                        nSamplesToPublish = 1U;
                    }
                    return;
                }
                error = res.data.error();
            },
            std::numeric_limits<std::size_t>::max(), false);

        if (error.has_value()) {
            outSpan.publish(0UZ);
            this->emitErrorMessage("processBulk()", std::move(*error));
            return work::Status::ERROR;
        }
        if (result.has_value()) {
            outSpan[0] = std::move(*result);
        }
        outSpan.publish(nSamplesToPublish);
        if (finished) {
            return work::Status::DONE;
        }
        return work::Status::OK;
    }
};

GR_REGISTER_BLOCK(gr::http::HttpSink)
struct HttpSink : Block<HttpSink> {
    using Description = Doc<R""(
Send incoming bytes to an HTTP endpoint with POST.

Each input chunk is sent as one POST request.
Use content_type to set the Content-Type header.

Internally this uses FileIo.
)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kHttp, gr::BlockShape::sink>;

    PortIn<std::uint8_t> in;

    gr::Annotated<std::string, "URI">                                                                                                              url;
    gr::Annotated<std::string, "content_type", gr::Doc<"HTTP Content-Type header">>                                                                content_type      = "application/octet-stream";
    gr::Annotated<fileio::CompressionMode, "compression", gr::Doc<"automatic/none: post raw, gzip: compress (a .gz URL alone does not compress)">> compression       = fileio::CompressionMode::automatic;
    gr::Annotated<gr::compression::CompressionLevel, "compression_level", gr::Doc<"gzip compression level">>                                       compression_level = gr::compression::CompressionLevel::balanced;

    GR_MAKE_REFLECTABLE(HttpSink, in, url, content_type, compression, compression_level);

    std::optional<fileio::Writer> _writer;
    bool                          _emscriptenRunOnMainThread = true; // used in Emscripten unit-tests only

    ~HttpSink() {
        if (_writer.has_value()) {
            _writer->cancel();
        }
        if (lifecycle::isActive(this->state())) {
            std::ignore = this->changeStateTo(lifecycle::State::REQUESTED_STOP);
            std::ignore = this->changeStateTo(lifecycle::State::STOPPED);
        }
    }

    [[nodiscard]] fileio::WriterConfig writerConfig() const {
        fileio::WriterConfig config;
        if (!content_type.value.empty()) {
            config.httpHeaders.emplace("Content-Type", content_type.value);
        }
        config.compression               = compression.value;
        config.compressionLevel          = compression_level.value;
        config.emscriptenRunOnMainThread = _emscriptenRunOnMainThread;
        return config;
    }

    void start() { _writer.reset(); }

    void stop() {
        if (_writer.has_value()) {
            _writer->cancel();
        }
    }

    [[nodiscard]] work::Status processBulk(InputSpanLike auto& inSpan) {
        if (inSpan.empty()) {
            return work::Status::INSUFFICIENT_INPUT_ITEMS;
        }

        if (_writer.has_value()) {
            if (!_writer->finished()) {
                return work::Status::OK;
            }

            auto writeResultExp = _writer->result();
            _writer.reset();
            if (!writeResultExp.has_value()) {
                this->emitErrorMessage("processBulk()", std::move(writeResultExp.error()));
                return work::Status::ERROR;
            }
        }

        auto bytes     = std::span<const std::uint8_t>(inSpan.data(), inSpan.size());
        auto writerExp = fileio::writeAsync(url.value, bytes, writerConfig());
        if (!writerExp.has_value()) {
            this->emitErrorMessage("processBulk()", std::move(writerExp.error()));
            return work::Status::ERROR;
        }
        _writer = std::move(*writerExp);

        return work::Status::OK;
    }
};

} // namespace gr::http

#endif // GNURADIO_HTTP_BLOCK_HPP
