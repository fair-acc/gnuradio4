#ifndef GNURADIO_FILEIO_WAV_BLOCKS_HPP
#define GNURADIO_FILEIO_WAV_BLOCKS_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/BlockingSync.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>
#include <gnuradio-4.0/fileio/FileIoTypes.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace gr::blocks::fileio {
namespace detail {

template<typename T>
concept WavSample = std::same_as<T, float> || std::same_as<T, std::int16_t>;

[[nodiscard]] inline std::uint16_t readLe16(std::span<const std::uint8_t> bytes) {
    const auto value = static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8U);
    return static_cast<std::uint16_t>(value);
}

[[nodiscard]] inline std::uint32_t readLe32(std::span<const std::uint8_t> bytes) { return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8U) | (static_cast<std::uint32_t>(bytes[2]) << 16U) | (static_cast<std::uint32_t>(bytes[3]) << 24U); }

[[nodiscard]] inline bool bytesEqual(std::span<const std::uint8_t> bytes, std::string_view text) { return bytes.size() == text.size() && std::equal(bytes.begin(), bytes.end(), text.begin(), text.end()); }

inline void writeLe16(std::uint8_t* dst, std::uint16_t value) {
    dst[0] = static_cast<std::uint8_t>(value & 0xFFU);
    dst[1] = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
}

inline void writeLe32(std::uint8_t* dst, std::uint32_t value) {
    dst[0] = static_cast<std::uint8_t>(value & 0xFFU);
    dst[1] = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
    dst[2] = static_cast<std::uint8_t>((value >> 16U) & 0xFFU);
    dst[3] = static_cast<std::uint8_t>((value >> 24U) & 0xFFU);
}

struct WavFormat {
    std::uint16_t formatTag     = 0U;
    std::uint16_t channels      = 0U;
    std::uint32_t sampleRate    = 0U;
    std::uint16_t blockAlign    = 0U;
    std::uint16_t bitsPerSample = 0U;

    [[nodiscard]] std::size_t bytesPerSample() const { return static_cast<std::size_t>(bitsPerSample) / 8U; }
};

inline std::expected<WavFormat, gr::Error> parseWavFmtChunk(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 16U) {
        return std::unexpected(gr::Error("WAV fmt chunk is too small"));
    }

    WavFormat  format;
    const auto rawFormatTag = readLe16(bytes.subspan(0U, 2U));
    format.channels         = readLe16(bytes.subspan(2U, 2U));
    format.sampleRate       = readLe32(bytes.subspan(4U, 4U));
    format.blockAlign       = readLe16(bytes.subspan(12U, 2U));
    format.bitsPerSample    = readLe16(bytes.subspan(14U, 2U));

    if (format.channels == 0U || format.sampleRate == 0U || format.bitsPerSample == 0U) {
        return std::unexpected(gr::Error("WAV fmt chunk is incomplete"));
    }
    if ((format.bitsPerSample % 8U) != 0U) {
        return std::unexpected(gr::Error("WAV bits_per_sample must be byte aligned"));
    }

    format.formatTag = rawFormatTag;
    if (rawFormatTag == 0xFFFEU) {
        if (bytes.size() < 40U) {
            return std::unexpected(gr::Error("WAV extensible fmt chunk is too small"));
        }
        format.formatTag = readLe16(bytes.subspan(24U, 2U));
    }

    const std::size_t expectedBlockAlign = static_cast<std::size_t>(format.channels) * format.bytesPerSample();
    if (format.blockAlign == 0U || static_cast<std::size_t>(format.blockAlign) != expectedBlockAlign) {
        return std::unexpected(gr::Error("WAV block_align does not match channels and bits_per_sample"));
    }

    const bool supportedPcm   = format.formatTag == 1U && (format.bitsPerSample == 8U || format.bitsPerSample == 16U || format.bitsPerSample == 24U || format.bitsPerSample == 32U);
    const bool supportedFloat = format.formatTag == 3U && format.bitsPerSample == 32U;
    if (!supportedPcm && !supportedFloat) {
        return std::unexpected(gr::Error(std::format("unsupported WAV format tag {} with {} bits per sample", format.formatTag, format.bitsPerSample)));
    }

    return format;
}

template<WavSample T>
[[nodiscard]] T convertNormalisedSample(double value) {
    const double clamped = std::clamp(value, -1.0, 1.0);
    if constexpr (std::same_as<T, float>) {
        return static_cast<float>(clamped);
    } else {
        if (clamped <= -1.0) {
            return std::numeric_limits<std::int16_t>::min();
        }
        const auto scaled = std::lround(clamped * static_cast<double>(std::numeric_limits<std::int16_t>::max()));
        return static_cast<std::int16_t>(std::clamp<long>(static_cast<long>(scaled), std::numeric_limits<std::int16_t>::min(), std::numeric_limits<std::int16_t>::max()));
    }
}

template<WavSample T>
[[nodiscard]] T decodeWavSample(std::span<const std::uint8_t> bytes, const WavFormat& format) {
    if constexpr (std::same_as<T, std::int16_t>) {
        if (format.formatTag == 1U && format.bitsPerSample == 16U) {
            return static_cast<std::int16_t>(readLe16(bytes.first(2U)));
        }
    }

    if (format.formatTag == 3U) {
        const float value = std::bit_cast<float>(readLe32(bytes.first(4U)));
        if constexpr (std::same_as<T, float>) { // IEEE float may exceed full scale, as WavSink<float> writes it
            return value;
        } else {
            return convertNormalisedSample<T>(static_cast<double>(value));
        }
    }

    double normalised = 0.0;
    if (format.bitsPerSample == 8U) {
        normalised = static_cast<double>(static_cast<int>(bytes[0]) - 128) / 128.0;
    } else if (format.bitsPerSample == 16U) {
        const auto signedValue = static_cast<std::int16_t>(readLe16(bytes.first(2U)));
        normalised             = static_cast<double>(signedValue) / 32768.0;
    } else if (format.bitsPerSample == 24U) {
        const auto   assembled   = static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8U) | (static_cast<std::uint32_t>(bytes[2]) << 16U);
        std::int32_t signedValue = static_cast<std::int32_t>(assembled);
        if ((bytes[2] & 0x80U) != 0U) {
            signedValue |= static_cast<std::int32_t>(0xFF00'0000U);
        }
        normalised = static_cast<double>(signedValue) / 8388608.0;
    } else if (format.bitsPerSample == 32U) {
        const auto signedValue = static_cast<std::int32_t>(readLe32(bytes.first(4U)));
        normalised             = static_cast<double>(signedValue) / 2147483648.0;
    }

    return convertNormalisedSample<T>(normalised);
}

inline constexpr float kFullScaleCount = 32767.f; // of a channel's range

/// RIFF/WAVE header as Microsoft's "Multimedia Programming Interface and Data Specifications 1.0" (1991) lays it out, with a `scal` chunk, which other readers skip,
/// holding per channel the physical value of one count unless `countScales` is empty;
/// from 4 GiB on RF64, as EBU Tech 3306 (2009) lays it out: `ds64` holds the sizes, in the place a smaller file keeps as `JUNK`
[[nodiscard]] inline std::vector<std::uint8_t> wavHeader(const WavFormat& format, std::span<const float> countScales, std::uint64_t dataBytes) {
    static_assert(std::endian::native == std::endian::little, "numbers are written as the host stores them, and WAV is little-endian");
    constexpr std::uint32_t   kSizeInDs64 = 0xFFFFFFFFU;
    const std::uint64_t       scalBytes   = countScales.empty() ? 0U : 8U + countScales.size_bytes();
    const std::uint64_t       riffBytes   = 4U + 36U + 24U + scalBytes + 8U + dataBytes; // `WAVE`, `JUNK` or `ds64`, `fmt `, `scal`, `data`
    const bool                isRf64      = riffBytes >= kSizeInDs64;
    std::vector<std::uint8_t> header;
    const auto                text   = [&header](std::string_view word) { header.append_range(word); };
    const auto                number = [&header](std::unsigned_integral auto value) { header.append_range(std::bit_cast<std::array<std::uint8_t, sizeof(value)>>(value)); };
    text(isRf64 ? "RF64" : "RIFF");
    number(isRf64 ? kSizeInDs64 : static_cast<std::uint32_t>(riffBytes));
    text("WAVE");
    text(isRf64 ? "ds64" : "JUNK");
    number(28U);
    number(riffBytes);
    number(dataBytes);
    number(dataBytes / format.blockAlign);
    number(0U); // no chunk but `data` has a 64-bit size
    text("fmt ");
    number(16U);
    number(format.formatTag);
    number(format.channels);
    number(format.sampleRate);
    number(format.sampleRate * std::uint32_t{format.blockAlign});
    number(format.blockAlign);
    number(format.bitsPerSample);
    if (!countScales.empty()) {
        text("scal");
        number(static_cast<std::uint32_t>(countScales.size_bytes()));
        for (const float countScale : countScales) {
            number(std::bit_cast<std::uint32_t>(countScale));
        }
    }
    text("data");
    number(isRf64 ? kSizeInDs64 : static_cast<std::uint32_t>(dataBytes));
    return header;
}

/// the count nearest `value`, within ±kFullScaleCount
[[nodiscard]] inline std::int16_t countOf(float value, float countScale) { return static_cast<std::int16_t>(std::lround(std::clamp(value / countScale, -kFullScaleCount, kFullScaleCount))); }

/// ±, the larger of |signal_min| and |signal_max| in `map`, else `previous`
[[nodiscard]] inline float rangeIn(const auto& map, float previous) {
    const std::string minKey(gr::tag::kSignalMin.key());
    const std::string maxKey(gr::tag::kSignalMax.key());
    if (!map.contains(minKey) && !map.contains(maxKey)) {
        return previous;
    }
    return std::max(std::abs(map.template value_or<float>(minKey, 0.f)), std::abs(map.template value_or<float>(maxKey, 0.f)));
}

/// the first recorded input that sends samples without a range (0), which ends a record press waiting for the ranges
[[nodiscard]] inline std::optional<std::size_t> unscaledSendingInput(std::span<const float> ranges, std::span<const std::size_t> available) {
    const auto inputs = std::views::iota(0UZ, ranges.size());
    const auto found  = std::ranges::find_if(inputs, [&](std::size_t c) { return ranges[c] == 0.f && available[c] > 0UZ; });
    return found == inputs.end() ? std::nullopt : std::optional(*found);
}

/// a prefix that names a file in the recording folder: no separator, not `.` or `..`
[[nodiscard]] inline bool isPlainFileName(std::string_view prefix) { return !prefix.empty() && prefix != "." && prefix != ".." && !std::ranges::contains(prefix, '/') && !std::ranges::contains(prefix, '\\'); }

/// `<folder>/<prefix>_<UTC time>.wav`, with `_2`, `_3` … before the extension while the name is taken
[[nodiscard]] inline std::filesystem::path recordingPath(const std::filesystem::path& folder, std::string_view prefix, std::chrono::system_clock::time_point at) {
    const std::string     stem = std::format("{}_{:%Y%m%dT%H%M%SZ}", prefix, std::chrono::floor<std::chrono::seconds>(at));
    std::filesystem::path path = folder / std::format("{}.wav", stem);
    std::error_code       error;
    for (std::size_t k = 2UZ; std::filesystem::exists(path, error); ++k) {
        path = folder / std::format("{}_{}.wav", stem, k);
    }
    return path;
}

/// the channels of one device, read in step: a channel silent for longer than kSilentAfter is not waited for, as the device may not use it
struct DeviceChannels {
    using TimePoint = std::chrono::steady_clock::time_point;

    static constexpr auto kSilentAfter = std::chrono::milliseconds(100); // above the gap between two deliveries of a device, below what the input buffers hold

    std::optional<TimePoint> lastDelivery; // of any channel
    std::optional<TimePoint> silentSince;  // the first call after `lastDelivery` that found no samples
    std::vector<TimePoint>   lastDeliveryOf;

    /// how many samples to read from every channel that has them, `available` counting them per channel
    [[nodiscard]] std::size_t samplesInStep(std::ranges::random_access_range auto&& available, TimePoint now) {
        lastDeliveryOf.resize(std::ranges::size(available));
        if (std::ranges::any_of(available, [](std::size_t count) { return count > 0UZ; })) {
            const bool resumes = !lastDelivery || (silentSince && now - *silentSince > kSilentAfter); // the device may use other channels now: all are awaited
            for (const auto& [count, last] : std::views::zip(available, lastDeliveryOf)) {
                last = resumes || count > 0UZ ? now : last;
            }
            lastDelivery = now;
            silentSince.reset();
        } else if (!silentSince) {
            silentSince = now;
        }
        const auto isAwaited = [now](const auto& countAndLast) { return now - std::get<1>(countAndLast) <= kSilentAfter; };
        auto       awaited   = std::views::zip(available, lastDeliveryOf) | std::views::filter(isAwaited) | std::views::keys;
        return awaited.empty() ? 0UZ : std::ranges::min(awaited);
    }
};

} // namespace detail

GR_REGISTER_BLOCK(gr::blocks::fileio::WavSource, [T], [ float, int16_t ])

template<detail::WavSample T>
struct WavSource : gr::Block<WavSource<T>>, gr::BlockingSync<WavSource<T>> {
    using Description = Doc<R""(Streams RIFF/WAVE audio from local paths or HTTP/HTTPS URLs.

Supported WAV encodings: PCM 8/16/24/32-bit, IEEE float 32-bit, interleaved multi-channel.
Compressed formats (ADPCM, mu-law, A-law, MP3-in-WAV) are not supported.
Each file's and each repeat's first sample carries a start tag; with a `trigger_name`, its `trigger_time` is the wall clock at the stream's first sample
plus the samples before it at the file's rate, so repeats are dated sample-exactly.
A file with a `scal` chunk, as WavSink writes it, is read by `WavSource<float>` as 16-bit counts times their channel's value of one count,
each channel's first sample tagged with its range in `signal_min` and `signal_max`; RF64 files (EBU Tech 3306) are read beyond 4 GiB.
In multi mode, a repeating source skips a file it cannot read, warning once per file, lists no `.part` file,
and, on an http(s) `uri`, lists the files `<folder>/index.txt` names.
A realtime source late by more than a second goes on from now instead of catching up.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kWave, gr::BlockShape::cylinder>;

    gr::PortOut<T> out;

    gr::Annotated<std::string, "uri", gr::Visible, gr::Doc<"Local file path or HTTP/HTTPS URL to a WAV file">>                  uri;
    gr::Annotated<Mode, "mode", gr::Visible, gr::Doc<"overwrite/append: single file, multi: read all matching files in order">> mode         = Mode::overwrite;
    gr::Annotated<bool, "repeat", gr::Doc<"true: restart after the last file; multi lists the folder again, waits if empty">>   repeat       = false;
    gr::Annotated<bool, "cache", gr::Doc<"true: keep each file read in memory, up to a limit, and replay it on repeat">>        cache        = false;
    gr::Annotated<gr::Size_t, "offset", gr::Visible, gr::Doc<"Skip this many samples at the start of each file's data chunk">>  offset       = 0U;
    gr::Annotated<gr::Size_t, "length", gr::Visible, gr::Doc<"Max samples to read per file (0 = read entire file)">>            length       = 0U;
    gr::TriggerName                                                                                                             trigger_name = std::string("WavSource::start");
    gr::SampleRate                                                                                                              sample_rate  = 0.f;
    gr::NumChannels                                                                                                             num_channels = 0U;

    gr::Annotated<bool, "realtime", gr::Doc<"pace the output at the file's sample rate on the wall clock">> realtime = false;

    GR_MAKE_REFLECTABLE(WavSource, out, uri, mode, repeat, cache, offset, length, trigger_name, sample_rate, num_channels, realtime);

    static constexpr std::size_t          kMaxHeaderBytes = 1024U * 1024U;
    static constexpr std::chrono::seconds kMaxCatchUp{1}; // a realtime source later than this goes on from now, so a replay held up keeps its pace

    [[nodiscard]] static gr::Error headerTooLong() { return gr::Error(std::format("WAV header exceeds {}MB", kMaxHeaderBytes >> 20U)); }

    struct DecodeResult {
        std::size_t samplesWritten{0U};
        std::size_t bytesConsumed{0U};
    };

    CachingReader                      _reader;
    std::vector<std::filesystem::path> _filesToRead;
    std::size_t                        _currentFileIndex{0U};
    bool                               _headerParsed{false};
    bool                               _readerFinalSeen{false};
    bool                               _readerActive{false};
    bool                               _failed{false};
    bool                               _playedSinceListing{false};
    detail::WavFormat                  _format{};
    std::size_t                        _dataBytesRemaining{0U};
    std::size_t                        _totalSamplesRead{0U};
    std::size_t                        _offsetBytesRemaining{0U};
    std::vector<std::uint8_t>          _headerBuffer;
    std::array<std::uint8_t, 4>        _partialSample{};
    std::size_t                        _partialSampleSize{0U};
    bool                               _formatTagPending{true};
    bool                               _pacingStarted{false};
    std::optional<std::uint64_t>       _originNs;               /// wall clock at the first sample since start() or the last change of rate or channel count
    std::size_t                        _samplesSinceOrigin{0U}; /// interleaved: a call may end mid-frame, a file only on a whole frame
    float                              _originRateHz{0.f};
    std::size_t                        _originChannels{1U};

    std::vector<float>                 _countScales;  // of the open file, per channel; empty: none or not applied
    std::vector<std::filesystem::path> _skippedFiles; // warned about once
    bool                               _readingIndex{false};

    std::chrono::steady_clock::time_point _lastListing{};

    using gr::Block<WavSource<T>>::Block;

    void resetFileState() {
        _reader.close();
        _headerParsed    = false;
        _readerFinalSeen = false;
        _readerActive    = false;
        _failed          = false;
        _format          = {};
        _headerBuffer.clear();
        _dataBytesRemaining   = 0U;
        _totalSamplesRead     = 0U;
        _offsetBytesRemaining = 0U;
        _partialSampleSize    = 0U;
        _formatTagPending     = true;
        _readingIndex         = false;
        _countScales.clear();
    }

    [[nodiscard]] gr::work::Status fail(std::string_view endpoint, gr::Error error) {
        _reader.close();
        _readerActive    = false;
        _readerFinalSeen = true;
        if (mode.value == Mode::multi && repeat) { // one bad recording does not end the replay of the others
            const std::filesystem::path failed = _readingIndex || _currentFileIndex == 0UZ ? std::filesystem::path(uri.value) : _filesToRead[_currentFileIndex - 1UZ];
            if (!std::ranges::contains(_skippedFiles, failed)) {
                gr::log::warning("{}: {} is skipped: {}", this->name.value, failed.string(), error.message);
                _skippedFiles.push_back(failed);
            }
            _readingIndex = false;
            return gr::work::Status::OK;
        }
        this->emitErrorMessage(endpoint, std::move(error));
        _failed = true;
        return gr::work::Status::ERROR;
    }

    [[nodiscard]] static constexpr bool catchesUp(std::chrono::nanoseconds late) noexcept { return late <= kMaxCatchUp; }

    void start() {
        _originNs.reset();
        _samplesSinceOrigin = 0U;
        _currentFileIndex   = 0U;
        sample_rate         = 0.f;
        num_channels        = 0U;
        _pacingStarted      = false;
        _filesToRead.clear();
        resetFileState();

        std::filesystem::path filePath(uri.value);
        if (mode.value != Mode::multi) {
            _filesToRead.push_back(filePath);
        } else if (gr::algorithm::fileio::detail::isHttpUri(uri.value)) {
            openIndex();
            return;
        } else if (std::filesystem::exists(filePath.parent_path())) {
            if (std::expected<void, gr::Error> listed = listFolder(); !listed) {
                std::ignore = fail("WavSource::start()", std::move(listed.error()));
                return;
            }
        }

        openNextFile();
    }

    void stop() { // may run while a worker is in processBulk(): start() resets the rest
        this->blockingSyncStop();
        _reader.cancel();
    }

    [[nodiscard]] gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        if (outSpan.empty()) {
            return gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }

        if (_failed) {
            outSpan.publish(0U);
            return gr::work::Status::ERROR;
        }
        if (!_readerActive) { // nothing to play at the last listing
            outSpan.publish(0U);
            if (!repeat || mode.value != Mode::multi) {
                return gr::work::Status::DONE;
            }
            return finishCurrentFile();
        }
        if (_readingIndex) {
            outSpan.publish(0U);
            return readIndex();
        }

        std::size_t                published = 0U;
        std::optional<gr::Error>   error;
        std::optional<std::size_t> requiredOutputSize;
        bool                       justParsedHeader = false;

        if (!_headerParsed) {
            _reader.poll(
                [&](const auto& res) {
                    if (res.isFinal) {
                        _readerFinalSeen = true;
                    }

                    if (res.requiredOutputSize) {
                        requiredOutputSize = res.requiredOutputSize;
                    }

                    if (!res.data) {
                        if (!res.requiredOutputSize) {
                            error = res.data.error();
                        }
                        return;
                    }

                    const auto chunk = res.data.value();
                    if (!chunk.empty()) {
                        _headerBuffer.insert(_headerBuffer.end(), chunk.begin(), chunk.end());
                    }
                },
                std::numeric_limits<std::size_t>::max(), false);

            if (error) {
                outSpan.publish(0U);
                return fail("WavSource::processBulk()", *error);
            }

            auto headerParsedExp = tryParseHeader();
            if (headerParsedExp && !*headerParsedExp && _headerBuffer.size() > kMaxHeaderBytes) {
                headerParsedExp = std::unexpected(headerTooLong());
            }
            if (!headerParsedExp) {
                outSpan.publish(0U);
                return fail("WavSource::processBulk()", headerParsedExp.error());
            }
            _headerParsed    = *headerParsedExp;
            justParsedHeader = _headerParsed;

            if (!_headerParsed && _readerFinalSeen && mode.value == Mode::multi && repeat) { // a file still being written joins at a later listing
                outSpan.publish(0U);
                return finishCurrentFile();
            }
            if (!_headerParsed && _readerFinalSeen) {
                outSpan.publish(0U);
                return fail("WavSource::processBulk()", gr::Error("WAV stream ended before data chunk"));
            }
        }

        const bool paced = realtime && _headerParsed;
        if (paced && !std::exchange(_pacingStarted, true)) {
            this->blockingSyncStart();
        }
        const std::size_t channels   = num_channels.value;
        const bool        dropsDelay = paced && !catchesUp(decltype(this->blockingSyncLastUpdateTime())::clock::now() - this->blockingSyncLastUpdateTime());
        const std::size_t budget     = paced ? this->syncSamples(outSpan.size() / channels, dropsDelay) * channels : outSpan.size();
        if (budget == 0UZ) {
            outSpan.publish(0U);
            return gr::work::Status::INSUFFICIENT_INPUT_ITEMS;
        }
        const auto output = std::span<T>(outSpan).first(budget);

        // skip offset bytes from the header buffer crossover
        if (_headerParsed && _offsetBytesRemaining > 0U && !_headerBuffer.empty()) {
            const std::size_t toSkip = std::min(_offsetBytesRemaining, _headerBuffer.size());
            _headerBuffer.erase(_headerBuffer.begin(), _headerBuffer.begin() + static_cast<std::ptrdiff_t>(toSkip));
            _offsetBytesRemaining -= toSkip;
        }

        if (_headerParsed && !_headerBuffer.empty() && published < output.size()) {
            const std::size_t bytesToDecode = std::min(_headerBuffer.size(), _dataBytesRemaining);

            if (bytesToDecode > 0U) {
                const auto decoded = decodeChunk(std::span<const std::uint8_t>(_headerBuffer).first(bytesToDecode), output.subspan(published));
                published += decoded.samplesWritten;

                if (decoded.bytesConsumed > 0U) {
                    _headerBuffer.erase(_headerBuffer.begin(), _headerBuffer.begin() + static_cast<std::ptrdiff_t>(decoded.bytesConsumed));
                }
            }

            if (_dataBytesRemaining == 0U && !_headerBuffer.empty()) {
                _headerBuffer.clear();
            }
        }

        if (_headerParsed && !justParsedHeader && _headerBuffer.empty() && published < output.size() && _dataBytesRemaining > 0U) {
            const std::size_t maxBytes = maxBytesForOutputSamples(output.size() - published);

            _reader.poll(
                [&](const auto& res) {
                    if (res.isFinal) {
                        _readerFinalSeen = true;
                    }

                    if (res.requiredOutputSize) {
                        requiredOutputSize = res.requiredOutputSize;
                    }

                    if (!res.data) {
                        if (!res.requiredOutputSize) {
                            error = res.data.error();
                        }
                        return;
                    }

                    const auto chunk = res.data.value();
                    if (!chunk.empty()) {
                        const auto toConsume = std::min(chunk.size(), _dataBytesRemaining);
                        const auto decoded   = decodeChunk(chunk.first(toConsume), output.subspan(published));
                        published += decoded.samplesWritten;

                        if (decoded.bytesConsumed < toConsume) {
                            const auto unconsumed = chunk.subspan(decoded.bytesConsumed, toConsume - decoded.bytesConsumed);
                            _headerBuffer.assign(unconsumed.begin(), unconsumed.end());
                        }
                    }
                },
                maxBytes, false);

            if (error) {
                outSpan.publish(0U);
                return fail("WavSource::processBulk()", *error);
            }
        }

        if (_readerFinalSeen) {
            if (_partialSampleSize > 0U) {
                outSpan.publish(0U);
                return fail("WavSource::processBulk()", gr::Error("WAV data ended mid-sample"));
            }
            if (_dataBytesRemaining > 0U && _headerBuffer.empty()) {
                outSpan.publish(0U);
                return fail("WavSource::processBulk()", gr::Error("WAV data chunk truncated"));
            }
        }

        if (_headerParsed && _dataBytesRemaining == 0U && _partialSampleSize > 0U) {
            outSpan.publish(0U);
            return fail("WavSource::processBulk()", gr::Error("WAV data ended mid-sample"));
        }

        if (published > 0U && _formatTagPending) {
            publishFormatTag(outSpan, 0U);
            _formatTagPending = false;
        }
        if (published > 0U && !_countScales.empty()) {
            publishRangeTags(outSpan, published);
        }

        outSpan.publish(published);
        _samplesSinceOrigin += published;
        _playedSinceListing = _playedSinceListing || published > 0U;

        if (requiredOutputSize && published == 0U) {
            return gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }

        const bool lengthExhausted = length.value != 0U && _totalSamplesRead >= static_cast<std::size_t>(length.value);
        if (_headerParsed && (_dataBytesRemaining == 0U || lengthExhausted)) {
            _reader.keepFile();
            return finishCurrentFile();
        }

        return gr::work::Status::OK;
    }

    void settingsChanged(const property_map& /*oldSettings*/, const property_map& newSettings) {
        constexpr std::array kInputSettings{"uri", "mode", "cache", "offset", "length"};
        if (std::ranges::any_of(kInputSettings, [&newSettings](std::string_view key) { return newSettings.contains(key); })) {
            _reader.forgetFiles();
        }
    }

private:
    void openNextFile() {
        if (_currentFileIndex >= _filesToRead.size()) {
            return;
        }
        resetFileState();

        gr::algorithm::fileio::ReaderConfig config{};
        config.chunkBytes          = std::max<std::size_t>(1U, out.bufferSize() * sizeof(T) / 4U);
        config.chunkAlignmentBytes = 1U;

        if (std::expected<void, gr::Error> opened = _reader.open(_filesToRead[_currentFileIndex++].string(), std::move(config), cache); !opened) {
            std::ignore = fail("WavSource::openNextFile()", std::move(opened.error()));
            return;
        }
        _readerActive = true;
    }

    [[nodiscard]] std::expected<void, gr::Error> listFolder() {
        _lastListing        = std::chrono::steady_clock::now();
        _playedSinceListing = false;
        return detail::getSortedFilesContaining(uri.value).transform([this](std::vector<std::filesystem::path> files) {
            std::erase_if(files, [](const std::filesystem::path& file) { return file.extension() == ".part"; }); // still being written
            _filesToRead = std::move(files);
            _reader.retainFiles(_filesToRead);
        });
    }

    void openIndex() { // a web folder lists nothing: `<folder>/index.txt` names its files, one per line
        resetFileState();
        _lastListing        = std::chrono::steady_clock::now();
        _playedSinceListing = false;
        const std::string index((std::filesystem::path(uri.value).parent_path() / "index.txt").string());
        if (std::expected<void, gr::Error> opened = _reader.open(index, gr::algorithm::fileio::ReaderConfig{}, false); !opened) {
            std::ignore = fail("WavSource::openIndex()", std::move(opened.error()));
            return;
        }
        _readerActive = true;
        _readingIndex = true;
    }

    [[nodiscard]] gr::work::Status readIndex() {
        std::optional<gr::Error> error;
        _reader.poll(
            [&](const auto& res) {
                _readerFinalSeen = _readerFinalSeen || res.isFinal;
                if (!res.data) {
                    if (!res.requiredOutputSize) {
                        error = res.data.error();
                    }
                    return;
                }
                _headerBuffer.append_range(res.data.value());
            },
            std::numeric_limits<std::size_t>::max(), false);
        if (error) {
            return fail("WavSource::readIndex()", *error);
        }
        if (!_readerFinalSeen) {
            return gr::work::Status::OK;
        }
        const std::filesystem::path listed(uri.value);
        const std::string           namePart = listed.filename().string();
        _filesToRead.clear();
        for (const auto line : std::string_view(reinterpret_cast<const char*>(_headerBuffer.data()), _headerBuffer.size()) | std::views::split('\n')) {
            const std::string_view name = std::string_view(line.begin(), line.end()).substr(0UZ, std::string_view(line.begin(), line.end()).find_last_not_of(" \t\r") + 1UZ);
            if (name.ends_with(".wav") && name.contains(namePart)) {
                _filesToRead.push_back(listed.parent_path() / name);
            }
        }
        std::ranges::sort(_filesToRead);
        _reader.close();
        _readerActive     = false;
        _currentFileIndex = 0UZ;
        openNextFile();
        return gr::work::Status::OK;
    }

    [[nodiscard]] gr::work::Status finishCurrentFile() {
        _reader.close();
        _readerActive = false;
        if (_currentFileIndex >= _filesToRead.size()) {
            if (!repeat) {
                return gr::work::Status::DONE;
            }
            if (mode.value == Mode::multi) {
                if (!_playedSinceListing && std::chrono::steady_clock::now() - _lastListing < kFolderRelistPeriod) {
                    return gr::work::Status::OK;
                }
                if (gr::algorithm::fileio::detail::isHttpUri(uri.value)) {
                    openIndex();
                    return gr::work::Status::OK;
                }
                if (std::expected<void, gr::Error> listed = listFolder(); !listed) {
                    return fail("WavSource::processBulk()", std::move(listed.error()));
                }
            }
            _currentFileIndex = 0U;
        }
        openNextFile();
        return gr::work::Status::OK;
    }

    [[nodiscard]] std::expected<bool, gr::Error> tryParseHeader() {
        const auto bytes = std::span<const std::uint8_t>(_headerBuffer);

        if (bytes.size() < 12U) {
            return false;
        }

        if (!(detail::bytesEqual(bytes.subspan(0U, 4U), "RIFF") || detail::bytesEqual(bytes.subspan(0U, 4U), "RF64")) || !detail::bytesEqual(bytes.subspan(8U, 4U), "WAVE")) {
            return std::unexpected(gr::Error("Not a valid WAVE file"));
        }

        std::size_t   pos           = 12U;
        bool          haveFmt       = false;
        std::uint64_t rf64DataBytes = 0U;

        while (pos + 8U <= bytes.size()) {
            const auto chunkId   = bytes.subspan(pos, 4U);
            const auto chunkSize = static_cast<std::size_t>(detail::readLe32(bytes.subspan(pos + 4U, 4U)));
            pos += 8U;

            if (detail::bytesEqual(chunkId, "data")) {
                if (pos > kMaxHeaderBytes) {
                    return std::unexpected(headerTooLong());
                }
                if (!haveFmt) {
                    return std::unexpected(gr::Error("WAV data chunk before fmt chunk"));
                }
                const std::uint64_t dataBytes = chunkSize == 0xFFFFFFFFU ? rf64DataBytes : chunkSize; // EBU Tech 3306: a size of -1 is in `ds64`
                if ((dataBytes % _format.blockAlign) != 0U) {
                    return std::unexpected(gr::Error("WAV data chunk size is not a multiple of block_align"));
                }
                if (!_countScales.empty() && (_countScales.size() != _format.channels || !std::ranges::all_of(_countScales, [](float countScale) { return std::isfinite(countScale) && countScale > 0.f; }))) {
                    return std::unexpected(gr::Error("WAV scal chunk holds no positive value of one count per channel"));
                }
                if (!std::same_as<T, float> || _format.formatTag != 1U || _format.bitsPerSample != 16U) {
                    _countScales.clear(); // a value of one count applies to 16-bit counts read as values
                }
                _dataBytesRemaining = static_cast<std::size_t>(std::min<std::uint64_t>(dataBytes, std::numeric_limits<std::size_t>::max()));

                // apply sample offset
                const std::size_t offsetBytes = static_cast<std::size_t>(offset.value) * _format.bytesPerSample();
                if (offsetBytes > 0U && offsetBytes < _dataBytesRemaining) {
                    _offsetBytesRemaining = offsetBytes;
                    _dataBytesRemaining -= offsetBytes;
                } else if (offsetBytes >= _dataBytesRemaining) {
                    _dataBytesRemaining = 0U;
                }

                // apply length limit
                if (length.value != 0U) {
                    const std::size_t maxBytes = static_cast<std::size_t>(length.value) * _format.bytesPerSample();
                    _dataBytesRemaining        = std::min(_dataBytesRemaining, maxBytes);
                }

                if (pos < bytes.size()) {
                    std::vector<std::uint8_t> crossover(bytes.begin() + static_cast<std::ptrdiff_t>(pos), bytes.end());
                    _headerBuffer = std::move(crossover);
                } else {
                    _headerBuffer.clear();
                }

                return true;
            }

            const std::size_t paddedSize = chunkSize + (chunkSize & 1U);
            if (pos + paddedSize > bytes.size()) {
                return false;
            }

            if (detail::bytesEqual(chunkId, "fmt ")) {
                auto fmtExp = detail::parseWavFmtChunk(bytes.subspan(pos, chunkSize));
                if (!fmtExp) {
                    return std::unexpected(fmtExp.error());
                }
                _format      = fmtExp.value();
                sample_rate  = static_cast<float>(_format.sampleRate);
                num_channels = static_cast<gr::Size_t>(_format.channels);
                haveFmt      = true;
            } else if (detail::bytesEqual(chunkId, "ds64") && chunkSize >= 16U) {
                rf64DataBytes = std::uint64_t{detail::readLe32(bytes.subspan(pos + 12U, 4U))} << 32U | detail::readLe32(bytes.subspan(pos + 8U, 4U));
            } else if (detail::bytesEqual(chunkId, "scal")) {
                _countScales = std::views::iota(0UZ, chunkSize / 4U) | std::views::transform([&](std::size_t c) { return std::bit_cast<float>(detail::readLe32(bytes.subspan(pos + 4U * c, 4U))); }) | std::ranges::to<std::vector>();
            }

            pos += paddedSize;
        }

        return false;
    }

    [[nodiscard]] DecodeResult decodeChunk(std::span<const std::uint8_t> bytes, std::span<T> output) {
        DecodeResult result{};
        if (bytes.empty() || output.empty()) {
            return result;
        }

        const std::size_t bytesPerSample = _format.bytesPerSample();
        if (bytesPerSample == 0U) {
            return result;
        }

        std::size_t pos        = 0U;
        const auto  decodeNext = [this](std::span<const std::uint8_t> sampleBytes) -> T {
            const std::size_t inFile = static_cast<std::size_t>(offset.value) + _totalSamplesRead++;
            if constexpr (std::same_as<T, float>) {
                if (!_countScales.empty()) {
                    return static_cast<float>(static_cast<std::int16_t>(detail::readLe16(sampleBytes))) * _countScales[inFile % _countScales.size()];
                }
            }
            return detail::decodeWavSample<T>(sampleBytes, _format);
        };

        if (_partialSampleSize > 0U) {
            const std::size_t needed    = bytesPerSample - _partialSampleSize;
            const std::size_t available = std::min(needed, bytes.size());

            std::copy_n(bytes.begin(), static_cast<std::ptrdiff_t>(available), _partialSample.begin() + static_cast<std::ptrdiff_t>(_partialSampleSize));
            _partialSampleSize += available;
            pos += available;
            result.bytesConsumed += available;
            _dataBytesRemaining -= available;

            if (_partialSampleSize == bytesPerSample) {
                output[result.samplesWritten++] = decodeNext(std::span(_partialSample).first(bytesPerSample));
                _partialSampleSize              = 0U;
            } else {
                return result;
            }
        }

        const std::size_t maxSamples = std::min(output.size() - result.samplesWritten, (bytes.size() - pos) / bytesPerSample);
        for (std::size_t i = 0U; i < maxSamples; ++i) {
            output[result.samplesWritten++] = decodeNext(bytes.subspan(pos, bytesPerSample));
            pos += bytesPerSample;
            result.bytesConsumed += bytesPerSample;
            _dataBytesRemaining -= bytesPerSample;
        }

        const std::size_t remaining = bytes.size() - pos;
        if (remaining > 0U && remaining < bytesPerSample) {
            std::copy_n(bytes.begin() + static_cast<std::ptrdiff_t>(pos), static_cast<std::ptrdiff_t>(remaining), _partialSample.begin());
            _partialSampleSize = remaining;
            result.bytesConsumed += remaining;
            _dataBytesRemaining -= remaining;
        }

        return result;
    }

    [[nodiscard]] std::size_t maxBytesForOutputSamples(std::size_t samples) const {
        const std::size_t bytesPerSample = _format.bytesPerSample();
        if (bytesPerSample == 0U || samples == 0U) {
            return 0U;
        }

        std::size_t maxBytes = samples * bytesPerSample;
        if (_partialSampleSize > 0U) {
            maxBytes -= _partialSampleSize;
        }
        return maxBytes;
    }

    [[nodiscard]] std::uint64_t timeOfNextSample() {
        const auto        sinceOriginNs = [&] { return static_cast<std::uint64_t>(std::llround(static_cast<double>(_samplesSinceOrigin) / static_cast<double>(_originChannels) * 1e9 / static_cast<double>(_originRateHz))); };
        const std::size_t channels      = std::max<std::size_t>(1UZ, num_channels.value);
        if (_originNs && _originRateHz == sample_rate.value && _originChannels == channels) {
            return *_originNs + sinceOriginNs();
        }
        const auto wallClockNs = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
        _originNs              = _originNs ? *_originNs + sinceOriginNs() : wallClockNs;
        _originRateHz          = sample_rate.value;
        _originChannels        = channels;
        _samplesSinceOrigin    = 0U;
        return *_originNs;
    }

    void publishFormatTag(gr::OutputSpanLike auto& outSpan, std::size_t tagOffset) {
        auto tagMap = property_map{};
        gr::tag::put(tagMap, gr::tag::kSampleRate, sample_rate.value);
        gr::tag::put(tagMap, gr::tag::kNumChannels, num_channels.value);
        gr::tag::put(tagMap, gr::tag::kSignalName, uri.value);
        if (!trigger_name.value.empty()) {
            gr::tag::put(tagMap, gr::tag::kTriggerName, trigger_name.value);
            gr::tag::put(tagMap, gr::tag::kTriggerTime, timeOfNextSample());
            gr::tag::put(tagMap, gr::tag::kTriggerOffset, 0.f);
        }
        outSpan.publishTag(std::move(tagMap), tagOffset);
    }

    void publishRangeTags(gr::OutputSpanLike auto& outSpan, std::size_t published) {
        const std::size_t nChannels    = _countScales.size();
        const std::size_t before       = _totalSamplesRead - published; // of this file
        const std::size_t firstChannel = static_cast<std::size_t>(offset.value) % nChannels;
        for (std::size_t channel = 0UZ; channel < nChannels; ++channel) {
            const std::size_t firstOfChannel = (channel + nChannels - firstChannel) % nChannels;
            if (firstOfChannel < before || firstOfChannel >= before + published) {
                continue;
            }
            const float range  = _countScales[channel] * detail::kFullScaleCount;
            auto        tagMap = property_map{};
            gr::tag::put(tagMap, gr::tag::kSignalMin, -range);
            gr::tag::put(tagMap, gr::tag::kSignalMax, range);
            outSpan.publishTag(std::move(tagMap), firstOfChannel - before);
        }
    }
};

static_assert(gr::BlockLike<WavSource<float>>);

GR_REGISTER_BLOCK(gr::blocks::fileio::WavSink, [T], [ float, int16_t ])

template<detail::WavSample T>
struct WavSink : gr::Block<WavSink<T>, gr::NoTagPropagation> {
    using Description = Doc<R""(Records its first `num_channels` inputs to a WAV file, interleaved, from 4 GiB on as RF64 (EBU Tech 3306).

- `record` set true starts the file `<folder>/<file_prefix>_<UTC time>.wav`, for `duration` seconds or until `finish` is set true;
- `WavSink<float>` stores 16-bit counts once every recorded input announced its range in `signal_min` and `signal_max`, a channel's count being its range over 32767, kept in the file's `scal` chunk,
  and IEEE float32 when an input sends samples before its range; `WavSink<int16_t>` stores its samples as counts;
- an input's `sample_rate` tag replaces the setting, and a changed one ends the file;
- the file is named `<…>.part` until closed, and not kept when nothing arrived;
- `recording` is true meanwhile, `last_file` names the file.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kWave, gr::BlockShape::cylinder>;

    std::vector<gr::PortIn<T, gr::Async>> inputs = std::vector<gr::PortIn<T, gr::Async>>(1UZ);

    gr::Annotated<gr::Size_t, "channels", gr::Visible, gr::Doc<"the first inputs recorded">, gr::Limits<1U, 65535U>> num_channels = 1U;
    gr::Annotated<double, "duration", gr::Visible, gr::Unit<"s">, gr::Limits<0.001, 1e6>>                            duration     = 10.;
    gr::Annotated<std::string, "file prefix", gr::Visible>                                                           file_prefix  = std::string("recording");
    gr::Annotated<std::string, "folder", gr::Doc<"created when missing">>                                            folder       = std::string("recordings");
    gr::SampleRate                                                                                                   sample_rate  = 48000.f;
    gr::Annotated<bool, "record", gr::Doc<"true starts a new file, unless one is being written">>                    record       = false;
    gr::Annotated<bool, "finish", gr::Doc<"true ends the file being written, keeping it">>                           finish       = false;
    gr::Annotated<bool, "recording", gr::Doc<"written by the block: a file is being written">>                       recording    = false;
    gr::Annotated<std::string, "last file", gr::Doc<"written by the block: the file written last or now">>           last_file;

    GR_MAKE_REFLECTABLE(WavSink, inputs, num_channels, duration, file_prefix, folder, sample_rate, record, finish, recording, last_file);

    std::ofstream             _file;
    detail::WavFormat         _format{};    // of the open file
    std::vector<float>        _countScales; // of the open file, per channel; empty: samples stored as they arrive
    std::uint64_t             _framesLeft   = 0U;
    std::uint64_t             _framesInFile = 0U;
    std::vector<float>        _ranges; // per input, from its latest `signal_min` and `signal_max`; 0: none seen
    std::vector<std::uint8_t> _interleaved;
    bool                      _recordPending = false; // pressed before the recorded inputs sent their range
    detail::DeviceChannels    _inputsInStep;

    void stop() {
        closeFile();
        recording      = false;
        _recordPending = false;
        _inputsInStep  = {};
    }

    template<gr::InputSpanLike TInSpan>
    gr::work::Status processBulk(std::span<TInSpan>& ins) {
        _ranges.resize(ins.size(), 0.f);
        const std::size_t recorded     = _file.is_open() ? _format.channels : std::min<std::size_t>(num_channels.value, ins.size()); // a changed `num_channels` counts from the next file on
        const auto        available    = ins | std::views::transform([](const auto& in) { return in.size(); });
        std::size_t       framesAtRate = std::numeric_limits<std::size_t>::max();
        for (std::size_t c = 0UZ; c < ins.size(); ++c) {
            for (const gr::Tag& tag : ins[c].rawTags()) {
                const float rate = tag.map.template value_or<float>(std::string(gr::tag::kSampleRate.key()), sample_rate.value); // GR4 applies no tags of asynchronous inputs
                if (c < recorded && rate != sample_rate.value) {
                    if (tag.index > ins[c].streamIndex) {
                        framesAtRate = std::min(framesAtRate, tag.index - ins[c].streamIndex); // the next call starts at the tag
                    } else {
                        if (_file.is_open()) {
                            gr::log::warning("{}: the sample rate changed from {} to {} Hz, which ends {}", this->name.value, sample_rate.value, rate, last_file.value);
                            closeFile();
                        }
                        sample_rate = rate;
                        std::ignore = this->settings().setStaged({{"sample_rate", rate}, {"recording", _recordPending}});
                    }
                }
                _ranges[c] = detail::rangeIn(tag.map, _ranges[c]);
            }
        }
        if (_recordPending) {
            const std::span<const float> ranges        = recordedRanges();
            const bool                   ranged        = !std::ranges::contains(ranges, 0.f);
            const bool                   sendsUnranged = detail::unscaledSendingInput(ranges, available | std::ranges::to<std::vector>()).has_value();
            if (ranged || sendsUnranged) {
                _recordPending = false;
                if (!openFile(ranged && std::same_as<T, float> ? ranges : std::span<const float>{})) [[unlikely]] {
                    std::ignore = this->settings().setStaged({{"recording", false}}); // staged: applied settings reach the UI, a member written here would not
                }
            }
        }
        std::size_t frames = std::min(_inputsInStep.samplesInStep(available, std::chrono::steady_clock::now()), framesAtRate);
        if (_file.is_open()) {
            frames                      = static_cast<std::size_t>(std::min<std::uint64_t>(std::min(frames, std::ranges::min(available | std::views::take(recorded))), _framesLeft));
            const std::size_t nChannels = _format.channels;
            for (std::size_t c = 0UZ; c < nChannels; ++c) {
                for (const gr::Tag& tag : ins[c].rawTags()) {
                    const std::size_t dropped = tag.map.template value_or<gr::Size_t>(std::string(gr::tag::kNDroppedSamples.key()), gr::Size_t{0U});
                    if (dropped > 0UZ && tag.index >= ins[c].streamIndex && tag.index < ins[c].streamIndex + frames) [[unlikely]] {
                        gr::log::warning("{}: input {} lost {} samples before sample {} of {}: the recording is not continuous there", this->name.value, c, dropped, _framesInFile + tag.index - ins[c].streamIndex, last_file.value);
                    }
                }
            }
            _interleaved.resize(frames * _format.blockAlign);
            const auto interleave = [&](auto stored) {
                for (std::size_t c = 0UZ; c < nChannels; ++c) {
                    for (std::size_t i = 0UZ; i < frames; ++i) {
                        const auto sample = stored(ins[c][i], c);
                        std::memcpy(_interleaved.data() + (i * nChannels + c) * sizeof(sample), &sample, sizeof(sample));
                    }
                }
            };
            if (_countScales.empty()) {
                interleave([](T sample, std::size_t) { return sample; });
            } else {
                interleave([this](T sample, std::size_t c) { return detail::countOf(static_cast<float>(sample), _countScales[c]); });
            }
            _file.write(reinterpret_cast<const char*>(_interleaved.data()), static_cast<std::streamsize>(_interleaved.size()));
            if (_file) {
                _framesLeft -= frames;
                _framesInFile += frames;
            } else [[unlikely]] {
                gr::log::error("{}: {} cannot be written beyond {} samples a channel, is the disk full? The recording ends there", this->name.value, last_file.value, _framesInFile);
                _file.clear();
                _framesLeft = 0U;
            }
            if (_framesLeft == 0U) {
                closeFile();
                std::ignore = this->settings().setStaged({{"recording", false}});
            }
        }
        for (std::size_t c = 0UZ; c < ins.size(); ++c) {
            std::ignore = ins[c].consume(std::min(frames, ins[c].size()));
        }
        return gr::work::Status::OK;
    }

    std::expected<void, gr::Error> settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& newSettings) {
        if (!detail::isPlainFileName(file_prefix.value)) {
            return std::unexpected(gr::Error(std::format("file_prefix '{}' must name a file in the folder: no separator, not . or ..", file_prefix.value)));
        }
        if (newSettings.contains("record") && record.value) {
            record = false;
            if (!_file.is_open()) {
                const std::span<const float> ranges = recordedRanges();
                _recordPending                      = !std::same_as<T, float> || std::ranges::contains(ranges, 0.f); // a WavSink<int16_t> waits for its first samples, which bring their rate
                recording                           = _recordPending || openFile(ranges);                            // a press waiting shows as recording
            }
        }
        if (newSettings.contains("finish") && finish.value) {
            finish         = false;
            recording      = false;
            _recordPending = false;
            closeFile();
        }
        return {};
    }

    [[nodiscard]] std::span<const float> recordedRanges() {
        _ranges.resize(inputs.size(), 0.f);
        return std::span(_ranges).first(std::min<std::size_t>(num_channels.value, inputs.size()));
    }

    /// `ranges` empty: the samples are stored as they arrive
    [[nodiscard]] bool openFile(std::span<const float> ranges) {
        static_assert(std::endian::native == std::endian::little, "samples are written as the host stores them, and WAV is little-endian");
        std::error_code error;
        std::filesystem::create_directories(folder.value, error);
        const std::filesystem::path path = detail::recordingPath(folder.value, file_prefix.value, std::chrono::system_clock::now());
        _file.rdbuf()->pubsetbuf(nullptr, 0);                                                                   // a full disk shows at the write it refuses
        _file.open(std::filesystem::path(path).replace_extension(".part"), std::ios::binary | std::ios::trunc); // without ".wav" in its name, which a WavSource listing a folder would match
        if (!_file.is_open()) [[unlikely]] {
            gr::log::error("{}: cannot write {}: {}", this->name.value, path.string(), error ? error.message() : "open failed");
            return false;
        }
        const bool          storesFloats       = std::same_as<T, float> && ranges.empty();
        const auto          nChannels          = static_cast<std::uint16_t>(std::min<std::size_t>(num_channels.value, inputs.size()));
        const std::uint16_t bytes              = storesFloats ? 4U : 2U;
        _format                                = detail::WavFormat{.formatTag = storesFloats ? std::uint16_t{3U} : std::uint16_t{1U}, .channels = nChannels, .sampleRate = static_cast<std::uint32_t>(sample_rate.value), .blockAlign = static_cast<std::uint16_t>(nChannels * bytes), .bitsPerSample = static_cast<std::uint16_t>(8U * bytes)};
        _countScales                           = ranges | std::views::transform([](float range) { return range / detail::kFullScaleCount; }) | std::ranges::to<std::vector>();
        _framesLeft                            = static_cast<std::uint64_t>(duration.value * static_cast<double>(sample_rate.value));
        _framesInFile                          = 0U;
        const std::vector<std::uint8_t> header = detail::wavHeader(_format, _countScales, 0U);
        _file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        last_file = path.string();
        return true;
    }

    void closeFile() {
        if (!_file.is_open()) {
            return;
        }
        const std::vector<std::uint8_t> header = detail::wavHeader(_format, _countScales, _framesInFile * _format.blockAlign);
        _file.seekp(0);
        _file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        _file.close();
        const std::filesystem::path partial = std::filesystem::path(last_file.value).replace_extension(".part");
        std::error_code             error;
        if (_framesInFile == 0U) {
            gr::log::warning("{}: nothing arrived to record, {} is not kept", this->name.value, last_file.value);
            std::filesystem::remove(partial, error);
            last_file = std::string();
            return;
        }
        std::filesystem::rename(partial, last_file.value, error);
        if (error) [[unlikely]] {
            gr::log::error("{}: cannot rename {} to {}: {}", this->name.value, partial.string(), last_file.value, error.message());
        }
    }
};

static_assert(gr::BlockLike<WavSink<float>>);

} // namespace gr::blocks::fileio

#endif
