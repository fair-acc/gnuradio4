#ifndef BASICFILEIO_HPP
#define BASICFILEIO_HPP

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>
#include <gnuradio-4.0/fileio/FileIoTypes.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <magic_enum.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <complex>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace gr::blocks::fileio {

namespace detail {

[[maybe_unused]] inline std::vector<std::string> deleteFilesContaining(const std::string& fileName) {
    const std::filesystem::path filePath(fileName);
    const std::string           namePart = filePath.filename().string();
    std::vector<std::string>    deletedFiles;
    std::error_code             failure;
    for (auto entry = std::filesystem::directory_iterator(filePath.parent_path(), failure); !failure && entry != std::filesystem::directory_iterator{}; entry.increment(failure)) {
        std::error_code entryFailure;
        if (entry->is_regular_file(entryFailure) && entry->path().string().contains(namePart) && std::filesystem::remove(entry->path(), entryFailure)) {
            deletedFiles.push_back(entry->path().string());
        }
    }
    return deletedFiles;
}

} // namespace detail

GR_REGISTER_BLOCK(gr::blocks::fileio::BasicFileSink, [T], [ uint8_t, uint16_t, uint32_t, uint64_t, int8_t, int16_t, int32_t, int64_t, float, double, gr::UncertainValue<float>, gr::UncertainValue<double>, std::complex<float>, std::complex<double> ])

template<typename T>
struct BasicFileSink : Block<BasicFileSink<T>> {
    using Description = Doc<R""(A sink block for writing a stream to a binary file.
The file can be played back using a 'BasicFileSource' or read by any program that supports binary files (e.g. Python, C, C++, MATLAB).
For complex types, the binary file contains [float, double]s in IQIQIQ order. No metadata is included with the binary data.)
Important: this implementation assumes a host-order, CPU architecture specific byte order!)"">;
    using Icon        = gr::BlockIcon<"", gr::BlockShape::cylinder>;
    template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
    using A = gr::Annotated<U, description, Arguments...>; // optional shortening

    PortIn<T> in;

    A<std::string, "file name", Doc<"base filename, prefixed if ">, Visible>                                                                                 file_name;
    A<Mode, "mode", Doc<"mode: \"overwrite\", \"append\", \"multi\"">, Visible>                                                                              mode               = Mode::overwrite;
    A<gr::Size_t, "max bytes per file", Doc<"max bytes per file, 0: infinite ">>                                                                             max_bytes_per_file = 0U;
    A<gr::algorithm::fileio::CompressionMode, "compression", Doc<"automatic/none: write raw, gzip: compress (a .gz name alone does not compress)">, Visible> compression        = gr::algorithm::fileio::CompressionMode::automatic;
    A<gr::compression::CompressionLevel, "compression level", Doc<"gzip compression level">>                                                                 compression_level  = gr::compression::CompressionLevel::balanced;

    GR_MAKE_REFLECTABLE(BasicFileSink, in, file_name, mode, max_bytes_per_file, compression, compression_level);

    std::size_t _totalBytesWritten{0UZ};
    std::size_t _totalBytesWrittenFile{0UZ};
    std::size_t _fileCounter{0UZ};
    std::string _actualFileName;

    std::expected<void, gr::Error> start() {
        _totalBytesWritten = 0UZ;
        return openNextFile();
    }

    void stop() { _actualFileName.clear(); }

    [[nodiscard]] constexpr work::Status processBulk(InputSpanLike auto& dataIn) {
        if (dataIn.empty()) {
            return work::Status::INSUFFICIENT_INPUT_ITEMS;
        }
        if (max_bytes_per_file.value != 0U && _totalBytesWrittenFile >= max_bytes_per_file.value) {
            if (std::expected<void, gr::Error> opened = openNextFile(); !opened) {
                this->emitErrorMessage("processBulk()", std::move(opened.error()));
                return work::Status::ERROR;
            }
        }

        std::size_t nBytesMax = dataIn.size() * sizeof(T);
        if (max_bytes_per_file.value != 0U) {
            nBytesMax = std::min(nBytesMax, static_cast<std::size_t>(max_bytes_per_file.value) - _totalBytesWrittenFile);
        }
        const auto bytes          = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(dataIn.data()), nBytesMax);
        auto       writeResultExp = gr::algorithm::fileio::write(_actualFileName, bytes, writerConfig(currentWriteMode()));

        if (!writeResultExp.has_value()) {
            this->emitErrorMessage("processBulk()", std::move(writeResultExp.error()));
            return work::Status::ERROR;
        }
        if (!dataIn.consume(nBytesMax / sizeof(T))) {
            this->emitErrorMessage("processBulk()", "could not consume input samples");
            return work::Status::ERROR;
        }

        _totalBytesWritten += nBytesMax;
        _totalBytesWrittenFile += nBytesMax;

        return work::Status::OK;
    }

    std::expected<void, gr::Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& /*newSettings*/) {
        if (lifecycle::isActive(this->state())) {
            return openNextFile();
        }
        return {};
    }

private:
    [[nodiscard]] gr::algorithm::fileio::WriteMode currentWriteMode() const { return _totalBytesWrittenFile == 0UZ && mode.value != Mode::append ? gr::algorithm::fileio::WriteMode::overwrite : gr::algorithm::fileio::WriteMode::append; }

    [[nodiscard]] gr::algorithm::fileio::WriterConfig writerConfig(gr::algorithm::fileio::WriteMode writeMode) const {
        gr::algorithm::fileio::WriterConfig config;
        config.mode             = writeMode;
        config.compression      = compression.value;
        config.compressionLevel = compression_level.value;
        return config;
    }

    [[nodiscard]] std::expected<void, gr::Error> openNextFile() {
        const std::filesystem::path filePath(file_name.value);
        std::error_code             failure;
        std::filesystem::create_directories(filePath.parent_path(), failure);
        if (failure) {
            return std::unexpected(gr::Error(std::format("path/file '{}' cannot be created: {}", file_name.value, failure.message())));
        }

        // _fileCounter ensures that the filenames are unique and still sortable by date-time, with an additional counter to handle rapid successive file creation.
        std::string                            nextFileName = mode == Mode::multi ? (filePath.parent_path() / (gr::time::getIsoTime() + "_" + std::to_string(_fileCounter) + "_" + filePath.filename().string())).string() : file_name.value;
        const gr::algorithm::fileio::WriteMode writeMode    = mode.value == Mode::append ? gr::algorithm::fileio::WriteMode::append : gr::algorithm::fileio::WriteMode::overwrite;
        if (auto created = gr::algorithm::fileio::write(nextFileName, std::span<const std::uint8_t>{}, writerConfig(writeMode)); !created.has_value()) {
            return std::unexpected(std::move(created.error()));
        }
        ++_fileCounter;
        _actualFileName        = std::move(nextFileName);
        _totalBytesWrittenFile = 0UZ;
        return {};
    }
};

GR_REGISTER_BLOCK(gr::blocks::fileio::BasicFileSource, [T], [ uint8_t, uint16_t, uint32_t, uint64_t, int8_t, int16_t, int32_t, int64_t, float, double, gr::UncertainValue<float>, gr::UncertainValue<double>, std::complex<float>, std::complex<double> ])

template<typename T>
struct BasicFileSource : Block<BasicFileSource<T>> {
    using Description = Doc<R""(A source block for reading a binary file and outputting the data.
This source is the counterpart to 'BasicFileSink'.
For complex types, the binary file contains [float, double]s in IQIQIQ order. No metadata is expected in the binary data.
Important: this implementation assumes a host-order, CPU architecture specific byte order!)"">;
    using Icon        = gr::BlockIcon<"", gr::BlockShape::cylinder>;

    template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
    using A = gr::Annotated<U, description, Arguments...>; // optional shortening

    PortOut<T> out;

    A<std::string, "file name", Doc<"Base filename, prefixed if necessary">, Visible>                                                      file_name;
    A<Mode, "mode", Doc<"mode: \"overwrite\", \"append\", \"multi\"">, Visible>                                                            mode                   = Mode::overwrite;
    A<bool, "repeat", Doc<"true: repeat back-to-back; multi: list the folder again, wait while it is empty">>                              repeat                 = false;
    A<bool, "cache", Doc<"true: keep each file read in memory, up to a limit, and replay it on repeat">>                                   cache                  = false;
    A<gr::Size_t, "offset", Doc<"file start offset in samples">, Visible>                                                                  offset                 = 0U;
    A<gr::Size_t, "length", Doc<"max number of samples items to read (0: infinite)">, Visible>                                             length                 = 0U;
    A<gr::algorithm::fileio::CompressionMode, "compression", Doc<"automatic: decompress .gz, none: raw, gzip: force decompress">, Visible> compression            = gr::algorithm::fileio::CompressionMode::automatic;
    A<gr::Size_t, "max decompressed bytes", Doc<"gzip decoded size limit">>                                                                max_decompressed_bytes = gr::compression::kDefaultMaxDecompressedSize;
    gr::TriggerName                                                                                                                        trigger_name           = "BasicFileSource::start";

    GR_MAKE_REFLECTABLE(BasicFileSource, out, file_name, mode, repeat, cache, offset, length, compression, max_decompressed_bytes, trigger_name);

    CachingReader                      _reader;
    std::vector<std::filesystem::path> _filesToRead;
    bool                               _emittedStartTrigger = false;
    bool                               _readerActive        = false;
    bool                               _playedSinceListing  = false;
    std::size_t                        _totalBytesRead      = 0UZ;
    std::size_t                        _totalBytesReadFile  = 0UZ;
    std::size_t                        _currentFileIndex    = 0UZ;

    std::chrono::steady_clock::time_point _lastListing{};

    ~BasicFileSource() {
        // cancel before ~Block() runs — derived members are destroyed before the CRTP base destructor
        _reader.close();
        if (lifecycle::isActive(this->state())) {
            std::ignore = this->changeStateTo(lifecycle::State::REQUESTED_STOP);
            std::ignore = this->changeStateTo(lifecycle::State::STOPPED);
        }
    }

    std::expected<void, gr::Error> start() {
        _currentFileIndex = 0UZ;
        _totalBytesRead   = 0UZ;
        _filesToRead.clear();
        _reader.close();
        _readerActive = false;

        const std::filesystem::path filePath(file_name.value);
        const bool                  webAddress = mode != Mode::multi && gr::algorithm::fileio::detail::isHttpUri(file_name.value);
        std::error_code             failure;
        if (!webAddress && !std::filesystem::exists(filePath.parent_path(), failure)) {
            return std::unexpected(gr::Error(std::format("path/file '{}' does not exist.", file_name.value)));
        }
        if (mode == Mode::multi) {
            if (std::expected<void, gr::Error> listed = listFolder(); !listed) {
                return listed;
            }
        } else {
            _filesToRead.push_back(filePath);
        }
        return openNextFile();
    }

    void stop() { _reader.cancel(); } // may run while a worker is in processBulk(): start() resets the rest

    [[nodiscard]] work::Status processBulk(OutputSpanLike auto& dataOut) {
        if (dataOut.empty()) {
            return work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }

        std::size_t nSamplesToPublish = 0UZ;
        if (!_readerActive) { // nothing to play at the last listing
            dataOut.publish(nSamplesToPublish);
            if (!repeat || mode != Mode::multi) {
                return work::Status::DONE;
            }
            return finishCurrentFile();
        }
        const std::size_t nOutAvailable = dataOut.size() * sizeof(T);
        if (length.value != 0U) {
            const std::size_t totalBytesToRead = static_cast<std::size_t>(length.value) * sizeof(T);
            if (_totalBytesReadFile >= totalBytesToRead) {
                dataOut.publish(nSamplesToPublish);
                _reader.keepFile();
                return finishCurrentFile();
            }
        }

        std::optional<gr::Error>   error;
        std::optional<std::size_t> requiredOutputSize;
        bool                       finished = false;

        _reader.poll(
            [&](const auto& res) {
                finished           = res.isFinal;
                requiredOutputSize = res.requiredOutputSize;

                if (res.data.has_value()) {
                    const auto bytes = res.data.value();
                    if (bytes.empty()) {
                        return;
                    }

                    std::size_t bytesToPublish = bytes.size();
                    if (length.value != 0U) {
                        const std::size_t totalBytesToRead = static_cast<std::size_t>(length.value) * sizeof(T);
                        bytesToPublish                     = std::min(bytesToPublish, totalBytesToRead - _totalBytesReadFile);
                    }
                    bytesToPublish -= bytesToPublish % sizeof(T);

                    if (bytesToPublish == 0U) {
                        return;
                    }

                    std::memcpy(dataOut.data(), bytes.data(), bytesToPublish);
                    nSamplesToPublish = bytesToPublish / sizeof(T);
                    _totalBytesRead += bytesToPublish;
                    _totalBytesReadFile += bytesToPublish;
                    return;
                }

                error = res.data.error();
            },
            nOutAvailable, false);

        if (requiredOutputSize.has_value()) {
            dataOut.publish(nSamplesToPublish);
            return work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }
        if (error.has_value()) {
            dataOut.publish(nSamplesToPublish);
            this->emitErrorMessage("processBulk()", std::move(*error));
            return work::Status::ERROR;
        }

        if (nSamplesToPublish > 0U && !_emittedStartTrigger && !trigger_name.value.empty()) {
            dataOut.publishTag(
                property_map{
                    {std::pmr::string(tag::kTriggerName), trigger_name.value},                                                     //
                    {std::pmr::string(tag::kTriggerTime), settings::convertTimePointToUint64Ns(std::chrono::system_clock::now())}, //
                    {std::pmr::string(tag::kTriggerOffset), 0.f}                                                                   //
                },
                0UZ);
            _emittedStartTrigger = true;
        }
        dataOut.publish(nSamplesToPublish);
        _playedSinceListing = _playedSinceListing || nSamplesToPublish > 0U;

        if (finished || (length.value != 0U && _totalBytesReadFile >= static_cast<std::size_t>(length.value) * sizeof(T))) {
            _reader.keepFile();
            return finishCurrentFile();
        }

        return work::Status::OK;
    }

    void settingsChanged(const property_map& /*oldSettings*/, const property_map& newSettings) {
        constexpr std::array kInputSettings{"file_name", "mode", "cache", "offset", "length", "compression", "max_decompressed_bytes"};
        if (std::ranges::any_of(kInputSettings, [&newSettings](std::string_view key) { return newSettings.contains(key); })) {
            _reader.forgetFiles();
        }
    }

private:
    void closeFile() {
        _reader.close();
        _readerActive = false;
    }

    [[nodiscard]] std::expected<void, gr::Error> openNextFile() {
        if (_currentFileIndex >= _filesToRead.size()) {
            return {};
        }
        _totalBytesReadFile  = 0UZ;
        _emittedStartTrigger = false;

        gr::algorithm::fileio::ReaderConfig config;
        std::size_t                         chunkBytes = std::max<std::size_t>(sizeof(T), out.max_buffer_size() * sizeof(T));
        if (length.value != 0U) {
            chunkBytes = std::min(chunkBytes, static_cast<std::size_t>(length.value) * sizeof(T));
        }

        config.offset               = static_cast<std::size_t>(offset.value) * sizeof(T);
        config.chunkBytes           = chunkBytes;
        config.chunkAlignmentBytes  = sizeof(T);
        config.compression          = compression.value;
        config.maxDecompressedBytes = static_cast<std::size_t>(max_decompressed_bytes.value);

        if (std::expected<void, gr::Error> opened = _reader.open(_filesToRead[_currentFileIndex].string(), std::move(config), cache); !opened) {
            return opened;
        }
        _readerActive = true;
        _currentFileIndex++;
        return {};
    }

    [[nodiscard]] std::expected<void, gr::Error> listFolder() {
        _lastListing        = std::chrono::steady_clock::now();
        _playedSinceListing = false;
        return detail::getSortedFilesContaining(file_name.value).transform([this](std::vector<std::filesystem::path> files) {
            _filesToRead = std::move(files);
            _reader.retainFiles(_filesToRead);
        });
    }

    [[nodiscard]] work::Status finishCurrentFile() {
        closeFile();
        if (_currentFileIndex >= _filesToRead.size()) {
            if (!repeat) {
                return work::Status::DONE;
            }
            if (mode == Mode::multi) {
                if (!_playedSinceListing && std::chrono::steady_clock::now() - _lastListing < kFolderRelistPeriod) {
                    return work::Status::OK;
                }
                if (std::expected<void, gr::Error> listed = listFolder(); !listed) {
                    this->emitErrorMessage("processBulk()", std::move(listed.error()));
                    return work::Status::ERROR;
                }
            }
            _currentFileIndex = 0UZ;
        }
        if (std::expected<void, gr::Error> opened = openNextFile(); !opened) {
            this->emitErrorMessage("processBulk()", std::move(opened.error()));
            return work::Status::ERROR;
        }
        return work::Status::OK;
    }
};

} // namespace gr::blocks::fileio

#endif // BASICFILEIO_HPP
