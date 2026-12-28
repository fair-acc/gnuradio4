#ifndef GNURADIO_FILEIO_TYPES_HPP
#define GNURADIO_FILEIO_TYPES_HPP

#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace gr::blocks::fileio {

enum class Mode { overwrite, append, multi };

inline constexpr std::chrono::milliseconds kFolderRelistPeriod{100};       // a repeating multi-file source that played nothing since its last listing lists the folder again at most this often
inline constexpr std::size_t               kMaxCachedBytes = 512UZ << 20U; // a caching source keeps at most this much, all its files together; a file beyond it is read again on each pass

/// Reads one file at a time. With caching on, it keeps the chunks of a file read to its end (`keepFile()`),
/// and a later `open()` of the same path replays them through `poll()` without reading the file again, unless a local file changed size or time since.
/// Owned and used by one block on its work thread.
struct CachingReader {
    using Chunks = std::vector<std::vector<std::uint8_t>>;
    using Stamp  = std::pair<std::uintmax_t, std::filesystem::file_time_type>; // size and modification time of a local file, zero for a web address

    struct CachedFile {
        Stamp                         stamp;
        std::size_t                   bytes;
        std::shared_ptr<const Chunks> chunks;
    };

    gr::algorithm::fileio::Reader                  _reader;
    std::map<std::string, CachedFile, std::less<>> _files;
    std::size_t                                    _filesBytes{0UZ};
    std::string                                    _path;
    Stamp                                          _pathStamp;
    std::optional<Chunks>                          _recording; // set while the open file is read with caching on and still fits
    std::size_t                                    _recordingBytes{0UZ};
    std::shared_ptr<const Chunks>                  _replay;
    std::size_t                                    _replayIndex{0UZ};

    [[nodiscard]] std::expected<void, gr::Error> open(std::string path, gr::algorithm::fileio::ReaderConfig config, bool cache) {
        close();
        _path = std::move(path);
        std::error_code failure;
        const auto      size     = std::filesystem::file_size(_path, failure);
        const auto      modified = failure ? std::filesystem::file_time_type{} : std::filesystem::last_write_time(_path, failure);
        _pathStamp               = failure ? Stamp{} : Stamp{size, modified};
        if (const auto cached = _files.find(_path); cached != _files.end()) {
            if (cache && cached->second.stamp == _pathStamp) {
                _replay = cached->second.chunks;
                return {};
            }
            _filesBytes -= cached->second.bytes;
            _files.erase(cached);
        }
        if (cache) {
            _recording.emplace();
        }
        return gr::algorithm::fileio::readAsync(_path, std::move(config)).transform([this](gr::algorithm::fileio::Reader reader) { _reader = std::move(reader); });
    }

    void cancel() { _reader.cancel(); } // safe while another thread polls

    void close() {
        _reader.cancel();
        _reader = {};
        _recording.reset();
        _recordingBytes = 0UZ;
        _replay.reset();
        _replayIndex = 0UZ;
    }

    template<typename TCallback>
    void poll(TCallback&& callback, std::size_t maxSize, bool doWait) { // as Reader::poll(); a replay never waits
        using PollResult = gr::algorithm::fileio::Reader::PollResult;
        if (_replay == nullptr) {
            _reader.poll(
                [&](PollResult result) {
                    if (_recording && result.data && !result.data->empty()) {
                        if (_filesBytes + _recordingBytes + result.data->size() > kMaxCachedBytes) {
                            _recording.reset();
                        } else {
                            _recording->emplace_back(result.data->begin(), result.data->end());
                            _recordingBytes += result.data->size();
                        }
                    }
                    std::invoke(callback, std::move(result));
                },
                maxSize, doWait);
            return;
        }
        if (_replayIndex > _replay->size()) {
            return;
        }
        PollResult result;
        if (_replayIndex == _replay->size()) {
            result.isFinal = true;
        } else if (const std::vector<std::uint8_t>& chunk = (*_replay)[_replayIndex]; chunk.size() > maxSize) {
            result.requiredOutputSize = chunk.size();
            result.data               = std::unexpected(gr::Error{std::format("message data size ({}) exceeds max requested size ({})", chunk.size(), maxSize)});
            std::invoke(callback, std::move(result));
            return;
        } else {
            result.data = std::span<const std::uint8_t>(chunk);
        }
        ++_replayIndex;
        std::invoke(callback, std::move(result));
    }

    void keepFile() { // the open file was read to its end or to the length asked for
        if (_recording) {
            _filesBytes += _recordingBytes;
            _files.insert_or_assign(_path, CachedFile{_pathStamp, std::exchange(_recordingBytes, 0UZ), std::make_shared<const Chunks>(std::move(*_recording))});
            _recording.reset();
        }
    }

    void retainFiles(std::span<const std::filesystem::path> listed) {
        std::erase_if(_files, [&](const auto& file) {
            const bool gone = !std::ranges::contains(listed, std::filesystem::path(file.first));
            if (gone) {
                _filesBytes -= file.second.bytes;
            }
            return gone;
        });
    }

    void forgetFiles() {
        _files.clear();
        _filesBytes = 0UZ;
        _recording.reset();
        _recordingBytes = 0UZ;
    }
};

namespace detail {

[[nodiscard]] inline std::expected<std::vector<std::filesystem::path>, gr::Error> getSortedFilesContaining(const std::string& fileName) {
    const std::filesystem::path        filePath(fileName);
    const std::string                  namePart = filePath.filename().string();
    std::vector<std::filesystem::path> matchingFiles;
    std::error_code                    failure;
    for (auto entry = std::filesystem::directory_iterator(filePath.parent_path(), failure); !failure && entry != std::filesystem::directory_iterator{}; entry.increment(failure)) {
        std::error_code typeFailure;
        if (entry->is_regular_file(typeFailure) && entry->path().string().contains(namePart)) {
            matchingFiles.push_back(entry->path());
        }
    }
    if (failure) {
        return std::unexpected(gr::Error(std::format("path/file '{}' cannot be listed: {}", fileName, failure.message())));
    }
    std::ranges::sort(matchingFiles);
    return matchingFiles;
}

} // namespace detail

} // namespace gr::blocks::fileio

#endif // GNURADIO_FILEIO_TYPES_HPP
