#ifndef BOOST_UT_DISABLE_MODULE
#define BOOST_UT_DISABLE_MODULE
#endif
#include <boost/ut.hpp>

#include <algorithm>
#include <cstddef>
#include <expected>
#include <format>
#include <fstream>
#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/algorithm/fileio/FileIo.hpp>
#include <limits>
#include <numeric>

#ifndef __EMSCRIPTEN__
#include <httplib.h>
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
#include <openssl/evp.h>
#include <openssl/x509.h>
#endif
#endif

struct FileIoSource : gr::Block<FileIoSource> {
    gr::PortOut<std::uint8_t> out;

    gr::Annotated<std::string, "URI"> uri;

    gr::algorithm::fileio::Reader _reader;

    GR_MAKE_REFLECTABLE(FileIoSource, out, uri);

    std::expected<void, gr::Error> start() {
        auto readerExp = gr::algorithm::fileio::readAsync(uri, {});
        if (!readerExp.has_value()) {
            return std::unexpected(std::move(readerExp.error()));
        }
        _reader = std::move(*readerExp);
        return {};
    }

    void stop() { _reader.cancel(); }

    [[nodiscard]] constexpr gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) noexcept {
        bool        finished          = false;
        std::size_t nSamplesToPublish = 0;
        _reader.poll(
            [&finished, &outSpan, &nSamplesToPublish](const auto& res) {
                finished = res.isFinal;
                if (res.data.has_value()) {
                    if (outSpan.size() >= res.data->size()) {
                        std::memcpy(outSpan.data(), res.data->data(), res.data->size());
                        nSamplesToPublish = res.data->size();
                    } else {
                        std::println("Error: This error should not happen, outSpan.size() < res.data->size() ({} < {})", outSpan.size(), res.data->size());
                    }
                } else {
                    std::println("Error: {}", res.data.error().message);
                }
            },
            outSpan.size(), false);

        outSpan.publish(nSamplesToPublish);
        return finished ? gr::work::Status::DONE : gr::work::Status::OK;
    }
};

struct FileIoSink : gr::Block<FileIoSink> {
    gr::PortIn<std::uint8_t> in;

    gr::Annotated<std::string, "URI">                       uri;
    gr::Annotated<gr::algorithm::fileio::WriteMode, "Mode"> mode{gr::algorithm::fileio::WriteMode::append};

    gr::algorithm::fileio::Writer _writer;

    GR_MAKE_REFLECTABLE(FileIoSink, in, uri, mode);

    [[nodiscard]] constexpr gr::work::Status processBulk(gr::InputSpanLike auto const& inSpan) noexcept {
        if (!inSpan.empty()) {
            auto spanBytes      = std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(inSpan.data()), inSpan.size());
            auto writeResultExp = gr::algorithm::fileio::write(uri, spanBytes, gr::algorithm::fileio::WriterConfig{.mode = mode});
            if (!writeResultExp.has_value()) {
                this->emitErrorMessage("processBulk()", std::move(writeResultExp.error()));
                return gr::work::Status::ERROR;
            }
        }
        return gr::work::Status::OK;
    }
};

[[nodiscard]] inline std::string createTestString() {
    std::string expectedString;
    for (int i = 0; i < 100; ++i) {
        std::format_to(std::back_inserter(expectedString), "{}", i);
    }
    return expectedString;
}

[[nodiscard]] inline std::string createTestFile(std::string_view strFilePath, std::source_location srcLocation = std::source_location::current()) {
    using namespace boost::ut;
    namespace fs = std::filesystem;

    fs::path path{strFilePath};
    fs::create_directories(path.parent_path());
    std::string   expectedString = createTestString();
    std::ofstream out(path, std::ios::binary);
    expect(out.is_open()) << std::format("{}", srcLocation);
    out.write(expectedString.data(), static_cast<std::streamsize>(expectedString.size()));
    out.close();

    expect(fs::exists(path)) << std::format("{}", srcLocation);
    return expectedString;
}

[[nodiscard]] inline std::vector<std::uint8_t> readFileBytes(const std::filesystem::path& path) {
    std::error_code error;
    const auto      size = std::filesystem::file_size(path, error);
    if (error || size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        return {};
    }

    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    if (bytes.empty()) {
        return bytes;
    }

    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) {
        return {};
    }
    return bytes;
}

[[nodiscard]] inline std::vector<std::uint8_t> toUint8Bytes(std::span<const std::byte> bytes) {
    std::vector<std::uint8_t> result(bytes.size());
    std::ranges::transform(bytes, result.begin(), [](std::byte byte) { return std::to_integer<std::uint8_t>(byte); });
    return result;
}

#if __EMSCRIPTEN__
[[nodiscard]] inline std::expected<gr::algorithm::fileio::Reader, gr::Error> readAsyncEmscriptenHttpWorkerThread(std::string_view uri, gr::algorithm::fileio::ReaderConfig config = {}) {
    using namespace gr::algorithm::fileio;

    if (!detail::isHttpUri(uri)) {
        return std::unexpected(gr::Error{std::format("readAsyncEmscriptenHttpWorkerThread only http uri: {}", uri)});
    }
    config.emscriptenRunOnMainThread = false; // main has issues for unit test with `node`
    return readAsync(uri, std::move(config));
}

[[nodiscard]] inline std::expected<gr::algorithm::fileio::Writer, gr::Error> writeAsyncEmscriptenHttpWorkerThread(std::string_view uri, std::span<const std::uint8_t> data, gr::algorithm::fileio::WriterConfig config = {}) {
    using namespace gr::algorithm::fileio;

    if (!detail::isHttpUri(uri)) {
        return std::unexpected(gr::Error{std::format("writeAsyncEmscriptenHttpWorkerThread only http uri: {}", uri)});
    }
    config.emscriptenRunOnMainThread = false; // main has issues for unit test with `node`
    return writeAsync(uri, data, std::move(config));
}
#endif

struct ReadResult {
    std::vector<std::vector<std::uint8_t>> allData;
    std::vector<std::string>               errors;
    std::size_t                            dataCounter  = 0;
    std::size_t                            errorCounter = 0;
};

template<typename TForEachCallback>
[[nodiscard]] inline ReadResult getReadResult(gr::algorithm::fileio::Reader& reader, std::size_t maxSize, bool doWait, TForEachCallback callback) {
    bool       finished = false;
    ReadResult readResult;
    while (!finished) {
        reader.poll(
            [&finished, &readResult, &callback](const auto& res) {
                finished = res.isFinal;
                if (res.data.has_value()) {
                    auto data = res.data.value();
                    if (!data.empty()) {
                        readResult.allData.emplace_back(std::vector<std::uint8_t>{data.begin(), data.end()});
                        readResult.dataCounter++;
                    }
                } else {
                    readResult.errors.push_back(res.data.error().message);
                    readResult.errorCounter++;
                    std::println("Error: {}", res.data.error().message);
                }
                callback();
            },
            maxSize, doWait);
    }
    return readResult;
};

[[nodiscard]] inline ReadResult getReadResult( //
    gr::algorithm::fileio::Reader& reader, std::size_t maxSize = std::numeric_limits<std::size_t>::max(), bool doWait = false) {
    return getReadResult(reader, maxSize, doWait, []() {});
}

[[nodiscard]] std::string joinBytesToString(const std::vector<std::vector<std::uint8_t>>& allData) {
    const auto  totalSize = std::accumulate(allData.begin(), allData.end(), std::size_t{0}, [](std::size_t acc, const auto& v) { return acc + v.size(); });
    std::string result;
    result.reserve(totalSize);
    for (const auto& v : allData) {
        result.append(reinterpret_cast<const char*>(v.data()), v.size());
    }
    return result;
}

[[nodiscard]] std::vector<std::uint8_t> joinByteChunks(const std::vector<std::vector<std::uint8_t>>& allData) {
    const auto                totalSize = std::accumulate(allData.begin(), allData.end(), std::size_t{0}, [](std::size_t acc, const auto& v) { return acc + v.size(); });
    std::vector<std::uint8_t> result;
    result.reserve(totalSize);
    for (const auto& v : allData) {
        result.insert(result.end(), v.begin(), v.end());
    }
    return result;
}

[[nodiscard]] std::string bytesToString(const std::vector<std::uint8_t>& bytes) { return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()); }

[[nodiscard]] std::span<const std::uint8_t> asUint8Span(std::string_view value) { return {reinterpret_cast<const std::uint8_t*>(value.data()), value.size()}; }

[[nodiscard]] std::expected<gr::algorithm::fileio::WriteResult, gr::Error> writeFileForTest(std::string_view uri, std::span<const std::uint8_t> data, gr::algorithm::fileio::WriterConfig config = {}) {
#ifdef __EMSCRIPTEN__
    std::expected<gr::algorithm::fileio::WriteResult, gr::Error> result = std::unexpected(gr::Error{"fileio::write() was not run"});
    std::thread                                                  writeThread([&result, uri, data, config] { result = gr::algorithm::fileio::write(uri, data, config); });
    writeThread.join();
    return result;
#else
    return gr::algorithm::fileio::write(uri, data, config);
#endif
}

const boost::ut::suite<"FileIO local - Native + Emscripten"> fileIoLocalTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::algorithm;

    struct LocalFileParams {
        // Note: Emscripten writes to MEMFS
        std::string uri            = "file:/tmp/gr4_fileio_test/TestFileIo.bin";
        std::string localPath      = fileio::detail::toLocalPath(uri).value();
        std::string expectedString = createTestFile(localPath);

        void cleanup() {
            std::error_code ec;
            std::filesystem::remove(localPath, ec);
            expect(!ec);
        }
    };

    "FileIO - Local"_test = [&] {
        std::println("FileIO - Local begin");

        LocalFileParams params;
        auto            readerExp = fileio::readAsync(params.uri, fileio::ReaderConfig{.chunkBytes = 11});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto reader     = std::move(readerExp.value());
            auto subResults = getReadResult(reader);
            expect(eq(subResults.dataCounter, 18uz)); // 190 bytes / 11 bytes per chunk
            expect(eq(subResults.errorCounter, 0uz));
            expect(eq(params.expectedString, joinBytesToString(subResults.allData)));
        }
        params.cleanup();
        std::println("FileIO - Local end");
    };

    "FileIO - Local with get()"_test = [&] {
        std::println("FileIO - Local  with get() begin");

        LocalFileParams params;
        auto            readerExp = fileio::readAsync(params.uri, fileio::ReaderConfig{.chunkBytes = 11});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto        reader = std::move(readerExp.value());
            std::thread readerThread([&]() {
                auto expData = reader.get();
                expect(expData.has_value());
                if (expData.has_value()) {
                    expect(eq(params.expectedString, bytesToString(expData.value())));
                }
            });
            if (readerThread.joinable()) {
                readerThread.join();
            }
        }
        params.cleanup();
        std::println("FileIO - Local  with get() end");
    };

    "FileIO - Local with offset"_test = [&] {
        std::println("FileIO - Local with offset begin");

        LocalFileParams   params;
        const std::size_t offset = 10;
        expect(offset < params.expectedString.size());

        auto readerExp = fileio::readAsync(params.uri, fileio::ReaderConfig{.chunkBytes = 11, .offset = offset});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub        = std::move(readerExp.value());
            auto subResults = getReadResult(sub);

            expect(!sub.cancelRequested());
            expect(eq(subResults.errorCounter, 0uz));
            const std::string expectedTail = params.expectedString.substr(offset);
            expect(eq(expectedTail, joinBytesToString(subResults.allData)));
        }

        params.cleanup();
        std::println("FileIO - Local with offset end");
    };

    "FileIO - Local with offset and chunk alignment"_test = [&] {
        std::println("FileIO - Local with offset and chunk alignment begin");

        LocalFileParams params;
        params.expectedString = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZab"; // 38 bytes
        {
            std::ofstream out(params.localPath, std::ios::binary | std::ios::trunc);
            expect(out.is_open());
            out.write(params.expectedString.data(), static_cast<std::streamsize>(params.expectedString.size()));
        }

        fileio::ReaderConfig config;
        config.offset              = 1uz;
        config.chunkBytes          = 9uz;
        config.chunkAlignmentBytes = 4uz;

        auto readerExp = fileio::readAsync(params.uri, config);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto                           reader        = std::move(readerExp.value());
            auto                           subResults    = getReadResult(reader);
            const std::vector<std::size_t> expectedSizes = {8uz, 8uz, 8uz, 8uz, 4uz, 1uz};

            expect(!reader.cancelRequested());
            expect(eq(subResults.errorCounter, 0uz));
            expect(eq(params.expectedString.substr(1), joinBytesToString(subResults.allData))); // offset = 1
            expect(eq(subResults.allData.size(), expectedSizes.size()));
            for (std::size_t i = 0; i < expectedSizes.size(); ++i) {
                expect(eq(subResults.allData[i].size(), expectedSizes[i]));
            }
        }

        params.cleanup();
        std::println("FileIO - Local with offset and chunk alignment end");
    };

    "FileIO - Local offset >= size"_test = [&] {
        std::println("FileIO - Local offset >= size begin");

        LocalFileParams params;
        auto            readerExp = fileio::readAsync(params.uri, fileio::ReaderConfig{.chunkBytes = 11, .offset = params.expectedString.size()});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub        = std::move(readerExp.value());
            auto subResults = getReadResult(sub);

            expect(!sub.cancelRequested());
            expect(eq(subResults.dataCounter, 0uz));
            expect(eq(subResults.errorCounter, 0uz));
            expect(eq(std::string{}, joinBytesToString(subResults.allData)));
        }

        params.cleanup();
        std::println("FileIO - Local offset >= size end");
    };

    "FileIO - Local - file not found"_test = [&] {
        std::println("FileIO - Local - file not found begin");
        const std::string path      = "file:/path/does/not/exists.bin";
        auto              readerExp = fileio::readAsync(path, {});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub        = std::move(readerExp.value());
            auto subResults = getReadResult(sub);
            expect(!sub.cancelRequested());
            expect(eq(subResults.dataCounter, 0uz));
            expect(eq(subResults.errorCounter, 1uz));
            expect(eq(std::string{}, joinBytesToString(subResults.allData)));
        }
        std::println("FileIO - Local - file not found end");
    };

    "FileIO - Writer local overwrite + append"_test = [&] {
        std::println("FileIO - Writer local append begin");

        const std::string uri     = "file:/tmp/gr4_fileio_test/TestFileIoWriterOverwriteAppend.bin";
        auto              pathExp = fileio::detail::toLocalPath(uri);
        expect(pathExp.has_value());
        const std::string     localPath = pathExp.value();
        std::filesystem::path path{localPath};

        const std::string part1            = "AAA_" + createTestString();
        const std::string part2            = "BBB_" + createTestString();
        const std::string expectedCombined = part1 + part2;

        std::thread writeThread([&]() {
            { // First write: overwrite
                std::vector<std::uint8_t> bytes(part1.begin(), part1.end());
                auto                      writeResultExp = fileio::write(uri, bytes, fileio::WriterConfig{.mode = fileio::WriteMode::overwrite});
                expect(writeResultExp.has_value());
            }

            { // Second write: append
                std::vector<std::uint8_t> bytes(part2.begin(), part2.end());
                auto                      writeResultExp = fileio::write(uri, bytes, fileio::WriterConfig{.mode = fileio::WriteMode::append});
                expect(writeResultExp.has_value());
            }
        });
        if (writeThread.joinable()) {
            writeThread.join();
        }

        auto readerExp = fileio::readAsync(uri, fileio::ReaderConfig{});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto reader      = std::move(readerExp.value());
            auto readResults = getReadResult(reader);
            expect(eq(expectedCombined, joinBytesToString(readResults.allData)));
        }

        std::error_code ec;
        std::filesystem::remove(path, ec);
        expect(!ec);

        std::println("FileIO - Writer local append end");
    };

    "a patch write replaces bytes at an offset of an existing local file and keeps the others"_test = [&] {
        const std::string           uri = "file:/tmp/gr4_fileio_test/TestFileIoWriterPatch.bin";
        const std::filesystem::path path{fileio::detail::toLocalPath(uri).value()};
        const std::string           missingUri = "file:/tmp/gr4_fileio_test/TestFileIoWriterPatchMissing.bin";
        std::error_code             ec;
        std::filesystem::remove(fileio::detail::toLocalPath(missingUri).value(), ec);

        expect(writeFileForTest(uri, asUint8Span("abcdefgh"), fileio::WriterConfig{.mode = fileio::WriteMode::overwrite}).has_value()) << fatal;
        expect(writeFileForTest(uri, asUint8Span("XY"), fileio::WriterConfig{.mode = fileio::WriteMode::patch, .offset = 3UZ}).has_value());
        expect(std::ranges::equal(readFileBytes(path), asUint8Span("abcXYfgh")));

        expect(!writeFileForTest(missingUri, asUint8Span("XY"), fileio::WriterConfig{.mode = fileio::WriteMode::patch}).has_value()) << "a patch never creates a file";
        expect(!writeFileForTest(uri, asUint8Span("XY"), fileio::WriterConfig{.mode = fileio::WriteMode::patch, .compression = fileio::CompressionMode::gzip}).has_value()) << "a patch is never compressed";
        expect(!fileio::writeAsync("http://localhost/patch.bin", asUint8Span("XY"), fileio::WriterConfig{.mode = fileio::WriteMode::patch}).has_value()) << "a patch needs a local file";
        expect(std::ranges::equal(readFileBytes(path), asUint8Span("abcXYfgh")));

        std::filesystem::remove(path, ec);
    };

    "FileIO - Local gzip explicit compression, automatic decompression"_test = [&] {
        const std::string uri     = "file:/tmp/gr4_fileio_test/TestFileIoAuto.gz";
        auto              pathExp = fileio::detail::toLocalPath(uri);
        expect(pathExp.has_value());
        if (!pathExp) {
            return;
        }

        const std::filesystem::path path{*pathExp};
        const std::string           first  = "gzip-auto:" + createTestString();
        const std::string           second = ":append:" + createTestString();
        const std::string           joined = first + second;

        // a .gz name alone must not compress: the default writer stores the payload verbatim
        auto writeRaw = writeFileForTest(uri, asUint8Span(first), fileio::WriterConfig{.mode = fileio::WriteMode::overwrite});
        expect(writeRaw.has_value());
        const auto storedRaw = readFileBytes(path);
        expect(eq(storedRaw.size(), first.size()));
        expect(std::ranges::equal(storedRaw, asUint8Span(first)));

        auto writeFirst = writeFileForTest(uri, asUint8Span(first), fileio::WriterConfig{.mode = fileio::WriteMode::overwrite, .compression = fileio::CompressionMode::gzip});
        expect(writeFirst.has_value());
        auto writeSecond = writeFileForTest(uri, asUint8Span(second), fileio::WriterConfig{.mode = fileio::WriteMode::append, .compression = fileio::CompressionMode::gzip});
        expect(writeSecond.has_value());

        const auto stored = readFileBytes(path);
        expect(ge(stored.size(), 2uz));
        if (stored.size() >= 2uz) {
            expect(eq(stored[0], std::uint8_t{0x1f}));
            expect(eq(stored[1], std::uint8_t{0x8b}));
        }

        auto readerExp = fileio::readAsync(uri, fileio::ReaderConfig{.chunkBytes = 13uz});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto reader  = std::move(readerExp.value());
            auto results = getReadResult(reader);
            expect(eq(results.errorCounter, 0uz));
            expect(eq(joined, joinBytesToString(results.allData)));
        }

        auto offsetReaderExp = fileio::readAsync(uri, fileio::ReaderConfig{.chunkBytes = 7uz, .offset = first.size()});
        expect(offsetReaderExp.has_value());
        if (offsetReaderExp.has_value()) {
            auto reader  = std::move(offsetReaderExp.value());
            auto results = getReadResult(reader);
            expect(eq(results.errorCounter, 0uz));
            expect(eq(second, joinBytesToString(results.allData)));
        }

        auto rawReaderExp = fileio::readAsync(uri, fileio::ReaderConfig{.compression = fileio::CompressionMode::none});
        expect(rawReaderExp.has_value());
        if (rawReaderExp.has_value()) {
            auto reader  = std::move(rawReaderExp.value());
            auto results = getReadResult(reader);
            expect(eq(results.errorCounter, 0uz));
            const auto raw = joinByteChunks(results.allData);
            expect(eq(raw.size(), stored.size()));
            expect(std::ranges::equal(raw, stored));
        }

        auto emptyWrite = writeFileForTest(uri, std::span<const std::uint8_t>{}, fileio::WriterConfig{.mode = fileio::WriteMode::overwrite});
        expect(emptyWrite.has_value());
        expect(readFileBytes(path).empty());
        auto emptyReaderExp = fileio::readAsync(uri, fileio::ReaderConfig{});
        expect(emptyReaderExp.has_value());
        if (emptyReaderExp.has_value()) {
            auto reader  = std::move(emptyReaderExp.value());
            auto results = getReadResult(reader);
            expect(eq(results.dataCounter, 0uz));
            expect(eq(results.errorCounter, 0uz));
        }

        std::error_code ec;
        std::filesystem::remove(path, ec);
        expect(!ec);
    };
};

#ifndef __EMSCRIPTEN__
const boost::ut::suite<"FileIO large sources"> fileIoLargeSourceTests = [] {
    using namespace boost::ut;

    "a source larger than one tensor's element cap still reads back whole"_test = [] {
        // a data message carries its payload as a single Tensor<uint8_t>, and gr::pmt refuses to
        // encode more than kMaxTensorElements of them; chunkBytes defaults to the entire file, so
        // before this was split every source above the cap aborted inside publishDataMessage
        const std::size_t         size = static_cast<std::size_t>(gr::pmt::kMaxTensorElements) + (1UZ << 20U);
        std::vector<std::uint8_t> payload(size);
        for (std::size_t i = 0; i < size; ++i) {
            payload[i] = static_cast<std::uint8_t>(i * 31UZ + (i >> 13U));
        }

        const std::filesystem::path path = std::filesystem::temp_directory_path() / "qa_FileIo_over_tensor_cap.bin";
        {
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }

        auto reader = gr::algorithm::fileio::readAsync(path.string());
        expect(reader.has_value()) << "reader must open";
        if (reader) {
            auto data = reader->get();
            expect(data.has_value()) << "read must succeed for a source above the tensor cap";
            if (data) {
                expect(eq(data->size(), size));
                expect(std::ranges::equal(*data, payload)) << "bytes must survive the split unchanged";
            }
        }
        std::filesystem::remove(path);
    };
};

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
struct SelfSignedCertificate {
    static constexpr long kValiditySeconds = 3600L;

    std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)> key{EVP_PKEY_Q_keygen(nullptr, nullptr, "EC", "P-256"), &EVP_PKEY_free};
    std::unique_ptr<X509, decltype(&X509_free)>         certificate{X509_new(), &X509_free};

    SelfSignedCertificate() {
        X509*      x509 = certificate.get();
        X509_NAME* name = X509_get_subject_name(x509);
        X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC, reinterpret_cast<const unsigned char*>("localhost"), -1, -1, 0);
        X509_set_issuer_name(x509, name);
        X509_gmtime_adj(X509_getm_notBefore(x509), 0L);
        X509_gmtime_adj(X509_getm_notAfter(x509), kValiditySeconds);
        X509_set_pubkey(x509, key.get());
        X509_sign(x509, key.get(), EVP_sha256());
    }
};
#endif

const boost::ut::suite<"FileIO Native tests"> fileIoNativeTests = [] {
    using namespace std::chrono_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::algorithm;
    namespace fs = std::filesystem;

    "FileIO - Native http"_test = [&] {
        std::println("FileIO - Native http begin");
        std::string expectedString = createTestString();
        bool        headerReceived = false;
        std::string receivedHeaderValue;

        httplib::Server server;
        server.Get("/getNumbers", [&](const httplib::Request& req, httplib::Response& res) {
            if (auto value = req.get_header_value("X-FileIO-Test"); !value.empty()) {
                headerReceived      = true;
                receivedHeaderValue = value;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            res.set_content(expectedString, "text/plain");
        });

        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        fileio::ReaderConfig config;
        config.chunkBytes = 11;
        config.httpHeaders.emplace("X-FileIO-Test", "fileio-native");
        config.httpHeaders.emplace("Accept", "text/plain");

        auto readerExp = fileio::readAsync("http://localhost:8080/getNumbers", config);
#if GR_HTTP_ENABLED
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub        = std::move(readerExp.value());
            auto subResults = getReadResult(sub);
            expect(!sub.cancelRequested());
            expect(eq(subResults.dataCounter, 18uz)); // 190 bytes / 11 bytes per chunk
            expect(eq(subResults.errorCounter, 0uz));
            expect(eq(expectedString, joinBytesToString(subResults.allData)));
        }

        expect(headerReceived);
        expect(eq(std::string{"fileio-native"}, receivedHeaderValue));
#else
        expect(!readerExp.has_value());
#endif

        server.stop();
        threadServer.join();
        std::println("FileIO - Native http end");
    };

    "FileIO - Native http gzip explicit compression"_test = [&] {
        const std::string expectedString = "http-gzip:" + createTestString();
        const auto        compressed     = gr::compression::compress(std::as_bytes(std::span<const char>(expectedString.data(), expectedString.size())), gr::compression::Format::gzip);
        expect(compressed.has_value());
        if (!compressed) {
            return;
        }
        const auto gzip = toUint8Bytes(*compressed);

        bool            postBodyDecoded = false;
        httplib::Server server;
        server.Get("/getNumbers.gz", [&](const httplib::Request&, httplib::Response& res) { res.set_content(reinterpret_cast<const char*>(gzip.data()), gzip.size(), "application/octet-stream"); });
        server.Post("/postNumbers.gz", [&](const httplib::Request& req, httplib::Response& res) {
            const auto body    = std::span<const std::byte>(reinterpret_cast<const std::byte*>(req.body.data()), req.body.size());
            const auto decoded = gr::compression::decompress(body, gr::compression::Format::gzip);
            expect(decoded.has_value());
            if (decoded) {
                expect(eq(expectedString, std::string(reinterpret_cast<const char*>(decoded->data()), decoded->size())));
                postBodyDecoded = true;
            }
            res.set_content("OK", "text/plain");
        });
        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        auto readerExp = fileio::readAsync("http://localhost:8080/getNumbers.gz", fileio::ReaderConfig{.chunkBytes = 11uz});
#if GR_HTTP_ENABLED
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto reader  = std::move(readerExp.value());
            auto results = getReadResult(reader);
            expect(eq(results.errorCounter, 0uz));
            expect(eq(expectedString, joinBytesToString(results.allData)));
        }

        std::vector<std::uint8_t> bytes(expectedString.begin(), expectedString.end());
        auto                      writeResultExp = fileio::write("http://localhost:8080/postNumbers.gz", bytes, fileio::WriterConfig{.compression = fileio::CompressionMode::gzip});
        expect(writeResultExp.has_value());
        expect(postBodyDecoded);
#else
        expect(!readerExp.has_value());
#endif

        server.stop();
        threadServer.join();
    };

    "FileIO - Native http - 404"_test = [&] {
        std::println("FileIO - Native http - 404 begin");

        httplib::Server server;
        server.Get("/return404", [](const httplib::Request, httplib::Response& res) { res.status = httplib::StatusCode::NotFound_404; });
        server.Get("/return404.gz", [](const httplib::Request, httplib::Response& res) {
            res.status = httplib::StatusCode::NotFound_404;
            res.set_content("not gzip", "text/plain");
        });
        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        auto readerExp = fileio::readAsync("http://localhost:8080/return404", {});
#if GR_HTTP_ENABLED
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub        = std::move(readerExp.value());
            auto subResults = getReadResult(sub);
            expect(!sub.cancelRequested());
            expect(eq(subResults.dataCounter, 0uz));
            expect(eq(subResults.errorCounter, 1uz));
            expect(eq(std::string{}, joinBytesToString(subResults.allData)));
        }

        auto gzipReaderExp = fileio::readAsync("http://localhost:8080/return404.gz", {});
        expect(gzipReaderExp.has_value());
        if (gzipReaderExp.has_value()) {
            auto sub        = std::move(gzipReaderExp.value());
            auto subResults = getReadResult(sub);
            expect(!sub.cancelRequested());
            expect(eq(subResults.dataCounter, 0uz));
            expect(eq(subResults.errorCounter, 1uz));
            expect(eq(std::string{}, joinBytesToString(subResults.allData)));
            expect(eq(subResults.errors.size(), 1uz));
            if (!subResults.errors.empty()) {
                expect(neq(subResults.errors.front().find("HTTP 404"), std::string::npos));
                expect(eq(subResults.errors.front().find("gzip"), std::string::npos));
            }
        }
#else
        expect(!readerExp.has_value());
#endif
        server.stop();
        threadServer.join();
        std::println("FileIO - Native http - 404 end");
    };

    "FileIO - Native http - long polling with cancel"_test = [&] {
        std::println("FileIO - Native http - long polling with cancel begin");
        std::string expectedString = createTestString();

        httplib::Server server;
        server.Get("/getNumbers", [&](const httplib::Request&, httplib::Response& res) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            res.set_content(expectedString, "text/plain");
        });

        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        fileio::ReaderConfig config;
        config.chunkBytes  = 1000; // guarantee one chunk per request, 190 bytes per request is expected
        config.longPolling = true;

        auto readerExp = fileio::readAsync("http://localhost:8080/getNumbers", config);
#if GR_HTTP_ENABLED
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto                     sub = std::move(readerExp.value());
            std::atomic<std::size_t> cancelDataCounter{0};

            std::thread cancelThread{[&cancelDataCounter, &sub] {
                while (cancelDataCounter.load(std::memory_order_acquire) < 10) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                sub.cancel();
            }};

            auto subResults = getReadResult(sub, std::numeric_limits<std::size_t>::max(), true, [&cancelDataCounter]() { cancelDataCounter.fetch_add(1, std::memory_order_release); });
            expect(sub.cancelRequested());
            expect(ge(subResults.dataCounter, 9uz));
            expect(eq(subResults.errorCounter, 0uz));

            for (std::size_t i = 0; i < subResults.allData.size(); i++) {
                expect(eq(expectedString, bytesToString(subResults.allData[i])));
            }
            if (cancelThread.joinable()) {
                cancelThread.join();
            }
        }
#else
        expect(!readerExp.has_value());
#endif
        server.stop();
        if (threadServer.joinable()) {
            threadServer.join();
        }
        std::println("FileIO - Native http - long polling with cancel end");
    };

    "FileIO - Native http - long polling with error"_test = [&] {
        std::println("FileIO - Native http - long polling with error begin");
        std::string expectedString = createTestString();

        std::atomic<std::size_t> getNumbersAndErrorCounter{0};
        httplib::Server          server;
        server.Get("/getNumbersAndError", [&](const httplib::Request&, httplib::Response& res) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const std::size_t n = getNumbersAndErrorCounter.fetch_add(1, std::memory_order_release) + 1;
            if (n <= 2) {
                res.status = 200;
                res.set_content(expectedString, "text/plain");
            } else {
                res.status = 500;
            }
        });

        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        fileio::ReaderConfig config;
        config.chunkBytes  = 1000; // 190 bytes per request is expected
        config.longPolling = true;

        auto readerExp = fileio::readAsync("http://localhost:8080/getNumbersAndError", config);
#if GR_HTTP_ENABLED
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub        = std::move(readerExp.value());
            auto subResults = getReadResult(sub);
            expect(!sub.cancelRequested());
            expect(eq(subResults.dataCounter, 2uz));
            expect(eq(subResults.errorCounter, 1uz));

            for (std::size_t i = 0; i < subResults.allData.size(); i++) {
                expect(eq(expectedString, bytesToString(subResults.allData[i])));
            }
        }
#else
        expect(!readerExp.has_value());
#endif
        server.stop();
        if (threadServer.joinable()) {
            threadServer.join();
        }
        std::println("FileIO - Native http - long polling with error end");
    };

    "FileIO - Writer native http POST"_test = [&] {
        std::println("\n\n\nFileIO - Writer native http POST begin");

        const std::string expectedBody   = createTestString();
        const std::string serverResponse = "OK";

        httplib::Server server;
        server.Post("/postNumbers", [&](const httplib::Request& req, httplib::Response& res) {
            expect(eq(req.body, expectedBody));
            res.set_content(serverResponse, "text/plain");
        });
        std::thread serverThread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        std::vector<std::uint8_t> bytes(expectedBody.begin(), expectedBody.end());
        auto                      writeResultExp = fileio::write("http://localhost:8080/postNumbers", bytes, fileio::WriterConfig{});
#if GR_HTTP_ENABLED
        expect(writeResultExp.has_value());
        if (writeResultExp.has_value()) {
            auto res = std::move(writeResultExp.value());
            expect(eq(res.httpStatus, 200l));
            expect(eq(res.httpResponseBody, serverResponse));
        }
#else
        expect(!writeResultExp.has_value());
#endif
        server.stop();
        if (serverThread.joinable()) {
            serverThread.join();
        }

        std::println("FileIO - Writer native http POST end");
    };

    "FileIO - Writer native http POST - error"_test = [&] {
        std::println("FileIO - Writer native http POST - error begin");

        httplib::Server server;
        server.Post("/postError", [&](const httplib::Request& /*req*/, httplib::Response& res) { res.status = httplib::StatusCode::InternalServerError_500; });

        std::thread serverThread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        std::string               body = createTestString();
        std::vector<std::uint8_t> bytes(body.begin(), body.end());
        auto                      writeResultExp = fileio::write("http://localhost:8080/postError", std::span<const std::uint8_t>(bytes.data(), bytes.size()), fileio::WriterConfig{});
        expect(!writeResultExp.has_value()); // should be an error for HTTP 500 OR HTTP disabled
        server.stop();
        if (serverThread.joinable()) {
            serverThread.join();
        }

        std::println("FileIO - Writer native http POST - error end");
    };

#if GR_HTTP_ENABLED
    "FileIO - Native http GET retry after transient 503"_test = [&] {
        const std::string        expectedString = createTestString();
        std::atomic<std::size_t> requestCount{0};

        httplib::Server server;
        server.Get("/retry503ThenOk", [&](const httplib::Request&, httplib::Response& res) {
            const std::size_t n = requestCount.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n < 3) {
                res.status = httplib::StatusCode::ServiceUnavailable_503;
                return;
            }
            res.set_content(expectedString, "text/plain");
        });
        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        fileio::ReaderConfig config;
        config.retry = fileio::RetryPolicy{.initialDelayNs = 1'000'000ull, .maxAttempts = 3};

        auto readerExp = fileio::readAsync("http://localhost:8080/retry503ThenOk", config);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto results = getReadResult(readerExp.value());
            expect(eq(results.errorCounter, 0uz));
            expect(eq(expectedString, joinBytesToString(results.allData)));
            expect(eq(requestCount.load(std::memory_order_relaxed), 3uz));
        }

        server.stop();
        threadServer.join();
    };

    "FileIO - Native http GET 404 default vs shouldRetry"_test = [&] {
        std::atomic<std::size_t> requestCount{0};
        httplib::Server          server;
        server.Get("/retry404", [&](const httplib::Request&, httplib::Response& res) {
            const std::size_t n = requestCount.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n == 1) {
                res.status = httplib::StatusCode::NotFound_404;
                return;
            }
            res.set_content("ok", "text/plain");
        });
        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        fileio::ReaderConfig noOverride;
        noOverride.retry = fileio::RetryPolicy{.initialDelayNs = 1'000'000ull, .maxAttempts = 5};
        auto readerExp   = fileio::readAsync("http://localhost:8080/retry404", noOverride);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto results = getReadResult(readerExp.value());
            expect(eq(results.errorCounter, 1uz));
            expect(eq(requestCount.load(std::memory_order_relaxed), 1uz));
        }

        requestCount.store(0, std::memory_order_relaxed);
        fileio::ReaderConfig withOverride;
        withOverride.retry = fileio::RetryPolicy{
            .initialDelayNs = 1'000'000ull,
            .shouldRetry    = [](long status, cpr::ErrorCode) { return status == 404; },
            .maxAttempts    = 2,
        };
        readerExp = fileio::readAsync("http://localhost:8080/retry404", withOverride);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto results = getReadResult(readerExp.value());
            expect(eq(results.errorCounter, 0uz));
            expect(eq(std::string{"ok"}, joinBytesToString(results.allData)));
            expect(eq(requestCount.load(std::memory_order_relaxed), 2uz));
        }

        server.stop();
        threadServer.join();
    };

    "FileIO - Native http GET no retry after payload published"_test = [&] {
        std::atomic<std::size_t> requestCount{0};
        httplib::Server          server;
        server.Get("/errorBody503", [&](const httplib::Request&, httplib::Response& res) {
            requestCount.fetch_add(1, std::memory_order_relaxed);
            res.status = httplib::StatusCode::ServiceUnavailable_503;
            res.set_content("transient-body", "text/plain");
        });
        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        fileio::ReaderConfig config;
        config.retry = fileio::RetryPolicy{.initialDelayNs = 1'000'000ull, .maxAttempts = 4};

        auto readerExp = fileio::readAsync("http://localhost:8080/errorBody503", config);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto results = getReadResult(readerExp.value());
            expect(eq(results.errorCounter, 1uz));
            expect(eq(requestCount.load(std::memory_order_relaxed), 1uz));
        }

        server.stop();
        threadServer.join();
    };

    "FileIO - Writer native http POST retry"_test = [&] {
        const std::string        expectedBody   = createTestString();
        const std::string        serverResponse = "OK";
        std::atomic<std::size_t> requestCount{0};

        httplib::Server server;
        server.Post("/postRetry", [&](const httplib::Request& req, httplib::Response& res) {
            const std::size_t n = requestCount.fetch_add(1, std::memory_order_relaxed) + 1;
            expect(eq(req.body, expectedBody));
            if (n == 1) {
                res.status = httplib::StatusCode::ServiceUnavailable_503;
                return;
            }
            res.set_content(serverResponse, "text/plain");
        });
        server.Post("/postAlways500", [&](const httplib::Request&, httplib::Response& res) {
            requestCount.fetch_add(1, std::memory_order_relaxed);
            res.status = httplib::StatusCode::InternalServerError_500;
        });
        std::thread serverThread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        std::vector<std::uint8_t> bytes(expectedBody.begin(), expectedBody.end());
        fileio::WriterConfig      config;
        config.retry = fileio::RetryPolicy{.initialDelayNs = 1'000'000ull, .maxAttempts = 2};

        auto writeResultExp = fileio::write("http://localhost:8080/postRetry", bytes, config);
        expect(writeResultExp.has_value());
        if (writeResultExp.has_value()) {
            expect(eq(writeResultExp->httpStatus, 200l));
            expect(eq(writeResultExp->httpResponseBody, serverResponse));
            expect(eq(requestCount.load(std::memory_order_relaxed), 2uz));
        }

        requestCount.store(0, std::memory_order_relaxed);
        config.retry   = fileio::RetryPolicy{.initialDelayNs = 1'000'000ull, .maxAttempts = 3};
        writeResultExp = fileio::write("http://localhost:8080/postAlways500", std::span<const std::uint8_t>(bytes.data(), bytes.size()), config);
        expect(!writeResultExp.has_value());
        expect(eq(requestCount.load(std::memory_order_relaxed), 3uz));

        server.stop();
        serverThread.join();
    };

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    "FileIO - Native https"_test = [&] {
        const std::string           expectedString = createTestString();
        const SelfSignedCertificate selfSigned;
        std::atomic<std::size_t>    requestCount{0};

        httplib::SSLServer server(selfSigned.certificate.get(), selfSigned.key.get());
        expect(server.is_valid());
        server.Get("/getNumbers", [&](const httplib::Request&, httplib::Response& res) {
            requestCount.fetch_add(1, std::memory_order_relaxed);
            res.set_content(expectedString, "text/plain");
        });
        auto threadServer = std::thread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        auto readerExp = fileio::readAsync("https://localhost:8080/getNumbers", {});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto results = getReadResult(readerExp.value());
            expect(eq(results.dataCounter, 0uz));
            expect(eq(results.errors.size(), 1uz));
            if (!results.errors.empty()) {
                expect(neq(results.errors.front().find("PEER_FAILED_VERIFICATION"), std::string::npos));
            }
        }
        expect(eq(requestCount.load(std::memory_order_relaxed), 0uz));

        readerExp = fileio::readAsync("https://localhost:8080/getNumbers", fileio::ReaderConfig{.tlsVerifyPeer = false});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto results = getReadResult(readerExp.value());
            expect(eq(results.errorCounter, 0uz));
            expect(eq(expectedString, joinBytesToString(results.allData)));
        }
        expect(eq(requestCount.load(std::memory_order_relaxed), 1uz));

        server.stop();
        threadServer.join();
    };

    "FileIO - Writer native https POST"_test = [&] {
        const std::string           expectedBody   = createTestString();
        const std::string           serverResponse = "OK";
        const SelfSignedCertificate selfSigned;
        std::atomic<std::size_t>    requestCount{0};

        httplib::SSLServer server(selfSigned.certificate.get(), selfSigned.key.get());
        expect(server.is_valid());
        server.Post("/postNumbers", [&](const httplib::Request& req, httplib::Response& res) {
            requestCount.fetch_add(1, std::memory_order_relaxed);
            expect(eq(req.body, expectedBody));
            res.set_content(serverResponse, "text/plain");
        });
        std::thread serverThread{[&server] { server.listen("localhost", 8080); }};
        server.wait_until_ready();

        std::vector<std::uint8_t> bytes(expectedBody.begin(), expectedBody.end());

        auto writeResultExp = fileio::write("https://localhost:8080/postNumbers", bytes, fileio::WriterConfig{});
        expect(!writeResultExp.has_value());
        if (!writeResultExp.has_value()) {
            expect(neq(writeResultExp.error().message.find("PEER_FAILED_VERIFICATION"), std::string::npos));
        }
        expect(eq(requestCount.load(std::memory_order_relaxed), 0uz));

        writeResultExp = fileio::write("https://localhost:8080/postNumbers", bytes, fileio::WriterConfig{.tlsVerifyPeer = false});
        expect(writeResultExp.has_value());
        if (writeResultExp.has_value()) {
            expect(eq(writeResultExp->httpStatus, 200l));
            expect(eq(writeResultExp->httpResponseBody, serverResponse));
        }
        expect(eq(requestCount.load(std::memory_order_relaxed), 1uz));

        server.stop();
        serverThread.join();
    };
#endif // CPPHTTPLIB_OPENSSL_SUPPORT
#endif // GR_HTTP_ENABLED
};
#endif // !__EMSCRIPTEN__

#ifdef __EMSCRIPTEN__
const boost::ut::suite<"FileIO Emscripten tests"> fileIoEmscriptenTests = [] {
    using namespace std::chrono_literals;
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::algorithm;
    namespace fs = std::filesystem;

    std::thread serverThread{[&]() {
        // see ./fileio_pre.js for the emscripten server implementation
        emscripten_run_script("startServer();");
    }};

    "FileIO - Emscripten reader http"_test = [&] {
        std::println("Emscripten http begin");
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        fileio::ReaderConfig config;
        config.chunkBytes = 11;
        config.httpHeaders.emplace("X-FileIO-Test", "fileio-emscripten");
        config.httpHeaders.emplace("Accept", "text/plain");

        auto readerExp = readAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/getNumbers", config);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto        sub = std::move(readerExp.value());
            std::thread readerThread{[&]() {
                auto subResults = getReadResult(sub);
                expect(!sub.cancelRequested());
                expect(eq(subResults.dataCounter, 18uz)); // 190 bytes / 11 bytes per chunk
                expect(eq(subResults.errorCounter, 0uz));
                expect(eq(createTestString(), joinBytesToString(subResults.allData)));
            }};

            if (readerThread.joinable()) {
                readerThread.join();
            }
        }
        std::println("Emscripten http end");
    };

    "FileIO - Emscripten reader http - 404"_test = [&] {
        std::println("Emscripten http - 404 begin");

        auto readerExp = readAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/return404", {});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto        sub = std::move(readerExp.value());
            std::thread readerThread{[&]() {
                auto subResults = getReadResult(sub);
                expect(!sub.cancelRequested());
                expect(eq(subResults.dataCounter, 0uz));
                expect(eq(subResults.errorCounter, 1uz));
                expect(eq(std::string{}, joinBytesToString(subResults.allData)));
            }};

            if (readerThread.joinable()) {
                readerThread.join();
            }
        }
        std::println("Emscripten http - 404 end");
    };

    "FileIO - Emscripten reader http long polling with cancel"_test = [&] {
        std::println("FileIO - Emscripten http long polling with cancel begin");
        std::string          expectedString = createTestString();
        fileio::ReaderConfig config;
        config.chunkBytes  = 1000; // expected data is 190 bytes per request
        config.longPolling = true;

        auto readerExp = readAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/getNumbers", config);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub = std::move(readerExp.value());

            std::atomic<std::size_t> cancelDataCounter{0};

            std::thread cancelThread{[&cancelDataCounter, &sub] {
                while (cancelDataCounter.load(std::memory_order_acquire) < 10) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                sub.cancel();
            }};

            std::thread readerThread{[&]() {
                auto subResults = getReadResult(sub, std::numeric_limits<std::size_t>::max(), true, [&cancelDataCounter]() { cancelDataCounter.fetch_add(1, std::memory_order_release); });
                expect(sub.cancelRequested());
                expect(ge(subResults.dataCounter, 9uz));
                expect(eq(subResults.errorCounter, 0uz));

                for (std::size_t i = 0; i < subResults.allData.size(); i++) {
                    expect(eq(expectedString, bytesToString(subResults.allData[i])));
                }
            }};

            if (cancelThread.joinable()) {
                cancelThread.join();
            };

            if (readerThread.joinable()) {
                readerThread.join();
            }
        }
        std::println("FileIO - Emscripten http long polling with cancel end");
    };

    "FileIO - Emscripten reader http long polling with error"_test = [&] {
        std::println("FileIO - Emscripten http long polling with error begin");
        std::string          expectedString = createTestString();
        fileio::ReaderConfig config;
        config.chunkBytes  = 1000; // expected data is 190 bytes per request
        config.longPolling = true;

        auto readerExp = readAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/getNumbersAndError", config);
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto        sub = std::move(readerExp.value());
            std::thread readerThread{[&]() {
                auto subResults = getReadResult(sub);
                expect(!sub.cancelRequested());
                expect(eq(subResults.dataCounter, 2uz));
                expect(eq(subResults.errorCounter, 1uz));

                for (std::size_t i = 0; i < subResults.allData.size(); i++) {
                    expect(eq(expectedString, bytesToString(subResults.allData[i])));
                }
            }};

            if (readerThread.joinable()) {
                readerThread.join();
            }
        }
        std::println("FileIO - Emscripten http long polling with error end");
    };

    "FileIO - Emscripten reader http with cancel"_test = [&] {
        std::println("Emscripten http with cancel");

        auto readerExp = readAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/getNumbersTimeout1s", fileio::ReaderConfig{});
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto        sub = std::move(readerExp.value());
            std::thread readerThread{[&sub]() {
                auto subResults = getReadResult(sub);
                expect(sub.cancelRequested());
                expect(eq(subResults.dataCounter, 0uz));
                expect(eq(subResults.errorCounter, 0uz));
            }};
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            sub.cancel();

            if (readerThread.joinable()) {
                readerThread.join();
            }
        }
        std::println("Emscripten http with cancel end");
    };

    "FileIO - Emscripten writer http"_test = [&] {
        std::println("FileIO - Emscripten writer http POST begin");

        std::string               body = createTestString();
        std::vector<std::uint8_t> bytes(body.begin(), body.end());

        auto writerExp = writeAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/postNumbers", bytes, fileio::WriterConfig{});
        expect(writerExp.has_value());
        if (writerExp.has_value()) {
            auto        writer = std::move(writerExp.value());
            std::thread writerThread{[&writer]() {
                writer.wait();
                auto resExp = writer.result();
                expect(resExp.has_value());
                if (resExp.has_value()) {
                    auto res = std::move(resExp.value());
                    expect(eq(res.httpStatus, 200l));
                    expect(eq(res.httpResponseBody, std::string{"OK"}));
                }
            }};
            if (writerThread.joinable()) {
                writerThread.join();
            }
        }

        std::println("FileIO - Emscripten writer http POST end");
    };

    "FileIO - Emscripten writer http with error"_test = [&] {
        std::println("FileIO - Emscripten writer http POST - error begin");

        std::string               body = createTestString();
        std::vector<std::uint8_t> bytes(body.begin(), body.end());

        auto writerExp = writeAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/doesNotExists", bytes, fileio::WriterConfig{});
        expect(writerExp.has_value());
        if (writerExp.has_value()) {
            auto        writer = std::move(writerExp.value());
            std::thread writerThread{[&writer]() {
                writer.wait();
                auto resExp = writer.result();
                expect(!resExp.has_value());
            }};
            if (writerThread.joinable()) {
                writerThread.join();
            }
        }

        std::println("FileIO - Emscripten writer http POST - error end");
    };

    "FileIO - Emscripten reader http immediate handle destruction"_test = [&] {
        std::println("FileIO - Emscripten reader immediate handle destruction begin");

        for (std::size_t i = 0; i < 8; i++) {
            auto readerExp = readAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/getNumbers", fileio::ReaderConfig{});
            expect(readerExp.has_value());
            if (readerExp.has_value()) {
                // Intentionally drop Reader immediately after starting async request.
                [[maybe_unused]] auto reader = std::move(readerExp.value());
            }
        }
        std::this_thread::sleep_for(2000ms);
        std::println("FileIO - Emscripten reader immediate handle destruction end");
    };

    "FileIO - Emscripten writer http immediate handle destruction"_test = [&] {
        std::println("FileIO - Emscripten writer immediate handle destruction begin");

        std::string               body = createTestString();
        std::vector<std::uint8_t> bytes(body.begin(), body.end());
        for (std::size_t i = 0; i < 8; i++) {
            auto writerExp = writeAsyncEmscriptenHttpWorkerThread("http://127.0.0.1:8080/postNumbers", bytes, fileio::WriterConfig{});
            expect(writerExp.has_value());
            if (writerExp.has_value()) {
                // Intentionally drop Writer immediately after starting async request.
                [[maybe_unused]] auto writer = std::move(writerExp.value());
            }
        }
        std::this_thread::sleep_for(2000ms);
        std::println("FileIO - Emscripten writer immediate handle destruction end");
    };

    emscripten_run_script("stopServer();");
    if (serverThread.joinable()) {
        serverThread.join();
    }
};
#endif

const boost::ut::suite<"FileIO Memory Source tests"> fileIoMemorySourceTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::algorithm;

    "FileIO - Memory source"_test = [&] {
        std::println("FileIO - Memory source begin");
        std::string expectedString = createTestString();

        fileio::ReaderConfig config;
        config.chunkBytes = 11;

        std::vector<std::uint8_t> bytes(expectedString.begin(), expectedString.end());
        auto                      readerExp = fileio::readAsync(std::span<const std::uint8_t>(bytes.data(), bytes.size()), config, "<memory:test>");
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto sub        = std::move(readerExp.value());
            auto subResults = getReadResult(sub, std::numeric_limits<std::size_t>::max(), false);
            expect(!sub.cancelRequested());
            expect(eq(subResults.dataCounter, 18uz)); // 190 bytes / 11 bytes per chunk
            expect(eq(subResults.errorCounter, 0uz));
            expect(eq(expectedString, joinBytesToString(subResults.allData)));
        }
        std::println("FileIO - Memory source end");
    };

    "FileIO - Memory source gzip auto decompression"_test = [&] {
        const std::string         expectedString = "memory-gzip:" + createTestString();
        std::vector<std::uint8_t> plain(expectedString.begin(), expectedString.end());
        const auto                compressed = gr::compression::compress(std::as_bytes(std::span<const std::uint8_t>(plain)), gr::compression::Format::gzip);
        expect(compressed.has_value());
        if (!compressed) {
            return;
        }
        const auto gzip = toUint8Bytes(*compressed);

        auto readerExp = fileio::readAsync(std::span<const std::uint8_t>(gzip), fileio::ReaderConfig{.chunkBytes = 9uz, .offset = 7uz}, "memory:test.gz");
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto reader  = std::move(readerExp.value());
            auto results = getReadResult(reader);
            expect(eq(results.errorCounter, 0uz));
            expect(eq(expectedString.substr(7uz), joinBytesToString(results.allData)));
        }

        auto rawReaderExp = fileio::readAsync(std::span<const std::uint8_t>(gzip), fileio::ReaderConfig{.compression = fileio::CompressionMode::none}, "memory:test.gz");
        expect(rawReaderExp.has_value());
        if (rawReaderExp.has_value()) {
            auto       reader  = std::move(rawReaderExp.value());
            auto       results = getReadResult(reader);
            const auto raw     = joinByteChunks(results.allData);
            expect(eq(results.errorCounter, 0uz));
            expect(eq(raw.size(), gzip.size()));
            expect(std::ranges::equal(raw, gzip));
        }

        auto cappedReaderExp = fileio::readAsync(std::span<const std::uint8_t>(gzip), fileio::ReaderConfig{.maxDecompressedBytes = expectedString.size() - 1UZ}, "memory:test.gz");
        expect(cappedReaderExp.has_value());
        if (cappedReaderExp.has_value()) {
            auto reader  = std::move(cappedReaderExp.value());
            auto results = getReadResult(reader);
            expect(eq(results.dataCounter, 0uz));
            expect(eq(results.errorCounter, 1uz));
        }
    };

    "FileIO - Memory source insufficient buffer returns error"_test = [&] {
        std::string          expectedString = createTestString().substr(0, 33);
        fileio::ReaderConfig config;
        config.chunkBytes    = 11uz;
        config.bufferMinSize = 3uz; // requires 4 slots

        std::vector<std::uint8_t> bytes(expectedString.begin(), expectedString.end());
        auto                      readerExp = fileio::readAsync(std::span<const std::uint8_t>(bytes.data(), bytes.size()), config, "<memory:small-buffer>");
        expect(!readerExp.has_value());
    };

    "FileIO - Memory source chunk alignment"_test = [&] {
        const std::string payload = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZab";

        fileio::ReaderConfig config;
        config.chunkBytes          = 9uz;
        config.chunkAlignmentBytes = 4uz;

        std::vector<std::uint8_t> bytes(payload.begin(), payload.end());
        auto                      readerExp = fileio::readAsync(std::span<const std::uint8_t>(bytes.data(), bytes.size()), config, "<memory:aligned>");
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto                           reader        = std::move(readerExp.value());
            auto                           subResults    = getReadResult(reader);
            const std::vector<std::size_t> expectedSizes = {8uz, 8uz, 8uz, 8uz, 4uz, 2uz};

            expect(!reader.cancelRequested());
            expect(eq(subResults.errorCounter, 0uz));
            expect(eq(payload, joinBytesToString(subResults.allData)));
            expect(eq(subResults.allData.size(), expectedSizes.size()));
            for (std::size_t i = 0; i < expectedSizes.size(); ++i) {
                expect(eq(subResults.allData[i].size(), expectedSizes[i]));
            }
        }
    };

    "FileIO - Memory source publishes final pending bytes"_test = [&] {
        const std::string payload = "abc";

        fileio::ReaderConfig config;
        config.chunkBytes          = 9uz;
        config.chunkAlignmentBytes = 4uz;

        std::vector<std::uint8_t> bytes(payload.begin(), payload.end());
        auto                      readerExp = fileio::readAsync(std::span<const std::uint8_t>(bytes.data(), bytes.size()), config, "<memory:final-pending>");
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto reader     = std::move(readerExp.value());
            auto subResults = getReadResult(reader);

            expect(!reader.cancelRequested());
            expect(eq(subResults.errorCounter, 0uz));
            expect(eq(payload, joinBytesToString(subResults.allData)));
            expect(eq(subResults.allData.size(), 1uz));
            expect(eq(subResults.allData[0].size(), 3uz));
        }
    };
};

const boost::ut::suite<"FileIO error tests"> fileIoErrorTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::algorithm;

    "FileIO - Reader with wrong uri"_test = [&] {
        std::println("FileIO - Reader with wrong uri begin");

        auto readerExp = fileio::readAsync("wrong_sch://wrong_uri", fileio::ReaderConfig{});
        expect(!readerExp.has_value());
        std::println("FileIO - Reader with wrong uri end");
    };

    "FileIO - Writer with wrong uri"_test = [&] {
        std::println("FileIO - Writer with wrong begin");

        std::vector<std::uint8_t> data      = {0, 1, 2, 3, 4, 5};
        auto                      writerExp = fileio::writeAsync("wrong_sch://wrong_uri", data, fileio::WriterConfig{});
        expect(!writerExp.has_value());
        std::println("FileIO - Writer with wrong end");
    };

    "FileIO - poll maxSize too small"_test = [&] {
        using namespace boost::ut;
        using namespace gr;
        using namespace gr::algorithm;

        std::string expectedString = createTestString();

        fileio::ReaderConfig config;
        config.chunkBytes = 1000uz;

        std::vector<std::uint8_t> bytes(expectedString.begin(), expectedString.end());
        auto                      readerExp = fileio::readAsync(std::span<const std::uint8_t>(bytes.data(), bytes.size()), config, "<memory:maxSize>");
        expect(readerExp.has_value());
        if (readerExp.has_value()) {
            auto                       sub                   = std::move(readerExp.value());
            bool                       finished              = false;
            std::size_t                dataCounter           = 0;
            std::size_t                errorCounter          = 0;
            std::size_t                requiredOutputCounter = 0;
            std::optional<std::size_t> lastRequiredOutputSize;
            while (!finished) {
                const std::size_t maxSize = errorCounter < 5 ? 2uz : 1000uz;

                sub.poll(
                    [&finished, &dataCounter, &errorCounter, &requiredOutputCounter, &lastRequiredOutputSize](const auto& res) {
                        finished = res.isFinal;
                        if (res.requiredOutputSize.has_value()) {
                            requiredOutputCounter++;
                            lastRequiredOutputSize = res.requiredOutputSize;
                        }
                        if (res.data.has_value()) {
                            auto data = res.data.value();
                            if (!data.empty()) {
                                dataCounter++;
                            }
                        } else {
                            errorCounter++;
                            std::println("Expected error: {}", res.data.error().message);
                        }
                    },
                    maxSize, false);
            }
            expect(eq(dataCounter, 1uz));
            expect(ge(errorCounter, 5uz));
            expect(eq(requiredOutputCounter, errorCounter));
            expect(lastRequiredOutputSize.has_value());
            if (lastRequiredOutputSize.has_value()) {
                expect(eq(*lastRequiredOutputSize, 190uz));
            }
        }
    };
};

int main() { //
    return boost::ut::cfg<>.run();
}
