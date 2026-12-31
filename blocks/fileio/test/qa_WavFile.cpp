#include <boost/ut.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <csignal>
#include <sys/resource.h>
#endif

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Mux.hpp>
#include <gnuradio-4.0/fileio/WavBlocks.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>
#include <gnuradio-4.0/trigger/SchmittTrigger.hpp>

#include <httplib.h>

using namespace boost::ut;
using namespace std::chrono_literals;

void appendLe16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    bytes.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
}

void appendLe32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    bytes.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
    bytes.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    bytes.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

void appendText(std::vector<std::uint8_t>& bytes, std::string_view text) { bytes.insert(bytes.end(), text.begin(), text.end()); }

void appendChunk(std::vector<std::uint8_t>& bytes, std::string_view id, std::span<const std::uint8_t> chunkBytes) {
    appendText(bytes, id);
    appendLe32(bytes, static_cast<std::uint32_t>(chunkBytes.size()));
    bytes.insert(bytes.end(), chunkBytes.begin(), chunkBytes.end());
    if ((chunkBytes.size() & 1U) != 0U) {
        bytes.push_back(0U);
    }
}

void patchLe32(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t value) {
    bytes[offset + 0U] = static_cast<std::uint8_t>(value & 0xFFU);
    bytes[offset + 1U] = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
    bytes[offset + 2U] = static_cast<std::uint8_t>((value >> 16U) & 0xFFU);
    bytes[offset + 3U] = static_cast<std::uint8_t>((value >> 24U) & 0xFFU);
}

std::vector<std::uint8_t> encodePcm8(const std::vector<std::uint8_t>& samples) { return samples; }

std::vector<std::uint8_t> encodePcm16(const std::vector<std::int16_t>& samples) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(samples.size() * sizeof(std::int16_t));
    for (const auto sample : samples) {
        appendLe16(bytes, static_cast<std::uint16_t>(sample));
    }
    return bytes;
}

std::vector<std::uint8_t> encodePcm24(const std::vector<std::int32_t>& samples) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(samples.size() * 3U);
    for (const auto sample : samples) {
        const auto value = static_cast<std::uint32_t>(sample);
        bytes.push_back(static_cast<std::uint8_t>(value & 0xFFU));
        bytes.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
        bytes.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    }
    return bytes;
}

std::vector<std::uint8_t> encodePcm32(const std::vector<std::int32_t>& samples) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(samples.size() * sizeof(std::int32_t));
    for (const auto sample : samples) {
        appendLe32(bytes, static_cast<std::uint32_t>(sample));
    }
    return bytes;
}

std::vector<std::uint8_t> encodeFloat32(const std::vector<float>& samples) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(samples.size() * sizeof(float));
    for (const auto sample : samples) {
        appendLe32(bytes, std::bit_cast<std::uint32_t>(sample));
    }
    return bytes;
}

std::vector<std::uint8_t> makeWav(std::uint16_t formatTag, std::uint16_t channels, std::uint16_t bitsPerSample, std::uint32_t sampleRate, const std::vector<std::uint8_t>& dataBytes, bool addJunkChunk = false) {
    std::vector<std::uint8_t> bytes;
    appendText(bytes, "RIFF");
    appendLe32(bytes, 0U);
    appendText(bytes, "WAVE");

    std::vector<std::uint8_t> fmt;
    const std::uint32_t       byteRate   = sampleRate * channels * (bitsPerSample / 8U);
    const std::uint16_t       blockAlign = static_cast<std::uint16_t>(channels * (bitsPerSample / 8U));
    appendLe16(fmt, formatTag);
    appendLe16(fmt, channels);
    appendLe32(fmt, sampleRate);
    appendLe32(fmt, byteRate);
    appendLe16(fmt, blockAlign);
    appendLe16(fmt, bitsPerSample);
    appendChunk(bytes, "fmt ", fmt);

    if (addJunkChunk) {
        static constexpr std::array<std::uint8_t, 5U> junk{{'h', 'e', 'l', 'l', 'o'}};
        appendChunk(bytes, "JUNK", junk);
    }

    appendChunk(bytes, "data", dataBytes);
    patchLe32(bytes, 4U, static_cast<std::uint32_t>(bytes.size() - 8U));
    return bytes;
}

struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::string writeTempAudioFile(std::span<const std::uint8_t> bytes) {
    const auto    path = std::filesystem::temp_directory_path() / std::format("gr4-wav-{}.wav", std::chrono::steady_clock::now().time_since_epoch().count());
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
    return path.string();
}

template<typename T>
struct WavSourceTestCase {
    std::string_view          name;
    std::vector<std::uint8_t> wavBytes;
    std::vector<T>            expectedSamples;
    float                     sampleRate;
    gr::Size_t                numChannels;
};

void expectSingleFormatTag(const std::vector<gr::testing::OwningTag>& tags, float sampleRate, gr::Size_t numChannels, std::string_view caseName) {
    expect(ge(tags.size(), 1U)) << caseName;
    if (tags.empty()) {
        return;
    }
    expect(eq(gr::test::getValueOrFail<float>(tags[0].map.find_value(gr::tag::kSampleRate).value()), sampleRate)) << caseName;
    expect(eq(gr::test::getValueOrFail<gr::Size_t>(tags[0].map.find_value(gr::tag::kNumChannels).value()), numChannels)) << caseName;
}

template<typename TSource, typename T, typename TSampleCheck>
void runLocalSourceCases(const std::vector<WavSourceTestCase<T>>& cases, TSampleCheck&& sampleCheck) {
    for (const auto& testCase : cases) {
        const auto caseName = std::format("{} / {}", gr::meta::type_name<TSource>(), testCase.name);
        TempFile   file{writeTempAudioFile(testCase.wavBytes)};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<TSource>({{"uri", file.path.string()}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<T, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value()) << caseName;

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << caseName;
        expect(sched.runAndWait().has_value()) << caseName;

        sampleCheck(std::vector<T>(sink._samples.begin(), sink._samples.end()), testCase.expectedSamples, caseName);
        expectSingleFormatTag(sink._tags, testCase.sampleRate, testCase.numChannels, caseName);
    }
}

struct TempFolder {
    std::filesystem::path path = std::filesystem::temp_directory_path() / std::format("gr4-wav-folder-{}", std::chrono::steady_clock::now().time_since_epoch().count());
    TempFolder() { std::filesystem::create_directories(path); }
    ~TempFolder() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    void publish(std::string_view name, std::span<const std::uint8_t> bytes) const { // written aside, then renamed, so a listing never sees half a file
        const auto    staging = path.parent_path() / std::format("{}-{}", path.filename().string(), name);
        std::ofstream file(staging, std::ios::binary);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        file.close();
        std::filesystem::rename(staging, path / name);
    }
};

struct WatchedSink : gr::Block<WatchedSink> {
    gr::PortIn<float> in;

    GR_MAKE_REFLECTABLE(WatchedSink, in);

    std::vector<float> samples;
    gr::Sequence       largestSample{0};
    gr::Sequence       sampleCount{0};

    void processOne(float x) {
        samples.push_back(x);
        sampleCount.incrementAndGet();
        if (x > static_cast<float>(largestSample.value())) {
            largestSample.setValue(static_cast<std::size_t>(x));
        }
    }
};

bool waitUntil(auto&& condition, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!condition() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    return condition();
}

std::expected<void, gr::Error> runSchedulerFor(gr::scheduler::Simple<>& sched, std::chrono::milliseconds duration) {
    std::optional<std::expected<void, gr::Error>> result;
    auto                                          schedThread = std::thread([&sched, &result] { result = sched.runAndWait(); });
    std::this_thread::sleep_for(duration);
    sched.requestStop();
    schedThread.join();
    return std::move(*result);
}

using gr::blocks::fileio::detail::readLe32;

std::vector<std::uint8_t> fileBytes(const std::filesystem::path& file) {
    std::vector<std::uint8_t> bytes(static_cast<gr::Size_t>(std::filesystem::file_size(file)));
    std::ifstream(file, std::ios::binary).read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

std::uint32_t readLe32At(const std::filesystem::path& file, std::size_t offset) {
    const std::vector<std::uint8_t> bytes = fileBytes(file);
    return readLe32(std::span(bytes).subspan(offset, 4UZ));
}

std::vector<std::filesystem::path> wavFilesIn(const std::filesystem::path& folder) { // as WavSource lists a folder
    std::vector<std::filesystem::path> files = std::filesystem::directory_iterator(folder) | std::views::transform([](const auto& entry) { return entry.path(); }) | std::views::filter([](const auto& path) { return path.extension() == ".wav"; }) | std::ranges::to<std::vector>();
    std::ranges::sort(files);
    return files;
}

template<typename T>
std::vector<T> storedSamples(const std::filesystem::path& file, std::size_t headerBytes) {
    const std::vector<std::uint8_t> bytes = fileBytes(file);
    std::vector<T>                  samples((bytes.size() - headerBytes) / sizeof(T));
    std::memcpy(samples.data(), bytes.data() + headerBytes, samples.size() * sizeof(T));
    return samples;
}

gr::property_map rangeTag(float range) { return {{std::string(gr::tag::kSignalMin.key()), -range}, {std::string(gr::tag::kSignalMax.key()), range}}; }

constexpr std::size_t countsHeaderBytes(std::size_t channels) { return 88UZ + 4UZ * channels; } // with `scal`
constexpr std::size_t kPlainHeaderBytes = 80UZ;                                                 // without

/// WavSource into one Demux output per channel, each into its WavSink input, recording from the first sample to the end of the stream
template<typename T>
std::filesystem::path recordThroughDemux(const std::filesystem::path& input, std::size_t nChannels, const std::filesystem::path& folder) {
    gr::Graph graph;
    auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<T>>({{"uri", input.string()}});
    auto&     split  = graph.emplaceBlock<gr::basic::Demux<T>>({{"lengths", std::vector<gr::Size_t>(nChannels, 1U)}});
    auto&     sink   = graph.emplaceBlock<gr::blocks::fileio::WavSink<T>>({{"inputs", static_cast<gr::Size_t>(nChannels)}, {"num_channels", static_cast<gr::Size_t>(nChannels)}, {"duration", 1e3}, {"folder", folder.string()}, {"file_prefix", std::string("take")}, {"record", true}});
    expect(graph.connect<"out", "in">(source, split).has_value());
    for (std::size_t channel = 0UZ; channel < nChannels; ++channel) {
        expect(graph.connect(split, std::format("out#{}", channel), sink, std::format("inputs#{}", channel)).has_value());
    }
    gr::scheduler::Simple<> sched;
    expect(sched.exchange(std::move(graph)).has_value());
    expect(sched.runAndWait().has_value());
    return sink.last_file.value;
}

struct BurstSource : gr::Block<BurstSource> { // 500 zeros in one call, with a tag at the first and at the 300th
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(BurstSource, out);

    gr::property_map first;
    gr::property_map at300;

    gr::work::Status processBulk(gr::OutputSpanLike auto& output) {
        std::ranges::fill(output | std::views::take(500UZ), 0.f);
        output.publishTag(first, 0UZ);
        output.publishTag(at300, 300UZ);
        output.publish(500UZ);
        return gr::work::Status::DONE;
    }
};

struct ChunkedSource : gr::Block<ChunkedSource> { // 500 fives, 100 a call
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(ChunkedSource, out);

    std::size_t sent = 0UZ;

    gr::work::Status processBulk(gr::OutputSpanLike auto& output) {
        std::ranges::fill(output | std::views::take(100UZ), 5.f);
        output.publish(100UZ);
        sent += 100UZ;
        return sent < 500UZ ? gr::work::Status::OK : gr::work::Status::DONE;
    }
};

struct SilentSource : gr::Block<SilentSource> {
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(SilentSource, out);

    gr::work::Status processBulk(gr::OutputSpanLike auto& output) {
        output.publish(0UZ);
        return gr::work::Status::OK;
    }
};

const boost::ut::suite<"WAV file blocks"> _wavFileTests = [] {
    using namespace boost::ut;

    "Local WAV sources"_test = [] {
        constexpr std::string_view caseName = "gr::blocks::fileio::WavSource<std::int16_t>";

        const std::vector<std::int16_t> reference{0, 16384, -16384, 32767};
        const std::uint32_t             sampleRate = 8000U;

        const auto wavBytes = makeWav(1U, 1U, 16U, sampleRate, encodePcm16(reference));
        TempFile   file{writeTempAudioFile(wavBytes)};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<std::int16_t>>({{"uri", file.path.string()}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<std::int16_t, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value()) << caseName;

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << caseName;
        expect(sched.runAndWait().has_value()) << caseName;

        expect(eq(std::vector<std::int16_t>(sink._samples.begin(), sink._samples.end()), reference)) << caseName;
        expectSingleFormatTag(sink._tags, static_cast<float>(sampleRate), 1U, caseName);
    };

    "PCM16 sources handle channels and pre-data chunks"_test = [] {
        const std::vector<WavSourceTestCase<std::int16_t>> cases{
            {"stereo pcm16", makeWav(1U, 2U, 16U, 22050U, encodePcm16(std::vector<std::int16_t>{0, 1000, -1000, 2000, -2000, 3000})), {0, 1000, -1000, 2000, -2000, 3000}, 22050.f, 2U},
            {"three channel pcm16", makeWav(1U, 3U, 16U, 32000U, encodePcm16(std::vector<std::int16_t>{100, 200, 300, -100, -200, -300})), {100, 200, 300, -100, -200, -300}, 32000.f, 3U},
            {"junk chunk before data", makeWav(1U, 1U, 16U, 44100U, encodePcm16(std::vector<std::int16_t>{0, 2000, -2000, 4000}), true), {0, 2000, -2000, 4000}, 44100.f, 1U},
        };

        runLocalSourceCases<gr::blocks::fileio::WavSource<std::int16_t>>(cases, [](const auto& actual, const auto& expected, std::string_view name) { expect(eq(actual, expected)) << name; });
    };

    "WavSource reads non-16-bit WAV variants as float, PCM normalised to full scale"_test = [] {
        const std::vector<WavSourceTestCase<float>> cases{
            {"pcm8 mono with data padding", makeWav(1U, 1U, 8U, 8000U, encodePcm8(std::vector<std::uint8_t>{0U, 128U, 255U})), {-1.0f, 0.0f, 127.0f / 128.0f}, 8000.f, 1U},
            {"pcm24 mono", makeWav(1U, 1U, 24U, 16000U, encodePcm24(std::vector<std::int32_t>{0, 4'194'304, -4'194'304})), {0.0f, 0.5f, -0.5f}, 16000.f, 1U},
            {"pcm32 mono", makeWav(1U, 1U, 32U, 48000U, encodePcm32(std::vector<std::int32_t>{0, 1'073'741'824, -1'073'741'824})), {0.0f, 0.5f, -0.5f}, 48000.f, 1U},
            {"float32 mono", makeWav(3U, 1U, 32U, 9600U, encodeFloat32(std::vector<float>{-1.0f, 0.0f, 0.5f, 1.0f})), {-1.0f, 0.0f, 0.5f, 1.0f}, 9600.f, 1U},
            {"float32 beyond full scale keeps its values", makeWav(3U, 1U, 32U, 9600U, encodeFloat32(std::vector<float>{0.0f, 7.0f, 400.0f, -400.0f})), {0.0f, 7.0f, 400.0f, -400.0f}, 9600.f, 1U},
        };

        runLocalSourceCases<gr::blocks::fileio::WavSource<float>>(cases, [](const auto& actual, const auto& expected, std::string_view name) {
            expect(eq(actual.size(), expected.size())) << name;
            for (std::size_t i = 0U; i < expected.size(); ++i) {
                expect(approx(actual[i], expected[i], 1e-6f)) << name;
            }
        });
    };

    "WavSink<int16_t> records each channel's counts, which WavSource reads back with their rate and channel count"_test = [] {
        const std::vector<std::int16_t> reference{0, 1000, -1000, 2000, -2000, 3000};
        TempFile                        inputFile{writeTempAudioFile(makeWav(1U, 2U, 16U, 22050U, encodePcm16(reference)))};
        const TempFolder                folder;

        const std::filesystem::path recorded = recordThroughDemux<std::int16_t>(inputFile.path, 2UZ, folder.path);
        expect(eq(storedSamples<std::int16_t>(recorded, kPlainHeaderBytes), reference)) << "16-bit counts without `scal`, interleaved";

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<std::int16_t>>({{"uri", recorded.string()}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<std::int16_t, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());
        expect(eq(std::vector<std::int16_t>(sink._samples.begin(), sink._samples.end()), reference));
        expectSingleFormatTag(sink._tags, 22050.f, 2U, "WavSink<int16_t> read back");
    };

    "WavSink<float> records IEEE float32 when its inputs announce no range"_test = [] {
        const std::vector<float> reference{-1.0f, 0.0f, 0.5f, 1.0f};
        TempFile                 inputFile{writeTempAudioFile(makeWav(3U, 1U, 32U, 9600U, encodeFloat32(reference)))};
        const TempFolder         folder;

        const std::filesystem::path     recorded = recordThroughDemux<float>(inputFile.path, 1UZ, folder.path);
        const std::vector<std::uint8_t> bytes    = fileBytes(recorded);
        const auto                      format   = gr::blocks::fileio::detail::parseWavFmtChunk(std::span(bytes).subspan(56UZ, 16UZ));
        expect(fatal(format.has_value()));
        expect(eq(format->formatTag, 3U) && eq(format->bitsPerSample, 32U) && eq(format->sampleRate, 9600U));
        expect(eq(storedSamples<float>(recorded, kPlainHeaderBytes), reference));
    };

    "sixteen channel float WAV preserves every sample, channel and format field at 48 kHz"_test = [] {
        constexpr std::size_t kChannels = 16UZ;
        constexpr std::size_t kFrames   = 4097UZ;
        std::vector<float>    reference(kFrames * kChannels);
        for (std::size_t frame = 0UZ; frame < kFrames; ++frame) {
            for (std::size_t channel = 0UZ; channel < kChannels; ++channel) {
                reference[frame * kChannels + channel] = static_cast<float>(static_cast<int>(frame * kChannels + channel) - 32768) / 65536.f;
            }
        }
        TempFile         inputFile{writeTempAudioFile(makeWav(3U, 16U, 32U, 48000U, encodeFloat32(reference)))};
        const TempFolder folder;

        const std::filesystem::path     recorded = recordThroughDemux<float>(inputFile.path, kChannels, folder.path);
        const std::vector<std::uint8_t> bytes    = fileBytes(recorded);
        expect(fatal(eq(bytes.size(), kPlainHeaderBytes + reference.size() * sizeof(float))));
        expect(std::ranges::equal(std::span(bytes).first(4UZ), std::string_view("RIFF")) && std::ranges::equal(std::span(bytes).subspan(8UZ, 8UZ), std::string_view("WAVEJUNK")));
        expect(eq(readLe32(std::span(bytes).subspan(4UZ, 4UZ)), static_cast<std::uint32_t>(bytes.size() - 8UZ))) << "the RIFF size counts all after its own field";
        const auto format = gr::blocks::fileio::detail::parseWavFmtChunk(std::span(bytes).subspan(56UZ, 16UZ));
        expect(fatal(format.has_value()));
        expect(eq(format->formatTag, 3U) && eq(format->channels, 16U) && eq(format->sampleRate, 48000U) && eq(format->blockAlign, 64U) && eq(format->bitsPerSample, 32U));
        expect(std::ranges::equal(std::span(bytes).subspan(72UZ, 4UZ), std::string_view("data")));
        expect(eq(readLe32(std::span(bytes).subspan(76UZ, 4UZ)), static_cast<std::uint32_t>(reference.size() * sizeof(float))));
        expect(eq(storedSamples<float>(recorded, kPlainHeaderBytes), reference)) << "interleaved float32 as the inputs delivered them";
    };

    "a sixteen-channel audio payload larger than the header limit preserves every sample"_test = [] {
        constexpr std::size_t kChannels = 16UZ;
        constexpr std::size_t kFrames   = 32769UZ;
        std::vector<float>    reference(kFrames * kChannels);
        for (std::size_t frame = 0UZ; frame < kFrames; ++frame) {
            for (std::size_t channel = 0UZ; channel < kChannels; ++channel) {
                reference[frame * kChannels + channel] = static_cast<float>(static_cast<int>(frame % 1024UZ * kChannels + channel) - 8192) / 32768.f;
            }
        }
        const std::vector<WavSourceTestCase<float>> cases{{"large sixteen-channel float32 payload", makeWav(3U, 16U, 32U, 48000U, encodeFloat32(reference)), reference, 48000.f, 16U}};
        runLocalSourceCases<gr::blocks::fileio::WavSource<float>>(cases, [](const auto& actual, const auto& expected, std::string_view name) {
            expect(fatal(eq(actual.size(), expected.size()))) << name;
            expect(eq(actual, expected)) << name;
        });
    };

    "the header limit counts metadata and excludes the audio payload"_test = [] {
        constexpr std::size_t    kHeaderLimitBytes = 1024UZ * 1024UZ;
        constexpr std::size_t    kFixedHeaderBytes = 52UZ;
        const std::vector<float> reference{0.f, 0.5f};
        const auto               payload = encodeFloat32(reference);
        const auto               wav     = makeWav(3U, 1U, 32U, 48000U, payload);
        struct HeaderCase {
            std::size_t headerBytes;
            bool        includeData;
            bool        valid;
        };
        for (const auto testCase : {HeaderCase{kHeaderLimitBytes, true, true}, HeaderCase{kHeaderLimitBytes + 2UZ, true, false}, HeaderCase{kHeaderLimitBytes + 16UZ, false, false}}) {
            std::vector<std::uint8_t> bytes(wav.begin(), wav.begin() + 36);
            appendChunk(bytes, "JUNK", std::vector<std::uint8_t>(testCase.headerBytes - kFixedHeaderBytes));
            if (testCase.includeData) {
                appendChunk(bytes, "data", payload);
            }
            patchLe32(bytes, 4UZ, static_cast<std::uint32_t>(bytes.size() - 8UZ));
            TempFile  file{writeTempAudioFile(bytes)};
            gr::Graph graph;
            auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", file.path.string()}});
            auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
            expect(fatal(graph.connect<"out", "in">(source, sink).has_value()));
            gr::scheduler::Simple<> scheduler;
            expect(fatal(scheduler.exchange(std::move(graph)).has_value()));
            const auto result = scheduler.runAndWait();
            expect(eq(result.has_value(), testCase.valid));
            if (testCase.valid) {
                expect(eq(std::vector<float>(sink._samples.begin(), sink._samples.end()), reference));
                expectSingleFormatTag(sink._tags, 48000.f, 1U, "header ending at the limit");
            } else {
                expect(sink._samples.empty());
                if (!result) {
                    expect(result.error().message.find("WAV header exceeds 1MB") != std::string::npos);
                }
            }
        }
    };

    "WavSink<int16_t> interleaves four channels"_test = [] {
        const std::vector<std::int16_t> reference{100, 200, 300, 400, -100, -200, -300, -400};
        TempFile                        inputFile{writeTempAudioFile(makeWav(1U, 4U, 16U, 44100U, encodePcm16(reference)))};
        const TempFolder                folder;

        const std::filesystem::path recorded = recordThroughDemux<std::int16_t>(inputFile.path, 4UZ, folder.path);
        expect(eq(storedSamples<std::int16_t>(recorded, kPlainHeaderBytes), reference));
        expect(eq(readLe32At(recorded, 60UZ), 44100U)) << "the rate its input announced";
    };

    "WavSource loop restarts from beginning"_test = [] {
        constexpr std::string_view caseName = "WavSource loop";

        const std::vector<std::int16_t> reference{1000, 2000, 3000};
        const auto                      wavBytes = makeWav(1U, 1U, 16U, 8000U, encodePcm16(reference));
        TempFile                        file{writeTempAudioFile(wavBytes)};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<std::int16_t>>({{"uri", file.path.string()}, {"repeat", true}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<std::int16_t, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value()) << caseName;

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << caseName;
        expect(runSchedulerFor(sched, 200ms).has_value()) << caseName;

        // should have produced more samples than one pass through the file
        expect(gt(sink._nSamplesProduced, reference.size())) << caseName;
        // first three samples should match the reference
        const auto samples = std::vector<std::int16_t>(sink._samples.begin(), sink._samples.begin() + static_cast<std::ptrdiff_t>(reference.size()));
        expect(eq(samples, reference)) << caseName;
    };

    "a repeating multi-file WavSource waits on an empty folder and plays the files written while it runs"_test = [] {
        const TempFolder folder;
        gr::Graph        graph;
        auto&            source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", (folder.path / "take").string()}, {"mode", "multi"}, {"repeat", true}});
        auto&            sink   = graph.emplaceBlock<WatchedSink>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << fatal;
        auto runner = std::thread([&sched] { std::ignore = sched.runAndWait(); });

        expect(waitUntil([&source] { return source.state() == gr::lifecycle::State::RUNNING; }, 5s)) << "the source did not start";
        expect(!waitUntil([&source] { return source.state() != gr::lifecycle::State::RUNNING; }, 3 * gr::blocks::fileio::kFolderRelistPeriod)) << "an empty folder ended the source";
        folder.publish("take-1.wav", makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{1.f, 2.f, 3.f})));
        expect(waitUntil([&sink] { return sink.largestSample.value() >= 3UZ; }, 5s)) << "the first file written into the empty folder was not played";
        folder.publish("take-2.wav", makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{7.f, 8.f, 9.f})));
        expect(waitUntil([&sink] { return sink.largestSample.value() >= 9UZ; }, 5s)) << "a file written during the replay did not join at the next wrap";
        sched.requestStop();
        runner.join();

        expect(std::ranges::equal(sink.samples | std::views::take(3), std::vector{1.f, 2.f, 3.f}));
        expect(!std::ranges::search(sink.samples, std::vector{1.f, 2.f, 3.f, 7.f, 8.f, 9.f}).empty()) << "the files play in sorted order";
    };

    "a multi-file WavSource without repeat ends on an empty folder"_test = [] {
        const TempFolder folder;
        gr::Graph        graph;
        auto&            source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", (folder.path / "take").string()}, {"mode", "multi"}});
        auto&            sink   = graph.emplaceBlock<WatchedSink>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << fatal;
        auto       runner = std::async(std::launch::async, [&sched] { return sched.runAndWait(); });
        const bool ended  = runner.wait_for(5s) == std::future_status::ready;
        expect(ended) << "the source kept running on an empty folder";
        if (!ended) {
            sched.requestStop();
        }
        expect(runner.get().has_value());
        expect(sink.samples.empty());
    };

    "a repeating multi-file WavSource skips a file still being written and plays it once finished, also from its cache"_test = [] {
        for (const bool cache : {false, true}) {
            const TempFolder folder;
            const auto       finished   = makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{7.f, 8.f, 9.f}));
            auto             unfinished = finished;
            std::fill_n(unfinished.begin() + 4, 4, std::uint8_t{0}); // WavSink leaves the RIFF and data sizes at zero until it closes the file
            std::fill_n(unfinished.begin() + 40, 4, std::uint8_t{0});
            folder.publish("take-0.wav", std::vector<std::uint8_t>{}); // created, header not yet written
            folder.publish("take-1.wav", makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{1.f, 2.f, 3.f})));
            folder.publish("take-2.wav", unfinished);

            gr::Graph graph;
            auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", (folder.path / "take").string()}, {"mode", "multi"}, {"repeat", true}, {"cache", cache}});
            auto&     sink   = graph.emplaceBlock<WatchedSink>();
            expect(graph.connect<"out", "in">(source, sink).has_value());
            gr::scheduler::Simple<> sched;
            expect(sched.exchange(std::move(graph)).has_value()) << fatal;
            auto runner = std::thread([&sched] { std::ignore = sched.runAndWait(); });

            expect(waitUntil([&sink] { return sink.largestSample.value() >= 3UZ; }, 5s)) << "the finished file was not played" << " cache: " << cache;
            expect(!waitUntil([&sink] { return sink.largestSample.value() >= 7UZ; }, 3 * gr::blocks::fileio::kFolderRelistPeriod)) << "a file still being written was played" << " cache: " << cache;
            expect(source.state() == gr::lifecycle::State::RUNNING) << "a file still being written stopped the source" << " cache: " << cache;
            folder.publish("take-2.wav", finished);
            expect(waitUntil([&sink] { return sink.largestSample.value() >= 9UZ; }, 5s)) << "the file was not played once finished" << " cache: " << cache;
            sched.requestStop();
            runner.join();

            expect(!std::ranges::search(sink.samples, std::vector{1.f, 2.f, 3.f, 7.f, 8.f, 9.f}).empty()) << "cache: " << cache;
        }
    };

    "a realtime WavSource takes the file's duration and delivers every sample of both channels in order"_test = [] {
        constexpr std::uint32_t   kSampleRate = 8000U;
        constexpr std::size_t     kFrames     = 2000U;
        std::vector<std::int16_t> reference(2UZ * kFrames);
        std::ranges::generate(reference, [n = std::int16_t{0}] mutable { return n++; });
        TempFile file{writeTempAudioFile(makeWav(1U, 2U, 16U, kSampleRate, encodePcm16(reference)))};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<std::int16_t>>({{"uri", file.path.string()}, {"realtime", true}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<std::int16_t, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        const auto started = std::chrono::steady_clock::now();
        expect(sched.runAndWait().has_value());
        const auto elapsed = std::chrono::steady_clock::now() - started;

        expect(ge(elapsed, 249ms)) << "2000 frames at 8 kHz take 250 ms, less the clock's rounding";
        expect(eq(std::vector<std::int16_t>(sink._samples.begin(), sink._samples.end()), reference)) << "both channels, in order";
    };

    "each repeat of a realtime WavSource is dated one file length after the one before, to the nanosecond"_test = [] {
        constexpr std::uint32_t   kSampleRate = 8000U;
        constexpr std::size_t     kFrames     = 400U; // 50 ms of three channels: power-of-two output chunks end mid-frame
        std::vector<std::int16_t> reference(3UZ * kFrames, std::int16_t{7});
        TempFile                  file{writeTempAudioFile(makeWav(1U, 3U, 16U, kSampleRate, encodePcm16(reference)))};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<std::int16_t>>({{"uri", file.path.string()}, {"realtime", true}, {"repeat", true}, {"trigger_name", std::string("take")}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<std::int16_t, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(runSchedulerFor(sched, 230ms).has_value());

        const std::string timeKey{gr::tag::kTriggerTime.key()};
        const auto        starts = sink._tags | std::views::filter([&](const auto& entry) { return entry.map.contains(timeKey); }) | std::ranges::to<std::vector>();
        expect(fatal(ge(starts.size(), 3UZ))) << "230 ms hold at least three 50 ms repeats";
        for (std::size_t k = 1UZ; k < starts.size(); ++k) {
            const auto previousNs = starts[k - 1UZ].map.template value_or<std::uint64_t>(timeKey, 0U);
            const auto thisNs     = starts[k].map.template value_or<std::uint64_t>(timeKey, 0U);
            expect(eq(starts[k].index - starts[k - 1UZ].index, 3UZ * kFrames)) << "repeat" << k << "starts one file of samples later";
            expect(eq(thisNs - previousNs, std::uint64_t{50'000'000U})) << "repeat" << k << ": 400 frames at 8 kHz, whatever the wall clock did";
        }
    };

    "a stereo file after a mono one of the same length starts one file duration later, counted in frames"_test = [] {
        const auto directory = std::filesystem::temp_directory_path() / std::format("gr4-wav-takes-{}", std::chrono::steady_clock::now().time_since_epoch().count());
        std::filesystem::create_directories(directory);
        const auto writeTake = [&](std::string_view name, std::uint16_t channels) {
            const std::vector<std::int16_t> samples(400UZ * channels, std::int16_t{3}); // 400 frames: 50 ms at 8 kHz
            const auto                      bytes = makeWav(1U, channels, 16U, 8000U, encodePcm16(samples));
            std::ofstream                   file(directory / name, std::ios::binary);
            file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        };
        writeTake("take_a.wav", 1U);
        writeTake("take_b.wav", 2U);

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<std::int16_t>>({{"uri", (directory / "take_").string()}, {"mode", std::string("multi")}, {"trigger_name", std::string("take")}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<std::int16_t, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());

        const std::string timeKey{gr::tag::kTriggerTime.key()};
        const auto        starts = sink._tags | std::views::filter([&](const auto& entry) { return entry.map.contains(timeKey); }) | std::ranges::to<std::vector>();
        expect(fatal(eq(starts.size(), 2UZ)));
        expect(eq(starts[1].map.template value_or<std::uint64_t>(timeKey, 0U) - starts[0].map.template value_or<std::uint64_t>(timeKey, 0U), std::uint64_t{50'000'000U})) << "400 mono frames, not 400 samples of the stereo file's two channels";
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
    };

    "a replayed four-channel take dates an edge on every channel: Demux carries the start's trigger_time to each"_test = [] {
        constexpr std::size_t     kChannels = 4UZ;
        constexpr std::size_t     kFrames   = 400UZ;
        std::vector<std::int16_t> interleaved(kChannels * kFrames, std::int16_t{0});
        for (std::size_t channel = 0UZ; channel < kChannels; ++channel) {
            for (std::size_t frame = 100UZ + 10UZ * channel; frame < kFrames; ++frame) { // the wavefront reaches channel c 10 frames after c - 1
                interleaved[frame * kChannels + channel] = std::int16_t{16000};
            }
        }
        TempFile file{writeTempAudioFile(makeWav(1U, static_cast<std::uint16_t>(kChannels), 16U, 8000U, encodePcm16(interleaved)))};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", file.path.string()}, {"trigger_name", std::string("take")}});
        auto&     split  = graph.emplaceBlock<gr::basic::Demux<float>>({{"lengths", std::vector<gr::Size_t>(kChannels, 1U)}});
        expect(graph.connect<"out", "in">(source, split).has_value());
        std::vector<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>*> edges;
        for (std::size_t channel = 0UZ; channel < kChannels; ++channel) {
            auto& trigger = graph.emplaceBlock<gr::blocks::trigger::SchmittTrigger<float, gr::trigger::InterpolationMethod::NO_INTERPOLATION>>({{"threshold", 0.25f}, {"hysteresis", 0.1f}, {"trigger_name_rising", std::string("edge")}});
            edges.push_back(&graph.emplaceBlock<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>());
            expect(graph.connect(split, std::format("out#{}", channel), trigger, "in").has_value());
            expect(graph.connect<"out", "in">(trigger, *edges.back()).has_value());
        }
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());

        const auto edgeTimeNs = [](const auto& sink) -> std::optional<std::uint64_t> {
            for (const auto& entry : sink._tags) {
                const gr::property_map_view map{entry.map};
                const auto                  name = map.get_if<std::string_view>(std::string_view{gr::tag::kTriggerName.key()});
                const auto                  at   = map.get_if<std::uint64_t>(std::string_view{gr::tag::kTriggerTime.key()});
                if (name && at && *name == "edge") {
                    return *at;
                }
            }
            return std::nullopt;
        };
        std::vector<std::uint64_t> times;
        for (const auto* sink : edges) {
            const auto at = edgeTimeNs(*sink);
            expect(fatal(at.has_value())) << "every channel's edge is dated, not only channel 0's";
            times.push_back(*at);
        }
        for (std::size_t channel = 1UZ; channel < kChannels; ++channel) {
            expect(eq(times[channel] - times[channel - 1UZ], std::uint64_t{1'250'000U})) << "channel" << channel << ": 10 frames at 8 kHz after the one before";
        }
    };

    "the WAV header has the RIFF layout after room for the sizes of a larger file, then each channel's value of one count in a `scal` chunk, then `data`"_test = [] {
        using gr::blocks::fileio::detail::WavFormat;
        const std::vector<float> countScales{.5f, 1.f, 2.f};
        const auto               header = gr::blocks::fileio::detail::wavHeader(WavFormat{.formatTag = 1U, .channels = 3U, .sampleRate = 4'000'000U, .blockAlign = 6U, .bitsPerSample = 16U}, countScales, 1200U);
        expect(eq(header.size(), countsHeaderBytes(3UZ))) << "12 + 36 + 24 + 8 + 3 * 4 + 8";
        expect(std::ranges::equal(std::span(header).first(4UZ), std::string_view("RIFF")));
        expect(std::ranges::equal(std::span(header).subspan(8UZ, 8UZ), std::string_view("WAVEJUNK")));
        expect(eq(readLe32(std::span(header).subspan(16UZ, 4UZ)), 28U)) << "the size of a `ds64` chunk without a table";
        expect(std::ranges::equal(std::span(header).subspan(48UZ, 4UZ), std::string_view("fmt ")));
        const auto format = gr::blocks::fileio::detail::parseWavFmtChunk(std::span(header).subspan(56UZ, 16UZ));
        expect(fatal(format.has_value())) << "the reader accepts it";
        expect(eq(format->formatTag, 1U) && eq(format->channels, 3U) && eq(format->sampleRate, 4'000'000U) && eq(format->bitsPerSample, 16U) && eq(format->blockAlign, 6U));
        expect(eq(readLe32(std::span(header).subspan(64UZ, 4UZ)), 4'000'000U * 6U)) << "byte rate";
        expect(std::ranges::equal(std::span(header).subspan(72UZ, 4UZ), std::string_view("scal")));
        expect(eq(readLe32(std::span(header).subspan(76UZ, 4UZ)), 12U));
        expect(eq(std::bit_cast<float>(readLe32(std::span(header).subspan(88UZ, 4UZ))), 2.f)) << "the third channel's";
        expect(std::ranges::equal(std::span(header).subspan(92UZ, 4UZ), std::string_view("data")));
        expect(eq(readLe32(std::span(header).subspan(96UZ, 4UZ)), 1200U));
        expect(eq(readLe32(std::span(header).subspan(4UZ, 4UZ)), 100U - 8U + 1200U)) << "the RIFF size counts all after its own field";
    };

    "from 4 GiB on the header is RF64's, with the 64-bit sizes low word first in `ds64` and -1 in their places"_test = [] {
        using gr::blocks::fileio::detail::WavFormat;
        const std::vector<float> countScales(4UZ, 1.f);
        const WavFormat          format{.formatTag = 1U, .channels = 4U, .sampleRate = 4'000'000U, .blockAlign = 8U, .bitsPerSample = 16U};
        constexpr std::uint64_t  kLargestRiff = 0xFFFFFFFEU - (104U - 8U);
        for (const auto& [dataBytes, type, sizes, riff32, data32] : {std::tuple{kLargestRiff, "RIFF", "JUNK", 0xFFFFFFFEU, 0xFFFFFF9EU}, std::tuple{kLargestRiff + 1U, "RF64", "ds64", 0xFFFFFFFFU, 0xFFFFFFFFU}, std::tuple{std::uint64_t{0x4'0000'0008}, "RF64", "ds64", 0xFFFFFFFFU, 0xFFFFFFFFU}}) {
            const auto header = gr::blocks::fileio::detail::wavHeader(format, countScales, dataBytes);
            const auto word   = [&header](std::size_t at) { return readLe32(std::span(header).subspan(at, 4UZ)); };
            expect(std::ranges::equal(std::span(header).first(4UZ), std::string_view(type))) << dataBytes;
            expect(std::ranges::equal(std::span(header).subspan(12UZ, 4UZ), std::string_view(sizes))) << dataBytes;
            expect(eq(word(4UZ), riff32) && eq(word(100UZ), data32)) << dataBytes;
        }
        const auto header = gr::blocks::fileio::detail::wavHeader(format, countScales, 0x4'0000'0008U);
        const auto word   = [&header](std::size_t at) { return readLe32(std::span(header).subspan(at, 4UZ)); };
        expect(eq(word(20UZ), 8U + 104U - 8U) && eq(word(24UZ), 4U)) << "RIFF size";
        expect(eq(word(28UZ), 8U) && eq(word(32UZ), 4U)) << "data size";
        expect(eq(word(36UZ), 0x8000'0001U) && eq(word(40UZ), 0U)) << "samples per channel: 16 GiB + 8 bytes by 8 bytes a frame";
        expect(eq(word(44UZ), 0U)) << "no table";
    };

    "a value a 16-bit digitiser made from count c, c times its range over 32767, is stored as c, and a value beyond the range as the end of the range"_test = [] {
        constexpr float kRange      = 10.f; // [V]
        constexpr float kCountScale = kRange / 32767.f;
        for (const int c : {-32767, -1, 0, 1, 12345, 32767}) {
            const float value = static_cast<float>(c) * kCountScale;
            expect(eq(gr::blocks::fileio::detail::countOf(value, kCountScale), c)) << std::format("count {} as {} V", c, value);
        }
        expect(eq(gr::blocks::fileio::detail::countOf(11.f, kCountScale), 32767) && eq(gr::blocks::fileio::detail::countOf(-11.f, kCountScale), -32767));
    };

    "a recording's name is the prefix and the UTC second, with _2 and _3 while it is taken"_test = [] {
        const TempFolder folder;
        const auto       at = std::chrono::sys_days{std::chrono::year{2026} / 12 / 28} + std::chrono::hours{3} + std::chrono::minutes{4} + std::chrono::seconds{5};
        expect(eq(gr::blocks::fileio::detail::recordingPath(folder.path, "pulse", at).filename().string(), std::string("pulse_20261228T030405Z.wav")));
        for (const std::string_view taken : {"pulse_20261228T030405Z.wav", "pulse_20261228T030405Z_2.wav"}) {
            std::ofstream(folder.path / taken).put('x');
        }
        expect(eq(gr::blocks::fileio::detail::recordingPath(folder.path, "pulse", at).filename().string(), std::string("pulse_20261228T030405Z_3.wav")));
    };

    "a file prefix is refused unless it names a file in the recording folder"_test = [] {
        for (const auto& [prefix, plain] : std::array<std::pair<std::string_view, bool>, 7>{{{"pulse", true}, {"run.2", true}, {"", false}, {"..", false}, {"../pulse", false}, {"/tmp/pulse", false}, {"a\\b", false}}}) {
            expect(eq(gr::blocks::fileio::detail::isPlainFileName(prefix), plain)) << std::format("'{}'", prefix);
        }
        gr::blocks::fileio::WavSink<float> recorder;
        std::ignore = recorder.settings().set({{"file_prefix", std::string("../escape")}});
        std::ignore = recorder.settings().applyStagedParameters();
        expect(eq(recorder.file_prefix.value, std::string("recording"))) << "the previous prefix stays";
    };

    "a record press writes the first `num_channels` inputs interleaved as 16-bit counts for `duration` seconds at the rate they announce"_test = [] {
        using enum gr::testing::ProcessFunction;
        const TempFolder folder;
        gr::Graph        graph;
        const auto       sourceOf = [&](gr::property_map settings) -> auto& {
            settings.insert_or_assign("n_samples_max", gr::Size_t{4000U});
            settings.insert_or_assign("mark_tag", false);
            auto& source = graph.emplaceBlock<gr::testing::TagSource<float, USE_PROCESS_BULK>>(std::move(settings));
            auto  start  = rangeTag(32767.f); // one count per unit
            start.insert_or_assign(std::string(gr::tag::kSampleRate.key()), 1000.f);
            source._tags = {{0UZ, std::move(start)}};
            return source;
        };
        auto& recorder = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"inputs", gr::Size_t{3U}}, {"num_channels", gr::Size_t{2U}}, {"duration", .5}, {"folder", folder.path.string()}, {"file_prefix", std::string("qa")}, {"record", true}});
        expect(graph.connect(sourceOf({}), "out", recorder, "inputs#0").has_value());
        expect(graph.connect(sourceOf({{"values", std::vector{7.f}}}), "out", recorder, "inputs#1").has_value());
        expect(graph.connect(sourceOf({{"values", std::vector{9.f}}}), "out", recorder, "inputs#2").has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(fatal(sched.runAndWait().has_value()));
        const auto files = wavFilesIn(folder.path);
        expect(fatal(eq(files.size(), 1UZ))) << "one press, one file";
        expect(!recorder.recording.value) << "the file is closed after its duration";
        expect(eq(recorder.last_file.value, files.front().string()));
        const std::vector<std::int16_t> counts = storedSamples<std::int16_t>(files.front(), countsHeaderBytes(2UZ));
        expect(fatal(eq(counts.size(), 1000UZ))) << "0.5 s at 1 kHz of two channels";
        expect(std::ranges::equal(counts | std::views::take(6), std::vector<std::int16_t>{0, 7, 1, 7, 2, 7})) << std::format("the ramp and the constant interleaved, the third input left out: {}", counts | std::views::take(6));
        expect(eq(counts[998], 499)) << "the 500th frame";
        const auto header = fileBytes(files.front());
        expect(eq(std::bit_cast<float>(readLe32(std::span(header).subspan(84UZ, 4UZ))), 1.f)) << "the second channel's count is its range 32767 over 32767";
        expect(eq(readLe32(std::span(header).subspan(60UZ, 4UZ)), 1000U)) << "sample rate";
    };

    "samples the source reports as dropped are warned about with the file's sample index, and the recording goes on"_test = [] {
        using enum gr::testing::ProcessFunction;
        const TempFolder        folder;
        const auto              history  = std::make_unique<gr::log::HistoryLoggerBackend>();
        gr::log::Backend* const previous = gr::log::setBackend(history.get());
        const gr::on_scope_exit restore{[previous] { gr::log::setBackend(previous); }};
        gr::Graph               graph;
        auto&                   source = graph.emplaceBlock<gr::testing::TagSource<float, USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{1000U}}, {"mark_tag", false}});
        source._tags                   = {{0UZ, rangeTag(32767.f)}, {300UZ, {{std::string(gr::tag::kNDroppedSamples.key()), gr::Size_t{25U}}}}};
        auto& recorder                 = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"duration", .5}, {"sample_rate", 1000.f}, {"folder", folder.path.string()}, {"file_prefix", std::string("gap")}, {"record", true}});
        expect(graph.connect(source, "out", recorder, "inputs#0").has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(fatal(sched.runAndWait().has_value()));
        std::vector<std::string> warnings;
        std::ignore = history->snapshot([](const gr::log::LogRecord& record, void* user) noexcept { static_cast<std::vector<std::string>*>(user)->emplace_back(record.text, record.textLength); }, &warnings);
        expect(std::ranges::any_of(warnings, [](const std::string& text) { return text.contains("lost 25 samples before sample 300"); })) << std::format("the warning names the gap: {}", warnings);
        expect(eq(storedSamples<std::int16_t>(wavFilesIn(folder.path).front(), countsHeaderBytes(1UZ)).size(), 500UZ)) << "the file still holds its whole duration";
    };

    "the end of the stream ends the file early, keeping it with a header that counts what it holds"_test = [] {
        using enum gr::testing::ProcessFunction;
        const TempFolder folder;
        gr::Graph        graph;
        auto&            recorder = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"duration", 10.}, {"sample_rate", 1000.f}, {"folder", folder.path.string()}, {"record", true}});
        auto&            source   = graph.emplaceBlock<gr::testing::TagSource<float, USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{300U}}, {"mark_tag", false}});
        source._tags              = {{0UZ, rangeTag(1000.f)}};
        expect(graph.connect(source, "out", recorder, "inputs#0").has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(fatal(sched.runAndWait().has_value()));
        const auto files = wavFilesIn(folder.path);
        expect(fatal(eq(files.size(), 1UZ)));
        expect(eq(readLe32At(files.front(), 88UZ), 300U * 2U)) << "the data chunk counts the 300 samples of 10 s asked for";
        expect(eq(storedSamples<std::int16_t>(files.front(), countsHeaderBytes(1UZ)).size(), 300UZ));
    };

    "a recording may be larger than 4 GiB"_test = [] {
        const TempFolder                   folder;
        gr::blocks::fileio::WavSink<float> recorder;
        recorder.inputs.resize(4UZ);
        recorder.num_channels = 4U;
        recorder.folder       = folder.path.string();
        recorder.duration     = 600.;
        recorder.sample_rate  = 4'000'000.f;
        expect(fatal(recorder.openFile(std::vector<float>(4UZ, 10.f))));
        expect(eq(recorder._framesLeft, std::uint64_t{2'400'000'000U})) << "19.2 GB";
        recorder.stop();
    };

    "a changed sample rate ends the file at the last sample of the old rate, also where both rates arrive at once"_test = [] {
        const TempFolder folder;
        gr::Graph        graph;
        auto&            recorder = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"inputs", gr::Size_t{2U}}, {"num_channels", gr::Size_t{2U}}, {"duration", 10.}, {"folder", folder.path.string()}, {"record", true}});
        for (std::size_t c = 0UZ; c < 2UZ; ++c) {
            auto& source = graph.emplaceBlock<BurstSource>();
            source.first = rangeTag(1000.f);
            gr::tag::put(source.first, gr::tag::kSampleRate, 1000.f);
            gr::tag::put(source.at300, gr::tag::kSampleRate, 2000.f);
            expect(graph.connect(source, "out", recorder, std::format("inputs#{}", c)).has_value());
        }
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(fatal(sched.runAndWait().has_value()));
        const auto files = wavFilesIn(folder.path);
        expect(fatal(eq(files.size(), 1UZ)));
        expect(eq(readLe32At(files.front(), 60UZ), 1000U)) << "the rate of the samples it holds";
        expect(eq(storedSamples<std::int16_t>(files.front(), countsHeaderBytes(2UZ)).size(), 2UZ * 300UZ));
        expect(eq(recorder.sample_rate.value, 2000.f));
        expect(!recorder.recording.value);
    };

    "an input that sends nothing does not hold up the others while nothing is recorded"_test = [] {
        gr::Graph graph;
        auto&     recorder = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"inputs", gr::Size_t{2U}}, {"num_channels", gr::Size_t{2U}}});
        auto&     sending  = graph.emplaceBlock<gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{1'000'000U}}, {"mark_tag", false}}); // more than its connection holds
        auto&     silent   = graph.emplaceBlock<SilentSource>();
        expect(graph.connect(sending, "out", recorder, "inputs#0").has_value());
        expect(graph.connect(silent, "out", recorder, "inputs#1").has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << fatal;
        auto       runner = std::thread([&sched] { std::ignore = sched.runAndWait(); });
        const bool ended  = waitUntil([&sending] { return sending.state() == gr::lifecycle::State::STOPPED; }, 10s);
        sched.requestStop();
        runner.join();
        expect(ended) << "the sending source got rid of all its samples within 10 s";
    };

    "changing `num_channels` while a file is written counts from the next file on"_test = [] {
        const TempFolder folder;
        gr::Graph        graph;
        auto&            recorder = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"inputs", gr::Size_t{2U}}, {"num_channels", gr::Size_t{2U}}, {"duration", 10.}, {"folder", folder.path.string()}});
        auto&            burst    = graph.emplaceBlock<BurstSource>();
        auto&            chunked  = graph.emplaceBlock<ChunkedSource>();
        expect(graph.connect(burst, "out", recorder, "inputs#0").has_value());
        expect(graph.connect(chunked, "out", recorder, "inputs#1").has_value());
        recorder._ranges     = {1000.f, 1000.f}; // as after a press
        recorder.sample_rate = 1000.f;
        expect(fatal(recorder.openFile(recorder.recordedRanges())));
        expect(recorder.settings().setStaged({{"num_channels", gr::Size_t{1U}}}).empty());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(fatal(sched.runAndWait().has_value()));
        expect(eq(recorder.num_channels.value, gr::Size_t{1U}));
        const auto files = wavFilesIn(folder.path);
        expect(fatal(eq(files.size(), 1UZ)));
        const std::vector<std::int16_t> counts = storedSamples<std::int16_t>(files.front(), countsHeaderBytes(2UZ));
        expect(fatal(eq(counts.size(), 2UZ * 500UZ))) << "both channels, whole";
        expect(std::ranges::all_of(std::views::iota(0UZ, counts.size() / 2UZ), [&counts](std::size_t frame) { return counts[2UZ * frame + 1UZ] == gr::blocks::fileio::detail::countOf(5.f, 1000.f / 32767.f); })) << "the slower second channel's own samples";
    };

    "finish before anything arrived keeps no file"_test = [] {
        const TempFolder                   folder;
        gr::blocks::fileio::WavSink<float> recorder;
        recorder.inputs.resize(2UZ);
        recorder.num_channels = 2U;
        recorder._ranges      = {5.f, 5.f};
        recorder.folder       = folder.path.string();
        recorder.sample_rate  = 8000.f;
        recorder.record       = true;
        expect(recorder.settingsChanged({}, {{"record", true}}).has_value());
        expect(!recorder.record.value) << "a press is taken once";
        expect(recorder.recording.value);
        expect(wavFilesIn(folder.path).empty()) << "an open file is not yet a .wav a replay could pick up";
        expect(std::filesystem::exists(std::filesystem::path(recorder.last_file.value).replace_extension(".part")));
        recorder.finish = true;
        expect(recorder.settingsChanged({}, {{"finish", true}}).has_value());
        expect(!recorder.recording.value);
        expect(std::filesystem::is_empty(folder.path)) << "an empty recording would only interrupt the replay";
    };

    "a record press waits for each recorded input's range while an input without one sends nothing, and ends at the first that sends"_test = [] {
        struct Row {
            std::vector<float>         ranges;
            std::vector<std::size_t>   available;
            std::optional<std::size_t> ending;
        };
        for (const Row& row : {Row{{1.f, 1.f}, {0UZ, 0UZ}, std::nullopt}, Row{{1.f, 0.f}, {5UZ, 0UZ}, std::nullopt}, Row{{1.f, 0.f}, {5UZ, 3UZ}, 1UZ}, Row{{0.f, 0.f}, {0UZ, 4UZ}, 1UZ}, Row{{0.f, 1.f}, {2UZ, 2UZ}, 0UZ}}) {
            expect(gr::blocks::fileio::detail::unscaledSendingInput(row.ranges, row.available) == row.ending) << std::format("{} {}", row.ranges, row.available);
        }
    };

    "a record press ended by an input sending samples without a range stores IEEE float32"_test = [] {
        using enum gr::testing::ProcessFunction;
        const TempFolder folder;
        gr::Graph        graph;
        auto&            recorder = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"sample_rate", 1000.f}, {"folder", folder.path.string()}, {"record", true}});
        auto&            source   = graph.emplaceBlock<gr::testing::TagSource<float, USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{300U}}, {"mark_tag", false}});
        expect(graph.connect(source, "out", recorder, "inputs#0").has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(fatal(sched.runAndWait().has_value()));
        expect(!recorder.recording.value);
        const auto files = wavFilesIn(folder.path);
        expect(fatal(eq(files.size(), 1UZ)));
        const std::vector<float> samples = storedSamples<float>(files.front(), kPlainHeaderBytes);
        expect(eq(samples.size(), 300UZ) && eq(samples[299], 299.f)) << "the ramp as it arrived";
    };

    "channels are read in step, one that is late is waited for, and one silent for longer than kSilentAfter is not"_test = [] {
        using gr::blocks::fileio::detail::DeviceChannels;
        struct Call {
            std::chrono::milliseconds    at;
            std::array<std::size_t, 2UZ> available;
            std::size_t                  inStep;
        };
        struct Row {
            std::string       name;
            std::vector<Call> calls;
        };
        for (const Row& row : {
                 Row{"as many as the channel with the fewest", {{0ms, {500UZ, 300UZ}, 300UZ}}},
                 Row{"the second channel comes 50 ms late", {{0ms, {500UZ, 0UZ}, 0UZ}, {50ms, {700UZ, 200UZ}, 200UZ}}},
                 Row{"the second channel never sends", {{0ms, {500UZ, 0UZ}, 0UZ}, {101ms, {900UZ, 0UZ}, 900UZ}, {102ms, {10UZ, 0UZ}, 10UZ}}},
                 Row{"the second channel stops", {{0ms, {5UZ, 5UZ}, 5UZ}, {100ms, {5UZ, 0UZ}, 0UZ}, {101ms, {6UZ, 0UZ}, 6UZ}}},
                 Row{"a silent channel sends again", {{0ms, {5UZ, 0UZ}, 0UZ}, {101ms, {5UZ, 0UZ}, 5UZ}, {110ms, {5UZ, 3UZ}, 3UZ}}},
                 Row{"after a pause of the device all channels are waited for", {{0ms, {5UZ, 0UZ}, 0UZ}, {101ms, {5UZ, 0UZ}, 5UZ}, {102ms, {0UZ, 0UZ}, 0UZ}, {300ms, {5UZ, 0UZ}, 0UZ}}},
             }) {
            DeviceChannels channels;
            for (const Call& call : row.calls) {
                expect(eq(channels.samplesInStep(call.available, DeviceChannels::TimePoint{1h} + call.at), call.inStep)) << std::format("{}, at {}", row.name, call.at);
            }
        }
    };

    "a range is the larger magnitude of its two ends, a missing end counts as 0, and without either the previous range stays"_test = [] {
        using gr::blocks::fileio::detail::rangeIn;
        const std::string minKey(gr::tag::kSignalMin.key());
        const std::string maxKey(gr::tag::kSignalMax.key());
        expect(eq(rangeIn(gr::property_map{{minKey, -5.f}, {maxKey, 3.f}}, 20.f), 5.f));
        expect(eq(rangeIn(gr::property_map{{maxKey, 2.f}}, 20.f), 2.f)) << "a range may shrink";
        expect(eq(rangeIn(gr::property_map{}, 20.f), 20.f));
    };

    "WavSource<float> reads each 16-bit count of a file with `scal` times its channel's value, each channel's first sample tagged with its range"_test = [] {
        using gr::blocks::fileio::detail::WavFormat;
        const std::vector<float>        countScales{.5f, .25f};
        const std::vector<std::int16_t> counts{800, -50, -800, 28, 0, 0};
        std::vector<std::uint8_t>       bytes = gr::blocks::fileio::detail::wavHeader(WavFormat{.formatTag = 1U, .channels = 2U, .sampleRate = 1000U, .blockAlign = 4U, .bitsPerSample = 16U}, countScales, counts.size() * 2UZ);
        bytes.append_range(encodePcm16(counts));
        TempFile file{writeTempAudioFile(bytes)};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", file.path.string()}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());
        expect(eq(std::vector<float>(sink._samples.begin(), sink._samples.end()), std::vector<float>{400.f, -12.5f, -400.f, 7.f, 0.f, 0.f}));
        const auto rangeAt = [&sink](std::size_t index) -> std::optional<float> {
            for (const auto& received : sink._tags) {
                if (const auto range = received.map.find_value(gr::tag::kSignalMax); received.index == index && range) {
                    return gr::test::getValueOrFail<float>(range.value());
                }
            }
            return std::nullopt;
        };
        expect(rangeAt(0UZ) == std::optional(.5f * 32767.f) && rangeAt(1UZ) == std::optional(.25f * 32767.f)) << "channel c's range on sample c";
        expectSingleFormatTag(sink._tags, 1000.f, 2U, "scaled counts");
    };

    "WavSource reads the sizes of an RF64 file from its `ds64` chunk"_test = [] {
        using gr::blocks::fileio::detail::WavFormat;
        const std::vector<std::int16_t> counts{1, 2, 3, 4};
        std::vector<std::uint8_t>       bytes = gr::blocks::fileio::detail::wavHeader(WavFormat{.formatTag = 1U, .channels = 1U, .sampleRate = 8000U, .blockAlign = 2U, .bitsPerSample = 16U}, {}, counts.size() * 2UZ);
        std::ranges::copy(std::string_view("RF64"), bytes.begin());
        std::ranges::copy(std::string_view("ds64"), bytes.begin() + 12);
        bytes.append_range(encodePcm16(counts));
        patchLe32(bytes, 20UZ, static_cast<std::uint32_t>(bytes.size() - 8UZ)); // `ds64`: RIFF size, data size, low words first
        patchLe32(bytes, 28UZ, static_cast<std::uint32_t>(counts.size() * 2UZ));
        patchLe32(bytes, 4UZ, 0xFFFFFFFFU);
        patchLe32(bytes, 76UZ, 0xFFFFFFFFU);
        TempFile file{writeTempAudioFile(bytes)};

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<std::int16_t>>({{"uri", file.path.string()}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<std::int16_t, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());
        expect(eq(std::vector<std::int16_t>(sink._samples.begin(), sink._samples.end()), counts));
    };

    "a realtime WavSource late by up to a second catches up, a later one goes on from now"_test = [] {
        using Source = gr::blocks::fileio::WavSource<float>;
        for (const auto& [late, catchesUp] : std::array{std::pair{std::chrono::nanoseconds{0ms}, true}, std::pair{std::chrono::nanoseconds{500ms}, true}, std::pair{std::chrono::nanoseconds{1s}, true}, std::pair{std::chrono::nanoseconds{1001ms}, false}, std::pair{std::chrono::nanoseconds{6s}, false}}) {
            expect(eq(Source::catchesUp(late), catchesUp)) << std::format("{} late", late);
        }
    };

    "a repeating multi-file WavSource skips a file it cannot read, warning once, and lists no `.part` file"_test = [] {
        using gr::blocks::fileio::detail::WavFormat;
        const TempFolder        folder;
        const auto              history  = std::make_unique<gr::log::HistoryLoggerBackend>();
        gr::log::Backend* const previous = gr::log::setBackend(history.get());
        const gr::on_scope_exit restore{[previous] { gr::log::setBackend(previous); }};
        folder.publish("take-a.wav", makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{1.f, 2.f})));
        folder.publish("take-b.wav", makeWav(1U, 1U, 12U, 8000U, encodePcm16(std::vector<std::int16_t>{9}))); // 12 bits a sample
        std::vector<std::uint8_t> badScale = gr::blocks::fileio::detail::wavHeader(WavFormat{.formatTag = 1U, .channels = 1U, .sampleRate = 8000U, .blockAlign = 2U, .bitsPerSample = 16U}, std::vector{-1.f}, 2U);
        badScale.append_range(encodePcm16(std::vector<std::int16_t>{9}));
        folder.publish("take-c.wav", badScale);
        folder.publish("take-d.part", makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{9.f})));
        folder.publish("take-e.wav", makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{3.f})));

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", (folder.path / "take").string()}, {"mode", "multi"}, {"repeat", true}});
        auto&     sink   = graph.emplaceBlock<WatchedSink>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << fatal;
        auto       runner    = std::thread([&sched] { std::ignore = sched.runAndWait(); });
        const bool twoPasses = waitUntil([&sink] { return sink.sampleCount.value() >= 6UZ; }, 5s);
        sched.requestStop();
        runner.join();
        expect(twoPasses) << "the bad files ended the replay";
        expect(std::ranges::equal(sink.samples | std::views::take(6), std::vector{1.f, 2.f, 3.f, 1.f, 2.f, 3.f})) << std::format("{}", sink.samples);
        std::vector<std::string> warnings;
        std::ignore = history->snapshot([](const gr::log::LogRecord& record, void* user) noexcept { static_cast<std::vector<std::string>*>(user)->emplace_back(record.text, record.textLength); }, &warnings);
        for (const std::string_view bad : {"take-b.wav", "take-c.wav"}) {
            expect(eq(std::ranges::count_if(warnings, [bad](const std::string& text) { return text.contains(bad); }), 1)) << std::format("{} warned about once: {}", bad, warnings);
        }
    };

#ifndef __EMSCRIPTEN__
    "HTTP WAV sources"_test = [] {
        constexpr std::string_view      caseName = "gr::blocks::fileio::WavSource<float>";
        const std::vector<std::int16_t> reference{0, 8192, -8192, 16384};
        const auto                      wavBytes = makeWav(1U, 1U, 16U, 11025U, encodePcm16(reference));
        const std::string               body(reinterpret_cast<const char*>(wavBytes.data()), wavBytes.size());

        httplib::Server server;
        server.Get("/tone.wav", [&body](const httplib::Request&, httplib::Response& res) { res.set_content(body, "audio/wav"); });
        const int port = server.bind_to_any_port("localhost");
        expect(port > 0) << caseName;
        if (port <= 0) {
            return;
        }

        auto thread = std::thread{[&server] { server.listen_after_bind(); }};
        server.wait_until_ready();

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", std::format("http://localhost:{}/tone.wav", port)}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value()) << caseName;
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value()) << caseName;
        expect(sched.runAndWait().has_value()) << caseName;

        server.stop();
        thread.join();

        const auto samples = std::vector<float>(sink._samples.begin(), sink._samples.end());
        expect(eq(samples.size(), reference.size())) << caseName;
        expect(approx(samples[1], 0.25f, 1e-3f)) << caseName;
        expect(approx(samples[2], -0.25f, 1e-3f)) << caseName;
        expectSingleFormatTag(sink._tags, 11025.f, 1U, caseName);
    };

    "a multi-file WavSource on a web folder plays the files its index.txt names, in order"_test = [] {
        const auto      first  = makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{1.f, 2.f}));
        const auto      second = makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{3.f}));
        httplib::Server server;
        server.Get("/rec/index.txt", [](const httplib::Request&, httplib::Response& response) { response.set_content("take_2.wav\r\nnotes.txt\ntake_1.wav\nother_3.wav\n", "text/plain"); });
        server.Get("/rec/take_1.wav", [&first](const httplib::Request&, httplib::Response& response) { response.set_content(std::string(reinterpret_cast<const char*>(first.data()), first.size()), "audio/wav"); });
        server.Get("/rec/take_2.wav", [&second](const httplib::Request&, httplib::Response& response) { response.set_content(std::string(reinterpret_cast<const char*>(second.data()), second.size()), "audio/wav"); });
        const int port = server.bind_to_any_port("localhost");
        expect(fatal(port > 0));
        auto serverThread = std::thread{[&server] { server.listen_after_bind(); }};
        server.wait_until_ready();

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", std::format("http://localhost:{}/rec/take", port)}, {"mode", "multi"}});
        auto&     sink   = graph.emplaceBlock<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(graph.connect<"out", "in">(source, sink).has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());
        server.stop();
        serverThread.join();
        expect(eq(std::vector<float>(sink._samples.begin(), sink._samples.end()), std::vector{1.f, 2.f, 3.f})) << "take_1 before take_2; neither notes.txt nor other_3.wav";
    };

    "a full disk ends the recording, and the file holds what was written before"_test = [] {
        struct FileSizeLimit { // for every file this process writes while it lives
            rlimit previous{};
            void (*previousHandler)(int) = std::signal(SIGXFSZ, SIG_IGN); // the write fails instead of ending the process
            explicit FileSizeLimit(std::size_t bytes) {
                ::getrlimit(RLIMIT_FSIZE, &previous);
                const rlimit limit{.rlim_cur = bytes, .rlim_max = previous.rlim_max};
                ::setrlimit(RLIMIT_FSIZE, &limit);
            }
            ~FileSizeLimit() {
                ::setrlimit(RLIMIT_FSIZE, &previous);
                std::signal(SIGXFSZ, previousHandler);
            }
        };
        const TempFolder folder;
        gr::Graph        graph;
        auto&            recorder = graph.emplaceBlock<gr::blocks::fileio::WavSink<float>>({{"duration", 1000.}, {"folder", folder.path.string()}, {"record", true}});
        auto&            source   = graph.emplaceBlock<gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{2'000'000U}}, {"mark_tag", false}});
        auto             start    = rangeTag(32767.f);
        gr::tag::put(start, gr::tag::kSampleRate, 1000.f);
        source._tags = {{0UZ, std::move(start)}};
        expect(graph.connect(source, "out", recorder, "inputs#0").has_value());
        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(graph)).has_value());
        {
            const FileSizeLimit limit(1UZ << 20U); // the kernel refuses to grow a file beyond it, as on a full disk
            expect(fatal(sched.runAndWait().has_value()));
        }
        expect(!recorder.recording.value);
        const auto files = wavFilesIn(folder.path);
        expect(fatal(eq(files.size(), 1UZ)));
        const std::uint32_t dataBytes = readLe32At(files.front(), 88UZ);
        expect(gt(dataBytes, 0U) && eq(std::uint64_t{dataBytes}, 2U * recorder._framesInFile) && le(dataBytes + countsHeaderBytes(1UZ), 1UZ << 20U)) << dataBytes;
    };

    "a repeating WavSource reads a web file once with cache and on every pass without"_test = [] {
        const auto        wavBytes = makeWav(3U, 1U, 32U, 8000U, encodeFloat32(std::vector<float>{1.f, 2.f, 3.f}));
        const std::string body(reinterpret_cast<const char*>(wavBytes.data()), wavBytes.size());
        for (const bool cache : {false, true}) {
            std::atomic<std::size_t> requests{0UZ};
            httplib::Server          server;
            server.Get("/take.wav", [&body, &requests](const httplib::Request&, httplib::Response& response) {
                requests.fetch_add(1UZ);
                response.set_content(body, "audio/wav");
            });
            const int port = server.bind_to_any_port("localhost");
            expect(port > 0);
            if (port <= 0) {
                return;
            }
            auto serverThread = std::thread{[&server] { server.listen_after_bind(); }};
            server.wait_until_ready();

            gr::Graph graph;
            auto&     source = graph.emplaceBlock<gr::blocks::fileio::WavSource<float>>({{"uri", std::format("http://localhost:{}/take.wav", port)}, {"repeat", true}, {"cache", cache}});
            auto&     sink   = graph.emplaceBlock<WatchedSink>();
            expect(graph.connect<"out", "in">(source, sink).has_value());
            gr::scheduler::Simple<> sched;
            expect(sched.exchange(std::move(graph)).has_value()) << fatal;
            auto       runner      = std::thread([&sched] { std::ignore = sched.runAndWait(); });
            const bool threePasses = waitUntil([&sink] { return sink.sampleCount.value() >= 9UZ; }, 5s);
            sched.requestStop();
            runner.join();
            server.stop();
            serverThread.join();

            expect(threePasses) << "cache:" << cache;
            expect(std::ranges::equal(sink.samples | std::views::take(9), std::vector{1.f, 2.f, 3.f, 1.f, 2.f, 3.f, 1.f, 2.f, 3.f})) << "cache:" << cache;
            if (cache) {
                expect(eq(requests.load(), 1UZ)) << "a cached file was fetched again";
            } else {
                expect(ge(requests.load(), 3UZ)) << "each pass fetches the file";
            }
        }
    };

#endif
};

int main() { return boost::ut::cfg<boost::ut::override>.run(); }
