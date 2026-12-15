#include <boost/ut.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include <gnuradio-4.0/ModuleMetadata.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>

namespace {

std::string readFile(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string pipedThrough(std::string_view command, const std::filesystem::path& input) {
    FILE* pipe = popen(std::format("{} < '{}'", command, input.string()).c_str(), "r");
    boost::ut::expect(boost::ut::fatal(pipe != nullptr)) << command;
    std::string            output;
    std::array<char, 4096> buffer;
    while (const std::size_t n = std::fread(buffer.data(), 1UZ, buffer.size(), pipe)) {
        output.append(buffer.data(), n);
    }
    boost::ut::expect(boost::ut::eq(pclose(pipe), 0)) << command;
    return output;
}

} // namespace

const boost::ut::suite<"compressed metadata of a real plugin"> tests = [] {
    using namespace boost::ut;

    "the frames of a plugin file, inflated by gzip, equal what the reader returns"_test = [] {
        const std::filesystem::path directory = std::filesystem::temp_directory_path() / std::format("qa_CompressedMetadata_{}", std::random_device{}());
        std::filesystem::create_directories(directory);
        const std::filesystem::path section = directory / "gr4meta.bin";
        expect(fatal(std::system(std::format("objcopy -O binary --only-section=.gr4meta '{}' '{}'", PLUGIN_FILE, section.string()).c_str()) == 0)) << "objcopy extracts the section";

        const std::string        bytes = readFile(section);
        std::string              header;
        std::vector<std::string> fragments;
        std::size_t              frames = 0UZ;
        for (std::size_t at = 0UZ; at < bytes.size(); ++frames) {
            at = bytes.find_first_not_of('\0', at); // the linker pads between the frames of different objects
            if (at == std::string::npos) {
                break;
            }
            const std::string_view magic    = std::string_view(bytes).substr(at, gr::module::kMetadataCompressedMagic.size());
            const bool             isHeader = magic == std::string_view(gr::module::kMetadataCompressedMagic.data(), gr::module::kMetadataCompressedMagic.size());
            expect(fatal(isHeader || magic == std::string_view(gr::module::kFactsCompressedMagic.data(), gr::module::kFactsCompressedMagic.size()))) << "a compressed frame at " << at;
            std::size_t size = 0UZ;
            for (std::size_t i = 0UZ; i < 4UZ; ++i) {
                size |= static_cast<std::size_t>(static_cast<std::uint8_t>(bytes[at + magic.size() + i])) << (8UZ * i);
            }
            const std::size_t           payloadAt   = at + magic.size() + 4UZ;
            const std::filesystem::path payloadFile = directory / "payload.gz";
            std::ofstream(payloadFile, std::ios::binary).write(bytes.data() + payloadAt, static_cast<std::streamsize>(size));
            (isHeader ? header : fragments.emplace_back()) = pipedThrough("gzip -dc", payloadFile);
            at                                             = payloadAt + size;
        }
        expect(gt(frames, 1UZ)) << "a header and at least one fragment";
        std::ranges::sort(fragments);
        for (const std::string& fragment : fragments) {
            header += fragment;
        }

        const auto metadata = gr::module::readModuleMetadata(PLUGIN_FILE);
        expect(fatal(metadata.has_value())) << [&] { return metadata ? std::string() : metadata.error().message; };
        expect(*metadata == header) << "the reader and gzip agree on " << header.size() << " bytes";
        std::filesystem::remove_all(directory);
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
