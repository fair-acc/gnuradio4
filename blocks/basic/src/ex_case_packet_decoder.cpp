/**
 * Regions nested: a Case region sends each frame to the decoder for its header type, and the decoder for frames that may arrive damaged is itself a While region,
 * which flips one payload bit per pass (the pass number on `index`) until the frame's checksum holds or `max_iterations` is reached; results keep their frame order.
 * A frame is the header type (bits 24-27), a checksum (bits 16-23) and a 16-bit payload; the checksum is the weighted bit sum Σ (i + 1) bit_i mod 256, which a single flipped bit always changes, and differently for every bit.
 * Synthetic frames with known payloads, some with one bit flipped, are checked against the payloads they were built from.
 * Usage: ex_case_packet_decoder
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <print>
#include <string>
#include <vector>

#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Loop.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace {

using Frame = std::int32_t;

constexpr Frame      kPlain       = 0;
constexpr Frame      kRepairable  = 1;
constexpr Frame      kPayloadMask = 0xFFFF;
constexpr gr::Size_t kPayloadBits = 16U;

[[nodiscard]] constexpr Frame checksumOf(Frame payload) noexcept {
    Frame sum = 0;
    for (Frame bit = 0; bit < static_cast<Frame>(kPayloadBits); ++bit) {
        sum += (bit + 1) * ((payload >> bit) & 1);
    }
    return sum & 0xFF;
}
[[nodiscard]] constexpr Frame frameOf(Frame type, Frame payload) noexcept { return (type << 24) | (checksumOf(payload) << 16) | payload; }
[[nodiscard]] constexpr Frame typeOf(Frame frame) noexcept { return (frame >> 24) & 0xF; }
[[nodiscard]] constexpr Frame payloadOf(Frame frame) noexcept { return frame & kPayloadMask; }
[[nodiscard]] constexpr bool  checksumHolds(Frame frame) noexcept { return checksumOf(payloadOf(frame)) == ((frame >> 16) & 0xFF); }

struct Sent {
    Frame              type;
    Frame              payload;
    std::optional<int> flippedBit;
};

constexpr std::array<Sent, 8UZ> kSent{{{kPlain, 0x1234, {}}, {kRepairable, 0xBEEF, {}}, {kRepairable, 0x0F0F, 3}, {kPlain, 0x00FF, {}}, //
    {kRepairable, 0x8001, 15}, {kRepairable, 0x5A5A, 0}, {kPlain, 0x7777, {}}, {kRepairable, 0x1357, 9}}};

struct HeaderType : gr::Block<HeaderType> {
    using Description = gr::Doc<"names the decoder of a frame: its header type">;

    gr::PortIn<Frame>       in;
    gr::PortOut<gr::Size_t> out;
    GR_MAKE_REFLECTABLE(HeaderType, in, out);

    [[nodiscard]] gr::Size_t processOne(Frame frame) const noexcept { return static_cast<gr::Size_t>(typeOf(frame)); }
};

struct Accept : gr::Block<Accept> {
    using Description = gr::Doc<"the decoder of plain frames: takes them as they are">;

    gr::PortIn<Frame>  in;
    gr::PortOut<Frame> out;
    GR_MAKE_REFLECTABLE(Accept, in, out);

    [[nodiscard]] Frame processOne(Frame frame) const noexcept { return frame; }
};

struct FlipNextBit : gr::Block<FlipNextBit> {
    using Description = gr::Doc<"one repair pass: undoes the previous pass's flip and flips payload bit `pass`">;

    gr::PortIn<Frame>      in;
    gr::PortIn<gr::Size_t> pass;
    gr::PortOut<Frame>     out;
    GR_MAKE_REFLECTABLE(FlipNextBit, in, pass, out);

    [[nodiscard]] Frame processOne(Frame frame, gr::Size_t bit) const noexcept {
        const Frame undo = bit > 0U ? Frame{1} << (bit - 1U) : 0;
        return frame ^ undo ^ (Frame{1} << bit);
    }
};

struct ChecksumFails : gr::Block<ChecksumFails> {
    using Description = gr::Doc<"the repair loop's condition: 1 while the frame's checksum does not hold">;

    gr::PortIn<Frame>         in;
    gr::PortOut<std::uint8_t> out;
    GR_MAKE_REFLECTABLE(ChecksumFails, in, out);

    [[nodiscard]] std::uint8_t processOne(Frame frame) const noexcept { return checksumHolds(frame) ? 0U : 1U; }
};

} // namespace

int main() {
    using Source = gr::testing::TagSource<Frame, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
    using Sink   = gr::testing::TagSink<Frame, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

    gr::Graph repairMembers;
    auto&     repair    = repairMembers.emplaceBlock<gr::basic::Loop<Frame>>({{"name", std::string("repair")}, {"max_iterations", kPayloadBits}});
    auto&     flip      = repairMembers.emplaceBlock<FlipNextBit>({{"name", std::string("flip")}});
    auto&     condition = repairMembers.emplaceBlock<ChecksumFails>({{"name", std::string("checksum fails")}});
    std::ignore         = repairMembers.connect<"out", "in">(repair, flip);
    std::ignore         = repairMembers.connect<"index", "pass">(repair, flip);
    std::ignore         = repairMembers.connect<"out", "next">(flip, repair);
    std::ignore         = repairMembers.connect<"test", "in">(repair, condition);
    std::ignore         = repairMembers.connect<"out", "more">(condition, repair);
    auto repairRegion   = gr::makeDeviceGroup(std::move(repairMembers));
    if (!repairRegion) {
        std::println(stderr, "repair region: {}", repairRegion.error().message);
        return EXIT_FAILURE;
    }

    gr::Graph         decoders;
    auto&             head       = decoders.emplaceBlock<gr::basic::Case<Frame>>({{"name", std::string("decoder")}, {"n_branches", gr::Size_t{2U}}});
    auto&             accept     = decoders.emplaceBlock<Accept>({{"name", std::string("accept")}});
    const std::string repairName = std::string(decoders.addBlock(std::move(repairRegion->block))->uniqueName());
    std::ignore                  = decoders.connect(head, gr::PortDefinition{"out#0"}, accept, gr::PortDefinition{"in"});
    std::ignore                  = decoders.connect(accept, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#0"});
    std::ignore                  = decoders.emplaceEdge(head.unique_name, "out#1", repairName, "repair:in", gr::undefined_size, 0, "damaged frame");
    std::ignore                  = decoders.emplaceEdge(repairName, "repair:result", head.unique_name, "next#1", gr::undefined_size, 0, "repaired frame");
    auto decoderRegion           = gr::makeDeviceGroup(std::move(decoders));
    if (!decoderRegion) {
        std::println(stderr, "decoder region: {}", decoderRegion.error().message);
        return EXIT_FAILURE;
    }

    std::vector<Frame> frames;
    for (const Sent& sent : kSent) {
        const Frame frame = frameOf(sent.type, sent.payload);
        frames.push_back(sent.flippedBit ? frame ^ (Frame{1} << *sent.flippedBit) : frame);
    }
    gr::Graph         graph;
    auto&             source      = graph.emplaceBlock<Source>({{"n_samples_max", static_cast<gr::Size_t>(frames.size())}, {"values", gr::Tensor<Frame>(gr::data_from, frames)}, {"mark_tag", false}});
    auto&             header      = graph.emplaceBlock<HeaderType>();
    auto&             sink        = graph.emplaceBlock<Sink>({{"log_samples", true}});
    const std::string decoderName = std::string(graph.addBlock(std::move(decoderRegion->block))->uniqueName());
    std::ignore                   = graph.connect<"out", "in">(source, header);
    std::ignore                   = graph.emplaceEdge(source.unique_name, "out", decoderName, "decoder:in", gr::undefined_size, 0, "frames");
    std::ignore                   = graph.emplaceEdge(header.unique_name, "out", decoderName, "decoder:select", gr::undefined_size, 0, "header type");
    std::ignore                   = graph.emplaceEdge(decoderName, "decoder:result", sink.unique_name, "in", gr::undefined_size, 0, "decoded frames");

    gr::scheduler::Simple<> scheduler;
    if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) {
        std::println(stderr, "graph: {}", exchanged.error().message);
        return EXIT_FAILURE;
    }
    if (auto ran = scheduler.runAndWait(); !ran) {
        std::println(stderr, "run: {}", ran.error().message);
        return EXIT_FAILURE;
    }

    const std::vector<Frame> decoded(sink._samples.begin(), sink._samples.end());
    bool                     matches = decoded.size() == kSent.size();
    std::println("frame  type              sent  flipped     decoded  checksum");
    for (std::size_t i = 0UZ; i < std::min(decoded.size(), kSent.size()); ++i) {
        const Sent& sent = kSent[i];
        const bool  ok   = payloadOf(decoded[i]) == sent.payload && checksumHolds(decoded[i]);
        matches          = matches && ok;
        std::println("{:>5}  {:<10}  {:#010x}  {:>7}  {:#010x}  {}", i, sent.type == kPlain ? "plain" : "repairable", sent.payload, sent.flippedBit ? std::to_string(*sent.flippedBit) : std::string("-"), payloadOf(decoded[i]), ok ? "holds" : "FAILS");
    }
    std::println("{}", matches ? "every frame decoded to the payload it was built from" : "MISMATCH");
    return matches ? EXIT_SUCCESS : EXIT_FAILURE;
}
