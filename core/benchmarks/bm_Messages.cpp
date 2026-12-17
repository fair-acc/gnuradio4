#include <benchmark.hpp>

#include <cstddef>
#include <string_view>
#include <tuple>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/Port.hpp>

namespace {
constexpr std::size_t kMessages = 64UZ;

struct MessageGain : gr::Block<MessageGain> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    float              factor = 1.f;

    GR_MAKE_REFLECTABLE(MessageGain, in, out, factor);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return factor * x; }
};

std::size_t consumeAll(gr::MsgPortIn& port) {
    const std::size_t available = port.streamReader().available();
    if (available != 0UZ) {
        auto span   = port.streamReader().get(available);
        std::ignore = span.consume(available);
    }
    return available;
}
} // namespace

inline const boost::ut::suite<"Messages"> _messages = [] {
    using namespace benchmark;
    using enum gr::message::Command;

    gr::MsgPortOut toPort;
    gr::MsgPortIn  fromPort;
    std::ignore = toPort.connect(fromPort);

    "a settings request, emitted and consumed through a port"_benchmark.repeat<100>(kMessages) = [&toPort, &fromPort] {
        for (std::size_t i = 0UZ; i < kMessages; ++i) {
            gr::emit<Set>(toPort, {{"factor", 2.f}}, {.endpoint = gr::block::property::kSetting, .serviceName = "gain"});
        }
        std::size_t consumed = consumeAll(fromPort);
        force_to_memory(consumed);
    };

    gr::MsgPortOut toBlock;
    MessageGain    block(gr::property_map{{"name", "gain"}});
    gr::MsgPortIn  fromBlock;
    std::ignore = toBlock.connect(block.msgIn);
    std::ignore = block.msgOut.connect(fromBlock);

    const auto sentToBlock = [&toBlock, &block, &fromBlock](std::string_view endpoint) {
        for (std::size_t i = 0UZ; i < kMessages; ++i) {
            gr::emit<Set>(toBlock, {{"factor", 2.f}}, {.endpoint = endpoint, .serviceName = block.unique_name, .clientRequestID = "bm"});
        }
        block.processScheduledMessages();
        return consumeAll(fromBlock);
    };
    boost::ut::expect(boost::ut::eq(sentToBlock(gr::block::property::kEcho), kMessages)) << "every echo request is answered";
    boost::ut::expect(boost::ut::eq(sentToBlock(gr::block::property::kSetting), 0UZ)) << "a settings request is staged, not answered";
    boost::ut::expect(block.settings().stagedParameters().contains("factor")) << "the staged settings hold the request's value";

    "an echo request, answered by a block"_benchmark.repeat<100>(kMessages) = [&sentToBlock] {
        std::size_t replies = sentToBlock(gr::block::property::kEcho);
        force_to_memory(replies);
    };
    "a settings request, staged by a block"_benchmark.repeat<100>(kMessages) = [&sentToBlock] {
        std::size_t replies = sentToBlock(gr::block::property::kSetting);
        force_to_memory(replies);
    };
};

int main() {}
