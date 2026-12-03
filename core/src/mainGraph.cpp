#include <cstdlib>
#include <limits>

#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/LifeCycle.hpp>

#include "EmbeddedDemoBlocks.hpp"

using gr::testing::embedded::CountSource;
using gr::testing::embedded::ExpectSink;
using gr::testing::embedded::scale;

int main() {
    constexpr std::size_t kEdgeSamples   = 1024UZ;
    constexpr std::size_t kSamplesToRun  = 1'000'000UZ;
    constexpr std::size_t kUnlimitedWork = std::numeric_limits<std::size_t>::max();

    gr::Graph graph;
    auto&     source  = graph.emplaceBlock<CountSource<int>>();
    auto&     doubler = graph.emplaceBlock<scale<int, 2>>();
    auto&     sink    = graph.emplaceBlock<ExpectSink<int>>();

    const gr::EdgeParameters smallEdge{.minBufferSize = kEdgeSamples};
    if (!graph.connect<"random", "original">(source, doubler, smallEdge).has_value() || !graph.connect<"scaled", "sink">(doubler, sink, smallEdge).has_value() || !graph.connectPendingEdges()) {
        return EXIT_FAILURE;
    }
    for (const auto& block : graph.blocks()) {
        if (!block->changeStateTo(gr::lifecycle::State::INITIALISED).has_value() || !block->changeStateTo(gr::lifecycle::State::RUNNING).has_value()) {
            return EXIT_FAILURE;
        }
    }

    while (sink.count < kSamplesToRun) {
        std::size_t performed = 0UZ;
        for (const auto& block : graph.blocks()) {
            performed += block->work(kUnlimitedWork, gr::device::hostBackend()).performed_work;
        }
        if (performed == 0UZ) {
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
