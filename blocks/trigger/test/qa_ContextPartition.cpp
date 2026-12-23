#include <boost/ut.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Mux.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#include "Marble.hpp"

namespace {
using gr::basic::Demux;
using gr::basic::Routing;
using gr::blocks::trigger::MarbleSink;
using gr::blocks::trigger::MarbleSource;

constexpr std::string_view kBranchAsset = R"(definition_metadata:
  block_type: ContextBranch
blocks:
  - id: SUBGRAPH
    parameters:
      name: context_branch
    graph:
      blocks:
        - id: MarbleSink
          parameters:
            name: recorder
      connections: []
      exported_ports:
        - [recorder, INPUT, in, in]
)";

constexpr std::string_view kBundleIndex = R"(bundle: gr-test-context-partition
version: "1.0.0"
assets:
  - file: branch.yaml
    created: "2026-12-22-00:00:00"
    modified: "2026-12-22-00:00:00"
    block_type: ContextBranch
)";

/** the graph file: a context Demux whose two outputs feed two instances of the one branch asset; `{}` takes the source's tags */
constexpr std::string_view kPartitionGrc = R"(blocks:
  - id: MarbleSource
    parameters:
      name: source
      script: "{}"
      sample_values:
        a: !!float32 1
        b: !!float32 2
        c: !!float32 3
        z: !!float32 0
      sample_tags:
{}
  - id: ContextDemux
    parameters:
      name: split
      contexts: [A, B]
  - id: ContextBranch
    parameters:
      name: branch_A
  - id: ContextBranch
    parameters:
      name: branch_B
  - id: MarbleSink
    parameters:
      name: rest
connections:
  - [source, out, split, in]
  - [split, [0, 0], branch_A, in]
  - [split, [0, 1], branch_B, in]
  - [split, unmatched, rest, in]
)";

} // namespace

const boost::ut::suite<"context partition"> tests = [] {
    using namespace boost::ut;

    "a graph file partitions ABAABBABCBAAB into one branch instance per context, each holding its own occurrences only"_test = [] {
        constexpr std::string_view kPattern   = "ABAABBABCBAAB";
        const std::string_view     contextKey = gr::tag::kContext.key();
        const std::string_view     timeKey    = gr::tag::kContextTime.key();
        std::string                script     = "z z ";
        std::string                tagsYaml;
        for (std::size_t k = 0UZ; k < kPattern.size(); ++k) { // occurrence k: tag Xk with its context and ctx_time k + 1 µs, then two samples
            const char        context = kPattern[k];
            const std::string symbol  = std::format("{}{}", context, k);
            const char        value   = static_cast<char>(context - 'A' + 'a');
            script += std::format("{}:{} {} ", symbol, value, value);
            const std::size_t ctxTime = (k + 1UZ) * 1000UZ;
            tagsYaml += std::format("        {}:\n          {}: {}\n          {}: !!uint64 {}\n", symbol, contextKey, context, timeKey, ctxTime);
        }
        script += "|";

        const std::filesystem::path bundle = std::filesystem::temp_directory_path() / std::format("gr4_qa_context_partition_{}", ::getpid());
        std::filesystem::create_directories(bundle);
        const gr::on_scope_exit removeBundle{[&bundle] { std::filesystem::remove_all(bundle); }};
        std::ofstream(bundle / "index.yaml") << kBundleIndex;
        std::ofstream(bundle / "branch.yaml") << kBranchAsset;

        gr::BlockRegistry registry;
        const auto        errorOf = [](const auto& result) { return result ? std::string() : result.error().message; };
        expect(fatal(registry.insert<MarbleSource<float>, "=MarbleSource">().has_value()));
        expect(fatal(registry.insert<MarbleSink<float>, "=MarbleSink">().has_value()));
        expect(fatal(registry.insert<Demux<float, 0UZ, Routing::context>, "=ContextDemux">().has_value()));
        const auto attached = gr::module::attachYamlBundle(registry, bundle.string());
        expect(fatal(attached.has_value())) << errorOf(attached);

        auto graph = gr::loadGrc(std::format(kPartitionGrc, script, tagsYaml), registry);
        expect(fatal(graph.has_value())) << errorOf(graph);
        gr::scheduler::Simple<> scheduler;
        expect(fatal(scheduler.exchange(std::move(*graph)).has_value()));

        const auto topLevel = [&scheduler](std::string_view name) -> gr::BlockModel* {
            for (const std::shared_ptr<gr::BlockModel>& block : scheduler.graph().blocks()) {
                if (block->name() == name) {
                    return block.get();
                }
            }
            return nullptr;
        };
        const auto recorderOf = [&topLevel](std::string_view branch) -> gr::BlockModel* {
            gr::BlockModel* instance = topLevel(branch);
            gr::Graph*      inner    = instance != nullptr ? instance->graph() : nullptr;
            return inner != nullptr && !inner->blocks().empty() ? inner->blocks().front().get() : nullptr;
        };
        gr::BlockModel* recorderA = recorderOf("branch_A");
        gr::BlockModel* recorderB = recorderOf("branch_B");
        gr::BlockModel* restBlock = topLevel("rest");
        expect(fatal(recorderA != nullptr && recorderB != nullptr && restBlock != nullptr));
        expect(recorderA->uniqueName() != recorderB->uniqueName()) << "each instance's inner block has a name of its own";

        // a sub-graph does not report DONE when its input ends, but each sink leaves RUNNING once its stream has ended
        auto       run         = gr::test::thread_pool::executeScheduler("qa_Routing::partition", scheduler);
        const auto stopAndJoin = gr::test::thread_pool::stopAndJoinAtExit(scheduler, run);
        const auto deadline    = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        const auto ended       = [](const gr::BlockModel* sink) {
            using enum gr::lifecycle::State;
            const gr::lifecycle::State state = sink->state();
            return state == REQUESTED_STOP || state == STOPPED || state == ERROR;
        };
        while (!(ended(recorderA) && ended(recorderB) && ended(restBlock)) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        expect(fatal(ended(recorderA) && ended(recorderB) && ended(restBlock))) << "every sink sees its stream end before the deadline";
        scheduler.requestStop();
        std::ignore = run.get();

        const auto& branchA = *static_cast<MarbleSink<float>*>(recorderA->raw());
        const auto& branchB = *static_cast<MarbleSink<float>*>(recorderB->raw());
        const auto& rest    = *static_cast<MarbleSink<float>*>(restBlock->raw());
        expect(eq(branchA._samples.size(), 12UZ)) << "six occurrences of A, two samples each";
        expect(eq(branchB._samples.size(), 12UZ));
        expect(eq(rest._samples.size(), 4UZ)) << "two before the first context, two of C";
        expect(std::ranges::all_of(branchA._samples, [](float x) { return x == 1.f; })) << "no sample of another context";
        expect(std::ranges::all_of(branchB._samples, [](float x) { return x == 2.f; }));

        const auto occurrencesOf = [](const MarbleSink<float>& sink) {
            std::vector<std::uint64_t> times;
            for (const auto& [index, map] : sink._tags) {
                if (map.contains(gr::tag::kContextTime.key())) {
                    times.push_back(map.template value_or<std::uint64_t>(gr::tag::kContextTime.key(), 0ULL));
                }
            }
            return times;
        };
        const std::vector<std::uint64_t> startsOfA{1000U, 3000U, 4000U, 7000U, 11000U, 12000U};
        const std::vector<std::uint64_t> startsOfB{2000U, 5000U, 6000U, 8000U, 10000U, 13000U};
        expect(occurrencesOf(branchA) == startsOfA) << "each occurrence opens with its own ctx_time, so two are never read as one interval";
        expect(occurrencesOf(branchB) == startsOfB);
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
