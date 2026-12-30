#include <boost/ut.hpp>

#include <atomic>
#include <chrono>
#include <future>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/Loop.hpp>
#include <gnuradio-4.0/device/DeviceRelocatable.hpp>
#include <gnuradio-4.0/test/DeviceTestHelper.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/NullSources.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

namespace gr::basic::loop_test {

using namespace boost::ut;
using namespace std::chrono_literals;

using Source = gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;
using Sink   = gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>;

struct Add : gr::Block<Add> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    float              addend = 1.f;
    GR_MAKE_REFLECTABLE(Add, in, out, addend);

    std::atomic<std::size_t> passes{0UZ}; // read by the test while a scheduler thread runs the block

    [[nodiscard]] float processOne(float x) noexcept {
        passes.fetch_add(1UZ, std::memory_order_relaxed);
        return x + addend;
    }
};

struct Offset : gr::Block<Offset> {
    gr::PortIn<float>  in;
    gr::PortIn<float>  offset;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(Offset, in, offset, out);

    [[nodiscard]] constexpr float processOne(float x, float dx) const noexcept { return x + dx; }
};

struct AddOneDrainingSide : gr::Block<AddOneDrainingSide> {
    gr::PortIn<float>                          in;
    gr::PortIn<float, gr::Async, gr::Optional> side; // drained unused, so the answer does not depend on when it arrives
    gr::PortOut<float>                         out;
    GR_MAKE_REFLECTABLE(AddOneDrainingSide, in, side, out);

    gr::work::Status processBulk(InputSpanLike auto& inSpan, InputSpanLike auto& sideSpan, OutputSpanLike auto& outSpan) {
        const std::size_t n = std::min(inSpan.size(), outSpan.size());
        std::ranges::transform(inSpan.first(n), outSpan.begin(), [](float x) { return x + 1.f; });
        std::ignore = inSpan.consume(n);
        std::ignore = sideSpan.consume(sideSpan.size());
        outSpan.publish(n);
        return gr::work::Status::OK;
    }
};

struct Below : gr::Block<Below> {
    gr::PortIn<float>         in;
    gr::PortOut<std::uint8_t> out;
    float                     limit = 0.f;
    GR_MAKE_REFLECTABLE(Below, in, out, limit);

    [[nodiscard]] constexpr std::uint8_t processOne(float x) const noexcept { return x < limit ? 1U : 0U; }
};

struct SelectSource : gr::Block<SelectSource> {
    gr::PortOut<gr::Size_t> out;
    std::vector<gr::Size_t> values;
    GR_MAKE_REFLECTABLE(SelectSource, out, values);

    std::size_t _sent = 0UZ;

    void start() { _sent = 0UZ; }

    [[nodiscard]] gr::work::Status processBulk(OutputSpanLike auto& output) {
        const std::size_t n = std::min(output.size(), values.size() - _sent);
        std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(_sent), n, output.begin());
        _sent += n;
        output.publish(n);
        return _sent == values.size() ? gr::work::Status::DONE : gr::work::Status::OK;
    }
};

void link(gr::Graph& graph, std::string_view from, std::string fromPort, std::string_view to, std::string toPort) {
    const std::string edgeName = std::format("{}.{}->{}.{}", from, fromPort, to, toPort);
    expect(graph.emplaceEdge(from, std::move(fromPort), to, std::move(toPort), gr::undefined_size, 0, edgeName).has_value()) << edgeName;
}

/// adds `members` to `parent` as one synchronous group; a head's unconnected optional ports stay private
std::string addRegion(gr::Graph& parent, gr::Graph&& members) {
    auto region = gr::makeDeviceGroup(std::move(members), {"loop:more", "loop:test"});
    expect(region.has_value()) << [&] { return region ? std::string{} : region.error().message; } << fatal;
    return std::string(parent.addBlock(std::move(region->block))->uniqueName());
}

struct Halve : gr::Block<Halve> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(Halve, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return 0.5f * x; }
};

struct Above : gr::Block<Above> {
    gr::PortIn<float>         in;
    gr::PortOut<std::uint8_t> out;
    float                     limit = 0.f;
    GR_MAKE_REFLECTABLE(Above, in, out, limit);

    [[nodiscard]] constexpr std::uint8_t processOne(float x) const noexcept { return x > limit ? 1U : 0U; }
};

struct Parity : gr::Block<Parity> {
    gr::PortIn<float>       in;
    gr::PortOut<gr::Size_t> out;
    GR_MAKE_REFLECTABLE(Parity, in, out);

    [[nodiscard]] constexpr gr::Size_t processOne(float x) const noexcept { return static_cast<gr::Size_t>(static_cast<std::int64_t>(x) % 2); }
};

/// a negative packet is a control packet (type 1), any other a data packet (type 0)
struct HeaderType : gr::Block<HeaderType> {
    gr::PortIn<float>       in;
    gr::PortOut<gr::Size_t> out;
    GR_MAKE_REFLECTABLE(HeaderType, in, out);

    [[nodiscard]] constexpr gr::Size_t processOne(float packet) const noexcept { return packet < 0.f ? 1U : 0U; }
};

struct FailsOnFirstCall : gr::Block<FailsOnFirstCall> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(FailsOnFirstCall, in, out);

    [[nodiscard]] gr::work::Status processBulk(InputSpanLike auto& inSpan, OutputSpanLike auto& outSpan) {
        std::ignore = inSpan.consume(0UZ);
        outSpan.publish(0UZ);
        return gr::work::Status::ERROR;
    }
};

/// passes each value on, and from the first one at or above `from` on, sends one cancel per value
/// x + the pass number Loop sends on `index`
struct AddPassIndex : gr::Block<AddPassIndex> {
    gr::PortIn<float>      in;
    gr::PortIn<gr::Size_t> pass;
    gr::PortOut<float>     out;
    GR_MAKE_REFLECTABLE(AddPassIndex, in, pass, out);

    [[nodiscard]] float processOne(float x, gr::Size_t passIndex) const noexcept { return x + static_cast<float>(passIndex); }
};

/// one two-parameter state θ = (a, b), as a DataSet's two signal values
struct ParameterSource : gr::Block<ParameterSource> {
    gr::PortOut<gr::DataSet<float>> out;
    GR_MAKE_REFLECTABLE(ParameterSource, out);

    gr::work::Status processBulk(OutputSpanLike auto& outSpan) {
        gr::DataSet<float> theta;
        theta.signal_names  = {"a", "b"};
        theta.signal_values = {0.f, 1.f};
        theta.extents       = {1};
        outSpan[0UZ]        = std::move(theta);
        outSpan.publish(1UZ);
        return gr::work::Status::DONE;
    }
};

/// one update step: a += 1, b *= 2
struct StepParameters : gr::Block<StepParameters> {
    gr::PortIn<gr::DataSet<float>>  in;
    gr::PortOut<gr::DataSet<float>> out;
    GR_MAKE_REFLECTABLE(StepParameters, in, out);

    [[nodiscard]] gr::DataSet<float> processOne(gr::DataSet<float> theta) const {
        theta.signal_values[0UZ] += 1.f;
        theta.signal_values[1UZ] *= 2.f;
        return theta;
    }
};

struct ParameterSink : gr::Block<ParameterSink> {
    gr::PortIn<gr::DataSet<float>> in;
    GR_MAKE_REFLECTABLE(ParameterSink, in);
    std::vector<std::vector<float>> _received;

    void processOne(const gr::DataSet<float>& theta) { _received.emplace_back(theta.signal_values.begin(), theta.signal_values.end()); }
};

struct CancelFrom : gr::Block<CancelFrom> {
    gr::PortIn<float>                    in;
    gr::PortOut<float>                   out;
    gr::PortOut<std::uint8_t, gr::Async> cancel;
    float                                from = 0.f;
    GR_MAKE_REFLECTABLE(CancelFrom, in, out, cancel, from);

    gr::work::Status processBulk(InputSpanLike auto& inSpan, OutputSpanLike auto& outSpan, OutputSpanLike auto& cancelSpan) {
        const std::size_t n       = std::min({inSpan.size(), outSpan.size(), cancelSpan.size()});
        const auto        reached = static_cast<std::size_t>(std::ranges::count_if(inSpan.first(n), [this](float x) { return x >= from; }));
        std::ranges::copy(inSpan.first(n), outSpan.begin());
        std::ranges::fill_n(cancelSpan.begin(), static_cast<std::ptrdiff_t>(reached), std::uint8_t{1U});
        std::ignore = inSpan.consume(n);
        outSpan.publish(n);
        cancelSpan.publish(reached);
        return gr::work::Status::OK;
    }
};

/// passes each value on, tagging one at or above `from` with `error`
struct ErrorFrom : gr::Block<ErrorFrom> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    float              from = 0.f;
    GR_MAKE_REFLECTABLE(ErrorFrom, in, out, from);

    gr::work::Status processBulk(InputSpanLike auto& inSpan, OutputSpanLike auto& outSpan) {
        const std::size_t n = std::min(inSpan.size(), outSpan.size());
        for (std::size_t i = 0UZ; i < n; ++i) {
            outSpan[i] = inSpan[i];
            if (inSpan[i] >= from) {
                outSpan.publishTag(property_map{{kErrorKey, std::string("out of range")}}, i);
            }
        }
        std::ignore = inSpan.consume(n);
        outSpan.publish(n);
        return gr::work::Status::OK;
    }
};

/// publishes its values on `out` and `n_cancels` cancels on `cancel` in one call, so both reach a head together
struct ValuesWithCancels : gr::Block<ValuesWithCancels> {
    gr::PortOut<float>        out;
    gr::PortOut<std::uint8_t> cancel;
    std::vector<float>        values;
    gr::Size_t                n_cancels = 0U;
    GR_MAKE_REFLECTABLE(ValuesWithCancels, out, cancel, values, n_cancels);

    gr::work::Status processBulk(OutputSpanLike auto& outSpan, OutputSpanLike auto& cancelSpan) {
        if (outSpan.size() < values.size() || cancelSpan.size() < n_cancels) {
            outSpan.publish(0UZ);
            cancelSpan.publish(0UZ);
            return gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }
        std::ranges::copy(values, outSpan.begin());
        std::ranges::fill_n(cancelSpan.begin(), static_cast<std::ptrdiff_t>(n_cancels), std::uint8_t{1U});
        outSpan.publish(values.size());
        cancelSpan.publish(n_cancels);
        return gr::work::Status::DONE;
    }
};

struct LoopRun {
    std::vector<float>       results;
    std::vector<std::string> reasons;
    std::vector<gr::Size_t>  passes;
    std::size_t              bodyPasses = 0UZ;
};

/// initial values → [Loop → Add → next], optionally tested by Below on `test`/`more` → results
LoopRun runLoop(std::vector<float> initial, gr::property_map loopSettings, std::optional<float> whileBelow = std::nullopt) {
    gr::Graph inner;
    loopSettings["name"] = std::string("loop");
    auto& loop           = inner.emplaceBlock<Loop<float>>(std::move(loopSettings));
    auto& body           = inner.emplaceBlock<Add>({{"name", std::string("body")}});
    expect(inner.connect<"out", "in">(loop, body).has_value());
    expect(inner.connect<"out", "next">(body, loop).has_value());
    if (whileBelow) {
        auto& condition = inner.emplaceBlock<Below>({{"name", std::string("condition")}, {"limit", *whileBelow}});
        expect(inner.connect<"test", "in">(loop, condition).has_value());
        expect(inner.connect<"out", "more">(condition, loop).has_value());
    }

    gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
    const auto                                                                                       nInitial = static_cast<gr::Size_t>(initial.size());
    auto&                                                                                            source   = fixture.emplace<Source>({{"n_samples_max", nInitial}, {"values", gr::Tensor<float>(gr::data_from, initial)}, {"mark_tag", false}});
    auto&                                                                                            sink     = fixture.emplace<Sink>({{"log_samples", true}, {"log_tags", true}});
    const auto                                                                                       region   = addRegion(fixture.graph, std::move(inner));
    link(fixture.graph, source.unique_name, "out", region, "loop:in");
    link(fixture.graph, region, "loop:result", sink.unique_name, "in");
    expect(fixture.run().has_value()) << "the region finishes once its initial values are used up";

    LoopRun run{.results = {sink._samples.begin(), sink._samples.end()}, .reasons = {}, .passes = {}, .bodyPasses = body.passes.load()};
    for (const auto& tag : sink._tags) {
        if (tag.map.contains(kStopReasonKey)) {
            run.reasons.emplace_back(tag.map.value_or<std::string_view>(kStopReasonKey, ""));
            run.passes.push_back(tag.map.value_or<gr::Size_t>(kPassesKey, 0U));
        }
    }
    return run;
}

/// one value into the region's `<head>:in`, `<head>:result` to a sink, run with a 10 s deadline: how the run ended and the error it returned
std::pair<lifecycle::State, std::string> runRefused(gr::Graph&& members, std::string_view head) {
    gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
    auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f})}, {"mark_tag", false}});
    auto&                                                                                            sink   = fixture.emplace<Sink>();
    const auto                                                                                       region = addRegion(fixture.graph, std::move(members));
    link(fixture.graph, source.unique_name, "out", region, std::format("{}:in", head));
    link(fixture.graph, region, std::format("{}:result", head), sink.unique_name, "in");

    auto       runner   = std::async(std::launch::async, [&fixture] { return fixture.run(); });
    const bool finished = runner.wait_for(10s) == std::future_status::ready;
    if (!finished) {
        fixture.scheduler().requestStop();
    }
    const std::expected<void, gr::Error> ran = runner.get();
    expect(finished) << "a refused region ends instead of waiting";
    return {fixture.scheduler().state(), ran ? std::string{} : ran.error().message};
}

const boost::ut::suite<"Loop"> loopTests = [] {
    "Repeat(N) runs the body N times per initial value, then publishes it with reason limit"_test = [] {
        const LoopRun run = runLoop({0.f, 10.f}, {{"max_iterations", gr::Size_t{3U}}});
        expect(run.results == std::vector{3.f, 13.f}) << std::format("{}", run.results);
        expect(run.reasons == std::vector<std::string>{"limit", "limit"}) << std::format("{}", run.reasons);
        expect(run.passes == std::vector<gr::Size_t>{3U, 3U}) << std::format("{}", run.passes);
        expect(eq(run.bodyPasses, 6UZ));
    };

    "Repeat(0) publishes the initial value without running the body"_test = [] {
        const LoopRun run = runLoop({7.f}, {{"max_iterations", gr::Size_t{0U}}});
        expect(run.results == std::vector{7.f}) << std::format("{}", run.results);
        expect(run.passes == std::vector<gr::Size_t>{0U}) << std::format("{}", run.passes);
        expect(eq(run.bodyPasses, 0UZ));
    };

    "a While false at the start publishes the initial value without running the body"_test = [] {
        const LoopRun run = runLoop({7.f}, {}, 5.f);
        expect(run.results == std::vector{7.f}) << std::format("{}", run.results);
        expect(run.reasons == std::vector<std::string>{"converged"}) << std::format("{}", run.reasons);
        expect(eq(run.bodyPasses, 0UZ));
    };

    "a While runs the body until the condition answers false"_test = [] {
        const LoopRun run = runLoop({0.f, 3.f}, {}, 5.f);
        expect(run.results == std::vector{5.f, 5.f}) << std::format("{}", run.results);
        expect(run.reasons == std::vector<std::string>{"converged", "converged"}) << std::format("{}", run.reasons);
        expect(run.passes == std::vector<gr::Size_t>{5U, 2U}) << std::format("{}", run.passes);
        expect(eq(run.bodyPasses, 7UZ));
    };

    "a do-while runs the body once even when the condition is false from the start"_test = [] {
        const LoopRun run = runLoop({7.f}, {{"test_first", false}}, 5.f);
        expect(run.results == std::vector{8.f}) << std::format("{}", run.results);
        expect(run.passes == std::vector<gr::Size_t>{1U}) << std::format("{}", run.passes);
        expect(eq(run.bodyPasses, 1UZ));
    };

    "max_iterations bounds a While whose condition never answers false"_test = [] {
        const LoopRun run = runLoop({0.f}, {{"max_iterations", gr::Size_t{4U}}}, 1e9f);
        expect(run.results == std::vector{4.f}) << std::format("{}", run.results);
        expect(run.reasons == std::vector<std::string>{"limit"}) << std::format("{}", run.reasons);
    };

    "a Repeat(2) nested in a Repeat(3) runs the inner body six times"_test = [] {
        gr::Graph innerMembers;
        auto&     innerLoop = innerMembers.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{2U}}});
        auto&     innerBody = innerMembers.emplaceBlock<Add>({{"name", std::string("inner")}});
        expect(innerMembers.connect<"out", "in">(innerLoop, innerBody).has_value());
        expect(innerMembers.connect<"out", "next">(innerBody, innerLoop).has_value());
        auto innerRegion = gr::makeDeviceGroup(std::move(innerMembers), {"loop:more", "loop:test"});
        expect(innerRegion.has_value()) << fatal;

        gr::Graph         outerMembers;
        auto&             outerLoop = outerMembers.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
        const std::string innerName(outerMembers.addBlock(std::move(innerRegion->block))->uniqueName());
        link(outerMembers, outerLoop.unique_name, "out", innerName, "loop:in");
        link(outerMembers, innerName, "loop:result", outerLoop.unique_name, "next");

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {100.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}});
        const auto                                                                                       outer  = addRegion(fixture.graph, std::move(outerMembers));
        link(fixture.graph, source.unique_name, "out", outer, "loop:in");
        link(fixture.graph, outer, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{106.f}) << std::format("{}", results);
        expect(eq(innerBody.passes.load(), 6UZ)) << "each outer pass runs the inner region to its limit";
    };

    "a Loop in a device group runs its passes at the body's pace, not at the scheduler's idle wake-ups"_test = []<typename TSchedulerType>() {
        using TScheduler = typename TSchedulerType::type;
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{1000U}}});
        auto&     body = inner.emplaceBlock<Add>({{"name", std::string("body")}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());
        gr::Graph  graph;
        auto&      source = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f})}, {"mark_tag", false}});
        auto&      sink   = graph.emplaceBlock<Sink>({{"log_samples", true}});
        const auto region = addRegion(graph, std::move(inner));
        link(graph, source.unique_name, "out", region, "loop:in");
        link(graph, region, "loop:result", sink.unique_name, "in");

        TScheduler scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value()) << fatal;
        auto       runner   = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (body.passes.load() < 1000UZ && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        expect(eq(body.passes.load(), 1000UZ)) << std::format("{}: an adding body ran {} of 1000 passes in 10 s, as if each pass waited for a wake-up", gr::meta::type_name<TScheduler>(), body.passes.load());
        if (runner.wait_for(10s) != std::future_status::ready) {
            scheduler.requestStop();
        }
        expect(runner.get().has_value());
        expect(sink._samples == std::vector{1000.f}) << std::format("{}", sink._samples);
    } | std::tuple<std::type_identity<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>>, std::type_identity<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::multiThreaded>>, std::type_identity<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreadedBlocking>>, std::type_identity<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::multiThreadedBlocking>>>{};

    "a Repeat pass takes one group work() call, a tested pass two"_test = [] {
        const auto passesPerStep = [](std::optional<float> whileBelow) {
            gr::Graph inner;
            auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{1000U}}});
            auto&     body = inner.emplaceBlock<Add>({{"name", std::string("body")}});
            expect(inner.connect<"out", "in">(loop, body).has_value());
            expect(inner.connect<"out", "next">(body, loop).has_value());
            if (whileBelow) {
                auto& condition = inner.emplaceBlock<Below>({{"name", std::string("condition")}, {"limit", *whileBelow}});
                expect(inner.connect<"test", "in">(loop, condition).has_value());
                expect(inner.connect<"out", "more">(condition, loop).has_value());
            }
            gr::Graph  graph;
            auto&      source = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f})}, {"mark_tag", false}});
            auto&      sink   = graph.emplaceBlock<Sink>();
            const auto region = addRegion(graph, std::move(inner));
            link(graph, source.unique_name, "out", region, "loop:in");
            link(graph, region, "loop:result", sink.unique_name, "in");

            gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> scheduler;
            expect(scheduler.exchange(std::move(graph)).has_value());
            expect(scheduler.changeStateTo(lifecycle::State::INITIALISED).has_value());
            expect(scheduler.changeStateTo(lifecycle::State::RUNNING).has_value());
            for (std::size_t step = 0UZ; step < 10UZ; ++step) { // the first value reaches the head, the loop is under way
                std::ignore = scheduler.step();
            }
            const std::size_t before = body.passes.load();
            for (std::size_t step = 0UZ; step < 20UZ; ++step) {
                std::ignore = scheduler.step();
            }
            const std::size_t passes = body.passes.load() - before;
            std::ignore              = scheduler.changeStateTo(lifecycle::State::REQUESTED_STOP);
            std::ignore              = scheduler.changeStateTo(lifecycle::State::STOPPED);
            return passes;
        };
        expect(eq(passesPerStep(std::nullopt), 20UZ)) << "Repeat: one pass per call";
        expect(eq(passesPerStep(1e9f), 10UZ)) << "While: the test and the pass take a call each";
    };

    "a body that also takes a group input and is placed before its head adds its offset on every pass"_test = [] {
        gr::Graph inner;
        auto&     body = inner.emplaceBlock<Offset>({{"name", std::string("body")}});
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            initial = fixture.emplace<Source>({{"name", std::string("initial")}, {"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 10.f})}, {"mark_tag", false}});
        auto&                                                                                            offsets = fixture.emplace<Source>({{"name", std::string("offsets")}, {"n_samples_max", gr::Size_t{6U}}, {"values", gr::Tensor<float>(gr::data_from, {1.f})}, {"mark_tag", false}});
        auto&                                                                                            sink    = fixture.emplace<Sink>({{"log_samples", true}});
        const auto                                                                                       region  = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, initial.unique_name, "out", region, "loop:in");
        link(fixture.graph, offsets.unique_name, "out", region, "body:offset");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value()) << "the cycle closes on the head's asynchronous `next`, whichever member the walk starts from";

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{3.f, 13.f}) << std::format("three passes add an offset of 1 each: {}", results);
    };

    "a region whose body has an asynchronous input of its own and is placed before its head answers as usual"_test = [] {
        gr::Graph inner;
        auto&     body = inner.emplaceBlock<AddOneDrainingSide>({{"name", std::string("body")}});
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
        auto&     tap  = inner.emplaceBlock<Add>({{"name", std::string("tap")}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "in">(loop, tap).has_value());
        expect(inner.connect<"out", "side">(tap, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            initial = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 10.f})}, {"mark_tag", false}});
        auto&                                                                                            sink    = fixture.emplace<Sink>({{"log_samples", true}});
        const auto                                                                                       region  = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, initial.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value()) << "the cycle closes on the head's asynchronous `next`, so the region is accepted";

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{3.f, 13.f}) << std::format("three passes add 1 each: {}", results);
    };

    "a Loop whose `test` and `more` are not connected together is refused at start, naming them"_test = [] {
        const auto conditionOnOneSide = [](bool onTest) {
            gr::Graph inner;
            auto&     loop      = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
            auto&     body      = inner.emplaceBlock<Add>({{"name", std::string("body")}});
            auto&     condition = inner.emplaceBlock<Below>({{"name", std::string("condition")}, {"limit", 10.f}});
            expect(inner.connect<"out", "in">(loop, body).has_value());
            expect(inner.connect<"out", "next">(body, loop).has_value());
            if (onTest) {
                expect(inner.connect<"test", "in">(loop, condition).has_value());
            } else {
                expect(inner.connect<"out", "in">(body, condition).has_value());
                expect(inner.connect<"out", "more">(condition, loop).has_value());
            }
            return runRefused(std::move(inner), "loop");
        };
        for (const bool onTest : {true, false}) {
            const auto [state, reason] = conditionOnOneSide(onTest);
            expect(state == lifecycle::State::ERROR) << std::format("only `{}` connected: the run ends in {}", onTest ? "test" : "more", gr::meta::enumName(state).value_or("?"));
            expect(reason.contains("`test` and `more`")) << reason;
        }
    };

    "a body that cancels once its value reaches 3 ends that invocation before the next pass; the next value runs to its limit"_test = [] {
        gr::Graph inner;
        auto&     loop   = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{10U}}});
        auto&     body   = inner.emplaceBlock<Add>({{"name", std::string("body")}});
        auto&     cancel = inner.emplaceBlock<CancelFrom>({{"name", std::string("cancel")}, {"from", 3.f}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "in">(body, cancel).has_value());
        expect(inner.connect<"out", "next">(cancel, loop).has_value());
        expect(inner.connect<"cancel", "cancel">(cancel, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, -10.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}, {"log_tags", true}});
        const auto                                                                                       region = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, source.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        std::vector<std::string> reasons;
        std::vector<gr::Size_t>  passes;
        for (const auto& tag : sink._tags) {
            if (tag.map.contains(kStopReasonKey)) {
                reasons.emplace_back(tag.map.value_or<std::string_view>(kStopReasonKey, ""));
                passes.push_back(tag.map.value_or<gr::Size_t>(kPassesKey, 0U));
            }
        }
        expect(results == std::vector{3.f, 0.f}) << std::format("0+1+1+1 cancelled at 3; -10 for ten passes: {}", results);
        expect(reasons == std::vector<std::string>{"cancelled", "limit"}) << std::format("{}", reasons);
        expect(passes == std::vector<gr::Size_t>{3U, 10U}) << std::format("{}", passes);
    };

    "an answer tagged `error` ends its invocation with that reason and text; the next value runs to its limit"_test = [] {
        gr::Graph inner;
        auto&     loop  = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{10U}}});
        auto&     body  = inner.emplaceBlock<Add>({{"name", std::string("body")}});
        auto&     check = inner.emplaceBlock<ErrorFrom>({{"name", std::string("check")}, {"from", 3.f}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "in">(body, check).has_value());
        expect(inner.connect<"out", "next">(check, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, -10.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}, {"log_tags", true}});
        const auto                                                                                       region = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, source.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        std::vector<std::string> reasons;
        std::vector<std::string> errors;
        for (const auto& tag : sink._tags) {
            if (tag.map.contains(kStopReasonKey)) {
                reasons.emplace_back(tag.map.value_or<std::string_view>(kStopReasonKey, ""));
                errors.emplace_back(tag.map.value_or<std::string_view>(kErrorKey, ""));
            }
        }
        expect(results == std::vector{3.f, 0.f}) << std::format("the answer 3 carries the error; -10 for ten passes: {}", results);
        expect(reasons == std::vector<std::string>{"error", "limit"}) << std::format("{}", reasons);
        expect(errors == std::vector<std::string>{"out of range", ""}) << std::format("{}", errors);
    };

    "index carries each pass's number from 0, so a body adding it turns 0 into 0 + 0 + 1 + 2 = 3 in three passes"_test = [] {
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
        auto&     body = inner.emplaceBlock<AddPassIndex>({{"name", std::string("body")}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"index", "pass">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 10.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}});
        const auto                                                                                       region = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, source.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());
        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{3.f, 13.f}) << std::format("each invocation counts its passes from 0 again: {}", results);
    };

    "a deadline of 1 ns ends an invocation after its first pass with reason deadline; one of 10^6 s leaves it to the limit"_test = [] {
        const LoopRun tight = runLoop({0.f}, {{"max_iterations", gr::Size_t{10U}}, {"max_duration", 1e-9}});
        expect(tight.results == std::vector{1.f}) << std::format("{}", tight.results);
        expect(tight.reasons == std::vector<std::string>{"deadline"}) << std::format("{}", tight.reasons);
        expect(tight.passes == std::vector<gr::Size_t>{1U}) << "the deadline is tested after a pass, never before the first";
        const LoopRun loose = runLoop({0.f}, {{"max_iterations", gr::Size_t{10U}}, {"max_duration", 1e6}});
        expect(loose.results == std::vector{10.f} && loose.reasons == std::vector<std::string>{"limit"}) << std::format("{} {}", loose.results, loose.reasons);
    };

    "a deadline set while an invocation runs counts from that invocation's start, not from the clock's epoch"_test = [] {
        Loop<float> loop({{"max_iterations", gr::Size_t{3U}}});
        loop.init(loop.progress);
        gr::PortOut<float> initial;
        gr::PortIn<float>  body;
        gr::PortOut<float> answer;
        gr::PortIn<float>  result;
        expect(initial.connect(loop.in).has_value()) << fatal;
        expect(loop.out.connect(body).has_value()) << fatal;
        expect(answer.connect(loop.next).has_value()) << fatal;
        expect(loop.result.connect(result).has_value()) << fatal;
        expect(loop.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;
        const auto send = [](gr::PortOut<float>& to, float value) {
            auto span = to.reserve<gr::SpanReleasePolicy::ProcessAll>(1UZ);
            span[0UZ] = value;
            span.publish(1UZ);
        };
        const auto take = [](gr::PortIn<float>& from) {
            auto span = from.get<gr::SpanReleasePolicy::ProcessAll>(from.streamReader().available());
            return span.size();
        };

        send(initial, 0.f);
        std::ignore = loop.work(1UZ);
        expect(eq(take(body), 1UZ)) << "the first pass goes out";
        std::ignore = loop.settings().setStaged({{"max_duration", 60.}}); // well below the uptime the steady clock's epoch is counted from
        std::ignore = loop.settings().applyStagedParameters();
        send(answer, 1.f);
        std::ignore = loop.work(1UZ);
        expect(eq(take(result), 0UZ)) << "a 60 s deadline set a moment after the invocation started has not passed";
        expect(eq(take(body), 1UZ)) << "so the second pass goes out";
    };

    "a Loop carries a two-parameter state as one DataSet: three steps of a += 1, b *= 2 turn (0, 1) into (3, 8)"_test = [] {
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<gr::DataSet<float>>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
        auto&     step = inner.emplaceBlock<StepParameters>({{"name", std::string("step")}});
        expect(inner.connect<"out", "in">(loop, step).has_value());
        expect(inner.connect<"out", "next">(step, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<ParameterSource>();
        auto&                                                                                            sink   = fixture.emplace<ParameterSink>();
        const auto                                                                                       region = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, source.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());
        expect(eq(sink._received.size(), 1UZ)) << fatal;
        expect(sink._received[0UZ] == std::vector{3.f, 8.f}) << std::format("{}", sink._received[0UZ]);
    };

    "a stop ends a loop that never converges"_test = [] {
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}});
        auto&     body = inner.emplaceBlock<Add>({{"name", std::string("body")}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::Graph  graph;
        auto&      source = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f})}, {"mark_tag", false}});
        auto&      sink   = graph.emplaceBlock<Sink>();
        const auto region = addRegion(graph, std::move(inner));
        link(graph, source.unique_name, "out", region, "loop:in");
        link(graph, region, "loop:result", sink.unique_name, "in");

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value());
        std::thread runner([&scheduler] { std::ignore = scheduler.runAndWait(); });
        const auto  deadline = std::chrono::steady_clock::now() + 10s;
        while (body.passes.load() < 100UZ && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        expect(ge(body.passes.load(), 100UZ)) << "the loop runs before it is stopped";
        scheduler.requestStop();
        runner.join();
        expect(eq(sink._samples.size(), 0UZ)) << "a stopped loop publishes no result";
    };

    "a client reads a running Loop's pass count and cancels it by message through its group; with none running a cancel is refused"_test = [] {
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}});
        auto&     body = inner.emplaceBlock<Add>({{"name", std::string("body")}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::Graph  graph;
        auto&      source = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f})}, {"mark_tag", false}});
        auto&      sink   = graph.emplaceBlock<Sink>({{"log_samples", true}, {"log_tags", true}});
        const auto region = addRegion(graph, std::move(inner));
        link(graph, source.unique_name, "out", region, "loop:in");
        link(graph, region, "loop:result", sink.unique_name, "in");

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> scheduler;
        gr::MsgPortOut                                                        toScheduler;
        gr::MsgPortIn                                                         fromScheduler;
        expect(toScheduler.connect(scheduler.msgIn).has_value());
        expect(scheduler.msgOut.connect(fromScheduler).has_value());
        const auto replyOn = [&fromScheduler](std::string_view endpoint) -> std::optional<gr::Message> {
            const auto deadline = std::chrono::steady_clock::now() + 10s;
            while (std::chrono::steady_clock::now() < deadline) {
                ReaderSpanLike auto        messages = fromScheduler.streamReader().get();
                const auto                 found    = std::ranges::find_if(messages, [&](const gr::Message& message) { return gr::message::endpoint(message) == endpoint; });
                std::optional<gr::Message> reply    = found == messages.end() ? std::nullopt : std::optional<gr::Message>(*found);
                std::ignore                         = messages.consume(messages.size());
                if (reply) {
                    return reply;
                }
                std::this_thread::sleep_for(1ms);
            }
            return std::nullopt;
        };
        expect(scheduler.exchange(std::move(graph)).has_value());

        std::thread       runner([&scheduler] { std::ignore = scheduler.runAndWait(); });
        gr::on_scope_exit stopRunner = [&] { // a failed cancel leaves a loop without a limit running
            scheduler.requestStop();
            runner.join();
        };
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (body.passes.load() <= 100UZ && std::chrono::steady_clock::now() < deadline) { // the head counts a pass once the body's answer is back, one behind the body
            std::this_thread::sleep_for(1ms);
        }
        expect(gt(body.passes.load(), 100UZ)) << "the loop runs before it is asked";

        gr::emit<gr::message::Command::Get>(toScheduler, gr::property_map{}, {.endpoint = gr::block::property::kSetting, .serviceName = "loop"});
        const std::optional<gr::Message> settings = replyOn(gr::block::property::kSetting);
        expect(settings.has_value()) << "a member of a group answers a client" << fatal;
        const gr::Size_t passesRead = gr::message::data(*settings).value_or(gr::ValueMapView{}).value_or<gr::Size_t>("n_passes", 0U);
        expect(ge(passesRead, 100U)) << std::format("the pass count read while it runs: {}", passesRead);

        gr::emit<gr::message::Command::Set>(toScheduler, gr::property_map{}, {.endpoint = kCancelEndpoint, .serviceName = "loop"});
        const std::optional<gr::Message> cancelled = replyOn(kCancelEndpoint);
        expect(cancelled.has_value() && gr::message::data(*cancelled).has_value()) << "the running invocation accepts the cancel";

        while (scheduler.state() != gr::lifecycle::State::STOPPED && std::chrono::steady_clock::now() < deadline + 10s) {
            std::this_thread::sleep_for(1ms);
        }
        expect(scheduler.state() == gr::lifecycle::State::STOPPED) << "the cancel ends the only invocation, so the run finishes" << fatal;
        std::vector<std::string> reasons;
        for (const auto& tag : sink._tags) {
            if (tag.map.contains(kStopReasonKey)) {
                reasons.emplace_back(tag.map.value_or<std::string_view>(kStopReasonKey, ""));
            }
        }
        expect(reasons == std::vector<std::string>{"cancelled"}) << std::format("{}", reasons);
        expect(eq(sink._samples.size(), 1UZ)) << "and its result, the value it had reached, goes out";

        Loop<float>       idle;
        gr::Message       request = gr::message::make(gr::message::Command::Set, {.endpoint = kCancelEndpoint, .serviceName = "loop"}, gr::property_map{});
        const gr::Message refusal = idle.propertyCallbackCancel(std::move(request)).value();
        expect(!gr::message::data(refusal).has_value()) << "a Loop with no invocation running refuses a cancel";
    };

    "a region stopped mid-loop and run again answers only for its new run"_test = [] {
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}});
        auto&     body = inner.emplaceBlock<Add>({{"name", std::string("body")}});
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::Graph  graph;
        auto&      source = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{1U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f})}, {"mark_tag", false}});
        auto&      sink   = graph.emplaceBlock<Sink>({{"log_samples", true}});
        const auto region = addRegion(graph, std::move(inner));
        link(graph, source.unique_name, "out", region, "loop:in");
        link(graph, region, "loop:result", sink.unique_name, "in");

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value());
        std::thread runner([&scheduler] { std::ignore = scheduler.runAndWait(); });
        const auto  deadline = std::chrono::steady_clock::now() + 10s;
        while (body.passes.load() < 100UZ && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        expect(ge(body.passes.load(), 100UZ)) << "the first run loops until it is stopped";
        scheduler.requestStop();
        runner.join();
        const void* const interiorRing = loop.out.bufferIdentity();

        std::ignore         = loop.settings().setStaged({{"max_iterations", gr::Size_t{3U}}});
        auto       rerun    = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
        const bool finished = rerun.wait_for(10s) == std::future_status::ready;
        expect(finished) << "the second run, limited to three passes, finishes once its value is used up";
        if (!finished) {
            scheduler.requestStop();
        }
        expect(rerun.get().has_value());
        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{3.f}) << std::format("three passes from 0, nothing left over from the stopped run: {}", results);
        expect(loop.out.bufferIdentity() == interiorRing) << "the restart reuses the interior ring rather than allocating a new one";
    };
};

/// values with their selectors → [Case → branch k → next#k] → results of the last of `nRuns` runs; branch 0 adds 1, branch 1 adds 100
struct CaseRun {
    std::vector<float> results;
    lifecycle::State   graphState;
    std::size_t        branchOnePasses;
    std::string        firstRunError;
    std::string        firstRunLog;
};

CaseRun runCase(std::vector<float> values, std::vector<gr::Size_t> selectors, std::size_t nRuns = 1UZ) {
    gr::Graph inner;
    auto&     head        = inner.emplaceBlock<Case<float>>({{"name", std::string("case")}, {"n_branches", gr::Size_t{2U}}});
    auto&     plusOne     = inner.emplaceBlock<Add>({{"name", std::string("branch0")}});
    auto&     plusHundred = inner.emplaceBlock<Add>({{"name", std::string("branch1")}, {"addend", 100.f}});
    expect(inner.connect(head, gr::PortDefinition{"out#0"}, plusOne, gr::PortDefinition{"in"}).has_value());
    expect(inner.connect(plusOne, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#0"}).has_value());
    expect(inner.connect(head, gr::PortDefinition{"out#1"}, plusHundred, gr::PortDefinition{"in"}).has_value());
    expect(inner.connect(plusHundred, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#1"}).has_value());

    gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
    const auto                                                                                       nValues = static_cast<gr::Size_t>(values.size());
    auto&                                                                                            source  = fixture.emplace<Source>({{"n_samples_max", nValues}, {"values", gr::Tensor<float>(gr::data_from, values)}, {"mark_tag", false}});
    auto&                                                                                            select  = fixture.emplace<SelectSource>({{"values", selectors}});
    auto&                                                                                            sink    = fixture.emplace<Sink>({{"log_samples", true}});
    auto                                                                                             region  = gr::makeDeviceGroup(std::move(inner));
    expect(region.has_value()) << [&] { return region ? std::string{} : region.error().message; } << fatal;
    const std::string regionName(fixture.graph.addBlock(std::move(region->block))->uniqueName());
    link(fixture.graph, source.unique_name, "out", regionName, "case:in");
    link(fixture.graph, select.unique_name, "out", regionName, "case:select");
    link(fixture.graph, regionName, "case:result", sink.unique_name, "in");

    gr::log::HistoryLoggerBackend capture;
    gr::log::Backend* const       previousBackend = gr::log::setBackend(&capture);
    auto                          runner          = std::async(std::launch::async, [&fixture] { return fixture.run(); });
    const bool                    finished        = runner.wait_for(10s) == std::future_status::ready;
    expect(finished) << "a Case region ends instead of waiting";
    if (!finished) {
        fixture.scheduler().requestStop();
    }
    const std::expected<void, gr::Error> firstRun = runner.get();
    std::ignore                                   = gr::log::setBackend(previousBackend);
    std::string firstRunLog;
    std::ignore = capture.snapshot([](const gr::log::LogRecord& record, void* text) noexcept { static_cast<std::string*>(text)->append(record.text, record.textLength).push_back('\n'); }, &firstRunLog);

    for (std::size_t run = 1UZ; run < nRuns; ++run) {
        std::ignore = fixture.scheduler().runAndWait();
    }
    return {.results = {sink._samples.begin(), sink._samples.end()}, .graphState = fixture.scheduler().state(), .branchOnePasses = plusHundred.passes.load(), .firstRunError = firstRun ? std::string{} : firstRun.error().message, .firstRunLog = std::move(firstRunLog)};
}

const boost::ut::suite<"Case"> caseTests = [] {
    "each value runs only the branch its selector names, and the results keep their order"_test = [] {
        const CaseRun run = runCase({1.f, 2.f, 3.f}, {0U, 1U, 0U});
        expect(run.results == std::vector{2.f, 102.f, 4.f}) << std::format("{}", run.results);
        expect(run.graphState == lifecycle::State::STOPPED);
    };

    "a branch never selected still lets the region finish"_test = [] {
        const CaseRun run = runCase({1.f, 2.f}, {0U, 0U});
        expect(run.results == std::vector{2.f, 3.f}) << std::format("{}", run.results);
        expect(eq(run.branchOnePasses, 0UZ));
        expect(run.graphState == lifecycle::State::STOPPED);
    };

    "a Case region run a second time routes each value as on its first run"_test = [] {
        const CaseRun run = runCase({1.f, 2.f, 3.f}, {0U, 1U, 0U}, 2UZ);
        expect(run.results == std::vector{2.f, 102.f, 4.f}) << std::format("{}", run.results);
        expect(eq(run.branchOnePasses, 2UZ)) << "branch 1 ran once per run";
        expect(run.graphState == lifecycle::State::STOPPED);
    };

    "a Case without `select` is refused at start, not left waiting for a branch"_test = [] {
        gr::Graph inner;
        auto&     head    = inner.emplaceBlock<Case<float>>({{"name", std::string("case")}, {"n_branches", gr::Size_t{1U}}});
        auto&     plusOne = inner.emplaceBlock<Add>({{"name", std::string("branch0")}});
        expect(inner.connect(head, gr::PortDefinition{"out#0"}, plusOne, gr::PortDefinition{"in"}).has_value());
        expect(inner.connect(plusOne, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#0"}).has_value());
        const auto [state, reason] = runRefused(std::move(inner), "case");
        expect(state == lifecycle::State::ERROR) << std::format("the run ends in {}", gr::meta::enumName(state).value_or("?"));
        expect(reason.contains("`select` is not connected and active_branch 1 names no branch")) << reason;
    };

    "a selector naming no branch stops the region with an error"_test = [] {
        const CaseRun run = runCase({1.f}, {5U});
        expect(run.graphState == lifecycle::State::ERROR) << "an out-of-range selector is an error the flow graph sees";
        expect(run.results.empty());
    };

    "a selector naming no branch is reported once, by the Case, to the flow graph"_test = [] {
        const CaseRun run = runCase({1.f}, {5U});
        expect(run.firstRunError.contains("names no branch")) << std::format("the run returns the Case's reason: '{}'", run.firstRunError);
        expect(!run.firstRunLog.contains("names no branch") && !run.firstRunLog.contains("member 'case'")) << std::format("and nothing repeats it in the log: {}", run.firstRunLog);
    };

    "a Case whose `select` ends before `in` ends once the last selected branch has answered"_test = [] {
        const CaseRun run = runCase({1.f, 2.f, 3.f}, {0U, 1U});
        expect(run.results == std::vector{2.f, 102.f}) << std::format("the value without a selector is left unrouted, as selectors without a value are when `in` ends first: {}", run.results);
        expect(run.graphState == lifecycle::State::STOPPED);
    };

    "a change of n_branches is refused while the head waits for a branch's answer, and that answer still reaches `result`"_test = [] {
        Case<float> head({{"n_branches", gr::Size_t{2U}}});
        head.init(head.progress);
        gr::PortOut<float>      value;
        gr::PortOut<gr::Size_t> selector;
        gr::PortIn<float>       branch;
        gr::PortOut<float>      answer;
        gr::PortIn<float>       result;
        expect(fatal(eq(head.out.size(), 2UZ)));
        expect(value.connect(head.in).has_value()) << fatal;
        expect(selector.connect(head.select).has_value()) << fatal;
        expect(head.out[1UZ].connect(branch).has_value()) << fatal;
        expect(answer.connect(head.next[1UZ]).has_value()) << fatal;
        expect(head.result.connect(result).has_value()) << fatal;
        expect(head.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;
        const auto send = [](auto& to, auto sample) {
            auto span = to.template reserve<gr::SpanReleasePolicy::ProcessAll>(1UZ);
            span[0UZ] = sample;
            span.publish(1UZ);
        };
        const auto take = [](gr::PortIn<float>& from) {
            auto span = from.get<gr::SpanReleasePolicy::ProcessAll>(from.streamReader().available());
            return span.size();
        };

        send(value, 1.f);
        send(selector, gr::Size_t{1U});
        std::ignore = head.work(1UZ);
        expect(fatal(eq(take(branch), 1UZ))) << "the value goes down branch 1";
        std::ignore = head.settings().setStaged({{"n_branches", gr::Size_t{1U}}});
        std::ignore = head.settings().applyStagedParameters();
        expect(fatal(eq(head.n_branches.value, gr::Size_t{2U}))) << "removing the branch whose answer is awaited is refused";
        expect(fatal(eq(head.next.size(), 2UZ)));
        send(answer, 101.f);
        std::ignore = head.work(1UZ);
        expect(eq(take(result), 1UZ)) << "branch 1's answer is published";
    };

    "active_branch names the branch of the running invocation, else of the last one, and n_branches before the first; a change of the branch count and a reset keep a branch that still exists"_test = [] {
        Case<float> head({{"n_branches", gr::Size_t{3U}}});
        head.init(head.progress);
        gr::PortOut<float>      value;
        gr::PortOut<gr::Size_t> selector;
        gr::PortIn<float>       branch;
        gr::PortOut<float>      answer;
        gr::PortIn<float>       result;
        expect(value.connect(head.in).has_value()) << fatal;
        expect(selector.connect(head.select).has_value()) << fatal;
        expect(head.out[2UZ].connect(branch).has_value()) << fatal;
        expect(answer.connect(head.next[2UZ]).has_value()) << fatal;
        expect(head.result.connect(result).has_value()) << fatal;
        expect(head.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal;
        const auto send = [](auto& to, auto sample) {
            auto span = to.template reserve<gr::SpanReleasePolicy::ProcessAll>(1UZ);
            span[0UZ] = sample;
            span.publish(1UZ);
        };
        expect(eq(head.active_branch.value, gr::Size_t{3U})) << "before the first invocation";

        send(value, 1.f);
        send(selector, gr::Size_t{2U});
        std::ignore = head.work(1UZ);
        expect(eq(head.active_branch.value, gr::Size_t{2U})) << "while branch 2 runs";
        send(answer, 101.f);
        std::ignore = head.work(1UZ);
        expect(eq(head.active_branch.value, gr::Size_t{2U})) << "after branch 2 answered";
        const auto setBranchCount = [&head](gr::Size_t nBranches) {
            expect(head.settings().setStaged({{"n_branches", nBranches}}).empty());
            std::ignore = head.settings().applyStagedParameters();
        };
        setBranchCount(4U);
        expect(eq(head.active_branch.value, gr::Size_t{2U})) << "after a change of the branch count";
        head.active_branch = 0U;
        head.reset();
        expect(eq(head.active_branch.value, gr::Size_t{0U})) << "after a reset";
    };

    "a Case without `select` sends each value down the branch active_branch names, and a new active_branch takes the next value"_test = [] {
        Case<float> head({{"n_branches", gr::Size_t{2U}}, {"active_branch", gr::Size_t{1U}}});
        head.init(head.progress);
        gr::PortOut<float> value;
        gr::PortIn<float>  branch0;
        gr::PortIn<float>  branch1;
        gr::PortOut<float> answer0;
        gr::PortOut<float> answer1;
        gr::PortIn<float>  result;
        expect(value.connect(head.in).has_value()) << fatal;
        expect(head.out[0UZ].connect(branch0).has_value()) << fatal;
        expect(head.out[1UZ].connect(branch1).has_value()) << fatal;
        expect(answer0.connect(head.next[0UZ]).has_value()) << fatal;
        expect(answer1.connect(head.next[1UZ]).has_value()) << fatal;
        expect(head.result.connect(result).has_value()) << fatal;
        expect(head.changeStateTo(lifecycle::State::RUNNING).has_value()) << fatal << "a named branch stands in for `select`";
        const auto send = [](auto& to, float sample) {
            auto span = to.template reserve<gr::SpanReleasePolicy::ProcessAll>(1UZ);
            span[0UZ] = sample;
            span.publish(1UZ);
        };
        const auto take = [](gr::PortIn<float>& from) {
            auto span = from.get<gr::SpanReleasePolicy::ProcessAll>(from.streamReader().available());
            return span.size();
        };

        send(value, 1.f);
        std::ignore = head.work(1UZ);
        expect(eq(take(branch1), 1UZ)) << "the value goes down branch 1";
        expect(eq(take(branch0), 0UZ));
        send(answer1, 101.f);
        std::ignore = head.work(1UZ);
        expect(eq(take(result), 1UZ)) << "branch 1's answer is published";

        expect(head.settings().setStaged({{"active_branch", gr::Size_t{0U}}}).empty());
        std::ignore = head.settings().applyStagedParameters();
        send(value, 2.f);
        std::ignore = head.work(1UZ);
        expect(eq(take(branch0), 1UZ)) << "the next value goes down the newly named branch 0";
        expect(eq(take(branch1), 0UZ));
    };
};

struct AddConst : gr::Block<AddConst> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    float              addend = 1.f;
    GR_MAKE_REFLECTABLE(AddConst, in, out, addend);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x + addend; }
};

/// values → [Loop → `TBody` in a nested scheduler with a thread of its own → next], Repeat(3) → results of the last of `nRuns` runs, each run with a 10 s deadline
template<typename TBody>
std::pair<std::vector<float>, lifecycle::State> runThreadedBody(std::size_t nRuns = 1UZ) {
    gr::Graph nestedMembers;
    auto&     body   = nestedMembers.emplaceBlock<TBody>({{"name", std::string("body")}});
    auto      nested = std::make_shared<gr::SchedulerWrapper<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>>>();
    nested->setGraph(std::move(nestedMembers));

    gr::Graph                             inner;
    auto&                                 loop        = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
    const std::shared_ptr<gr::BlockModel> nestedBlock = inner.addBlock(std::static_pointer_cast<gr::BlockModel>(nested));
    expect(nested->exportPort(true, body.unique_name, gr::PortDirection::INPUT, "in", "in").has_value()) << fatal;
    expect(nested->exportPort(true, body.unique_name, gr::PortDirection::OUTPUT, "out", "out").has_value()) << fatal;
    const std::string threaded(nestedBlock->uniqueName());
    link(inner, loop.unique_name, "out", threaded, "in");
    link(inner, threaded, "out", loop.unique_name, "next");

    gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
    auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 10.f})}, {"mark_tag", false}});
    auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}});
    const auto                                                                                       region = addRegion(fixture.graph, std::move(inner));
    link(fixture.graph, source.unique_name, "out", region, "loop:in");
    link(fixture.graph, region, "loop:result", sink.unique_name, "in");

    for (std::size_t run = 0UZ; run < nRuns; ++run) {
        auto       runner   = std::async(std::launch::async, [&fixture, run] { return run == 0UZ ? fixture.run() : fixture.scheduler().runAndWait(); });
        const bool finished = runner.wait_for(10s) == std::future_status::ready;
        expect(finished) << std::format("a region whose body runs on a thread of its own still ends, with its result or its error, in run {}", run);
        if (!finished) {
            fixture.scheduler().requestStop();
        }
        std::ignore = runner.get();
    }
    return {{sink._samples.begin(), sink._samples.end()}, fixture.scheduler().state()};
}

const boost::ut::suite<"region composition"> compositionTests = [] {
    "a Case nested in a While body sends each pass down the branch its value selects"_test = [] {
        gr::Graph caseMembers;
        auto&     head = caseMembers.emplaceBlock<Case<float>>({{"name", std::string("case")}, {"n_branches", gr::Size_t{2U}}});
        auto&     even = caseMembers.emplaceBlock<Add>({{"name", std::string("even")}});
        auto&     odd  = caseMembers.emplaceBlock<Add>({{"name", std::string("odd")}, {"addend", 3.f}});
        expect(caseMembers.connect(head, gr::PortDefinition{"out#0"}, even, gr::PortDefinition{"in"}).has_value());
        expect(caseMembers.connect(even, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#0"}).has_value());
        expect(caseMembers.connect(head, gr::PortDefinition{"out#1"}, odd, gr::PortDefinition{"in"}).has_value());
        expect(caseMembers.connect(odd, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#1"}).has_value());
        auto caseRegion = gr::makeDeviceGroup(std::move(caseMembers));
        expect(caseRegion.has_value()) << fatal;

        gr::Graph         loopMembers;
        const std::string caseName(loopMembers.addBlock(std::move(caseRegion->block))->uniqueName());
        auto&             loop      = loopMembers.emplaceBlock<Loop<float>>({{"name", std::string("loop")}});
        auto&             parity    = loopMembers.emplaceBlock<Parity>({{"name", std::string("parity")}});
        auto&             condition = loopMembers.emplaceBlock<Below>({{"name", std::string("condition")}, {"limit", 10.f}});
        link(loopMembers, loop.unique_name, "out", caseName, "case:in");
        expect(loopMembers.connect<"out", "in">(loop, parity).has_value());
        link(loopMembers, parity.unique_name, "out", caseName, "case:select");
        link(loopMembers, caseName, "case:result", loop.unique_name, "next");
        expect(loopMembers.connect<"test", "in">(loop, condition).has_value());
        expect(loopMembers.connect<"out", "more">(condition, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 2.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}});
        const auto                                                                                       region = addRegion(fixture.graph, std::move(loopMembers));
        link(fixture.graph, source.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{12.f, 10.f}) << std::format("even values add 1, odd ones 3, while below 10: 0-1-4-5-8-9-12 and 2-3-6-7-10, got {}", results);
        expect(eq(even.passes.load(), 5UZ) && eq(odd.passes.load(), 5UZ)) << "three even and three odd passes, then two of each";
    };

    "a threaded sub-graph as a region's body runs and ends as a plain body does"_test = [] {
        const auto [results, state] = runThreadedBody<Add>();
        expect(results == std::vector{3.f, 13.f}) << std::format("three passes add 1 each: {}", results);
        expect(state != lifecycle::State::ERROR);
    };

    "a threaded sub-graph as a region's body runs again when its region is run a second time"_test = [] {
        const auto [results, state] = runThreadedBody<Add>(2UZ);
        expect(results == std::vector{3.f, 13.f}) << std::format("the second run's three passes add 1 each: {}", results);
        expect(state != lifecycle::State::ERROR);
    };

    "a threaded sub-graph failing inside a region stops its parent with an error"_test = [] {
        const auto [results, state] = runThreadedBody<FailsOnFirstCall>();
        expect(results.empty()) << std::format("{}", results);
        expect(state == lifecycle::State::ERROR) << std::format("the parent ends in {}", gr::meta::enumName(state).value_or("?"));
    };
};

const boost::ut::suite<"region use cases"> useCaseTests = [] {
    "a body inside a Repeat region applies the settings stored for the context of the value it runs on, and each result keeps its context"_test = [] {
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{2U}}});
        auto&     body = inner.emplaceBlock<Add>({{"name", std::string("body")}});
        expect(body.settings().set({{"addend", 10.f}}, gr::SettingsCtx{.time = 1U, .context = "B"}).empty()) << "B stores addend 10; A has none and falls back to the default 1";
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 0.f})}, {"mark_tag", false}});
        source._tags                                                                                            = {{0UZ, {{std::string(gr::tag::kContext.key()), std::string("A")}, {std::string(gr::tag::kContextTime.key()), std::uint64_t{100U}}}}, //
                                                                                                       {1UZ, {{std::string(gr::tag::kContext.key()), std::string("B")}, {std::string(gr::tag::kContextTime.key()), std::uint64_t{200U}}}}};
        auto&      sink                                                                                         = fixture.emplace<Sink>({{"log_samples", true}, {"log_tags", true}});
        const auto region                                                                                       = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, source.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{2.f, 20.f}) << std::format("two passes of +1 under A, of +10 under B: {}", results);
        std::vector<std::string>   contexts;
        std::vector<std::uint64_t> times;
        for (const auto& tag : sink._tags) {
            if (tag.map.contains(kStopReasonKey)) {
                contexts.emplace_back(tag.map.value_or<std::string_view>(gr::tag::kContext.key(), ""));
                times.push_back(tag.map.value_or<std::uint64_t>(gr::tag::kContextTime.key(), 0U));
                expect(!tag.map.contains(gr::tag::kEndOfStream.key())) << "the end of stream is not a result's tag";
            }
        }
        expect(contexts == std::vector<std::string>{"A", "B"}) << std::format("each result keeps its value's context: {}", contexts);
        expect(times == std::vector<std::uint64_t>{100U, 200U}) << "and its ctx_time";
    };

    "a Case region sends a value's context into the branch and keeps it on the result"_test = [] {
        gr::Graph inner;
        auto&     head    = inner.emplaceBlock<Case<float>>({{"name", std::string("case")}, {"n_branches", gr::Size_t{2U}}});
        auto&     branch0 = inner.emplaceBlock<Add>({{"name", std::string("branch0")}});
        auto&     branch1 = inner.emplaceBlock<Add>({{"name", std::string("branch1")}, {"addend", 100.f}});
        expect(branch0.settings().set({{"addend", 5.f}}, gr::SettingsCtx{.time = 1U, .context = "B"}).empty());
        expect(inner.connect(head, gr::PortDefinition{"out#0"}, branch0, gr::PortDefinition{"in"}).has_value());
        expect(inner.connect(branch0, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#0"}).has_value());
        expect(inner.connect(head, gr::PortDefinition{"out#1"}, branch1, gr::PortDefinition{"in"}).has_value());
        expect(inner.connect(branch1, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#1"}).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 0.f})}, {"mark_tag", false}});
        source._tags                                                                                            = {{0UZ, {{std::string(gr::tag::kContext.key()), std::string("A")}}}, {1UZ, {{std::string(gr::tag::kContext.key()), std::string("B")}}}};
        auto&             select                                                                                = fixture.emplace<SelectSource>({{"values", std::vector<gr::Size_t>{0U, 0U}}});
        auto&             sink                                                                                  = fixture.emplace<Sink>({{"log_samples", true}, {"log_tags", true}});
        const std::string regionName(fixture.graph.addBlock(std::move(gr::makeDeviceGroup(std::move(inner))->block))->uniqueName());
        link(fixture.graph, source.unique_name, "out", regionName, "case:in");
        link(fixture.graph, select.unique_name, "out", regionName, "case:select");
        link(fixture.graph, regionName, "case:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{1.f, 5.f}) << std::format("branch 0 adds its default 1 under A, its stored 5 under B: {}", results);
        std::vector<std::string> contexts;
        for (const auto& tag : sink._tags) {
            if (tag.map.contains(gr::tag::kContext.key())) {
                contexts.emplace_back(tag.map.value_or<std::string_view>(gr::tag::kContext.key(), ""));
            }
        }
        expect(contexts == std::vector<std::string>{"A", "B"}) << std::format("{}", contexts);
    };

    "packets go to the decoder their header names and leave in arrival order, a control packet taking three decoding rounds"_test = [] {
        gr::Graph controlMembers;
        auto&     rounds  = controlMembers.emplaceBlock<Loop<float>>({{"name", std::string("rounds")}, {"max_iterations", gr::Size_t{3U}}});
        auto&     control = controlMembers.emplaceBlock<Add>({{"name", std::string("control")}, {"addend", 10.f}});
        expect(controlMembers.connect<"out", "in">(rounds, control).has_value());
        expect(controlMembers.connect<"out", "next">(control, rounds).has_value());
        auto controlDecoder = gr::makeDeviceGroup(std::move(controlMembers), {"rounds:more", "rounds:test"});
        expect(controlDecoder.has_value()) << fatal;

        gr::Graph         dispatchMembers;
        auto&             dispatch = dispatchMembers.emplaceBlock<Case<float>>({{"name", std::string("dispatch")}, {"n_branches", gr::Size_t{2U}}});
        auto&             header   = dispatchMembers.emplaceBlock<HeaderType>({{"name", std::string("header")}});
        auto&             data     = dispatchMembers.emplaceBlock<Add>({{"name", std::string("data")}});
        const std::string controlName(dispatchMembers.addBlock(std::move(controlDecoder->block))->uniqueName());
        expect(dispatchMembers.connect(header, gr::PortDefinition{"out"}, dispatch, gr::PortDefinition{"select"}).has_value());
        expect(dispatchMembers.connect(dispatch, gr::PortDefinition{"out#0"}, data, gr::PortDefinition{"in"}).has_value());
        expect(dispatchMembers.connect(data, gr::PortDefinition{"out"}, dispatch, gr::PortDefinition{"next#0"}).has_value());
        link(dispatchMembers, dispatch.unique_name, "out#1", controlName, "rounds:in");
        link(dispatchMembers, controlName, "rounds:result", dispatch.unique_name, "next#1");

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            packets = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{4U}}, {"values", gr::Tensor<float>(gr::data_from, {5.f, -2.f, 7.f, -9.f})}, {"mark_tag", false}});
        auto&                                                                                            sink    = fixture.emplace<Sink>({{"log_samples", true}});
        auto                                                                                             region  = gr::makeDeviceGroup(std::move(dispatchMembers));
        expect(region.has_value()) << fatal;
        const std::string regionName(fixture.graph.addBlock(std::move(region->block))->uniqueName());
        link(fixture.graph, packets.unique_name, "out", regionName, "dispatch:in");
        link(fixture.graph, packets.unique_name, "out", regionName, "header:in");
        link(fixture.graph, regionName, "dispatch:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> decoded(sink._samples.begin(), sink._samples.end());
        expect(decoded == std::vector{6.f, 28.f, 8.f, 21.f}) << std::format("data packets add 1, control packets 3 x 10, in arrival order: {}", decoded);
        expect(eq(data.passes.load(), 2UZ) && eq(control.passes.load(), 6UZ)) << "each packet is decoded once, by the decoder its header names";
    };

    "a per-event estimate is refined until it falls to the tolerance, tagged with how it stopped and after how many passes"_test = [] {
        gr::Graph inner;
        auto&     loop      = inner.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{8U}}});
        auto&     refine    = inner.emplaceBlock<Halve>({{"name", std::string("refine")}});
        auto&     tolerance = inner.emplaceBlock<Above>({{"name", std::string("tolerance")}, {"limit", 1.f / 64.f}});
        expect(inner.connect<"out", "in">(loop, refine).has_value());
        expect(inner.connect<"out", "next">(refine, loop).has_value());
        expect(inner.connect<"test", "in">(loop, tolerance).has_value());
        expect(inner.connect<"out", "more">(tolerance, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            events = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{3U}}, {"values", gr::Tensor<float>(gr::data_from, {1.f, 0.5f, 64.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}, {"log_tags", true}});
        const auto                                                                                       region = addRegion(fixture.graph, std::move(inner));
        link(fixture.graph, events.unique_name, "out", region, "loop:in");
        link(fixture.graph, region, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value());

        const std::vector<float> estimates(sink._samples.begin(), sink._samples.end());
        std::vector<std::string> reasons;
        std::vector<gr::Size_t>  passes;
        for (const auto& tag : sink._tags) {
            if (tag.map.contains(kStopReasonKey)) {
                reasons.emplace_back(tag.map.value_or<std::string_view>(kStopReasonKey, ""));
                passes.push_back(tag.map.value_or<gr::Size_t>(kPassesKey, 0U));
            }
        }
        expect(estimates == std::vector{1.f / 64.f, 1.f / 64.f, 0.25f}) << std::format("1 and 0.5 halve down to 1/64, 64 stops at the limit after 8 halvings: {}", estimates);
        expect(reasons == std::vector<std::string>{"converged", "converged", "limit"}) << std::format("{}", reasons);
        expect(passes == std::vector<gr::Size_t>{6U, 5U, 8U}) << std::format("{}", passes);
    };
};

const boost::ut::suite<"region on a device domain"> deviceTests = [] {
    static_assert(gr::device::DeviceRelocatable<Loop<float>>, "a loop head may be placed on a device");
    static_assert(gr::device::DeviceRelocatable<Case<float>>, "a case head may be placed on a device");

    const auto servedSyclDomain = [] -> std::optional<std::string> {
        gr::testing::registerDeviceRuntimes();
        const std::optional<std::string_view> domain = gr::testing::firstServedSyclDomain();
        if (!domain) {
            expect(!gr::testing::deviceDomainRequired("host:sycl")) << "GR4_REQUIRE_DEVICE names host:sycl, so this lane must exercise it rather than skip";
            boost::ut::log << "skipped: no SYCL domain is served";
            return std::nullopt;
        }
        return std::string(*domain);
    };

    "a While region placed on a SYCL domain runs there and answers as one on the host does"_test = [&] {
        const std::optional<std::string> domain = servedSyclDomain();
        if (!domain) {
            return;
        }
        const auto placed = [&](std::string name, gr::property_map settings = {}) {
            settings["name"]           = std::move(name);
            settings["compute_domain"] = *domain;
            return settings;
        };
        gr::Graph inner;
        auto&     loop      = inner.emplaceBlock<Loop<float>>(placed("loop"));
        auto&     body      = inner.emplaceBlock<AddConst>(placed("body"));
        auto&     condition = inner.emplaceBlock<Below>(placed("condition", {{"limit", 5.f}}));
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());
        expect(inner.connect<"test", "in">(loop, condition).has_value());
        expect(inner.connect<"out", "more">(condition, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 3.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}});
        auto                                                                                             region = gr::makeDeviceGroup(std::move(inner), {"loop:more", "loop:test"});
        expect(region.has_value()) << fatal;
        const std::shared_ptr<gr::BlockModel> regionBlock = fixture.graph.addBlock(std::move(region->block));
        const std::string                     regionName(regionBlock->uniqueName());
        link(fixture.graph, source.unique_name, "out", regionName, "loop:in");
        link(fixture.graph, regionName, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value()) << std::format("the region on '{}' finishes once its initial values are used up", *domain);

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{5.f, 5.f}) << std::format("on '{}': {}", *domain, results);
        expect(loop._deviceContext != nullptr) << "the head runs on the SYCL domain rather than falling back to the host";
        expect(body._deviceContext != nullptr && condition._deviceContext != nullptr) << "the body and the condition run on the SYCL domain";
        const auto onDeviceOnly = std::ranges::count_if(regionBlock->edges(), [](const gr::Edge& edge) { return edge._domain.access == gr::Access::DeviceOnly; });
        expect(onDeviceOnly == 4) << std::format("the four edges inside the region are device-only, so the host reaches their values only through the head's copies; {} are", onDeviceOnly);
    };

    "a While region on a SYCL domain run a second time answers as on its first run, on the same device rings"_test = [&] {
        const std::optional<std::string> domain = servedSyclDomain();
        if (!domain) {
            return;
        }
        const auto placed = [&](std::string name, gr::property_map settings = {}) {
            settings["name"]           = std::move(name);
            settings["compute_domain"] = *domain;
            return settings;
        };
        gr::Graph inner;
        auto&     loop      = inner.emplaceBlock<Loop<float>>(placed("loop"));
        auto&     body      = inner.emplaceBlock<AddConst>(placed("body"));
        auto&     condition = inner.emplaceBlock<Below>(placed("condition", {{"limit", 5.f}}));
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());
        expect(inner.connect<"test", "in">(loop, condition).has_value());
        expect(inner.connect<"out", "more">(condition, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 3.f})}, {"mark_tag", false}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}});
        auto                                                                                             region = gr::makeDeviceGroup(std::move(inner), {"loop:more", "loop:test", "loop:cancel"});
        expect(region.has_value()) << fatal;
        const std::string regionName(fixture.graph.addBlock(std::move(region->block))->uniqueName());
        link(fixture.graph, source.unique_name, "out", regionName, "loop:in");
        link(fixture.graph, regionName, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value()) << std::format("the first run on '{}' finishes", *domain);
        const void* const interiorRing = loop.out.bufferIdentity();

        expect(fixture.scheduler().runAndWait().has_value()) << std::format("the second run on '{}' finishes", *domain);
        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{5.f, 5.f}) << std::format("on '{}', the second run answers 0 and 3 alike, nothing left over from the first: {}", *domain, results);
        expect(loop.out.bufferIdentity() == interiorRing) << "the restart reuses the interior device ring";
        expect(loop._deviceContext != nullptr) << "the head still runs on the SYCL domain after the restart";
    };

    "a cancel reaching a Loop region on a SYCL domain ends one invocation; the next runs to its limit"_test = [&] {
        const std::optional<std::string> domain = servedSyclDomain();
        if (!domain) {
            return;
        }
        const auto placed = [&](std::string name, gr::property_map settings = {}) {
            settings["name"]           = std::move(name);
            settings["compute_domain"] = *domain;
            return settings;
        };
        gr::Graph inner;
        auto&     loop = inner.emplaceBlock<Loop<float>>(placed("loop", {{"max_iterations", gr::Size_t{3U}}}));
        auto&     body = inner.emplaceBlock<AddConst>(placed("body"));
        expect(inner.connect<"out", "in">(loop, body).has_value());
        expect(inner.connect<"out", "next">(body, loop).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<ValuesWithCancels>({{"values", std::vector{0.f, 10.f}}, {"n_cancels", gr::Size_t{1U}}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}, {"log_tags", true}});
        auto                                                                                             region = gr::makeDeviceGroup(std::move(inner), {"loop:more", "loop:test"});
        expect(region.has_value()) << fatal;
        const std::string regionName(fixture.graph.addBlock(std::move(region->block))->uniqueName());
        link(fixture.graph, source.unique_name, "out", regionName, "loop:in");
        link(fixture.graph, source.unique_name, "cancel", regionName, "loop:cancel");
        link(fixture.graph, regionName, "loop:result", sink.unique_name, "in");
        expect(fixture.run().has_value()) << std::format("the region on '{}' finishes once its values are used up", *domain);

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        std::vector<std::string> reasons;
        for (const auto& tag : sink._tags) {
            if (tag.map.contains(kStopReasonKey)) {
                reasons.emplace_back(tag.map.value_or<std::string_view>(kStopReasonKey, ""));
            }
        }
        expect(results == std::vector{0.f, 13.f}) << std::format("on '{}', 0 cancelled before its first pass, 10 after three: {}", *domain, results);
        expect(reasons == std::vector<std::string>{"cancelled", "limit"}) << std::format("{}", reasons);
        expect(loop._deviceContext != nullptr) << "the head runs on the SYCL domain";
    };

    "a Case region placed on a SYCL domain runs there and answers as one on the host does"_test = [&] {
        const std::optional<std::string> domain = servedSyclDomain();
        if (!domain) {
            return;
        }
        const auto placed = [&](std::string name, gr::property_map settings = {}) {
            settings["name"]           = std::move(name);
            settings["compute_domain"] = *domain;
            return settings;
        };
        gr::Graph inner;
        auto&     head        = inner.emplaceBlock<Case<float>>(placed("case", {{"n_branches", gr::Size_t{2U}}}));
        auto&     plusOne     = inner.emplaceBlock<AddConst>(placed("branch0"));
        auto&     plusHundred = inner.emplaceBlock<AddConst>(placed("branch1", {{"addend", 100.f}}));
        expect(inner.connect(head, gr::PortDefinition{"out#0"}, plusOne, gr::PortDefinition{"in"}).has_value());
        expect(inner.connect(plusOne, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#0"}).has_value());
        expect(inner.connect(head, gr::PortDefinition{"out#1"}, plusHundred, gr::PortDefinition{"in"}).has_value());
        expect(inner.connect(plusHundred, gr::PortDefinition{"out"}, head, gr::PortDefinition{"next#1"}).has_value());

        gr::testing::GraphFixture<gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>> fixture;
        auto&                                                                                            source = fixture.emplace<Source>({{"n_samples_max", gr::Size_t{3U}}, {"values", gr::Tensor<float>(gr::data_from, {1.f, 2.f, 3.f})}, {"mark_tag", false}});
        auto&                                                                                            select = fixture.emplace<SelectSource>({{"values", std::vector<gr::Size_t>{0U, 1U, 0U}}});
        auto&                                                                                            sink   = fixture.emplace<Sink>({{"log_samples", true}});
        auto                                                                                             region = gr::makeDeviceGroup(std::move(inner));
        expect(region.has_value()) << fatal;
        const std::string regionName(fixture.graph.addBlock(std::move(region->block))->uniqueName());
        link(fixture.graph, source.unique_name, "out", regionName, "case:in");
        link(fixture.graph, select.unique_name, "out", regionName, "case:select");
        link(fixture.graph, regionName, "case:result", sink.unique_name, "in");
        expect(fixture.run().has_value()) << std::format("the region on '{}' finishes once its values are used up", *domain);

        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{2.f, 102.f, 4.f}) << std::format("on '{}': {}", *domain, results);
        expect(head._deviceContext != nullptr) << "the head runs on the SYCL domain rather than falling back to the host";
    };
};

/// runs a loaded graph to its end, with a 10 s deadline, and answers what its block named `sink` received
std::vector<float> runToEnd(auto graph) {
    const auto sinkModel = std::ranges::find_if(graph->blocks(), [](const auto& block) { return block->name() == "sink"; });
    expect(sinkModel != graph->blocks().end()) << fatal;
    const std::shared_ptr<BlockModel> sinkBlock = *sinkModel;

    gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> scheduler;
    expect(scheduler.exchange(std::move(graph)).has_value()) << fatal;
    auto       runner   = std::async(std::launch::async, [&scheduler] { return scheduler.runAndWait(); });
    const bool finished = runner.wait_for(10s) == std::future_status::ready;
    expect(finished) << "the loaded graph finishes once its sources are used up";
    if (!finished) {
        scheduler.requestStop();
    }
    expect(runner.get().has_value());
    const auto& samples = static_cast<Sink*>(sinkBlock->raw())->_samples;
    return {samples.begin(), samples.end()};
}

const boost::ut::suite<"region graph file"> graphFileTests = [] {
    "blocks of a loop already in a graph, grouped into a named gr::DeviceGroup, run as a region built as one"_test = [] {
        gr::BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;

        gr::Graph graph;
        auto&     source = graph.emplaceBlock<Source>({{"n_samples_max", gr::Size_t{2U}}, {"values", gr::Tensor<float>(gr::data_from, {0.f, 10.f})}, {"mark_tag", false}});
        auto&     loop   = graph.emplaceBlock<Loop<float>>({{"name", std::string("loop")}, {"max_iterations", gr::Size_t{3U}}});
        auto&     body   = graph.emplaceBlock<Add>({{"name", std::string("body")}});
        auto&     sink   = graph.emplaceBlock<Sink>({{"log_samples", true}});
        expect(graph.connect<"out", "in">(source, loop).has_value());
        expect(graph.connect<"out", "in">(loop, body).has_value());
        expect(graph.connect<"out", "next">(body, loop).has_value());
        expect(graph.connect<"result", "in">(loop, sink).has_value());

        const std::array<std::shared_ptr<gr::BlockModel>, 2UZ> members{*gr::graph::findBlock(graph, loop), *gr::graph::findBlock(graph, body)};
        const auto                                             region = graph.groupBlocks(members, "gr::DeviceGroup", registry, gr::property_map{{"name", std::string("region")}});
        expect(region.has_value()) << [&] { return region ? std::string{} : region.error().message; } << fatal;
        expect(eq((*region)->name(), std::string_view("region"))) << "the group takes the parameters it is created with";
        expect((*region)->asSchedulerModel() != nullptr) << "a managed group";

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> scheduler;
        expect(scheduler.exchange(std::move(graph)).has_value());
        expect(scheduler.runAndWait().has_value());
        const std::vector<float> results(sink._samples.begin(), sink._samples.end());
        expect(results == std::vector{3.f, 13.f}) << std::format("{}", results);
    };

    "a Repeat region saved to a graph file and loaded back keeps its name and compute_domain and runs as one built in code does"_test = [] {
        using Counter = gr::testing::CountingSource<float>;
        gr::BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;
        expect(registry.insert<Loop<float>>().has_value()) << fatal;
        expect(registry.insert<Add, "qa::Add">().has_value()) << fatal;
        expect(registry.insert<Counter, "qa::Counter">().has_value()) << fatal;
        expect(registry.insert<Sink, "qa::Sink">().has_value()) << fatal;

        constexpr std::string_view kGraph = R"(
blocks:
  - id: qa::Counter
    parameters:
      name: source
      default_value: !!float32 10
      n_samples_max: !!uint32 2
  - id: SUBGRAPH
    parameters:
      name: region
      compute_domain: host
    scheduler:
      id: gr::DeviceGroup
    graph:
      blocks:
        - id: gr::basic::Loop<float32>
          parameters:
            name: loop
            max_iterations: !!uint32 3
        - id: qa::Add
          parameters:
            name: body
      connections:
        - [loop, out, body, in]
        - [body, out, loop, next]
      exported_ports:
        - [loop, INPUT, in, in]
        - [loop, OUTPUT, result, result]
  - id: qa::Sink
    parameters:
      name: sink
      log_samples: true
connections:
  - [source, out, region, in]
  - [region, result, sink, in]
)";
        auto                       first  = gr::loadGrc(kGraph, registry);
        expect(first.has_value()) << [&] { return std::format("{}", first.error()); } << fatal;
        const std::string saved = gr::saveGrc(**first, registry);
        expect(saved.contains("gr::DeviceGroup")) << std::format("the region keeps its scheduler id when saved:\n{}", saved);
        gr::log::HistoryLoggerBackend capture;
        gr::log::Backend* const       previousBackend = gr::log::setBackend(&capture);
        auto                          loaded          = gr::loadGrc(saved, registry);
        std::ignore                                   = gr::log::setBackend(previousBackend);
        expect(loaded.has_value()) << [&] { return std::format("{}", loaded.error()); } << fatal;
        std::size_t refusals = 0UZ;
        std::ignore          = capture.snapshot([](const gr::log::LogRecord& record, void* count) noexcept { *static_cast<std::size_t*>(count) += std::string_view(record.text, record.textLength).contains("settings refused") ? 1UZ : 0UZ; }, &refusals);
        expect(eq(refusals, 0UZ)) << "a saved region loads back without refusing the settings its own save wrote";
        const auto region = std::ranges::find_if((*loaded)->blocks(), [](const auto& block) { return block->name() == "region"; });
        expect(region != (*loaded)->blocks().end() && (*region)->blockCategory() == block::Category::ScheduledBlockGroup) << fatal;
        const auto domain = (*region)->settings().get("compute_domain");
        expect(domain.has_value() && domain->value_or(std::string_view{}) == "host") << "the region keeps the compute_domain its graph file gave it";

        const std::vector<float> results = runToEnd(std::move(*loaded));
        expect(results == std::vector{14.f, 15.f}) << std::format("the counter emits 11 and 12, three passes add 3 each: {}", results);
    };

    "a Case region whose branches are wired in a graph file, saved and loaded back, routes each value as one built in code does"_test = [] {
        using Counter = gr::testing::CountingSource<float>;
        gr::BlockRegistry registry;
        expect(registry.insert<gr::DeviceGroup>().has_value()) << fatal;
        expect(registry.insert<Case<float>>().has_value()) << fatal;
        expect(registry.insert<Add, "qa::Add">().has_value()) << fatal;
        expect(registry.insert<Counter, "qa::Counter">().has_value()) << fatal;
        expect(registry.insert<SelectSource, "qa::Select">().has_value()) << fatal;
        expect(registry.insert<Sink, "qa::Sink">().has_value()) << fatal;

        constexpr std::string_view kGraph = R"(
blocks:
  - id: qa::Counter
    parameters:
      name: values
      default_value: !!float32 10
      n_samples_max: !!uint32 3
  - id: qa::Select
    parameters:
      name: selectors
      values: !!uint32 [0, 1, 0]
  - id: SUBGRAPH
    parameters:
      name: region
    scheduler:
      id: gr::DeviceGroup
    graph:
      blocks:
        - id: gr::basic::Case<float32>
          parameters:
            name: case
            n_branches: !!uint32 2
        - id: qa::Add
          parameters:
            name: branch0
        - id: qa::Add
          parameters:
            name: branch1
            addend: !!float32 100
      connections:
        - [case, "out#0", branch0, in]
        - [branch0, out, case, "next#0"]
        - [case, "out#1", branch1, in]
        - [branch1, out, case, "next#1"]
      exported_ports:
        - [case, INPUT, in, in]
        - [case, INPUT, select, select]
        - [case, OUTPUT, result, result]
  - id: qa::Sink
    parameters:
      name: sink
      log_samples: true
connections:
  - [values, out, region, in]
  - [selectors, out, region, select]
  - [region, result, sink, in]
)";
        auto                       first  = gr::loadGrc(kGraph, registry);
        expect(first.has_value()) << [&] { return std::format("{}", first.error()); } << fatal;
        auto loaded = gr::loadGrc(gr::saveGrc(**first, registry), registry);
        expect(loaded.has_value()) << [&] { return std::format("{}", loaded.error()); } << fatal;

        const std::vector<float> results = runToEnd(std::move(*loaded));
        expect(results == std::vector{12.f, 112.f, 14.f}) << std::format("the counter emits 11, 12, 13; branch 0 adds 1, branch 1 adds 100: {}", results);
    };
};

} // namespace gr::basic::loop_test

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
