#include <gnuradio-4.0/meta/utils.hpp>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

#include <gnuradio-4.0/basic/ClockSource.hpp>
#include <gnuradio-4.0/basic/FunctionGenerator.hpp>
#include <gnuradio-4.0/basic/StreamToDataSet.hpp>
#include <gnuradio-4.0/testing/ImChartMonitor.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <boost/ut.hpp>

#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <source_location>
#include <string_view>

const boost::ut::suite<"StreamToDataSet Block"> selectorTest = [] {
    using namespace boost::ut;

    if (std::getenv("DISABLE_SENSITIVE_TESTS") == nullptr) {
        // conditionally enable visual tests outside the CI
        boost::ext::ut::cfg<override> = {.tag = std::vector<std::string_view>{"visual", "benchmarks"}};
    }

    auto runUIExample = [](std::uint32_t lengthSeconds, std::string filter, gr::Size_t preSamples = 0U, gr::Size_t postSamples = 0U, gr::Size_t maxSamples = 10000U) {
        using namespace gr;
        using namespace gr::basic;
        using namespace gr::testing;

        using namespace function_generator;
        const std::uint32_t kN_SAMPLES_MAX = 1000U * lengthSeconds;
        constexpr float     sample_rate    = 1'000.f;

        Graph graph;

        // all times are in nanoseconds
        constexpr std::uint64_t ms       = 1'000'000; // ms -> ns conversion factor (wish we had a proper C++ units-lib integration)
        auto&                   clockSrc = graph.emplaceBlock<gr::basic::ClockSource<std::uint8_t>>({
            {"sample_rate", sample_rate},
            {"n_samples_max", kN_SAMPLES_MAX},
            {"name", "ClockSource"},                                                                                                                     //
            {"tag_times", std::vector<std::uint64_t>{10 * ms, 90 * ms, 100 * ms, 300 * ms, 350 * ms, 400 * ms, 550 * ms, 650 * ms, 800 * ms, 850 * ms}}, //
            {"tag_values", std::vector<std::string>{"CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1",                                                            //
                                                 "CMD_DIAG_TRIGGER1",                                                                                                      //
                                                 "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2",                                                                                 //
                                                 "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=3",                                                                                 //
                                                 "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=4",                                                                                 //
                                                 "CMD_DIAG_TRIGGER2",                                                                                                      //
                                                 "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=5",                                                                                 //
                                                 "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=6",                                                                                 //
                                                 "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=7",                                                                                 //
                                                 "CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=8"}},
            {"repeat_period", 1000 * ms},
            {"do_zero_order_hold", true},
        });

        auto& funcGen = graph.emplaceBlock<FunctionGenerator<float>>({{"sample_rate", sample_rate}, {"signal_trigger", "CMD_BP_START"}, {"name", "FunctionGenerator"}});

        using gr::tag::kTriggerName;
        using gr::tag::kContext;

        const auto now = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 5.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=1"}).empty());
        expect(funcGen.settings().set(createLinearRampPropertyMap("CMD_BP_START", 5.f, 30.f, .2f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=2"}).empty());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 30.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=3"}).empty());
        expect(funcGen.settings().set(createParabolicRampPropertyMap("CMD_BP_START", 30.f, 20.f, .1f, 0.02f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=4"}).empty());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 20.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=5"}).empty());
        expect(funcGen.settings().set(createCubicSplinePropertyMap("CMD_BP_START", 20.f, 10.f, .1f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=6"}).empty());
        expect(funcGen.settings().set(createConstPropertyMap("CMD_BP_START", 10.f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=7"}).empty());
        expect(funcGen.settings().set(createImpulseResponsePropertyMap("CMD_BP_START", 10.f, 20.f, .02f, .06f), SettingsCtx{now, "FAIR.SELECTOR.C=1:S=1:P=8"}).empty());

        expect(eq(funcGen.settings().getNStoredParameters(), 9UZ));

        auto& sink   = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "SampleGeneratorSink"}});
        auto& uiSink = graph.emplaceBlock<testing::ImChartMonitor<float>>({{"name", "ImChartSinkFull"}});
        expect(graph.connect<"out", "clk">(clockSrc, funcGen).has_value()) << "connect clockSrc->funcGen";
        expect(graph.connect<"out", "in">(funcGen, sink).has_value()) << "connect funcGen->sink";
        expect(graph.connect<"out", "in">(funcGen, uiSink).has_value()) << "connect funcGen->uiSink";

        const property_map blockSettings = {{"name", "StreamToDataSet"}, {"filter", filter}, {"n_pre", preSamples}, {"n_post", postSamples}, {"n_max", maxSamples}};
        //
        auto& streamFilter  = graph.emplaceBlock<StreamFilter<float>>(blockSettings);
        auto& dataSetFilter = graph.emplaceBlock<StreamToDataSet<float>>(blockSettings);
        expect(graph.connect<"out", "in">(funcGen, streamFilter).has_value()) << "connect funcGen->streamFilter";
        expect(graph.connect<"out", "in">(funcGen, dataSetFilter).has_value()) << "connect funcGen->dataSetFilter";

        auto& uiFilteredStreamSink = graph.emplaceBlock<testing::ImChartMonitor<float>>({{"name", "ImChartFilteredStream"}});
        expect(graph.connect<"out", "in">(streamFilter, uiFilteredStreamSink).has_value()) << "connect funcGen->uiFilteredStreamSink";
        auto& uiDataSetSink = graph.emplaceBlock<testing::ImChartMonitor<DataSet<float>>>({{"name", "ImChartDataSet"}});
        expect(graph.connect<"out", "in">(dataSetFilter, uiDataSetSink).has_value()) << "connect funcGen->uiDataSetSink";

        std::thread uiLoop([&uiSink, &uiFilteredStreamSink, &uiDataSetSink]() {
            bool drawUI = true;
            while (drawUI) { // mocks UI update loop
                using enum gr::work::Status;
                drawUI = false;
                drawUI |= uiSink.draw({{"reset_view", true}}) != DONE;
                drawUI |= uiFilteredStreamSink.draw() != DONE;
                drawUI |= uiDataSetSink.draw() != DONE;

                std::this_thread::sleep_for(std::chrono::milliseconds(40));
            }
            std::this_thread::sleep_for(std::chrono::seconds(1)); // wait for another second before closing down
        });

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(graph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value()) << std::format("runAndWait - filter {}", filter);

        expect(eq(clockSrc.sample_rate, sample_rate));
        expect(eq(funcGen.sample_rate, sample_rate));
        expect(eq(sink.sample_rate, sample_rate));
        expect(eq(uiSink.sample_rate, sample_rate));
        expect(eq(streamFilter.sample_rate, sample_rate));
        expect(eq(dataSetFilter.sample_rate, sample_rate));
        expect(eq(uiFilteredStreamSink.sample_rate, sample_rate));
        expect(eq(uiDataSetSink.sample_rate, sample_rate));

        uiLoop.join();
    };

    tag("visual") / "default example"_test             = [&runUIExample] { runUIExample(5, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=4]", 0, 0); };
    tag("visual") / "default ^matcher"_test            = [&runUIExample] { runUIExample(5, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=3]", 0, 0); };
    tag("visual") / "default ^matcher + pre/post"_test = [&runUIExample] { runUIExample(5, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=3]", 30, 30); };
    tag("visual") / "single trigger"_test              = [&runUIExample] { runUIExample(10, "CMD_DIAG_TRIGGER1", 30, 30); };
};

inline std::uint64_t gTriggerTimeCounter = 0UZ;
inline std::uint64_t nextTriggerTime() { return gTriggerTimeCounter++; }
inline void          resetTriggerTime(std::uint64_t v = 0UZ) { gTriggerTimeCounter = v; }

gr::testing::OwningTag genTrigger(std::size_t index, std::string triggerName, std::string triggerCtx, std::uint64_t triggerTime) {
    return {index, {gr::tag::kTriggerName(triggerName), gr::tag::kTriggerTime(triggerTime), gr::tag::kTriggerOffset(0.f), //
                       gr::tag::kContext(triggerCtx),                                                                     //
                       gr::tag::kTriggerMetaInfo(gr::property_map{})}};
};

gr::testing::OwningTag genTrigger(std::size_t index, std::string triggerName, std::string triggerCtx = {}) { return genTrigger(index, std::move(triggerName), std::move(triggerCtx), nextTriggerTime()); }

gr::testing::OwningTag genStart(std::size_t index, std::uint64_t triggerTime = std::numeric_limits<std::uint64_t>::max()) { return genTrigger(index, "CMD_BP_START", "FAIR.SELECTOR.C=1:S=1:P=1", triggerTime == std::numeric_limits<std::uint64_t>::max() ? nextTriggerTime() : triggerTime); }

gr::testing::OwningTag genStop(std::size_t index, std::uint64_t triggerTime = std::numeric_limits<std::uint64_t>::max()) { return genTrigger(index, "CMD_BP_START", "FAIR.SELECTOR.C=1:S=1:P=2", triggerTime == std::numeric_limits<std::uint64_t>::max() ? nextTriggerTime() : triggerTime); }

gr::testing::OwningTag genSingle(std::size_t index, std::uint64_t triggerTime = std::numeric_limits<std::uint64_t>::max()) { return genTrigger(index, "CMD_DIAG_TRIGGER1", "", triggerTime == std::numeric_limits<std::uint64_t>::max() ? nextTriggerTime() : triggerTime); }

gr::testing::OwningTag genNoTrigger(std::size_t index, std::uint64_t triggerTime = std::numeric_limits<std::uint64_t>::max()) { return genTrigger(index, "NO_TRIGGER", "", triggerTime == std::numeric_limits<std::uint64_t>::max() ? nextTriggerTime() : triggerTime); }

gr::testing::OwningTag sampleRateTag(std::size_t index) { return {index, gr::tag::kSampleRate(1000.f)}; }

gr::testing::OwningTag mergedAutoForwardTag(std::size_t index, std::initializer_list<gr::testing::OwningTag> tags) {
    gr::property_map merged;
    for (const auto& tag : tags) {
        for (const auto& [key, value] : tag.map) {
            merged.insert_or_assign(key, value);
        }
    }
    return {index, std::move(merged)};
}

void printTagList(std::string_view label, const std::vector<gr::testing::OwningTag>& tags) {
    std::println("{} tags ({}):", label, tags.size());
    for (const auto& tag : tags) {
        gr::testing::print_tag(tag, "  ");
    }
}

void runTestStream(gr::Size_t nSamples, std::string filter, gr::Size_t preSamples, gr::Size_t postSamples, const std::vector<float>& expectedValues, const std::vector<gr::testing::OwningTag>& expectedTags, std::source_location srcLocation = std::source_location::current()) {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::basic;
    using namespace gr::testing;

    const auto locationStr = std::format("{}:{} ", srcLocation.file_name(), srcLocation.line());

    constexpr float sampleRate = 1'000.f;
    Graph           graph;

    auto& tagSrc = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", sampleRate}, //
        {"n_samples_max", nSamples}, {"name", "TagSource"}, {"verbose_console", false}, {"repeat_tags", false}, {"mark_tag", false}});

    resetTriggerTime();
    tagSrc._tags = {genNoTrigger(2), genSingle(4), genStart(5), genSingle(8), genStop(10), genSingle(12), genStart(15), genStop(20), genSingle(22)};

    const property_map blockSettings        = {{"filter", filter}, {"n_pre", preSamples}, {"n_post", postSamples}};
    auto&              filterStreamToStream = graph.emplaceBlock<StreamFilter<float>>(blockSettings);
    auto&              streamSink           = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"name", "streamSink"}, {"log_tags", true}, {"log_samples", true}, {"verbose_console", false}});
    expect(graph.connect<"out", "in">(tagSrc, filterStreamToStream).has_value()) << locationStr;
    expect(graph.connect<"out", "in">(filterStreamToStream, streamSink).has_value()) << locationStr;

    gr::scheduler::Simple sched;
    if (auto ret = sched.exchange(std::move(graph)); !ret) {
        expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
    }
    std::println("start -> Stream-to-Stream with filter: {} n_pre:{} n_post:{}", filter, preSamples, postSamples);
    expect(sched.runAndWait().has_value()) << std::format("runAndWait - filter {}", filter) << locationStr;
    std::println("done -> Stream-to-Stream with filter: {} n_pre:{} n_post:{}", filter, preSamples, postSamples);

    expect(eq(tagSrc.sample_rate, sampleRate)) << locationStr;
    expect(eq(filterStreamToStream.sample_rate, sampleRate)) << locationStr;
    expect(eq(streamSink.sample_rate, sampleRate)) << locationStr;

    expect(eq(streamSink._samples.size(), expectedValues.size())) << locationStr;
    expect(std::ranges::equal(streamSink._samples, expectedValues)) << locationStr;
    const bool tagsMatch = equal_tag_lists(streamSink._tags, expectedTags);
    if (!tagsMatch) {
        printTagList("actual", streamSink._tags);
        printTagList("expected", expectedTags);
    }
    expect(tagsMatch) << locationStr;
};

const boost::ut::suite<"StreamToStream test"> streamToStreamTest = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::basic;
    using namespace gr::testing;

    // We always test scenarios where no overlaps occur. If accumulation is currently active in the block, no new "Start" should happen.
    // Any new Start events are ignored, and this behavior is considered undefined for stream-to-stream mode

    "start->stop matcher (excluding)"_test = [] {
        const std::vector<float> expectedValues = {5, 6, 7, 8, 9, 15, 16, 17, 18, 19};
        resetTriggerTime();
        const std::vector<gr::testing::OwningTag> expectedTags = {
            mergedAutoForwardTag(0, {sampleRateTag(0), genNoTrigger(0), genSingle(0)}),
            genStart(0),
            genSingle(3),
            mergedAutoForwardTag(5, {genStop(5), genSingle(5)}),
            genStart(5),
        };
        runTestStream(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues, expectedTags);
    };

    "start->stop matcher (excluding +pre/post)"_test = [] {
        const std::vector<float> expectedValues = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21};
        resetTriggerTime();
        const std::vector<gr::testing::OwningTag> expectedTags = {
            mergedAutoForwardTag(0, {sampleRateTag(0), genNoTrigger(0)}),
            genSingle(1),
            genStart(2),
            genSingle(5),
            genStop(7),
            genSingle(9),
            genStart(11),
            genStop(16),
        };
        runTestStream(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]", 2, 2, expectedValues, expectedTags);
    };

    "start->^stop matcher (including)"_test = [] {
        const std::vector<float> expectedValues = {5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21};
        resetTriggerTime();
        const std::vector<gr::testing::OwningTag> expectedTags = {
            mergedAutoForwardTag(0, {sampleRateTag(0), genNoTrigger(0), genSingle(0)}),
            genStart(0),
            genSingle(3),
            genStop(5),
            genSingle(7),
            genStart(7),
            genStop(12),
        };
        runTestStream(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues, expectedTags);
    };

    "start->^stop matcher (including. +pre/post)"_test = [] {
        const std::vector<float> expectedValues = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
        resetTriggerTime();
        const std::vector<gr::testing::OwningTag> expectedTags = {
            mergedAutoForwardTag(0, {sampleRateTag(0), genNoTrigger(0)}),
            genSingle(1),
            genStart(2),
            genSingle(5),
            genStop(7),
            genSingle(9),
            genStart(13),
            genStop(18),
            genSingle(20),
        };
        runTestStream(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=2]", 2, 2, expectedValues, expectedTags);
    };

    "single trigger (+pre/post)"_test = [] {
        const std::vector<float> expectedValues = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 20, 21, 22, 23};
        resetTriggerTime();
        const std::vector<gr::testing::OwningTag> expectedTags = {
            mergedAutoForwardTag(0, {sampleRateTag(0)}),
            genNoTrigger(0),
            genSingle(2),
            genStart(3),
            genSingle(6),
            genStop(8),
            genSingle(10),
            mergedAutoForwardTag(12, {genStart(12)}),
            genStop(12),
            genSingle(14),
        };
        runTestStream(50U, "CMD_DIAG_TRIGGER1", 2, 2, expectedValues, expectedTags);
    };
};

void runTestDataSet(gr::Size_t nSamples, std::string filter, gr::Size_t preSamples, gr::Size_t postSamples, const std::vector<std::vector<float>>& expectedValues, const std::vector<std::vector<gr::testing::OwningTag>>& expectedTags, gr::Size_t maxSamples = 100000U, std::source_location srcLocation = std::source_location::current()) {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::basic;
    using namespace gr::testing;

    const auto locationStr = std::format("{}:{} ", srcLocation.file_name(), srcLocation.line());

    constexpr float sampleRate = 1'000.f;
    Graph           graph;

    auto& tagSrc = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", sampleRate}, //
        {"n_samples_max", nSamples}, {"name", "TagSource"}, {"verbose_console", false}, {"repeat_tags", false}, {"mark_tag", false}});

    resetTriggerTime();
    tagSrc._tags = {genNoTrigger(2), genSingle(4), genNoTrigger(5), genStart(5), genSingle(8), genStop(10), genSingle(12), genStart(15), genStart(20), genStop(25), genSingle(27), genStop(30), genSingle(32)};

    const property_map blockSettings         = {{"filter", filter}, {"n_pre", preSamples}, {"n_post", postSamples}, {"n_max", maxSamples}};
    auto&              filterStreamToDataSet = graph.emplaceBlock<StreamToDataSet<float>>(blockSettings);
    auto&              dataSetSink           = graph.emplaceBlock<TagSink<DataSet<float>, ProcessFunction::USE_PROCESS_BULK>>({{"name", "dataSetSink"}, {"log_tags", true}, {"log_samples", true}, {"verbose_console", false}});
    expect(graph.connect<"out", "in">(tagSrc, filterStreamToDataSet).has_value()) << locationStr;
    expect(graph.connect<"out", "in">(filterStreamToDataSet, dataSetSink).has_value()) << locationStr;

    gr::scheduler::Simple sched;
    if (auto ret = sched.exchange(std::move(graph)); !ret) {
        expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
    }
    std::println("start -> Stream-to-DataSet with filter: {} n_pre:{} n_post:{}", filter, preSamples, postSamples);
    expect(sched.runAndWait().has_value()) << std::format("runAndWait - filter {}", filter) << locationStr;
    std::println("done -> Stream-to-DataSet with filter: {} n_pre:{} n_post:{}", filter, preSamples, postSamples);

    expect(eq(tagSrc.sample_rate, sampleRate)) << locationStr;
    expect(eq(filterStreamToDataSet.sample_rate, sampleRate)) << locationStr;
    expect(eq(dataSetSink.sample_rate, sampleRate)) << locationStr;

    expect(eq(dataSetSink._samples.size(), expectedValues.size())) << locationStr;
    for (std::size_t i = 0UZ; i < dataSetSink._samples.size(); i++) {
        const DataSet<float>&          ds      = dataSetSink._samples.at(i);
        std::expected<void, gr::Error> dsCheck = dataset::checkConsistency(ds, "TestDataSet");
        expect(dsCheck.has_value()) << [&] { return std::format("unexpected: {}", dsCheck.error()); } << fatal << locationStr;
        expect(std::ranges::equal(ds.signal_values, expectedValues[i])) << locationStr;

        expect(fatal(eq(ds.timing_events.size(), 1UZ))) << locationStr;
        const auto& timingEvt0 = ds.timing_events[0];
        expect(eq(timingEvt0.size(), expectedTags[i].size())) << locationStr;
        auto                                view = timingEvt0 | std::views::transform([](const auto& p) { return gr::testing::OwningTag(static_cast<std::size_t>(p.first), p.second); });
        std::vector<gr::testing::OwningTag> tags(std::ranges::begin(view), std::ranges::end(view));
        expect(equal_tag_lists(tags, expectedTags[i], std::vector<std::string>{gr::tag::kTriggerTime.key()})) << locationStr;
    }

    expect(le(dataSetSink._tags.size(), dataSetSink._samples.size())) << locationStr;
    expect(!dataSetSink._tags.empty()) << locationStr;
    for (const auto& tag : dataSetSink._tags) {
        expect(le(tag.index, dataSetSink._samples.size() - 1UZ)) << locationStr;
    }
    if (!dataSetSink._tags.empty()) {
        const bool hasSampleRate = dataSetSink._tags.front().map.contains(gr::tag::kSampleRate);
        expect(hasSampleRate) << locationStr;
        if (hasSampleRate) {
            expect(eq(dataSetSink._tags.front().map.value_or<float>(gr::tag::kSampleRate, 0.f), sampleRate)) << locationStr;
        }
    }
}

const boost::ut::suite<"StreamToDataSet test"> streamToDataSetTest = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::basic;
    using namespace gr::testing;

    const std::vector<std::vector<float>>                  expectedValues1 = { //
        {5, 6, 7, 8, 9},                                      //
        {15, 16, 17, 18, 19, 20, 21, 22, 23, 24},             //
        {20, 21, 22, 23, 24, 25, 26, 27, 28, 29}};
    const std::vector<std::vector<gr::testing::OwningTag>> expectedTags1   = { //
        {genNoTrigger(0), genStart(0), genSingle(3)},                        //
        {genStart(0), genStart(5)},                                          //
        {genStart(0), genStop(5), genSingle(7)}};

    "start->stop (excluding)"_test         = [&expectedValues1, &expectedTags1] { runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues1, expectedTags1); };
    "start->stop (excluding) n_max=0"_test = [&expectedValues1, &expectedTags1] { runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues1, expectedTags1, 0UZ); };

    "start->stop (excluding +pre/post)"_test = [] {
        const std::vector<std::vector<float>>                  expectedValues = {                                            //
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},                                     //
            {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}, //
            {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = {                                                                                                             //
            {gr::testing::OwningTag{0, gr::tag::kSampleRate(1000.f)}, genNoTrigger(2), genSingle(4), genNoTrigger(5), genStart(5), genSingle(8), genStop(10), genSingle(12), genStart(15)}, //
            {genSingle(0), genStop(2), genSingle(4), genStart(7), genStart(12), genStop(17), genSingle(19), genStop(22)},                                                                   //
            {genStart(2), genStart(7), genStop(12), genSingle(14), genStop(17), genSingle(19)}};
        runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]", 7, 7, expectedValues, expectedTags);
    };

    const std::vector<std::vector<float>>                  expectedValues2 = { //
        {5, 6, 7, 8, 9, 10, 11},                              //
        {15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26},     //
        {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}};
    const std::vector<std::vector<gr::testing::OwningTag>> expectedTags2   = { //
        {genNoTrigger(0), genStart(0), genSingle(3), genStop(5)},            //
        {genStart(0), genStart(5), genStop(10)},                             //
        {genStart(0), genStop(5), genSingle(7), genStop(10)}};

    "start->^stop (including)"_test         = [&expectedValues2, &expectedTags2] { runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues2, expectedTags2); };
    "start->^stop (including) n_max=0"_test = [&expectedValues2, &expectedTags2] { runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues2, expectedTags2, 0UZ); };

    "a tag that triggers nothing on a trigger tag's sample, before, after or merged into it, changes no range"_test = [] {
        using namespace gr;
        using namespace gr::basic;
        using namespace gr::testing;
        struct Row {
            std::string_view filter;
            std::size_t      firstSample;
            std::size_t      endSample;
        };
        constexpr std::array kRows{Row{"[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=5]", 20UZ, 60UZ}, //
            Row{"[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=5]", 20UZ, 50UZ}};
        for (const Row& row : kRows) {
            for (const std::string_view placement : {"nowhere", "before", "after", "merged"}) {
                Graph graph;
                auto& source = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", 1000.f}, {"n_samples_max", gr::Size_t{80U}}, {"repeat_tags", false}, {"mark_tag", false}});
                for (std::size_t p = 2UZ; p <= 6UZ; ++p) {
                    const std::size_t at      = 10UZ * p;
                    OwningTag         trigger = genTrigger(at, "CMD_BP_START", std::format("FAIR.SELECTOR.C=1:S=1:P={}", p));
                    if (placement == "merged") {
                        trigger.map.insert_or_assign(gr::tag::kSampleRate.key(), 1000.f);
                    }
                    if (placement == "before") {
                        source._tags.push_back(sampleRateTag(at));
                    }
                    source._tags.push_back(trigger);
                    if (placement == "after") {
                        source._tags.push_back(sampleRateTag(at));
                    }
                }
                auto& toDataSet = graph.emplaceBlock<StreamToDataSet<float>>({{"filter", std::string(row.filter)}});
                auto& sink      = graph.emplaceBlock<TagSink<DataSet<float>, ProcessFunction::USE_PROCESS_BULK>>();
                expect(fatal(graph.connect<"out", "in">(source, toDataSet).has_value()));
                expect(fatal(graph.connect<"out", "in">(toDataSet, sink).has_value()));
                gr::scheduler::Simple sched;
                expect(fatal(sched.exchange(std::move(graph)).has_value()));
                expect(sched.runAndWait().has_value());

                const std::string scenario = std::format("{}, the rate tag {} the trigger tag", row.filter, placement);
                const auto        expected = std::views::iota(row.firstSample, row.endSample) | std::views::transform([](std::size_t i) { return static_cast<float>(i); }) | std::ranges::to<std::vector>();
                expect(eq(sink._samples.size(), 1UZ)) << scenario;
                if (sink._samples.size() == 1UZ) {
                    expect(std::ranges::equal(sink._samples[0].signal_values, expected)) << std::format("{}: {}", scenario, sink._samples[0].signal_values);
                }
            }
        }
    };

    "start->^stop (including. +pre/post)"_test = [] {
        const std::vector<std::vector<float>>                  expectedValues = {                                                    //
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18},                                     //
            {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33}, //
            {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = {                                                                                                             //
            {gr::testing::OwningTag{0, gr::tag::kSampleRate(1000.f)}, genNoTrigger(2), genSingle(4), genNoTrigger(5), genStart(5), genSingle(8), genStop(10), genSingle(12), genStart(15)}, //
            {genSingle(0), genStop(2), genSingle(4), genStart(7), genStart(12), genStop(17), genSingle(19), genStop(22), genSingle(24)},                                                    //
            {genStart(2), genStart(7), genStop(12), genSingle(14), genStop(17), genSingle(19)}};
        runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=2]", 7, 7, expectedValues, expectedTags);
    };

    "single trigger (+pre/post)"_test = [] {
        const std::vector<std::vector<float>>                  expectedValues = {      //
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},                       //
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14},          //
            {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18},      //
            {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33}, //
            {25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = {                                                                                //
            {gr::testing::OwningTag{0, gr::tag::kSampleRate(1000.f)}, genNoTrigger(2), genSingle(4), genNoTrigger(5), genStart(5), genSingle(8), genStop(10)}, //
            {genNoTrigger(1), genSingle(3), genNoTrigger(4), genStart(4), genSingle(7), genStop(9), genSingle(11)},                                            //
            {genNoTrigger(0), genStart(0), genSingle(3), genStop(5), genSingle(7), genStart(10)},                                                              //
            {genStart(0), genStop(5), genSingle(7), genStop(10), genSingle(12)},                                                                               //
            {genStop(0), genSingle(2), genStop(5), genSingle(7)}};
        runTestDataSet(50U, "CMD_DIAG_TRIGGER1", 7, 7, expectedValues, expectedTags);
    };

    "start->stop (excluding, n_max)"_test = [] {
        const gr::Size_t                                       nMaxSamples    = 6;
        const std::vector<std::vector<float>>                  expectedValues = { //
            {5, 6, 7, 8, 9},                                     //
            {15, 16, 17, 18, 19, 20},                            //
            {20, 21, 22, 23, 24, 25}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = { //
            {genNoTrigger(0), genStart(0), genSingle(3)},                       //
            {genStart(0), genStart(5)},                                         //
            {genStart(0), genStop(5)}};
        runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues, expectedTags, nMaxSamples);
    };

    "start->stop (excluding +pre/post, n_max)"_test = [] {
        const gr::Size_t                                       nMaxSamples    = 14;
        const std::vector<std::vector<float>>                  expectedValues = {    //
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13},         //
            {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}, //
            {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = {                                                                                               //
            {gr::testing::OwningTag{0, gr::tag::kSampleRate(1000.f)}, genNoTrigger(2), genSingle(4), genNoTrigger(5), genStart(5), genSingle(8), genStop(10), genSingle(12)}, //
            {genSingle(0), genStop(2), genSingle(4), genStart(7), genStart(12)},                                                                                              //
            {genStart(2), genStart(7), genStop(12)}};
        runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]", 7, 7, expectedValues, expectedTags, nMaxSamples);
    };

    "start->^stop (including, n_max)"_test = [] {
        const gr::Size_t                                       nMaxSamples    = 6;
        const std::vector<std::vector<float>>                  expectedValues = { //
            {5, 6, 7, 8, 9, 10},                                 //
            {15, 16, 17, 18, 19, 20},                            //
            {20, 21, 22, 23, 24, 25}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = { //
            {genNoTrigger(0), genStart(0), genSingle(3), genStop(5)},           //
            {genStart(0), genStart(5)},                                         //
            {genStart(0), genStop(5)}};
        runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=2]", 0, 0, expectedValues, expectedTags, nMaxSamples);
    };

    "start->^stop (including. +pre/post, n_max)"_test = [] {
        const gr::Size_t                                       nMaxSamples    = 14;
        const std::vector<std::vector<float>>                  expectedValues = {    //
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13},         //
            {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}, //
            {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = {                                                                                               //
            {gr::testing::OwningTag{0, gr::tag::kSampleRate(1000.f)}, genNoTrigger(2), genSingle(4), genNoTrigger(5), genStart(5), genSingle(8), genStop(10), genSingle(12)}, //
            {genSingle(0), genStop(2), genSingle(4), genStart(7), genStart(12)},                                                                                              //
            {genStart(2), genStart(7), genStop(12)}};
        runTestDataSet(50U, "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/^FAIR.SELECTOR.C=1:S=1:P=2]", 7, 7, expectedValues, expectedTags, nMaxSamples);
    };

    "single trigger (+pre/post, n_max)"_test = [] {
        const gr::Size_t                                       nMaxSamples    = 14;
        const std::vector<std::vector<float>>                  expectedValues = {      //
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10},                       //
            {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14},          //
            {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18},      //
            {20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33}, //
            {25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38}};
        const std::vector<std::vector<gr::testing::OwningTag>> expectedTags   = {                                                                                //
            {gr::testing::OwningTag{0, gr::tag::kSampleRate(1000.f)}, genNoTrigger(2), genSingle(4), genNoTrigger(5), genStart(5), genSingle(8), genStop(10)}, //
            {genNoTrigger(1), genSingle(3), genNoTrigger(4), genStart(4), genSingle(7), genStop(9), genSingle(11)},                                            //
            {genNoTrigger(0), genStart(0), genSingle(3), genStop(5), genSingle(7), genStart(10)},                                                              //
            {genStart(0), genStop(5), genSingle(7), genStop(10), genSingle(12)},                                                                               //
            {genStop(0), genSingle(2), genStop(5), genSingle(7)}};
        runTestDataSet(50U, "CMD_DIAG_TRIGGER1", 7, 7, expectedValues, expectedTags, nMaxSamples);
    };
};

const boost::ut::suite<"StreamToDataSet dating"> streamToDataSetDating = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::basic;
    using namespace gr::testing;

    constexpr std::uint64_t kAnchorNs   = 1'800'000'000'000'000'000U;
    const auto              rangeStamps = [](std::vector<OwningTag> tags) {
        Graph graph;
        auto& tagSrc      = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", 1'000.f}, {"n_samples_max", gr::Size_t{40U}}, {"mark_tag", false}});
        tagSrc._tags      = std::move(tags);
        auto& toDataSet   = graph.emplaceBlock<StreamToDataSet<float>>({{"filter", "[CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=1, CMD_BP_START/FAIR.SELECTOR.C=1:S=1:P=2]"}});
        auto& dataSetSink = graph.emplaceBlock<TagSink<DataSet<float>, ProcessFunction::USE_PROCESS_BULK>>({{"log_samples", true}});
        expect(graph.connect<"out", "in">(tagSrc, toDataSet).has_value());
        expect(graph.connect<"out", "in">(toDataSet, dataSetSink).has_value());
        scheduler::Simple sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());
        std::vector<std::int64_t> stamps;
        std::ranges::transform(dataSetSink._samples, std::back_inserter(stamps), [](const DataSet<float>& range) { return range.timestamp; });
        return stamps;
    };
    const auto undatedTrigger = [](std::size_t index, std::string_view context) { return OwningTag{index, {tag::kTriggerName(std::string("CMD_BP_START")), tag::kContext(std::string(context))}}; };

    "a range is dated at its trigger sample, from an earlier anchor where the start carries no time of its own"_test = [&] {
        const std::vector<std::int64_t> stamps = rangeStamps({genNoTrigger(0, kAnchorNs), undatedTrigger(10, "FAIR.SELECTOR.C=1:S=1:P=1"), undatedTrigger(20, "FAIR.SELECTOR.C=1:S=1:P=2")});
        expect(eq(stamps.size(), 1UZ)) << fatal;
        expect(eq(stamps[0], static_cast<std::int64_t>(kAnchorNs + 10'000'000U))) << "ten samples at 1 kHz after the anchor";
    };

    "an undated stream's range is dated by the wall clock when it opens"_test = [&] {
        const auto                      before = static_cast<std::int64_t>(settings::convertTimePointToUint64Ns(std::chrono::system_clock::now()));
        const std::vector<std::int64_t> stamps = rangeStamps({undatedTrigger(10, "FAIR.SELECTOR.C=1:S=1:P=1"), undatedTrigger(20, "FAIR.SELECTOR.C=1:S=1:P=2")});
        const auto                      after  = static_cast<std::int64_t>(settings::convertTimePointToUint64Ns(std::chrono::system_clock::now()));
        expect(eq(stamps.size(), 1UZ)) << fatal;
        expect(stamps[0] >= before && stamps[0] <= after);
    };

    "each occurrence of a context is a DataSet of its own, holding the context and ctx_time of the trigger that opened it"_test = [] {
        constexpr std::string_view kA         = "FAIR.SELECTOR.C=1:S=1:P=1";
        constexpr std::string_view kB         = "FAIR.SELECTOR.C=1:S=1:P=2";
        const auto                 occurrence = [](std::size_t index, std::string_view context, std::uint64_t ctxTimeNs) { return OwningTag{index, {tag::kTriggerName(std::string("CMD_BP_START")), tag::kContext(std::string(context)), tag::kContextTime(ctxTimeNs)}}; };
        Graph                      graph;
        auto&                      tagSrc = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", 1'000.f}, {"n_samples_max", gr::Size_t{40U}}, {"mark_tag", false}});
        tagSrc._tags                      = {occurrence(5, kA, 1000U), occurrence(15, kB, 2000U), occurrence(25, kA, 3000U)};
        auto& toDataSet                   = graph.emplaceBlock<StreamToDataSet<float>>({{"filter", std::format("CMD_BP_START/{}", kA)}, {"n_post", gr::Size_t{5U}}});
        auto& dataSetSink                 = graph.emplaceBlock<TagSink<DataSet<float>, ProcessFunction::USE_PROCESS_BULK>>({{"log_samples", true}});
        expect(graph.connect<"out", "in">(tagSrc, toDataSet).has_value());
        expect(graph.connect<"out", "in">(toDataSet, dataSetSink).has_value());
        scheduler::Simple sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(fatal(eq(dataSetSink._samples.size(), 2UZ))) << "A at 5 and A at 25, not B";
        std::vector<std::uint64_t> ctxTimes;
        for (const DataSet<float>& range : dataSetSink._samples) {
            const property_map& meta = range.meta_information[0];
            expect(eq(meta.value_or<std::string_view>(tag::kContext.key(), std::string_view{}), kA));
            ctxTimes.push_back(meta.value_or<std::uint64_t>(tag::kContextTime.key(), 0U));
        }
        expect(ctxTimes == std::vector<std::uint64_t>{1000U, 3000U}) << "two occurrences of one context, told apart by ctx_time";
    };

    "a ctx_reset becomes the ctx_reset flag of the next DataSet, opened without samples from before it; an expiry goes on whole"_test = [] {
        const auto occurrence = [](std::size_t index, std::uint64_t ctxTimeNs) { return OwningTag{index, {tag::kTriggerName(std::string("CMD_BP_START")), tag::kContext(std::string("A")), tag::kContextTime(ctxTimeNs)}}; };
        OwningTag  resetting  = occurrence(15, 2000U);
        resetting.map.insert_or_assign(tag::kContextReset.key(), true);
        Graph graph;
        auto& tagSrc      = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", 1'000.f}, {"n_samples_max", gr::Size_t{30U}}, {"mark_tag", false}});
        tagSrc._tags      = {occurrence(5, 1000U), OwningTag{10, {tag::kContext(std::string("B")), tag::kContextExpire(std::uint64_t{1500U})}}, resetting};
        auto& toDataSet   = graph.emplaceBlock<StreamToDataSet<float>>({{"filter", std::string("CMD_BP_START/A")}, {"n_pre", gr::Size_t{2U}}, {"n_post", gr::Size_t{5U}}});
        auto& dataSetSink = graph.emplaceBlock<TagSink<DataSet<float>, ProcessFunction::USE_PROCESS_BULK>>({{"log_samples", true}});
        expect(graph.connect<"out", "in">(tagSrc, toDataSet).has_value());
        expect(graph.connect<"out", "in">(toDataSet, dataSetSink).has_value());
        scheduler::Simple sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(fatal(eq(dataSetSink._samples.size(), 2UZ)));
        const auto flagged = [](const DataSet<float>& range, std::string_view flag) {
            const auto details = property_map_view{range.meta_information[0]}.get_if<property_map_view>(tag::kTriggerMetaInfo.key());
            const auto flags   = details ? details->get_if<property_map_view>(tag::kAcquisitionFlags.key()) : std::optional<property_map_view>{};
            return flags && flags->contains(flag);
        };
        const DataSet<float>& before = dataSetSink._samples[0];
        const DataSet<float>& after  = dataSetSink._samples[1];
        expect(!flagged(before, tag::kContextReset.shortKey()));
        expect(std::ranges::equal(before.signal_values, std::vector{3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f}));
        expect(flagged(after, tag::kContextReset.shortKey()));
        expect(flagged(after, "incomplete")) << "the reset emptied the history the pre-samples come from";
        expect(std::ranges::equal(after.signal_values, std::vector{15.f, 16.f, 17.f, 18.f, 19.f})) << std::format("no sample from before the reset: {}", after.signal_values);
        const auto carrying = [&dataSetSink](std::string_view key) { return std::ranges::count_if(dataSetSink._tags, [key](const OwningTag& published) { return published.map.contains(key); }); };
        expect(eq(carrying(tag::kContextReset.key()), 0)) << "the flag carries it, not a tag";
        const auto expiry = std::ranges::find_if(dataSetSink._tags, [](const OwningTag& published) { return published.map.contains(tag::kContextExpire.key()); });
        expect(expiry != dataSetSink._tags.end() && expiry->map.value_or<std::string_view>(tag::kContext.key(), {}) == "B") << "the expiry goes on with its own target, not merged into A's tag";
    };

    "a tag that starts D and expires the others goes out after the older tags it follows, without its ctx_reset"_test = [](bool resets) {
        OwningTag older{5, {tag::kTriggerName(std::string("CMD_BP_START")), tag::kContext(std::string("A")), tag::kContextTime(std::uint64_t{1000U})}};
        OwningTag combined{15, {tag::kTriggerName(std::string("CMD_BP_START")), tag::kContext(std::string("D")), tag::kContextTime(std::uint64_t{2000U}), tag::kContextExpire(std::uint64_t{1500U})}};
        if (resets) {
            combined.map.insert_or_assign(tag::kContextReset.key(), true);
        }
        Graph graph;
        auto& tagSrc      = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"sample_rate", 1'000.f}, {"n_samples_max", gr::Size_t{30U}}, {"mark_tag", false}});
        tagSrc._tags      = {older, combined};
        auto& toDataSet   = graph.emplaceBlock<StreamToDataSet<float>>({{"filter", std::string("CMD_BP_START/D")}, {"n_pre", gr::Size_t{0U}}, {"n_post", gr::Size_t{5U}}});
        auto& dataSetSink = graph.emplaceBlock<TagSink<DataSet<float>, ProcessFunction::USE_PROCESS_BULK>>({{"log_samples", true}});
        expect(graph.connect<"out", "in">(tagSrc, toDataSet).has_value());
        expect(graph.connect<"out", "in">(toDataSet, dataSetSink).has_value());
        scheduler::Simple sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(fatal(eq(dataSetSink._samples.size(), 1UZ)));
        const auto contextOf = [](const OwningTag& published) { return published.map.value_or<std::string_view>(tag::kContext.key(), {}); };
        const auto expiry    = std::ranges::find_if(dataSetSink._tags, [](const OwningTag& published) { return published.map.contains(tag::kContextExpire.key()); });
        expect(fatal(expiry != dataSetSink._tags.end()));
        expect(eq(contextOf(*expiry), std::string_view{"D"}));
        expect(!expiry->map.contains(tag::kContextReset.key())) << "the DataSet's flag carries it";
        if (!resets) {
            expect(std::ranges::any_of(dataSetSink._tags.begin(), expiry, [&contextOf](const OwningTag& published) { return contextOf(published) == "A"; })) << "A's tag goes out first";
        }
        expect(std::ranges::none_of(std::next(expiry), dataSetSink._tags.end(), [&contextOf](const OwningTag& published) { return contextOf(published) == "A"; })) << "downstream ends in D";
    } | std::vector{false, true};
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
