#include <string>

#include <boost/ut.hpp>

#include <format>
#include <gnuradio-4.0/meta/formatter.hpp>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockMerging.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Buffer.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/Settings.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/testing/SettingsChangeRecorder.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/test/ApplySettings.hpp>

#include "message_utils.hpp"

using namespace std::string_literals;

namespace gr::setting_test {

using gr::testing::SettingsChangeRecorder;

template<typename T>
struct Source : public Block<Source<T>> {
    PortOut<T> out;

    // settings
    gr::Size_t n_samples_max = 1024;
    float      sample_rate   = 1000.0f;

    GR_MAKE_REFLECTABLE(Source, out, n_samples_max, sample_rate);

    gr::Size_t _nSamplesProduced = 0;

    void settingsChanged(const property_map& /*oldSettings*/, property_map& newSettings, property_map& fwdSettings) {
        // optional init function that is called after construction and whenever settings change
        newSettings.insert_or_assign("n_samples_max", n_samples_max);
        fwdSettings.insert_or_assign("n_samples_max", n_samples_max);
    }

    [[nodiscard]] constexpr T processOne() noexcept {
        _nSamplesProduced++;
        if (_nSamplesProduced >= n_samples_max) {
            this->requestStop();
        }
        return T{};
    }
};

// optional shortening
template<typename T, gr::meta::fixed_string description = "", typename... Arguments>
using A = Annotated<T, description, Arguments...>;

template<typename T, bool Average = false>
struct Decimate : public Block<Decimate<T, Average>, SupportedTypes<float, double>, Resampling<>> {
    using Description = Doc<R""(
@brief reduces sample rate by given fraction controlled by input_chunk_size
)"">;
    PortIn<T>  in{};
    PortOut<T> out{};

    // settings
    A<float, "sample rate", Visible> sample_rate = 1.f;

    GR_MAKE_REFLECTABLE(Decimate, in, out, sample_rate);

    constexpr work::Status processBulk(std::span<const T>& input, std::span<T>& output) noexcept {
        assert(this->output_chunk_size == gr::Size_t(1) && "block implements only basic decimation");
        assert(this->input_chunk_size != gr::Size_t(0) && "input_chunk_size must be non-zero");

        auto outputIt = output.begin();
        if constexpr (Average) {
            for (std::size_t start = 0; start < input.size(); start += this->input_chunk_size) {
                constexpr auto chunk_begin = input.begin() + start;
                constexpr auto chunk_end   = chunk_begin + std::min(this->input_chunk_size, std::distance(chunk_begin, input.end()));
                *outputIt++                = std::reduce(chunk_begin, chunk_end, T(0)) / static_cast<T>(this->input_chunk_size);
            }
        } else {
            for (std::size_t i = 0; i < input.size(); i += this->input_chunk_size) {
                *outputIt++ = input[i];
            }
        }

        return work::Status::OK;
    }
};

static_assert(BlockLike<Decimate<int>>);
static_assert(BlockLike<Decimate<float>>);
static_assert(BlockLike<Decimate<double>>);

template<typename T>
struct TrickleSource : public Block<TrickleSource<T>> {
    PortOut<T> out;
    gr::Size_t n_samples_max = 256;

    GR_MAKE_REFLECTABLE(TrickleSource, out, n_samples_max);

    gr::Size_t _nSamplesProduced = 0;

    [[nodiscard]] work::Status processBulk(OutputSpanLike auto& output) noexcept {
        if (_nSamplesProduced >= n_samples_max) {
            output.publish(0UZ);
            return work::Status::DONE;
        }
        output[0] = T{};
        output.publish(1UZ);
        ++_nSamplesProduced;
        return work::Status::OK;
    }
};

template<typename T>
struct Sink : public Block<Sink<T>> {
    PortIn<T> in;

    // settings
    gr::Size_t n_samples_max = 0;
    float      sample_rate   = 1.0f;

    GR_MAKE_REFLECTABLE(Sink, in, n_samples_max, sample_rate);

    gr::Size_t _nSamplesConsumed = 0;

    [[nodiscard]] constexpr auto processOne(T) noexcept { _nSamplesConsumed++; }
};
} // namespace gr::setting_test

const boost::ut::suite SettingsTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::setting_test;
    using namespace std::string_view_literals;
    using namespace gr::test;

    "basic node settings tag"_test = [] {
        Graph                testGraph;
        constexpr gr::Size_t n_samples = gr::util::round_up(1'000'000, 1024);
        // define basic Sink->SettingsChangeRecorder->Sink flow graph
        auto& src = testGraph.emplaceBlock<Source<float>>({{gr::tag::kSampleRate, 42.f}, {"n_samples_max", n_samples}});
        expect(eq(src.settings().defaultParameters().size(), 10UZ)); // 7 base + 2 derived
        expect(eq(src.settings().getNStoredParameters(), 1UZ));
        expect(eq(src.settings().getStored().value().size(), 10UZ));
        expect(eq(src.n_samples_max, n_samples)) << "check map constructor";
        expect(eq(src.sample_rate, 42.f)) << "check map constructor";
        expect(eq(src._nSamplesProduced, gr::Size_t(0))) << "default value";
        expect(eq(src.settings().getNAutoUpdateParameters(), 1UZ));
        expect(eq(src.settings().autoUpdateParameters().size(), 4UL));

        auto& block1 = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "SettingsChangeRecorder#1"}});
        auto& block2 = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "SettingsChangeRecorder#2"}});
        expect(eq(block1.settings().defaultParameters().size(), 18UZ));
        expect(eq(block1.settings().getNStoredParameters(), 1UZ));
        expect(eq(block1.settings().getStored().value().size(), 18UZ));
        expect(eq(block1.name, "SettingsChangeRecorder#1"s));
        expect(eq(block1.settings().getNAutoUpdateParameters(), 1UZ));
        expect(eq(block1.settings().autoUpdateParameters().size(), 13UL));

        auto& sink = testGraph.emplaceBlock<Sink<float>>();
        expect(eq(sink.settings().defaultParameters().size(), 10UZ)); // 8 base + 2 derived
        expect(eq(sink.settings().getNStoredParameters(), 1UZ));
        expect(eq(sink.settings().getStored().value().size(), 10UZ));
        expect(eq(sink.settings().getNAutoUpdateParameters(), 1UZ));
        expect(eq(sink.settings().autoUpdateParameters().size(), 6UL));

        block1.context = "Test Context";
        expect(eq(block1.settings().activeParameters().size(), 18UL));
        expect(block1.settings().get(gr::tag::kContext.key()).has_value());
        expect(block1.settings().get({gr::tag::kContext.key()}).has_value());
        expect(not block1.settings().get({"test"}).has_value());
        expect(not eq(block1.settings().get(gr::tag::kContext.key()).value().value_or(std::string{}), "Test Context"s));
        block1.settings().updateActiveParameters();
        expect(eq(block1.settings().get(gr::tag::kContext.key()).value().value_or(std::string{}), "Test Context"s));

        std::vector<std::string>   keys1{"key1", "key2", "key3"};
        std::span<std::string>     keys2{keys1};
        std::array<std::string, 3> keys3{"key1", "key2", "key3"};
        expect(block1.settings().get(keys1).empty());
        expect(block1.settings().get(keys2).empty());
        expect(block1.settings().get(keys3).empty());
        expect(eq(block1.settings().get().size(), 18UL));

        // set non-existent setting
        expect(eq(block1.settings().getNStoredParameters(), 1UZ));
        auto ret1 = block1.settings().set({{"unknown", "random value"}});
        expect(eq(ret1.size(), 1U)) << "setting one unknown parameter";
        expect(eq(static_cast<property_map>(block1.meta_information).value_or<std::string>("unknown", std::string{}), "random value"sv)) << "setting one unknown parameter";
        expect(eq(block1.settings().getNStoredParameters(), 1UZ));

        expect(not block1.settings().changed());
        auto ret2 = block1.settings().set(gr::tag::kContext("alt context"s));
        expect(ret2.empty()) << "setting one known parameter";
        expect(block1.settings().stagedParameters().empty());          // set(...) does not change stagedParameters
        expect(not block1.settings().changed()) << "settings changed"; // set(...) does not change changed()
        std::ignore = block1.settings().activateContext();
        expect(eq(block1.settings().stagedParameters().size(), 2UZ)); // context, "name"
        expect(block1.settings().changed()) << "settings changed";
        auto applyResult = block1.settings().applyStagedParameters();
        expect(eq(applyResult.forwardParameters.size(), 1u)) << "initial forward declarations"; // context
        block1.settings().updateActiveParameters();

        // src -> block1 -> block2 -> sink
        expect(testGraph.connect<"out", "in">(src, block1).has_value());
        expect(testGraph.connect<"out", "in">(block1, block2).has_value());
        expect(testGraph.connect<"out", "in">(block2, sink).has_value());

        expect(!std::ranges::contains(src.settings().autoUpdateParameters(), gr::tag::kSampleRate.shortKey())) << "manual setting disable auto-update";
        expect(eq(src.settings().getNStoredParameters(), 1UZ));
        expect(eq(src.settings().getNAutoUpdateParameters(), 1UZ));
        expect(src.settings().set(gr::tag::kSampleRate(49000.0f)).empty()) << "successful set accepts the full prefixed key";
        expect(eq(src.settings().getNStoredParameters(), 1UZ));     // old parameters are removed from stored
        expect(eq(src.settings().getNAutoUpdateParameters(), 1UZ)); // old parameters are removed from autoUpdate
        // staged params may contain re-staged forward params from init(); activateContext() adds more
        expect(src.settings().activateContext() != std::nullopt); // activateContext() fills staged parameters
        expect(ge(src.settings().stagedParameters().size(), 2UZ)) << "at least n_samples_max + sample_rate";

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        expect(eq(src.settings().getNStoredParameters(), 1UZ));
        expect(eq(src.settings().stagedParameters().size(), 0UZ)); // staged is cleared after applyStagedSettings is called
        expect(eq(src._nSamplesProduced, n_samples)) << "src did not produce enough output samples";
        expect(eq(static_cast<gr::Size_t>(block1._nSamplesConsumed), n_samples)) << "block1 did not consume enough input samples";
        expect(eq(static_cast<gr::Size_t>(block2._nSamplesConsumed), n_samples)) << "block2 did not consume enough input samples";
        expect(eq(sink._nSamplesConsumed, n_samples)) << "sink did not consume enough input samples";

        for (auto& fwd : src.settings().autoUpdateParameters()) {
            std::println("## src auto {}", fwd);
        }
        for (auto& fwd : block1.settings().autoUpdateParameters()) {
            std::println("## block1 auto {}", fwd);
        }
        for (auto& fwd : block2.settings().autoUpdateParameters()) {
            std::println("## block2 auto {}", fwd);
        }
        for (auto& fwd : sink.settings().autoUpdateParameters()) {
            std::println("## sink auto {}", fwd);
        }

        expect(eq(src.n_samples_max, n_samples)) << "receive tag announcing max samples";
        expect(eq(block1.n_samples_max, n_samples)) << "receive tag announcing max samples";
        expect(eq(block2.n_samples_max, n_samples)) << "receive tag announcing max samples";
        expect(eq(sink.n_samples_max, n_samples)) << "receive tag announcing max samples";

        expect(eq(src.sample_rate, 49000.0f)) << "src matching sample_rate";
        expect(eq(block1.sample_rate, 49000.0f)) << "block1 matching sample_rate";
        expect(eq(block2.sample_rate, 49000.0f)) << "block2 matching sample_rate";
        expect(eq(sink.sample_rate, 49000.0f)) << "sink matching src sample_rate";

        // check auto-update flags
        expect(!std::ranges::contains(src.settings().autoUpdateParameters(), gr::tag::kSampleRate.shortKey())) << "src should not retain auto-update flag (was manually set)";
        expect(std::ranges::contains(block1.settings().autoUpdateParameters(), gr::tag::kSampleRate.shortKey())) << "block1 retained auto-update flag";
        expect(std::ranges::contains(block1.settings().autoUpdateParameters(), "n_samples_max"sv)) << "block2 retained auto-update flag";
        expect(std::ranges::contains(block2.settings().autoUpdateParameters(), gr::tag::kSampleRate.shortKey())) << "block2 retained auto-update flag";
        expect(std::ranges::contains(block2.settings().autoUpdateParameters(), "n_samples_max"sv)) << "block2 retained auto-update flag";
        expect(std::ranges::contains(sink.settings().autoUpdateParameters(), gr::tag::kSampleRate.shortKey())) << "sink retained auto-update flag";
        expect(std::ranges::contains(sink.settings().autoUpdateParameters(), "n_samples_max"sv)) << "sink retained auto-update flag";
    };

    "autoUpdateParameters is a snapshot by value, listing the names of the settings that follow tags in sorted order"_test = [] {
        auto block = SettingsChangeRecorder<float>({{"scaling_factor", 2.f}});
        block.init(block.progress);
        const auto before = block.settings().autoUpdateParameters();
        expect(eq(before.size(), 13UL));
        expect(!std::ranges::contains(before, "scaling_factor"sv));
        expect(std::ranges::contains(before, "test_enum_setting"sv));
        expect(!std::ranges::contains(before, "not_a_setting"sv));
        expect(std::ranges::is_sorted(before));

        expect(block.settings().set(property_map{{"test_enum_setting", "TEST_STATE2"}}).empty());
        expect(std::ranges::contains(before, "test_enum_setting"sv)) << "a snapshot taken earlier does not change";
        const auto after = block.settings().autoUpdateParameters();
        expect(!std::ranges::contains(after, "test_enum_setting"sv)) << "a manual set takes the setting off tags";
        expect(eq(after.size(), 12UL));
    };

    "constructor"_test = [] {
        "empty"_test = [] {
            auto block = SettingsChangeRecorder<float>(); // Block::init() is not called
            expect(eq(block.settings().getNStoredParameters(), 0UZ));
            expect(eq(block.settings().stagedParameters().size(), 0UZ));
            expect(eq(block.settings().getNAutoUpdateParameters(), 0UZ));
            expect(eq(block.settings().autoUpdateParameters().size(), 0UL));
            block.init(block.progress);
            expect(eq(block.settings().getNStoredParameters(), 1UZ));
            expect(eq(block.settings().getNAutoUpdateParameters(), 1UZ));
            expect(eq(block.settings().autoUpdateParameters().size(), 14UL));
            expect(block.settings().activateContext() != std::nullopt);
            expect(eq(block.settings().stagedParameters().size(), 0UZ)); // same activeCtx, no changes
            expect(eq(block.settings().get().size(), 18UL));             // all active settings
            expect(eq(gr::test::getValueOrFail<float>(*block.settings().get("scaling_factor")), 1.f));
        };

        "with init parameter"_test = [] {
            auto block = SettingsChangeRecorder<float>({{"scaling_factor", 2.f}, {"test_enum_setting", "TEST_STATE2"}}); // Block::init() is not called
            expect(eq(block.settings().getNStoredParameters(), 0UZ));
            expect(eq(block.settings().stagedParameters().size(), 0UZ));
            expect(eq(block.settings().getNAutoUpdateParameters(), 0UZ));
            expect(eq(block.settings().autoUpdateParameters().size(), 0UL));
            block.init(block.progress);
            expect(eq(block.settings().getNStoredParameters(), 1UZ));
            expect(eq(block.settings().getNAutoUpdateParameters(), 1UZ));
            expect(eq(block.settings().autoUpdateParameters().size(), 12UL)); // no "scaling_factor", no "test_enum_setting"
            expect(eq(std::ranges::contains(block.settings().autoUpdateParameters(), "scaling_factor"sv), false));
            expect(block.settings().activateContext() != std::nullopt);
            expect(eq(block.settings().stagedParameters().size(), 0UZ)); // same activeCtx, no changes
            block.settings().updateActiveParameters();
            expect(eq(block.settings().get().size(), 18UL));
            expect(eq(block.scaling_factor, 2.f));
            expect(eq(gr::test::getValueOrFail<float>(*block.settings().get("scaling_factor")), 2.f));
        };

        "empty via graph"_test = [] {
            Graph testGraph;
            auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>(); // Block::init() is called
            expect(eq(block.settings().getNStoredParameters(), 1UZ));              // store default parameters
            expect(eq(block.settings().getNAutoUpdateParameters(), 1UZ));
            expect(eq(block.settings().stagedParameters().size(), 0UZ));
            expect(eq(block.settings().autoUpdateParameters().size(), 14UL)); // all isWritable settings (enable reflections)
            expect(eq(block.settings().get().size(), 18UL));
            expect(eq(block.scaling_factor, 1.f));
            expect(eq(gr::test::getValueOrFail<float>(*block.settings().get("scaling_factor")), 1.f));
            expect(eq(gr::test::getValueOrFail<std::vector<std::string>>(block.meta_information.value.find_value("test_enum_setting::enum_values").value()), std::vector<std::string>{"TEST_STATE1", "TEST_STATE2", "TEST_STATE3"}));
            expect(eq(gr::test::getValueOrFail<std::vector<std::string>>(block.meta_information.value.find_value("annotated_test_enum_setting::enum_values").value()), std::vector<std::string>{"TEST_STATE1", "TEST_STATE2", "TEST_STATE3"}));
        };

        "with init parameter via graph"_test = [] {
            Graph testGraph;
            auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"scaling_factor", 2.f}});
            expect(eq(block.settings().getNStoredParameters(), 1UZ)); // store default parameters
            expect(eq(block.settings().getNAutoUpdateParameters(), 1UZ));
            expect(eq(block.settings().stagedParameters().size(), 0UZ));
            expect(eq(block.settings().autoUpdateParameters().size(), 13UL)); // "scaling_factor" removed from auto updates
            expect(eq(block.settings().get().size(), 18UL));
            expect(eq(block.scaling_factor, 2.f));
            expect(eq(gr::test::getValueOrFail<float>(*block.settings().get("scaling_factor")), 2.f));
        };
    };

    "vector-type support"_test = [] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        expect(eq(block.settings().getNStoredParameters(), 1UZ)); // store default parameters
        expect(eq(block.settings().stagedParameters().size(), 0UZ));
        block.settings().updateActiveParameters();
        expect(eq(block.settings().get().size(), 18UL));
        block._debug   = true;
        const auto val = block.settings().set({{"vector_setting", std::vector{42.f, 2.f, 3.f}}, {"string_vector_setting", std::vector<std::string>{"A", "B", "C"}}});
        expect(val.empty()) << "unable to stage settings";
        expect(eq(block.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        expect(eq(block.settings().stagedParameters().size(), 0UZ));
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().stagedParameters().size(), 2UZ)); // "vector_setting", "string_vector_setting"
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 0UZ));

        expect(eq(block.settings().stagedParameters().size(), 0UZ)); // clear _staged after applyStagedParameters() call
        expect(eq(block.vector_setting, std::vector{42.f, 2.f, 3.f}));
        expect(eq(block._updateCount, 1)) << std::format("actual update count: {}\n", block._updateCount);
        expect(eq(gr::test::getValueOrFail<std::vector<float>>(*block.settings().get("vector_setting")), std::vector{42.f, 2.f, 3.f}));
        expect(eq(gr::test::getValueOrFail<std::vector<std::string>>(*block.settings().get("string_vector_setting")), std::vector<std::string>{"A", "B", "C"}));
    };

    "gr::complex is a settable field type, scalar and vector, and round-trips under std::complex's tag"_test = [] {
        using gr::complex;
        Graph testGraph;
        auto& block  = testGraph.emplaceBlock<SettingsChangeRecorder<complex<float>>>();
        block._debug = false;

        const auto val = block.settings().set({{"scaling_factor", gr::pmt::Value(complex<float>{2.f, 3.f})}, {"vector_setting", gr::pmt::Value(gr::Tensor<complex<float>>(gr::data_from, {complex<float>{1.f, 1.f}, complex<float>{0.f, -2.f}}))}});
        expect(val.empty()) << "unable to stage gr::complex settings -- gr::complex must be a supported field/vector-element type";
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 0UZ));

        // eq() needs a std::formatter for its failure message; gr::complex has none, so compare directly
        expect(block.scaling_factor == complex<float>{2.f, 3.f});
        expect(block.vector_setting == gr::Tensor<complex<float>>(gr::data_from, {complex<float>{1.f, 1.f}, complex<float>{0.f, -2.f}}));

        // gr::complex and std::complex share one wire tag: a value set as gr::complex reads back as std::complex too
        expect(gr::test::getValueOrFail<complex<float>>(*block.settings().get("scaling_factor")) == complex<float>{2.f, 3.f});
        expect(eq(gr::test::getValueOrFail<std::complex<float>>(*block.settings().get("scaling_factor")), std::complex<float>{2.f, 3.f}));
    };

    "canonical setting change is queued for gr: forwarding, non-canonical is not"_test = [] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        expect(block.settings().set({{gr::tag::kSampleRate.shortKey(), 48000.f}, {"scaling_factor", 2.f}}).empty()) << "unable to stage settings";
        expect(block.settings().activateContext() != std::nullopt);
        const auto forwarded = block.settings().applyStagedParameters().forwardParameters;
        expect(forwarded.contains(gr::tag::kSampleRate.shortKey())) << "canonical sample_rate is forwarded (emitted gr:-prefixed on the wire)";
        expect(!forwarded.contains(std::string_view{"scaling_factor"})) << "non-canonical setting is not auto-forwarded by default";
    };

    "vector<string> setting round-trip"_test = [] {
        Graph testGraph;
        auto& block  = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        block._debug = false;

        // tests std::vector<std::string> → Value → std::vector<std::string> round-trip
        const auto val = block.settings().set({{"string_vector_setting", std::vector<std::string>{"hello", "world", "!"}}});
        expect(val.empty()) << "unable to stage string_vector_setting";
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 0UZ));

        expect(eq(block.string_vector_setting.value, std::vector<std::string>{"hello", "world", "!"}));

        // round-trip through get()
        expect(eq(gr::test::getValueOrFail<std::vector<std::string>>(*block.settings().get("string_vector_setting")), std::vector<std::string>{"hello", "world", "!"}));
    };

    "array-type support"_test = [] {
        Graph testGraph;
        auto& block  = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        block._debug = true;

        const auto val = block.settings().set({{"array_setting", std::array{42.f, 2.f, 3.f}}, {"string_array_setting", std::array<std::string, 3>{"X", "Y", "Z"}}});
        expect(val.empty()) << "unable to stage array settings";
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().stagedParameters().size(), 2UZ));
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 0UZ));

        expect(eq(block.array_setting, std::array{42.f, 2.f, 3.f}));
        expect(eq(block.string_array_setting, std::array<std::string, 3>{"X", "Y", "Z"}));
        expect(eq(block._updateCount, 1)) << std::format("actual update count: {}\n", block._updateCount);

        // round-trip through get()
        expect(eq(gr::test::getValueOrFail<std::array<float, 3>>(*block.settings().get("array_setting")), std::array{42.f, 2.f, 3.f}));
        expect(eq(gr::test::getValueOrFail<std::array<std::string, 3>>(*block.settings().get("string_array_setting")), std::array<std::string, 3>{"X", "Y", "Z"}));
    };

    "array-type size mismatch"_test = [] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        /** array_setting expects size 3 */
        const property_map notSet = block.settings().set({{"array_setting", std::vector{42.f, 2.f}}});
        expect(notSet.contains("array_setting")) << "a size-mismatched collection is refused and handed back";
    };

    "unique ID"_test = [] {
        Graph       testGraph;
        const auto& block1 = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        const auto& block2 = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        expect(not eq(block1.unique_id, block2.unique_id)) << "unique per-type block id (size_t)";
        expect(not eq(block1.unique_name, block2.unique_name)) << "unique per-type block id (string)";

        auto merged1 = Merge<SettingsChangeRecorder<float>, "out", SettingsChangeRecorder<float>, "in">();
        auto merged2 = Merge<SettingsChangeRecorder<float>, "out", SettingsChangeRecorder<float>, "in">();
        expect(not eq(merged1.unique_id, merged2.unique_id)) << "unique per-type block id (size_t) ";
        expect(not eq(merged1.unique_name, merged2.unique_name)) << "unique per-type block id (string) ";
    };

    "run-time type-erased node setter/getter"_test = [] {
        auto progress = std::make_shared<gr::Sequence>();

        auto wrapped1 = BlockWrapper<SettingsChangeRecorder<float>>();
        wrapped1.init(progress);
        expect(eq(wrapped1.settings().getNStoredParameters(), 1UZ));
        wrapped1.setName("test_name");
        expect(eq(wrapped1.name(), "test_name"sv)) << "BlockModel wrapper name";
        expect(not wrapped1.uniqueName().empty()) << "unique name";
        expect(wrapped1.settings().set({{gr::tag::kContext.shortKey(), "a string"}}).empty()) << "successful set returns empty map";
        expect(eq(wrapped1.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        wrapped1.metaInformation().insert_or_assign("key", "value");
        expect(eq(wrapped1.metaInformation().find_value("key").value().value_or(std::string_view()), "value"sv)) << "BlockModel meta-information";

        // via constructor
        auto wrapped2 = BlockWrapper<SettingsChangeRecorder<float>>({{"name", "test_name"}});
        wrapped2.init(progress);
        expect(eq(wrapped2.settings().getNStoredParameters(), 1UZ));
        expect(wrapped2.settings().set({{gr::tag::kContext.shortKey(), "a string"}}).empty()) << "successful set returns empty map";
        expect(eq(wrapped2.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        expect(eq(wrapped2.name(), "test_name"sv)) << "BlockModel wrapper name";
        expect(not wrapped2.uniqueName().empty()) << "unique name";
        expect(wrapped2.settings().set({{gr::tag::kContext.shortKey(), "a string"}}).empty()) << "successful set returns empty map";
        expect(eq(wrapped2.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        wrapped2.metaInformation().insert_or_assign("key", "value");
        expect(eq(wrapped2.metaInformation().find_value("key").value().value_or(std::string_view()), "value"sv)) << "BlockModel meta-information";
    };

    "basic ui constraints test"_test = []() {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<Source<float>>({{"ui_constraints", property_map{{"x", 6.f}, {"y", 42.f}}}});
        auto& sink = testGraph.emplaceBlock<Sink<float>>();

        expect(sink.settings().setStaged(property_map{{"ui_constraints", property_map{{"x", 6.f}, {"y", 42.f}}}}).empty());
        expect(eq(sink.settings().applyStagedParameters().forwardParameters.size(), 0UZ));

        expect(eq(gr::test::getValueOrFail<float>(src.ui_constraints["x"]), 6.f));
        expect(eq(src.ui_constraints, sink.ui_constraints));
    };

    "a block waiting for input applies its forwarded settings once and still forwards them"_test = [] {
        Graph testGraph;
        auto& src      = testGraph.emplaceBlock<TrickleSource<float>>({{"n_samples_max", gr::Size_t{256U}}});
        auto& decimate = testGraph.emplaceBlock<Decimate<float>>({{"input_chunk_size", gr::Size_t{64U}}, {gr::tag::kSampleRate.shortKey(), 500.f}});
        auto& sink     = testGraph.emplaceBlock<gr::testing::TagSink<float, gr::testing::ProcessFunction::USE_PROCESS_BULK>>();
        expect(testGraph.connect<"out", "in">(src, decimate).has_value()) << fatal;
        expect(testGraph.connect<"out", "in">(decimate, sink).has_value()) << fatal;

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded> sched;
        expect(sched.exchange(std::move(testGraph)).has_value()) << fatal;
        expect(sched.runAndWait().has_value());

        expect(le(decimate.settingsEpoch(), 2UZ)) << "forwarded settings were re-applied on every work() call that produced no output";
        expect(std::ranges::any_of(sink._tags, [](const auto& tag) { return tag.map.contains(gr::tag::kSampleRate.key()); })) << "the forwarded sample_rate never reached the sink";
    };

    "basic decimation test"_test = []() {
        Graph                testGraph;
        constexpr gr::Size_t n_samples = gr::util::round_up(1'000'000, 1024);
        auto&                src       = testGraph.emplaceBlock<Source<float>>({{"n_samples_max", n_samples}, {gr::tag::kSampleRate.shortKey(), 1000.0f}});
        auto&                block1    = testGraph.emplaceBlock<Decimate<float>>({{"name", "Decimate1"}, {"input_chunk_size", gr::Size_t(2)}});
        auto&                block2    = testGraph.emplaceBlock<Decimate<float>>({{"name", "Decimate2"}, {"input_chunk_size", gr::Size_t(5)}});
        auto&                sink      = testGraph.emplaceBlock<Sink<float>>();

        // check input_chunk_size
        expect(eq(block1.input_chunk_size, std::size_t(2)));
        expect(eq(block2.input_chunk_size, std::size_t(5)));

        // src -> block1 -> block2 -> sink
        expect(testGraph.connect<"out", "in">(src, block1).has_value());
        expect(testGraph.connect<"out", "in">(block1, block2).has_value());
        expect(testGraph.connect<"out", "in">(block2, sink).has_value());

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        expect(eq(src._nSamplesProduced, n_samples)) << "did not produce enough output samples";
        expect(eq(sink._nSamplesConsumed, n_samples / (2 * 5))) << "did not consume enough input samples";

        expect(eq(src.sample_rate, 1000.0f)) << "src matching sample_rate";
        expect(eq(block1.sample_rate, 1000.0f)) << "block1 matching sample_rate";
        expect(eq(block2.sample_rate, 500.0f)) << "block2 matching sample_rate";
        expect(eq(sink.sample_rate, 100.0f)) << "sink matching src sample_rate";

        auto activeRate = [](const auto& block) { return gr::test::getValueOrFail<float>(*block.settings().get(std::string(gr::tag::kSampleRate.shortKey()))); };
        expect(eq(activeRate(block1), 1000.0f)) << "block1 settings().get() must agree with its member";
        expect(eq(activeRate(block2), 500.0f)) << "block2 settings().get() must agree with its member";
    };

    "decimating block sample_rate is its input rate"_test = []() {
        constexpr float      kInputRate  = 10'000.f;
        constexpr gr::Size_t kDecimation = 10U;
        const std::string    kRateKey{gr::tag::kSampleRate.shortKey()};

        Graph testGraph;
        auto& block = testGraph.emplaceBlock<Decimate<float>>({{kRateKey, kInputRate}, {"input_chunk_size", kDecimation}}); // emplaceBlock() runs Block::init()

        expect(eq(block.sample_rate, kInputRate)) << "member holds the input rate";
        expect(eq(gr::test::getValueOrFail<float>(*block.settings().get(kRateKey)), kInputRate)) << "settings().get() must agree with the member";

        const auto forwarded = block._pendingForwardTags.find_value(kRateKey);
        expect(forwarded.has_value()) << "init() holds the forwarded rate for the first output";
        if (forwarded.has_value()) {
            expect(eq(gr::test::getValueOrFail<float>(*forwarded), kInputRate)) << "the forwarded rate must be the input rate, not the derived output rate";
        }
        expect(!block.settings().changed()) << "the forwarded rate must not be re-staged as a setting";
    };

    "basic store/reset settings"_test = []() {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName"}, {"scaling_factor", 2.f}});
        expect(block.name == "TestName");
        expect(eq(block.scaling_factor, 2.f));
        expect(eq(block.settings().getNStoredParameters(), 1UZ));
        expect(block.settings().set({{"name", "TestNameAlt"}, {"scaling_factor", 42.f}}).empty()) << "successful set returns empty map\n";
        expect(eq(block.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().stagedParameters().size(), 2UZ)); // "name", "scaling_factor"
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 0UZ));
        expect(eq(block.name, "TestNameAlt"s));
        expect(eq(block.scaling_factor, 42.f));
        expect(not block._resetCalled);
        expect(eq(block.settings().defaultParameters().size(), 18UZ));
        block.settings().resetDefaults();
        expect(eq(block.settings().getNStoredParameters(), 1UZ));
        expect(block._resetCalled);
        block._resetCalled = false;
        expect(eq(block.name, "TestName"s));
        expect(eq(block.scaling_factor, 2.f));
        expect(block.settings().set({{"name", "TestNameAlt"}, {"scaling_factor", 42.f}}).empty()) << "successful set returns empty map\n";
        expect(eq(block.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().stagedParameters().size(), 2UZ)); // "name", "scaling_factor"
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 0UZ));
        expect(eq(block.name, "TestNameAlt"s));
        expect(eq(block.scaling_factor, 42.f));

        // test storeDefaults()
        const auto defaultParOld = block.settings().defaultParameters();
        expect(eq(defaultParOld.size(), 18UZ));
        expect(eq(defaultParOld.value_or<std::string>("name", std::string()), "TestName"s));
        expect(eq(gr::test::getValueOrFail<float>(defaultParOld.find_value("scaling_factor").value()), 2.f));
        block.settings().storeDefaults();
        const auto defaultParNew = block.settings().defaultParameters();
        expect(eq(defaultParNew.size(), 18UZ));
        expect(eq(defaultParNew.value_or<std::string>("name", std::string()), "TestNameAlt"s));
        expect(eq(gr::test::getValueOrFail<float>(defaultParNew.find_value("scaling_factor").value()), 42.f));
        expect(block.settings().set({{"name", "TestNameAlt2"}, {"scaling_factor", 43.f}}).empty()) << "successful set returns empty map\n";
        expect(eq(block.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().stagedParameters().size(), 2UZ)); // "name", "scaling_factor"
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 0UZ));
        expect(eq(block.name, "TestNameAlt2"s));
        expect(eq(block.scaling_factor, 43.f));
        block.settings().resetDefaults();
        expect(eq(block.settings().getNStoredParameters(), 1UZ));
        expect(block._resetCalled);
        expect(eq(block.name, "TestNameAlt"s));
        expect(eq(block.scaling_factor, 42.f));
    };

    const auto sendAsMessage = [](auto& block, const auto& control) { expect(block.settings().setStaged(property_map{{std::string(control.shortKey()), true}}).empty()) << "a control key is accepted, not handed back"; };
    const auto sendAsTag     = [](auto& block, const auto& control) { block.settings().autoUpdate(property_map{control(true)}); };

    const auto expectResetRestoresDefaults = [](auto& block, auto&& send) {
        expect(block.settings().set({{"name", "TestNameAlt"}, {"scaling_factor", 42.f}}).empty());
        expect(block.settings().activateContext() != std::nullopt);
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.scaling_factor, 42.f));
        send(block, gr::tag::kResetDefaults);
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.name, "TestName"s));
        expect(eq(block.scaling_factor, 2.f));
        expect(block._resetCalled);
    };

    const auto expectStoreKeepsCurrentAsDefaults = [](auto& block, auto&& send) {
        expect(block.settings().set({{"name", "TestNameAlt"}, {"scaling_factor", 42.f}}).empty());
        expect(block.settings().activateContext() != std::nullopt);
        std::ignore = block.settings().applyStagedParameters();
        send(block, gr::tag::kStoreDefaults);
        std::ignore         = block.settings().applyStagedParameters();
        const auto defaults = block.settings().defaultParameters();
        expect(eq(defaults.template value_or<std::string>("name", std::string()), "TestNameAlt"s));
        expect(eq(gr::test::getValueOrFail<float>(defaults.find_value("scaling_factor").value()), 42.f));
        expect(eq(defaults.size(), 18UZ)) << "a control key is no setting";
    };

    "reset_default sent as a settings message restores the stored defaults"_test = [&] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName"}, {"scaling_factor", 2.f}});
        expectResetRestoresDefaults(block, sendAsMessage);
    };

    "store_default sent as a settings message stores the current settings as defaults"_test = [&] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName"}, {"scaling_factor", 2.f}});
        expectStoreKeepsCurrentAsDefaults(block, sendAsMessage);
    };

    "reset_default sent as a tag restores the stored defaults"_test = [&] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName"}, {"scaling_factor", 2.f}});
        expectResetRestoresDefaults(block, sendAsTag);
    };

    "store_default sent as a tag stores the current settings as defaults"_test = [&] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName"}, {"scaling_factor", 2.f}});
        expectStoreKeepsCurrentAsDefaults(block, sendAsTag);
    };
};

const boost::ut::suite AnnotationTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::setting_test;
    using namespace std::literals;

    "a value outside its limits is refused, reported, and the stored setting keeps the value in use"_test = [] {
        Graph                          testGraph;
        SettingsChangeRecorder<float>& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"sample_rate", 48000.f}});
        std::ignore                          = block.settings().applyStagedParameters();

        expect(block.settings().set({{"sample_rate", -1.f}}).empty()) << "stored: the limits are checked when applied";
        std::ignore       = block.settings().activateContext();
        const auto result = block.settings().applyStagedParameters();
        expect(eq(block.sample_rate.value, 48000.f)) << "the previous value is kept";
        expect(result.refusedParameters.contains("sample_rate")) << "and the refusal is reported to the caller";
        expect(eq(block.settings().getStored("sample_rate").value_or(Value{}).value_or(0.f), 48000.f)) << "the stored set no longer holds the refused value";
    };

    "a refused value reaches msgOut as a notice naming it, not as an Error that would stop a running graph"_test = [] {
        Graph                          testGraph;
        SettingsChangeRecorder<float>& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"sample_rate", 48000.f}});
        gr::MsgPortIn                  fromBlock;
        expect(block.msgOut.connect(fromBlock).has_value()) << fatal;
        std::ignore = block.settings().set({{"sample_rate", -1.f}});
        std::ignore = block.settings().activateContext();
        block.applyChangedSettings();

        expect(eq(block.sample_rate.value, 48000.f));
        auto messages = fromBlock.streamReader().get(fromBlock.streamReader().available());
        expect(eq(messages.size(), 1UZ)) << fatal;
        expect(gr::message::data(messages[0]).has_value()) << "a notice: an Error stops the graph under block_error_policy = stopGraph";
        const std::string reason = gr::message::data(messages[0]).has_value() ? gr::message::data(messages[0])->value_or<std::string>(gr::message::key::kWarning, std::string()) : std::string();
        expect(reason.contains("sample_rate")) << reason;
        std::ignore = messages.consume(messages.size());
    };

    "an init parameter that cannot be converted is refused at construction and the setting keeps its default"_test = [] {
        Graph                                testGraph;
        const SettingsChangeRecorder<float>& reference = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        const SettingsChangeRecorder<float>& block     = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"scaling_factor", std::string("not a number")}, {"not_a_setting_here", 1.0}});

        expect(eq(block.scaling_factor.value, reference.scaling_factor.value));
        expect(eq(block.meta_information.value.value_or<double>("not_a_setting_here", 0.0), 1.0)) << "an unknown key is kept as meta-information";
    };

    "loading settings from a property_map reports the values it could not apply"_test = [] {
        Graph                          testGraph;
        SettingsChangeRecorder<float>& block  = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        const auto                     loaded = block.settings().loadParametersFromPropertyMap({{"scaling_factor", std::string("not a number")}});

        expect(!loaded.has_value()) << fatal;
        expect(loaded.error().message.contains("scaling_factor")) << loaded.error().message;
    };

    "settings::metaInformation reads back what a block publishes of each kind of setting"_test = [] {
        Graph                                testGraph;
        const SettingsChangeRecorder<float>& block     = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        const property_map&                  published = block.meta_information.value;

        const settings::SettingMetaInformation scaling = settings::metaInformation(published, "scaling_factor");
        expect(eq(scaling.description, "scaling factor"sv) && eq(scaling.documentation, "y = a * x"sv) && eq(scaling.unit, "As"sv));
        expect(scaling.visible == std::optional{false}) << "expert setting hidden by default";
        expect(scaling.min.is_monostate() && scaling.max.is_monostate()) << "no limits, none read";

        const settings::SettingMetaInformation rate = settings::metaInformation(published, "sample_rate");
        expect(eq(gr::test::getValueOrFail<float>(rate.min), 0.f)) << "a limit in the setting's own type";
        expect(eq(gr::test::getValueOrFail<float>(rate.max), static_cast<float>(std::numeric_limits<int64_t>::max())));

        const settings::SettingMetaInformation plainEnum = settings::metaInformation(published, "test_enum_setting");
        expect(plainEnum.enumValues == std::vector<std::string>{"TEST_STATE1", "TEST_STATE2", "TEST_STATE3"});
        expect(!plainEnum.enumType.empty());
        expect(plainEnum.description.empty() && !plainEnum.visible.has_value()) << "a plain enum publishes its values only";

        const settings::SettingMetaInformation unknown = settings::metaInformation(published, "no_such_setting");
        expect(unknown.description.empty() && !unknown.visible.has_value() && unknown.min.is_monostate() && unknown.enumValues.empty());
    };

    "basic node annotations"_test = [] {
        Graph                          testGraph;
        SettingsChangeRecorder<float>& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>();
        expect(gr::blockDescription<SettingsChangeRecorder<float>>().find(std::string_view(SettingsChangeRecorder<float>::Description::value)) != std::string_view::npos);
        expect(eq(block.meta_information.value.value_or<std::string>("description", std::string()), std::string(SettingsChangeRecorder<float>::Description::value))) << "type-erased block description";
        expect(eq(block.meta_information.value.value_or<std::string>("scaling_factor::description", std::string()), "scaling factor"sv));
        expect(eq(block.meta_information.value.value_or<std::string>("scaling_factor::documentation", std::string()), "y = a * x"sv));
        expect(eq(block.meta_information.value.value_or<std::string>("scaling_factor::unit", std::string()), "As"sv));
        expect(!gr::test::getValueOrFail<bool>(block.meta_information.value.find_value("scaling_factor::visible").value())) << "expert setting hidden by default";
        expect(!block.meta_information.value.contains("scaling_factor::min")) << "no limits, no min published";
        expect(!block.meta_information.value.contains("scaling_factor::max")) << "no limits, no max published";
        expect(eq(gr::test::getValueOrFail<float>(block.meta_information.value.find_value("sample_rate::min").value()), 0.f)) << "int64_t limit published as field type float";
        expect(eq(gr::test::getValueOrFail<float>(block.meta_information.value.find_value("sample_rate::max").value()), static_cast<float>(std::numeric_limits<int64_t>::max())));
        expect(!block.scaling_factor.visible());
        expect(eq(block.scaling_factor.description(), "scaling factor"sv));
        expect(eq(block.scaling_factor.unit(), "As"sv));
        expect(eq(block.context.unit(), ""sv));
        expect(!block.context.visible());
        expect(!block.isBlocking());

        block.scaling_factor = 42.f; // test wrapper assignment operator
        expect(block.scaling_factor == 42.f) << "the answer to everything failed -- equal operator";
        expect(eq(block.scaling_factor.value, 42.f)) << "the answer to everything failed -- by value";
        expect(eq(block.scaling_factor, 42.f)) << "the answer to everything failed -- direct";

        // check validator
        expect(block.sample_rate.validate_and_set(1.f));
        expect(not block.sample_rate.validate_and_set(-1.f));

        constexpr auto isPowerOfTwo = [](const int& val) { return val > 0 && (val & (val - 1)) == 0; };

        Annotated<int, "power of two", Limits<0, 0, isPowerOfTwo>> needPowerOfTwo = 2;
        expect(isPowerOfTwo(4));
        expect(!isPowerOfTwo(5));
        expect(needPowerOfTwo.validate_and_set(4));
        expect(not needPowerOfTwo.validate_and_set(5));
        expect(eq(needPowerOfTwo.value, 4));
        Annotated<int, "power of two", Limits<0, 0, [](const int& val) { return (val > 0) && (val & (val - 1)) == 0; }>> needPowerOfTwoAlt = 2;
        expect(needPowerOfTwoAlt.validate_and_set(4));
        expect(not needPowerOfTwoAlt.validate_and_set(5));
        expect(block.settings().set({{gr::tag::kSampleRate.shortKey(), -1.0f}}).empty()) << "successful set returns empty map";
        expect(eq(block.settings().getNStoredParameters(), 1UZ)); // new parameters added, but old parameters removed
        expect(eq(gr::test::getValueOrFail<float>(block.settings().getStored(gr::tag::kSampleRate.shortKey()).value()), -1.f));
        expect(block.settings().activateContext() != std::nullopt);
        expect(eq(block.settings().stagedParameters().size(), 1UZ));                        // sample_rate
        expect(eq(block.settings().applyStagedParameters().forwardParameters.size(), 1UZ)); // sample_rate
        // should print out a warning -> TODO: replace with pmt error message on msgOut port
    };

    "annotated implicit conversions"_test = [] {
        Annotated<int> annotatedInt = 10;
        int            value        = annotatedInt; // implicit conversion
        expect(value == 10);

        Annotated<std::string> annotatedString = "hello";
        std::string            str             = annotatedString; // implicit conversion
        expect(str == "hello");
    };

    "annotated forwarding member functions"_test = [] {
        Annotated<std::string> annotatedString = "hello";
        expect(annotatedString->size() == 5);    // operator-> forwarding
        expect(annotatedString[1UZ] == 'e');     // operator[]
        expect(annotatedString->at(1UZ) == 'e'); // operator->*

        annotatedString[1UZ] = 'a';
        expect(annotatedString == "hallo"); // check modified string
    };

    "const correctness"_test = [] {
        const Annotated<std::string> annotatedString = "hello";
        expect(annotatedString->size() == 5);    // const operator->
        expect(annotatedString[1UZ] == 'e');     // const operator[]
        expect(annotatedString->at(1UZ) == 'e'); // const operator->*

        // Ensure the original string is not modified
        expect(annotatedString == "hello");
    };

    "validator edge cases"_test = [] {
        constexpr auto isNonNegative = [](const int& val) { return val >= 0; };

        Annotated<int, "non-negative", Limits<0, 0, isNonNegative>> nonNegative = 0;

        expect(nonNegative.validate_and_set(0));      // Edge case: exactly 0
        expect(nonNegative.validate_and_set(100));    // Positive case
        expect(not nonNegative.validate_and_set(-1)); // Negative case

        expect(nonNegative == 100); // Ensure value is correctly set to the last valid value
    };
};

const boost::ut::suite SettingsCtxTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::setting_test;

    "SettingsCtx basic"_test = [] {
        SettingsCtx a;
        SettingsCtx b;
        expect(a == b);
        a.time = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
        b.time = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now() + std::chrono::seconds(1));
        // chronologically sorted
        expect(a < b);
    };
};

const boost::ut::suite CtxSettingsTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::setting_test;

    "CtxSettings Trigger Time"_test = [] {
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<int>>({{"scaling_factor", 0}});

        auto&      blockSettings = block.settings();
        const auto now           = std::chrono::system_clock::now();

        const SettingsCtx first{gr::settings::convertTimePointToUint64Ns(now + std::chrono::hours(1)), "test-context"};
        const SettingsCtx second{gr::settings::convertTimePointToUint64Ns(now + std::chrono::hours(2)), "test-context"};

        expect(blockSettings.set({{"scaling_factor", 10}}, first).empty());
        expect(blockSettings.set({{"scaling_factor", 20}}, second).empty());

        const auto selectVersion = [&](std::uint64_t triggerTime, const SettingsCtx& expectedContext, int expectedScalingFactor) {
            expect(!blockSettings.changed());
            blockSettings.autoUpdate(property_map{
                tag::kContext("test-context"s),
                tag::kTriggerTime(triggerTime),
            });
            expect(blockSettings.changed());
            std::ignore = blockSettings.applyStagedParameters();

            expect(blockSettings.activeContext() == expectedContext);
            expect(eq(block.scaling_factor, expectedScalingFactor));
            expect(!blockSettings.changed());
        };

        const auto triggerTime = gr::settings::convertTimePointToUint64Ns(now + std::chrono::minutes(90));
        selectVersion(triggerTime, first, 10);
        selectVersion(second.time, second, 20);
        selectVersion(triggerTime, first, 10);

        blockSettings.autoUpdate(property_map{tag::kTriggerTime(second.time)});
        expect(!blockSettings.changed()) << "a trigger time without a context selects no version";
        expect(blockSettings.activeContext() == first);
        expect(eq(block.scaling_factor, 10));

        blockSettings.autoUpdate(property_map{tag::kContext("test-context"s), tag::kContextTime(second.time)});
        std::ignore = blockSettings.applyStagedParameters();
        expect(blockSettings.activeContext() == second) << "without a trigger time, ctx_time times the switch";
        expect(eq(block.scaling_factor, 20));

        blockSettings.autoUpdate(property_map{tag::kContext("test-context"s), tag::kContextTime(second.time), tag::kTriggerTime(triggerTime)});
        std::ignore = blockSettings.applyStagedParameters();
        expect(blockSettings.activeContext() == first) << "trigger_time takes precedence over ctx_time";
        expect(eq(block.scaling_factor, 10));
    };

    "CtxSettings Time"_test = [] {
        Graph testGraph;
        auto& block    = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName0"}, {"scaling_factor", 0.f}});
        auto  settings = CtxSettings(block);
        expect(block.settings().applyStagedParameters().forwardParameters.empty());
        block.settings().storeDefaults();
        const auto timeNow = std::chrono::system_clock::now();
        // Store t = 0, t = 2, t = 4
        // Test t = -1, t = 0, t = 1, t = 2, t = 3, t = 4, t = 5, t = nullopt
        auto ctx0 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow));
        expect(settings.set({{"name", "TestName10"}, {"scaling_factor", 10.f}}, ctx0).empty()) << "successful set returns empty map";
        auto ctx2 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(2)));
        expect(settings.set({{"name", "TestName12"}, {"scaling_factor", 12.f}}, ctx2).empty()) << "successful set returns empty map";
        auto ctx4 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(4)));
        expect(settings.set({{"name", "TestName14"}, {"scaling_factor", 14.f}}, ctx4).empty()) << "successful set returns empty map";
        expect(eq(settings.getNStoredParameters(), 3UZ));
        auto ctxM1   = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow - std::chrono::seconds(1)));
        auto ctx1    = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(1)));
        auto ctx3    = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(3)));
        auto ctx5    = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(5)));
        auto ctxNull = SettingsCtx();
        // one key
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor").value()), 10.f));          // return as ctx.time = std::chrono::system_clock::now()
        expect(settings.getStored("scaling_factor", ctxM1) == std::nullopt);                                      // return std::nullopt, all settings ctx times are in the future
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor", ctx0).value()), 10.f));    // return exact
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor", ctx1).value()), 10.f));    // return previous
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor", ctx2).value()), 12.f));    // return exact
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor", ctx3).value()), 12.f));    // return previous
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor", ctx4).value()), 14.f));    // return exact
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor", ctx5).value()), 14.f));    // return latest
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor", ctxNull).value()), 10.f)); // return as ctx.time = std::chrono::system_clock::now()
        // several keys
        std::vector<std::string> parameterKeys = {"scaling_factor", "name"};

        const property_map params = settings.getStored(parameterKeys).value(); // return as ctx.time = std::chrono::system_clock::now()
        expect(eq(gr::test::getValueOrFail<float>(params.find_value("scaling_factor").value()), 10.f));
        expect(eq(params.value_or<std::string>("name", std::string()), "TestName10"s));
        const property_map paramsAll = settings.getStored().value(); // test API without parameters, should return all keys
        expect(eq(paramsAll.size(), 2UZ));

        expect(settings.getStored(parameterKeys, ctxM1) == std::nullopt); // return std::nullopt, all settings ctx times are in the future

        const property_map params0 = settings.getStored(parameterKeys, ctx0).value(); // return exact
        expect(eq(gr::test::getValueOrFail<float>(params0.find_value("scaling_factor").value()), 10.f));
        expect(eq(params0.value_or<std::string>("name", std::string()), "TestName10"s));

        const property_map params1 = settings.getStored(parameterKeys, ctx1).value(); // return previous
        expect(eq(gr::test::getValueOrFail<float>(params1.find_value("scaling_factor").value()), 10.f));
        expect(eq(params1.value_or<std::string>("name", std::string()), "TestName10"s));

        const property_map params2 = settings.getStored(parameterKeys, ctx2).value(); // return exact
        expect(eq(gr::test::getValueOrFail<float>(params2.find_value("scaling_factor").value()), 12.f));
        expect(eq(params2.value_or<std::string>("name", std::string()), "TestName12"s));

        const property_map params3 = settings.getStored(parameterKeys, ctx3).value(); // return previous
        expect(eq(gr::test::getValueOrFail<float>(params3.find_value("scaling_factor").value()), 12.f));
        expect(eq(params3.value_or<std::string>("name", std::string()), "TestName12"s));

        const property_map params4 = settings.getStored(parameterKeys, ctx4).value(); // return exact
        expect(eq(gr::test::getValueOrFail<float>(params4.find_value("scaling_factor").value()), 14.f));
        expect(eq(params4.value_or<std::string>("name", std::string()), "TestName14"s));

        const property_map params5 = settings.getStored(parameterKeys, ctx5).value(); // return latest
        expect(eq(gr::test::getValueOrFail<float>(params5.find_value("scaling_factor").value()), 14.f));
        expect(eq(params5.value_or<std::string>("name", std::string()), "TestName14"s));

        const property_map paramsNull = settings.getStored(parameterKeys, ctxNull).value(); // return as ctx.time = std::chrono::system_clock::now()
        expect(eq(gr::test::getValueOrFail<float>(paramsNull.find_value("scaling_factor").value()), 10.f));
        expect(eq(paramsNull.value_or<std::string>("name", std::string()), "TestName10"s));
    };
#ifdef __EMSCRIPTEN__
    "CtxSettings Resolve Duplicate Timestamp"_test = [] {
        Graph               testGraph;
        auto&               block     = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName0"}, {"scaling_factor", 0.f}});
        auto                settings  = CtxSettings(block);
        const std::uint64_t timeNowNs = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
        auto                ctx0      = SettingsCtx(timeNowNs);

        expect(settings.set({{"name", "TestName10"}, {"scaling_factor", 10.f}}, ctx0).empty());
        expect(eq(settings.getNStoredParameters(), 1UZ));
        expect(settings.set({{"name", "TestName11"}, {"scaling_factor", 11.f}}, ctx0).empty());
        expect(eq(settings.getNStoredParameters(), 1UZ)); // remove old parameters
        expect(settings.set({{"name", "TestName12"}, {"scaling_factor", 12.f}}, ctx0).empty());
        expect(eq(settings.getNStoredParameters(), 1UZ));

        const auto& stored = settings.getStoredAll();
        expect(stored.contains("")); // empty string is default context
        const auto& vec = stored.find_value("").value();
        expect(eq(vec.size(), 1UZ));
        expect(eq(vec[0].first.time, timeNowNs + 2));

        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor").value()), 12.f));
    };
#endif
    "CtxSettings Expired Parameters"_test = [] {
        Graph testGraph;
        auto& block    = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"scaling_factor", 0.f}});
        auto  settings = CtxSettings(block);
        expect(block.settings().applyStagedParameters().forwardParameters.empty());
        block.settings().storeDefaults();
        const auto timeNow = std::chrono::system_clock::now();

        expect(eq(settings.expiry_time, std::numeric_limits<std::uint64_t>::max()));

        // now - 20
        auto ctxM20 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow - std::chrono::seconds(20)));
        expect(settings.set({{"scaling_factor", -20.f}}, ctxM20).empty());
        expect(eq(settings.getNStoredParameters(), 1UZ));
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor").value()), -20.f));

        // now - 10
        auto ctxM10 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow - std::chrono::seconds(10)));
        expect(settings.set({{"scaling_factor", -10.f}}, ctxM10).empty());
        expect(eq(settings.getNStoredParameters(), 1UZ)); // ctxM20 should be outdated and removed
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor").value()), -10.f));

        // now + 10
        auto ctx10 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(10)));
        expect(settings.set({{"scaling_factor", 10.f}}, ctx10).empty());
        expect(eq(settings.getNStoredParameters(), 2UZ)); // ctxM10 and ctx10
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor").value()), -10.f));

        // now - 5
        auto ctxM5 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow - std::chrono::seconds(5)));
        expect(settings.set({{"scaling_factor", -5.f}}, ctxM5).empty());
        expect(eq(settings.getNStoredParameters(), 2UZ)); // ctxM10 should be outdated and removed
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor").value()), -5.f));

        settings.expiry_time = 2'000'000'000; // expiry_time is in ns

        // now + 5
        auto ctx5 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(5)));
        expect(settings.set({{"scaling_factor", 5.f}}, ctx5).empty());
        expect(eq(settings.getNStoredParameters(), 2UZ));             // ctxM5 is expired and should be removed
        expect(settings.getStored("scaling_factor") == std::nullopt); // n parameters are available, ctx5 and ctx10 are in the future

        // now - 3
        auto ctxM3 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow - std::chrono::seconds(3)));
        expect(settings.set({{"scaling_factor", -3.f}}, ctxM3).empty());
        expect(eq(settings.getNStoredParameters(), 2UZ));             // ctxM3 is expired and should be immediately removed
        expect(settings.getStored("scaling_factor") == std::nullopt); // n parameters are available, ctx5 and ctx10 are in the future

        // now - 1
        auto ctxM1 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow - std::chrono::seconds(1)));
        expect(settings.set({{"scaling_factor", -1.f}}, ctxM1).empty());
        expect(eq(settings.getNStoredParameters(), 3UZ)); // ctxM1 is not expired and should be stored
        expect(eq(gr::test::getValueOrFail<float>(settings.getStored("scaling_factor").value()), -1.f));
    };

    auto matchPred = [](std::string_view table, std::string_view search, std::size_t attempt) -> std::optional<bool> {
        if (!search.starts_with("FAIR.SELECTOR.")) {
            return std::nullopt;
        }
        if (attempt >= search.length()) {
            return std::nullopt;
        }
        auto [it1, it2] = std::ranges::mismatch(search, table);
        if (std::distance(search.begin(), it1) == static_cast<std::ptrdiff_t>(search.length() - attempt) && std::distance(search.begin(), it1) == static_cast<std::ptrdiff_t>(table.length())) {
            return true;
        }
        return false;
    };

    "CtxSettings lookups and removals that find nothing"_test = [] {
        Graph               testGraph;
        auto&               block     = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName0"}, {"scaling_factor", 0.f}});
        auto                settings  = CtxSettings(block);
        const std::uint64_t timeNowNs = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
        const auto          storedCtx = SettingsCtx(timeNowNs, "stored_ctx");

        expect(settings.set({{"scaling_factor", 10.f}}, storedCtx).empty());
        expect(settings.getStored("no_such_key") == std::nullopt) << "a key that was never stored";
        expect(settings.getStored("no_such_key", storedCtx) == std::nullopt) << "a key that was never stored in this context";

        expect(not settings.removeContext(SettingsCtx(0ULL, "stored_ctx"))) << "without a timestamp the lookup is at 'now', which matches no stored entry";
        expect(settings.getStoredAll().contains("stored_ctx"));
        expect(settings.removeContext(storedCtx)) << "removing with the stored timestamp succeeds";
        expect(not settings.getStoredAll().contains("stored_ctx"));
    };

    "CtxSettings Matching"_test = [&] {
        Graph      testGraph;
        auto&      block    = testGraph.emplaceBlock<SettingsChangeRecorder<int>>({{"scaling_factor", 42}});
        auto       settings = CtxSettings(block, matchPred);
        const auto timeNow  = std::chrono::system_clock::now();
        const auto ctx0     = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow), "FAIR.SELECTOR.C=1:S=1:P=1");
        expect(settings.set({{"scaling_factor", 101}}, ctx0).empty()) << "successful set returns empty map";
        const auto ctx1 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow), "FAIR.SELECTOR.C=1:S=1");
        expect(settings.set({{"scaling_factor", 102}}, ctx1).empty()) << "successful set returns empty map";
        const auto ctx2 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow), "FAIR.SELECTOR.C=1");
        expect(settings.set({{"scaling_factor", 103}}, ctx2).empty()) << "successful set returns empty map";

        // exact matches
        expect(eq(gr::test::getValueOrFail<int>(settings.getStored("scaling_factor", ctx0).value()), 101));
        expect(eq(gr::test::getValueOrFail<int>(settings.getStored("scaling_factor", ctx1).value()), 102));
        expect(eq(gr::test::getValueOrFail<int>(settings.getStored("scaling_factor", ctx2).value()), 103));

        // matching by using the custom predicate (no exact matching possible anymore)
        const auto ctx3 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow), "FAIR.SELECTOR.C=1:S=1:P=2");
        expect(eq(gr::test::getValueOrFail<int>(settings.getStored("scaling_factor", ctx3).value()), 102)); // no setting for 'P=2' -> fall back to "FAIR.SELECTOR.C=1:S=1"
        const auto ctx4 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow), "FAIR.SELECTOR.C=1:S=2:P=2");
        expect(eq(gr::test::getValueOrFail<int>(settings.getStored("scaling_factor", ctx4).value()), 103)); // no setting for 'S=2' and 'P=2' -> fall back to "FAIR.SELECTOR.C=1"

        // doesn't exist
        auto ctx5 = SettingsCtx(settings::convertTimePointToUint64Ns(timeNow), "FAIR.SELECTOR.C=2:S=2:P=2");
        expect(settings.getStored("scaling_factor", ctx5) == std::nullopt);
    };

    "CtxSettings Drop-In Settings replacement"_test = [&] {
        // the multiplexed Settings can be used as a drop-in replacement for "normal" Settings
        Graph testGraph;
        auto& block = testGraph.emplaceBlock<SettingsChangeRecorder<float>>({{"name", "TestName"}, {"scaling_factor", 2.f}});
        auto  s     = CtxSettings<std::remove_reference<decltype(block)>::type>(block, matchPred);
        block.setSettings(s);
        auto ctx0 = SettingsCtx(settings::convertTimePointToUint64Ns(std::chrono::system_clock::now()));
        expect(block.settings().set({{"name", "TestNameAlt"}, {"scaling_factor", 42.f}}, ctx0).empty()) << "successful set returns empty map";
        expect(eq(gr::test::getValueOrFail<float>(block.settings().getStored("scaling_factor").value()), 42.f)); // TODO:
    };

    "CtxSettings autoUpdateParameters"_test = [&] {
        using namespace gr::testing;

        gr::Size_t         n_samples      = 20;
        bool               verboseConsole = true;
        Graph              testGraph;
        const property_map srcParameter = {{"n_samples_max", n_samples}, {"name", "TagSource"}, {"verbose_console", verboseConsole}};
        auto&              src          = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>(srcParameter);
        const auto         timeNow      = std::chrono::system_clock::now();

        for (std::size_t i = 0; i < 10; i++) {
            src._tags.push_back({i, gr::tag::kSampleRate(static_cast<float>(i))});
        }
        // this sample_rates should not be applied
        src._tags.push_back({15, property_map{tag::kSampleRate(15.f), tag::kTriggerTime(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(20))), //
                                     tag::kTriggerName("name20"s), tag::kTriggerOffset(0.f)}});
        src._tags.push_back({18, {tag::kSampleRate(18.f), tag::kTriggerTime(settings::convertTimePointToUint64Ns(timeNow + std::chrono::seconds(10))), //
                                     tag::kTriggerName("name10"s), tag::kTriggerOffset(0.f)}});

        auto& monitorBulk = testGraph.emplaceBlock<TagMonitor<float, ProcessFunction::USE_PROCESS_BULK>>({{"name", "TagMonitorBulk"}, {"n_samples_expected", n_samples}, {"verbose_console", verboseConsole}});
        auto& monitorOne  = testGraph.emplaceBlock<TagMonitor<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "TagMonitorOne"}, {"n_samples_expected", n_samples}, {"verbose_console", verboseConsole}});
        auto& sinkBulk    = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"name", "TagSinkBulk"}, {"n_samples_expected", n_samples}, {"verbose_console", verboseConsole}});
        auto& sinkOne     = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"name", "TagSinkOne"}, {"n_samples_expected", n_samples}, {"verbose_console", verboseConsole}});

        //                                  -> sinkOne
        // src -> monitorBulk -> monitorOne -> sinkBulk
        expect(testGraph.connect<"out", "in">(src, monitorBulk).has_value());
        expect(testGraph.connect<"out", "in">(monitorBulk, monitorOne).has_value());
        expect(testGraph.connect<"out", "in">(monitorOne, sinkBulk).has_value());
        expect(testGraph.connect<"out", "in">(monitorOne, sinkOne).has_value());

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        expect(eq(src._nSamplesProduced, n_samples)) << src.name.value;
        expect(eq(monitorBulk._nSamplesProduced, n_samples)) << monitorBulk.name.value;
        expect(eq(monitorOne._nSamplesProduced, n_samples)) << monitorOne.name.value;
        expect(eq(sinkBulk._nSamplesProduced, n_samples)) << sinkBulk.name.value;
        expect(eq(sinkOne._nSamplesProduced, n_samples)) << sinkOne.name.value;

        expect(eq(src.sample_rate, 1000.0f)) << src.name.value; // default value (set in the class)
        expect(eq(monitorBulk.sample_rate, 18.0f)) << monitorBulk.name.value;
        expect(eq(monitorOne.sample_rate, 18.0f)) << monitorOne.name.value;
        expect(eq(sinkBulk.sample_rate, 18.0f)) << sinkBulk.name.value;
        expect(eq(sinkOne.sample_rate, 18.0f)) << sinkOne.name.value;

        // The parameters that are changed via Tag are not stored
        expect(eq(src.settings().getNStoredParameters(), 1UZ)) << src.name.value;
        expect(eq(monitorBulk.settings().getNStoredParameters(), 1UZ)) << monitorBulk.name.value;
        expect(eq(monitorOne.settings().getNStoredParameters(), 1UZ)) << monitorOne.name.value;
        expect(eq(sinkBulk.settings().getNStoredParameters(), 1UZ)) << sinkBulk.name.value;
        expect(eq(sinkOne.settings().getNStoredParameters(), 1UZ)) << sinkOne.name.value;

        expect(eq(src._tags.size(), 12UZ)) << src.name.value;
        expect(eq(monitorBulk._tags.size(), 12UZ)) << monitorBulk.name.value;
        expect(eq(monitorOne._tags.size(), 12UZ)) << monitorOne.name.value;
        expect(eq(sinkBulk._tags.size(), 12UZ)) << sinkBulk.name.value;
        expect(eq(sinkOne._tags.size(), 12UZ)) << sinkOne.name.value;

        auto testStored = [&](BlockLike auto& block) {
            const auto& stored = block.settings().getStoredAll();
            auto        it     = stored.find("");
            expect(it != stored.end()) << block.name.value; // empty string is default context
            const auto& vec = it->second;
            expect(eq(vec.size(), 1UZ)) << block.name.value;              // no stored parameters were added via Tag
            expect(eq(vec[0].settings.size(), 14UZ)) << block.name.value; // always store all parameters

            expect(eq(gr::test::getValueOrFail<float>(vec[0].settings.find_value(gr::tag::kSampleRate.shortKey()).value()), 1000.f)); // Parameters changed via Tag are not changed in the storedParameters

            const auto& autoUpdate = block.settings().autoUpdateParameters();
            expect(eq(autoUpdate.size(), 7UZ)) << block.name.value;
            expect(eq(std::ranges::contains(autoUpdate, "name"sv), false)) << block.name.value;
            expect(eq(std::ranges::contains(autoUpdate, "n_samples_expected"sv), false)) << block.name.value;
            expect(eq(std::ranges::contains(autoUpdate, "verbose_console"sv), false)) << block.name.value;
        };
        testStored(monitorBulk);
        testStored(monitorOne);
        testStored(sinkBulk);
        testStored(sinkOne);
    };

    "CtxSettings context type is std::string"_test = [&] {
        Graph      testGraph;
        auto&      block    = testGraph.emplaceBlock<SettingsChangeRecorder<int>>({{"scaling_factor", 1}});
        auto       settings = CtxSettings(block);
        const auto timeNow  = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());

        const auto ctxStr = SettingsCtx(timeNow, "String context");
        expect(settings.set({{"scaling_factor", 1}}, ctxStr).empty()) << "successful set returns empty map";

        const auto ctxFromInt = SettingsCtx(timeNow, std::format("{}", 1));
        expect(settings.set({{"scaling_factor", 2}}, ctxFromInt).empty()) << "successful set returns empty map";

        static_assert(!std::is_constructible_v<SettingsCtx, std::uint64_t, int>);
        static_assert(!std::is_constructible_v<SettingsCtx, std::uint64_t, float>);
        static_assert(!std::is_constructible_v<SettingsCtx, std::uint64_t, double>);
    };

    "settings forwarded after saveGrc"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<Source<float>>({{"sample_rate", 42.f}});
        auto& sink = testGraph.emplaceBlock<Sink<float>>();
        expect(testGraph.connect<"out", "in">(src, sink).has_value());
        std::ignore = saveGrc(testGraph);

        gr::scheduler::Simple sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());
        expect(eq(sink.sample_rate, 42.f));
    };

    // TODO enable this when load_grc works in emscripten (not relying on plugins here)
#ifndef NOPLUGINS
    "Property auto-forwarding with GRC-loaded graph"_test = [&] {
        constexpr std::string_view grc = R"(
blocks:
  - id: gr::setting_test::Source<float64>
    parameters:
      name: source
      n_samples_max: !!uint32 100
      sample_rate: !!float32 123456
  - id: gr::testing::SettingsChangeRecorder<float64>
    parameters:
      name: test_block
      test_enum_setting: TEST_STATE3 # check setting enum via strings
      annotated_test_enum_setting: TEST_STATE2 # check setting enum via strings
  - id: gr::setting_test::Sink<float64>
    parameters:
      name: sink
connections:
  - [source, 0, test_block, 0]
  - [test_block, 0, sink, 0]
)";
        BlockRegistry              registry;
        expect(registry.insert<Source<double>>().has_value());
        expect(registry.insert<SettingsChangeRecorder<double>>().has_value());
        expect(registry.insert<Sink<double>>().has_value());
        auto graph = loadGrc(std::string(grc), registry);
        expect(graph.has_value()) << [&] { return std::format("GRC loading failed: {}", graph.error()); } << fatal;
        gr::scheduler::Simple<> sched;
        if (auto ret = sched.exchange(std::move(*graph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());
        gr::graph::forEachBlock<gr::block::Category::NormalBlock>(sched.graph(), [](std::shared_ptr<BlockModel> block) { //
            expect(eq(gr::test::getValueOrFail<float>(*block->settings().get(gr::tag::kSampleRate.shortKey())), 123456.f)) << std::format("sample_rate forwarded to {}", block->name());
        });
    };
#endif
};

namespace gr::pmr_test {

template<typename T>
struct PmrSettingsBlock : gr::Block<PmrSettingsBlock<T>> {
    using Description = gr::Doc<"block with std::pmr:: settings fields">;
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    gr::Annotated<std::pmr::string, "signal name">         signal_name;
    gr::Annotated<std::pmr::vector<float>, "coefficients"> coefficients;
    gr::Annotated<std::string, "label">                    label   = "default";
    gr::Annotated<std::vector<float>, "weights">           weights = std::vector<float>{1.f, 2.f};

    GR_MAKE_REFLECTABLE(PmrSettingsBlock, in, out, signal_name, coefficients, label, weights);

    [[nodiscard]] constexpr T processOne(T x) const noexcept { return x; }
};

template<typename T>
struct TensorSettingsBlock : gr::Block<TensorSettingsBlock<T>> {
    using Description = gr::Doc<"block with a rank-2 tensor setting">;
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    gr::Annotated<gr::Tensor<double>, "positions"> positions = gr::Tensor<double>(std::array<std::size_t, 2>{1UZ, 3UZ}, std::vector<double>{0, 0, 0});
    gr::Annotated<float, "gain">                   gain      = 1.f;

    GR_MAKE_REFLECTABLE(TensorSettingsBlock, in, out, positions, gain);

    [[nodiscard]] constexpr T processOne(T x) const noexcept { return x; }
};

} // namespace gr::pmr_test

const boost::ut::suite<"PMR settings"> _pmrSettings = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;
    using namespace std::string_literals;

    "pmr::string block setting round-trips through property_map"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}});
        auto& blk  = testGraph.emplaceBlock<pmr_test::PmrSettingsBlock<float>>({{"signal_name", "test_signal"}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        expect(testGraph.connect<"out", "in">(src, blk).has_value());
        expect(testGraph.connect<"out", "in">(blk, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(std::string_view(blk.signal_name), "test_signal"sv)) << "pmr::string field must be set from property_map";
    };

    "a rank-2 tensor setting keeps its extents through set, get and resetDefaults"_test = [] {
        pmr_test::TensorSettingsBlock<float> blk;
        blk.init(std::make_shared<gr::Sequence>());
        const Tensor<double> positions(std::array<std::size_t, 2>{2UZ, 3UZ}, std::vector<double>{0, 0, 0, 1, 0, 0});
        expect(blk.settings().set({{"positions", positions}, {"gain", 2.f}}).empty()) << "set() must succeed";
        expect(blk.settings().activateContext() != std::nullopt);
        std::ignore = blk.settings().applyStagedParameters();
        expect(eq(blk.positions.value.rank(), 2UZ) && eq(blk.positions.value.extent(0UZ), 2UZ) && eq(blk.positions.value.extent(1UZ), 3UZ));
        expect(eq(blk.positions.value[1UZ, 0UZ], 1.0));
        const auto stored = blk.settings().get("positions");
        expect(fatal(stored.has_value()));
        const auto reported = stored->value_or<Tensor<double>>(Tensor<double>{});
        expect(eq(reported.rank(), 2UZ) && eq(reported.extent(0UZ), 2UZ) && eq(reported.extent(1UZ), 3UZ));
        blk.settings().resetDefaults();
        expect(eq(blk.gain.value, 1.f)) << "the scalar default again";
        expect(eq(blk.positions.value.rank(), 2UZ)) << "rank after reset";
        expect(eq(blk.positions.value.extent(0UZ), 1UZ)) << "the default [1,3] again, extents" << blk.positions.value.extent(0UZ) << blk.positions.value.extent(1UZ);
    };

    "pmr::vector<float> block setting round-trips"_test = [] {
        pmr_test::PmrSettingsBlock<float> blk;
        blk.init(std::make_shared<gr::Sequence>());

        Tensor<float> t(extents_from, {3UZ});
        t[0] = 1.f;
        t[1] = 2.f;
        t[2] = 3.f;

        property_map params;
        params["coefficients"] = std::move(t);
        expect(blk.settings().setStaged(params).empty()) << "setStaged() must succeed";
        std::ignore = blk.settings().applyStagedParameters();

        expect(eq(blk.coefficients.value.size(), 3UZ)) << "pmr::vector must have 3 elements";
        expect(eq(blk.coefficients.value[0], 1.f));
        expect(eq(blk.coefficients.value[2], 3.f));

        auto stored = blk.settings().get();
        expect(stored.contains("coefficients")) << "pmr::vector field in get()";
    };

    "std::string block setting backward compatibility"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(10)}, {"verbose_console", false}});
        auto& blk  = testGraph.emplaceBlock<pmr_test::PmrSettingsBlock<float>>({{"label", "hello"}});
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        expect(testGraph.connect<"out", "in">(src, blk).has_value());
        expect(testGraph.connect<"out", "in">(blk, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(std::string_view(blk.label), "hello"sv)) << "std::string field must still work";
    };

    "settings get() returns both pmr and non-pmr fields"_test = [] {
        pmr_test::PmrSettingsBlock<float> blk;
        blk.init(std::make_shared<gr::Sequence>());

        property_map params;
        params["signal_name"] = std::pmr::string("from_map");
        params["label"]       = std::string("also_set");
        expect(blk.settings().set(params).empty());
        std::ignore = blk.settings().applyStagedParameters();

        auto allSettings = blk.settings().get();
        expect(allSettings.contains("signal_name")) << "pmr::string field must appear in get()";
        expect(allSettings.contains("label")) << "std::string field must appear in get()";
    };

    "auto-update consistent for short and prefixed tag keys"_test = [] {
        using gr::setting_test::Source;
        const auto observe = [](std::string_view rateKey) {
            Graph testGraph;
            auto& src = testGraph.emplaceBlock<Source<float>>({{gr::tag::kSampleRate.shortKey(), 100.f}, {"n_samples_max", gr::Size_t{1024}}});
            src.settings().setChanged(false);
            property_map tagMap;
            tagMap.insert_or_assign(rateKey, 200.f);
            src.settings().autoUpdate(tagMap);
            return std::pair{src.settings().stagedParameters().size(), src.settings().changed()};
        };
        const auto shortObs    = observe(gr::tag::kSampleRate.shortKey());
        const auto prefixedObs = observe(gr::tag::kSampleRate.key());
        expect(eq(shortObs.first, prefixedObs.first)) << std::format("stagedParameters().size() differs: short={} vs prefixed={}", shortObs.first, prefixedObs.first);
        expect(shortObs.second == prefixedObs.second) << std::format("changed() differs: short={} vs prefixed={}", shortObs.second, prefixedObs.second);
    };

    "rebindFieldsTo migrates pmr fields to new resource"_test = [] {
        std::array<std::byte, 65536>        buf{};
        std::pmr::monotonic_buffer_resource targetMr(buf.data(), buf.size());

        pmr_test::PmrSettingsBlock<float> blk;
        blk.init(std::make_shared<gr::Sequence>());

        blk.signal_name.value  = std::pmr::string("test_signal");
        blk.coefficients.value = std::pmr::vector<float>{1.f, 2.f, 3.f};

        expect(blk.signal_name.value.get_allocator().resource() == std::pmr::get_default_resource());
        expect(blk.coefficients.value.get_allocator().resource() == std::pmr::get_default_resource());

        blk.rebindFieldsTo(&targetMr);

        expect(blk.resource() == &targetMr) << "block resource must be rebound";
        expect(blk.signal_name.value.get_allocator().resource() == &targetMr) << "pmr::string field must be rebound";
        expect(blk.coefficients.value.get_allocator().resource() == &targetMr) << "pmr::vector field must be rebound";
        expect(eq(std::string_view(blk.signal_name), "test_signal"sv)) << "data preserved after rebind";
        expect(eq(blk.coefficients.value.size(), 3UZ)) << "vector size preserved";
        expect(eq(blk.coefficients.value[2], 3.f)) << "vector data preserved";
    };

    "moving a rebound block keeps its resource"_test = [] {
        std::array<std::byte, 65536>        buf{};
        std::pmr::monotonic_buffer_resource targetMr(buf.data(), buf.size());

        pmr_test::PmrSettingsBlock<float> blk;
        blk.init(std::make_shared<gr::Sequence>());
        blk.coefficients.value = std::pmr::vector<float>{1.f, 2.f, 3.f};
        blk.rebindFieldsTo(&targetMr);

        const float* seated = blk.coefficients.value.data();

        pmr_test::PmrSettingsBlock<float> moved{std::move(blk)};

        expect(moved.resource() == &targetMr) << "the block must not silently revert to the default resource";
        expect(moved.coefficients.value.get_allocator().resource() == &targetMr) << "moved pmr field keeps its resource";
        expect(moved.coefficients.value.data() == seated) << "move adopts the allocation rather than reallocating";
        expect(eq(moved.coefficients.value[2], 3.f)) << "vector data preserved across the move";
    };

    "rebindUserFieldsTo leaves base fields on the original resource"_test = [] {
        std::array<std::byte, 65536>        buf{};
        std::pmr::monotonic_buffer_resource targetMr(buf.data(), buf.size());

        pmr_test::PmrSettingsBlock<float> blk;
        blk.init(std::make_shared<gr::Sequence>());
        blk.coefficients.value = std::pmr::vector<float>{1.f, 2.f, 3.f};

        expect(blk.coefficients.value.get_allocator().resource() == std::pmr::get_default_resource());
        expect(blk.ui_constraints.value.resource() == std::pmr::get_default_resource());

        blk.rebindUserFieldsTo(&targetMr);

        expect(blk.coefficients.value.get_allocator().resource() == &targetMr) << "user pmr::vector field must be rebound";
        expect(eq(blk.coefficients.value.size(), 3UZ)) << "vector size preserved";
        expect(eq(blk.coefficients.value[2], 3.f)) << "vector data preserved";

        expect(blk.ui_constraints.value.resource() == std::pmr::get_default_resource()) << "base pmr field (ui_constraints) must stay on the original resource";
        expect(blk.resource() == &targetMr) << "the block records where its own fields now live";
    };
};

namespace {
/// reflected so the member travels with the block, underscored so it is off the settings surface
template<typename T>
struct BlockWithPrivateMirroredState : public gr::Block<BlockWithPrivateMirroredState<T>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out{};

    gr::Annotated<T, "gain"> gain          = T(1);
    T                        _derivedScale = T(1);

    GR_MAKE_REFLECTABLE(BlockWithPrivateMirroredState, in, out, gain, _derivedScale);

    [[nodiscard]] constexpr T processOne(T value) const noexcept { return value * _derivedScale; }

    void settingsChanged(const gr::property_map& /*old*/, const gr::property_map& /*new*/) { _derivedScale = gain * T(2); }
};
} // namespace

const boost::ut::suite<"an underscored reflected member is private"> _underscoredMembersArePrivate = [] {
    using namespace boost::ut;

    "it is not offered as a settable parameter"_test = [] {
        const auto writable = gr::CtxSettings<BlockWithPrivateMirroredState<float>>::settingRows() | std::views::transform(&gr::CtxSettingsBase::SettingRow::name) | std::ranges::to<std::vector>();
        expect(std::ranges::contains(writable, std::string_view{"gain"})) << "an ordinary setting is still writable";
        expect(!std::ranges::contains(writable, std::string_view{"_derivedScale"})) << "an underscored member must not appear in the settings surface";
    };

    "setting it is rejected rather than silently applied"_test = [] {
        BlockWithPrivateMirroredState<float> block;
        const auto                           rejected = block.settings().set({{"_derivedScale", 42.f}});
        expect(rejected.contains("_derivedScale")) << "the key must come back unapplied";
        expect(eq(block._derivedScale, 1.f)) << "and the member must be untouched";
    };

    "it is not reported among the block's parameters"_test = [] {
        BlockWithPrivateMirroredState<float> block;
        std::ignore = block.settings().set({{"gain", 3.f}});
        std::ignore = block.settings().applyStagedParameters();

        const gr::property_map reported = block.settings().get();
        expect(reported.contains("gain")) << "an ordinary setting is reported";
        expect(!reported.contains("_derivedScale")) << "an underscored member is not, or it would look settable";
    };
};

const boost::ut::suite<"a setting named like a canonical tag key"> _canonicalSettingTypes = [] {
    using namespace boost::ut;
    using gr::tag::hasCanonicalSettingType;
    "holds the tag's value type or a std::vector of it"_test = [] {
        static_assert(hasCanonicalSettingType<float>("sample_rate"));
        static_assert(hasCanonicalSettingType<std::pmr::string>("signal_name"));
        static_assert(hasCanonicalSettingType<gr::property_map>("trigger_meta_info"));
        static_assert(hasCanonicalSettingType<double>("frequency"));
        static_assert(hasCanonicalSettingType<std::vector<double>>("frequency"));
    };
    "of another type is rejected"_test = [] {
        static_assert(!hasCanonicalSettingType<float>("frequency"));
        static_assert(!hasCanonicalSettingType<std::string>("signal_name"));
        static_assert(!hasCanonicalSettingType<std::vector<float>>("frequency"));
        static_assert(!hasCanonicalSettingType<std::vector<std::string>>("sample_rate"));
    };
    "is not constrained when the name is not a canonical key"_test = [] {
        static_assert(hasCanonicalSettingType<float>("gain"));
        static_assert(hasCanonicalSettingType<std::string>("sample rate"));
        static_assert(hasCanonicalSettingType<std::vector<int>>("coefficients"));
    };
};

namespace {
enum class Shape { Square, Triangle };

struct BlockRefusingTogether : gr::Block<BlockRefusingTogether> {
    gr::PortIn<float>  in{};
    gr::PortOut<float> out{};

    gr::Annotated<float, "gain">                               gain        = 1.f;
    Shape                                                      shape       = Shape::Square;
    gr::Annotated<std::vector<float>, "taps">                  taps        = std::vector<float>{1.f};
    gr::Annotated<std::string, "label">                        label       = "first";
    gr::Annotated<float, "sample_rate", gr::Limits<1.f, 1e6f>> sample_rate = 1000.f;
    bool                                                       accept      = true;

    GR_MAKE_REFLECTABLE(BlockRefusingTogether, in, out, gain, shape, taps, label, sample_rate, accept);

    [[nodiscard]] constexpr float processOne(float value) const noexcept { return value; }

    std::expected<void, gr::Error> settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& /*newSettings*/, gr::property_map& forwardSettings) {
        forwardSettings.insert_or_assign("gain", gain.value);
        if (!accept) {
            return std::unexpected(gr::Error("accept is false"));
        }
        return {};
    }
};

struct BlockRefusingReset : gr::Block<BlockRefusingReset> {
    gr::PortIn<float>  in{};
    gr::PortOut<float> out{};

    gr::Annotated<float, "gain"> gain = 1.f;

    GR_MAKE_REFLECTABLE(BlockRefusingReset, in, out, gain);

    [[nodiscard]] constexpr float processOne(float value) const noexcept { return value; }

    std::expected<void, gr::Error> reset() { return std::unexpected(gr::Error("cannot reset while armed")); }
};
struct BlockCountingItself : gr::Block<BlockCountingItself> {
    gr::PortIn<float>  in{};
    gr::PortOut<float> out{};

    gr::Annotated<gr::Size_t, "n_seen"> n_seen = 0U;

    GR_MAKE_REFLECTABLE(BlockCountingItself, in, out, n_seen);

    [[nodiscard]] float processOne(float value) noexcept {
        ++n_seen.value;
        return value;
    }
};
} // namespace

const boost::ut::suite<"settingsChanged refusal"> _settingsChangedRefusal = [] {
    using namespace boost::ut;
    using namespace gr;

    "puts back every setting a refused change named, enum, vector and string included, and no other, and sends one notice"_test = [] {
        BlockRefusingTogether block;
        gr::MsgPortIn         errors;
        expect(block.msgOut.connect(errors).has_value()) << fatal;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();
        expect(gr::testing::applySettings(block, {{"gain", 3.f}}).empty());
        expect(eq(block.gain.value, 3.f)) << "an accepted change" << fatal;

        expect(gr::testing::applySettings(block, {{"shape", "Triangle"}, {"taps", std::vector<float>{1.f, 2.f, 3.f}}, {"label", "second"}, {"accept", false}}).empty());
        expect(block.shape == Shape::Square) << "an enum stored by name";
        expect(block.taps.value == std::vector<float>{1.f}) << "a vector";
        expect(eq(block.label.value, std::string("first"))) << "a string";
        expect(block.accept) << "the setting that caused the refusal";
        expect(eq(block.gain.value, 3.f)) << "a setting the refused change did not name keeps its value";

        const std::vector<gr::Message> messages = gr::testing::consumeAllReplyMessages(errors);
        expect(eq(messages.size(), 1UZ)) << "one notice" << fatal;
        expect(eq(gr::message::endpoint(messages[0]), std::string("settings")));
        expect(gr::message::data(messages[0]).has_value()) << "a notice: an Error stops the graph under block_error_policy = stopGraph" << fatal;
        expect(eq(gr::message::data(messages[0])->value_or<std::string>(gr::message::key::kWarning, std::string()), std::string("accept is false; keeping the previous settings")));
    };

    "a refusal made before the block starts reaches its client once it starts, and only then"_test = [] {
        BlockRefusingTogether block;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();
        expect(gr::testing::applySettings(block, {{"label", "second"}, {"accept", false}}).empty()) << "refused while msgOut is not yet connected";
        gr::MsgPortIn notices;
        expect(block.msgOut.connect(notices).has_value()) << fatal;
        expect(gr::testing::consumeAllReplyMessages(notices).empty()) << "nothing is sent before the block starts";
        expect(block.changeStateTo(gr::lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(block.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
        const std::vector<gr::Message> messages = gr::testing::consumeAllReplyMessages(notices);
        expect(eq(messages.size(), 1UZ)) << "one notice once running" << fatal;
        expect(eq(gr::message::data(messages[0])->value_or<std::string>(gr::message::key::kWarning, std::string()), std::string("accept is false; keeping the previous settings")));
    };

    "a running block whose message port is not connected keeps no refusal"_test = [] {
        BlockRefusingTogether block;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();
        expect(block.changeStateTo(gr::lifecycle::State::INITIALISED).has_value()) << fatal;
        expect(block.changeStateTo(gr::lifecycle::State::RUNNING).has_value()) << fatal;
        expect(gr::testing::applySettings(block, {{"accept", false}}).empty());
        expect(block._refusalsBeforeStart.empty()) << "only logged: nobody will ever start it to send this";
    };

    "a settings Get returns the value a block wrote itself since the last apply"_test = [] {
        BlockCountingItself block;
        gr::MsgPortOut      toBlock;
        gr::MsgPortIn       replies;
        expect(toBlock.connect(block.msgIn).has_value()) << fatal;
        expect(block.msgOut.connect(replies).has_value()) << fatal;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();
        for (std::size_t i = 0UZ; i < 3UZ; ++i) {
            std::ignore = block.processOne(1.f);
        }
        gr::emit<gr::message::Command::Get>(toBlock, gr::property_map{}, {.endpoint = gr::block::property::kSetting, .serviceName = block.unique_name});
        block.processScheduledMessages();
        const std::vector<gr::Message> messages = gr::testing::consumeAllReplyMessages(replies);
        expect(eq(messages.size(), 1UZ)) << "one reply" << fatal;
        expect(eq(gr::message::data(messages[0]).value_or(gr::ValueMapView{}).value_or<gr::Size_t>("n_seen", 0U), gr::Size_t{3U})) << "three samples counted since the apply, not the 0 it applied";
    };

    "the stored set holds what was put back, so the next activation does not refuse again"_test = [] {
        BlockRefusingTogether block;
        gr::MsgPortIn         notices;
        expect(block.msgOut.connect(notices).has_value()) << fatal;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();

        expect(gr::testing::applySettings(block, {{"label", "second"}, {"accept", false}}).empty());
        expect(block.settings().getStored("accept").value_or(gr::pmt::Value{}).value_or(false)) << "the refusing value is not stored";
        std::ignore = block.settings().activateContext();
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.label.value, std::string("first")));
        expect(eq(gr::testing::consumeAllReplyMessages(notices).size(), 1UZ)) << "the refusal, once";
    };

    "a value outside its limits and a refused change in one set leave every value in use"_test = [] {
        BlockRefusingTogether block;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();

        expect(block.settings().set({{"sample_rate", -1.f}, {"label", "second"}, {"accept", false}}).empty());
        std::ignore       = block.settings().activateContext();
        const auto result = block.settings().applyStagedParameters();
        expect(result.refusedParameters.contains("sample_rate")) << "outside its limits";
        expect(result.appliedParameters.empty()) << "what passed the limits was put back";
        expect(eq(block.sample_rate.value, 1000.f));
        expect(eq(block.label.value, std::string("first")));
        expect(block.accept);
    };

    "a refused change forwards none of its keys, an accepted one forwards them"_test = [] {
        BlockRefusingTogether block;
        block.settings().init();
        std::ignore = block.settings().applyStagedParameters();

        std::ignore        = block.settings().set({{"sample_rate", 0.f}, {"gain", 2.f}, {"accept", false}});
        std::ignore        = block.settings().activateContext();
        const auto refused = block.settings().applyStagedParameters();
        expect(refused.forwardParameters.empty()) << "neither the out-of-limits sample_rate nor the gain settingsChanged added";
        expect(eq(block.sample_rate.value, 1000.f));

        expect(block.settings().set({{"sample_rate", 2000.f}}).empty());
        std::ignore         = block.settings().activateContext();
        const auto accepted = block.settings().applyStagedParameters();
        expect(accepted.forwardParameters.contains("sample_rate"));
        expect(accepted.forwardParameters.contains("gain"));
        expect(eq(block.sample_rate.value, 2000.f));
    };

    "a change refused at construction leaves the defaults in use"_test = [] {
        Graph                  testGraph;
        BlockRefusingTogether& block = testGraph.emplaceBlock<BlockRefusingTogether>({{"label", "second"}, {"accept", false}});
        std::ignore                  = block.settings().applyStagedParameters();
        expect(eq(block.label.value, std::string("first")));
        expect(block.accept);
    };

    "a context whose change is refused keeps the values in use, and a later context applies its own"_test = [] {
        using namespace std::string_literals;
        Graph                  testGraph;
        BlockRefusingTogether& block = testGraph.emplaceBlock<BlockRefusingTogether>();
        std::ignore                  = block.settings().applyStagedParameters();

        const auto        now = std::chrono::system_clock::now();
        const SettingsCtx refusedCtx{gr::settings::convertTimePointToUint64Ns(now + std::chrono::hours(1)), "test-context"};
        const SettingsCtx acceptedCtx{gr::settings::convertTimePointToUint64Ns(now + std::chrono::hours(2)), "test-context"};
        expect(block.settings().set({{"label", "second"}, {"accept", false}}, refusedCtx).empty());
        expect(block.settings().set({{"label", "third"}}, acceptedCtx).empty());

        block.settings().autoUpdate(property_map{tag::kContext("test-context"s), tag::kTriggerTime(refusedCtx.time)});
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.label.value, "first"s));

        block.settings().autoUpdate(property_map{tag::kContext("test-context"s), tag::kTriggerTime(acceptedCtx.time)});
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.label.value, "third"s));
    };

    "a sample_rate a refused change named keeps following the stream"_test = [] {
        Graph                  testGraph;
        BlockRefusingTogether& block = testGraph.emplaceBlock<BlockRefusingTogether>();
        std::ignore                  = block.settings().applyStagedParameters();

        expect(gr::testing::applySettings(block, {{"sample_rate", 2000.f}, {"accept", false}}).empty());
        expect(eq(block.sample_rate.value, 1000.f)) << fatal;
        block.settings().autoUpdate(property_map{tag::kSampleRate(3000.f)});
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.sample_rate.value, 3000.f)) << "the refused set did not pin it";
    };

    "a sample_rate staged by one set and refused together with a later set keeps following the stream"_test = [] {
        Graph                  testGraph;
        BlockRefusingTogether& block = testGraph.emplaceBlock<BlockRefusingTogether>();
        std::ignore                  = block.settings().applyStagedParameters();

        expect(block.settings().set({{"sample_rate", 2000.f}}).empty());
        expect(block.settings().set({{"accept", false}}).empty());
        std::ignore = block.settings().activateContext();
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.sample_rate.value, 1000.f)) << fatal;
        block.settings().autoUpdate(property_map{tag::kSampleRate(3000.f)});
        std::ignore = block.settings().applyStagedParameters();
        expect(eq(block.sample_rate.value, 3000.f)) << "neither set pinned it";
    };

    "a reset() that refuses reset_defaults is reported and puts the block into ERROR"_test = [] {
        Graph               testGraph;
        BlockRefusingReset& block = testGraph.emplaceBlock<BlockRefusingReset>();
        gr::MsgPortIn       errors;
        expect(block.msgOut.connect(errors).has_value()) << fatal;
        std::ignore = block.settings().applyStagedParameters();

        expect(block.settings().setStaged(property_map{{std::string(gr::tag::kResetDefaults.shortKey()), true}}).empty());
        std::ignore = block.settings().applyStagedParameters();
        expect(block.state() == gr::lifecycle::State::ERROR);
        const std::vector<gr::Message> messages = gr::testing::consumeAllReplyMessages(errors);
        expect(eq(messages.size(), 1UZ)) << fatal;
        expect(eq(gr::message::endpoint(messages[0]), std::string("reset()")));
        expect(!gr::message::data(messages[0]).has_value()) << fatal;
        expect(gr::message::data(messages[0]).error().message.contains("cannot reset while armed"));
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
