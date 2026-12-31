#include <gnuradio-4.0/basic/StridedWindow.hpp>

#include <boost/ut.hpp>
#include <gnuradio-4.0/fourier/fft.hpp>
#include <gnuradio-4.0/test/GraphFixture.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

using namespace boost::ut;
using namespace gr::basic;

struct CallAtSample : gr::Block<CallAtSample> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(CallAtSample, in, out);

    float                 sample = 0.f;
    std::function<void()> call;

    [[nodiscard]] float processOne(float x) {
        if (x == sample) {
            call();
        }
        return x;
    }
};

const suite<"StridedWindow"> stridedWindowTests = [] {
    "windows start a stride apart and keep the rate their samples were taken at"_test = [](gr::Size_t stride) {
        using enum gr::testing::ProcessFunction;
        constexpr gr::Size_t        kWindow = 4U;
        gr::testing::GraphFixture<> graph;
        auto&                       source = graph.emplace<gr::testing::TagSource<float, USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{40U}}, {"mark_tag", false}}); // a ramp: each sample is its index
        source._tags                       = {{0UZ, {{std::string(gr::tag::kSampleRate.key()), 1000.f}}}};
        auto& window                       = graph.emplace<StridedWindow<float>>({{"input_chunk_size", kWindow}, {"output_chunk_size", kWindow}, {"stride", stride}});
        auto& sink                         = graph.emplace<gr::testing::TagSink<float, USE_PROCESS_BULK>>();
        expect(graph.graph.connect<"out", "in">(source, window).has_value());
        expect(graph.graph.connect<"out", "in">(window, sink).has_value());
        expect(graph.run().has_value() >> fatal);
        const std::vector<float> samples(sink._samples.begin(), sink._samples.end());
        expect(ge(samples.size(), std::size_t{2U * kWindow}) >> fatal);
        expect(eq(samples[0], 0.f) and eq(samples[kWindow - 1U], static_cast<float>(kWindow - 1U)));
        expect(eq(samples[kWindow], static_cast<float>(stride))) << "the second window's first sample";
        expect(eq(sink.sample_rate.value, 1000.f)) << "the spacing within a window";
    } | std::vector<gr::Size_t>{2U, 4U, 10U};

    "an FFT behind it follows a new window size, every spectrum covering one whole window"_test = [](gr::Size_t newSize) {
        using enum gr::testing::ProcessFunction;
        constexpr gr::Size_t        kStride = 20000U;
        gr::testing::GraphFixture<> graph;
        auto&                       source   = graph.emplace<gr::testing::TagSource<float, USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t{400000U}}, {"mark_tag", false}}); // a ramp: each sample is its index
        auto&                       halfTime = graph.emplace<CallAtSample>();
        auto&                       window   = graph.emplace<StridedWindow<float>>({{"input_chunk_size", gr::Size_t{8192U}}, {"stride", kStride}});
        auto&                       fft      = graph.emplace<gr::blocks::fft::FFT<float, gr::DataSet<float>>>({{"window", "None"}});
        auto&                       sink     = graph.emplace<gr::testing::TagSink<gr::DataSet<float>, USE_PROCESS_BULK>>();
        halfTime.sample                      = 200000.f;
        halfTime.call                        = [&window, newSize] { expect(window.settings().setStaged({{"input_chunk_size", newSize}}).empty()); };
        expect(graph.graph.connect<"out", "in">(source, halfTime).has_value());
        expect(graph.graph.connect<"out", "in">(halfTime, window).has_value());
        expect(graph.graph.connect<"out", "in">(window, fft).has_value());
        expect(graph.graph.connect<"out", "in">(fft, sink).has_value());
        expect(graph.run().has_value() >> fatal);
        expect(eq(sink._samples.size(), 20UZ) >> fatal);
        const auto binsOf = [](const gr::DataSet<float>& spectrum) { return spectrum.signalValues(0UZ).size(); };
        expect(eq(binsOf(sink._samples.front()), 4097UZ) and eq(binsOf(sink._samples.back()), newSize / 2UZ + 1UZ));
        for (std::size_t i = 0UZ; i < sink._samples.size(); ++i) {
            const float middle = static_cast<float>(binsOf(sink._samples[i])) - 1.5f; // of a window of 2 (bins - 1) samples
            expect(approx(sink._samples[i].signalValues(0UZ)[0] - middle, static_cast<float>(i * kStride), 1.f)) << "first sample of spectrum" << i;
        }
    } | std::vector<gr::Size_t>{2048U, 16384U};
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
