#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>
#include <optional>
#include <print>
#include <semaphore>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <boost/ut.hpp>

#include <format>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockMerging.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/Value.hpp>
#include <gnuradio-4.0/basic/ClockSource.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/test/AbortsWith.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

#include "message_utils.hpp"

#if !DISABLE_SIMD
namespace gr::test {
struct copy : public Block<copy> {
    PortIn<float>  in;
    PortOut<float> out;

    GR_MAKE_REFLECTABLE(copy, in, out);

public:
    template<meta::t_or_simd<float> V>
    [[nodiscard]] constexpr V processOne(const V& a) const noexcept {
        return a;
    }
};
} // namespace gr::test

namespace gr::test {
static_assert(traits::block::stream_input_port_types<copy>::size() == 1);
static_assert(std::same_as<traits::block::stream_return_type<copy>, float>);
static_assert(traits::block::can_processOne_scalar<copy>);
static_assert(traits::block::can_processOne_simd<copy>);
static_assert(traits::block::can_processOne_scalar<MergeByIndex<copy, 0, copy, 0>>);
static_assert(traits::block::can_processOne_simd<MergeByIndex<copy, 0, copy, 0>>);
static_assert(BlockLike<copy>);
static_assert(BlockLike<copy>);
static_assert(BlockLike<MergeByIndex<copy, 0, copy, 0>>);
static_assert(BlockLike<MergeByIndex<copy, 0, copy, 0>>);
} // namespace gr::test
#endif

template<typename T>
struct BlockSignaturesNone : public gr::Block<BlockSignaturesNone<T>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out{};

    GR_MAKE_REFLECTABLE(BlockSignaturesNone, in, out);
};
static_assert(!gr::HasRequiredProcessFunction<BlockSignaturesNone<float>>);

template<typename T>
struct BlockSignaturesVoid : public gr::Block<BlockSignaturesVoid<T>> {
    T value;

    GR_MAKE_REFLECTABLE(BlockSignaturesVoid, value);

    void processOne() {}
};
static_assert(gr::HasRequiredProcessFunction<BlockSignaturesVoid<float>>);

template<typename T>
struct BlockSignaturesVoid2 : public gr::Block<BlockSignaturesVoid2<T>> {
    T value;

    GR_MAKE_REFLECTABLE(BlockSignaturesVoid2, value);

    gr::work::Status processBulk() { return gr::work::Status::OK; }
};
static_assert(gr::HasRequiredProcessFunction<BlockSignaturesVoid2<float>>);

template<typename T>
struct BlockSignaturesProcessOne : public gr::Block<BlockSignaturesProcessOne<T>> {
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(BlockSignaturesProcessOne, in, out);

    T processOne(T) { return T(); }
};
static_assert(gr::HasRequiredProcessFunction<BlockSignaturesProcessOne<float>>);
static_assert(gr::HasProcessOneFunction<BlockSignaturesProcessOne<float>>);
static_assert(!gr::HasConstProcessOneFunction<BlockSignaturesProcessOne<float>>);
static_assert(!gr::HasProcessBulkFunction<BlockSignaturesProcessOne<float>>);

template<typename T>
struct BlockSignaturesProcessOneConst : public gr::Block<BlockSignaturesProcessOneConst<T>> {
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(BlockSignaturesProcessOneConst, in, out);

    T processOne(T) const { return T(); }
};
static_assert(gr::HasRequiredProcessFunction<BlockSignaturesProcessOneConst<float>>);
static_assert(gr::HasProcessOneFunction<BlockSignaturesProcessOneConst<float>>);
static_assert(gr::HasConstProcessOneFunction<BlockSignaturesProcessOneConst<float>>);
static_assert(!gr::HasProcessBulkFunction<BlockSignaturesProcessOneConst<float>>);

template<typename T>
struct BlockSignaturesTemplatedProcessOneConst : public gr::Block<BlockSignaturesTemplatedProcessOneConst<T>> {
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(BlockSignaturesTemplatedProcessOneConst, in, out);

    template<gr::meta::t_or_simd<T> V>
    [[nodiscard]] constexpr auto processOne(const V& /*input*/) const noexcept {
        return V();
    }
};
static_assert(gr::HasRequiredProcessFunction<BlockSignaturesTemplatedProcessOneConst<float>>);
static_assert(gr::HasProcessOneFunction<BlockSignaturesTemplatedProcessOneConst<float>>);
static_assert(gr::HasConstProcessOneFunction<BlockSignaturesTemplatedProcessOneConst<float>>);
static_assert(!gr::HasProcessBulkFunction<BlockSignaturesTemplatedProcessOneConst<float>>);

enum class ProcessBulkVariant { STD_STD, STD_STD_REF, STD_OUTPUT, STD_OUTPUT_REF, INPUT_STD, INPUT_STD_REF, INPUT_OUTPUT, INPUT_OUTPUT_REF };

template<typename T, ProcessBulkVariant processVariant>
struct BlockSignaturesProcessBulkSpan : public gr::Block<BlockSignaturesProcessBulkSpan<T, processVariant>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out{};

    GR_MAKE_REFLECTABLE(BlockSignaturesProcessBulkSpan, in, out);

    gr::work::Status processBulk(std::span<const T>, std::span<T>)
    requires(processVariant == ProcessBulkVariant::STD_STD)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(std::span<const T>&, std::span<T>&)
    requires(processVariant == ProcessBulkVariant::STD_STD_REF)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(std::span<const T>, gr::OutputSpanLike auto)
    requires(processVariant == ProcessBulkVariant::STD_OUTPUT)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(std::span<const T>&, gr::OutputSpanLike auto&)
    requires(processVariant == ProcessBulkVariant::STD_OUTPUT_REF)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(gr::InputSpanLike auto, std::span<T>)
    requires(processVariant == ProcessBulkVariant::INPUT_STD)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(gr::InputSpanLike auto&, std::span<T>&)
    requires(processVariant == ProcessBulkVariant::INPUT_STD_REF)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(gr::InputSpanLike auto, gr::OutputSpanLike auto)
    requires(processVariant == ProcessBulkVariant::INPUT_OUTPUT)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(gr::InputSpanLike auto&, gr::OutputSpanLike auto&)
    requires(processVariant == ProcessBulkVariant::INPUT_OUTPUT_REF)
    {
        return gr::work::Status::OK;
    }
};

static_assert(gr::HasRequiredProcessFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_STD>>);
static_assert(!gr::HasProcessOneFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_STD>>);
static_assert(!gr::HasConstProcessOneFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_STD>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_STD>>);

static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_STD_REF>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_OUTPUT>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_OUTPUT_REF>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::INPUT_STD>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::INPUT_STD_REF>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::INPUT_OUTPUT>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::INPUT_OUTPUT_REF>>);

// static_assert(gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_STD>, 0>);
static_assert(!gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkSpan<float, ProcessBulkVariant::STD_OUTPUT>, 0>);

enum class ProcessBulkTwoOutsVariant { STD_STD, OUTPUT_STD, OUTPUT_OUTPUT, STD_OUTPUT };

template<typename T, ProcessBulkTwoOutsVariant processVariant>
struct BlockSignaturesProcessBulkTwoOuts : public gr::Block<BlockSignaturesProcessBulkTwoOuts<T, processVariant>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out1{};
    gr::PortOut<T> out2{};

    GR_MAKE_REFLECTABLE(BlockSignaturesProcessBulkTwoOuts, in, out1, out2);

    gr::work::Status processBulk(std::span<const T>, std::span<T>, std::span<T>)
    requires(processVariant == ProcessBulkTwoOutsVariant::STD_STD)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(std::span<const T>, gr::OutputSpanLike auto, std::span<T>)
    requires(processVariant == ProcessBulkTwoOutsVariant::OUTPUT_STD)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(std::span<const T>, gr::OutputSpanLike auto, gr::OutputSpanLike auto)
    requires(processVariant == ProcessBulkTwoOutsVariant::OUTPUT_OUTPUT)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(std::span<const T>, std::span<T>, gr::OutputSpanLike auto)
    requires(processVariant == ProcessBulkTwoOutsVariant::STD_OUTPUT)
    {
        return gr::work::Status::OK;
    }
};

static_assert(gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::STD_STD>, 0>);
static_assert(gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::STD_STD>, 1>);
static_assert(!gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::OUTPUT_STD>, 0>);
static_assert(gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::OUTPUT_STD>, 1>);
static_assert(gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::STD_OUTPUT>, 0>);
static_assert(!gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::STD_OUTPUT>, 1>);
static_assert(!gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::OUTPUT_OUTPUT>, 0>);
static_assert(!gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::OUTPUT_OUTPUT>, 1>);
static_assert(!gr::traits::block::processBulk_requires_ith_output_as_span<BlockSignaturesProcessBulkTwoOuts<float, ProcessBulkTwoOutsVariant::STD_STD>, 2>); // out-of-range check

enum class ProcessBulkVectorVariant { STD_STD, STD_STD_REF, INPUT_STD, STD_OUTPUT, INPUT_OUTPUT, INPUT_OUTPUT_REF };

// a window slices samples. A collection body takes channels, so it must never be reachable through the per-window
// path -- were it, `data() + offset` would step over channels and hand the body a slice of the wrong thing.
template<typename TBlock>
concept TakesPlainSampleSpans = requires(TBlock& block, std::span<const float>& in, std::span<float>& out) { block.processBulk(in, out); };

template<typename T, ProcessBulkVectorVariant processVariant>
struct BlockSignaturesProcessBulkVector : public gr::Block<BlockSignaturesProcessBulkVector<T, processVariant>> {
    std::vector<gr::PortIn<T>>  inputs{};
    std::vector<gr::PortOut<T>> outputs{};

    GR_MAKE_REFLECTABLE(BlockSignaturesProcessBulkVector, inputs, outputs);

    gr::work::Status processBulk(std::span<std::span<const T>>, std::span<std::span<T>>)
    requires(processVariant == ProcessBulkVectorVariant::STD_STD)
    {
        return gr::work::Status::OK;
    }

    gr::work::Status processBulk(std::span<std::span<const T>>&, std::span<std::span<T>>&)
    requires(processVariant == ProcessBulkVectorVariant::STD_STD_REF)
    {
        return gr::work::Status::OK;
    }

    template<gr::InputSpanLike TInput>
    gr::work::Status processBulk(std::span<TInput>&, std::span<std::span<T>>&)
    requires(processVariant == ProcessBulkVectorVariant::INPUT_STD)
    {
        return gr::work::Status::OK;
    }

    template<gr::OutputSpanLike TOutput>
    gr::work::Status processBulk(std::span<std::span<const T>>&, std::span<TOutput>&)
    requires(processVariant == ProcessBulkVectorVariant::STD_OUTPUT)
    {
        return gr::work::Status::OK;
    }

    template<gr::InputSpanLike TInput, gr::OutputSpanLike TOutput>
    gr::work::Status processBulk(std::span<TInput>, std::span<TOutput>)
    requires(processVariant == ProcessBulkVectorVariant::INPUT_OUTPUT)
    {
        return gr::work::Status::OK;
    }

    template<gr::InputSpanLike TInput, gr::OutputSpanLike TOutput>
    gr::work::Status processBulk(std::span<TInput>&, std::span<TOutput>&)
    requires(processVariant == ProcessBulkVectorVariant::INPUT_OUTPUT_REF)
    {
        return gr::work::Status::OK;
    }
};

static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkVector<float, ProcessBulkVectorVariant::STD_STD>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkVector<float, ProcessBulkVectorVariant::STD_STD_REF>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkVector<float, ProcessBulkVectorVariant::INPUT_STD>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkVector<float, ProcessBulkVectorVariant::STD_OUTPUT>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkVector<float, ProcessBulkVectorVariant::INPUT_OUTPUT>>);
static_assert(gr::HasProcessBulkFunction<BlockSignaturesProcessBulkVector<float, ProcessBulkVectorVariant::INPUT_OUTPUT_REF>>);
static_assert(!TakesPlainSampleSpans<BlockSignaturesProcessBulkVector<float, ProcessBulkVectorVariant::STD_STD_REF>>, "a collection body must not be invocable with plain sample spans");

struct InvalidSettingBlock : gr::Block<InvalidSettingBlock> {
    std::tuple<int> tuple; // this type is not supported and should cause the checkBlockContracts<T>() to throw
                           //
    GR_MAKE_REFLECTABLE(InvalidSettingBlock, tuple);
};

struct MissingProcessSignature1 : gr::Block<MissingProcessSignature1> {
    gr::PortIn<int>    in;
    gr::PortOut<int>   out0;
    gr::PortOut<float> out1;

    GR_MAKE_REFLECTABLE(MissingProcessSignature1, in, out0, out1);
};

struct MissingProcessSignature2 : gr::Block<MissingProcessSignature2> {
    gr::PortIn<int>    in0;
    gr::PortIn<float>  in1;
    gr::PortOut<int>   out0;
    gr::PortOut<float> out1;

    GR_MAKE_REFLECTABLE(MissingProcessSignature2, in0, in1, out0, out1);
};

struct MissingProcessSignature3 : gr::Block<MissingProcessSignature3> {
    std::vector<gr::PortOut<float>>   outA;
    std::array<gr::PortOut<float>, 2> outB;

    template<gr::OutputSpanLike TOutputSpan2>
    gr::work::Status processBulk(std::span<std::vector<float>>&, std::span<TOutputSpan2>&) {
        return gr::work::Status::OK;
    }

    GR_MAKE_REFLECTABLE(MissingProcessSignature3, outA, outB);
};

struct ProcessStatus {
    std::size_t      n_inputs{0};
    std::size_t      n_outputs{0};
    std::size_t      process_counter{0};
    std::size_t      total_in{0};
    std::size_t      total_out{0};
    std::vector<int> in_vector{};
};

struct IntDecTestData {
    gr::Size_t  n_samples{};
    gr::Size_t  output_chunk_size{};
    gr::Size_t  input_chunk_size{};
    int         out_port_min{-1}; // -1 for not used
    int         out_port_max{-1}; // -1 for not used
    std::size_t exp_in{};
    std::size_t exp_out{};
    std::size_t exp_counter{};

    std::string to_string() const { return std::format("n_samples: {}, output_chunk_size: {}, input_chunk_size: {}, out_port_min: {}, out_port_max: {}, exp_in: {}, exp_out: {}, exp_counter: {}", n_samples, output_chunk_size, input_chunk_size, out_port_min, out_port_max, exp_in, exp_out, exp_counter); }
};

struct StrideTestData {
    gr::Size_t       n_samples{};
    gr::Size_t       output_chunk_size{1U};
    gr::Size_t       input_chunk_size{1U};
    gr::Size_t       stride{};
    int              in_port_min{-1}; // -1 for not used
    int              in_port_max{-1}; // -1 for not used
    std::size_t      exp_in{};
    std::size_t      exp_out{};
    std::size_t      exp_counter{};
    std::size_t      exp_total_in{0};
    std::size_t      exp_total_out{0};
    std::vector<int> exp_in_vector{};

    std::string to_string() const { return std::format("n_samples: {}, output_chunk_size: {}, input_chunk_size: {}, stride: {}, in_port_min: {}, in_port_max: {}, exp_in: {}, exp_out: {}, exp_counter: {}, exp_total_in: {}, exp_total_out: {}", n_samples, output_chunk_size, input_chunk_size, stride, in_port_min, in_port_max, exp_in, exp_out, exp_counter, exp_total_in, exp_total_out); }
};

template<typename T>
struct Resampler : public gr::Block<Resampler<T>, gr::Resampling<>, gr::Stride<>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out{};

    GR_MAKE_REFLECTABLE(Resampler, in, out);

    ProcessStatus status{};
    bool          write_to_vector{false};

    gr::work::Status processBulk(std::span<const T>& input, std::span<T>& output) noexcept {
        status.n_inputs  = input.size();
        status.n_outputs = output.size();
        status.process_counter++;
        status.total_in += input.size();
        status.total_out += output.size();
        if (write_to_vector) {
            status.in_vector.insert(status.in_vector.end(), input.begin(), input.end());
        }

        return gr::work::Status::OK;
    }
};

// This block is used to test different combination of Sync/Async input/output ports
template<typename T, bool isInputAsync, bool isOutputAsync>
struct SyncOrAsyncBlock : gr::Block<SyncOrAsyncBlock<T, isInputAsync, isOutputAsync>> {
    using InputPortType  = std::conditional_t<isInputAsync, gr::PortIn<T, gr::Async>, gr::PortIn<T>>;
    using OutputPortType = std::conditional_t<isOutputAsync, gr::PortOut<T, gr::Async>, gr::PortOut<T>>;
    InputPortType  in{};
    OutputPortType out{};

    GR_MAKE_REFLECTABLE(SyncOrAsyncBlock, in, out);

    gr::work::Status processBulk(gr::InputSpanLike auto& inSpan, gr::OutputSpanLike auto& outSpan) {
        const auto available = std::min(inSpan.size(), outSpan.size());
        if (available != 0) {
            std::copy(inSpan.begin(), std::next(inSpan.begin(), static_cast<std::ptrdiff_t>(available)), outSpan.begin());
        }
        outSpan.publish(available);
        boost::ut::expect(inSpan.tryConsume(available)) << "Samples were not consumed";
        return gr::work::Status::OK;
    }
};
static_assert(gr::HasProcessBulkFunction<SyncOrAsyncBlock<float, true, true>>);

template<typename T, bool isSideOptional>
struct SideChannelBlock : gr::Block<SideChannelBlock<T, isSideOptional>> {
    using SidePortType = std::conditional_t<isSideOptional, gr::PortIn<T, gr::Async, gr::Optional>, gr::PortIn<T, gr::Async>>;

    gr::PortIn<T>  in{};
    SidePortType   side_in{};
    gr::PortOut<T> out{};

    GR_MAKE_REFLECTABLE(SideChannelBlock, in, side_in, out);

    T _lastSideValue = T(0);

    gr::work::Status processBulk(gr::InputSpanLike auto& inSpan, gr::InputSpanLike auto& sideSpan, gr::OutputSpanLike auto& outSpan) {
        if (!sideSpan.empty()) {
            _lastSideValue = sideSpan[sideSpan.size() - 1UZ];
        }
        std::ignore          = sideSpan.consume(sideSpan.size());
        const auto available = std::min(inSpan.size(), outSpan.size());
        std::copy_n(inSpan.begin(), available, outSpan.begin());
        std::ignore = inSpan.consume(available);
        outSpan.publish(available);
        return gr::work::Status::OK;
    }
};
static_assert(gr::HasProcessBulkFunction<SideChannelBlock<float, true>>);

template<typename T, typename TMonitorPort>
struct MonitorBlock : gr::Block<MonitorBlock<T, TMonitorPort>, gr::Resampling<>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out{};
    TMonitorPort   monitor{};

    GR_MAKE_REFLECTABLE(MonitorBlock, in, out, monitor);

    bool _monitorShorterThanInput = false;

    [[nodiscard]] gr::work::Status processBulk(gr::InputViewLike auto& inSpan, gr::OutputViewLike auto& outSpan, gr::OutputViewLike auto& monitorSpan) noexcept {
        _monitorShorterThanInput = _monitorShorterThanInput || monitorSpan.size() < inSpan.size();
        std::ranges::copy(inSpan, outSpan.begin());
        return gr::work::Status::OK;
    }
};
static_assert(gr::HasProcessBulkFunction<MonitorBlock<float, gr::PortOut<float, gr::Optional>>>);
static_assert(gr::HasProcessBulkFunction<MonitorBlock<float, gr::EventPortOut>>);

template<typename T>
struct FiniteSource : gr::Block<FiniteSource<T>> {
    gr::PortOut<T> out{};

    T          value     = T(0);
    gr::Size_t n_samples = 0U; // 0 = emit nothing, only the end-of-stream tag

    GR_MAKE_REFLECTABLE(FiniteSource, out, value, n_samples);

    gr::Size_t _emitted = 0U;

    gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
        const std::size_t n = std::min(static_cast<std::size_t>(n_samples - _emitted), outSpan.size());
        std::ranges::fill_n(outSpan.begin(), static_cast<std::ptrdiff_t>(n), value);
        outSpan.publish(n);
        _emitted += static_cast<gr::Size_t>(n);
        return _emitted >= n_samples ? gr::work::Status::DONE : gr::work::Status::OK;
    }
};
static_assert(gr::HasProcessBulkFunction<FiniteSource<float>>);

template<typename T>
struct VectorPortsBlock : gr::Block<VectorPortsBlock<T>> {
    static constexpr std::size_t nPorts = 4;

    std::vector<gr::PortIn<T, gr::Async>>  input{nPorts};
    std::vector<gr::PortOut<T, gr::Async>> output{nPorts};

    GR_MAKE_REFLECTABLE(VectorPortsBlock, input, output);

    template<gr::InputSpanLike TInSpan, gr::OutputSpanLike TOutSpan>
    gr::work::Status processBulk(std::span<TInSpan>& ins, std::span<TOutSpan>& outs) {
        auto available = std::min(ins[0].size(), outs[0].size());
        std::copy_n(ins[0].begin(), available, outs[0].begin());
        std::ignore = ins[0].consume(available);
        outs[0].publish(available);

        available = std::min(ins[1].size(), outs[1].size());
        std::copy_n(ins[1].begin(), available, outs[1].begin());
        std::ignore = ins[1].consume(available);
        outs[1].publish(available);

        available = std::min(ins[2].size(), outs[2].size());
        std::copy_n(ins[2].begin(), available, outs[2].begin());
        std::ignore = ins[2].consume(available);
        outs[2].publish(available);

        available = std::min(ins[3].size(), outs[3].size());
        std::copy_n(ins[3].begin(), available, outs[3].begin());
        std::ignore = ins[3].consume(available);
        outs[3].publish(available);

        return gr::work::Status::OK;
    }
};
static_assert(gr::HasProcessBulkFunction<VectorPortsBlock<int>>);

template<typename T>
struct ArrayPortsBlock : gr::Block<ArrayPortsBlock<T>> {
    static constexpr std::size_t nPorts = 4;

    std::array<gr::PortIn<T, gr::Async>, nPorts>  input;
    std::array<gr::PortOut<T, gr::Async>, nPorts> output;

    GR_MAKE_REFLECTABLE(ArrayPortsBlock, input, output);

    template<gr::InputSpanLike TInSpan, gr::OutputSpanLike TOutSpan>
    gr::work::Status processBulk(std::span<TInSpan>& ins, std::span<TOutSpan>& outs) {
        auto available = std::min(ins[0].size(), outs[0].size());
        std::copy_n(ins[0].begin(), available, outs[0].begin());
        std::ignore = ins[0].consume(available);
        outs[0].publish(available);

        available = std::min(ins[1].size(), outs[1].size());
        std::copy_n(ins[1].begin(), available, outs[1].begin());
        std::ignore = ins[1].consume(available);
        outs[1].publish(available);

        available = std::min(ins[2].size(), outs[2].size());
        std::copy_n(ins[2].begin(), available, outs[2].begin());
        std::ignore = ins[2].consume(available);
        outs[2].publish(available);

        available = std::min(ins[3].size(), outs[3].size());
        std::copy_n(ins[3].begin(), available, outs[3].begin());
        std::ignore = ins[3].consume(available);
        outs[3].publish(available);

        return gr::work::Status::OK;
    }
};
static_assert(gr::HasProcessBulkFunction<ArrayPortsBlock<int>>);

const boost::ut::suite<"Block signatures"> _block_signature = [] {
    using namespace boost::ut;

#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
    "a block with an unsupported setting type or without a valid process function aborts on construction"_test = [&] {
        expect(gr::test::abortsWith("has unsupported setting type", [] { std::ignore = InvalidSettingBlock(); })) << "unsupported std::tuple setting";
        expect(gr::test::abortsWith("has neither a valid processOne", [] { std::ignore = BlockSignaturesNone<float>(); })) << "no process function, one input and one output";
        expect(gr::test::abortsWith("has neither a valid processOne", [] { std::ignore = MissingProcessSignature1(); })) << "no process function, one input and two outputs";
        expect(gr::test::abortsWith("has neither a valid processOne", [] { std::ignore = MissingProcessSignature2(); })) << "no process function, two inputs and two outputs";
        expect(gr::test::abortsWith("has neither a valid processOne", [] { std::ignore = MissingProcessSignature3(); })) << "a processBulk whose spans do not match the port collections";
    };
#endif
};

void interpolation_decimation_test(const IntDecTestData& data) {
    using namespace boost::ut;
    using namespace gr::testing;

    constexpr float kInputRate = 10'000.f;

    gr::Graph flow;
    auto&     source        = flow.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", data.n_samples}, {"sample_rate", kInputRate}, {"mark_tag", false}});
    auto&     int_dec_block = flow.emplaceBlock<Resampler<int>>({{"output_chunk_size", data.output_chunk_size}, {"input_chunk_size", data.input_chunk_size}});
    auto&     sink          = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
    expect(flow.connect<"out", "in">(source, int_dec_block).has_value());
    expect(flow.connect<"out", "in">(int_dec_block, sink).has_value());
    if (data.out_port_max >= 0) {
        int_dec_block.out.max_samples = static_cast<size_t>(data.out_port_max);
    }
    if (data.out_port_min >= 0) {
        int_dec_block.out.min_samples = static_cast<size_t>(data.out_port_min);
    }

    gr::scheduler::Simple<> sched;
    if (auto ret = sched.exchange(std::move(flow)); !ret) {
        expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
    }
    expect(sched.runAndWait().has_value());

    expect(eq(int_dec_block.status.process_counter, data.exp_counter)) << "processBulk invokes counter, parameters = " << data.to_string();
    expect(eq(int_dec_block.status.n_inputs, data.exp_in)) << "last number of input samples, parameters = " << data.to_string();
    expect(eq(int_dec_block.status.n_outputs, data.exp_out)) << "last number of output samples, parameters = " << data.to_string();
    if (data.exp_counter > 0UZ) {
        const float expectedRate = static_cast<float>(data.output_chunk_size) / static_cast<float>(data.input_chunk_size) * kInputRate;
        expect(eq(sink.sample_rate, expectedRate)) << "rate seen downstream";
    }
}

void stride_test(const StrideTestData& data) {
    using namespace boost::ut;
    using namespace gr::testing;
    using namespace gr::test;

    const bool write_to_vector{data.exp_in_vector.size() != 0};

    gr::Graph flow;
    auto&     source        = flow.emplaceBlock<TagSource<int>>({{"n_samples_max", data.n_samples}, {"mark_tag", false}});
    auto&     int_dec_block = flow.emplaceBlock<Resampler<int>>({{"output_chunk_size", data.output_chunk_size}, {"input_chunk_size", data.input_chunk_size}, {"stride", data.stride}});
    auto&     sink          = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
    expect(flow.connect<"out", "in">(source, int_dec_block).has_value());
    expect(flow.connect<"out", "in">(int_dec_block, sink).has_value());
    int_dec_block.write_to_vector = write_to_vector;
    if (data.in_port_max >= 0) {
        int_dec_block.in.max_samples = static_cast<size_t>(data.in_port_max);
    }
    if (data.in_port_min >= 0) {
        int_dec_block.in.min_samples = static_cast<size_t>(data.in_port_min);
    }

    gr::scheduler::Simple<> sched;
    if (auto ret = sched.exchange(std::move(flow)); !ret) {
        expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
    }
    expect(sched.runAndWait().has_value());

    expect(eq(int_dec_block.status.process_counter, data.exp_counter)) << "processBulk invokes counter, parameters = " << data.to_string();
    expect(eq(int_dec_block.status.n_inputs, data.exp_in)) << "last number of input samples, parameters = " << data.to_string();
    expect(eq(int_dec_block.status.n_outputs, data.exp_out)) << "last number of output samples, parameters = " << data.to_string();
    expect(eq(int_dec_block.status.total_in, data.exp_total_in)) << "total number of input samples, parameters = " << data.to_string();
    expect(eq(int_dec_block.status.total_out, data.exp_total_out)) << "total number of output samples, parameters = " << data.to_string();
    if (data.stride > 0U && data.stride < data.input_chunk_size) { // how many windows fit is a property of the parameters alone, whatever the framework batches
        const std::size_t nWindows = 1UZ + (data.n_samples - data.input_chunk_size) / data.stride;
        expect(eq(int_dec_block.status.total_out, nWindows * data.output_chunk_size)) << "one output chunk per window, parameters = " << data.to_string();
    }
    if (write_to_vector) {
        expect(eq(int_dec_block.status.in_vector, data.exp_in_vector)) << "in vector of samples, parameters = " << data.to_string();
    }
}

template<bool isInputAsync, bool isOutputAsync>
void syncOrAsyncTest() {
    using namespace gr;
    using namespace gr::testing;
    using namespace boost::ut;
    constexpr gr::Size_t n_samples = 100;

    using BlockType = SyncOrAsyncBlock<float, isInputAsync, isOutputAsync>;

    Graph             testGraph;
    auto&             tagSrc     = testGraph.emplaceBlock<TagSource<float>>({{"n_samples_max", n_samples}});
    auto&             asyncBlock = testGraph.emplaceBlock<BlockType>();
    auto&             sink       = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();
    const std::string testInfo   = std::format("syncOrAsyncTest<{}, {}>", isInputAsync, isOutputAsync);
    expect(asyncBlock.in.kIsSynch == !isInputAsync) << testInfo;
    expect(asyncBlock.out.kIsSynch == !isOutputAsync) << testInfo;

    expect(testGraph.connect<"out", "in">(tagSrc, asyncBlock).has_value()) << testInfo;
    expect(testGraph.connect<"out", "in">(asyncBlock, sink).has_value()) << testInfo;

    gr::scheduler::Simple sched;
    if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
        expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
    }
    expect(sched.runAndWait().has_value()) << testInfo;
    expect(eq(n_samples, sink._nSamplesProduced)) << testInfo;
}

const boost::ut::suite<"Stride Tests"> _stride_tests = [] {
    using namespace boost::ut;
    using namespace boost::ut::reflection;
    using namespace gr;

    "Resampling"_test = [] {
        static_assert(Resampling<>::kInputChunkSize == 1LU);
        static_assert(Resampling<>::kOutputChunkSize == 1LU);
        static_assert(Resampling<>::kIsConst == false);
        static_assert(Resampling<>::kEnabled == true);

        static_assert(Resampling<2LU>::kInputChunkSize == 2LU);
        static_assert(Resampling<2LU>::kOutputChunkSize == 1LU);
        static_assert(Resampling<2LU>::kIsConst == false);
        static_assert(Resampling<2LU>::kEnabled == true);

        static_assert(Resampling<1LU, 1LU, true>::kInputChunkSize == 1LU);
        static_assert(Resampling<1LU, 1LU, true>::kOutputChunkSize == 1LU);
        static_assert(Resampling<1LU, 1LU, true>::kIsConst == true);
        static_assert(Resampling<1LU, 1LU, true>::kEnabled == false);

        static_assert(Resampling<2LU, 1LU, true>::kInputChunkSize == 2LU);
        static_assert(Resampling<2LU, 1LU, true>::kOutputChunkSize == 1LU);
        static_assert(Resampling<2LU, 1LU, true>::kIsConst == true);
        static_assert(Resampling<2LU, 1LU, true>::kEnabled == true);

        struct TestBlock0 : Block<TestBlock0> {
        } testBlock0;
        static_assert(std::is_const_v<decltype(testBlock0.input_chunk_size.value)>);
        static_assert(std::is_const_v<decltype(testBlock0.output_chunk_size.value)>);

        struct TestBlock1 : Block<TestBlock1, Resampling<>> {
        } testBlock1;
        static_assert(!std::is_const_v<decltype(testBlock1.input_chunk_size.value)>);
        static_assert(!std::is_const_v<decltype(testBlock1.output_chunk_size.value)>);

        struct TestBlock2 : Block<TestBlock2, Resampling<2LU, 1LU, true>> {
        } testBlock2;
        static_assert(std::is_const_v<decltype(testBlock2.input_chunk_size.value)>);
        static_assert(std::is_const_v<decltype(testBlock2.output_chunk_size.value)>);
        expect(eq(testBlock2.input_chunk_size, 2LU));
        expect(eq(testBlock2.output_chunk_size, 1LU));
    };

    "Stride"_test = [] {
        static_assert(Stride<>::kStride == 0LU);
        static_assert(Stride<>::kIsConst == false);
        static_assert(Stride<>::kEnabled == true);

        static_assert(Stride<2LU>::kStride == 2LU);
        static_assert(Stride<2LU>::kIsConst == false);
        static_assert(Stride<2LU>::kEnabled == true);

        static_assert(Stride<0LU, true>::kStride == 0LU);
        static_assert(Stride<0LU, true>::kIsConst == true);
        static_assert(Stride<0LU, true>::kEnabled == false);

        static_assert(Stride<1LU, true>::kStride == 1LU);
        static_assert(Stride<1LU, true>::kIsConst == true);
        static_assert(Stride<1LU, true>::kEnabled == true);

        struct TestBlock0 : Block<TestBlock0> {
        } testBlock0;
        static_assert(std::is_const_v<decltype(testBlock0.stride.value)>);

        struct TestBlock1 : Block<TestBlock1, gr::Stride<>> {
        } testBlock1;
        static_assert(!std::is_const_v<decltype(testBlock1.stride.value)>);

        struct TestBlock2 : Block<TestBlock2, gr::Stride<2LU, true>> {
        } testBlock2;
        static_assert(std::is_const_v<decltype(testBlock2.stride.value)>);
        expect(eq(testBlock2.stride, 2LU));
    };

    "User ResamplingRatio & Stride"_test = [] {
        using namespace gr;

        struct TestBlock : gr::Block<TestBlock, gr::Resampling<2LU, 1LU, true>, gr::Stride<2LU, false>> {
        } testBlock;
        static_assert(std::is_const_v<decltype(testBlock.input_chunk_size.value)>);
        static_assert(std::is_const_v<decltype(testBlock.output_chunk_size.value)>);
        static_assert(!std::is_const_v<decltype(testBlock.stride.value)>);
        expect(eq(testBlock.input_chunk_size, 2LU));
        expect(eq(testBlock.output_chunk_size, 1LU));
        expect(eq(testBlock.stride, 2LU));
    };

    "Interpolation/Decimation"_test = [] {
        interpolation_decimation_test({.n_samples = 1024, .output_chunk_size = 1, .input_chunk_size = 1, .exp_in = 1024, .exp_out = 1024, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 1024, .output_chunk_size = 1, .input_chunk_size = 2, .exp_in = 1024, .exp_out = 512, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 1024, .output_chunk_size = 2, .input_chunk_size = 1, .exp_in = 1024, .exp_out = 2048, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 1000, .output_chunk_size = 5, .input_chunk_size = 6, .exp_in = 996, .exp_out = 830, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 549, .output_chunk_size = 1, .input_chunk_size = 50, .exp_in = 500, .exp_out = 10, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 100, .output_chunk_size = 3, .input_chunk_size = 7, .exp_in = 98, .exp_out = 42, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 100, .output_chunk_size = 100, .input_chunk_size = 100, .exp_in = 100, .exp_out = 100, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 1000, .output_chunk_size = 10, .input_chunk_size = 1100, .exp_in = 0, .exp_out = 0, .exp_counter = 0});
        interpolation_decimation_test({.n_samples = 1000, .output_chunk_size = 1, .input_chunk_size = 1001, .exp_in = 0, .exp_out = 0, .exp_counter = 0});
        interpolation_decimation_test({.n_samples = 100, .output_chunk_size = 101, .input_chunk_size = 101, .exp_in = 0, .exp_out = 0, .exp_counter = 0});
        interpolation_decimation_test({.n_samples = 100, .output_chunk_size = 5, .input_chunk_size = 11, .out_port_min = 10, .out_port_max = 41, .exp_in = 88, .exp_out = 40, .exp_counter = 1});
        interpolation_decimation_test({.n_samples = 80, .output_chunk_size = 2, .input_chunk_size = 4, .out_port_min = 20, .out_port_max = 20, .exp_in = 40, .exp_out = 20, .exp_counter = 2});
        interpolation_decimation_test({.n_samples = 100, .output_chunk_size = 7, .input_chunk_size = 3, .out_port_min = 10, .out_port_max = 20, .exp_in = 6, .exp_out = 14, .exp_counter = 16});
    };

    "Stride tests"_test = [] {
        stride_test({.n_samples = 1024, .stride = 0, .in_port_max = 1024, .exp_in = 1024, .exp_out = 1024, .exp_counter = 1, .exp_total_in = 1024, .exp_total_out = 1024});
        stride_test({.n_samples = 1000, .output_chunk_size = 50, .input_chunk_size = 50, .stride = 100, .exp_in = 50, .exp_out = 50, .exp_counter = 10, .exp_total_in = 500, .exp_total_out = 500});
        stride_test({.n_samples = 1000, .output_chunk_size = 50, .input_chunk_size = 50, .stride = 133, .exp_in = 50, .exp_out = 50, .exp_counter = 8, .exp_total_in = 400, .exp_total_out = 400});
        // the original test assumes that the incomplete chunk is also processed, currently we drop that. todo: switch to last sample update type incomplete
        // stride_test( {.n_samples = 1000, .stride =  50 , .in_port_max =  100 , .exp_in = 50 , .exp_out =   50 , .exp_counter = 20 , .exp_total_in = 1950 , .exp_total_out = 1950 });
        stride_test({.n_samples = 1000, .output_chunk_size = 100, .input_chunk_size = 100, .stride = 50, .exp_in = 100, .exp_out = 100, .exp_counter = 19, .exp_total_in = 1900, .exp_total_out = 1900});
        // this one is tricky, it assumes that there are multiple incomplete last chunks :/ not sure what to do here...
        // stride_test( {.n_samples = 1000, .stride =  33 , .in_port_max = 100 , .exp_in =   10 , .exp_out =   10 , .exp_counter = 31 , .exp_total_in = 2929 , .exp_total_out = 2929 });
        stride_test({.n_samples = 1000, .output_chunk_size = 100, .input_chunk_size = 100, .stride = 33, .exp_in = 100, .exp_out = 100, .exp_counter = 28, .exp_total_in = 2800, .exp_total_out = 2800});
        stride_test({.n_samples = 1000, .output_chunk_size = 50, .input_chunk_size = 100, .stride = 50, .exp_in = 100, .exp_out = 50, .exp_counter = 19, .exp_total_in = 1900, .exp_total_out = 950});
        stride_test({.n_samples = 1000, .output_chunk_size = 25, .input_chunk_size = 50, .stride = 50, .exp_in = 1000, .exp_out = 500, .exp_counter = 1, .exp_total_in = 1000, .exp_total_out = 500});
        stride_test({.n_samples = 1000, .output_chunk_size = 24, .input_chunk_size = 48, .stride = 50, .exp_in = 48, .exp_out = 24, .exp_counter = 20, .exp_total_in = 960, .exp_total_out = 480});
        // std::vector<int> exp_v1 = {0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 6, 7, 8, 9, 10, 9, 10, 11, 12, 13, 12, 13, 14};
        // stride_test( {.n_samples = 15, .stride = 3, .in_port_max = 5, .exp_in = 3, .exp_out = 3, .exp_counter = 5, .exp_total_in = 23, .exp_total_out = 23, .exp_in_vector = exp_v1 });
        std::vector<int> exp_v1 = {0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 6, 7, 8, 9, 10, 9, 10, 11, 12, 13};
        stride_test({.n_samples = 15, .output_chunk_size = 5, .input_chunk_size = 5, .stride = 3, .exp_in = 5, .exp_out = 5, .exp_counter = 4, .exp_total_in = 20, .exp_total_out = 20, .exp_in_vector = exp_v1});
        std::vector<int> exp_v2 = {0, 1, 2, 5, 6, 7, 10, 11, 12};
        stride_test({.n_samples = 15, .output_chunk_size = 3, .input_chunk_size = 3, .stride = 5, .exp_in = 3, .exp_out = 3, .exp_counter = 3, .exp_total_in = 9, .exp_total_out = 9, .exp_in_vector = exp_v2});
        // assuming buffer size is approx 65k
        stride_test({.n_samples = 1000000, .output_chunk_size = 100, .input_chunk_size = 100, .stride = 250000, .exp_in = 100, .exp_out = 100, .exp_counter = 4, .exp_total_in = 400, .exp_total_out = 400});
        stride_test({.n_samples = 1000000, .output_chunk_size = 100, .input_chunk_size = 100, .stride = 249900, .exp_in = 100, .exp_out = 100, .exp_counter = 5, .exp_total_in = 500, .exp_total_out = 500});
    };

    "Interpolation/Decimation with many tags, tags forward policy"_test = [] {
        using namespace boost::ut;
        using namespace gr::testing;

        gr::Graph testGraph;
        auto&     source = testGraph.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(20)}});
        source._tags     = {
            {0, property_map({{"key0", "value@0"}})},    //
            {2, property_map({{"key2", "value@2"}})},    //
            {4, property_map({{"key4", "value@4"}})},    //
            {6, property_map({{"key6", "value@6"}})},    //
            {8, property_map({{"ke8", "value@8"}})},     //
            {10, property_map({{"key10", "value@10"}})}, //
            {12, property_map({{"key12", "value@12"}})}, //
            {14, property_map({{"key14", "value@14"}})}  //
        };

        auto& intDecBlock = testGraph.emplaceBlock<Resampler<int>>({{"output_chunk_size", gr::Size_t(10)}, {"input_chunk_size", gr::Size_t(10)}});
        auto& sink        = testGraph.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(testGraph.connect<"out", "in">(source, intDecBlock).has_value());
        expect(testGraph.connect<"out", "in">(intDecBlock, sink).has_value());

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        expect(eq(intDecBlock.status.process_counter, 2UZ));
        expect(eq(intDecBlock.status.total_in, 20UZ));
        expect(eq(intDecBlock.status.total_out, 20UZ));
    };

    "SyncOrAsync ports tests"_test = [] {
        syncOrAsyncTest<true, true>();
        syncOrAsyncTest<false, true>();
        syncOrAsyncTest<true, false>();
        syncOrAsyncTest<false, false>();
    };

    "optional async input port EOS does not stop the block"_test = [] {
        using namespace gr::testing;
        constexpr gr::Size_t nSamples = 100U;

        for (gr::Size_t nSideSamples : {0U, 1U}) { // side feed EOSes having sent nothing / one sample
            gr::Graph graph;
            auto&     mainSrc = graph.emplaceBlock<TagSource<float>>({{"n_samples_max", nSamples}});
            auto&     sideSrc = graph.emplaceBlock<FiniteSource<float>>({{"value", 42.f}, {"n_samples", nSideSamples}});
            auto&     block   = graph.emplaceBlock<SideChannelBlock<float, true>>();
            auto&     sink    = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();

            expect(graph.connect<"out", "in">(mainSrc, block).has_value());
            expect(graph.connect<"out", "side_in">(sideSrc, block).has_value());
            expect(graph.connect<"out", "in">(block, sink).has_value());

            gr::scheduler::Simple sched;
            expect(sched.exchange(std::move(graph)).has_value());
            expect(sched.runAndWait().has_value());

            expect(eq(sink._nSamplesProduced, nSamples)) << std::format("a finished side feed ({} sample(s) + EOS) must not end the block", nSideSamples);
            if (nSideSamples > 0U) {
                expect(eq(block._lastSideValue, 42.f)) << "the side sample must still be delivered before the feed ends";
            }
        }
    };

    "non-optional async input port EOS still stops the block"_test = [] {
        using namespace gr::testing;
        constexpr gr::Size_t nSamples = 100U;

        gr::Graph graph;
        auto&     mainSrc = graph.emplaceBlock<TagSource<float>>({{"n_samples_max", nSamples}});
        auto&     sideSrc = graph.emplaceBlock<FiniteSource<float>>({{"n_samples", gr::Size_t(0)}});
        auto&     block   = graph.emplaceBlock<SideChannelBlock<float, false>>();
        auto&     sink    = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();

        expect(graph.connect<"out", "in">(mainSrc, block).has_value());
        expect(graph.connect<"out", "side_in">(sideSrc, block).has_value());
        expect(graph.connect<"out", "in">(block, sink).has_value());

        gr::scheduler::Simple sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(lt(sink._nSamplesProduced, nSamples)) << "a required async feed ending must still end the block";
    };

    "basic ports in vectors"_test = [] {
        using namespace gr::testing;
        using namespace std::string_literals;

        using TestNode = VectorPortsBlock<double>;

        const gr::Size_t nSamples = 5;

        gr::Graph                                                         graph;
        std::array<TagSource<double>*, 4>                                 sources;
        std::array<TagSink<double, ProcessFunction::USE_PROCESS_ONE>*, 4> sinks;

        auto& testNode = graph.emplaceBlock<TestNode>();

        sources[0] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{0.}}}));
        sources[1] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{1.}}}));
        sources[2] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{2.}}}));
        sources[3] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{3.}}}));

        sinks[0] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());
        sinks[1] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());
        sinks[2] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());
        sinks[3] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());

        expect(graph.connect(*sources[0], "out"s, testNode, "input#0"s).has_value());
        expect(graph.connect(*sources[1], "out"s, testNode, "input#1"s).has_value());
        expect(graph.connect(*sources[2], "out"s, testNode, "input#2"s).has_value());
        expect(graph.connect(*sources[3], "out"s, testNode, "input#3"s).has_value());

        // test also different connect API
        expect(graph.connect(testNode, "output#0"s, *sinks[0], "in"s).has_value());
        expect(graph.connect(testNode, "output#1"s, *sinks[1], "in"s).has_value());
        expect(graph.connect(testNode, "output#2"s, *sinks[2], "in"s).has_value());
        expect(graph.connect(testNode, "output#3"s, *sinks[3], "in"s).has_value());

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(graph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        std::vector<std::vector<double>> expected_values{{0., 0., 0., 0., 0.}, {1., 1., 1., 1., 1.}, {2., 2., 2., 2., 2.}, {3., 3., 3., 3., 3.}};
        for (std::size_t i = 0UZ; i < sinks.size(); i++) {
            expect(sinks[i]->_nSamplesProduced == nSamples) << std::format("sinks[{}] mismatch in number of produced samples", i);
            expect(std::ranges::equal(sinks[i]->_samples, expected_values[i])) << std::format("sinks[{}]->_samples does not match to expected values", i);
        }
    };

    "basic ports in arrays"_test = [] {
        using namespace gr::testing;
        using namespace std::string_literals;

        using TestNode = ArrayPortsBlock<double>;

        const gr::Size_t nSamples = 5;

        gr::Graph                                                         graph;
        std::array<TagSource<double>*, 4>                                 sources;
        std::array<TagSink<double, ProcessFunction::USE_PROCESS_ONE>*, 4> sinks;

        auto& testNode = graph.emplaceBlock<TestNode>();

        sources[0] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{0.}}}));
        sources[1] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{1.}}}));
        sources[2] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{2.}}}));
        sources[3] = std::addressof(graph.emplaceBlock<TagSource<double>>({{"n_samples_max", nSamples}, {"values", std::vector{3.}}}));

        sinks[0] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());
        sinks[1] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());
        sinks[2] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());
        sinks[3] = std::addressof(graph.emplaceBlock<TagSink<double, ProcessFunction::USE_PROCESS_ONE>>());

        expect(graph.connect(*sources[0], "out"s, testNode, "input#0"s).has_value());
        expect(graph.connect(*sources[1], "out"s, testNode, "input#1"s).has_value());
        expect(graph.connect(*sources[2], "out"s, testNode, "input#2"s).has_value());
        expect(graph.connect(*sources[3], "out"s, testNode, "input#3"s).has_value());

        // test also different connect API
        expect(graph.connect(testNode, "output#0"s, *sinks[0], "in"s).has_value());
        expect(graph.connect(testNode, "output#1"s, *sinks[1], "in"s).has_value());
        expect(graph.connect(testNode, "output#2"s, *sinks[2], "in"s).has_value());
        expect(graph.connect(testNode, "output#3"s, *sinks[3], "in"s).has_value());

        gr::scheduler::Simple sched;
        if (auto ret = sched.exchange(std::move(graph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        std::vector<std::vector<double>> expected_values{{0., 0., 0., 0., 0.}, {1., 1., 1., 1., 1.}, {2., 2., 2., 2., 2.}, {3., 3., 3., 3., 3.}};
        for (std::size_t i = 0UZ; i < sinks.size(); i++) {
            expect(sinks[i]->_nSamplesProduced == nSamples) << std::format("sinks[{}] mismatch in number of produced samples", i);
            expect(std::ranges::equal(sinks[i]->_samples, expected_values[i])) << std::format("sinks[{}]->_samples does not match to expected values", i);
        }
    };
};

/// owns its accounting -- it takes spans that can consume and publish -- and deliberately fills only the first window
template<typename T>
struct OneWindowAccountingBlock : public gr::Block<OneWindowAccountingBlock<T>, gr::Resampling<>, gr::Stride<>> {
    gr::PortIn<T>  in{};
    gr::PortOut<T> out{};

    GR_MAKE_REFLECTABLE(OneWindowAccountingBlock, in, out);

    std::size_t windowsPublished = 0UZ;

    gr::work::Status processBulk(gr::InputSpanLike auto& input, gr::OutputSpanLike auto& output) {
        const std::size_t outChunk = static_cast<std::size_t>(this->output_chunk_size);
        if (input.size() < static_cast<std::size_t>(this->input_chunk_size) || output.size() < outChunk) {
            return gr::work::Status::INSUFFICIENT_INPUT_ITEMS;
        }
        for (std::size_t n = 0UZ; n < outChunk; ++n) {
            output[n] = input[n];
        }
        output.publish(outChunk); // one window, however many were reserved
        ++windowsPublished;
        return gr::work::Status::OK;
    }
};

const boost::ut::suite<"a body that publishes fewer windows than were reserved"> _underPublishingTests = [] {
    using namespace boost::ut;
    using namespace gr::testing;

    // the framework reserves a whole batch for an accounting body. What it consumes has to follow what that body
    // published, or the windows it declined are skipped on the input side and never reach anyone.
    "the input it declined is not skipped"_test = [] {
        constexpr gr::Size_t kSamples = 1000U;
        constexpr gr::Size_t kChunk   = 100U;
        constexpr gr::Size_t kStride  = 50U;

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", kSamples}, {"mark_tag", false}});
        auto&     dut    = flow.emplaceBlock<OneWindowAccountingBlock<int>>({{"input_chunk_size", kChunk}, {"output_chunk_size", kChunk}, {"stride", kStride}});
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, dut).has_value());
        expect(flow.connect<"out", "in">(dut, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        const std::size_t expectedWindows = 1UZ + (kSamples - kChunk) / kStride;
        expect(eq(dut.windowsPublished, expectedWindows)) << "every window the parameters allow must still be offered to the body";
        expect(eq(sink._nSamplesProduced, static_cast<gr::Size_t>(expectedWindows * kChunk))) << "and each one it published must reach the sink";
    };
};

const boost::ut::suite<"chunk size against the edge that carries it"> _chunk_vs_edge_tests = [] {
    using namespace boost::ut;
    using namespace gr::testing;

    constexpr std::size_t kRequestedEdgeSize = 1024UZ;

    auto ringCapacity = [] {
        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(0)}, {"mark_tag", false}});
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, sink, gr::EdgeParameters{.minBufferSize = kRequestedEdgeSize}).has_value());
        expect(flow.connectPendingEdges());
        return flow.edges().front().bufferSize();
    }();

    auto runWithChunkSizes = [](std::size_t inputChunk, std::size_t outputChunk) {
        struct Outcome {
            gr::lifecycle::State state;
            std::size_t          samplesAtSink;
        };

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(4UZ * std::max(inputChunk, outputChunk))}, {"mark_tag", false}});
        auto&     dut    = flow.emplaceBlock<Resampler<int>>({{"input_chunk_size", static_cast<gr::Size_t>(inputChunk)}, {"output_chunk_size", static_cast<gr::Size_t>(outputChunk)}});
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, dut, gr::EdgeParameters{.minBufferSize = kRequestedEdgeSize}).has_value());
        expect(flow.connect<"out", "in">(dut, sink, gr::EdgeParameters{.minBufferSize = kRequestedEdgeSize}).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
#if __cpp_exceptions
        try {
            std::ignore = sched.runAndWait();
        } catch (...) { // NOLINT(bugprone-empty-catch) — a refused block ends the run in ERROR, which is the assertion
        }
#else
        std::ignore = sched.runAndWait();
#endif
        return Outcome{.state = dut.state(), .samplesAtSink = sink._nSamplesProduced};
    };

    "a chunk exactly the size of its edge still runs"_test = [&] {
        const auto outcome = runWithChunkSizes(ringCapacity, ringCapacity);
        expect(outcome.state != gr::lifecycle::State::ERROR) << "the largest chunk an edge can hold is a legitimate configuration, not a violation";
        expect(gt(outcome.samplesAtSink, 0UZ)) << "and it has to make progress, or the refusals below are off by one";
    };

    "an input chunk one sample larger than its edge is refused"_test = [&] {
        const auto outcome = runWithChunkSizes(ringCapacity + 1UZ, ringCapacity);
        expect(outcome.state == gr::lifecycle::State::ERROR) << "an unfillable chunk must say so rather than stall on INSUFFICIENT_INPUT_ITEMS forever";
        expect(eq(outcome.samplesAtSink, 0UZ));
    };

    "an output chunk one sample larger than its edge is refused"_test = [&] {
        const auto outcome = runWithChunkSizes(ringCapacity, ringCapacity + 1UZ);
        expect(outcome.state == gr::lifecycle::State::ERROR) << "the outgoing edge is bounded the same way, and is a separate arm of the guard";
        expect(eq(outcome.samplesAtSink, 0UZ));
    };

    "a graph asked to size its edges grows them to the chunks it is given"_test = [] {
        constexpr gr::Size_t kChunkOverDefaultEdge = 100'000U; // the default arithmetic edge holds 65536

        gr::Graph flow({{"auto_size_edges_to_chunks", true}});
        auto&     source = flow.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", 4U * kChunkOverDefaultEdge}, {"mark_tag", false}});
        auto&     dut    = flow.emplaceBlock<Resampler<int>>({{"input_chunk_size", kChunkOverDefaultEdge}, {"output_chunk_size", kChunkOverDefaultEdge}});
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, dut).has_value());
        expect(flow.connect<"out", "in">(dut, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        for (const gr::Edge& edge : sched.graph().edges()) {
            expect(ge(edge.bufferSize(), 2UZ * static_cast<std::size_t>(kChunkOverDefaultEdge))) << "the edge has to hold more than the one chunk that fits, or no stage can start before the one ahead of it ends";
        }
        expect(gt(sink._nSamplesProduced, 0UZ));
        expect(dut.state() != gr::lifecycle::State::ERROR);
    };

    // a block that works out its own chunk size -- in `settingsChanged`, from coefficients handed to it directly --
    // writes the member and not the settings snapshot. Sized from a stale snapshot, an edge too small for the window
    // stalls the graph rather than failing it, so the symptom is a run that produces nothing at all
    "a chunk size the block set on itself still sizes the edges"_test = [] {
        constexpr gr::Size_t kChunkOverDefaultEdge = 100'000U; // the default arithmetic edge holds 65536

        gr::Graph flow({{"auto_size_edges_to_chunks", true}});
        auto&     source = flow.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", 4U * kChunkOverDefaultEdge}, {"mark_tag", false}});
        auto&     dut    = flow.emplaceBlock<Resampler<int>>();
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();

        dut.input_chunk_size  = kChunkOverDefaultEdge; // written straight to the members, as a filter designing itself does
        dut.output_chunk_size = kChunkOverDefaultEdge;

        expect(flow.connect<"out", "in">(source, dut).has_value());
        expect(flow.connect<"out", "in">(dut, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        for (const gr::Edge& edge : sched.graph().edges()) {
            expect(ge(edge.bufferSize(), 2UZ * static_cast<std::size_t>(kChunkOverDefaultEdge))) << "the edge must follow the chunk size the block ended up with, not the one it started with";
        }
        expect(gt(sink._nSamplesProduced, 0UZ)) << "a graph whose edges were sized from a stale snapshot produces nothing";
    };
};

const boost::ut::suite<"Annotations"> _drawableAnnotations = [] {
    using namespace boost::ut;
    using namespace std::string_literals;

    "non-drawable"_test = [] {
        struct LocalTestBlock : gr::Block<LocalTestBlock> {
            void processOne() {}
        };
        auto testBlock = gr::BlockWrapper<LocalTestBlock>();
        expect(!testBlock.metaInformation().contains("Drawable")) << "not drawable";
    };

    "drawable"_test = [] {
        struct LocalTestBlock : gr::Block<LocalTestBlock, gr::Drawable<gr::UICategory::Toolbar, "console">> {
            gr::work::Status draw() { return gr::work::Status::OK; }
            void             processOne() {}
        };
        auto testBlock = gr::BlockWrapper<LocalTestBlock>();
        expect(testBlock.metaInformation().contains("Drawable")) << "drawable";
        const auto& drawableConfigMap = gr::test::getValueOrFail<gr::property_map>(testBlock.metaInformation().find_value("Drawable").value());
        expect(drawableConfigMap.contains("Category"));
        expect(eq(gr::test::getValueOrFail<std::string>(drawableConfigMap.find_value("Category").value()), "Toolbar"s));
        expect(drawableConfigMap.contains("Toolkit"));
        expect(eq(gr::test::getValueOrFail<std::string>(drawableConfigMap.find_value("Toolkit").value()), "console"s));
    };

    "ui_constraints"_test = [] {
        struct LocalTestBlock : gr::Block<LocalTestBlock, gr::Drawable<gr::UICategory::Toolbar, "console">> {
            gr::work::Status draw() { return gr::work::Status::OK; }
            void             processOne() {}
        };
        auto testBlock = gr::BlockWrapper<LocalTestBlock>();
        expect(testBlock.uiConstraints().empty());
        testBlock.uiConstraints().insert_or_assign("x-position", 3.f);
        testBlock.uiConstraints().insert_or_assign("y-position", 4.f);
        expect(!testBlock.uiConstraints().empty());
        expect(eq(testBlock.uiConstraints().size(), 2UZ));
        expect(testBlock.uiConstraints().contains("x-position"));
        expect(testBlock.uiConstraints().contains("y-position"));
        expect(eq(gr::test::getValueOrFail<float>(testBlock.uiConstraints().find_value("x-position").value()), 3.f));
        expect(eq(gr::test::getValueOrFail<float>(testBlock.uiConstraints().find_value("y-position").value()), 4.f));
    };
};

template<typename T>
struct PortMetaInfoTestBlockWithManyPorts : gr::Block<PortMetaInfoTestBlockWithManyPorts<T>> {
    static constexpr std::size_t nPorts = 2UZ;

    gr::PortIn<T>              in1;
    std::vector<gr::PortIn<T>> in2{nPorts};
    gr::PortOut<T>             out;

    GR_MAKE_REFLECTABLE(PortMetaInfoTestBlockWithManyPorts, in1, in2, out);

    template<gr::InputSpanLike TInput2>
    gr::work::Status processBulk(gr::InputSpanLike auto& inSpan1, const std::span<TInput2>& inSpan2, gr::OutputSpanLike auto& outSpan) {
        const std::size_t n = std::min(inSpan1.size(), outSpan.size());
        std::copy_n(inSpan1.begin(), n, outSpan.begin());
        std::ignore = inSpan1.consume(n);
        for (auto& locInSpan2 : inSpan2) {
            std::ignore = locInSpan2.consume(n);
        }
        outSpan.publish(n);

        return gr::work::Status::OK;
    }
};

const boost::ut::suite<"PortMetaInfo Tests"> _portMetaInfoTests = [] {
    using namespace boost::ut;
    using namespace std::string_literals;
    using namespace gr;

    "auto update PortMetaInfo from Tag"_test = [&] {
        using namespace gr::testing;
        using namespace gr::tag;

        const gr::Size_t nSamples = 100;
        Graph            testGraph;

        auto createSrcTags = [](std::size_t srcNum) -> std::vector<gr::testing::OwningTag> {
            const property_map srcParams1 = {            //
                kSampleRate(static_cast<float>(srcNum)), //
                kSignalName(std::format("SIGNAL_NAME_{}", srcNum))};

            const property_map srcParams2 = {                               //
                kSignalQuantity(std::format("SIGNAL_QUANTITY_{}", srcNum)), //
                kSignalUnit(std::format("SIGNAL_UNIT_{}", srcNum)),         //
                kSignalMin(static_cast<float>(srcNum)),                     //
                kSignalMax(static_cast<float>(srcNum))};

            const property_map srcParams3 = {                   //
                kSampleRate(static_cast<float>(srcNum) + 10.f), //
                kSignalName(std::format("SIGNAL_NAME_{}", srcNum + 10))};

            return std::vector<gr::testing::OwningTag>{{10 + 5 * srcNum, srcParams1}, {12 + 5 * srcNum, srcParams2}, {50 + 5 * srcNum, srcParams3}};
        };

        auto& src1 = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"name", "TagSource1"}, {"n_samples_max", nSamples}});
        src1._tags = createSrcTags(1);
        auto& src2 = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"name", "TagSource2"}, {"n_samples_max", nSamples}});
        src2._tags = createSrcTags(2);
        auto& src3 = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"name", "TagSource3"}, {"n_samples_max", nSamples}});
        src3._tags = createSrcTags(3);

        auto& manyPortsBlock = testGraph.emplaceBlock<PortMetaInfoTestBlockWithManyPorts<float>>({{"name", "PortMetaInfoTestBlockWithManyPorts"}});

        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"name", "TagSink"}});

        expect(testGraph.connect(src1, "out"s, manyPortsBlock, "in1"s).has_value());
        expect(testGraph.connect(src2, "out"s, manyPortsBlock, "in2#0"s).has_value());
        expect(testGraph.connect(src3, "out"s, manyPortsBlock, "in2#1"s).has_value());
        expect(testGraph.connect<"out", "in">(manyPortsBlock, sink).has_value());

        gr::scheduler::Simple<> sched;
        if (auto ret = sched.exchange(std::move(testGraph)); !ret) {
            expect(false) << std::format("failed to initialize scheduler: {}", ret.error()) << fatal;
        }
        expect(sched.runAndWait().has_value());

        expect(eq(src1._nSamplesProduced, nSamples));
        expect(eq(src2._nSamplesProduced, nSamples));
        expect(eq(src3._nSamplesProduced, nSamples));
        expect(eq(sink._nSamplesProduced, nSamples));

        expect(eq(src1.sample_rate, 1000.0f)); // default value (set in the class)
        expect(eq(src2.sample_rate, 1000.0f)); // default value (set in the class)
        expect(eq(src3.sample_rate, 1000.0f)); // default value (set in the class)
        expect(eq(sink.sample_rate, 13.0f));   // updated from the last tag across all sources

        expect(eq(manyPortsBlock.in1.metaInfo.sample_rate.value, 11.f));
        expect(eq(manyPortsBlock.in1.metaInfo.signal_name.value, "SIGNAL_NAME_11"_spmr));
        expect(eq(manyPortsBlock.in1.metaInfo.signal_quantity.value, "SIGNAL_QUANTITY_1"_spmr));
        expect(eq(manyPortsBlock.in1.metaInfo.signal_unit.value, "SIGNAL_UNIT_1"_spmr));
        expect(eq(manyPortsBlock.in1.metaInfo.signal_min.value, 1.f));
        expect(eq(manyPortsBlock.in1.metaInfo.signal_max.value, 1.f));

        expect(eq(manyPortsBlock.in2[0].metaInfo.sample_rate.value, 12.f));
        expect(eq(manyPortsBlock.in2[0].metaInfo.signal_name.value, "SIGNAL_NAME_12"_spmr));
        expect(eq(manyPortsBlock.in2[0].metaInfo.signal_quantity.value, "SIGNAL_QUANTITY_2"_spmr));
        expect(eq(manyPortsBlock.in2[0].metaInfo.signal_unit.value, "SIGNAL_UNIT_2"_spmr));
        expect(eq(manyPortsBlock.in2[0].metaInfo.signal_min.value, 2.f));
        expect(eq(manyPortsBlock.in2[0].metaInfo.signal_max.value, 2.f));

        expect(eq(manyPortsBlock.in2[1].metaInfo.sample_rate.value, 13.f));
        expect(eq(manyPortsBlock.in2[1].metaInfo.signal_name.value, "SIGNAL_NAME_13"_spmr));
        expect(eq(manyPortsBlock.in2[1].metaInfo.signal_quantity.value, "SIGNAL_QUANTITY_3"_spmr));
        expect(eq(manyPortsBlock.in2[1].metaInfo.signal_unit.value, "SIGNAL_UNIT_3"_spmr));
        expect(eq(manyPortsBlock.in2[1].metaInfo.signal_min.value, 3.f));
        expect(eq(manyPortsBlock.in2[1].metaInfo.signal_max.value, 3.f));

        // updated from the last tag across all sources
        expect(eq(sink.in.metaInfo.sample_rate.value, 13.f));
        expect(eq(sink.in.metaInfo.signal_name.value, "SIGNAL_NAME_13"_spmr));
        expect(eq(sink.in.metaInfo.signal_quantity.value, "SIGNAL_QUANTITY_3"_spmr));
        expect(eq(sink.in.metaInfo.signal_unit.value, "SIGNAL_UNIT_3"_spmr));
        expect(eq(sink.in.metaInfo.signal_min.value, 3.f));
        expect(eq(sink.in.metaInfo.signal_max.value, 3.f));
    };
};

const boost::ut::suite<"Requested Work Tests"> _requestedWorkTests = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "work() test"_test = [] {
        gr::Size_t nSamples = 1000000;

        gr::Graph graph;
        auto&     src       = graph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", nSamples}, {"disconnect_on_done", false}});
        auto&     testBlock = graph.emplaceBlock<Resampler<float>>({{"disconnect_on_done", false}});
        auto&     sink      = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"disconnect_on_done", false}});

        expect(graph.connect<"out", "in">(src, testBlock).has_value());
        expect(graph.connect<"out", "in">(testBlock, sink).has_value());

        graph.reconnectAllEdges();
        auto blockInit = [](auto& blockToInit) {
            if (blockToInit.state() == lifecycle::State::IDLE) {
                std::ignore = blockToInit.changeStateTo(lifecycle::State::INITIALISED);
            }
            std::ignore = blockToInit.changeStateTo(lifecycle::State::RUNNING);
            expect(blockToInit.state() == lifecycle::State::RUNNING);
        };
        blockInit(src);
        blockInit(testBlock);
        blockInit(sink);

        auto resultSrc = src.work(100);
        expect(eq(resultSrc.performed_work, 100UZ));

        auto resultBlock = testBlock.work(10); // requestedWork is applied, process 10 samples
        expect(eq(resultBlock.requested_work, 10UZ));
        expect(eq(resultBlock.performed_work, 10UZ));

        expect(testBlock.settings().set({{"output_chunk_size", gr::Size_t(7)}, {"input_chunk_size", gr::Size_t(7)}}).empty());
        expect(testBlock.settings().activateContext() != std::nullopt);
        resultBlock = testBlock.work(8); // requestedWork is applied, process only one `input_chunk_size` which fits to requestedWork
        expect(eq(resultBlock.requested_work, 8UZ));
        expect(eq(resultBlock.performed_work, 7UZ));
        resultBlock = testBlock.work(28); // requestedWork is applied, process 4 `input_chunk_size` which fits to requestedWork
        expect(eq(resultBlock.requested_work, 28UZ));
        expect(eq(resultBlock.performed_work, 28UZ));
        resultBlock = testBlock.work(5); // requestedWork is clamped to `input_chunk_size`
        expect(eq(resultBlock.requested_work, 5UZ));
        expect(eq(resultBlock.performed_work, 7UZ)); // 7 samples are processed
        expect(testBlock.settings().set({{"output_chunk_size", gr::Size_t(1)}, {"input_chunk_size", gr::Size_t(1)}}).empty());
        expect(testBlock.settings().activateContext() != std::nullopt);
        resultBlock = testBlock.work(); // process last 48 samples
        expect(eq(resultBlock.requested_work, std::numeric_limits<std::size_t>::max()));
        expect(eq(resultBlock.performed_work, 48UZ));
        auto resultSink = sink.work(100);
        expect(eq(resultSink.performed_work, 100UZ));
    };
};

template<typename T>
struct EpilogueAccumulator : gr::Block<EpilogueAccumulator<T>, gr::Resampling<10UZ, 10UZ, true>> {
    using Description = gr::Doc<"fixed-chunk block that records trailing samples via processEpilogue">;
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(EpilogueAccumulator, in, out);

    std::size_t processedSamples = 0;
    std::size_t epilogueSamples  = 0;
    bool        epilogueCalled   = false;

    gr::work::Status processBulk(gr::InputSpanLike auto& input, gr::OutputSpanLike auto& output) noexcept {
        const auto n = std::min(input.size(), output.size());
        std::copy_n(input.begin(), n, output.begin());
        processedSamples += n;
        return gr::work::Status::OK;
    }

    gr::work::Status processEpilogue(gr::InputSpanLike auto& input, gr::OutputSpanLike auto& output) noexcept {
        epilogueCalled  = true;
        epilogueSamples = input.size();
        const auto n    = std::min(input.size(), output.size());
        std::copy_n(input.begin(), n, output.begin());
        output.publish(n);
        return gr::work::Status::OK;
    }
};

template<typename T>
struct NoEpilogueChunked : gr::Block<NoEpilogueChunked<T>, gr::Resampling<10UZ, 10UZ, true>> {
    using Description = gr::Doc<"fixed-chunk block without processEpilogue">;
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(NoEpilogueChunked, in, out);

    gr::work::Status processBulk(std::span<const T> input, std::span<T> output) noexcept {
        std::ranges::copy(input, output.begin());
        return gr::work::Status::OK;
    }
};

struct IoTaskSource : gr::Block<IoTaskSource> {
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(IoTaskSource, out);

    gr::thread_pool::PooledIoTask _ioTask;

    gr::work::Result work(std::size_t requestedWork = std::numeric_limits<std::size_t>::max(), [[maybe_unused]] gr::device::DeviceContext& computeBackend = gr::device::hostBackend()) noexcept {
        if (auto done = this->ioTaskDone(requestedWork, _ioTask)) {
            return *done;
        }
        return {requestedWork, 1UZ, gr::work::Status::OK};
    }
};

const boost::ut::suite<"ioTaskDone"> _ioTaskDone = [] {
    using namespace boost::ut;
    using namespace gr;

    "a block whose IO task runs keeps running until the task finishes, then requests its stop"_test = [] {
        IoTaskSource  source;
        PortIn<float> sink;
        expect(fatal(source.out.connect(sink).has_value()));
        expect(eq(source.ioTaskDone(7UZ, source._ioTask).value_or(work::Result{}).status, work::Status::DONE)) << "an idle block is done";
        expect(source.state() == lifecycle::State::IDLE) << "and does not request a stop";

        source.init(source.progress);
        expect(fatal(source.changeStateTo(lifecycle::State::RUNNING).has_value()));
        std::binary_semaphore finishLoop{0};
        source._ioTask.start([&finishLoop] { finishLoop.acquire(); });
        expect(!source.ioTaskDone(7UZ, source._ioTask).has_value()) << "running with a connected output";

        finishLoop.release();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!source._ioTask.hasFinished() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        expect(fatal(source._ioTask.hasFinished())) << "the IO loop returned within 10 s";
        const std::optional<work::Result> done = source.ioTaskDone(7UZ, source._ioTask);
        expect(fatal(done.has_value()));
        expect(eq(done->requested_work, 7UZ));
        expect(eq(done->performed_work, 0UZ));
        expect(eq(done->status, work::Status::DONE));
        expect(lifecycle::isShuttingDown(source.state()));
    };

    "a running block with nothing connected downstream is done when disconnect_on_done is set, and keeps running otherwise"_test = [] {
        IoTaskSource source;
        source.init(source.progress);
        expect(fatal(source.changeStateTo(lifecycle::State::RUNNING).has_value()));
        std::binary_semaphore finishLoop{0};
        source._ioTask.start([&finishLoop] { finishLoop.acquire(); });

        source.disconnect_on_done = false;
        expect(!source.ioTaskDone(7UZ, source._ioTask).has_value());
        source.disconnect_on_done = true;
        expect(eq(source.ioTaskDone(7UZ, source._ioTask).value_or(work::Result{}).status, work::Status::DONE));
        expect(lifecycle::isShuttingDown(source.state()));

        finishLoop.release();
        expect(source._ioTask.stopAndJoin());
    };

    "a disconnect_on_done staged before a work() call governs that call"_test = [] {
        gr::testing::TagSource<float, gr::testing::ProcessFunction::USE_PROCESS_BULK> source;
        source.init(source.progress);
        expect(fatal(source.changeStateTo(lifecycle::State::RUNNING).has_value()));
        expect(fatal(source.settings().setStaged({{"disconnect_on_done", false}}).empty()));
        std::ignore = source.work(1UZ);
        expect(source.state() == lifecycle::State::RUNNING) << "nothing is connected downstream, but the staged setting keeps the block running";
    };
};

struct StallingSource : gr::Block<StallingSource> {
    gr::PortOut<float> out;
    float              sample_rate = 1.f;

    GR_MAKE_REFLECTABLE(StallingSource, out, sample_rate);

    bool _stalls = true;

    gr::work::Status processBulk(gr::OutputSpanLike auto& output) noexcept {
        if (_stalls) {
            output.publish(0UZ);
            return gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }
        output[0] = 0.f;
        output.publish(1UZ);
        return gr::work::Status::OK;
    }
};

struct StallingStride : gr::Block<StallingStride, gr::Resampling<>, gr::Stride<>> {
    gr::PortIn<float>  in{};
    gr::PortOut<float> out{};
    float              sample_rate = 1.f;

    GR_MAKE_REFLECTABLE(StallingStride, in, out, sample_rate);

    bool _stalls = false;

    gr::work::Status processBulk(gr::InputSpanLike auto& input, gr::OutputSpanLike auto& output) {
        const std::size_t window = static_cast<std::size_t>(this->output_chunk_size);
        if (_stalls || input.size() < static_cast<std::size_t>(this->input_chunk_size) || output.size() < window) {
            output.publish(0UZ);
            return gr::work::Status::INSUFFICIENT_INPUT_ITEMS;
        }
        std::copy_n(input.begin(), window, output.begin());
        output.publish(window);
        return gr::work::Status::OK;
    }
};

const boost::ut::suite<"tags of a work() call that publishes no sample"> _tagsOfAnEmptyCall = [] {
    using namespace boost::ut;
    using namespace gr;

    "a forwarded setting applied in a call that publishes no sample arrives once, with the next sample"_test = [] {
        struct Row {
            std::string_view     description;
            property_map         construction;
            std::optional<float> staged;
            float                forwardedRate;
        };
        const std::array rows{
            Row{"set at construction", {{"sample_rate", 2000.f}}, std::nullopt, 2000.f},
            Row{"staged before the call", {}, 3000.f, 3000.f},
        };
        for (const Row& row : rows) {
            StallingSource source(row.construction);
            PortIn<float>  sink;
            expect(fatal(source.out.connect(sink).has_value()));
            source.init(source.progress);
            expect(fatal(source.changeStateTo(lifecycle::State::RUNNING).has_value()));
            if (row.staged.has_value()) {
                expect(fatal(source.settings().setStaged({{"sample_rate", *row.staged}}).empty()));
            }
            std::ignore    = source.work(1UZ);
            source._stalls = false;
            std::ignore    = source.work(1UZ);

            const auto tags = sink.tagReader().get();
            expect(eq(tags.size(), 1UZ)) << row.description;
            if (!tags.empty()) {
                expect(eq(tags[0].index, 0UZ)) << row.description;
                expect(eq(tags[0].map.value_or<float>(gr::tag::kSampleRate.key(), 0.f), row.forwardedRate)) << row.description;
            }
        }
    };

    "a tag on samples a stride skipped arrives once, after a call that publishes no sample"_test = [] {
        PortOut<float> upstream;
        StallingStride stride({{"input_chunk_size", gr::Size_t{2U}}, {"output_chunk_size", gr::Size_t{2U}}, {"stride", gr::Size_t{4U}}});
        PortIn<float>  sink;
        expect(fatal(upstream.connect(stride.in).has_value()));
        expect(fatal(stride.out.connect(sink).has_value()));
        stride.init(stride.progress);
        expect(fatal(stride.changeStateTo(lifecycle::State::RUNNING).has_value()));
        upstream.publishTag(property_map{{"id", "skipped"}}, 3UZ);
        {
            auto samples = upstream.streamWriter().reserve(6UZ);
            std::iota(samples.begin(), samples.end(), 0.f);
            samples.publish(6UZ);
        }

        std::ignore    = stride.work(2UZ);
        stride._stalls = true;
        std::ignore    = stride.work(2UZ);
        stride._stalls = false;
        std::ignore    = stride.work(2UZ);

        const auto skippedTags = std::ranges::count_if(sink.tagReader().get(), [](const Tag& tag) { return tag.map.value_or<std::string_view>("id", std::string_view{}) == "skipped"; });
        expect(eq(skippedTags, 1L)) << "the tag on sample 3, which the stride skipped";
    };

    "a setting carried over a call that publishes no sample does not overtake a newer one on the input"_test = [] {
        PortOut<float> upstream;
        StallingStride block;
        PortIn<float>  sink;
        expect(fatal(upstream.connect(block.in).has_value()));
        expect(fatal(block.out.connect(sink).has_value()));
        block.init(block.progress);
        expect(fatal(block.changeStateTo(lifecycle::State::RUNNING).has_value()));
        expect(fatal(block.settings().setStaged({{"sample_rate", 3000.f}}).empty()));
        block._stalls = true;
        std::ignore   = block.work(1UZ);

        upstream.publishTag(property_map{{gr::tag::kSampleRate.key(), 5000.f}}, 0UZ);
        {
            auto samples = upstream.streamWriter().reserve(1UZ);
            samples[0]   = 1.f;
            samples.publish(1UZ);
        }
        block._stalls = false;
        std::ignore   = block.work(1UZ);

        std::optional<float> lastRate;
        for (const Tag& tag : sink.tagReader().get()) {
            if (const auto rate = tag.map.get_if<float>(gr::tag::kSampleRate.key()); tag.index == 0UZ && rate) {
                lastRate = *rate;
            }
        }
        expect(fatal(lastRate.has_value())) << "a sample rate reaches downstream";
        expect(eq(*lastRate, 5000.f)) << "the input's newer rate is the last one on the first sample";
    };
};

struct BracedTagPublisher : gr::Block<BracedTagPublisher> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(BracedTagPublisher, in, out);

    [[nodiscard]] float processOne(float sample) {
        this->publishTag({{"trigger_name", "my_event"}}, 0UZ);
        return sample;
    }
};

const boost::ut::suite<"publishTag"> _publishTag = [] {
    using namespace boost::ut;
    using namespace gr;

    "a tag written as a braced list in processOne reaches downstream"_test = [] {
        PortOut<float>     upstream;
        BracedTagPublisher block;
        PortIn<float>      sink;
        expect(fatal(upstream.connect(block.in).has_value()));
        expect(fatal(block.out.connect(sink).has_value()));
        block.init(block.progress);
        expect(fatal(block.changeStateTo(lifecycle::State::RUNNING).has_value()));
        {
            auto samples = upstream.streamWriter().reserve(1UZ);
            samples[0]   = 1.f;
            samples.publish(1UZ);
        }
        std::ignore = block.work(1UZ);

        const auto tags = sink.tagReader().get();
        expect(fatal(eq(tags.size(), 1UZ)));
        expect(eq(tags[0].map.value_or<std::string_view>("trigger_name", std::string_view{}), std::string_view{"my_event"}));
    };
};

const boost::ut::suite<"ProcessEpilogue"> _processEpilogue = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "epilogue output fits the available buffer when queued input exceeds its capacity"_test = [] {
        for (const std::size_t occupiedFraction : {0UZ, 1UZ, 2UZ}) {
            PortOut<float>             source;
            EpilogueAccumulator<float> accumulator;
            PortIn<float>              sink;
            expect(fatal(accumulator.out.resizeBuffer(16UZ).has_value()));
            const std::size_t capacity = accumulator.out.bufferSize();
            const std::size_t queued   = 2UZ * capacity;
            const std::size_t occupied = occupiedFraction * capacity / 2UZ;
            expect(fatal(source.resizeBuffer(queued).has_value()));
            expect(fatal(source.connect(accumulator.in).has_value()));
            expect(fatal(accumulator.out.connect(sink).has_value()));
            accumulator.init(accumulator.progress);
            expect(fatal(accumulator.changeStateTo(lifecycle::State::RUNNING).has_value()));
            if (occupied > 0UZ) {
                auto output = accumulator.out.streamWriter().reserve(occupied);
                std::ranges::fill(output, -1.f);
                output.publish(occupied);
            }
            const property_map eos{{gr::tag::kEndOfStream, true}};
            source.publishTag(eos);
            {
                auto input = source.streamWriter().reserve(queued);
                std::ranges::fill(input, 42.f);
                input.publish(queued);
            }
            expect(eq(accumulator.work().status, work::Status::DONE));
            expect(accumulator.epilogueCalled);
            expect(eq(accumulator.epilogueSamples, queued));
            const auto output = sink.streamReader().get();
            expect(eq(output.size(), capacity));
            expect(std::ranges::all_of(output.first(occupied), [](float value) { return value == -1.f; }));
            expect(std::ranges::all_of(output.last(capacity - occupied), [](float value) { return value == 42.f; }));
        }
    };

    "processEpilogue receives trailing samples at EOS"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(25)}, {"verbose_console", false}});
        auto& acc  = testGraph.emplaceBlock<EpilogueAccumulator<float>>();
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        expect(testGraph.connect<"out", "in">(src, acc).has_value());
        expect(testGraph.connect<"out", "in">(acc, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(acc.epilogueCalled) << "processEpilogue must be called for trailing samples";
        expect(eq(acc.epilogueSamples, 5UZ)) << "5 trailing samples (25 total, chunk=10, 2 full chunks=20)";
        expect(eq(acc.processedSamples, 20UZ)) << "20 samples processed in full chunks";
        expect(eq(sink._nSamplesProduced, gr::Size_t(25))) << "sink receives all 25 samples (20 bulk + 5 epilogue)";
    };

    "block without processEpilogue drops trailing samples"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(25)}, {"verbose_console", false}});
        auto& fwd  = testGraph.emplaceBlock<NoEpilogueChunked<float>>();
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        expect(testGraph.connect<"out", "in">(src, fwd).has_value());
        expect(testGraph.connect<"out", "in">(fwd, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(sink._nSamplesProduced, gr::Size_t(20))) << "only full chunks forwarded, 5 trailing dropped";
    };

    "processEpilogue not called when samples align to chunk boundary"_test = [] {
        Graph testGraph;
        auto& src  = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(30)}, {"verbose_console", false}});
        auto& acc  = testGraph.emplaceBlock<EpilogueAccumulator<float>>();
        auto& sink = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_BULK>>({{"verbose_console", false}});

        expect(testGraph.connect<"out", "in">(src, acc).has_value());
        expect(testGraph.connect<"out", "in">(acc, sink).has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(!acc.epilogueCalled) << "no epilogue when samples align to chunk boundary";
        expect(eq(acc.processedSamples, 30UZ)) << "all 30 samples processed in full chunks";
    };
};

const boost::ut::suite<"reflFirstTypeName Tests"> _reflFirstTypeNameTests = [] {
    using namespace boost::ut;
    using namespace gr::detail;
    using namespace std::literals::string_view_literals;

    "std::complex"_test = []() {
        expect(eq(gr::refl::type_name<std::complex<double>>.view(), "std::complex<double>"sv));
        expect(eq(gr::refl::type_name<std::complex<float>>.view(), "std::complex<float>"sv));
    };
};

namespace gr::test {

template<typename T>
struct DeviceConstNoexceptPassThrough : gr::Block<DeviceConstNoexceptPassThrough<T>> {
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(DeviceConstNoexceptPassThrough, in, out);

    [[nodiscard]] constexpr T processOne(T value) const noexcept { return value; }
};

} // namespace gr::test

// a const + noexcept processOne makes a block AutoParallelisable; a mutable or throwing (non-noexcept) processOne does not
static_assert(gr::AutoParallelisable<gr::test::DeviceConstNoexceptPassThrough<float>>);
static_assert(!gr::AutoParallelisable<BlockSignaturesProcessOne<float>>);      // mutable processOne
static_assert(!gr::AutoParallelisable<BlockSignaturesProcessOneConst<float>>); // const but throwing (non-noexcept) processOne

namespace {

struct SeamLogSnapshot {
    std::array<gr::log::LogRecord, gr::log::HistoryLoggerBackend::kCapacity> records{};
    std::size_t                                                              count{};
};

void collectSeamRecord(const gr::log::LogRecord& record, void* user) noexcept {
    auto& state = *static_cast<SeamLogSnapshot*>(user);
    if (state.count < state.records.size()) {
        state.records[state.count++] = record;
    }
}

[[nodiscard]] SeamLogSnapshot seamSnapshot(gr::log::HistoryLoggerBackend& backend) noexcept {
    SeamLogSnapshot state;
    std::ignore = backend.snapshot(collectSeamRecord, &state);
    return state;
}

struct ScopedLogBackend {
    gr::log::Backend* previous;

    explicit ScopedLogBackend(gr::log::Backend& backend) : previous(gr::log::setBackend(&backend)) {}
    ~ScopedLogBackend() { std::ignore = gr::log::setBackend(previous); }
};

[[nodiscard]] std::size_t countDeviceFallbackWarnings(const SeamLogSnapshot& snap) noexcept {
    using namespace std::string_view_literals;
    std::size_t matches = 0UZ;
    for (std::size_t i = 0UZ; i < snap.count; ++i) {
        const auto& record = snap.records[i];
        if (record.level == gr::log::Level::warning && std::string_view{record.text, record.textLength}.contains("functional fallback to"sv)) {
            ++matches;
        }
    }
    return matches;
}

[[nodiscard]] std::size_t countErrorFieldsContaining(std::span<const gr::Message> messages, std::string_view text) {
    return static_cast<std::size_t>(std::ranges::count_if(messages, [text](const gr::Message& message) {
        const auto data = gr::message::data(message);
        if (!data.has_value()) {
            return false;
        }
        const auto it = data->find(gr::message::key::kWarning);
        return it != data->end() && (*it).second.value_or(std::string_view{}).contains(text);
    }));
}

} // namespace

namespace goal2 {
// static_asserts, not runtime checks, so a regression cannot compile: the SIMD-generic templated processOne must
// stay device-eligible, or goal 2's "same gate as SIMD" is false.
template<typename TSelf>
struct Ports : gr::Block<TSelf> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
};
struct PlainNoexcept : Ports<PlainNoexcept> {
    GR_MAKE_REFLECTABLE(PlainNoexcept, in, out);
    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};
struct PlainThrowing : Ports<PlainThrowing> {
    GR_MAKE_REFLECTABLE(PlainThrowing, in, out);
    [[nodiscard]] constexpr float processOne(float x) const { return x; }
};
struct SimdNoexcept : Ports<SimdNoexcept> {
    GR_MAKE_REFLECTABLE(SimdNoexcept, in, out);
    template<gr::meta::t_or_simd<float> V>
    [[nodiscard]] constexpr auto processOne(V x) const noexcept {
        return x;
    }
};
struct SimdThrowing : Ports<SimdThrowing> {
    GR_MAKE_REFLECTABLE(SimdThrowing, in, out);
    template<gr::meta::t_or_simd<float> V>
    [[nodiscard]] constexpr auto processOne(V x) const {
        return x;
    }
};

static_assert(gr::AutoParallelisable<PlainNoexcept>, "a plain const noexcept processOne must reach a device");
static_assert(gr::AutoParallelisable<SimdNoexcept>, "goal 2: the SIMD-generic const noexcept processOne must reach a device too, or 'same gate as SIMD' is false");
static_assert(!gr::AutoParallelisable<PlainThrowing>, "a processOne that may throw must never be dispatched to a device");
static_assert(!gr::AutoParallelisable<SimdThrowing>, "and neither must a templated one -- trusting the declaration for templates would admit exactly this");
} // namespace goal2

const boost::ut::suite<"device execution seam"> _deviceExecutionSeam = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::test;
    using namespace gr::testing;

    "device compute_domain warns once and falls back to CPU"_test = [] {
        constexpr gr::Size_t nSamples = 128;

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<int>>({{"n_samples_max", nSamples}, {"mark_tag", false}});
        auto&     device = flow.emplaceBlock<DeviceConstNoexceptPassThrough<int>>({{"compute_domain", "fpga:sycl"}});
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, device).has_value());
        expect(flow.connect<"out", "in">(device, sink).has_value());
        device.in.max_samples = 8UZ; // force many dispatchProcessing invocations

        gr::log::HistoryLoggerBackend capture;
        ScopedLogBackend              scoped(capture);

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        const auto snap = seamSnapshot(capture);
        expect(eq(countDeviceFallbackWarnings(snap), 1UZ)) << "exactly one downgrade warning: the domain is decided once when the block starts, not per work() call";

        expect(eq(sink._nSamplesProduced, nSamples)) << "CPU fallback produced all samples";
        expect(eq(sink._samples.size(), static_cast<std::size_t>(nSamples)));
        bool passThroughCorrect = true;
        for (std::size_t i = 0UZ; i < sink._samples.size(); ++i) {
            passThroughCorrect = passThroughCorrect && (sink._samples[i] == static_cast<int>(i));
        }
        expect(passThroughCorrect) << "pass-through output equals input on the CPU path";
    };

    "default compute_domain does not warn"_test = [] {
        constexpr gr::Size_t nSamples = 64;

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<int>>({{"n_samples_max", nSamples}, {"mark_tag", false}});
        auto&     device = flow.emplaceBlock<DeviceConstNoexceptPassThrough<int>>(); // default compute_domain resolves to host
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, device).has_value());
        expect(flow.connect<"out", "in">(device, sink).has_value());

        gr::log::HistoryLoggerBackend capture;
        ScopedLogBackend              scoped(capture);

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        const auto snap = seamSnapshot(capture);
        expect(eq(countDeviceFallbackWarnings(snap), 0UZ)) << "host compute_domain must not warn";
        expect(eq(sink._nSamplesProduced, nSamples));
    };

    "explicit host compute_domain does not warn"_test = [] {
        constexpr gr::Size_t nSamples = 64;

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<int>>({{"n_samples_max", nSamples}, {"mark_tag", false}});
        auto&     device = flow.emplaceBlock<DeviceConstNoexceptPassThrough<int>>({{"compute_domain", "host"}});
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, device).has_value());
        expect(flow.connect<"out", "in">(device, sink).has_value());

        gr::log::HistoryLoggerBackend capture;
        ScopedLogBackend              scoped(capture);

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        const auto snap = seamSnapshot(capture);
        expect(eq(countDeviceFallbackWarnings(snap), 0UZ)) << "explicit host compute_domain must not warn";
    };

    "a body's host fallback is sent once per run as a ComputeDomainFallback message naming the domain and the reason"_test = [] {
        constexpr std::string_view          kReason = "could not get its device scratch";
        DeviceConstNoexceptPassThrough<int> block({{"compute_domain", std::string("gpu")}});
        gr::MsgPortIn                       fromBlock;
        expect(fatal(block.msgOut.connect(fromBlock).has_value()));
        const auto fallbacksSent = [&fromBlock] {
            std::vector<gr::Message> fallbacks;
            for (gr::Message& message : consumeAllReplyMessages(fromBlock)) {
                if (gr::message::endpoint(message) == gr::block::property::kComputeDomainFallback) {
                    fallbacks.push_back(std::move(message));
                }
            }
            return fallbacks;
        };

        block.init(block.progress);
        expect(fatal(block.changeStateTo(lifecycle::State::RUNNING).has_value()));
        for (int call = 0; call < 3; ++call) {
            expect(block.deviceFallbackIsAllowed(kReason)) << "no '!': the host may finish the work";
        }
        const std::vector<gr::Message> firstRun = fallbacksSent();
        expect(fatal(eq(firstRun.size(), 1UZ))) << "once per run, not once per call";
        expect(gr::message::data(firstRun[0]).has_value() && gr::message::data(firstRun[0])->value_or<std::string>("compute_domain", std::string{}) == "gpu");
        expect(gr::message::data(firstRun[0]).has_value() && gr::message::data(firstRun[0])->value_or<std::string>(gr::message::key::kWarning, std::string{}) == kReason);

        for (const lifecycle::State next : {lifecycle::State::REQUESTED_STOP, lifecycle::State::STOPPED, lifecycle::State::INITIALISED, lifecycle::State::RUNNING}) {
            expect(fatal(block.changeStateTo(next).has_value()));
        }
        expect(block.deviceFallbackIsAllowed(kReason));
        expect(eq(fallbacksSent().size(), 1UZ)) << "a restarted block reports its fallback again";
    };

    "warn-once survives many chunked work invocations"_test = [] {
        constexpr gr::Size_t nSamples = 512;

        gr::Graph flow;
        auto&     source = flow.emplaceBlock<TagSource<int>>({{"n_samples_max", nSamples}, {"mark_tag", false}});
        auto&     device = flow.emplaceBlock<DeviceConstNoexceptPassThrough<int>>({{"compute_domain", "fpga:sycl"}});
        auto&     sink   = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, device).has_value());
        expect(flow.connect<"out", "in">(device, sink).has_value());
        device.in.max_samples = 4UZ; // small chunks -> ~128 dispatchProcessing invocations

        gr::log::HistoryLoggerBackend capture;
        ScopedLogBackend              scoped(capture);

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        const auto snap = seamSnapshot(capture);
        expect(eq(countDeviceFallbackWarnings(snap), 1UZ)) << "warn-once holds across many work() calls";
        expect(eq(sink._nSamplesProduced, nSamples)) << "all samples processed on the CPU path";
    };
};

// a port collection driven by processOne (rather than processBulk): each channel gets its own value
// per sample, so the dispatch has to map result[channel] onto outputSpans[channel][sample]
template<typename T, std::size_t N>
struct ArrayChannelSource : gr::Block<ArrayChannelSource<T, N>> {
    std::array<gr::PortOut<T>, N> out{};

    GR_MAKE_REFLECTABLE(ArrayChannelSource, out);

    gr::Size_t _produced = 0U;

    std::array<T, N> processOne() { // deliberately non-const: exercises invokeProcessOneNonConst
        std::array<T, N> perChannel{};
        for (std::size_t channel = 0UZ; channel < N; ++channel) {
            perChannel[channel] = static_cast<T>(_produced + channel * 100UZ);
        }
        ++_produced;
        if (_produced >= 4U) {
            this->requestStop();
        }
        return perChannel;
    }
};

// same contract on the const dispatch path (invokeProcessOnePure) and with a vector-sized collection
template<typename T, std::size_t N>
struct VectorChannelSplit : gr::Block<VectorChannelSplit<T, N>> {
    gr::PortIn<T>               in{};
    std::vector<gr::PortOut<T>> out{N};

    GR_MAKE_REFLECTABLE(VectorChannelSplit, in, out);

    std::vector<T> processOne(T value) const { // deliberately const: exercises invokeProcessOnePure
        std::vector<T> perChannel(N);
        for (std::size_t channel = 0UZ; channel < N; ++channel) {
            perChannel[channel] = value + static_cast<T>(channel * 100UZ);
        }
        return perChannel;
    }
};

/// sums an input port collection: the body takes one value per channel, not one channel's span
template<typename T, std::size_t nChannels>
struct ArrayChannelSum : gr::Block<ArrayChannelSum<T, nChannels>> {
    std::array<gr::PortIn<T>, nChannels> in;
    gr::PortOut<T>                       out;

    GR_MAKE_REFLECTABLE(ArrayChannelSum, in, out);

    [[nodiscard]] constexpr T processOne(std::array<T, nChannels> perChannel) const noexcept {
        T sum{};
        for (std::size_t channel = 0UZ; channel < nChannels; ++channel) {
            sum += perChannel[channel];
        }
        return sum;
    }
};

const boost::ut::suite<"processOne with port collections"> _processOneCollections = [] {
    using namespace boost::ut;
    using namespace gr;
    using namespace gr::testing;

    "an input collection hands the body one value per channel"_test = [] {
        // split one ramp into two channels that differ by 100, then sum them back: the sum can only be
        // 2v + 100 if each channel was read at the same sample index and kept its own offset
        Graph testGraph;
        auto& src   = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_max", gr::Size_t(3)}, {"mark_tag", false}, {"verbose_console", false}});
        auto& split = testGraph.emplaceBlock<VectorChannelSplit<float, 2>>();
        auto& sum   = testGraph.emplaceBlock<ArrayChannelSum<float, 2>>();
        auto& sink  = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"verbose_console", false}});

        expect(testGraph.connect(src, "out", split, "in").has_value());
        expect(testGraph.connect(split, "out#0", sum, "in#0").has_value());
        expect(testGraph.connect(split, "out#1", sum, "in#1").has_value());
        expect(testGraph.connect(sum, "out", sink, "in").has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(sink._samples.size(), 3UZ)) << "every sample is produced";
        expect(std::ranges::equal(sink._samples, std::vector<float>{102.f, 104.f, 106.f})) << std::format("each channel is read at its own port, at the same sample index; got {}", sink._samples);
    };

    "each channel of an output collection receives its own value (non-const processOne)"_test = [] {
        Graph testGraph;
        auto& src   = testGraph.emplaceBlock<ArrayChannelSource<float, 2>>();
        auto& sink0 = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"verbose_console", false}});
        auto& sink1 = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"verbose_console", false}});

        expect(testGraph.connect(src, "out#0", sink0, "in").has_value());
        expect(testGraph.connect(src, "out#1", sink1, "in").has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(sink0._samples.size(), 4UZ)) << "channel 0 receives every sample";
        expect(eq(sink1._samples.size(), 4UZ)) << "channel 1 receives every sample";
        expect(std::ranges::equal(sink0._samples, std::vector<float>{0.f, 1.f, 2.f, 3.f})) << "channel 0 carries result[0]";
        expect(std::ranges::equal(sink1._samples, std::vector<float>{100.f, 101.f, 102.f, 103.f})) << "channel 1 carries result[1]";
    };

    "each channel of an output collection receives its own value (const processOne)"_test = [] {
        Graph testGraph;
        auto& src   = testGraph.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_max", gr::Size_t(3)}, {"mark_tag", false}, {"verbose_console", false}});
        auto& split = testGraph.emplaceBlock<VectorChannelSplit<float, 2>>();
        auto& sink0 = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"verbose_console", false}});
        auto& sink1 = testGraph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>({{"verbose_console", false}});

        expect(testGraph.connect(src, "out", split, "in").has_value());
        expect(testGraph.connect(split, "out#0", sink0, "in").has_value());
        expect(testGraph.connect(split, "out#1", sink1, "in").has_value());

        scheduler::Simple<> sched;
        expect(sched.exchange(std::move(testGraph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(sink0._samples.size(), 3UZ)) << "channel 0 receives every sample";
        expect(eq(sink1._samples.size(), 3UZ)) << "channel 1 receives every sample";
        for (std::size_t i = 0UZ; i < sink0._samples.size(); ++i) {
            expect(eq(sink1._samples[i] - sink0._samples[i], 100.f)) << "each channel carries its own result element, not a transposed one";
        }
    };
};

const boost::ut::suite<"unconnected ports"> _unconnectedPorts = [] {
    using namespace boost::ut;
    using namespace gr::testing;

    "unconnected optional output"_test = [] {
        constexpr gr::Size_t kNSamples = 100'000U;

        gr::Graph graph;
        auto&     src   = graph.emplaceBlock<TagSource<float>>({{"n_samples_max", kNSamples}});
        auto&     block = graph.emplaceBlock<MonitorBlock<float, gr::PortOut<float, gr::Optional>>>();
        auto&     sink  = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();
        expect(graph.connect<"out", "in">(src, block).has_value());
        expect(graph.connect<"out", "in">(block, sink).has_value());

        gr::scheduler::Simple sched;
        gr::MsgPortIn         fromScheduler;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.msgOut.connect(fromScheduler).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(sink._nSamplesProduced, kNSamples));
        expect(!block._monitorShorterThanInput);
        expect(eq(countErrorFieldsContaining(consumeAllReplyMessages(fromScheduler), "is not connected"), 0UZ));
    };

    "unconnected output with large chunks"_test = [] {
        constexpr gr::Size_t kChunkSize = 8192U;

        gr::Graph graph;
        auto&     src   = graph.emplaceBlock<TagSource<float>>({{"n_samples_max", 4U * kChunkSize}});
        auto&     block = graph.emplaceBlock<MonitorBlock<float, gr::PortOut<float, gr::Optional>>>({{"input_chunk_size", kChunkSize}, {"output_chunk_size", kChunkSize}});
        auto&     sink  = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();
        expect(graph.connect<"out", "in">(src, block).has_value());
        expect(graph.connect<"out", "in">(block, sink).has_value());

        gr::scheduler::Simple sched;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(sink._nSamplesProduced, 4U * kChunkSize));
        expect(!block._monitorShorterThanInput);
    };

    "unconnected mandatory output"_test = [] {
        gr::Graph graph;
        auto&     src   = graph.emplaceBlock<TagSource<float>>({{"n_samples_max", gr::Size_t(100)}});
        auto&     block = graph.emplaceBlock<MonitorBlock<float, gr::PortOut<float, gr::Optional>>>();
        expect(graph.connect<"out", "in">(src, block).has_value());

        gr::scheduler::Simple sched;
        gr::MsgPortIn         fromScheduler;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.msgOut.connect(fromScheduler).has_value());
        expect(sched.runAndWait().has_value());

        const std::vector<gr::Message> messages = consumeAllReplyMessages(fromScheduler);
        expect(eq(countErrorFieldsContaining(messages, "is not connected"), 1UZ));
        expect(eq(countErrorFieldsContaining(messages, "mandatory output port 'out' is not connected"), 1UZ));
    };

    "unconnected mandatory input"_test = [] {
        gr::Graph graph;
        std::ignore = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();

        gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::externalStep> sched;
        gr::MsgPortIn                                                       fromScheduler;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.msgOut.connect(fromScheduler).has_value());
        expect(sched.changeStateTo(gr::lifecycle::State::INITIALISED).has_value());
        expect(sched.changeStateTo(gr::lifecycle::State::RUNNING).has_value());

        expect(eq(countErrorFieldsContaining(consumeAllReplyMessages(fromScheduler), "mandatory input port 'in' is not connected"), 1UZ));
    };

    "unconnected event output"_test = [] {
        gr::Graph graph;
        auto&     src   = graph.emplaceBlock<TagSource<float>>({{"n_samples_max", gr::Size_t(100)}});
        auto&     block = graph.emplaceBlock<MonitorBlock<float, gr::EventPortOut>>();
        auto&     sink  = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();
        expect(graph.connect<"out", "in">(src, block).has_value());
        expect(graph.connect<"out", "in">(block, sink).has_value());

        gr::scheduler::Simple sched;
        gr::MsgPortIn         fromScheduler;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.msgOut.connect(fromScheduler).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(countErrorFieldsContaining(consumeAllReplyMessages(fromScheduler), "is not connected"), 0UZ));
    };

    "unconnected collection port"_test = [] {
        gr::Graph graph;
        auto&     src   = graph.emplaceBlock<TagSource<float>>({{"n_samples_max", gr::Size_t(100)}});
        auto&     split = graph.emplaceBlock<VectorChannelSplit<float, 2>>();
        auto&     sink  = graph.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();
        expect(graph.connect<"out", "in">(src, split).has_value());
        expect(graph.connect(split, "out#0", sink, "in").has_value());

        gr::scheduler::Simple sched;
        gr::MsgPortIn         fromScheduler;
        expect(sched.exchange(std::move(graph)).has_value());
        expect(sched.msgOut.connect(fromScheduler).has_value());
        expect(sched.runAndWait().has_value());

        const std::vector<gr::Message> messages = consumeAllReplyMessages(fromScheduler);
        expect(eq(countErrorFieldsContaining(messages, "is not connected"), 1UZ));
        expect(eq(countErrorFieldsContaining(messages, "mandatory output port 'out#1' is not connected"), 1UZ));
    };
};

namespace rate_contract_test {
/// reads `window` samples, yields one, advances by one: 1:1 over the stream although the chunks differ
template<typename T>
struct SlidingWindowSum : gr::Block<SlidingWindowSum<T>, gr::Resampling<>, gr::Stride<>> {
    gr::PortIn<T>  in;
    gr::PortOut<T> out;
    gr::Size_t     window = 4U;

    GR_MAKE_REFLECTABLE(SlidingWindowSum, in, out, window);

    void settingsChanged(const gr::property_map& /*old*/, const gr::property_map& /*new*/) {
        this->input_chunk_size  = window;
        this->output_chunk_size = 1U;
        this->stride            = 1U;
    }

    [[nodiscard]] gr::work::Status processBulk(gr::InputSpanLike auto& input, gr::OutputSpanLike auto& output) noexcept {
        const std::size_t w = static_cast<std::size_t>(window);
        for (std::size_t n = 0UZ; n < output.size(); ++n) {
            T sum{};
            for (std::size_t k = 0UZ; k < w; ++k) {
                sum += input[n + k];
            }
            output[n] = sum;
        }
        return gr::work::Status::OK;
    }
};
} // namespace rate_contract_test

const boost::ut::suite<"sample_rate follows the hop, not the window"> _rateContract = [] {
    using namespace boost::ut;
    using namespace gr::testing;

    "a sliding window that advances by one does not change the rate"_test = [] {
        constexpr float kInputRate = 10'000.f;
        gr::Graph       flow;
        auto&           source = flow.emplaceBlock<TagSource<float, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(256)}, {"sample_rate", kInputRate}, {"mark_tag", false}});
        auto&           window = flow.emplaceBlock<rate_contract_test::SlidingWindowSum<float>>({{"window", gr::Size_t(4)}});
        auto&           sink   = flow.emplaceBlock<TagSink<float, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, window).has_value());
        expect(flow.connect<"out", "in">(window, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        // it reads four samples per output but advances by one, so the output rate is the input rate. Scaling by
        // output_chunk_size / input_chunk_size would report a quarter of it.
        expect(eq(sink.sample_rate, kInputRate)) << "a window that does not decimate must not rescale the axis";
    };

    "a back-to-back decimator still divides the rate"_test = [] {
        constexpr float kInputRate = 10'000.f;
        gr::Graph       flow;
        auto&           source    = flow.emplaceBlock<TagSource<int, ProcessFunction::USE_PROCESS_BULK>>({{"n_samples_max", gr::Size_t(256)}, {"sample_rate", kInputRate}, {"mark_tag", false}});
        auto&           decimator = flow.emplaceBlock<Resampler<int>>({{"input_chunk_size", gr::Size_t(4)}, {"output_chunk_size", gr::Size_t(1)}});
        auto&           sink      = flow.emplaceBlock<TagSink<int, ProcessFunction::USE_PROCESS_ONE>>();
        expect(flow.connect<"out", "in">(source, decimator).has_value());
        expect(flow.connect<"out", "in">(decimator, sink).has_value());

        gr::scheduler::Simple<> sched;
        expect(sched.exchange(std::move(flow)).has_value());
        expect(sched.runAndWait().has_value());

        expect(eq(sink.sample_rate, kInputRate / 4.f)) << "stride 0 means back-to-back chunks, where the hop is the input chunk";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
