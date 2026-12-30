#ifndef GNURADIO_BASIC_MUX_HPP
#define GNURADIO_BASIC_MUX_HPP

#include <algorithm>
#include <array>
#include <chrono>
#include <complex>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/ContextSelector.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/basic/PortCollection.hpp>
#include <gnuradio-4.0/device/ParallelFor.hpp>
#include <gnuradio-4.0/meta/DeviceAnnotations.hpp>

namespace gr::basic {

namespace detail {
template<typename T>
inline constexpr bool kIsEvent = std::same_as<T, property_map> || std::same_as<T, property_map_view>;

template<typename T>
using MuxIn = std::conditional_t<kIsEvent<T>, EventPortIn, PortIn<T, Async, Optional>>;
template<typename T>
using DemuxIn = std::conditional_t<kIsEvent<T>, EventPortIn, PortIn<T>>;
template<typename T>
using MuxOut = std::conditional_t<kIsEvent<T>, EventPortOut, PortOut<T>>;

/** an event output claims this many slots per work call, so it is the largest turn of events */
inline constexpr PortConfig kEventPortConfig{.streamSlotsPerPublish = 64UZ};

/** an empty event is padding: a writer of a shared event ring committed slots it claimed and did not fill; a turn counts only the others */
inline constexpr auto isEvent = [](const property_map_view& event) { return !event.empty(); };

template<typename TSpan>
inline constexpr bool kHoldsEvents = std::same_as<typename std::remove_cvref_t<TSpan>::value_type, property_map_view>;

[[nodiscard]] std::size_t itemsBefore(const auto& span, std::size_t end) {
    if constexpr (kHoldsEvents<decltype(span)>) {
        return static_cast<std::size_t>(std::ranges::count_if(span | std::views::take(end), isEvent));
    } else {
        return end;
    }
}

[[nodiscard]] std::size_t itemCount(const auto& span) { return itemsBefore(span, span.size()); }

/** whether the stream on `port` has ended: an end-of-stream tag at the end of `span`, or, on a multi-producer event input, no writer left */
[[nodiscard]] bool streamEnded(auto& port, const auto& span) {
    if constexpr (std::remove_cvref_t<decltype(port)>::kIsMultiProducer) {
        return port.nWriters() == 0UZ;
    } else {
        return gr::endsStreamAt(port, span.streamIndex + span.size());
    }
}

/** how much of `span` to consume once its first `nItems` items are taken: up to the last of them */
[[nodiscard]] std::size_t spanIndexAfter(const auto& span, std::size_t nItems) {
    if constexpr (kHoldsEvents<decltype(span)>) {
        std::size_t index = 0UZ;
        for (std::size_t taken = 0UZ; taken < nItems; ++index) {
            taken += isEvent(span[index]) ? 1UZ : 0UZ;
        }
        return index;
    } else {
        return nItems;
    }
}

/** an event's payload goes into the output's own slot, as a view into the input dangles once consumed; false: refused, reported, and the block asked to stop */
[[nodiscard]] bool emitOrStop(auto& block, auto& outSpan, std::size_t index, const property_map_view& event) noexcept {
    if (const auto emitted = gr::emit(outSpan, index, event); !emitted) [[unlikely]] {
        gr::detail::stopOnError(block, index, emitted.error());
        return false;
    }
    return true;
}

[[nodiscard]] inline bool validLengths(const Tensor<gr::Size_t>& lengths, std::size_t nPorts) {
    const bool sized = nPorts == 0UZ ? !lengths.empty() && lengths.size() <= port::kMaxPorts : lengths.size() == nPorts;
    return sized && std::ranges::all_of(lengths, [](gr::Size_t length) { return length >= 1U && length <= kMaxRunLength; });
}

[[nodiscard]] inline Tensor<gr::Size_t> unitRuns(std::size_t nPorts) { return Tensor<gr::Size_t>(gr::data_from, std::vector<gr::Size_t>(nPorts == 0UZ ? 2UZ : nPorts, 1U)); }

/** fails unless `lengths` holds one run of 1..kMaxRunLength per port, a turn of events no longer than an event output's claim,
 * and, once a port is connected, as many runs as there are ports */
template<typename T, std::size_t nPorts>
[[nodiscard]] std::expected<void, gr::Error> checkLengths(const auto& block, const auto& ports, std::string_view what) {
    const bool        connected = std::ranges::any_of(ports, [](const auto& port) { return port.isConnected(); });
    const std::size_t turn      = std::ranges::fold_left(block.lengths.value, 0UZ, std::plus{});
    const std::size_t maxTurn   = kIsEvent<T> ? kEventPortConfig.streamSlotsPerPublish : std::numeric_limits<std::size_t>::max();
    if (validLengths(block.lengths.value, nPorts) && turn <= maxTurn && !(connected && block.lengths.value.size() != ports.size())) {
        return {};
    }
    const std::span refused(block.lengths.value.data(), block.lengths.value.size());
    return std::unexpected(gr::Error(std::format("lengths {} refused: one run of 1..{} per {}, a turn of at most {} events, fixed once connected", refused, kMaxRunLength, what, kEventPortConfig.streamSlotsPerPublish)));
}

/** samples per second on the edge a tag describes: its `sample_rate`, per channel where it also carries `num_channels`, times those channels */
[[nodiscard]] float edgeRateOf(const auto& forwarded) {
    const float      rate     = forwarded.template value_or<float>(gr::tag::kSampleRate.key(), 0.f);
    const gr::Size_t channels = forwarded.template value_or<gr::Size_t>(gr::tag::kNumChannels.key(), 1U);
    return rate * static_cast<float>(std::max(channels, gr::Size_t{1U}));
}

/** `forwarded` with its `sample_rate` replaced by `rate`, or without it when `rate` is 0, and without `num_channels`; a mux or demux announces the rate of each output itself */
void publishWithRate(auto& outSpan, const auto& forwarded, std::size_t offset, float rate) {
    const std::string_view rateKey{gr::tag::kSampleRate.key()};
    const std::string_view channelsKey{gr::tag::kNumChannels.key()};
    if (!forwarded.contains(rateKey) && !forwarded.contains(channelsKey)) {
        outSpan.publishTag(forwarded, offset);
        return;
    }
    property_map withRate(forwarded);
    withRate.erase(channelsKey);
    if (forwarded.contains(rateKey) && rate > 0.f) {
        withRate.insert_or_assign(std::string(rateKey), rate);
    } else {
        withRate.erase(rateKey);
    }
    if (!withRate.empty()) {
        outSpan.publishTag(withRate, offset);
    }
}

/** refuses `contexts` with an entry an earlier one already claims: the same spelling, or an equally specific context selector some context matches as well */
[[nodiscard]] inline std::expected<void, gr::Error> checkContexts(const std::vector<std::string>& contexts) {
    for (std::size_t i = 1UZ; i < contexts.size(); ++i) {
        const std::span<const std::string> earlier{contexts.data(), i};
        const bool                         spelledAlike = std::ranges::contains(earlier, contexts[i]);
        if (spelledAlike || context_selector::ambiguousWith(earlier, contexts[i]) != earlier.end()) {
            return std::unexpected(gr::Error(std::format("contexts refused: '{}' claims what an earlier entry already claims", contexts[i])));
        }
    }
    return {};
}
} // namespace detail

/** one turn of a mux: run p, of port p, starts at runStart[p]; runStart[nRuns] is the turn's length */
struct TurnLayout {
    std::array<std::size_t, port::kMaxPorts + 1UZ> runStart{};
    std::size_t                                    nRuns = 0UZ;

    [[nodiscard]] constexpr std::size_t length(std::size_t port) const noexcept { return runStart[port + 1UZ] - runStart[port]; }
    [[nodiscard]] constexpr std::size_t turn() const noexcept { return runStart[nRuns]; }

    /** where sample k of port `port` goes in the muxed stream */
    [[nodiscard]] constexpr std::size_t muxedIndex(std::size_t port, std::size_t k) const noexcept { return k / length(port) * turn() + runStart[port] + k % length(port); }

    [[nodiscard]] constexpr std::size_t portOf(std::size_t i) const noexcept {
        const std::size_t inTurn = i % turn();
        std::size_t       port   = 0UZ;
        while (runStart[port + 1UZ] <= inTurn) {
            ++port;
        }
        return port;
    }

    /** the index of muxed sample i in its port, portOf(i): the inverse of `muxedIndex` */
    [[nodiscard]] constexpr std::size_t indexInPort(std::size_t i, std::size_t port) const noexcept { return i / turn() * length(port) + i % turn() - runStart[port]; }

    /** how many of port `port`'s samples come before muxed sample i */
    [[nodiscard]] constexpr std::size_t portSamplesBefore(std::size_t i, std::size_t port) const noexcept {
        const std::size_t inTurn = i % turn();
        const std::size_t inRun  = inTurn < runStart[port] ? 0UZ : (inTurn < runStart[port + 1UZ] ? inTurn - runStart[port] : length(port));
        return i / turn() * length(port) + inRun;
    }
};

[[nodiscard]] constexpr TurnLayout turnLayoutOf(const auto& lengths) noexcept {
    TurnLayout layout;
    for (const auto length : lengths) {
        layout.runStart[layout.nRuns + 1UZ] = layout.runStart[layout.nRuns] + static_cast<std::size_t>(length);
        ++layout.nRuns;
    }
    return layout;
}

enum class Routing : std::uint8_t { turns, context };

GR_REGISTER_BLOCK(gr::basic::Mux, [T], [ uint8_t, int16_t, int32_t, float, double, std::complex<float>, std::complex<double>, gr::property_map ])
GR_REGISTER_BLOCK(gr::basic::Mux, ([T], 0UZ, gr::basic::Routing::context), [ uint8_t, int16_t, int32_t, float, double, std::complex<float>, std::complex<double> ])

template<typename T, std::size_t nPorts = 0UZ, Routing routing = Routing::turns>
requires(std::is_arithmetic_v<T> || meta::complex_like<T> || detail::kIsEvent<T>) && (nPorts <= port::kMaxPorts) && (routing == Routing::turns || nPorts == 0UZ)
struct Mux : Block<Mux<T, nPorts, routing>, NoTagPropagation> {
    using Description = Doc<R""(@brief takes turns of `lengths[p]` samples from each input p (GR3: Interleave, Stream Mux);
equal lengths interleave, unequal ones put, for example, a header before each payload.

The inputs run at rates in proportion to their lengths; the output's is input 0's times sum(lengths) / lengths[0],
an input's rate being its `sample_rate` times its `num_channels` where tagged.
A tag lands on its sample's place in the output, its `sample_rate` replaced by the output's (input 0) or dropped (other inputs), its `num_channels` dropped;
the same tag on several inputs within one turn, as a Demux deals it to every channel, goes once, on its first place; a tag of a rate alone always goes.
Only whole turns go out: the stream ends when an ended input cannot fill its next run.
For `property_map` (or `property_map_view`) the ports are event ports and a turn counts events; host only.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kMerge, gr::BlockShape::merging>;

    detail::PortsOf<detail::MuxIn<T>, nPorts> in = detail::makePorts<detail::MuxIn<T>, nPorts>(2UZ);
    detail::MuxOut<T>                         out{detail::kEventPortConfig};

    Annotated<Tensor<gr::Size_t>, "lengths", Doc<"samples per run of each input, 1..2^24; sets the inputs when nPorts is 0">> lengths = detail::unitRuns(nPorts);

    GR_MAKE_REFLECTABLE(Mux, in, out, lengths);

    /** input 0's; 0: unknown */
    float _inputSampleRate = 0.f;
    bool  _announceRate    = false;

    struct ForwardedTag {
        property_map   content; /// without `sample_rate` and `num_channels`, which differ per channel
        std::size_t    port  = 0UZ;
        std::ptrdiff_t index = 0; /// output samples from this call's first; negative: an earlier call's
    };
    std::vector<ForwardedTag> _forwardedThisTurn; /// the tags published within the last turn's span

    void start() {
        applyLengths();
        _inputSampleRate = 0.f;
        _forwardedThisTurn.clear();
        if (std::ranges::any_of(in, [](const auto& port) { return !port.isConnected(); })) {
            this->emitErrorMessage("start()", "every input needs a connection: an unconnected one would stall its run forever");
            this->requestStop();
        }
    }

    template<InputSpanLike TIn>
    [[nodiscard]] gr::work::Status processBulk(const std::span<TIn>& inputs, OutputSpanLike auto& output) {
        const TurnLayout  layout = turnLayoutOf(lengths.value);
        const std::size_t nTurns = wholeTurns(inputs, output, layout);
        if constexpr (detail::kIsEvent<T>) {
            for (std::size_t port = 0UZ; port < inputs.size(); ++port) {
                std::size_t k = 0UZ;
                for (const property_map_view& event : inputs[port] | std::views::filter(detail::isEvent) | std::views::take(nTurns * layout.length(port))) {
                    if (!detail::emitOrStop(*this, output, layout.muxedIndex(port, k++), event)) {
                        return gr::work::Status::ERROR;
                    }
                }
            }
        } else {
            for (std::size_t turn = 0UZ; turn < nTurns; ++turn) {
                for (std::size_t port = 0UZ; port < inputs.size(); ++port) {
                    std::copy_n(inputs[port].data() + turn * layout.length(port), layout.length(port), output.data() + turn * layout.turn() + layout.runStart[port]);
                }
            }
        }
        return publishTurns(inputs, output, layout, nTurns);
    }

    template<InputSpanLike TIn>
    requires(!detail::kIsEvent<T>)
    [[nodiscard]] gr::work::Status processBulk(gr::device::DeviceContext& ctx, std::vector<TIn>& inputs, OutputSpanLike auto& output) {
        const std::array<const T*, port::kMaxPorts> sources = detail::dataOf<const T*>(inputs);
        const TurnLayout                            layout  = turnLayoutOf(lengths.value);
        const std::size_t                           nTurns  = wholeTurns(inputs, output, layout);
        gr::device::parallelFor(ctx, nTurns * layout.turn(), [sources, muxed = output.data(), layout] GR_DEVICE_LAMBDA(std::size_t i) {
            const std::size_t port = layout.portOf(i);
            muxed[i]               = sources[port][layout.indexInPort(i, port)];
        });
        return publishTurns(inputs, output, layout, nTurns);
    }

    std::expected<void, gr::Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& newSettings) {
        if (newSettings.contains("lengths") || newSettings.contains("in")) { // one input per run, whatever a request for `in` said
            if (std::expected<void, gr::Error> checked = detail::checkLengths<T, nPorts>(*this, in, "input"); !checked) {
                return checked;
            }
            if constexpr (nPorts == 0UZ) {
                if (std::expected<void, gr::Error> resized = resizePorts(in, lengths.value.size()); !resized) {
                    return resized;
                }
            }
            const std::size_t turn = turnLayoutOf(lengths.value).turn();
            if (detail::chunkFitsBuffer(*this, out, turn, std::format("a turn of {} samples", turn))) {
                applyLengths();
                _announceRate = _inputSampleRate > 0.f;
            }
        }
        return {};
    }

    [[nodiscard]] static std::size_t wholeTurns(const auto& inputs, const auto& output, const TurnLayout& layout) noexcept {
        std::size_t nTurns = output.size() / layout.turn();
        for (std::size_t port = 0UZ; port < inputs.size(); ++port) {
            nTurns = std::min(nTurns, detail::itemCount(inputs[port]) / layout.length(port));
        }
        return nTurns;
    }

    [[nodiscard]] gr::work::Status publishTurns(auto& inputs, OutputSpanLike auto& output, const TurnLayout& layout, std::size_t nTurns) {
        const double rateFactor = static_cast<double>(layout.turn()) / static_cast<double>(layout.length(0UZ));
        const auto   outputRate = [rateFactor](float inputRate) { return static_cast<float>(static_cast<double>(inputRate) * rateFactor); };
        if (_announceRate) {
            output.publishTag(detail::sampleRateTag(outputRate(_inputSampleRate)), 0UZ);
            _announceRate = false;
        }
        std::array<std::size_t, port::kMaxPorts> tagCursor{};
        while (true) { // the inputs' tags merged in output order
            std::size_t next      = inputs.size();
            std::size_t nextIndex = std::numeric_limits<std::size_t>::max();
            for (std::size_t port = 0UZ; port < inputs.size(); ++port) {
                auto tags = inputs[port].tags();
                for (; tagCursor[port] < std::ranges::size(tags); ++tagCursor[port]) {
                    const auto [relativeIndex, tagMap] = tags[static_cast<std::ptrdiff_t>(tagCursor[port])];
                    if (relativeIndex >= 0) {
                        const std::size_t k = detail::itemsBefore(inputs[port], static_cast<std::size_t>(relativeIndex));
                        if (k < nTurns * layout.length(port) && layout.muxedIndex(port, k) < nextIndex) {
                            next      = port;
                            nextIndex = layout.muxedIndex(port, k);
                        }
                        break;
                    }
                }
            }
            if (next == inputs.size()) {
                break;
            }
            const auto [relativeIndex, tagMap] = inputs[next].tags()[static_cast<std::ptrdiff_t>(tagCursor[next]++)];
            this->forwardedTag(tagMap.get(), [&](const auto& forwarded) {
                if (next == 0UZ && forwarded.contains(std::string_view{gr::tag::kSampleRate.key()})) {
                    _inputSampleRate = detail::edgeRateOf(forwarded);
                }
                property_map content(forwarded);
                std::ignore              = content.erase(std::string_view{gr::tag::kSampleRate.key()});
                std::ignore              = content.erase(std::string_view{gr::tag::kNumChannels.key()});
                const auto index         = static_cast<std::ptrdiff_t>(nextIndex);
                const auto turn          = static_cast<std::ptrdiff_t>(layout.turn());
                const auto aTurnAgo      = [&](const ForwardedTag& earlier) { return index - earlier.index >= turn; };
                const auto sameElsewhere = [&](const ForwardedTag& earlier) { return earlier.port != next && earlier.content == content; };
                std::erase_if(_forwardedThisTurn, aTurnAgo);
                const bool copyOfAnotherInput = std::ranges::any_of(_forwardedThisTurn, sameElsewhere);
                if (!detail::kIsEvent<T> && !content.empty() && copyOfAnotherInput) {
                    return;
                }
                detail::publishWithRate(output, forwarded, nextIndex, next == 0UZ ? outputRate(_inputSampleRate) : 0.f);
                _forwardedThisTurn.push_back(ForwardedTag{.content = std::move(content), .port = next, .index = index});
            });
        }
        for (ForwardedTag& earlier : _forwardedThisTurn) {
            earlier.index -= static_cast<std::ptrdiff_t>(nTurns * layout.turn());
        }
        bool ended = false;
        for (std::size_t port = 0UZ; port < inputs.size(); ++port) {
            const std::size_t taken = nTurns * layout.length(port);
            std::ignore             = inputs[port].consume(detail::spanIndexAfter(inputs[port], taken));
            ended                   = ended || (detail::itemCount(inputs[port]) - taken < layout.length(port) && detail::streamEnded(in[port], inputs[port]));
        }
        output.publish(nTurns * layout.turn());
        if (ended) {
            return gr::work::Status::DONE;
        }
        return nTurns == 0UZ ? gr::work::Status::INSUFFICIENT_INPUT_ITEMS : gr::work::Status::OK;
    }

    void applyLengths() { out.min_samples = turnLayoutOf(lengths.value).turn(); }
};

template<typename T>
requires(std::is_arithmetic_v<T> || meta::complex_like<T>)
struct Mux<T, 0UZ, Routing::context> : gr::Block<Mux<T, 0UZ, Routing::context>, gr::NoTagPropagation> {
    using Description = Doc<R"(@brief forward the input its context names, and put the states back into one stream [merge, by context]

    in#0    ─a─a─a────────────▶    merge, but by context
    in#1    ────────b─b─b─────▶    contexts = RAMP, FLATTOP
    evtIn   ─RAMP───FLATTOP───▶
    out     ─a─a─a──b─b─b─────▶

Without back_pressure every connected input moves on by the same count, so inputs from one source stay aligned across a switch.

 [1] example: https://rxmarbles.com/#merge
 [2] detailed documentation: https://reactivex.io/documentation/operators/merge.html
)">;
    using Icon        = gr::BlockIcon<gr::glyph::kMerge, gr::BlockShape::merging>;

    template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
    using A = gr::Annotated<U, description, Arguments...>;

    gr::EventPortIn                       evtIn;
    std::vector<gr::PortIn<T, gr::Async>> in;
    gr::PortOut<T>                        out;

    A<std::vector<std::string>, "contexts", Doc<"one context per input, in input order; a context selector claims every context it matches">> contexts;

    A<bool, "back pressure", Doc<"true: do not consume from un-selected inputs">> back_pressure = false;

    A<gr::Size_t, "n switches", Doc<"context changes acted on">>              n_switches  = 0U;
    A<gr::Size_t, "n dropped", Doc<"samples read from an un-selected input">> n_dropped   = 0U;
    A<gr::Size_t, "n unmatched", Doc<"contexts naming no input">>             n_unmatched = 0U;

    GR_MAKE_REFLECTABLE(Mux, evtIn, in, out, contexts, back_pressure, n_switches, n_dropped, n_unmatched);

    constexpr static std::size_t kNothingSelected = std::numeric_limits<std::size_t>::max();

    std::size_t _selected = kNothingSelected;

    void start() { _selected = kNothingSelected; }

    std::expected<void, gr::Error> settingsChanged(const gr::property_map& oldSettings, const gr::property_map& newSettings) {
        const bool contextsChanged = gr::settings::changesValue(oldSettings, newSettings, "contexts");
        if (contextsChanged) {
            if (std::expected<void, gr::Error> checked = detail::checkContexts(contexts.value); !checked) {
                return checked;
            }
            _selected = kNothingSelected;
        }
        if (contextsChanged || newSettings.contains("in")) { // one input per context, whatever a request for `in` said
            return resizePorts(in, contexts.value.size());
        }
        return {};
    }

    template<gr::InputSpanLike TInput>
    gr::work::Status processBulk(gr::InputSpanLike auto& evtSpan, std::span<TInput>& ins, gr::OutputSpanLike auto& outSpan) {
        for (const gr::property_map_view& event : evtSpan) {
            if (!event.empty()) {
                select(event);
            }
        }
        std::ignore = evtSpan.consume(evtSpan.size());

        auto              heldByConnected = std::views::iota(0UZ, ins.size()) | std::views::filter([this](std::size_t channel) { return in[channel].isConnected(); }) | std::views::transform([&ins](std::size_t channel) { return ins[channel].size(); });
        const std::size_t common          = std::ranges::fold_left(heldByConnected, std::numeric_limits<std::size_t>::max(), [](std::size_t a, std::size_t b) { return std::min(a, b); });
        const bool        hasSelected     = _selected < ins.size();
        const std::size_t forwarded       = hasSelected ? forward(ins[_selected], outSpan, back_pressure ? ins[_selected].size() : common) : 0UZ;
        const std::size_t step            = hasSelected ? forwarded : common;
        for (std::size_t channel = 0UZ; channel < ins.size(); ++channel) {
            if (channel != _selected) {
                discard(ins[channel], step);
            }
        }

        outSpan.publish(forwarded);
        return gr::work::Status::OK;
    }

private:
    void select(const gr::property_map_view& event) {
        const auto named = event.template get_if<std::string_view>(std::string_view{gr::tag::kContext.key()});
        if (!named || gr::tag::isTargetedExpiry(event)) {
            return;
        }
        const auto found = context_selector::bestMatch(contexts.value, *named);
        if (found == contexts.value.end()) {
            n_unmatched = n_unmatched + 1U;
            return;
        }
        const std::size_t wanted = static_cast<std::size_t>(std::ranges::distance(contexts.value.begin(), found));
        if (wanted != _selected) {
            _selected  = wanted;
            n_switches = n_switches + 1U;
        }
    }

    [[nodiscard]] std::size_t forward(gr::InputSpanLike auto& inSpan, gr::OutputSpanLike auto& outSpan, std::size_t nAvailable) {
        const std::size_t nSamples = std::min({nAvailable, inSpan.size(), outSpan.size()});
        std::ranges::copy(inSpan | std::views::take(nSamples), outSpan.begin());
        for (const auto& tag : inSpan.rawTags()) {
            if (tag.index >= inSpan.streamIndex && tag.index - inSpan.streamIndex < nSamples) {
                outSpan.publishTag(tag.map, tag.index - inSpan.streamIndex);
            }
        }
        std::ignore = inSpan.consume(nSamples);
        return nSamples;
    }

    void discard(gr::InputSpanLike auto& inSpan, std::size_t nSelectedTook) {
        if (back_pressure) {
            std::ignore = inSpan.consume(0UZ);
            return;
        }
        const std::size_t nDropped = std::min(nSelectedTook, inSpan.size());
        n_dropped                  = n_dropped + static_cast<gr::Size_t>(nDropped);
        std::ignore                = inSpan.consume(nDropped);
    }
};

GR_REGISTER_BLOCK(gr::basic::Demux, [T], [ uint8_t, int16_t, int32_t, float, double, std::complex<float>, std::complex<double>, gr::property_map ])
GR_REGISTER_BLOCK(gr::basic::Demux, ([T], 0UZ, gr::basic::Routing::context), [ uint8_t, int16_t, int32_t, float, double, std::complex<float>, std::complex<double> ])

template<typename T, std::size_t nPorts = 0UZ, Routing routing = Routing::turns>
requires(std::is_arithmetic_v<T> || meta::complex_like<T> || detail::kIsEvent<T>) && (nPorts <= port::kMaxPorts) && (routing == Routing::turns || nPorts == 0UZ)
struct Demux : Block<Demux<T, nPorts, routing>, NoTagPropagation> {
    using Description = Doc<R""(@brief deals turns of `lengths[p]` samples to each output p (GR3: Deinterleave, Stream Demux);
equal lengths deinterleave, unequal ones split, for example, a header from each payload.

Output p's rate is the input's times lengths[p] / sum(lengths), the input's being its `sample_rate` times its `num_channels` where tagged:
four interleaved channels tagged 48 kHz deal 48 kHz to each of four outputs.
A tag goes to every output, each a channel of the same moment:
on its own sample in that sample's output, on the first sample of the same turn in the others;
its `sample_rate` is replaced by each output's, its `num_channels` dropped; an event's tag stays on its event.
Only whole turns are dealt: a partial turn at the end of the stream stays behind.
For `property_map` (or `property_map_view`) the ports are event ports and a turn counts events, dealt round-robin; host only.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kSplit, gr::BlockShape::splitting>;

    detail::DemuxIn<T>                         in;
    detail::PortsOf<detail::MuxOut<T>, nPorts> out = detail::makePorts<detail::MuxOut<T>, nPorts>(2UZ, detail::kEventPortConfig);

    Annotated<Tensor<gr::Size_t>, "lengths", Doc<"samples per run to each output, 1..2^24; sets the outputs when nPorts is 0">> lengths = detail::unitRuns(nPorts);

    GR_MAKE_REFLECTABLE(Demux, in, out, lengths);

    /** 0: unknown */
    float _inputSampleRate = 0.f;
    bool  _announceRate    = false;

    void start() {
        applyLengths();
        _inputSampleRate = 0.f;
    }

    template<OutputSpanLike TOut>
    [[nodiscard]] gr::work::Status processBulk(InputSpanLike auto& input, const std::span<TOut>& outputs) {
        const TurnLayout  layout = turnLayoutOf(lengths.value);
        const std::size_t nTurns = wholeTurns(input, outputs, layout);
        if constexpr (detail::kIsEvent<T>) {
            std::size_t i = 0UZ;
            for (const property_map_view& event : input | std::views::filter(detail::isEvent) | std::views::take(nTurns * layout.turn())) {
                const std::size_t port = layout.portOf(i);
                if (!detail::emitOrStop(*this, outputs[port], layout.indexInPort(i++, port), event)) {
                    return gr::work::Status::ERROR;
                }
            }
        } else {
            for (std::size_t turn = 0UZ; turn < nTurns; ++turn) {
                for (std::size_t port = 0UZ; port < outputs.size(); ++port) {
                    std::copy_n(input.data() + turn * layout.turn() + layout.runStart[port], layout.length(port), outputs[port].data() + turn * layout.length(port));
                }
            }
        }
        return publishTurns(input, outputs, layout, nTurns);
    }

    template<OutputSpanLike TOut>
    requires(!detail::kIsEvent<T>)
    [[nodiscard]] gr::work::Status processBulk(gr::device::DeviceContext& ctx, InputSpanLike auto& input, std::vector<TOut>& outputs) {
        const std::array<T*, port::kMaxPorts> sinks  = detail::dataOf<T*>(outputs);
        const TurnLayout                      layout = turnLayoutOf(lengths.value);
        const std::size_t                     nTurns = wholeTurns(input, outputs, layout);
        gr::device::parallelFor(ctx, nTurns * layout.turn(), [sinks, muxed = input.data(), layout] GR_DEVICE_LAMBDA(std::size_t i) {
            const std::size_t port                   = layout.portOf(i);
            sinks[port][layout.indexInPort(i, port)] = muxed[i];
        });
        return publishTurns(input, outputs, layout, nTurns);
    }

    std::expected<void, gr::Error> settingsChanged(const property_map& /*oldSettings*/, const property_map& newSettings) {
        if (newSettings.contains("lengths") || newSettings.contains("out")) { // one output per run, whatever a request for `out` said
            if (std::expected<void, gr::Error> checked = detail::checkLengths<T, nPorts>(*this, out, "output"); !checked) {
                return checked;
            }
            if constexpr (nPorts == 0UZ) {
                if (std::expected<void, gr::Error> resized = resizePorts(out, lengths.value.size(), detail::kEventPortConfig); !resized) {
                    return resized;
                }
            }
            const std::size_t turn = turnLayoutOf(lengths.value).turn();
            if (detail::chunkFitsBuffer(*this, in, turn, std::format("a turn of {} samples", turn))) {
                applyLengths();
                _announceRate = _inputSampleRate > 0.f;
            }
        }
        return {};
    }

    [[nodiscard]] static std::size_t wholeTurns(const auto& input, const auto& outputs, const TurnLayout& layout) noexcept {
        std::size_t nTurns = detail::itemCount(input) / layout.turn();
        for (std::size_t port = 0UZ; port < outputs.size(); ++port) {
            nTurns = std::min(nTurns, outputs[port].size() / layout.length(port));
        }
        return nTurns;
    }

    [[nodiscard]] gr::work::Status publishTurns(InputSpanLike auto& input, auto& outputs, const TurnLayout& layout, std::size_t nTurns) {
        const double runRate    = 1. / static_cast<double>(layout.turn());
        const auto   outputRate = [&](std::size_t port) { return static_cast<float>(static_cast<double>(_inputSampleRate) * runRate * static_cast<double>(layout.length(port))); };
        if (_announceRate) {
            for (std::size_t port = 0UZ; port < outputs.size(); ++port) {
                outputs[port].publishTag(detail::sampleRateTag(outputRate(port)), 0UZ);
            }
            _announceRate = false;
        }
        const std::size_t taken = nTurns * layout.turn();
        for (const auto& [relativeIndex, tagMap] : input.tags()) {
            if (relativeIndex < 0) {
                continue;
            }
            const std::size_t i = detail::itemsBefore(input, static_cast<std::size_t>(relativeIndex));
            if (i >= taken) {
                continue;
            }
            this->forwardedTag(tagMap.get(), [&](const auto& forwarded) {
                const bool carriesRate = forwarded.contains(std::string_view{gr::tag::kSampleRate.key()});
                if (carriesRate) {
                    _inputSampleRate = detail::edgeRateOf(forwarded);
                }
                const std::size_t samplePort = layout.portOf(i);
                for (std::size_t port = 0UZ; port < outputs.size(); ++port) {
                    if (detail::kIsEvent<T> && port != samplePort) {
                        continue; // an event's tag stays on its event
                    }
                    const std::size_t offset = port == samplePort ? layout.portSamplesBefore(i, port) : i / layout.turn() * layout.length(port);
                    detail::publishWithRate(outputs[port], forwarded, offset, carriesRate ? outputRate(port) : 0.f);
                }
            });
        }
        std::ignore = input.consume(detail::spanIndexAfter(input, taken));
        for (std::size_t port = 0UZ; port < outputs.size(); ++port) {
            outputs[port].publish(nTurns * layout.length(port));
        }
        if (detail::itemCount(input) - taken < layout.turn() && detail::streamEnded(in, input)) {
            return gr::work::Status::DONE;
        }
        return nTurns == 0UZ ? gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS : gr::work::Status::OK;
    }

    void applyLengths() {
        in.min_samples = turnLayoutOf(lengths.value).turn(); // else the framework cuts the input at a tag short of a turn
    }
};

/// why a run reached the context `Demux`'s `unmatched` output; the tag opening the run carries it under `kUnmatchedReasonKey`
enum class UnmatchedReason : std::uint8_t { beforeFirstContext, unknownContext, invalidSelector, noActiveContext, noFreeOutput };
inline constexpr std::string_view kUnmatchedReasonKey = "unmatched_reason";

template<typename T>
requires(std::is_arithmetic_v<T> || meta::complex_like<T>)
struct Demux<T, 0UZ, Routing::context> : gr::Block<Demux<T, 0UZ, Routing::context>, gr::NoTagPropagation> {
    using Description = Doc<R"(@brief route a stream to the output its context tag (or any `select_key`) names, sample-exact

    in        ─a─a─R:a─a─a─F:b─b─Z:c─c─▶    (no RxMarbles equivalent: Rx routes by predicate, not by tag)
    out#0     ──────R:a─a─a────────────▶    contexts = RAMP, FLATTOP
    out#1     ─────────────F:b─b───────▶
    unmatched ─a─a─────────────────Z:c─c▶   before the first context, and a context no output claims

An empty context ends the one before it (timing lost, a gap between beam processes): its run goes to `unmatched` as `noActiveContext`, never extending the last context.

A context selector among `contexts` claims every context it matches, the most specific one winning.
A context no entry claims takes one of `n_spare_outputs` outputs after them and keeps it, its first run opening with `gr:ctx_reset`, until a `gr:ctx_expire` frees it;
with every spare output taken, its run goes to `unmatched` as `noFreeOutput`.
A `gr:ctx_expire` reaches every output, an idle one with its next run.
Each run on `unmatched` opens with a tag naming its context and its `unmatched_reason`.
A tag carrying the select key or a trigger travels with its run; any other tag describes the stream and reaches every output.
)">;
    using Icon        = gr::BlockIcon<gr::glyph::kSplit, gr::BlockShape::splitting>;

    template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
    using A = gr::Annotated<U, description, Arguments...>;

    gr::EventPortIn                         evtIn;
    gr::PortIn<T>                           in;
    std::vector<gr::PortOut<T, gr::Async>>  out;
    gr::PortOut<T, gr::Async, gr::Optional> unmatched;

    A<std::vector<std::string>, "contexts", Doc<"one context per output, in output order; a context selector claims every context it matches">> contexts;
    A<gr::Size_t, "n spare outputs", Doc<"outputs after `contexts`, each claimed by a context no entry claims until `gr:ctx_expire` frees it">> n_spare_outputs = 0U;

    A<std::string, "select key", Doc<"tag or event key whose string value names the output">> select_key = std::string(gr::tag::kContext.key());

    A<gr::Size_t, "n switches", Doc<"context changes acted on">>                                                    n_switches                  = 0U;
    A<gr::Size_t, "n unmatched", Doc<"samples no context output claims, before the first context included">>        n_unmatched                 = 0U;
    A<gr::Size_t, "n before first context runs", Doc<"runs on `unmatched` before the first context">>               n_before_first_context_runs = 0U;
    A<gr::Size_t, "n unknown context runs", Doc<"runs on `unmatched` whose context no output claims">>              n_unknown_context_runs      = 0U;
    A<gr::Size_t, "n invalid selector runs", Doc<"runs on `unmatched` whose context breaks the selector grammar">>  n_invalid_selector_runs     = 0U;
    A<gr::Size_t, "n no active context runs", Doc<"runs on `unmatched` after an empty context ended the last one">> n_no_active_context_runs    = 0U;
    A<gr::Size_t, "n no free output runs", Doc<"runs on `unmatched` whose context found every spare output taken">> n_no_free_output_runs       = 0U;

    GR_MAKE_REFLECTABLE(Demux, evtIn, in, out, unmatched, contexts, n_spare_outputs, select_key, n_switches, n_unmatched, n_before_first_context_runs, n_unknown_context_runs, n_invalid_selector_runs, n_no_active_context_runs, n_no_free_output_runs);

    enum class TagRole : std::uint8_t { switching, expiring, followsRun, describesStream };
    struct PendingTag {
        std::size_t      index;
        gr::property_map map;
        TagRole          role;
    };
    struct UnmatchedRun {
        UnmatchedReason  reason;
        gr::property_map opening;
    };
    struct Route {
        std::size_t     destination;
        UnmatchedReason reason; // why, if `destination` is `unmatched`
    };
    struct Spare {
        std::string   context;       // empty: free
        std::uint64_t lastSeen = 0U; // UTC ns of the latest run of `context`
    };

    std::size_t                                          _streamIndex = 0UZ;
    std::size_t                                          _selected    = kUnmatched;
    std::optional<UnmatchedRun>                          _unopenedRun;              // opened with its first sample, so a run of no samples leaves no trace
    std::optional<gr::property_map>                      _switching;                // the tag that selected the current run, routed again when `contexts` change
    bool                                                 _contextRunOpened = false; // a context output's run also opens with its first sample: a run left waiting leaves no tag
    std::vector<PendingTag>                              _pending;
    std::vector<std::size_t>                             _published;
    std::optional<std::size_t>                           _actedTagIndex; // a sample left for want of space arrives again with tags already acted on
    std::vector<Spare>                                   _spares;
    std::vector<bool>                                    _resetDue;     // per output: its next run opens with `gr:ctx_reset`
    std::map<std::size_t, std::vector<gr::property_map>> _heldExpiries; // by destination: published with its next run, not on an idle output

    constexpr static std::size_t kUnmatched = std::numeric_limits<std::size_t>::max();

    void start() {
        _streamIndex = 0UZ;
        _selected    = kUnmatched;
        _unopenedRun = UnmatchedRun{UnmatchedReason::beforeFirstContext, {}};
        _switching.reset();
        _contextRunOpened = false;
        _actedTagIndex.reset();
        _spares.assign(n_spare_outputs.value, Spare{});
        _resetDue.assign(out.size(), false);
        _heldExpiries.clear();
    }

    std::expected<void, gr::Error> settingsChanged(const gr::property_map& oldSettings, const gr::property_map& newSettings) {
        const bool contextsChanged = gr::settings::changesValue(oldSettings, newSettings, "contexts");
        if (contextsChanged || gr::settings::changesValue(oldSettings, newSettings, "n_spare_outputs")) {
            if (std::expected<void, gr::Error> checked = detail::checkContexts(contexts.value); !checked) {
                return checked;
            }
            const std::size_t previousFixed = out.size() - std::min(out.size(), _spares.size());
            const std::size_t previousSize  = out.size();
            if (std::expected<void, gr::Error> resized = resizePorts(out, contexts.value.size() + n_spare_outputs.value); !resized) {
                return resized;
            }
            _spares.resize(n_spare_outputs.value);
            for (Spare& spare : _spares) {
                if (context_selector::bestMatch(contexts.value, spare.context) != contexts.value.end()) {
                    spare = Spare{};
                }
            }
            _resetDue.resize(out.size(), false);
            if (previousFixed != contexts.value.size()) { // from here on, a port that stays serves another context
                const std::size_t changesHands = std::min(previousFixed, contexts.value.size());
                std::fill(_resetDue.begin() + static_cast<std::ptrdiff_t>(changesHands), _resetDue.begin() + static_cast<std::ptrdiff_t>(std::max(changesHands, std::min(previousSize, out.size()))), true);
            }
            std::erase_if(_heldExpiries, [this](const auto& held) { return held.first >= out.size() && held.first != kUnmatched; });
            if (_switching) {
                if (const Route route = routeOf(*_switching); route.destination != _selected) {
                    openRun(route);
                }
            }
        } else if (newSettings.contains("out")) { // one output per context and spare, whatever a request for `out` said
            return resizePorts(out, contexts.value.size() + n_spare_outputs.value);
        }
        return {};
    }

    template<gr::OutputSpanLike TOutput>
    gr::work::Status processBulk(gr::InputSpanLike auto& evtSpan, gr::InputSpanLike auto& inSpan, std::span<TOutput>& outs, gr::OutputSpanLike auto& unmatchedSpan) {
        gather(evtSpan, inSpan);
        _published.assign(outs.size() + 1UZ, 0UZ); // the last entry counts `unmatched`
        const bool keepsUnmatched = unmatched.isConnected();
        const auto slotOf         = [&outs](std::size_t destination) { return std::min(destination, outs.size()); };
        const auto publishOn      = [&](std::size_t destination, const gr::property_map& map) {
            const std::size_t slot = slotOf(destination);
            if (slot < outs.size()) {
                outs[slot].publishTag(map, _published[slot]);
            } else if (keepsUnmatched) {
                unmatchedSpan.publishTag(map, _published[slot]);
            }
        };

        std::size_t consumed = 0UZ;
        std::size_t next     = 0UZ;
        while (consumed < inSpan.size()) {
            const std::size_t absolute = _streamIndex + consumed;
            for (; next < _pending.size() && _pending[next].index <= absolute; ++next) {
                const PendingTag& tag = _pending[next];
                _actedTagIndex        = tag.index;
                switch (tag.role) {
                case TagRole::switching: {
                    _switching                                = tag.map;
                    const std::optional<std::uint64_t> expiry = expiryOf(tag.map);
                    if (expiry) {
                        expire(*expiry, std::nullopt, tag.map.template value_or<std::string_view>(std::string_view{select_key.value}, {}));
                    }
                    const Route route = routeOf(tag.map);
                    if (expiry) { // the destination expires with the whole tag, its own context exempt; the others only by time
                        const gr::property_map untargeted{gr::tag::kContextExpire(*expiry)};
                        holdForEvery(untargeted, outs.size(), route.destination);
                    }
                    if (route.destination != _selected) {
                        n_switches = n_switches + 1U;
                    }
                    openRun(route);
                    break;
                }
                case TagRole::expiring: {
                    const auto          target = tag.map.template get_if<std::string_view>(std::string_view{select_key.value});
                    const std::uint64_t before = expiryOf(tag.map).value_or(0U);
                    expire(before, target ? std::optional<std::string_view>(*target) : std::nullopt, {});
                    gr::property_map expiryOnly{gr::tag::kContextExpire(before)};
                    if (target) {
                        expiryOnly.insert_or_assign(std::string_view{select_key.value}, std::string(*target));
                    }
                    holdForEvery(expiryOnly, outs.size(), std::nullopt);
                    break;
                }
                case TagRole::followsRun: publishOn(_selected, tag.map); break;
                case TagRole::describesStream:
                    for (std::size_t destination = 0UZ; destination <= outs.size(); ++destination) {
                        publishOn(destination, tag.map);
                    }
                    break;
                }
            }

            const std::size_t until       = next < _pending.size() ? _pending[next].index : _streamIndex + inSpan.size();
            const std::size_t slot        = slotOf(_selected);
            const bool        toUnmatched = slot == outs.size();
            const bool        drops       = toUnmatched && !keepsUnmatched;
            const std::size_t capacity    = toUnmatched ? unmatchedSpan.size() : outs[slot].size();
            const std::size_t space       = drops ? until - absolute : capacity - _published[slot];
            const std::size_t run         = std::min(until - absolute, space);
            if (run == 0UZ) {
                break;
            }
            if (const auto held = _heldExpiries.find(_selected); held != _heldExpiries.end()) {
                for (const gr::property_map& expiry : held->second) {
                    publishOn(_selected, expiry);
                }
                _heldExpiries.erase(held);
            }
            if (toUnmatched) {
                openUnmatchedRun(publishOn);
                n_unmatched = n_unmatched + static_cast<gr::Size_t>(run);
            } else if (!std::exchange(_contextRunOpened, true)) {
                if (slot < _resetDue.size() && _resetDue[slot]) {
                    gr::property_map opening = *_switching;
                    opening.insert_or_assign(std::string_view{gr::tag::kContextReset.key()}, true);
                    publishOn(_selected, opening);
                    _resetDue[slot] = false;
                } else {
                    publishOn(_selected, *_switching);
                }
            }
            if (!drops) {
                auto destination = toUnmatched ? unmatchedSpan.begin() : outs[slot].begin();
                std::ranges::copy(inSpan | std::views::drop(consumed) | std::views::take(run), destination + static_cast<std::ptrdiff_t>(_published[slot]));
                _published[slot] += run;
            }
            consumed += run;
        }

        for (std::size_t channel = 0UZ; channel < outs.size(); ++channel) {
            outs[channel].publish(_published[channel]);
        }
        unmatchedSpan.publish(keepsUnmatched ? _published.back() : 0UZ);
        _streamIndex += consumed;
        if (!inSpan.consume(consumed)) {
            return gr::work::Status::ERROR;
        }
        return gr::work::Status::OK;
    }

private:
    void gather(gr::InputSpanLike auto& evtSpan, const gr::InputSpanLike auto& inSpan) {
        _pending.clear();
        const auto roleOf = [this](const gr::property_map_view& map) {
            const std::string_view selectKey{select_key.value};
            if (map.contains(std::string_view{gr::tag::kContextExpire.key()}) && (!map.contains(selectKey) || gr::tag::isTargetedExpiry(map, selectKey))) {
                return TagRole::expiring;
            }
            if (map.contains(selectKey)) {
                return TagRole::switching;
            }
            return map.contains(std::string_view{gr::tag::kTriggerName.key()}) ? TagRole::followsRun : TagRole::describesStream;
        };
        for (const gr::property_map_view& event : evtSpan) {
            if (event.empty()) {
                continue;
            }
            if (const TagRole role = roleOf(event); role == TagRole::switching || role == TagRole::expiring) {
                _pending.push_back({_streamIndex, gr::property_map{event}, role});
            }
        }
        std::ignore = evtSpan.consume(evtSpan.size());

        for (const auto& tag : inSpan.rawTags()) {
            if (tag.index < inSpan.streamIndex || gr::detail::endsStream(tag)) { // the framework ends every output's stream itself
                continue;
            }
            const std::size_t index = _streamIndex + (tag.index - inSpan.streamIndex);
            if (!_actedTagIndex.has_value() || index > *_actedTagIndex) {
                _pending.push_back({index, gr::property_map{gr::property_map_view{tag.map}}, roleOf(gr::property_map_view{tag.map})});
            }
        }
        std::ranges::stable_sort(_pending, {}, &PendingTag::index);
    }

    /// a fixed entry of `contexts`, else the spare output this context holds, else a free one it claims
    [[nodiscard]] Route routeOf(const gr::property_map& switching) {
        const auto named   = switching.template get_if<std::string_view>(std::string_view{select_key.value});
        const auto found   = named.has_value() ? context_selector::bestMatch(contexts.value, *named) : contexts.value.end();
        const bool invalid = named.has_value() && !context_selector::isValid(*named);
        const bool ended   = named.has_value() && named->empty();
        if (found != contexts.value.end()) {
            return {static_cast<std::size_t>(std::ranges::distance(contexts.value.begin(), found)), UnmatchedReason::unknownContext};
        }
        const bool claims = named.has_value() && !ended && !invalid && !_spares.empty();
        if (claims) {
            auto spare = std::ranges::find(_spares, *named, &Spare::context);
            if (spare == _spares.end()) {
                spare = std::ranges::find_if(_spares, [](const Spare& candidate) { return candidate.context.empty(); });
                if (spare != _spares.end()) {
                    spare->context            = std::string(*named);
                    const std::size_t claimed = contexts.value.size() + static_cast<std::size_t>(std::ranges::distance(_spares.begin(), spare));
                    _resetDue.resize(std::max(_resetDue.size(), claimed + 1UZ), false);
                    _resetDue[claimed] = true;
                }
            }
            if (spare != _spares.end()) {
                spare->lastSeen = timeOf(switching);
                return {contexts.value.size() + static_cast<std::size_t>(std::ranges::distance(_spares.begin(), spare)), UnmatchedReason::unknownContext};
            }
        }
        const auto reasonOf = [&] {
            if (ended) {
                return UnmatchedReason::noActiveContext;
            }
            if (invalid) {
                return UnmatchedReason::invalidSelector;
            }
            return claims ? UnmatchedReason::noFreeOutput : UnmatchedReason::unknownContext;
        };
        return {kUnmatched, reasonOf()};
    }

    [[nodiscard]] static std::optional<std::uint64_t> expiryOf(const gr::property_map_view& map) {
        const std::uint64_t* before = map.get_if<std::uint64_t>(gr::tag::kContextExpire.key());
        return before != nullptr ? std::optional(*before) : std::nullopt;
    }

    /// trigger_time, else ctx_time, else the wall clock, as settings date a context tag
    [[nodiscard]] static std::uint64_t timeOf(const gr::property_map_view& map) {
        for (const std::string_view key : {std::string_view{gr::tag::kTriggerTime.key()}, std::string_view{gr::tag::kContextTime.key()}}) {
            if (const std::uint64_t* time = map.get_if<std::uint64_t>(key)) {
                return *time;
            }
        }
        return settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
    }

    void expire(std::uint64_t before, std::optional<std::string_view> target, std::string_view exempt) {
        for (Spare& spare : _spares) {
            const bool covered = target ? context_selector::selects(*target, spare.context).value_or(*target == spare.context) : spare.context != exempt;
            if (!spare.context.empty() && spare.lastSeen < before && covered) {
                spare = Spare{};
            }
        }
    }

    /// one held per output and target, the latest time winning: an output idle for long holds a bounded few
    void holdForEvery(const gr::property_map& expiry, std::size_t nOutputs, std::optional<std::size_t> except) {
        const std::string_view selectKey{select_key.value};
        const auto             targetOf = [selectKey](const gr::property_map& map) { return map.template value_or<std::string_view>(selectKey, {}); };
        const std::uint64_t    before   = expiryOf(expiry).value_or(0U);
        const auto             hold     = [&](std::size_t destination) {
            if (except == destination) {
                return;
            }
            std::vector<gr::property_map>& held       = _heldExpiries[destination];
            const auto                     sameTarget = std::ranges::find_if(held, [&](const gr::property_map& other) { return targetOf(other) == targetOf(expiry); });
            if (sameTarget == held.end()) {
                held.push_back(expiry);
            } else if (expiryOf(*sameTarget).value_or(0U) <= before) {
                *sameTarget = expiry;
            }
        };
        for (std::size_t destination = 0UZ; destination < nOutputs; ++destination) {
            hold(destination);
        }
        hold(kUnmatched);
    }

    void openRun(const Route& route) {
        _selected         = route.destination;
        _contextRunOpened = false;
        if (_selected == kUnmatched) {
            _unopenedRun = UnmatchedRun{route.reason, *_switching};
        }
    }

    void openUnmatchedRun(const auto& publishOn) {
        if (!_unopenedRun) {
            return;
        }
        gr::property_map opening = std::move(_unopenedRun->opening);
        opening.insert_or_assign(std::string(kUnmatchedReasonKey), std::string(gr::meta::enumName(_unopenedRun->reason).value_or("")));
        publishOn(kUnmatched, opening);
        switch (_unopenedRun->reason) {
        case UnmatchedReason::beforeFirstContext: n_before_first_context_runs = n_before_first_context_runs + 1U; break;
        case UnmatchedReason::unknownContext: n_unknown_context_runs = n_unknown_context_runs + 1U; break;
        case UnmatchedReason::invalidSelector: n_invalid_selector_runs = n_invalid_selector_runs + 1U; break;
        case UnmatchedReason::noActiveContext: n_no_active_context_runs = n_no_active_context_runs + 1U; break;
        case UnmatchedReason::noFreeOutput: n_no_free_output_runs = n_no_free_output_runs + 1U; break;
        }
        _unopenedRun.reset();
    }
};

GR_REGISTER_BLOCK(gr::basic::Switch, [T], [ uint8_t, int16_t, int32_t, float, double, std::complex<float>, std::complex<double> ])

template<typename T>
requires(std::is_arithmetic_v<T> || meta::complex_like<T>)
struct Switch : gr::Block<Switch<T>, gr::NoTagPropagation> {
    using Description = Doc<R"(@brief pass one `group` of `n_channels` inputs to the outputs; a group's channels move on together, so they stay aligned, and each group at its own pace

    in#0    ─a0─a0─a0─a0─a0─▶      n_groups = 2, n_channels = 2
    in#1    ─a1─a1─a1─a1─a1─▶      channel c of group g is in#(g * n_channels + c)
    in#2    ─b0─b0─b0─b0─b0─▶      a group not passed is drained as it arrives: a silent one holds nothing back
    in#3    ─b1─b1─b1─b1─b1─▶      a `group` tag on the passed group switches on its sample
    out#0   ─a0─a0─G:b0─b0─b0─▶
    out#1   ─a1─a1─G:b1─b1─b1─▶

Only the passed group's tags go out, and each switch as a `group` tag (G) on every output; the other groups' tags are dropped with their samples.
The stream ends when the passed group's ends; every input needs a connection.)">;
    using Icon        = gr::BlockIcon<gr::glyph::kSwitch>;

    template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
    using A = gr::Annotated<U, description, Arguments...>;

    constexpr static gr::Size_t kDefaultGroups   = 2U;
    constexpr static gr::Size_t kDefaultChannels = 1U;

    std::vector<gr::PortIn<T, gr::Async, gr::Optional>> in  = std::vector<gr::PortIn<T, gr::Async, gr::Optional>>(kDefaultGroups * kDefaultChannels);
    std::vector<gr::PortOut<T, gr::Async>>              out = std::vector<gr::PortOut<T, gr::Async>>(kDefaultChannels);

    A<gr::Size_t, "n groups", Doc<"groups of inputs">, Limits<1U, 4U>>                     n_groups   = kDefaultGroups;
    A<gr::Size_t, "n channels", Doc<"inputs per group, one output each">, Limits<1U, 32U>> n_channels = kDefaultChannels;
    A<gr::Size_t, "group", Doc<"the group passed on, below n_groups">, Limits<0U, 3U>>     group      = 0U;
    A<gr::Size_t, "n switches", Doc<"changes of group acted on">>                          n_switches = 0U;

    GR_MAKE_REFLECTABLE(Switch, in, out, n_groups, n_channels, group, n_switches);

    gr::Size_t                 _passed         = 0U; /// the group the outputs carry
    bool                       _switchUnmarked = false;
    std::optional<std::size_t> _actedTagIndex;

    void start() {
        _passed         = group;
        _switchUnmarked = false;
        _actedTagIndex.reset();
        if (std::ranges::any_of(in, [](const auto& port) { return !port.isConnected(); })) {
            this->emitErrorMessage("start()", "every input needs a connection: an unconnected one would hold its group at its first sample");
            this->requestStop();
        }
    }

    template<gr::InputSpanLike TInput, gr::OutputSpanLike TOutput>
    gr::work::Status processBulk(std::span<TInput>& ins, std::span<TOutput>& outs) {
        const std::size_t nChannels = outs.size();
        if (group != _passed) {
            n_switches      = n_switches + 1U;
            _passed         = group;
            _switchUnmarked = true;
            _actedTagIndex.reset();
        }
        const auto groupOf   = [&ins, nChannels](std::size_t index) { return ins.subspan(index * nChannels, nChannels); };
        const auto available = [](const auto& spans) { return std::ranges::min(spans | std::views::transform([](const auto& span) { return span.size(); })); };

        const std::size_t               firstPassed = static_cast<std::size_t>(_passed) * nChannels;
        auto                            passed      = groupOf(_passed);
        std::size_t                     n           = std::min(available(passed), available(outs));
        std::optional<gr::property_map> switching;
        for (const auto& inSpan : passed) {
            for (const auto& tag : inSpan.rawTags()) {
                const bool inReach = tag.index >= inSpan.streamIndex && tag.index - inSpan.streamIndex < n;
                const bool unacted = !_actedTagIndex.has_value() || tag.index > *_actedTagIndex;
                if (inReach && unacted && tag.map.contains(std::string_view{"group"})) {
                    n              = tag.index - inSpan.streamIndex;
                    _actedTagIndex = tag.index;
                    switching      = gr::property_map{gr::property_map_view{tag.map}};
                }
            }
        }
        if (switching.has_value()) {
            this->settings().autoUpdate(*switching);
        }

        const bool marksSwitch = _switchUnmarked && n > 0UZ;
        for (std::size_t channel = 0UZ; channel < nChannels; ++channel) {
            auto& inSpan  = passed[channel];
            auto& outSpan = outs[channel];
            std::ranges::copy_n(inSpan.begin(), static_cast<std::ptrdiff_t>(n), outSpan.begin());
            if (marksSwitch) {
                outSpan.publishTag(gr::property_map{{"group", _passed}}, 0UZ);
            }
            for (const auto& tag : inSpan.rawTags()) {
                if (tag.index >= inSpan.streamIndex && tag.index - inSpan.streamIndex < n) {
                    outSpan.publishTag(tag.map, tag.index - inSpan.streamIndex);
                }
            }
            outSpan.publish(n);
        }
        _switchUnmarked = _switchUnmarked && !marksSwitch;

        const bool passedEnded = std::ranges::any_of(std::views::iota(0UZ, nChannels), [&](std::size_t channel) { return n == passed[channel].size() && detail::streamEnded(in[firstPassed + channel], passed[channel]); });
        for (std::size_t index = 0UZ; index < ins.size() / nChannels; ++index) {
            auto              spans  = groupOf(index);
            const std::size_t nTaken = index == _passed ? n : available(spans);
            for (auto& inSpan : spans) {
                std::ignore = inSpan.consume(nTaken);
                inSpan.consumeTags(nTaken);
            }
        }
        return passedEnded ? gr::work::Status::DONE : gr::work::Status::OK;
    }

    std::expected<void, gr::Error> settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& newSettings) {
        if (group >= n_groups) {
            return std::unexpected(gr::Error(std::format("group {} refused: there are {} groups", group.value, n_groups.value)));
        }
        if (newSettings.contains("n_groups") || newSettings.contains("n_channels") || newSettings.contains("in") || newSettings.contains("out")) { // whatever a request for `in` or `out` said
            if (std::expected<void, gr::Error> resized = resizePorts(in, static_cast<std::size_t>(n_groups.value) * n_channels.value); !resized) {
                return resized;
            }
            return resizePorts(out, n_channels.value);
        }
        return {};
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_MUX_HPP
