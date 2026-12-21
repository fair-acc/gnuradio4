#ifndef GNURADIO_TRIGGER_PREDICATE_HPP
#define GNURADIO_TRIGGER_PREDICATE_HPP

#include <algorithm>
#include <limits>
#include <memory_resource>
#include <optional>
#include <ranges>
#include <string>
#include <type_traits>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/TriggerMatcher.hpp>
#include <gnuradio-4.0/device/DeviceSpans.hpp>
#include <gnuradio-4.0/trigger/Events.hpp>
#include <gnuradio-4.0/trigger/SamplePredicate.hpp>
#include <gnuradio-4.0/trigger/TakeSkip.hpp>

namespace gr::blocks::trigger {

GR_REGISTER_BLOCK("gr::blocks::trigger::TakeWhile", gr::blocks::trigger::WhileHolds, ([T], true), [ int16_t, int32_t, float, double ])
GR_REGISTER_BLOCK("gr::blocks::trigger::SkipWhile", gr::blocks::trigger::WhileHolds, ([T], false), [ int16_t, int32_t, float, double ])
GR_REGISTER_BLOCK(gr::blocks::trigger::SampleFilter, [T], [ int16_t, int32_t, float, double ])

template<typename T, bool takes>
struct WhileHolds : gr::Block<WhileHolds<T, takes>> {
    using Description = std::conditional_t<takes, Doc<R"(@brief emit items while a test holds, then end the stream or the segment [takeWhile]

 [1] example: https://rxmarbles.com/#takeWhile
 [2] detailed documentation: https://reactivex.io/documentation/operators/takewhile.html
)">,
        Doc<R"(@brief discard items while a test holds, then emit everything [skipWhile]

 [1] example: https://rxmarbles.com/#skipWhile
 [2] detailed documentation: https://reactivex.io/documentation/operators/skipwhile.html
)">>;
    using Icon        = gr::BlockIcon<gr::glyph::kPulse, gr::BlockShape::diamond>;

    template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
    using A = gr::Annotated<U, description, Arguments...>;

    gr::EventPortIn           evtIn;
    gr::PortIn<T>             in;
    gr::PortOut<T, gr::Async> out;

    A<std::pmr::string, "predicate", Doc<"greater|greaterEqual|less|lessEqual|equal|notEqual">> predicate = std::pmr::string(takes ? "less" : "greater");
    A<T, "threshold", Doc<"what each sample is compared against">>                              threshold = T{};
    A<std::pmr::string, "expression", Doc<"ExprTk in 'x' and 'threshold'; host only">>          expression;
    A<std::pmr::string, "segment filter", Doc<"starts a segment, empty = one per stream">>      segment_filter;

    mutable A<gr::Size_t, "n passed", Doc<"samples emitted">>                     n_passed         = 0U;
    mutable A<gr::Size_t, "n skipped", Doc<"samples discarded">>                  n_skipped        = 0U;
    mutable A<gr::Size_t, "n segments ended", Doc<"runs a failing sample ended">> n_segments_ended = 0U;

    using MatchState = gr::trigger::BasicTriggerNameCtxMatcher::MatchState;

    Comparison _comparison = takes ? Comparison::less : Comparison::greater;
    MatchState _starts{};
    bool       _segmented      = false;
    gr::Size_t _settings_epoch = 0U;

    GR_MAKE_REFLECTABLE(WhileHolds, evtIn, in, out, predicate, threshold, expression, segment_filter, n_passed, n_skipped, n_segments_ended, _comparison, _starts, _segmented, _settings_epoch);

    mutable detail::SamplePredicate<T> _test;
    detail::ErrorMemory                _deferredError{};
    mutable bool                       _inRun = true;
    mutable MatchState                 _startsMatching{};
    mutable gr::Size_t                 _stateEpoch = std::numeric_limits<gr::Size_t>::max();

    void start() {
        _stateEpoch = std::numeric_limits<gr::Size_t>::max();
        detail::sendDeferredError(*this);
    }

    void settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& /*newSettings*/) {
        if (const auto refused = _test.configure(predicate.value, expression.value, threshold.value)) {
            detail::reportError(*this, "settingsChanged()", *refused);
        }
        _comparison     = _test.comparison;
        _segmented      = detail::compileOptionalFilter(*this, segment_filter.value, std::string_view{}, _starts);
        _settings_epoch = _settings_epoch + 1U;
    }

    [[nodiscard]] std::string_view hostOnlyReason() const noexcept { return _test.hostOnlyReason(); }

    [[nodiscard]] gr::work::Status processBulk(gr::InputSpanLike auto& evtSpan, gr::InputSpanLike auto& inSpan, gr::OutputSpanLike auto& outSpan) const {
        constexpr bool kOnHost = !gr::device::kIsDeviceSpan<std::remove_cvref_t<decltype(inSpan)>>;
        if (_stateEpoch != _settings_epoch) {
            _inRun          = true;
            _startsMatching = _starts;
            _stateEpoch     = _settings_epoch;
        }
        for (const gr::property_map_view& event : evtSpan) {
            _inRun = _inRun || (_segmented && !event.empty() && detail::matches(_startsMatching, event));
        }
        std::ignore = evtSpan.consume(evtSpan.size());

        const auto  tags   = inSpan.rawTags();
        auto        tag    = std::ranges::begin(tags);
        std::size_t passed = 0UZ;
        std::size_t seen   = 0UZ;
        while (seen < inSpan.size() && passed < outSpan.size()) {
            for (; tag != std::ranges::end(tags) && (*tag).index - inSpan.streamIndex <= seen; ++tag) {
                _inRun = _inRun || (_segmented && detail::matches(_startsMatching, gr::property_map_view{(*tag).map}));
            }
            const bool holds = _inRun && detail::passes<kOnHost>(_test, _comparison, inSpan[seen], threshold.value);
            if (_inRun && !holds) {
                _inRun           = false;
                n_segments_ended = n_segments_ended + 1U;
            }
            if (takes ? !holds : holds) {
                ++seen;
                n_skipped = n_skipped + 1U;
                continue;
            }
            outSpan[passed++] = inSpan[seen++];
        }
        n_passed = n_passed + static_cast<gr::Size_t>(passed);

        outSpan.publish(passed);
        if (!inSpan.consume(seen)) {
            return gr::work::Status::ERROR;
        }
        if (takes && !_inRun && !_segmented) {
            return gr::work::Status::DONE;
        }
        return gr::work::Status::OK;
    }
};

template<typename T>
using TakeWhile = WhileHolds<T, true>;

template<typename T>
using SkipWhile = WhileHolds<T, false>;

template<typename T>
struct SampleFilter : gr::Block<SampleFilter<T>, gr::NoTagPropagation> {
    using Description = Doc<R"(@brief pass the samples that satisfy a test, drop the rest [filter]

    in   ─2──30──22──5──60──1─▶    filter
    out  ────30──22────60─────▶    predicate = greater, threshold = 10

 [1] example: https://rxmarbles.com/#filter
 [2] detailed documentation: https://reactivex.io/documentation/operators/filter.html
)">;
    using Icon        = gr::BlockIcon<gr::glyph::kCompare, gr::BlockShape::diamond>;

    template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
    using A = gr::Annotated<U, description, Arguments...>;

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    A<std::pmr::string, "predicate", Doc<"greater|greaterEqual|less|lessEqual|equal|notEqual">>  predicate = std::pmr::string("greater");
    A<double, "threshold", Doc<"the value a sample is compared against">>                        threshold = 0.;
    A<std::pmr::string, "expression", Doc<"ExprTk in x and threshold, empty = use 'predicate'">> expression;

    mutable A<gr::Size_t, "n passed", Doc<"samples forwarded">>             n_passed  = 0U;
    mutable A<gr::Size_t, "n dropped", Doc<"samples that failed the test">> n_dropped = 0U;

    Comparison _comparison = Comparison::greater;

    GR_MAKE_REFLECTABLE(SampleFilter, in, out, predicate, threshold, expression, n_passed, n_dropped, _comparison);

    mutable detail::SamplePredicate<T> _test;
    detail::ErrorMemory                _deferredError{};

    void start() { detail::sendDeferredError(*this); }

    void settingsChanged(const gr::property_map& /*oldSettings*/, const gr::property_map& /*newSettings*/) {
        if (const auto refused = _test.configure(predicate.value, expression.value, static_cast<T>(threshold))) {
            detail::reportError(*this, "settingsChanged()", *refused);
        }
        _comparison = _test.comparison;
    }

    void reset() {
        n_passed  = 0U;
        n_dropped = 0U;
    }

    [[nodiscard]] std::string_view hostOnlyReason() const noexcept { return _test.hostOnlyReason(); }

    [[nodiscard]] gr::work::Status processBulk(gr::InputSpanLike auto& inSpan, gr::OutputSpanLike auto& outSpan) const {
        constexpr bool    kOnHost  = !gr::device::kIsDeviceSpan<std::remove_cvref_t<decltype(inSpan)>>;
        const std::size_t nSamples = std::min(inSpan.size(), outSpan.size());
        auto              tags     = inSpan.rawTags();
        auto              next     = std::ranges::begin(tags);
        std::size_t       emitted  = 0UZ;
        for (std::size_t i = 0UZ; i < nSamples; ++i) {
            const auto here = next;
            while (next != std::ranges::end(tags) && (*next).index <= inSpan.streamIndex + i) {
                ++next;
            }
            const bool passes = detail::passes<kOnHost>(_test, _comparison, inSpan[i], static_cast<T>(threshold));
            if (!passes) {
                n_dropped = n_dropped + 1U;
                continue;
            }
            for (auto tag = here; tag != next; ++tag) {
                if ((*tag).index == inSpan.streamIndex + i) {
                    outSpan.publishTag(gr::property_map_view{(*tag).map}, emitted);
                }
            }
            outSpan[emitted++] = inSpan[i];
            n_passed           = n_passed + 1U;
        }

        outSpan.publish(emitted);
        if (!inSpan.consume(nSamples)) {
            return gr::work::Status::ERROR;
        }
        return gr::work::Status::OK;
    }
};

} // namespace gr::blocks::trigger

#endif // GNURADIO_TRIGGER_PREDICATE_HPP
