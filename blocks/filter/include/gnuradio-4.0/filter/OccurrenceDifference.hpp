#ifndef GNURADIO_FILTER_OCCURRENCE_DIFFERENCE_HPP
#define GNURADIO_FILTER_OCCURRENCE_DIFFERENCE_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <format>
#include <iterator>
#include <limits>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/DataSet.hpp>
#include <gnuradio-4.0/Tag.hpp>

namespace gr::filter {

GR_REGISTER_BLOCK(gr::filter::OccurrenceDifference, [T], [ float, double ])

template<std::floating_point T>
struct OccurrenceDifference : Block<OccurrenceDifference<T>, NoTagPropagation> {
    using Description = Doc<R""(@brief each B occurrence's aggregate minus the A aggregate before it, paired in carried time (`gr:ctx_time`),
with the variance of that difference.

`a` and `b` take `DataSetAverage` outputs: mean, biased variance and `n_datasets`.
A B pairs with the A of the latest `ctx_time` not after its own and at most `max_age` older.
It is decided once A shows an occurrence later than it by more than `max_lateness`, or A ends, and leaves in `ctx_time` order,
so, while nothing overflows, the result depends neither on which input arrives first nor on how arrivals are grouped into work calls.
The output, on the overlap of the two relative-time axes, holds mean_B − mean_A, then var_B/(n_B − 1) + var_A/(n_A − 1),
with B's meta information plus `a_ctx_time`, `n_a`, `n_b` and `coverage`; a side of one DataSet adds no variance and flags the pair `single_dataset`.
A DataSet flagged `ctx_reset` (its branch now serves another context) first drops what its input holds undecided.
Late, undated, unpaired and misaligned DataSets are left out and counted;
past `max_pending` held on an input its oldest is judged without waiting, with what the other input has shown.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kMinus>;

    static constexpr gr::Size_t kMaxPending    = 4096U;
    static constexpr double     kGridTolerance = 1e-3; // of a spacing: float axes round spacings ~1e-4 apart; a misaligned grid is off by a fraction

    PortIn<DataSet<T>, Async, Optional> a;
    PortIn<DataSet<T>, Async, Optional> b;
    PortOut<DataSet<T>, Async>          out;

    Annotated<double, "max age", Doc<"how much older than its B an A may be and still pair; 0 = no limit">, Unit<"s">>                   max_age      = 0.;
    Annotated<double, "max lateness", Doc<"how long after its ctx_time a DataSet may be decided; earlier ones wait as long">, Unit<"s">> max_lateness = 0.;
    Annotated<gr::Size_t, "max pending", Doc<"DataSets held per input before the oldest is judged">, Limits<1U, kMaxPending>>            max_pending  = 16U;

    Annotated<gr::Size_t, "n pairs">                                                                                    n_pairs          = 0U;
    Annotated<gr::Size_t, "n unpaired", Doc<"Bs with no A at most max_age before them">>                                n_unpaired       = 0U;
    Annotated<gr::Size_t, "n late", Doc<"DataSets older than their input's latest ctx_time by more than max_lateness">> n_late           = 0U;
    Annotated<gr::Size_t, "n undated", Doc<"DataSets without gr:ctx_time">>                                             n_undated        = 0U;
    Annotated<gr::Size_t, "n overflow", Doc<"DataSets judged without waiting, their input holding max_pending">>        n_overflow       = 0U;
    Annotated<gr::Size_t, "n mismatched", Doc<"pairs not of two signals each, or whose axes share no grid">>            n_mismatched     = 0U;
    Annotated<gr::Size_t, "n single dataset", Doc<"pairs flagged single_dataset">>                                      n_single_dataset = 0U;

    GR_MAKE_REFLECTABLE(OccurrenceDifference, a, b, out, max_age, max_lateness, max_pending, n_pairs, n_unpaired, n_late, n_undated, n_overflow, n_mismatched, n_single_dataset);

    struct Held {
        std::uint64_t at = 0U; // gr:ctx_time, ns
        DataSet<T>    dataSet;
    };

    std::deque<Held>             _as;      // by `at`, while a B may still pair with them
    std::deque<Held>             _waiting; // undecided Bs, by `at`
    std::deque<Held>             _decided; // differences, by their B's `at`
    std::optional<std::uint64_t> _latestA;
    std::optional<std::uint64_t> _latestB;
    bool                         _aEnded = false;
    bool                         _bEnded = false;

    std::expected<void, gr::Error> start() {
        if (!a.isConnected() || !b.isConnected()) {
            return std::unexpected(gr::Error("OccurrenceDifference compares two inputs: connect both a and b"));
        }
        return {};
    }

    void reset() {
        _as.clear();
        _waiting.clear();
        _decided.clear();
        _latestA.reset();
        _latestB.reset();
        _aEnded          = false;
        _bEnded          = false;
        n_pairs          = 0U;
        n_unpaired       = 0U;
        n_late           = 0U;
        n_undated        = 0U;
        n_overflow       = 0U;
        n_mismatched     = 0U;
        n_single_dataset = 0U;
    }

    gr::work::Status processBulk(InputSpanLike auto& aSpan, InputSpanLike auto& bSpan, OutputSpanLike auto& outSpan) {
        const std::uint64_t lateness = nanoseconds(max_lateness);
        const auto          floorOf  = [lateness](std::uint64_t latest) { return latest > lateness ? latest - lateness : 0U; };
        const auto          admit    = [&](const DataSet<T>& dataSet, std::deque<Held>& held, std::optional<std::uint64_t>& latest) {
            const property_map  noMeta;
            const property_map& meta    = dataSet.meta_information.empty() ? noMeta : dataSet.meta_information.front();
            const auto          details = property_map_view{meta}.get_if<property_map_view>(gr::tag::kTriggerMetaInfo.key());
            const auto          flags   = details ? details->get_if<property_map_view>(gr::tag::kAcquisitionFlags.key()) : std::optional<property_map_view>{};
            if (flags && flags->contains(gr::tag::kContextReset.shortKey())) {
                held.clear();
                latest.reset();
            }
            const std::uint64_t* at = property_map_view{meta}.get_if<std::uint64_t>(gr::tag::kContextTime.key());
            if (at == nullptr) {
                n_undated = n_undated + 1U;
                return;
            }
            if (latest && *at < floorOf(*latest)) {
                n_late = n_late + 1U;
                return;
            }
            latest = std::max(latest.value_or(0U), *at);
            held.insert(std::ranges::upper_bound(held, *at, {}, &Held::at), Held{.at = *at, .dataSet = dataSet});
        };
        for (const DataSet<T>& dataSet : aSpan) {
            admit(dataSet, _as, _latestA);
        }
        for (const DataSet<T>& dataSet : bSpan) {
            admit(dataSet, _waiting, _latestB);
        }
        _aEnded     = _aEnded || gr::endsStreamAt(a, aSpan.streamIndex + aSpan.size());
        _bEnded     = _bEnded || gr::endsStreamAt(b, bSpan.streamIndex + bSpan.size());
        std::ignore = aSpan.consume(aSpan.size());
        std::ignore = bSpan.consume(bSpan.size());

        while (!_waiting.empty() && (_aEnded || (_latestA && floorOf(*_latestA) > _waiting.front().at))) {
            decideOldest();
        }
        const std::optional<std::uint64_t> earliestUndecidedB = [&] -> std::optional<std::uint64_t> {
            const std::optional<std::uint64_t> earliestComingB = _bEnded ? std::numeric_limits<std::uint64_t>::max() : _latestB.transform(floorOf);
            return _waiting.empty() ? earliestComingB : std::min(earliestComingB.value_or(_waiting.front().at), _waiting.front().at);
        }();
        while (earliestUndecidedB && _as.size() > 1UZ && *earliestUndecidedB >= _as[1].at) {
            _as.pop_front();
        }
        while (_waiting.size() > max_pending.value) {
            decideOldest();
            n_overflow = n_overflow + 1U;
        }
        while (_as.size() > max_pending.value) {
            _as.pop_front();
            n_overflow = n_overflow + 1U;
        }

        std::size_t emitted = 0UZ;
        while (!_decided.empty() && emitted < outSpan.size() && (_bEnded || (_latestB && floorOf(*_latestB) >= _decided.front().at))) {
            outSpan[emitted++] = std::move(_decided.front().dataSet);
            _decided.pop_front();
        }
        outSpan.publish(emitted);
        return _aEnded && _bEnded && _waiting.empty() && _decided.empty() ? gr::work::Status::DONE : gr::work::Status::OK;
    }

    [[nodiscard]] static std::uint64_t nanoseconds(double seconds) { return seconds > 0. ? static_cast<std::uint64_t>(std::llround(seconds * 1e9)) : 0U; }

    void decideOldest() {
        const Held candidate = std::move(_waiting.front());
        _waiting.pop_front();
        const auto          after  = std::ranges::upper_bound(_as, candidate.at, {}, &Held::at);
        const std::uint64_t maxAge = nanoseconds(max_age);
        if (after == _as.begin() || (maxAge > 0U && candidate.at - std::prev(after)->at > maxAge)) {
            n_unpaired = n_unpaired + 1U;
            return;
        }
        std::optional<DataSet<T>> result = difference(std::prev(after)->dataSet, std::prev(after)->at, candidate.dataSet);
        if (!result) {
            n_mismatched = n_mismatched + 1U;
            return;
        }
        n_pairs = n_pairs + 1U;
        _decided.insert(std::ranges::upper_bound(_decided, candidate.at, {}, &Held::at), Held{.at = candidate.at, .dataSet = std::move(*result)});
    }

    [[nodiscard]] std::optional<DataSet<T>> difference(const DataSet<T>& before, std::uint64_t beforeAt, const DataSet<T>& occurrence) {
        const auto averagedValues = [](const DataSet<T>& dataSet) {
            const bool oneAxis = dataSet.axis_values.size() == 1UZ && !dataSet.axis_values[0].empty();
            return oneAxis && dataSet.signal_names.size() == 2UZ && dataSet.signal_values.size() == 2UZ * dataSet.axis_values[0].size();
        };
        if (!averagedValues(before) || !averagedValues(occurrence)) {
            return std::nullopt;
        }
        const std::span<const T> axisA{before.axis_values[0]};
        const std::span<const T> axisB{occurrence.axis_values[0]};
        const auto               spacingOf = [](std::span<const T> axis) -> std::optional<double> {
            if (axis.size() < 2UZ) {
                return std::nullopt;
            }
            return static_cast<double>(axis[1]) - static_cast<double>(axis[0]);
        };
        const std::optional<double> spacingA     = spacingOf(axisA);
        const std::optional<double> spacingB     = spacingOf(axisB);
        const double                spacing      = spacingA.value_or(spacingB.value_or(0.));
        const double                offset       = static_cast<double>(axisB[0]) - static_cast<double>(axisA[0]);
        const double                steps        = spacing != 0. ? offset / spacing : 0.;
        const bool                  equalSpacing = !spacingA || !spacingB || std::abs(*spacingA - *spacingB) <= kGridTolerance * std::abs(spacing);
        const bool                  wholeSteps   = std::abs(steps - std::round(steps)) <= kGridTolerance;
        const bool                  sameGrid     = spacing != 0. ? equalSpacing && wholeSteps : offset == 0.;
        if (!sameGrid) {
            return std::nullopt;
        }
        // B's sample j lies on A's sample j + shift
        const auto           shift = static_cast<std::ptrdiff_t>(std::round(steps));
        const auto           nA    = static_cast<std::ptrdiff_t>(axisA.size());
        const auto           nB    = static_cast<std::ptrdiff_t>(axisB.size());
        const std::ptrdiff_t first = std::max<std::ptrdiff_t>(0, -shift);
        const std::ptrdiff_t last  = std::min(nB, nA - shift);
        if (last <= first) {
            return std::nullopt;
        }
        const auto n = static_cast<std::size_t>(last - first);

        const auto countOf = [](const DataSet<T>& dataSet) {
            const property_map  noMeta;
            const property_map& meta = dataSet.meta_information.empty() ? noMeta : dataSet.meta_information.front();
            return meta.value_or<gr::Size_t>(kDataSetCountKey, gr::Size_t{1U});
        };
        const gr::Size_t nOfA    = countOf(before);
        const gr::Size_t nOfB    = countOf(occurrence);
        const T          weightA = nOfA > 1U ? T{1} / static_cast<T>(nOfA - 1U) : T{0};
        const T          weightB = nOfB > 1U ? T{1} / static_cast<T>(nOfB - 1U) : T{0};

        const T* meanA = before.signal_values.data();
        const T* varA  = meanA + nA;
        const T* meanB = occurrence.signal_values.data();
        const T* varB  = meanB + nB;

        DataSet<T> result = occurrence;
        result.extents    = {static_cast<std::int32_t>(n)};
        result.axis_values[0].assign(axisB.begin() + first, axisB.begin() + last);
        result.signal_values.resize(2UZ * n);
        for (std::size_t j = 0UZ; j < n; ++j) {
            const std::size_t jB        = static_cast<std::size_t>(first) + j;
            const std::size_t jA        = static_cast<std::size_t>(first + shift) + j;
            result.signal_values[j]     = meanB[jB] - meanA[jA];
            result.signal_values[n + j] = varB[jB] * weightB + varA[jA] * weightA;
        }
        const std::pmr::string differenceName(std::format("{} difference", occurrence.signal_names[0]));
        const std::pmr::string varianceName(std::format("{} of the difference", occurrence.signal_names[1]));
        result.signal_names = {differenceName, varianceName};
        result.signal_ranges.resize(2UZ);
        for (std::size_t signal = 0UZ; signal < 2UZ; ++signal) {
            const auto [low, high]       = std::ranges::minmax(std::span(result.signal_values).subspan(signal * n, n));
            result.signal_ranges[signal] = Range<T>{.min = low, .max = high};
        }
        property_map meta = occurrence.meta_information.empty() ? property_map{} : occurrence.meta_information.front();
        meta.insert_or_assign(std::string_view{"a_ctx_time"}, beforeAt);
        meta.insert_or_assign(std::string_view{"n_a"}, nOfA);
        meta.insert_or_assign(std::string_view{"n_b"}, nOfB);
        meta.insert_or_assign(std::string_view{"coverage"}, static_cast<float>(n) / static_cast<float>(std::max(nA, nB)));
        if (nOfA < 2U || nOfB < 2U) {
            n_single_dataset = n_single_dataset + 1U;
            gr::tag::setAcquisitionFlag(meta, "single_dataset");
        }
        result.meta_information.assign(2UZ, meta);
        const std::pmr::vector<typename DataSet<T>::idx_pmt_map> noEvents;
        result.timing_events.assign(2UZ, occurrence.timing_events.empty() ? noEvents : occurrence.timing_events.front());
        return result;
    }
};

} // namespace gr::filter

#endif // GNURADIO_FILTER_OCCURRENCE_DIFFERENCE_HPP
