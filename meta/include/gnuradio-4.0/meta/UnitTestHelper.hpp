#ifndef UNITTESTHELPER_HPP
#define UNITTESTHELPER_HPP

#include <algorithm>
#include <boost/ut.hpp>
#include <concepts>
#include <cstddef>
#include <expected>
#include <format>
#include <future>
#include <ranges>
#include <sstream>
#include <utility>

#include <gnuradio-4.0/LifeCycle.hpp>
#include <gnuradio-4.0/Message.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

#include "formatter.hpp"

#if defined(_WIN32)
#include <windows.h>
[[maybe_unused]] inline const int _set_console_output = [] {
    SetConsoleOutputCP(CP_UTF8);
    return 0;
}();
#endif

namespace gr::test {
using namespace boost::ut;

template<typename T>
concept HasSize = requires(const T c) {
    { c.size() } -> std::convertible_to<std::size_t>;
};

template<typename T>
concept Collection = std::ranges::range<T> && HasSize<T> && !std::is_convertible_v<T, std::string_view> && !std::is_same_v<std::remove_cvref_t<T>, std::string>;
} // namespace gr::test

namespace boost::ut {
template<gr::test::Collection RangeLHS, gr::test::Collection RangeRHS>
requires std::is_same_v<std::ranges::range_value_t<RangeLHS>, std::ranges::range_value_t<RangeRHS>>
auto eq(const RangeLHS& lhs, const RangeRHS& rhs);

template<gr::test::Collection RangeLHS, gr::test::Collection RangeRHS, typename T = std::ranges::range_value_t<RangeRHS>>
requires std::is_same_v<std::ranges::range_value_t<RangeLHS>, std::ranges::range_value_t<RangeRHS>>
auto eq(const RangeLHS& lhs, const RangeRHS& rhs, T tolerance);

template<typename Enum>
requires std::is_enum_v<Enum>
auto eq(Enum lhs, Enum rhs);

// Boost.UT uses its own source_location fallback on Apple libc++, so bridge
// std::source_location call sites only when the two types differ.
#if defined(_LIBCPP_APPLE_CLANG_VER)
template<class TExpr>
requires(!std::same_as<reflection::source_location, std::source_location> && (type_traits::is_op<TExpr> || concepts::explicitly_convertible_to<TExpr, bool>))
constexpr auto expect(const TExpr& expr, const std::source_location& sl) {
    return boost::ut::expect(expr, reflection::source_location::current(sl.file_name(), static_cast<int>(sl.line())));
}
#endif
} // namespace boost::ut

namespace gr::test {
using namespace boost::ut;

struct eq_collection_result {
    bool                 success{};
    std::string          message{};
    std::source_location location = std::source_location::current();

    operator bool() const { return success; }

    friend std::ostream& operator<<(std::ostream& os, const eq_collection_result& r) { return os << r.message; }
};

template<Collection RangeLHS, Collection RangeRHS>
requires std::is_same_v<std::ranges::range_value_t<RangeLHS>, std::ranges::range_value_t<RangeRHS>>
auto eq_collections(const RangeLHS& LHS, const RangeRHS& RHS, std::size_t contextWindow = 3, std::source_location location = std::source_location::current()) -> eq_collection_result {
    const auto sizeLHS = LHS.size();
    const auto sizeRHS = RHS.size();
    if (sizeLHS != sizeRHS) {
        return {false, std::format("Collections size mismatch: LHS.size()={}, RHS.size()={}", sizeLHS, sizeRHS), location};
    }

    auto firstMismatch = std::ranges::mismatch(LHS, RHS);
    if (firstMismatch.in1 == LHS.end()) { // ferfect match
        return {true, std::format("Collections match ({} elements)", sizeLHS), location};
    }

    // define context window around first mismatched value
    const std::ptrdiff_t idx         = std::distance(LHS.begin(), firstMismatch.in1);
    const std::ptrdiff_t ctxStartIdx = idx < static_cast<std::ptrdiff_t>(contextWindow) ? 0 : (idx - static_cast<std::ptrdiff_t>(contextWindow));
    const std::ptrdiff_t ctxStopIdx  = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(sizeLHS), idx + static_cast<std::ptrdiff_t>(contextWindow) + 1);

    std::ostringstream ctxLHS, ctxRHS;
    for (auto i = ctxStartIdx; i < ctxStopIdx; ++i) {
        ctxLHS << *std::ranges::next(std::ranges::begin(LHS), i) << ' ';
        ctxRHS << *std::ranges::next(std::ranges::begin(RHS), i) << ' ';
    }

    return {false,
        std::format("Collections differ at index={0}; LHS[{0}]={1} vs RHS[{0}]={2}\n"
                    "Context window [{3}, {4}]:\n  left:  {5}\n  right: {6}",
            idx, *firstMismatch.in1, *firstMismatch.in2, ctxStartIdx, ctxStopIdx - 1, ctxLHS.str(), ctxRHS.str()),
        location};
}

template<Collection RangeLHS, Collection RangeRHS, typename T = std::ranges::range_value_t<RangeRHS>>
requires std::is_same_v<std::ranges::range_value_t<RangeLHS>, std::ranges::range_value_t<RangeRHS>>
auto approx_collections(const RangeLHS& LHS, const RangeRHS& RHS, T tolerance, std::size_t contextWindow = 3, std::source_location location = std::source_location::current()) -> eq_collection_result {
    const auto sizeLHS = LHS.size();
    const auto sizeRHS = RHS.size();
    if (sizeLHS != sizeRHS) {
        return {false, std::format("Collections size mismatch: LHS.size()={}, RHS.size()={}", sizeLHS, sizeRHS), location};
    }

    const auto pred = [tolerance](auto const& lhsValue, auto const& rhsValue) noexcept {
        auto diff = (lhsValue > rhsValue) ? lhsValue - rhsValue : rhsValue - lhsValue;
        return diff <= tolerance;
    };

    // define context window around first mismatched value with custom predicate
    auto firstMismatch = std::ranges::mismatch(LHS, RHS, pred);
    if (firstMismatch.in1 == LHS.end()) {
        return {true, std::format("Collections approx match ({} elements) within tolerance={}", sizeLHS, tolerance), location};
    }

    // define context window around first mismatched value
    const std::ptrdiff_t idx         = std::distance(LHS.begin(), firstMismatch.in1);
    const std::ptrdiff_t ctxStartIdx = idx < static_cast<std::ptrdiff_t>(contextWindow) ? 0 : (idx - static_cast<std::ptrdiff_t>(contextWindow));
    const std::ptrdiff_t ctxStopIdx  = std::min<std::ptrdiff_t>(static_cast<std::ptrdiff_t>(sizeLHS), idx + static_cast<std::ptrdiff_t>(contextWindow) + 1);

    std::ostringstream ctxLHS, ctxRHS;
    for (auto i = ctxStartIdx; i < ctxStopIdx; ++i) {
        ctxLHS << *std::ranges::next(std::ranges::begin(LHS), i) << ' ';
        ctxRHS << *std::ranges::next(std::ranges::begin(RHS), i) << ' ';
    }

    return {false,
        std::format("Collections differ (approx) at index={0}; LHS[{0}]={1} vs RHS[{0}]={2} (tolerance={3})\n"
                    "Context window [{4}, {5}]:\n  left:  {6}\n  right: {7}",
            idx, *firstMismatch.in1, *firstMismatch.in2, tolerance, ctxStartIdx, ctxStopIdx - 1, ctxLHS.str(), ctxRHS.str()),
        location};
}

namespace thread_pool {

/// Runs f() in a thread and returns a future you can join on
template<typename Func>
auto execute(std::string threadName, Func&& f) -> std::future<std::invoke_result_t<std::decay_t<Func>>> {
    using FuncResultType = std::invoke_result_t<std::decay_t<Func>>;
    std::promise<FuncResultType> promise;
    std::future<FuncResultType>  future = promise.get_future();

    auto lambda = [f, promise = std::move(promise), threadName] mutable {
        gr::thread_pool::thread::setThreadName(threadName);
        if constexpr (std::is_void_v<FuncResultType>) {
            f();
            promise.set_value();
        } else {
            promise.set_value(f());
        }
    };

    gr::thread_pool::Manager::defaultCpuPool()->execute(std::move(lambda));
    return future;
}

/// Runs the Scheduler's runAndWait() in a thread and returns a future you can join on
template<typename TScheduler>
std::future<std::expected<void, gr::Error>> executeScheduler(std::string threadName, TScheduler& sched) {
    auto f = [&sched] -> std::expected<void, Error> { return sched.runAndWait(); };
    return execute(threadName, std::move(f));
}

/// Stops the scheduler and waits for its runs when the scope ends, also when a fatal expectation unwinds the test:
/// a scheduler must not be destroyed while runAndWait() still runs on another thread. Declare it after the scheduler and the runs.
template<typename TScheduler, typename TRuns>
[[nodiscard]] auto stopAndJoinAtExit(TScheduler& sched, TRuns& runs) {
    return gr::on_scope_exit{[&sched, &runs] {
        if (gr::lifecycle::isActive(sched.state())) {
            sched.requestStop();
        }
        const auto joinRun = [](auto& run) {
            if (run.valid()) {
                run.wait();
            }
        };
        if constexpr (std::ranges::range<TRuns>) {
            std::ranges::for_each(runs, joinRun);
        } else {
            joinRun(runs);
        }
    }};
}

} // namespace thread_pool

template<typename T>
auto getValueOrFail(const gr::Value& value, std::source_location sourceLocation = std::source_location::current()) {
    if constexpr (std::is_same_v<T, std::string>) {
        auto str = value.value_or(std::string_view{});
        if (str.data() != nullptr) {
            return std::string(str);
        }

    } else if constexpr (meta::array_or_vector_type<T>) {
        using TValue      = typename T::value_type;
        using TTensorElem = std::conditional_t<std::is_same_v<TValue, std::string>, Value, TValue>;
        auto tensor       = value.template get_if<TensorView<TTensorElem>>();

        auto sizeOk = [&] {
            if (!tensor) {
                return false;
            }
            if constexpr (meta::array_type<T>) {
                return tensor->size() == std::tuple_size_v<T>;
            } else {
                return true;
            }
        };

        if (sizeOk()) {
            T result;
            if constexpr (std::is_same_v<TValue, std::string>) {
                if constexpr (!meta::array_type<T>) {
                    result.resize(tensor->size());
                }
                std::ranges::transform(*tensor, result.begin(), [](const Value& v) { return v.value_or(std::string()); });
                return result;
            } else {
                if (auto conversionResult = pmt::assignTo(result, *tensor); conversionResult) {
                    return result;
                }
            }
        }

    } else if constexpr (std::is_same_v<T, gr::ValueMap>) {
        // Q1 inversion: get_if<ValueMap>() returns std::optional<ValueMap> view-mode; materialise
        // into owning copy before returning so it survives the source value going out of scope.
        if (auto opt = value.get_if<gr::ValueMap>()) {
            return opt->owned();
        }
    } else if constexpr (gr::TensorLike<T>) {
        // Appendix B: owning materialisation goes through value_or<Tensor<U>>(default), which
        // routes internally through get_if<TensorView<U>>().owned(_resource).
        T result = value.template value_or<T>(T{});
        if (value.is_tensor()) {
            return result;
        }
    } else {
        if (auto ptr = value.get_if<T>(); ptr != nullptr) {
            return *ptr;
        }
    }

    expect(false) << std::format("Required type not stored in value {}:{}", sourceLocation.file_name(), sourceLocation.line()) << fatal;
    std::unreachable(); // a fatal expectation ends the test
}

template<typename T>
auto getValueOrFail(const std::same_as<std::optional<gr::Value>> auto& value, std::source_location sourceLocation = std::source_location::current()) {
    if (!value) {
        expect(false) << std::format("Required value missing {}:{}", sourceLocation.file_name(), sourceLocation.line()) << fatal;
        std::unreachable(); // a fatal expectation ends the test
    }
    return getValueOrFail<T>(*value, sourceLocation);
}

} // namespace gr::test

template<gr::test::Collection RangeLHS, gr::test::Collection RangeRHS>
requires std::is_same_v<std::ranges::range_value_t<RangeLHS>, std::ranges::range_value_t<RangeRHS>>
auto boost::ut::eq(const RangeLHS& lhs, const RangeRHS& rhs) {
    return gr::test::eq_collections(lhs, rhs);
}

template<gr::test::Collection RangeLHS, gr::test::Collection RangeRHS, typename T>
requires std::is_same_v<std::ranges::range_value_t<RangeLHS>, std::ranges::range_value_t<RangeRHS>>
auto boost::ut::eq(const RangeLHS& lhs, const RangeRHS& rhs, T tolerance) {
    return gr::test::approx_collections(lhs, rhs, tolerance);
}

template<typename Enum>
requires std::is_enum_v<Enum>
auto boost::ut::eq(Enum lhs, Enum rhs) {
    return lhs == rhs;
}

template<typename Enum>
requires std::is_enum_v<Enum>
std::ostream& operator<<(std::ostream& os, Enum e) {
    if (auto name = gr::meta::enumName(e); name.has_value()) {
        return os << *name;
    }
    return os << static_cast<std::underlying_type_t<Enum>>(e);
}

#endif // UNITTESTHELPER_HPP
