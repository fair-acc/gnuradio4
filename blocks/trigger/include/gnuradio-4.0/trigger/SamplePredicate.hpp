#ifndef GNURADIO_TRIGGER_SAMPLEPREDICATE_HPP
#define GNURADIO_TRIGGER_SAMPLEPREDICATE_HPP

#include <concepts>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

#include <gnuradio-4.0/algorithm/Expression.hpp>
#include <gnuradio-4.0/trigger/SampleTest.hpp>

namespace gr::blocks::trigger::detail {

template<typename T>
struct ExpressionFor {
    using type = std::monostate;
};

template<gr::algorithm::ExpressionValueType T>
struct ExpressionFor<T> {
    using type = gr::algorithm::Expression<T>;
};

template<typename T>
struct SamplePredicate {
    Comparison comparison = Comparison::greater;
    T          threshold  = T{};
    bool       compiled   = false;

    T                               _sample = T{};
    typename ExpressionFor<T>::type _expression;

    [[nodiscard]] std::optional<std::string> configure(std::string_view predicate, std::string_view expression, T threshold_) {
        threshold = threshold_;
        compiled  = false;
        if (const auto named = parseComparison(predicate)) {
            comparison = *named;
        } else {
            return std::format("predicate '{}' refused (not a comparison name); keeping '{}'", predicate, gr::meta::enumName(comparison).value_or(""));
        }
        if (expression.empty()) {
            return std::nullopt;
        }
        if constexpr (!gr::algorithm::ExpressionValueType<T>) {
            return std::string("an expression needs a float or double sample type; the comparison is used instead");
        } else {
            _expression = gr::algorithm::Expression<T>{};
            _expression.bindVariable("x", _sample);
            _expression.bindVariable("threshold", threshold);
            if (const auto built = _expression.compile(expression); !built) {
                return built.error().message;
            }
            compiled = true;
            return std::nullopt;
        }
    }

    [[nodiscard]] std::string_view hostOnlyReason() const noexcept { return compiled ? "an ExprTk 'expression' runs on the host only" : ""; }

    [[nodiscard]] bool operator()(const T& sample) {
        if constexpr (gr::algorithm::ExpressionValueType<T>) {
            if (compiled) {
                _sample = sample;
                return _expression.evaluate() != T{};
            }
        }
        return holds(comparison, sample, threshold);
    }
};

/**
 * a body's test of one sample: the whole predicate on the host; in a kernel, which `hostOnlyReason` keeps from an
 * expression, the comparison the settings give
 */
template<bool onHost, typename T>
[[nodiscard]] bool passes(SamplePredicate<T>& test, Comparison comparison, const T& sample, const T& threshold) {
    if constexpr (onHost) {
        return test(sample);
    } else {
        return holds(comparison, sample, threshold);
    }
}

} // namespace gr::blocks::trigger::detail

#endif // GNURADIO_TRIGGER_SAMPLEPREDICATE_HPP
