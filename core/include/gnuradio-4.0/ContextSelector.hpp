#ifndef GNURADIO_CONTEXTSELECTOR_HPP
#define GNURADIO_CONTEXTSELECTOR_HPP

#include <algorithm>
#include <concepts>
#include <optional>
#include <ranges>
#include <string_view>
#include <type_traits>

#include "gnuradio-4.0/FairSelector.hpp"

namespace gr {

/**
 * `isSelector` claims a spelling; `parse` is nullopt for an unclaimed or malformed one; `concrete.matches(pattern)`;
 * `isCompatibleWith`: some context matches both; `rank() >= 0`, higher is more specific. Crosses to a device by value.
 */
template<typename S>
concept ContextSelector = std::is_trivially_copyable_v<S> && requires(const S selector, std::string_view context) {
    { S::isSelector(context) } -> std::same_as<bool>;
    { S::parse(context) } -> std::same_as<std::optional<S>>;
    { selector.matches(selector) } -> std::same_as<bool>;
    { selector.isCompatibleWith(selector) } -> std::same_as<bool>;
    { selector.rank() } -> std::same_as<int>;
};

using DefaultContextSelector = FairSelector; // the one place to exchange the default
static_assert(ContextSelector<DefaultContextSelector>);

namespace context_selector {

/// false: `S` claims the spelling but cannot parse it
template<ContextSelector S = DefaultContextSelector>
[[nodiscard]] constexpr bool isValid(std::string_view context) noexcept {
    return !S::isSelector(context) || S::parse(context).has_value();
}

/// whether `context` is one `pattern` selects; nullopt: `pattern` is not a selector
template<ContextSelector S = DefaultContextSelector>
[[nodiscard]] constexpr std::optional<bool> selects(std::string_view pattern, std::string_view context) noexcept {
    const std::optional<S> wanted = S::parse(pattern);
    if (!wanted) {
        return std::nullopt;
    }
    const std::optional<S> concrete = S::parse(context);
    return concrete.has_value() && concrete->matches(*wanted);
}

/// the candidate `context` selects: the one spelled exactly like it, else the highest-ranked selector it matches; `end` if none
template<ContextSelector S = DefaultContextSelector, std::ranges::forward_range TCandidates>
requires std::convertible_to<std::ranges::range_reference_t<TCandidates>, std::string_view>
[[nodiscard]] constexpr std::ranges::borrowed_iterator_t<TCandidates> bestMatch(TCandidates&& candidates, std::string_view context) {
    const auto spelledAlike = [context](std::string_view candidate) { return candidate == context; };
    if (const auto exact = std::ranges::find_if(candidates, spelledAlike); exact != std::ranges::end(candidates)) {
        return exact;
    }
    const std::optional<S> concrete = S::parse(context);
    if (!concrete) {
        return std::ranges::end(candidates);
    }
    const auto rankIfMatched = [&concrete](std::string_view candidate) {
        const std::optional<S> pattern = S::parse(candidate);
        return pattern.has_value() && concrete->matches(*pattern) ? pattern->rank() : -1;
    };
    const auto best = std::ranges::max_element(candidates, {}, rankIfMatched);
    return best != std::ranges::end(candidates) && rankIfMatched(*best) >= 0 ? best : std::ranges::end(candidates);
}

/// a candidate `bestMatch` could not tell apart from `context`: spelled otherwise, a selector of equal rank, and some context matches both; `end` if none
template<ContextSelector S = DefaultContextSelector, std::ranges::forward_range TCandidates>
requires std::convertible_to<std::ranges::range_reference_t<TCandidates>, std::string_view>
[[nodiscard]] constexpr std::ranges::borrowed_iterator_t<TCandidates> ambiguousWith(TCandidates&& candidates, std::string_view context) {
    const std::optional<S> selector = S::parse(context);
    const auto             rivals   = [&](std::string_view candidate) {
        const std::optional<S> other         = S::parse(candidate);
        const bool             bothSelectors = selector.has_value() && other.has_value();
        return candidate != context && bothSelectors && other->rank() == selector->rank() && other->isCompatibleWith(*selector);
    };
    return std::ranges::find_if(candidates, rivals);
}

} // namespace context_selector
} // namespace gr

#endif // GNURADIO_CONTEXTSELECTOR_HPP
