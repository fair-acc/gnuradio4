#ifndef GNURADIO_FAIRSELECTOR_HPP
#define GNURADIO_FAIRSELECTOR_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <string_view>
#include <type_traits>

namespace gr {

/**
 * A FAIR timing selector `FAIR.SELECTOR.C=<chain>:T=<group>:S=<sequence>:P=<process>` [1, §3.3]: as a pattern, a missing, `ALL` or `*`
 * component (or -1) is a wildcard; a context string that does not start with the prefix is not a selector and compares exactly.
 * Grammar after OpenCMW's `TimingCtx` [2]: prefix, keys and `ALL` in any case, components in any order, each at most once.
 * Specificity follows the hierarchy chain ⊃ sequence ⊃ process; the timing group only filters and breaks ties.
 * Callable in a device kernel: trivially copyable, no allocation, no exception.
 *
 * [1] FAIR Service Middleware, v1.0, 2020. [2] https://github.com/fair-acc/opencmw-cpp, src/core/include/TimingCtx.hpp
 */
struct FairSelector {
    static constexpr std::int32_t     kAny    = -1;
    static constexpr std::string_view kPrefix = "FAIR.SELECTOR.";

    std::int32_t chain    = kAny; // C: beam production chain (BPC)
    std::int32_t group    = kAny; // T: timing group
    std::int32_t sequence = kAny; // S
    std::int32_t process  = kAny; // P: beam process

    bool operator==(const FairSelector&) const = default;

    [[nodiscard]] static constexpr bool isSelector(std::string_view context) noexcept {
        const bool longEnough = context.size() >= kPrefix.size();
        return longEnough && equalsIgnoringCase(std::string_view{context.data(), kPrefix.size()}, kPrefix);
    }

    /// nullopt: not a selector, or one that breaks the grammar
    [[nodiscard]] static constexpr std::optional<FairSelector> parse(std::string_view context) noexcept {
        if (!isSelector(context)) {
            return std::nullopt;
        }
        context.remove_prefix(kPrefix.size()); // not `substr`, whose out-of-range throw a device kernel cannot carry
        const auto isWildcard = [](std::string_view text) noexcept { return text == "*" || equalsIgnoringCase(text, "ALL"); };
        if (isWildcard(context)) {
            return FairSelector{};
        }

        const auto parseValue = [&isWildcard](std::string_view digits) noexcept -> std::optional<std::int32_t> { // not std::from_chars: unavailable in a device kernel
            if (isWildcard(digits)) {
                return kAny;
            }
            const bool isNegative = digits.starts_with('-');
            if (isNegative) {
                digits.remove_prefix(1UZ);
            }
            if (digits.empty()) {
                return std::nullopt;
            }
            constexpr std::int64_t kLimit = std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1;
            std::int64_t           value  = 0;
            for (const char digit : digits) {
                if (digit < '0' || digit > '9') {
                    return std::nullopt;
                }
                value = 10 * value + (digit - '0');
                if (value > kLimit) {
                    return std::nullopt;
                }
            }
            const std::int64_t signedValue = isNegative ? -value : value;
            if (signedValue >= kLimit) {
                return std::nullopt;
            }
            return static_cast<std::int32_t>(signedValue);
        };

        constexpr std::string_view    kKeys = "CTSP"; // in the order of the fields
        std::array<std::int32_t, 4UZ> components{kAny, kAny, kAny, kAny};
        std::array<bool, 4UZ>         isSeen{};
        // `find_if`, not `find`: `find` lowers to `memchr`, which a device kernel cannot call
        const auto isColon = [](char c) noexcept { return c == ':'; };
        while (true) {
            const auto       colon = std::ranges::find_if(context, isColon);
            std::string_view segment{context.begin(), colon};
            if (segment.size() < 3UZ || segment[1] != '=') {
                return std::nullopt;
            }
            const auto key = std::ranges::find_if(kKeys, [wanted = toUpper(segment[0])](char k) noexcept { return k == wanted; });
            if (key == kKeys.end()) {
                return std::nullopt;
            }
            const auto index = static_cast<std::size_t>(std::ranges::distance(kKeys.begin(), key));
            if (isSeen[index]) {
                return std::nullopt;
            }
            segment.remove_prefix(2UZ);
            const std::optional<std::int32_t> value = parseValue(segment);
            if (!value) {
                return std::nullopt;
            }
            isSeen[index]     = true;
            components[index] = *value;

            if (colon == context.end()) {
                return FairSelector{.chain = components[0], .group = components[1], .sequence = components[2], .process = components[3]};
            }
            context = std::string_view{std::next(colon), context.end()};
        }
    }

    /// `*this` a concrete context, `pattern` a pattern: every component `pattern` sets has the same value here
    [[nodiscard]] constexpr bool matches(const FairSelector& pattern) const noexcept {
        const auto fits = [](std::int32_t concrete, std::int32_t wanted) noexcept { return wanted == kAny || concrete == wanted; };
        return fits(chain, pattern.chain) && fits(group, pattern.group) && fits(sequence, pattern.sequence) && fits(process, pattern.process);
    }

    /// some concrete context matches both: no component set in both with different values
    [[nodiscard]] constexpr bool isCompatibleWith(const FairSelector& other) const noexcept {
        const auto agree = [](std::int32_t a, std::int32_t b) noexcept { return a == kAny || b == kAny || a == b; };
        return agree(chain, other.chain) && agree(group, other.group) && agree(sequence, other.sequence) && agree(process, other.process);
    }

    /// the deepest level set decides (process > sequence > chain); a set timing group breaks a tie
    [[nodiscard]] constexpr int rank() const noexcept {
        const std::array<std::int32_t, 3UZ> levels{chain, sequence, process};
        const auto                          deepestSet = std::ranges::find_if(levels.rbegin(), levels.rend(), [](std::int32_t level) { return level != kAny; });
        const int                           depth      = static_cast<int>(std::distance(deepestSet, levels.rend()));
        return 2 * depth + (group != kAny ? 1 : 0);
    }

private:
    [[nodiscard]] static constexpr char toUpper(char c) noexcept { return c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c; }

    [[nodiscard]] static constexpr bool equalsIgnoringCase(std::string_view text, std::string_view upperCase) noexcept {
        return std::ranges::equal(text, upperCase, [](char a, char b) noexcept { return toUpper(a) == b; });
    }
};

static_assert(std::is_trivially_copyable_v<FairSelector>, "a selector crosses to a device by value");

} // namespace gr

#endif // GNURADIO_FAIRSELECTOR_HPP
