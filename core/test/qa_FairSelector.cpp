#include <gnuradio-4.0/ContextSelector.hpp>

#include <boost/ut.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>

using gr::FairSelector;

namespace {
constexpr std::int32_t kAny = FairSelector::kAny;
constexpr FairSelector selector(int C, int S = kAny, int P = kAny, int T = kAny) { return {.chain = C, .group = T, .sequence = S, .process = P}; }
constexpr FairSelector kAll{};

// a second grammar, `RADAR.<mode>[<dwell>]`, each one character; `*` as mode is any mode
struct RadarSelector {
    char mode  = '*';
    char dwell = '*';

    static constexpr bool                         isSelector(std::string_view context) noexcept { return context.starts_with("RADAR."); }
    static constexpr std::optional<RadarSelector> parse(std::string_view context) noexcept {
        if (!isSelector(context) || context.size() < 7UZ || context.size() > 8UZ) {
            return std::nullopt;
        }
        return RadarSelector{.mode = context[6], .dwell = context.size() == 8UZ ? context[7] : '*'};
    }
    constexpr bool matches(const RadarSelector& pattern) const noexcept { return (pattern.mode == '*' || mode == pattern.mode) && (pattern.dwell == '*' || dwell == pattern.dwell); }
    constexpr bool isCompatibleWith(const RadarSelector& other) const noexcept {
        const auto agree = [](char a, char b) noexcept { return a == '*' || b == '*' || a == b; };
        return agree(mode, other.mode) && agree(dwell, other.dwell);
    }
    constexpr int rank() const noexcept { return (mode != '*' ? 1 : 0) + (dwell != '*' ? 1 : 0); }
};
} // namespace

// grammar, from OpenCMW's TimingCtx_tests.cpp ("Basic TimingCtx tests", "Basic TimingCtx ALL selector tests")
static_assert(FairSelector::parse("FAIR.SELECTOR.ALL") == kAll);
static_assert(FairSelector::parse("fair.selector.all") == kAll, "prefix, keys and ALL in any case");
static_assert(FairSelector::parse("FAIR.SELECTOR.C=-1:S=-1:P=-1:T=-1") == kAll, "-1 is the wildcard");
static_assert(FairSelector::parse("FAIR.SELECTOR.C=-1:S=-1:P=-1:T=0") != kAll);
static_assert(FairSelector::parse("FAIR.SELECTOR.C=1:S=2:P=3:T=4") == selector(1, 2, 3, 4));
static_assert(FairSelector::parse("FAIR.SELECTOR.T=4:P=3:S=2:C=1") == selector(1, 2, 3, 4), "components in any order");
static_assert(FairSelector::parse("FAIR.SELECTOR.c=1:s=ALL:p=all") == selector(1));
static_assert(FairSelector::parse("FAIR.SELECTOR.C=2") == selector(2));
static_assert(FairSelector::parse("FAIR.SELECTOR.C=1:S=*") == FairSelector::parse("FAIR.SELECTOR.C=1"), "* is the wildcard, as ALL and -1");
static_assert(FairSelector::parse("FAIR.SELECTOR.*") == kAll && FairSelector::parse("FAIR.SELECTOR.C=*:S=*:P=*:T=*") == kAll);
static_assert(!FairSelector::parse("FAIR.SELECTOR.C=**") && !FairSelector::parse("FAIR.SELECTOR.C=1*"), "* stands alone");
static_assert(gr::context_selector::selects("FAIR.SELECTOR.C=1:S=*", "FAIR.SELECTOR.C=1:S=2:P=3") == true && gr::context_selector::selects("FAIR.SELECTOR.C=*", "FAIR.SELECTOR.C=2") == true);
static_assert(FairSelector::parse("FAIR.SELECTOR.C=2147483647") == selector(2147483647));
static_assert(!FairSelector::parse("FAIR.SELECTOR.C0:S=1:P=2:T=3"));
static_assert(!FairSelector::parse("FAIR.SELECTOR.C0=:S=1:P=2:T=3"));
static_assert(!FairSelector::parse("FAIR.SELECTOR.C=0:S=1:P=2:T=ABC"));
static_assert(!FairSelector::parse("FAIR.SELECTOR.X=1"));
static_assert(!FairSelector::parse("NON_DEFAULT_SELECTOR.X=1"));
// stricter than TimingCtx, which reads "12abc" as 12 and lets a repeated key win last
static_assert(!FairSelector::parse("FAIR.SELECTOR.C=12abc"), "trailing characters are not a value");
static_assert(!FairSelector::parse("FAIR.SELECTOR.C=1:C=2"), "a component at most once");
static_assert(!FairSelector::parse("FAIR.SELECTOR.C=2147483648"), "beyond int32");
static_assert(!FairSelector::parse("FAIR.SELECTOR.C=1:"), "an empty component");
static_assert(!FairSelector::parse("FAIR.SELECTOR."));
static_assert(!FairSelector::parse("FAIR.SELECTOR.C=-"));
static_assert(!FairSelector::parse(""), "the default context is not a selector");
static_assert(!FairSelector::parse("ALL"), "TimingCtx's short forms are not selectors here: they are ordinary context names");
static_assert(!FairSelector::isSelector("FAIR.SELECTOR") && !FairSelector::parse("FAIR.SELECTOR"), "without its dot the prefix is an ordinary context name, not an invalid selector");
static_assert(FairSelector::isSelector("fair.selector.C=1") && !FairSelector::isSelector("FAIR.SELECTO") && !FairSelector::isSelector("context A"));

// matching, from OpenCMW's "TimingCtx matching tests" (TimingCtx(c, s, p, t) is selector(c, s, p, t) here)
constexpr FairSelector kConcrete = selector(0, 1, 2, 3);
static_assert(kConcrete.matches(kConcrete));
static_assert(kConcrete.matches(kAll));
static_assert(kConcrete.matches(selector(0)) && kConcrete.matches(selector(0, 1)) && kConcrete.matches(selector(0, 1, 2)));
static_assert(kConcrete.matches(selector(kAny, 1, 2)));
static_assert(!kConcrete.matches(selector(0, 0, 2)) && !kConcrete.matches(selector(0, 1, 0)));
static_assert(kAll.matches(kAll));
static_assert(!kAll.matches(selector(0, 1, 2)), "a wildcard is no value: a pattern that sets a component needs it set");
static_assert(selector(0, 1, 2).matches(kAll));

// compatibility: some concrete context matches both

// rank: the FAIR hierarchy, chain ⊃ sequence ⊃ process, the timing group as tie-break
static_assert(kAll.rank() == 0);
static_assert(selector(1, kAny, 2).rank() > selector(1, 3).rank(), "a set process outranks a set sequence, whatever else is set");
static_assert(selector(kAny, 3).rank() > selector(1, kAny, kAny, 4).rank(), "a set sequence outranks chain and group together");
static_assert(selector(1, 1, kAny, 5).rank() > selector(1, 1).rank(), "the timing group breaks a tie");

static_assert(selector(kAny, 2).rank() == selector(1, 2).rank(), "a set chain breaks no tie between two sequence selectors");
static_assert(selector(1, 1).isCompatibleWith(selector(1, kAny, 2)));
static_assert(!selector(1, 1).isCompatibleWith(selector(1, 2)));
static_assert(kAll.isCompatibleWith(selector(7, 7, 7, 7)));

// ambiguousWith: a selector that would rank as high as a stored one that some context matches as well
namespace {
constexpr std::array<std::string_view, 2UZ> kStoredSequences{"FAIR.SELECTOR.S=2", "FAIR.SELECTOR.C=1:S=3"};

constexpr bool isAmbiguous(std::string_view context) { return gr::context_selector::ambiguousWith(kStoredSequences, context) != kStoredSequences.end(); }
} // namespace
static_assert(isAmbiguous("FAIR.SELECTOR.C=1:S=2"), "equal rank, and C=1:S=2:P=1 matches both");
static_assert(isAmbiguous("FAIR.SELECTOR.S=2:C=1"));
static_assert(isAmbiguous("FAIR.SELECTOR.S=3"));
static_assert(!isAmbiguous("FAIR.SELECTOR.S=2"), "the same spelling is a new version, not a rival");
static_assert(!isAmbiguous("FAIR.SELECTOR.S=2:T=5"), "a set group ranks higher");
static_assert(!isAmbiguous("FAIR.SELECTOR.C=2:S=3"), "no context matches both");
static_assert(!isAmbiguous("FAIR.SELECTOR.S=2:P=1"));
static_assert(!isAmbiguous("room1"));

// bestMatch: of the stored contexts, the exact spelling, else the highest-ranked matching selector
namespace {
constexpr std::array<std::string_view, 5UZ> kStored{"", "FAIR.SELECTOR.C=1", "FAIR.SELECTOR.C=1:T=5", "FAIR.SELECTOR.P=3", "room1"};
constexpr std::ptrdiff_t                    bestFor(std::string_view context) {
    const auto found = gr::context_selector::bestMatch(kStored, context);
    return std::ranges::distance(kStored.begin(), found);
}
} // namespace
static_assert(bestFor("FAIR.SELECTOR.C=1:S=2:P=3:T=5") == 3, "a set process outranks chain and group together");
static_assert(bestFor("FAIR.SELECTOR.C=1:S=2:P=4:T=5") == 2, "the timing group breaks the tie between two chain selectors");
static_assert(bestFor("FAIR.SELECTOR.C=1:S=2:P=4") == 1, "a selector that sets the group needs it set");
static_assert(bestFor("FAIR.SELECTOR.C=1") == 1, "the exact spelling");
static_assert(bestFor("FAIR.SELECTOR.C=2:S=2:P=4") == 5, "no stored selector matches: end, the default context is the caller's");
static_assert(bestFor("room1") == 4);
static_assert(bestFor("room") == 5, "other contexts only by their exact spelling");
static_assert(bestFor("") == 0);
namespace {
constexpr std::array<std::string_view, 2UZ> kStoredTie{"FAIR.SELECTOR.C=1:S=2", "FAIR.SELECTOR.S=2:T=5"};
}
static_assert(*gr::context_selector::bestMatch(kStoredTie, "FAIR.SELECTOR.C=1:S=2:T=5") == kStoredTie[1], "the group, not the chain, breaks the tie");

const boost::ut::suite<"FairSelector"> fairSelectorTests = [] {
    using namespace boost::ut;

    "a selector parsed at run time equals the one parsed at compile time"_test = [] {
        constexpr std::array<std::string_view, 3UZ> kTexts{"FAIR.SELECTOR.C=1:S=2:P=3:T=4", "FAIR.SELECTOR.ALL", "FAIR.SELECTOR.P=7"};
        constexpr std::array<FairSelector, 3UZ>     kExpected{selector(1, 2, 3, 4), kAll, selector(kAny, kAny, 7)};
        for (std::size_t i = 0UZ; i < kTexts.size(); ++i) {
            const std::string text{kTexts[i]};
            const auto        parsed = FairSelector::parse(text);
            expect(parsed.has_value() && *parsed == kExpected[i]) << text;
        }
    };

    "the reference pattern ABAABBABCBAAB: every occurrence matches its own key and no other"_test = [] {
        constexpr std::string_view   kPattern = "ABAABBABCBAAB";
        const auto                   keyOf    = [](char key) { return selector(1, key == 'A' ? 1 : (key == 'B' ? 2 : 3)); };
        std::array<std::size_t, 3UZ> counts{};
        for (const char key : kPattern) {
            for (std::size_t k = 0UZ; k < counts.size(); ++k) {
                counts[k] += keyOf(key).matches(selector(1, static_cast<std::int32_t>(k + 1UZ))) ? 1UZ : 0UZ;
            }
        }
        expect(eq(counts[0], 6UZ)) << "A";
        expect(eq(counts[1], 6UZ)) << "B";
        expect(eq(counts[2], 1UZ)) << "C";
    };

    "another selector grammar passed as template argument replaces the default one"_test = [] {
        constexpr std::array<std::string_view, 3UZ> kModes{"RADAR.S", "RADAR.S1", "RADAR.*1"};
        expect(*gr::context_selector::bestMatch<RadarSelector>(kModes, "RADAR.T1") == kModes[2]) << "the only match";
        expect(*gr::context_selector::bestMatch<RadarSelector>(kModes, "RADAR.S2") == kModes[0]) << "a set mode";
        expect(gr::context_selector::ambiguousWith<RadarSelector>(kModes, "RADAR.T") != kModes.end()) << "as specific as RADAR.*1, and RADAR.T1 matches both";
        expect(gr::context_selector::bestMatch(kModes, "RADAR.T1") == kModes.end()) << "the default grammar compares these by spelling only";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
