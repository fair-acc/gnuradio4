#include <gnuradio-4.0/TriggerMatcher.hpp>

#include <boost/ut.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include <gnuradio-4.0/ValueMap.hpp>
#include <gnuradio-4.0/test/DeviceTestHelper.hpp>

using namespace gr::testing;
namespace matcher = gr::trigger::BasicTriggerNameCtxMatcher;

int main() {
    constexpr std::uint32_t kKeys    = 4U;
    constexpr std::uint32_t kPayload = 128U;
    constexpr std::size_t   kSlot    = ((gr::pmt::blobBytesForKeys(kKeys, kPayload) + gr::pmt::kBlobAlignment - 1UZ) / gr::pmt::kBlobAlignment) * gr::pmt::kBlobAlignment;

    struct Case {
        std::string_view         filter;
        std::string_view         triggerName;
        std::string_view         context;
        gr::trigger::MatchResult expected;
    };
    // each filter once accepting and once not, so a kernel answering a constant would be caught
    constexpr std::array kCases{
        Case{"alarm/room1", "alarm", "room1", gr::trigger::MatchResult::Matching},
        Case{"alarm/room1", "other", "room1", gr::trigger::MatchResult::Ignore},
        Case{"alarm/FAIR.SELECTOR.C=1:P=3", "alarm", "FAIR.SELECTOR.C=1:S=2:P=3", gr::trigger::MatchResult::Matching},
        Case{"alarm/FAIR.SELECTOR.C=1:P=3", "alarm", "FAIR.SELECTOR.C=1:S=2:P=4", gr::trigger::MatchResult::Ignore},
    };

    "a compiled filter decides inside a kernel exactly as it does on the host"_domain_test = [&](auto& ctx) {
        std::byte*           slot  = ctx.allocate(kSlot, gr::pmt::kBlobAlignment, gr::device::Residency::shared).template devicePointer<std::byte>();
        matcher::MatchState* state = ctx.template alloc<matcher::MatchState>(1UZ);

        for (const auto& [filter, triggerName, context, expected] : kCases) {
            const auto compiled = matcher::compile(filter);
            boost::ut::expect(compiled.has_value()) << filter << ": the filter under test must compile on the host";
            if (!compiled) {
                return;
            }
            std::ranges::fill(std::span{slot, kSlot}, std::byte{});
            auto tagMap = gr::pmt::ValueMapView::formatAt({slot, kSlot}, kPayload, gr::pmt::entryCapacityForKeys(kKeys));
            boost::ut::expect(tagMap.try_emplace(std::string_view{gr::tag::kTriggerName.shortKey()}, triggerName));
            boost::ut::expect(tagMap.try_emplace(std::string_view{gr::tag::kContext.shortKey()}, context));

            matcher::MatchState onHostState = compiled.value();
            const auto          onHost      = matcher::match(onHostState, gr::pmt::ValueMap::makeView(std::span<const std::byte>{slot, kSlot}));
            boost::ut::expect(boost::ut::eq(static_cast<int>(onHost), static_cast<int>(expected))) << "the host answer is the scenario's premise";

            *state             = compiled.value();
            const int wantedAs = static_cast<int>(expected);
            ctx.launch([slot, slotSize = kSlot, state, wantedAs](const DeviceTestHandle& device) {
                const auto view   = gr::pmt::ValueMapView::viewOf(std::span<const std::byte>{slot, slotSize});
                const int  answer = static_cast<int>(matcher::match(*state, view));
                expect(device, answer == wantedAs, "the kernel decided {}, the host {}", answer, wantedAs);
            });
        }
    } | kAllDomains;

    return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0;
}
