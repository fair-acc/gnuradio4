#ifndef GNURADIO_SEQUENCE_HPP
#define GNURADIO_SEQUENCE_HPP

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <ranges>
#include <vector>

#include <format>

#include <gnuradio-4.0/AtomicRef.hpp>
#include <gnuradio-4.0/meta/CacheLineSize.hpp>

namespace gr {

static constexpr const std::size_t kInitialCursorValue = 0L;

/**
 * Concurrent sequence class used for tracking the progress of the ring buffer and event
 * processors. Support a number of concurrent operations including CAS and order writes.
 * Also avoids false sharing by adding padding cacheline-padding around the volatile field.
 */
class alignas(kCacheLine) Sequence {
    mutable std::size_t   _fieldsValue{kInitialCursorValue};
    mutable std::uint32_t _notifications{0U}; // what waiters block on, so a notify_all() wakes them with or without a changed value

public:
    Sequence(const Sequence&)       = delete;
    Sequence(const Sequence&&)      = delete;
    void operator=(const Sequence&) = delete;

    Sequence() = default;
    explicit Sequence(std::size_t v) noexcept { gr::atomic_ref(_fieldsValue).store_release(v); }

    [[nodiscard]] forceinline std::size_t value() const noexcept { return gr::atomic_ref(_fieldsValue).load_acquire(); }
    forceinline void                      setValue(const std::size_t value) noexcept { gr::atomic_ref(_fieldsValue).store_release(value); }

    [[nodiscard]] forceinline bool compareAndSet(std::size_t expectedSequence, std::size_t nextSequence) noexcept {
        // atomically set the value to the given updated value if the current value == the expected value (true, otherwise folse).
        return gr::atomic_ref(_fieldsValue).compare_exchange(expectedSequence, nextSequence);
    }

    [[maybe_unused]] forceinline std::size_t incrementAndGet() noexcept { return gr::atomic_ref(_fieldsValue).fetch_add(1UZ) + 1UZ; }
    [[nodiscard]] forceinline std::size_t addAndGet(std::size_t increment) noexcept { return gr::atomic_ref(_fieldsValue).fetch_add(increment) + increment; }
    [[nodiscard]] forceinline std::size_t subAndGet(std::size_t decrement) noexcept { return gr::atomic_ref(_fieldsValue).fetch_sub(decrement) - decrement; }
    void                                  wait(std::size_t oldValue) const noexcept {
        for (std::uint32_t seen = gr::atomic_ref(_notifications).load_acquire(); value() == oldValue; seen = gr::atomic_ref(_notifications).load_acquire()) {
            gr::atomic_ref(_notifications).wait(seen);
        }
    }
    /// returns once the value differs from oldValue or after the next notify_all(), whichever comes first
    void waitChangedOrNotified(std::size_t oldValue) const noexcept {
        if (const std::uint32_t seen = gr::atomic_ref(_notifications).load_acquire(); value() == oldValue) {
            gr::atomic_ref(_notifications).wait(seen);
        }
    }
    void notify_all() noexcept {
        gr::atomic_ref(_notifications).fetch_add(1U);
        gr::atomic_ref(_notifications).notify_all();
    }
};

namespace detail {

/**
 * Get the minimum sequence from an array of Sequences.
 *
 * \param sequences sequences to compare.
 * \param minimum the initial default minimum. If the array is empty, this value will be returned.
 * \returns the minimum sequence found or lon.MaxValue if the array is empty.
 */
inline std::size_t getMinimumSequence(const std::vector<std::shared_ptr<Sequence>>& sequences, std::size_t minimum = std::numeric_limits<std::size_t>::max()) noexcept {
    // Note that calls to getMinimumSequence get rather expensive with sequences.size() because
    // each Sequence lives on its own cache line. Also, this is no reasonable loop for vectorization.
    for (const auto& s : sequences) {
        const std::size_t v = s->value();
        if (v < minimum) {
            minimum = v;
        }
    }
    return minimum;
}

} // namespace detail

} // namespace gr

#include <gnuradio-4.0/meta/formatter.hpp>

template<>
struct std::formatter<gr::Sequence> {
    template<typename ParseContext>
    constexpr auto parse(ParseContext& ctx) {
        return ctx.begin();
    }

    template<typename FormatContext>
    auto format(gr::Sequence const& value, FormatContext& ctx) const {
        return std::format_to(ctx.out(), "{}", value.value());
    }
};

namespace gr {
inline std::ostream& operator<<(std::ostream& os, const Sequence& v) { return os << std::format("{}", v.value()); }
} // namespace gr

#endif // GNURADIO_SEQUENCE_HPP
