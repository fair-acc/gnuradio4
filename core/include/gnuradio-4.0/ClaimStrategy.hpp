#ifndef GNURADIO_CLAIMSTRATEGY_HPP
#define GNURADIO_CLAIMSTRATEGY_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <span>
#include <stdexcept>
#include <vector>

#include <gnuradio-4.0/meta/CacheLineSize.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#include "Sequence.hpp"
#include "WaitStrategy.hpp"

#ifndef forceinline
// use this for hot-spots only <-> may bloat code size, not fit into cache and
// consequently slow down execution
#define forceinline inline __attribute__((always_inline))
#endif

namespace gr {

template<typename T>
concept ClaimStrategyLike = requires(T /*const*/ t, const std::size_t sequence, const std::size_t offset, const std::size_t nSlotsToClaim) {
    { t.next(nSlotsToClaim) } -> std::same_as<std::size_t>;
    { t.tryNext(nSlotsToClaim) } -> std::same_as<std::optional<std::size_t>>;
    { t.getRemainingCapacity() } -> std::same_as<std::size_t>;
    { t.publish(offset, nSlotsToClaim) } -> std::same_as<void>;
};

/**
 * The read positions of a buffer's readers, as a push-only list: a new reader claims a free cursor or pushes one, and a
 * leaving reader frees its cursor. Cursors live as long as the list, so a writer walking it never meets freed memory
 * (no reclamation, no ABA) and no operation takes a lock; memory is the peak number of concurrent readers.
 * Threading: `add` and `release` from any thread, concurrently with a writer's `min`; a cursor's position is written only by its reader.
 */
class ReaderCursors {
public:
    static constexpr std::size_t kFree = std::numeric_limits<std::size_t>::max(); // a free cursor does not hold back the writer

    struct alignas(kCacheLine) Cursor {
        std::atomic<std::size_t> position{kFree};
        Cursor*                  next{nullptr}; // immutable once pushed
    };

    ReaderCursors()                                = default;
    ReaderCursors(const ReaderCursors&)            = delete;
    ReaderCursors& operator=(const ReaderCursors&) = delete;
    ~ReaderCursors() {
        for (Cursor* cursor = _head.load(std::memory_order_acquire); cursor != nullptr;) {
            _allocator.delete_object(std::exchange(cursor, cursor->next));
        }
    }

    /// a cursor at the writer's publish position, owned by the caller until `release`
    [[nodiscard]] Cursor* add(const Sequence& publishCursor) {
        const std::size_t joinedAt = publishCursor.value();
        Cursor*           claimed  = nullptr;
        for (Cursor* cursor = _head.load(std::memory_order_acquire); cursor != nullptr && claimed == nullptr; cursor = cursor->next) {
            std::size_t expected = kFree;
            if (cursor->position.compare_exchange_strong(expected, joinedAt, std::memory_order_acq_rel)) {
                claimed = cursor;
            }
        }
        if (claimed == nullptr) {
            claimed = _allocator.new_object<Cursor>();
            claimed->position.store(joinedAt, std::memory_order_relaxed);
            claimed->next = _head.load(std::memory_order_relaxed);
            while (!_head.compare_exchange_weak(claimed->next, claimed, std::memory_order_release, std::memory_order_relaxed)) {
            }
        }
        claimed->position.store(publishCursor.value(), std::memory_order_release); // the writer may have run ahead before the cursor became visible
        return claimed;
    }

    static void release(Cursor* cursor) noexcept { cursor->position.store(kFree, std::memory_order_release); }

    /// the slowest reader's position, `kFree` without readers; each position is read once, because one re-read between comparison and assignment can return a minimum above a slower reader's position
    [[nodiscard]] std::size_t min() const noexcept {
        std::size_t minPosition = kFree;
        for (const Cursor* cursor = _head.load(std::memory_order_acquire); cursor != nullptr; cursor = cursor->next) {
            minPosition = std::min(minPosition, cursor->position.load(std::memory_order_acquire));
        }
        return minPosition;
    }

private:
    std::atomic<Cursor*>                    _head{nullptr};
    std::pmr::polymorphic_allocator<Cursor> _allocator{};
};

/// free capacity of a ring of `size` slots whose writer reserved up to `reserved`; zero, rather than a wrapped count, while a reader still joining sits more than `size` behind
[[nodiscard]] constexpr std::size_t remainingCapacity(std::size_t size, std::size_t reserved, std::size_t slowestReader) noexcept {
    const std::size_t inUse = reserved - slowestReader;
    return inUse < size ? size - inUse : 0UZ;
}

template<std::size_t SIZE = std::dynamic_extent, WaitStrategyLike TWaitStrategy = BusySpinWaitStrategy>
class alignas(kCacheLine) SingleProducerStrategy {
    const std::size_t _size = SIZE;

public:
    Sequence      _publishCursor;                      // slots are published and ready to be read until _publishCursor
    std::size_t   _reserveCursor{kInitialCursorValue}; // slots can be reserved starting from _reserveCursor, no need for atomics since this is called by a single publisher
    ReaderCursors _readers;

    explicit SingleProducerStrategy(const std::size_t bufferSize = SIZE) : _size(bufferSize) {};
    SingleProducerStrategy(const SingleProducerStrategy&)  = delete;
    SingleProducerStrategy(const SingleProducerStrategy&&) = delete;
    void operator=(const SingleProducerStrategy&)          = delete;

    std::size_t next(const std::size_t nSlotsToClaim = 1) noexcept {
        assert((nSlotsToClaim > 0 && nSlotsToClaim <= _size) && "nSlotsToClaim must be > 0 and <= bufferSize");

        SpinWait spinWait;
        while (getRemainingCapacity() < nSlotsToClaim) {
            spinWait.spinOnce();
        }
        _reserveCursor += nSlotsToClaim;
        return _reserveCursor;
    }

    [[nodiscard]] std::optional<std::size_t> tryNext(const std::size_t nSlotsToClaim) noexcept {
        assert((nSlotsToClaim > 0 && nSlotsToClaim <= _size) && "nSlotsToClaim must be > 0 and <= bufferSize");

        if (getRemainingCapacity() < nSlotsToClaim) {
            return std::nullopt;
        }
        _reserveCursor += nSlotsToClaim;
        return _reserveCursor;
    }

    [[nodiscard]] forceinline std::size_t getRemainingCapacity() const noexcept { return remainingCapacity(_size, _reserveCursor, getMinReaderCursor()); }

    void publish(std::size_t offset, std::size_t nSlotsToClaim) {
        const auto sequence = offset + nSlotsToClaim;
        _publishCursor.setValue(sequence);
        _reserveCursor = sequence;
    }

private:
    [[nodiscard]] forceinline std::size_t getMinReaderCursor() const noexcept {
        const std::size_t slowest = _readers.min();
        return slowest == ReaderCursors::kFree ? _publishCursor.value() : slowest; // no readers: everything written counts as read, because nobody will ever read it
    }
};

static_assert(ClaimStrategyLike<SingleProducerStrategy<1024, NoWaitStrategy>>);

/**
 * @brief Multi-producer claim strategy using per-slot sequence counters (LMAX Disruptor pattern).
 *
 * Each ring-buffer slot stores the sequence number of its last completed write.
 * publish() marks slots with a single atomic store (no CAS), then advances the
 * publish cursor past all contiguously completed slots.  The stored sequence
 * naturally distinguishes wrap-around rounds, so no separate clear pass is needed.
 */
template<std::size_t SIZE = std::dynamic_extent, WaitStrategyLike TWaitStrategy = BusySpinWaitStrategy>
class alignas(kCacheLine) MultiProducerStrategy {
    static constexpr bool kIsSizeDynamic = (SIZE == std::dynamic_extent);
    static constexpr bool kIsSizePow2    = !kIsSizeDynamic && std::has_single_bit(SIZE);

    using AvailableBufferType = std::conditional_t<kIsSizeDynamic, std::vector<std::size_t>, std::array<std::size_t, kIsSizeDynamic ? 1UZ : SIZE>>;

    AvailableBufferType _availableBuffer;
    const std::size_t   _size   = SIZE;
    const bool          _isPow2 = kIsSizePow2;
    const std::size_t   _mask   = SIZE - 1;
    mutable std::size_t _cachedMinReaderCursor{kInitialCursorValue};

    forceinline constexpr std::size_t calculateIndex(std::size_t seq) const noexcept {
        if constexpr (!kIsSizeDynamic) {
            if constexpr (kIsSizePow2) {
                return seq & (SIZE - 1);
            } else {
                return seq % SIZE;
            }
        } else {
            if (_isPow2) [[likely]] {
                return seq & _mask;
            }
            return seq % _size;
        }
    }

    void initAvailableBuffer() noexcept {
        for (auto& slot : _availableBuffer) {
            gr::atomic_ref(slot).store_relaxed(std::numeric_limits<std::size_t>::max());
        }
    }

public:
    Sequence      _reserveCursor;
    Sequence      _publishCursor;
    ReaderCursors _readers;

    [[nodiscard]] forceinline bool tryReleaseClaimTail(std::size_t claimStart, std::size_t nClaimed, std::size_t nUsed) noexcept { return nUsed < nClaimed && _reserveCursor.compareAndSet(claimStart + nClaimed, claimStart + nUsed); }

    MultiProducerStrategy() = delete;

    explicit MultiProducerStrategy(std::size_t bufferSize)
    requires(kIsSizeDynamic)
        : _availableBuffer(bufferSize), _size(bufferSize), _isPow2(std::has_single_bit(bufferSize)), _mask(bufferSize - 1) {
        initAvailableBuffer();
    }

    explicit MultiProducerStrategy(std::size_t /*bufferSize*/ = SIZE)
    requires(!kIsSizeDynamic)
    {
        initAvailableBuffer();
    }

    MultiProducerStrategy(const MultiProducerStrategy&)  = delete;
    MultiProducerStrategy(const MultiProducerStrategy&&) = delete;
    void operator=(const MultiProducerStrategy&)         = delete;

    [[nodiscard]] std::size_t next(std::size_t nSlotsToClaim = 1) noexcept {
        assert((nSlotsToClaim > 0 && nSlotsToClaim <= _size) && "nSlotsToClaim must be > 0 and <= bufferSize");

        std::size_t currentReserveCursor;
        std::size_t nextReserveCursor;
        SpinWait    spinWait;
        do {
            currentReserveCursor        = _reserveCursor.value();
            nextReserveCursor           = currentReserveCursor + nSlotsToClaim;
            const std::size_t cachedMin = gr::atomic_ref(_cachedMinReaderCursor).load_acquire();
            if (nextReserveCursor - cachedMin > _size) {
                const std::size_t freshMin = getMinReaderCursor();
                gr::atomic_ref(_cachedMinReaderCursor).store_release(freshMin);
                if (nextReserveCursor - freshMin > _size) {
                    spinWait.spinOnce();
                    continue;
                }
            }
            if (_reserveCursor.compareAndSet(currentReserveCursor, nextReserveCursor)) {
                break;
            }
        } while (true);

        return nextReserveCursor;
    }

    [[nodiscard]] std::optional<std::size_t> tryNext(std::size_t nSlotsToClaim = 1) noexcept {
        assert((nSlotsToClaim > 0 && nSlotsToClaim <= _size) && "nSlotsToClaim must be > 0 and <= bufferSize");

        std::size_t currentReserveCursor;
        std::size_t nextReserveCursor;

        do {
            currentReserveCursor        = _reserveCursor.value();
            nextReserveCursor           = currentReserveCursor + nSlotsToClaim;
            const std::size_t cachedMin = gr::atomic_ref(_cachedMinReaderCursor).load_acquire();
            if (nextReserveCursor - cachedMin > _size) {
                const std::size_t freshMin = getMinReaderCursor();
                gr::atomic_ref(_cachedMinReaderCursor).store_release(freshMin);
                if (nextReserveCursor - freshMin > _size) {
                    return std::nullopt;
                }
            }
        } while (!_reserveCursor.compareAndSet(currentReserveCursor, nextReserveCursor));
        return nextReserveCursor;
    }

    [[nodiscard]] forceinline std::size_t getRemainingCapacity() const noexcept {
        const std::size_t minReader = getMinReaderCursor();
        gr::atomic_ref(_cachedMinReaderCursor).store_release(minReader);
        return remainingCapacity(_size, _reserveCursor.value(), minReader);
    }

    void publish(std::size_t offset, std::size_t nSlotsToClaim) {
        if (nSlotsToClaim == 0) {
            return;
        }

        for (std::size_t seq = offset; seq < offset + nSlotsToClaim; ++seq) {
            gr::atomic_ref(_availableBuffer[calculateIndex(seq)]).store_release(seq);
        }

        // Publication may complete out of reservation order. Make each producer's availability writes
        // sequentially consistent with the cursor scan, so the producer closing an earlier gap cannot
        // observe the newer cursor while missing an already-published later slot.
        std::atomic_thread_fence(std::memory_order_seq_cst);

        std::size_t currentPublishCursor;
        std::size_t nextPublishCursor;
        do {
            currentPublishCursor = _publishCursor.value();
            nextPublishCursor    = currentPublishCursor;

            while (nextPublishCursor - currentPublishCursor < _size && gr::atomic_ref(_availableBuffer[calculateIndex(nextPublishCursor)]).load_acquire() == nextPublishCursor) {
                ++nextPublishCursor;
            }
            if (nextPublishCursor == currentPublishCursor) {
                return;
            }
        } while (!_publishCursor.compareAndSet(currentPublishCursor, nextPublishCursor));
    }

private:
    [[nodiscard]] forceinline std::size_t getMinReaderCursor() const noexcept {
        const std::size_t slowest = _readers.min();
        return slowest == ReaderCursors::kFree ? kInitialCursorValue : slowest;
    }
};

static_assert(ClaimStrategyLike<MultiProducerStrategy<1024, NoWaitStrategy>>);

enum class ProducerType {
    /**
     * creates a buffer assuming a single producer-thread and multiple consumer
     */
    Single,

    /**
     * creates a buffer assuming multiple producer-threads and multiple consumer
     */
    Multi
};

namespace detail {
template<std::size_t size, ProducerType producerType, WaitStrategyLike TWaitStrategy>
struct producer_type;

template<std::size_t size, WaitStrategyLike TWaitStrategy>
struct producer_type<size, ProducerType::Single, TWaitStrategy> {
    using value_type = SingleProducerStrategy<size, TWaitStrategy>;
};

template<std::size_t size, WaitStrategyLike TWaitStrategy>
struct producer_type<size, ProducerType::Multi, TWaitStrategy> {
    using value_type = MultiProducerStrategy<size, TWaitStrategy>;
};

template<std::size_t size, ProducerType producerType, WaitStrategyLike TWaitStrategy>
using producer_type_v = typename producer_type<size, producerType, TWaitStrategy>::value_type;

} // namespace detail

} // namespace gr

#ifdef forceinline
#undef forceinline
#endif

#endif // GNURADIO_CLAIMSTRATEGY_HPP
