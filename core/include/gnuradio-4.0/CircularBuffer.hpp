#ifndef GNURADIO_CIRCULARBUFFER_HPP
#define GNURADIO_CIRCULARBUFFER_HPP

#if defined(_LIBCPP_VERSION) and _LIBCPP_VERSION < 16000
#include <experimental/memory_resource>

namespace std::pmr {
using memory_resource = std::experimental::pmr::memory_resource;
template<typename T>
using polymorphic_allocator = std::experimental::pmr::polymorphic_allocator<T>;
} // namespace std::pmr
#else
#include <memory_resource>
#endif
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert> // to assert if compiled for debugging
#include <expected>
#include <functional>
#include <memory>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <system_error>
#include <thread>

#include <format>

// header for creating/opening or POSIX shared memory objects
#include <cerrno>
#include <fcntl.h>
#if defined __has_include && not __EMSCRIPTEN__ && not defined(EMBEDDED) // EMBEDDED keeps heap rings: an MCU has neither mmap nor memfd
#if __has_include(<sys/mman.h>) && __has_include(<sys/stat.h>) && __has_include(<unistd.h>) && __has_include(<sys/syscall.h>)
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifdef __NR_memfd_create
namespace gr {
static constexpr bool has_posix_mmap_interface = true;
}

#define HAS_POSIX_MAP_INTERFACE
#else
namespace gr {
static constexpr bool has_posix_mmap_interface = false;
}
#endif
#else // #if defined __has_include -- required for portability
namespace gr {
static constexpr bool has_posix_mmap_interface = false;
}
#endif

#include "Buffer.hpp"
#include "ClaimStrategy.hpp"
#include "MemoryAllocators.hpp"
#include "Sequence.hpp"
#include "WaitStrategy.hpp"
#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/meta/Format.hpp>

namespace gr {

namespace util {
constexpr std::size_t round_up(std::size_t num_to_round, std::size_t multiple) noexcept {
    if (multiple == 0) {
        return num_to_round;
    }
    const auto remainder = num_to_round % multiple;
    if (remainder == 0) {
        return num_to_round;
    }
    return num_to_round + multiple - remainder;
}
} // namespace util

class double_mapped_memory_resource : public std::pmr::memory_resource {
    static constexpr int kMaxMappingAttempts = 4;

    [[nodiscard]] void* do_allocate(const std::size_t requiredSize, std::size_t alignment) override {
        // the second mmap may place the copy away from the first, which is rare and cannot be prevented, so a miss is retried
        std::expected<void*, Error> mapping = doAllocateInternal(requiredSize, alignment);
        for (int attempt = 1; !mapping.has_value() && attempt < kMaxMappingAttempts; ++attempt) {
            gr::log::warning("allocation failed (very rare) '{}' - will retry, attempt: {}", mapping.error().message, attempt);
            mapping = doAllocateInternal(requiredSize, alignment);
        }
        if (!mapping.has_value()) [[unlikely]] {
            gr::pmr::fail_allocation(mapping.error().message, mapping.error().callSite);
        }
        return *mapping;
    }
#ifdef HAS_POSIX_MAP_INTERFACE
    [[nodiscard]] static std::expected<void*, Error> doAllocateInternal(const std::size_t requiredSize, std::size_t alignment) { // NOSONAR

        const std::size_t size = 2 * requiredSize;
        if (size % static_cast<std::size_t>(getpagesize()) != 0LU) {
            return std::unexpected(Error(gr::format("incompatible buffer-byte-size: {} -> {} alignment: {} vs. page size: {}", requiredSize, size, alignment, getpagesize())));
        }
        if (alignment > static_cast<std::size_t>(getpagesize())) { // mmap aligns to a page and no further, so anything stricter would be silently unmet
            return std::unexpected(Error(gr::format("requested alignment {} exceeds the page alignment mmap provides ({})", alignment, getpagesize())));
        }
        const std::size_t sizeHalf = size / 2;

        static std::size_t _counter{0};
        const auto         bufferName  = gr::format("/double_mapped_memory_resource-{}-{}-{}", getpid(), size, gr::AtomicRef<std::size_t>(_counter).fetch_add(1));
        const auto         memfdCreate = [name = bufferName.c_str()](unsigned int flags) { return syscall(__NR_memfd_create, name, flags); };
        auto               shmFd       = static_cast<int>(memfdCreate(0));
        if (shmFd < 0) {
            return std::unexpected(Error(gr::format("{} - memfd_create error {}: {}", bufferName, errno, strerror(errno))));
        }

        if (ftruncate(shmFd, static_cast<off_t>(size)) == -1) {
            close(shmFd);
            return std::unexpected(Error(gr::format("{} - ftruncate {}: {}", bufferName, errno, strerror(errno))));
        }

        void* firstCopy = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, shmFd, static_cast<off_t>(0));
        if (firstCopy == MAP_FAILED) {
            close(shmFd);
            return std::unexpected(Error(gr::format("{} - failed mmap for first half {}: {}", bufferName, errno, strerror(errno))));
        }

        if (munmap(static_cast<char*>(firstCopy) + sizeHalf, sizeHalf) == -1) {
            const int err = errno; // the cleanup below overwrites it
            munmap(firstCopy, size);
            close(shmFd);
            return std::unexpected(Error(gr::format("{} - failed munmap for second half {}: {}", bufferName, err, strerror(err))));
        }

        // `addr` is only a hint, so the kernel may place the mapping elsewhere; the return has to be compared
        void* secondCopyAddr = static_cast<char*>(firstCopy) + sizeHalf;
        if (void* result = mmap(secondCopyAddr, sizeHalf, PROT_READ | PROT_WRITE, MAP_SHARED, shmFd, static_cast<off_t>(0)); result != secondCopyAddr) {
            // do_allocate retries a placement miss, so this attempt has to leave nothing mapped behind it
            const int err = errno; // the cleanup below overwrites it
            if (result != MAP_FAILED) {
                munmap(result, sizeHalf);
            }
            munmap(firstCopy, sizeHalf);
            close(shmFd);
            if (result == MAP_FAILED) {
                return std::unexpected(Error(gr::format("{} - failed mmap for second copy {}: {}", bufferName, err, strerror(err))));
            } else {
                const ptrdiff_t diff2 = static_cast<char*>(result) - static_cast<char*>(secondCopyAddr);
                const ptrdiff_t diff1 = static_cast<char*>(result) - static_cast<char*>(firstCopy);
                return std::unexpected(Error(gr::format("{} - failed mmap for second copy: mismatching address -- result {} firstCopy {} secondCopyAddr {} - diff result-2nd {} diff result-1st {} size {}", bufferName, gr::ptr(result), gr::ptr(firstCopy), gr::ptr(secondCopyAddr), diff2, diff1, 2 * sizeHalf)));
            }
        }

        close(shmFd); // file-descriptor is no longer needed. The mapping is retained.
        return firstCopy;
    }
#else
    [[nodiscard]] static std::expected<void*, Error> doAllocateInternal(const std::size_t, std::size_t) { // NOSONAR
        return std::unexpected(Error("OS does not provide POSIX interface for mmap(...) and munmap(...)"));
    }
#endif

#ifdef HAS_POSIX_MAP_INTERFACE
    void do_deallocate(void* p, std::size_t size, std::size_t alignment) override { // NOSONAR
        if (munmap(p, 2 * size) == -1) {
            gr::log::fatal("double_mapped_memory_resource::do_deallocate(void*, {}, {}) - munmap(..) failed", size, alignment);
        }
    }
#else
    void do_deallocate(void*, std::size_t, size_t) override {}
#endif

    [[nodiscard]] bool do_is_equal(const memory_resource& other) const noexcept override { return this == &other; }

public:
    GNURADIO_EXPORT static inline double_mapped_memory_resource* defaultAllocator() {
        static auto instance = double_mapped_memory_resource();
        return &instance;
    }

    template<typename T>
    static inline std::pmr::polymorphic_allocator<T> allocator() {
        return std::pmr::polymorphic_allocator<T>(gr::double_mapped_memory_resource::defaultAllocator());
    }
};

/*
 * The enum determines how to handle samples if consume() or publish() was not called by the user in `processBulk` function.
 */
enum class SpanReleasePolicy {
    Terminate,  //  terminates the program
    ProcessAll, // consume/publish all samples
    ProcessNone // consume/publish zero samples
};

/*
 * The enum specifies whether to use the blocking reserve() method or the non-blocking tryReserve() method
 */
enum class WriterSpanReservePolicy {
    Reserve,    // use blocking reserve() method
    TryReserve, // use non-blocking tryReserve() method
};

/**
 * @brief circular buffer implementation using double-mapped memory allocations
 * where the first SIZE-ed buffer is mirrored directly its end to mimic wrap-around
 * free bulk memory access. The buffer keeps a list of indices (using 'Sequence')
 * to keep track of which parts can be tread-safely read and/or written
 *
 *                          wrap-around point
 *                                 |
 *                                 v
 *  | buffer segment #1 (original) | buffer segment #2 (copy of #1) |
 *  0                            SIZE                            2*SIZE
 *                      writeIndex
 *                          v
 *  wrap-free write access  |<-  N_1 < SIZE   ->|
 *
 *  readIndex < writeIndex-N_2
 *      v
 *      |<- N_2 < SIZE ->|
 *
 * N.B N_AVAILABLE := (SIZE + writeIndex - readIndex ) % SIZE
 *
 * citation: <find appropriate first and educational reference>
 *
 * This implementation provides single- as well as multi-producer/consumer buffer
 * combinations for thread-safe CPU-to-CPU data transfer (optionally) using either
 * a) the POSIX mmaped(..)/munmapped(..) MMU interface, if available, and/or
 * b) the guaranteed portable standard C/C++ (de-)allocators as a fall-back.
 *
 * for more details see
 */
template<typename T, std::size_t SIZE = std::dynamic_extent, ProducerType producerType = ProducerType::Single, WaitStrategyLike TWaitStrategy = SleepingWaitStrategy>
class CircularBuffer {
public:
    using value_type = T;
    using BufferType = CircularBuffer<T, SIZE, producerType, TWaitStrategy>;
    using ClaimType  = detail::producer_type_v<SIZE, producerType, TWaitStrategy>;

private:
    struct CircularBufferView {
        const bool                 _isMmapAllocated;
        const std::size_t          _size;
        const std::size_t          _mask;
        const bool                 _is_power_of_two;
        T*                         _data;     // owned by CircularBuffer's allocator; cleaned up by the shared_ptr deleter
        std::pmr::memory_resource* _resource; // raw pointer for Writer::resource()
        ClaimType                  _claimStrategy;
        std::size_t                _reader_count{0UZ};
        std::size_t                _writer_count{0UZ};
        bool                       _mayStopWithoutReaders{true}; // a joining reader clears it, a reader that finished sets it again
        // Cached last-known slowest reader cursor. Doubles as the housekeeping watermark:
        // slots in [start, _cachedMinReader) have already been cleared. Single-writer
        // (only the producer block's thread updates it).
        std::size_t _cachedMinReader{kInitialCursorValue};

        // cold: non-null only for memory the host cannot touch, so it mirrors its own wrap
        void (*_mirrorCopy)(void*, const void*, std::size_t, void*) = nullptr;
        void*                         _mirrorContext                = nullptr;
        std::atomic<gr::Sequence*>    _publishNotifier{nullptr};
        std::atomic<std::size_t>      _publishNotifiesInFlight{0UZ};
        std::shared_ptr<gr::Sequence> _publishNotifierOwner;

        void notifyPublished() noexcept {
            if (_publishNotifier.load(std::memory_order_relaxed) == nullptr) {
                return;
            }
            _publishNotifiesInFlight.fetch_add(1UZ, std::memory_order_seq_cst);
            if (gr::Sequence* notifier = _publishNotifier.load(std::memory_order_seq_cst)) {
                notifier->incrementAndGet();
                notifier->notify_all();
            }
            _publishNotifiesInFlight.fetch_sub(1UZ, std::memory_order_release);
        }

        void setPublishNotifier(std::shared_ptr<gr::Sequence> notifier) noexcept { // single caller at a time; publishers never wait
            if (notifier == _publishNotifierOwner) {
                return;
            }
            _publishNotifier.store(nullptr, std::memory_order_seq_cst);
            while (_publishNotifiesInFlight.load(std::memory_order_seq_cst) != 0UZ) {
                std::this_thread::yield();
            }
            _publishNotifierOwner = std::move(notifier);
            _publishNotifier.store(_publishNotifierOwner.get(), std::memory_order_seq_cst);
        }

        // Reclaim slot heap behind the slowest reader. constexpr no-op for !Clearable<T>.
        // Single-producer only: mutating slots + non-atomic _cachedMinReader races concurrent writers on a Multi buffer.
        constexpr void reclaimBehindReader(HouseKeepDepth depth) noexcept {
            if constexpr (Clearable<T> && producerType == ProducerType::Single) {
                const std::size_t freshMin = _claimStrategy._readers.min();
                if (freshMin == ReaderCursors::kFree || freshMin <= _cachedMinReader) {
                    return; // no reader, or nothing new to reclaim
                }
                const std::size_t published  = _claimStrategy._publishCursor.value();
                const std::size_t oldestHeld = published > _size ? published - _size : 0UZ; // an older sequence's slot holds a later lap's sample, possibly unread
                for (std::size_t i = std::max(_cachedMinReader, oldestHeld); i < freshMin; ++i) {
                    auto& slot = _data[calculateIndex(i)];
                    slot.clear();
                    if (depth == HouseKeepDepth::Deep) {
                        slot.shrink_to_fit();
                    }
                }
                _cachedMinReader = freshMin;
            }
        }

        // True once available headroom drops below kHouseKeepPressureRatio of size.
        [[nodiscard]] bool needsReclaim() const noexcept {
            if constexpr (std::is_arithmetic_v<T> || !Clearable<T>) {
                return false; // fundamental / non-Clearable T: never reclaim
            } else {
                return _claimStrategy.getRemainingCapacity() < static_cast<std::size_t>(static_cast<double>(_size) * kHouseKeepPressureRatio);
            }
        }

        CircularBufferView() = delete;
        CircularBufferView(const std::size_t size, bool isMmap, T* data, std::pmr::memory_resource* resource, MemoryResourceCapabilities capabilities)
            : _isMmapAllocated(isMmap),                    //
              _size(size), _mask(size - 1),                //
              _is_power_of_two(std::has_single_bit(size)), //
              _data(data), _resource(resource),            //
              _claimStrategy(ClaimType(size)),             //
              _mirrorCopy(capabilities.copyWithin), _mirrorContext(capabilities.copyContext) {}

        CircularBufferView(const CircularBufferView&)            = delete;
        CircularBufferView(CircularBufferView&&)                 = delete;
        CircularBufferView& operator=(const CircularBufferView&) = delete;
        CircularBufferView& operator=(CircularBufferView&&)      = delete;

        [[nodiscard]] std::size_t calculateIndex(std::size_t cursor) const noexcept {
            if (_is_power_of_two) { // fast path: use bitwise AND for power-of-2 sizes
                return cursor & _mask;
            } else { // general case: use modulo for arbitrary sizes
                return cursor % _size;
            }
        }

        // `granularityBytes` is the allocator's aliasing quantum: it maps the second half at a multiple of it, so the
        // buffer's byte size must be a whole multiple too or the wrap lands mid-buffer. 0 = ask the OS for its page size.
        static std::size_t align_with_page_size(std::size_t min_elems, bool isMmap, std::size_t granularityBytes = 0UZ) {
            if (!isMmap) {
                return min_elems;
            }
            std::size_t granularity = granularityBytes;
            if (granularity == 0UZ) {
#ifdef HAS_POSIX_MAP_INTERFACE
                granularity = static_cast<std::size_t>(getpagesize());
#else
                return min_elems; // no POSIX page size and no declared granularity: nothing to align to
#endif
            }
            // pick N elems so (N*sizeof(T)) % granularity == 0, via the LCM so the element count stays integral
            const std::size_t element_size     = sizeof(T);
            const std::size_t gcd_value        = std::gcd(granularity, element_size);
            const std::size_t lcm              = (granularity / gcd_value) * element_size;
            const std::size_t elements_per_lcm = lcm / element_size;

            const std::size_t num_blocks = (min_elems + elements_per_lcm - 1) / elements_per_lcm;
            const std::size_t result     = num_blocks * elements_per_lcm;

            assert((result * element_size) % granularity == 0);

            return result;
        }

        static std::size_t buffer_size(const std::size_t size, bool isMmapAllocated) {
            // double-mmaped behaviour requires the different size/alloc strategy
            // i.e. the second buffer half may not default-constructed as it's identical to the first one
            // and would result in a double dealloc during the default destruction
            return isMmapAllocated ? size : 2 * size;
        }
    }; // struct CircularBufferView

    template<typename U = T>
    class Writer;

    template<typename U = T, SpanReleasePolicy policy = SpanReleasePolicy::ProcessNone>
    class WriterSpan {
        Writer<U>* _parent = nullptr;

    public:
        using element_type     = T;
        using value_type       = typename std::remove_cv_t<T>;
        using iterator         = typename std::span<T>::iterator;
        using reverse_iterator = typename std::span<T>::reverse_iterator;
        using pointer          = typename std::span<T>::reverse_iterator;

        explicit WriterSpan(Writer<U>* parent) noexcept : _parent(parent) { _parent->incInstanceCount(); };
        explicit constexpr WriterSpan(Writer<U>* parent, std::size_t index, std::size_t sequence, std::size_t nSlotsToClaim) noexcept : _parent(parent) {
            _parent->_index        = index;
            _parent->_offset       = sequence - nSlotsToClaim;
            _parent->_internalSpan = std::span<T>(&_parent->_buffer->_data[index], nSlotsToClaim);
            _parent->incInstanceCount();
        }
        WriterSpan(const WriterSpan& other) : _parent(other._parent) { _parent->incInstanceCount(); }
        WriterSpan& operator=(const WriterSpan& other) {
            if (this != &other && _parent != other._parent) {
                if (_parent != nullptr) {
                    _parent->decInstanceCount();
                }
                _parent = other._parent;
                _parent->incInstanceCount();
            }
            return *this;
        }

        ~WriterSpan() {
            _parent->decInstanceCount();
            if (_parent->isLastInstance()) {
                if (!_parent->isPublishRequested()) {
                    if constexpr (spanReleasePolicy() == SpanReleasePolicy::Terminate) {
                        assert(false && "CircularBuffer::WriterSpan() - omitted publish() call for SpanReleasePolicy::Terminate");
                        std::abort();
                    } else if constexpr (spanReleasePolicy() == SpanReleasePolicy::ProcessAll) {
                        publish(_parent->_internalSpan.size()); // nothing published yet → publish all
                    } else if constexpr (spanReleasePolicy() == SpanReleasePolicy::ProcessNone) {
                        publish(0UZ);
                    }
                }

                if constexpr (isMultiProducerStrategy()) {
                    // an unmarked slot would stall the publish cursor for the life of the ring, so the tail is either
                    // handed back -- which only works while nobody has claimed past it -- or committed as padding
                    const std::size_t nClaimed = _parent->_internalSpan.size();
                    const std::size_t nUsed    = _parent->_nRequestedSamplesToPublish;
                    if (nUsed < nClaimed && _parent->_buffer != nullptr) {
                        if (_parent->_buffer->_claimStrategy.tryReleaseClaimTail(_parent->_offset, nClaimed, nUsed)) {
                            _parent->_internalSpan = _parent->_internalSpan.first(nUsed);
                        } else {
                            std::ranges::fill(_parent->_internalSpan.subspan(nUsed), T{});
                            _parent->_nRequestedSamplesToPublish = nClaimed;
                        }
                    }
                }

                if (_parent->_buffer != nullptr) { // zero-capacity spans have nothing to mirror or publish
                    if (!_parent->_buffer->_isMmapAllocated) {
                        const std::size_t size = _parent->_buffer->_size;

                        // mirror samples below/above the wrap point
                        const std::size_t nFirstHalf  = std::min(size - _parent->_index, _parent->_nRequestedSamplesToPublish);
                        const std::size_t nSecondHalf = _parent->_nRequestedSamplesToPublish - nFirstHalf;

                        auto* base = _parent->_buffer->_data;

                        if (_parent->_buffer->_mirrorCopy != nullptr) [[unlikely]] { // memory the host cannot touch mirrors its own wrap
                            void* const context = _parent->_buffer->_mirrorContext;
                            _parent->_buffer->_mirrorCopy(base + (_parent->_index + size), base + _parent->_index, nFirstHalf * sizeof(T), context);
                            if (nSecondHalf) {
                                _parent->_buffer->_mirrorCopy(base, base + size, nSecondHalf * sizeof(T), context);
                            }
                        } else {
                            // A) copy the contiguous tail (in first half) to second half
                            //    [index, index+nFirstHalf) -> [index+size, index+size+nFirstHalf)
                            if constexpr (std::is_trivially_copyable_v<T>) {
                                std::memcpy(base + (_parent->_index + size), base + _parent->_index, nFirstHalf * sizeof(T));
                            } else {
                                std::copy_n(base + _parent->_index, nFirstHalf, base + (_parent->_index + size));
                            }

                            // B) mirror back the wrapped head we just wrote contiguously at
                            //    [size, size + nSecondHalf) down to [0, nSecondHalf)
                            if (nSecondHalf) {
                                if constexpr (std::is_trivially_copyable_v<T>) {
                                    std::memcpy(base, base + size, nSecondHalf * sizeof(T));
                                } else {
                                    std::copy_n(base + size, nSecondHalf, base);
                                }
                            }
                        }
                        gr::atomicThreadFence();
                    }
                    _parent->_buffer->_claimStrategy.publish(_parent->_offset, _parent->_nRequestedSamplesToPublish);
                    _parent->_buffer->notifyPublished();
                    _parent->_offset += _parent->_nRequestedSamplesToPublish;
                }
#ifndef NDEBUG
                if constexpr (!isMultiProducerStrategy()) {
                    if (!_parent->_internalSpan.empty() && !isPublishRequested()) {
                        gr::print(stderr, "CircularBuffer::SingleWriter::WriterSpan() - omitted publish call for {} reserved samples\n", _parent->_internalSpan.size());
                        std::abort();
                    }
                }
#endif
                _parent->_nRequestedSamplesToPublish = 0;
                _parent->_internalSpan               = {};
            }
        }

        [[nodiscard]] constexpr static SpanReleasePolicy spanReleasePolicy() noexcept { return policy; }
        [[nodiscard]] constexpr std::size_t              claimedPosition() const noexcept { return _parent->_offset; }
        [[nodiscard]] constexpr std::size_t              nRequestedSamplesToPublish() const noexcept { return _parent->nRequestedSamplesToPublish(); }
        [[nodiscard]] constexpr bool                     isPublishRequested() const noexcept { return _parent->isPublishRequested(); }
        [[nodiscard]] constexpr bool                     isFullyPublished() const noexcept { return _parent->_internalSpan.size() == _parent->_nRequestedSamplesToPublish; }
        [[nodiscard]] constexpr static bool              isMultiProducerStrategy() noexcept { return std::is_base_of_v<MultiProducerStrategy<SIZE, TWaitStrategy>, ClaimType>; }
        [[nodiscard]] constexpr std::size_t              instanceCount() const noexcept { return _parent->instanceCount(); }

        [[nodiscard]] constexpr std::size_t      size() const noexcept { return _parent->_internalSpan.size(); };
        [[nodiscard]] constexpr std::size_t      size_bytes() const noexcept { return size() * sizeof(T); };
        [[nodiscard]] constexpr bool             empty() const noexcept { return _parent->_internalSpan.empty(); }
        [[nodiscard]] constexpr iterator         cbegin() const noexcept { return _parent->_internalSpan.begin(); }
        [[nodiscard]] constexpr iterator         begin() const noexcept { return _parent->_internalSpan.begin(); }
        [[nodiscard]] constexpr iterator         cend() const noexcept { return _parent->_internalSpan.end(); }
        [[nodiscard]] constexpr iterator         end() const noexcept { return _parent->_internalSpan.end(); }
        [[nodiscard]] constexpr reverse_iterator rbegin() const noexcept { return _parent->_internalSpan.rbegin(); }
        [[nodiscard]] constexpr reverse_iterator rend() const noexcept { return _parent->_internalSpan.rend(); }
        [[nodiscard]] constexpr T*               data() const noexcept { return _parent->_internalSpan.data(); }
        T&                                       operator[](std::size_t i) const noexcept { return _parent->_internalSpan[i]; }
        T&                                       operator[](std::size_t i) noexcept { return _parent->_internalSpan[i]; }
        explicit(false) operator std::span<T>&() const noexcept { return _parent->_internalSpan; }
        explicit(false) operator std::span<T>&() noexcept { return _parent->_internalSpan; }

        constexpr void publish(std::size_t nSamplesToPublish) noexcept {
            auto&      requested        = _parent->_nRequestedSamplesToPublish;
            const auto alreadyRequested = (requested == Writer<U>::kNotPublished) ? 0UZ : requested;
            assert(nSamplesToPublish <= _parent->_internalSpan.size() - alreadyRequested && "n_produced must be <= than unpublished samples");
            requested = alreadyRequested + nSamplesToPublish;
        }
    }; // class WriterSpan

    static_assert(WriterSpanLike<WriterSpan<T>>);

    template<typename U>
    class Writer {
        friend class WriterSpan<U, SpanReleasePolicy::Terminate>;
        friend class WriterSpan<U, SpanReleasePolicy::ProcessAll>;
        friend class WriterSpan<U, SpanReleasePolicy::ProcessNone>;

        using BufferTypeLocal = std::shared_ptr<CircularBufferView>;

        static constexpr std::size_t kNotPublished = std::numeric_limits<std::size_t>::max(); // sentinel: publish() not yet called

        BufferTypeLocal _buffer; // controls buffer life-cycle, the rest are cache optimisations

        // doesn't have to be atomic because this writer is accessed (by design) always by the same thread.
        // These are the parameters for WriterSpan, only one WriterSpan can be reserved per writer
        std::size_t                         _nRequestedSamplesToPublish{0UZ}; // kNotPublished = not yet called; else accumulated count
        std::size_t                         _index{0UZ};
        std::size_t                         _offset{0UZ};
        std::span<T>                        _internalSpan{};     // internal span is managed by Writer and is shared across all WriterSpans reserved by this Writer
        std::size_t                         _instanceCount{0UZ}; // tracks live WriterSpan copies (needed by invokeProcessBulk)
        constexpr void                      incInstanceCount() noexcept { _instanceCount++; }
        constexpr void                      decInstanceCount() noexcept { _instanceCount--; }
        [[nodiscard]] constexpr bool        isLastInstance() const noexcept { return _instanceCount == 0; }
        [[nodiscard]] constexpr std::size_t instanceCount() const noexcept { return _instanceCount; }

    public:
        Writer() = delete;
        explicit Writer(std::shared_ptr<CircularBufferView> buffer) noexcept : _buffer(std::move(buffer)) {
            if (_buffer) {
                atomic_ref(_buffer->_writer_count).fetch_add(1UZ);
            }
        };

        Writer(Writer&& other) noexcept
            : _buffer(std::move(other._buffer)),                                                  //
              _nRequestedSamplesToPublish(std::exchange(other._nRequestedSamplesToPublish, 0UZ)), //
              _index(std::exchange(other._index, 0UZ)),                                           //
              _offset(std::exchange(other._offset, 0)),                                           //
              _internalSpan(std::exchange(other._internalSpan, std::span<T>{})) {};

        Writer(const Writer&)            = delete;
        Writer& operator=(const Writer&) = delete;

        Writer& operator=(Writer&& tmp) noexcept {
            std::swap(_buffer, tmp._buffer);
            std::swap(_nRequestedSamplesToPublish, tmp._nRequestedSamplesToPublish);
            std::swap(_index, tmp._index);
            std::swap(_offset, tmp._offset);
            std::swap(_internalSpan, tmp._internalSpan);

            return *this;
        }

        ~Writer() {
            if (_buffer) {
                gr::atomic_ref(_buffer->_writer_count).fetch_sub(1UZ);
            }
        }

        [[nodiscard]] constexpr BufferType buffer() const noexcept { return CircularBuffer(_buffer); };
        // scalar queries without the shared_ptr-copying buffer() temp (avoids per-round refcount churn)
        [[nodiscard]] std::size_t nReaders() const noexcept { return _buffer ? gr::atomic_ref(_buffer->_reader_count).load_acquire() : 0UZ; }
        [[nodiscard]] std::size_t nWriters() const noexcept { return _buffer ? gr::atomic_ref(_buffer->_writer_count).load_acquire() : 0UZ; }
        [[nodiscard]] bool        mayStopWithoutReaders() const noexcept { return !_buffer || gr::atomic_ref(_buffer->_mayStopWithoutReaders).load_acquire(); }
        [[nodiscard]] std::size_t bufferCapacity() const noexcept { return _buffer ? _buffer->_size : 0UZ; }
        [[nodiscard]] const void* bufferIdentity() const noexcept { return static_cast<const void*>(_buffer.get()); }

        [[nodiscard]] std::size_t bufferIndex() const noexcept { return _buffer ? _buffer->calculateIndex(_buffer->_claimStrategy._publishCursor.value()) : 0UZ; }

        template<SpanReleasePolicy policy = SpanReleasePolicy::ProcessNone>
        [[nodiscard]] constexpr auto tryReserve(std::size_t nSamples) noexcept -> WriterSpan<U, policy> {
            checkIfCanReserveAndAbortIfNeeded();
            _nRequestedSamplesToPublish = kNotPublished;

            if (nSamples == 0 || _buffer == nullptr) { // zero-capacity buffer can never satisfy a reservation
                return WriterSpan<U, policy>(this);
            }

            maybeReclaimUnderPressure(); // intrinsic writer-pressure path; independent of policy

            const std::optional<std::size_t> sequence = _buffer->_claimStrategy.tryNext(nSamples);
            if (sequence.has_value()) {
                const std::size_t index = _buffer->calculateIndex(sequence.value() + _buffer->_size - nSamples);
                return WriterSpan<U, policy>(this, index, sequence.value(), nSamples);
            } else {
                return WriterSpan<U, policy>(this);
            }
        }

        // Like tryReserve(nSamples) but additionally pre-`reserve()`s each reserved slot's element
        // to `elementReserveHint` (no-op unless ReservableElement<T>) — first touch grows from the
        // buffer PMR, steady state is allocation-free (pairs with clear()/shrink_to_fit()).
        template<SpanReleasePolicy policy = SpanReleasePolicy::ProcessNone>
        [[nodiscard]] constexpr auto tryReserve(std::size_t nSamples, std::size_t elementReserveHint) noexcept -> WriterSpan<U, policy> {
            WriterSpan<U, policy> span = tryReserve<policy>(nSamples);
            if constexpr (ReservableElement<T>) {
                for (std::size_t i = 0UZ; i < span.size(); ++i) {
                    span[i].reserve(elementReserveHint);
                }
            }
            return span;
        }

        template<SpanReleasePolicy policy = SpanReleasePolicy::ProcessNone>
        [[nodiscard]] constexpr auto reserve(std::size_t nSamples) noexcept -> WriterSpan<U, policy> {
            checkIfCanReserveAndAbortIfNeeded();
            _nRequestedSamplesToPublish = kNotPublished;

            if (nSamples == 0 || _buffer == nullptr) { // zero-capacity: return empty span instead of blocking forever
                return WriterSpan<U, policy>(this);
            }

            maybeReclaimUnderPressure(); // see tryReserve
            const auto        sequence = _buffer->_claimStrategy.next(nSamples);
            const std::size_t index    = _buffer->calculateIndex(sequence + _buffer->_size - nSamples);
            return WriterSpan<U, policy>(this, index, sequence, nSamples);
        }

        // see tryReserve(nSamples, elementReserveHint)
        template<SpanReleasePolicy policy = SpanReleasePolicy::ProcessNone>
        [[nodiscard]] constexpr auto reserve(std::size_t nSamples, std::size_t elementReserveHint) noexcept -> WriterSpan<U, policy> {
            WriterSpan<U, policy> span = reserve<policy>(nSamples);
            if constexpr (ReservableElement<T>) {
                for (std::size_t i = 0UZ; i < span.size(); ++i) {
                    span[i].reserve(elementReserveHint);
                }
            }
            return span;
        }

        [[nodiscard]] constexpr std::size_t                position() const noexcept { return _buffer ? _buffer->_claimStrategy._publishCursor.value() : 0UZ; }
        [[nodiscard]] constexpr std::size_t                available() const noexcept { return _buffer ? _buffer->_claimStrategy.getRemainingCapacity() : 0UZ; }
        [[nodiscard]] constexpr std::pmr::memory_resource* resource() const noexcept { return _buffer ? _buffer->_resource : std::pmr::get_default_resource(); }
        [[nodiscard]] constexpr bool                       isPublishRequested() const noexcept { return _nRequestedSamplesToPublish != kNotPublished; }
        [[nodiscard]] constexpr std::size_t                nRequestedSamplesToPublish() const noexcept { return _nRequestedSamplesToPublish == kNotPublished ? 0UZ : _nRequestedSamplesToPublish; };

    private:
        constexpr void maybeReclaimUnderPressure() noexcept {
            if constexpr (Clearable<T>) {
                if (_buffer->needsReclaim()) {
                    _buffer->reclaimBehindReader(HouseKeepDepth::Deep);
                }
            }
        }

        constexpr void checkIfCanReserveAndAbortIfNeeded() const noexcept {
#ifndef NDEBUG
            // diagnostic-only: writer-local state checked in single-threaded context
            if constexpr (std::is_base_of_v<MultiProducerStrategy<SIZE, TWaitStrategy>, ClaimType>) {
                if (_internalSpan.size() - nRequestedSamplesToPublish() != 0) {
                    gr::print(stderr,
                        "An error occurred: The method CircularBuffer::MultiWriter::reserve() was invoked for the second time in succession, "
                        "a previous WriterSpan was not fully published, {} samples remain unpublished.",
                        _internalSpan.size() - nRequestedSamplesToPublish());
                    std::abort();
                }

            } else {
                if (!_internalSpan.empty() && !isPublishRequested()) {
                    gr::print(stderr,
                        "An error occurred: The method CircularBuffer::SingleWriter::reserve() was invoked for the second time in succession "
                        "without calling publish() for a previous WriterSpan, {} samples was reserved.",
                        _internalSpan.size());
                    std::abort();
                }
            }
#endif
        }
    }; // class Writer

    template<typename U = T>
    class Reader;

    template<typename U = T, SpanReleasePolicy policy = SpanReleasePolicy::ProcessNone>
    class ReaderSpan {
        Reader<U>*         _parent = nullptr;
        std::span<const T> _internalSpan{};

    public:
        using element_type     = T;
        using value_type       = typename std::remove_cv_t<T>;
        using iterator         = typename std::span<const T>::iterator;
        using reverse_iterator = typename std::span<const T>::reverse_iterator;
        using pointer          = typename std::span<const T>::reverse_iterator;

        explicit ReaderSpan(Reader<U>* parent) noexcept : _parent(parent) { _parent->incInstanceCount(); }

        explicit constexpr ReaderSpan(Reader<U>* parent, std::size_t index, std::size_t nRequested) noexcept : _parent(parent), _internalSpan({&_parent->_buffer->_data[index], nRequested}) { _parent->incInstanceCount(); }

        ReaderSpan(const ReaderSpan& other) : _parent(other._parent), _internalSpan(other._internalSpan) { _parent->incInstanceCount(); }

        ReaderSpan& operator=(const ReaderSpan& other) {
            if (this != &other) {
                _parent       = other._parent;
                _internalSpan = other._internalSpan;
                _parent->incInstanceCount();
            }
            return *this;
        }

        ~ReaderSpan() {
            _parent->decInstanceCount();

            if (_parent->isLastInstance()) {
                if (_parent->isConsumeRequested()) {
                    std::ignore = performConsume<false>(_parent->_nRequestedSamplesToConsume); // already validated by consume()/tryConsume()
                } else {
                    if constexpr (spanReleasePolicy() == SpanReleasePolicy::Terminate) {
                        assert(false && "CircularBuffer::ReaderSpan() - omitted consume() call for SpanReleasePolicy::Terminate");
                        std::abort();
                    } else if constexpr (spanReleasePolicy() == SpanReleasePolicy::ProcessAll) {
                        std::ignore = performConsume(_parent->_nSamplesFirstGet);
                    } else if constexpr (spanReleasePolicy() == SpanReleasePolicy::ProcessNone) {
                        std::ignore = performConsume(0UZ);
                    }
                }
            }
        }

        [[nodiscard]] constexpr static SpanReleasePolicy spanReleasePolicy() noexcept { return policy; }
        [[nodiscard]] constexpr bool                     isConsumeRequested() const noexcept { return _parent->isConsumeRequested(); }

        constexpr void                      releaseConsumeRequest() noexcept { _parent->_nRequestedSamplesToConsume = std::numeric_limits<std::size_t>::max(); }
        [[nodiscard]] constexpr std::size_t instanceCount() const noexcept { return _parent->instanceCount(); }
        [[nodiscard]] constexpr std::size_t nRequestedSamplesToConsume() const { return _parent->nRequestedSamplesToConsume(); }

        [[nodiscard]] constexpr std::size_t      size() const noexcept { return _internalSpan.size(); }
        [[nodiscard]] constexpr std::size_t      size_bytes() const noexcept { return size() * sizeof(T); }
        [[nodiscard]] constexpr bool             empty() const noexcept { return _internalSpan.empty(); }
        [[nodiscard]] constexpr iterator         cbegin() const noexcept { return _internalSpan.begin(); }
        [[nodiscard]] constexpr iterator         begin() const noexcept { return _internalSpan.begin(); }
        [[nodiscard]] constexpr iterator         cend() const noexcept { return _internalSpan.end(); }
        [[nodiscard]] constexpr iterator         end() const noexcept { return _internalSpan.end(); }
        [[nodiscard]] constexpr const T&         front() const noexcept { return _internalSpan.front(); }
        [[nodiscard]] constexpr const T&         back() const noexcept { return _internalSpan.back(); }
        [[nodiscard]] constexpr auto             first(std::size_t count) const noexcept { return _internalSpan.first(count); }
        [[nodiscard]] constexpr auto             last(std::size_t count) const noexcept { return _internalSpan.last(count); }
        [[nodiscard]] constexpr reverse_iterator rbegin() const noexcept { return _internalSpan.rbegin(); }
        [[nodiscard]] constexpr reverse_iterator rend() const noexcept { return _internalSpan.rend(); }
        [[nodiscard]] constexpr const T*         data() const noexcept { return _internalSpan.data(); }
        const T&                                 operator[](std::size_t i) const noexcept { return _internalSpan[i]; }
        const T&                                 operator[](std::size_t i) noexcept { return _internalSpan[i]; }
        explicit(false) operator const std::span<const T>&() const noexcept { return _internalSpan; }
        explicit(false) operator std::span<const T>&() noexcept { return _internalSpan; }

        template<bool strict_check = true>
        [[nodiscard]] bool consume(std::size_t nSamples) noexcept {
            if (isConsumeRequested()) {
                assert(false && "An error occurred: The method CircularBuffer::ReaderSpan::consume() was invoked for the second time in succession, a corresponding ReaderSpan was already consumed.");
            }
            return tryConsume<strict_check>(nSamples);
        }

        template<bool strict_check = true>
        [[nodiscard]] bool tryConsume(std::size_t nSamples) noexcept {
            if (isConsumeRequested()) {
                return false;
            }
            if constexpr (strict_check) {
                if (nSamples > _parent->_nSamplesFirstGet) { // get() already validated availability for up to _nSamplesFirstGet samples
                    if (nSamples > _parent->available()) {
                        return false;
                    }
                }
            }
            _parent->_nRequestedSamplesToConsume = nSamples;
            return true;
        }

    private:
        template<bool strict_check = true>
        [[nodiscard]] bool performConsume(std::size_t nSamples) noexcept {
            _parent->_nSamplesFirstGet           = std::numeric_limits<std::size_t>::max();
            _parent->_nRequestedSamplesToConsume = std::numeric_limits<std::size_t>::max();
            if (_parent->_buffer == nullptr) { // zero-capacity: only consume(0) can succeed
                _parent->_nSamplesConsumed = 0UZ;
                return nSamples == 0UZ;
            }
            if constexpr (strict_check) {
                if (nSamples == 0) {
                    return true;
                }

                if (nSamples > _parent->available()) {
                    return false;
                }
            }
            _parent->_readIndexCached += nSamples;
            _parent->_readIndex->position.store(_parent->_readIndexCached, std::memory_order_release); // each Reader is the sole writer of its position
            if constexpr (producerType == ProducerType::Single) {
                if (gr::atomic_ref(_parent->_buffer->_reader_count).load_acquire() > 2) {
#if defined(__x86_64__) || defined(__i386__)
                    asm volatile("pause" ::: "memory"); // ~10 cycles: pace consumer to reduce _publishCursor coherence pressure
#elif defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#endif
                }
            }
            _parent->_nSamplesConsumed = nSamples;
            return true;
        }

    }; // class ReaderSpan
    static_assert(ReaderSpanLike<ReaderSpan<T>>);

    template<typename U>
    class Reader {
        friend class ReaderSpan<U, SpanReleasePolicy::Terminate>;
        friend class ReaderSpan<U, SpanReleasePolicy::ProcessAll>;
        friend class ReaderSpan<U, SpanReleasePolicy::ProcessNone>;

        using BufferTypeLocal = std::shared_ptr<CircularBufferView>;

        ReaderCursors::Cursor* _readIndex{nullptr}; // owned by the buffer's reader list, so `_buffer` keeps it alive; null for a zero-capacity reader
        std::size_t            _readIndexCached{0UZ};
        BufferTypeLocal        _buffer; // controls buffer life-cycle, the rest are cache optimisations
        std::size_t            _nSamplesFirstGet{std::numeric_limits<std::size_t>::max()};
        mutable std::size_t    _instanceCount{0UZ}; // tracks live ReaderSpan copies (needed by invokeProcessBulk)
        std::size_t            _nRequestedSamplesToConsume{std::numeric_limits<std::size_t>::max()};
        std::size_t            _nSamplesConsumed{0UZ};

        constexpr void                      incInstanceCount() const noexcept { _instanceCount++; }
        constexpr void                      decInstanceCount() const noexcept { _instanceCount--; }
        [[nodiscard]] constexpr bool        isLastInstance() const noexcept { return _instanceCount == 0; }
        [[nodiscard]] constexpr std::size_t instanceCount() const noexcept { return _instanceCount; }

        std::size_t bufferIndex() const noexcept { return _buffer->calculateIndex(_readIndexCached); }

    public:
        Reader() = delete;
        explicit Reader(std::shared_ptr<CircularBufferView> buffer) noexcept : _buffer(std::move(buffer)) {
            if (_buffer) {
                _readIndex = _buffer->_claimStrategy._readers.add(_buffer->_claimStrategy._publishCursor);
                gr::atomic_ref(_buffer->_mayStopWithoutReaders).store_release(false);
                gr::atomic_ref(_buffer->_reader_count).fetch_add(1UZ);
                _readIndexCached = _readIndex->position.load(std::memory_order_acquire);
            }
        }

        Reader(Reader&& other) noexcept
            : _readIndex(std::exchange(other._readIndex, nullptr)),                                                                             //
              _readIndexCached(std::exchange(other._readIndexCached, _readIndex ? _readIndex->position.load(std::memory_order_acquire) : 0UZ)), //
              _buffer(std::move(other._buffer)),                                                                                                //
              _nSamplesFirstGet(other._nSamplesFirstGet),                                                                                       //
              _instanceCount(other._instanceCount),                                                                                             //
              _nRequestedSamplesToConsume(other._nRequestedSamplesToConsume),                                                                   //
              _nSamplesConsumed(other._nSamplesConsumed) {}

        Reader(const Reader&)            = delete;
        Reader& operator=(const Reader&) = delete;

        Reader& operator=(Reader&& tmp) noexcept {
            std::swap(_readIndex, tmp._readIndex);
            std::swap(_readIndexCached, tmp._readIndexCached);
            std::swap(_buffer, tmp._buffer);
            std::swap(_nSamplesFirstGet, tmp._nSamplesFirstGet);
            std::swap(_instanceCount, tmp._instanceCount);
            std::swap(_nRequestedSamplesToConsume, tmp._nRequestedSamplesToConsume);
            std::swap(_nSamplesConsumed, tmp._nSamplesConsumed);
            return *this;
        };
        ~Reader() {
            if (_buffer) {
                ReaderCursors::release(_readIndex);
                gr::atomic_ref(_buffer->_reader_count).fetch_sub(1UZ);
            }
        }

        [[nodiscard]] constexpr BufferType buffer() const noexcept { return CircularBuffer(_buffer); };
        // scalar queries without the shared_ptr-copying buffer() temp (avoids per-round refcount churn)
        [[nodiscard]] std::size_t nReaders() const noexcept { return _buffer ? gr::atomic_ref(_buffer->_reader_count).load_acquire() : 0UZ; }
        [[nodiscard]] std::size_t nWriters() const noexcept { return _buffer ? gr::atomic_ref(_buffer->_writer_count).load_acquire() : 0UZ; }
        void                      markFinished() noexcept {
            if (_buffer) {
                gr::atomic_ref(_buffer->_mayStopWithoutReaders).store_release(true);
            }
        }
        [[nodiscard]] std::size_t           bufferCapacity() const noexcept { return _buffer ? _buffer->_size : 0UZ; }
        [[nodiscard]] const void*           bufferIdentity() const noexcept { return static_cast<const void*>(_buffer.get()); }
        [[nodiscard]] constexpr std::size_t nSamplesConsumed() const noexcept { return _nSamplesConsumed; };
        [[nodiscard]] constexpr bool        isConsumeRequested() const noexcept { return _nRequestedSamplesToConsume != std::numeric_limits<std::size_t>::max(); }
        [[nodiscard]] constexpr std::size_t nRequestedSamplesToConsume() const noexcept { return _nRequestedSamplesToConsume; }

        template<SpanReleasePolicy policy = SpanReleasePolicy::ProcessNone>
        [[nodiscard]] constexpr auto get(const std::size_t nRequested = std::numeric_limits<std::size_t>::max()) noexcept -> ReaderSpan<U, policy> {
            if (isConsumeRequested()) {
                assert(false && "An error occurred: The method CircularBuffer::Reader::get() was invoked after consume() methods was explicitly invoked.");
            }

            if (_buffer == nullptr) { // zero-capacity (e.g. unconnected port): always-empty span
                if (_nSamplesFirstGet == std::numeric_limits<std::size_t>::max()) {
                    _nSamplesFirstGet = 0UZ;
                    _nSamplesConsumed = 0UZ;
                }
                return ReaderSpan<U, policy>(this);
            }

            std::size_t nSamples{nRequested};
            if (nSamples == std::numeric_limits<std::size_t>::max()) {
                nSamples = available();
            } else {
                assert(nSamples <= available() && "Number of required samples is more than number of available samples.");
            }
            if (_nSamplesFirstGet == std::numeric_limits<std::size_t>::max()) {
                _nSamplesFirstGet = nSamples;
                _nSamplesConsumed = 0UZ;
            } else {
                nSamples = std::min(nSamples, _nSamplesFirstGet);
            }
            return ReaderSpan<U, policy>(this, bufferIndex(), nSamples);
        }

        [[nodiscard]] constexpr std::size_t position() const noexcept { return _readIndexCached; }

        [[nodiscard]] constexpr std::size_t available() const noexcept { return _buffer ? (_buffer->_claimStrategy._publishCursor.value() - _readIndexCached) : 0UZ; }
    }; // class Reader

    [[nodiscard]] constexpr static std::pmr::polymorphic_allocator<T> DefaultAllocator() {
        if constexpr (has_posix_mmap_interface && std::is_trivially_copyable_v<T>) {
            return double_mapped_memory_resource::allocator<T>();
        } else {
            return std::pmr::polymorphic_allocator<T>();
        }
    }

    std::shared_ptr<CircularBufferView> _sharedView;
    explicit CircularBuffer(std::shared_ptr<CircularBufferView> sharedView) : _sharedView(std::move(sharedView)) {}

public:
    CircularBuffer() = delete;
    explicit CircularBuffer(std::size_t minSize, std::pmr::polymorphic_allocator<T> allocator = DefaultAllocator()) {
        if (minSize == 0UZ) { // zero-capacity placeholder (e.g. unconnected port): no view, no allocation
            return;
        }
        using AllocatorTraits = std::allocator_traits<std::pmr::polymorphic_allocator<T>>;

        // RTTI-free: the host singleton is an identity compare; any other double-mapping resource declares itself
        bool isMmap = false;
        if constexpr (has_posix_mmap_interface) {
            isMmap = allocator.resource() == double_mapped_memory_resource::defaultAllocator();
        }
        const MemoryResourceCapabilities capabilities = isMmap ? MemoryResourceCapabilities{} : memoryResourceCapabilities(allocator.resource());
        isMmap                                        = isMmap || capabilities.usesMMAP;
        const bool deviceOnly                         = capabilities.deviceOnly;
        if (deviceOnly && !isMmap && capabilities.copyWithin == nullptr) {
            gr::pmr::fail_allocation("CircularBuffer: a device-only resource must either double-map or offer copyWithin, else the wrap mirror would fault on the host");
        }
        if (deviceOnly && !std::is_trivially_copyable_v<T>) {
            gr::pmr::fail_allocation("CircularBuffer: device-only memory cannot hold a non-trivially-copyable element type — its elements can never be constructed or destroyed on the host");
        }
        const std::size_t size     = CircularBufferView::align_with_page_size(minSize, isMmap, capabilities.granularity);
        const std::size_t dataSize = CircularBufferView::buffer_size(size, isMmap);

        T*                      data        = allocator.allocate(dataSize);
        std::size_t             constructed = 0UZ;
        bool                    owned       = false;
        const gr::on_scope_exit rollback{[&owned, &constructed, &allocator, data, dataSize] {
            if (!owned) [[unlikely]] { // a throwing element constructor or view allocation
                for (std::size_t i = 0UZ; i < constructed; ++i) {
                    AllocatorTraits::destroy(allocator, data + i);
                }
                allocator.deallocate(data, dataSize);
            }
        }};
        if (!deviceOnly) { // device-only memory faults on host access
            for (; constructed < dataSize; ++constructed) {
                AllocatorTraits::construct(allocator, data + constructed);
            }
        }

        auto deleter = [alloc = allocator, dataSize, deviceOnly](CircularBufferView* v) mutable noexcept {
            using AlocT = std::allocator_traits<std::pmr::polymorphic_allocator<T>>;
            if (!deviceOnly) {
                for (std::size_t i = 0; i < dataSize; ++i) {
                    AlocT::destroy(alloc, v->_data + i);
                }
            }
            alloc.deallocate(v->_data, dataSize);
            delete v;
        };
        std::unique_ptr<CircularBufferView, decltype(deleter)> viewOwner(new CircularBufferView(size, isMmap, data, allocator.resource(), capabilities), deleter);
        owned       = true;
        _sharedView = std::shared_ptr<CircularBufferView>(std::move(viewOwner));
    }
    ~CircularBuffer() = default;

    // CircularBuffer is just a shared pointer over CircularBufferView,
    // it is Ok to have copy and move operations.
    CircularBuffer(const CircularBuffer&)                = default;
    CircularBuffer(CircularBuffer&&) noexcept            = default;
    CircularBuffer& operator=(const CircularBuffer&)     = default;
    CircularBuffer& operator=(CircularBuffer&&) noexcept = default;

    [[nodiscard]] std::size_t size() const noexcept { return _sharedView ? _sharedView->_size : 0UZ; }

    /// true when a new ring for `minSize` samples from `resource` (nullptr: the default) would have this ring's size and memory
    [[nodiscard]] bool sameAsNew(std::size_t minSize, const std::pmr::memory_resource* resource) const noexcept {
        const std::pmr::memory_resource* const requested = resource != nullptr ? resource : DefaultAllocator().resource();
        if (!_sharedView || _sharedView->_resource != requested) {
            return false;
        }
        const std::size_t newSize = CircularBufferView::align_with_page_size(minSize, _sharedView->_isMmapAllocated, allocationGranularity(requested));
        return _sharedView->_size == newSize;
    }

    void setPublishNotifier(std::shared_ptr<gr::Sequence> sequence) noexcept {
        if (_sharedView) {
            _sharedView->setPublishNotifier(std::move(sequence));
        }
    }
    [[nodiscard]] BufferWriterLike auto new_writer() { return Writer<T>(_sharedView); }
    [[nodiscard]] BufferReaderLike auto new_reader() { return Reader<T>(_sharedView); }

    // implementation specific interface -- not part of public Buffer / production-code API
    [[nodiscard]] std::size_t n_writers() const { return _sharedView ? gr::atomic_ref(_sharedView->_writer_count).load_acquire() : 0UZ; }
    [[nodiscard]] std::size_t n_readers() const { return _sharedView ? gr::atomic_ref(_sharedView->_reader_count).load_acquire() : 0UZ; }
    [[nodiscard]] const auto& claim_strategy() { return _sharedView->_claimStrategy; }
    [[nodiscard]] const auto& cursor_sequence() { return _sharedView->_claimStrategy._publishCursor; }

    [[nodiscard]] std::size_t min_reader_position() const noexcept {
        if (!_sharedView) {
            return 0UZ;
        }
        const std::size_t slowest = _sharedView->_claimStrategy._readers.min();
        return slowest == ReaderCursors::kFree ? _sharedView->_claimStrategy._publishCursor.value() : slowest; // no readers: everything published counts as read, because nobody will ever read it
    }

    constexpr void houseKeeping(HouseKeepDepth depth) noexcept {
        if (_sharedView) {
            _sharedView->reclaimBehindReader(depth);
        }
    }
};
static_assert(BufferLike<CircularBuffer<int32_t>>);

} // namespace gr
#endif // GNURADIO_CIRCULARBUFFER_HPP
