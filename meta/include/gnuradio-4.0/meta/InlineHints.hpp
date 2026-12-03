#ifndef GNURADIO_META_INLINE_HINTS_HPP
#define GNURADIO_META_INLINE_HINTS_HPP

// `forceinline` for measured hot spots only: inlined code grows the binary and can fall out of the instruction cache.
// `neverinline` for cold code (set-up, settings, errors): out of line, optimised for size and placed with other cold code;
// with GCC also outside inter-procedural analysis (`noipa`, which Clang lacks), so callers are neither cloned nor specialised for it.
// Not for a function its callers run unconditionally before hot code (a block's constructor, `init()`):
// GCC then treats the whole caller as unlikely to run; use `[[gnu::noinline]]`.
#define forceinline inline __attribute__((always_inline))

#if defined(__clang__)
#define neverinline [[gnu::noinline, gnu::cold]]
#else
#define neverinline [[gnu::noinline, gnu::noipa, gnu::cold]]
#endif

#endif // GNURADIO_META_INLINE_HINTS_HPP
