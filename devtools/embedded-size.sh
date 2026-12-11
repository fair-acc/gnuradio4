#!/usr/bin/env bash
# embedded size gate: per binary the text and static RAM (`size -A`), peak heap and peak RSS of one run, and the
# hosted-runtime symbols an MCU build cannot provide (threads, mutexes, mmap, dlopen, locale); exits 1 when one is linked or a binary exits non-zero
# usage: embedded-size.sh <binary>...
set -euo pipefail
(($# > 0)) || {
    echo "usage: $0 <binary>..." >&2
    exit 2
}
workDir=$(mktemp -d)
trap 'rm -rf "$workDir"' EXIT

cat >"$workDir/peak-heap.c" <<'EOF'
#include <malloc.h>
#include <stdio.h>

extern void* __libc_malloc(size_t);
extern void* __libc_calloc(size_t, size_t);
extern void* __libc_realloc(void*, size_t);
extern void* __libc_memalign(size_t, size_t);
extern void  __libc_free(void*);

static size_t liveBytes, peakBytes;

static void* counted(void* block) {
    if (block) {
        size_t live = __atomic_add_fetch(&liveBytes, malloc_usable_size(block), __ATOMIC_RELAXED);
        size_t peak = __atomic_load_n(&peakBytes, __ATOMIC_RELAXED);
        while (live > peak && !__atomic_compare_exchange_n(&peakBytes, &peak, live, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    }
    return block;
}
static void released(void* block) {
    if (block) {
        __atomic_sub_fetch(&liveBytes, malloc_usable_size(block), __ATOMIC_RELAXED);
    }
}

void* malloc(size_t size) { return counted(__libc_malloc(size)); }
void* calloc(size_t count, size_t size) { return counted(__libc_calloc(count, size)); }
void* realloc(void* block, size_t size) {
    released(block);
    return counted(__libc_realloc(block, size));
}
void* memalign(size_t alignment, size_t size) { return counted(__libc_memalign(alignment, size)); }
void* aligned_alloc(size_t alignment, size_t size) { return counted(__libc_memalign(alignment, size)); }
int   posix_memalign(void** block, size_t alignment, size_t size) { return (*block = counted(__libc_memalign(alignment, size))) ? 0 : 12; }
void  free(void* block) {
    released(block);
    __libc_free(block);
}

__attribute__((destructor)) static void reportPeak(void) { fprintf(stderr, "peak-heap-bytes %zu\n", peakBytes); }
EOF
cc -O2 -shared -fPIC -o "$workDir/peak-heap.so" "$workDir/peak-heap.c"

kHostedSymbols='^(pthread_create|pthread_mutex_lock|pthread_cond_wait|mmap|mmap64|dlopen)$|^std::(locale|thread)\b'
kHostedMembers='\((locale_init|ios_init|fs_path|thread)\.o\)'
kExceptionMembers='\((eh_throw|eh_personality|unwind-dw2)\.o\)'
echo "| binary | .text | .rodata | unwind | static RAM | peak heap | peak RSS | hosted symbols | exception runtime |"
echo "| ------ | ----: | ------: | -----: | ---------: | --------: | -------: | -------------- | ----------------- |"
status=0
for binary in "$@"; do
    sections=$(size -A "$binary")
    sectionBytes() { awk -v wanted="$*" 'BEGIN { split(wanted, names, " "); for (i in names) keep[names[i]] = 1 } ($1 in keep) { sum += $2 } END { print sum + 0 }' <<<"$sections"; }
    /usr/bin/time -f "peak-rss-kb %M" env LD_PRELOAD="$workDir/peak-heap.so" "$binary" >/dev/null 2>"$workDir/run.log" || { echo "error: $binary exits non-zero, so its peak heap and RSS are not measured" >&2; status=1; }
    peakHeap=$(awk '/^peak-heap-bytes/ { print $2 }' "$workDir/run.log")
    peakRss=$(awk '/^peak-rss-kb/ { print $2 * 1024 }' "$workDir/run.log")
    linkedMembers() { [[ ! -f $binary.map ]] || awk '/^Discarded input sections/ { skip = 1 } /^Linker script and memory map/ { skip = 0 } !skip' "$binary.map" | grep -E -o "$1" | tr -d '()'; }
    hosted=$({
        { nm -D -C "$binary" 2>/dev/null; nm -C "$binary" 2>/dev/null; } | sed -E 's/^ *[0-9a-fA-F]* +[A-Za-z?-] //; s/@.*//' | grep -E -o "$kHostedSymbols"
        linkedMembers "$kHostedMembers"
    } | sort -u | paste -sd, || true)
    exceptionRuntime=$(linkedMembers "$kExceptionMembers" | sort -u | paste -sd, || true)
    [[ -z $hosted ]] || status=1
    printf '| %s | %s | %s | %s | %s | %s | %s | %s | %s |\n' "$(basename "$binary")" "$(sectionBytes .text)" "$(sectionBytes .rodata)" \
        "$(sectionBytes .eh_frame .eh_frame_hdr .gcc_except_table)" "$(sectionBytes .data .bss .tdata .tbss)" "${peakHeap:-?}" "${peakRss:-?}" "${hosted:-none}" "${exceptionRuntime:-none}"
done
exit $status
