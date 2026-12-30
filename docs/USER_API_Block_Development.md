# GR4 Block Development — User-API Reference

GR4 blocks are `struct`s that inherit from `gr::Block<Derived>` via CRTP.
Settings are (optionally) declared as `Annotated<T, "name", ...>` fields and exposed
through compile-time reflection via `GR_MAKE_REFLECTABLE`. Blocks implement exactly one
processing function — `processOne` (per-sample), `processBulk` (span-based, including the device overload), or
`work(..)` (advanced, from scratch).

Focus on **your algorithm** — the framework handles scheduling, buffer management, tag
propagation, SIMD vectorisation, and settings synchronisation. Lean on `std::ranges`,
`std::algorithms`, and value semantics; avoid manual loops and raw pointers.

## TL;DR — minimal block

```cpp
#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>

// marker macro — parsed at build time by `parse_registrations`
// syntax: GR_REGISTER_BLOCK(fully::qualified::Name, [T], [type1, type2, ...])
//   [T]              — template parameter placeholder expanded over the type list
//   [float, double]  — types to instantiate the block for
GR_REGISTER_BLOCK(example::Gain, [T], [float, double])

namespace example {

template<typename T>
struct Gain : gr::Block<Gain<T>> {
    using Description = Doc<R""(Multiplies input samples by a constant gain factor.)"">;

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    gr::Annotated<float, "gain", gr::Doc<"linear gain">, gr::Unit<"dB">> gain = 1.0f;

    GR_MAKE_REFLECTABLE(Gain, in, out, gain);

    // t_or_simd<T> accepts both scalar T and SIMD vector types — the framework
    // automatically vectorises processOne calls when the method is const & noexcept
    template<gr::meta::t_or_simd<T> V>
    [[nodiscard]] constexpr V processOne(const V& a) const noexcept {
        return a * static_cast<T>(gain);
    }
};

} // namespace example
```

## Block anatomy — canonical member order

Members **must** appear in this order (blank lines separate groups):

```cpp
template<typename T>
struct MyBlock : gr::Block<MyBlock<T>> {
    // 1. type aliases & nested types
    using Description = Doc<R""(one-line purpose)"">;
    using value_type  = T;

    // 2. ports
    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    // 3. settings & public fields
    gr::Annotated<float, "sample_rate", gr::Doc<"signal sample rate">, gr::Unit<"Hz">> sample_rate = 1.f;

    // 4. GR_MAKE_REFLECTABLE
    GR_MAKE_REFLECTABLE(MyBlock, in, out, sample_rate);

    // 5. private state (prefixed _)
    float _cachedCoeff = 0.f;

    // 6. lifecycle methods: start(), stop(), reset(), pause(), resume()
    // 7. processing: processOne() XOR processBulk()
    // 8. settingsChanged(...)
    // 9. helper methods
};
```

> **No custom constructors or destructors.** `Block<T>` provides a carefully sequenced
> constructor that initialises the CRTP chain, reflection metadata, settings pipeline,
> and port buffers. Custom constructors bypass this and break settings deserialisation,
> `property_map` initialisation (via `emplaceBlock<T>({...})`), and lifecycle contracts.
> Use default field initialisers for state, and `settingsChanged()` or `start()` for
> derived initialisation logic.

## Ports

### Static ports

```cpp
gr::PortIn<float>  in;       // single input
gr::PortOut<float> out;      // single output
```

### Dynamic ports

A reflected `std::vector` of ports is a port list: its size is set like a setting, under the list's own name, and an edge to a port past its end grows it.
The vector's initialiser is the default count.
Neither a context, a tag nor `resetDefaults()` changes it, a running block keeps it, and a client or an edge asks for at most `gr::port::kMaxPorts` ports;
a list shrinks only over ports without a connection.

```cpp
std::vector<gr::PortIn<T, gr::Async>>  inputs = std::vector<gr::PortIn<T, gr::Async>>(2UZ);
std::vector<gr::PortOut<T, gr::Async>> outputs{};

GR_MAKE_REFLECTABLE(MyBlock, inputs, outputs);
```

```cpp
auto& block = graph.emplaceBlock<MyBlock<float>>({{"inputs", gr::Size_t{4U}}});
const std::expected<void, gr::Error> connected = graph.connect(source, "out", block, "inputs#5"); // grows inputs to six ports
```

`settingsChanged` sees the list's name among the new settings when its size changed, and may refuse it, or size a partner list with `gr::resizePorts`:

```cpp
std::expected<void, gr::Error> settingsChanged(const gr::property_map& /*old*/, const gr::property_map& newSettings) {
    if (newSettings.contains("inputs")) {
        return gr::resizePorts(outputs, inputs.size());
    }
    return {};
}
```

### Port attributes

| Attribute                       | Effect                                               |
| ------------------------------- | ---------------------------------------------------- |
| _(none)_                        | synchronous, required (default)                      |
| `gr::Async`                     | rate-decoupled; excluded from synchronous scheduling |
| `gr::Optional`                  | may be left unconnected                              |
| `gr::RequiredSamples<min, max>` | constrain min/max samples per work call              |

### Port span concepts (for `processBulk`)

| Concept              | Used for                                               |
| -------------------- | ------------------------------------------------------ |
| `gr::InputSpanLike`  | input spans — `consume(n)`, `tags()`, `rawTags`        |
| `gr::OutputSpanLike` | output spans — `publish(n)`, `publishTag(map, offset)` |

Reference: [`Selector.hpp`](../blocks/basic/include/gnuradio-4.0/basic/Selector.hpp) (dynamic ports), [`Soapy.hpp`](../blocks/soapy/include/gnuradio-4.0/soapy/Soapy.hpp) (conditional port count)

## Settings & `Annotated<T, ...>`

### Plain fields vs. `Annotated<T, ...>`

Any reflected field (listed in `GR_MAKE_REFLECTABLE`) is a setting — `Annotated<>` is
optional but recommended:

```cpp
// plain field — works, but no metadata for UIs, documentation generators, or unit validation
float sample_rate = 48000.f;

// annotated — carries description, unit, visibility, and value-range limits
gr::Annotated<float, "sample_rate", gr::Doc<"signal sample rate">, gr::Unit<"Hz">,
              gr::Visible, gr::Limits<1.f, 1e9f>> sample_rate = 48000.f;
```

Use `Annotated<>` when a setting should appear in auto-generated runtime documentation,
UI settings panels, or when you want automatic quantity/unit annotation and range validation.
Plain fields suffice for internal parameters that are not user-facing.

### Full syntax

```cpp
gr::Annotated<T, "snake_case_name", Doc<"...">, Unit<"[V]">, Visible, Limits<min, max>>
```

| Annotation         | Purpose                                         |
| ------------------ | ----------------------------------------------- |
| `Doc<"...">`       | human-readable description                      |
| `Unit<"[V]">`      | physical SI unit (ISO 80000-1:2022)             |
| `Visible`          | show in UI settings panels                      |
| `Limits<min, max>` | value range validation (compile-time constants) |

### Shorthand alias

Blocks with many settings often define a local alias:

```cpp
template<typename U, gr::meta::fixed_string description = "", typename... Arguments>
using A = gr::Annotated<U, description, Arguments...>;

A<gr::Size_t, "n_pre", gr::Visible, gr::Limits<0U, 4096U>> n_pre = 0U;
```

### Supported types

Scalars (`float`, `double`, `int`, ...), `std::string`, enums, `std::vector<T>`,
`std::array<T, N>`, `gr::Tensor<T>`, `std::complex<T>`, `gr::UncertainValue<T>`.

### When to use `std::vector<T>` vs. `std::array<T, N>` vs. `gr::Tensor<T>`

| Type               | Use case                                                                                                 |
| ------------------ | -------------------------------------------------------------------------------------------------------- |
| `std::vector<T>`   | variable-length 1D data — filter coefficients, lookup tables, any list whose size changes at runtime     |
| `std::array<T, N>` | fixed-length 1D data — compile-time-known small buffers (e.g. 3-element RGB, fixed-order filter)         |
| `gr::Tensor<T>`    | multi-dimensional data — matrices, spectral maps, anything with rank > 1 or mixed static/dynamic extents |

For simple 1D settings, prefer `std::vector<T>` (runtime-sized) or `std::array<T, N>`
(fixed-size). Reserve `Tensor<T>` for genuinely multi-dimensional data.

### `GR_MAKE_REFLECTABLE`

Lists the block type followed by **all** reflected members (ports and settings).
The macro enables compile-time reflection, serialisation, and the settings pipeline.

```cpp
GR_MAKE_REFLECTABLE(MyBlock, in, out, sample_rate, threshold);
```

### `property_map` wire format

```cpp
using gr::property_map = gr::pmt::ValueMap;  // packed-blob, USM-portable, one PMR alloc per map
```

Settings are read and written as `property_map` key–value pairs where keys match
the `snake_case` setting name and values are `gr::Value` (alias for `gr::pmt::Value`).
The storage is a contiguous byte-blob holding a fixed-size header, a packed array of entry
records, and a payload pool — `map.blob()` returns the on-wire bytes directly, no encode step.

Reference: [`Soapy.hpp`](../blocks/soapy/include/gnuradio-4.0/soapy/Soapy.hpp) (rich annotations), [`Rotator.hpp`](../blocks/math/include/gnuradio-4.0/math/Rotator.hpp) (XOR constraints)

## Processing functions

Implement exactly one: `processOne`, `processBulk`, or — for full control —
override `work()` directly (see [Advanced: custom `work()` function](#advanced-custom-work-function)).

### `processOne` — per-sample (preferred for 1:1 transforms)

```cpp
// 1:1 transform
template<gr::meta::t_or_simd<T> V>
[[nodiscard]] constexpr V processOne(const V& a) const noexcept {
    return a * static_cast<T>(gain);
}

// source (no input args)
[[nodiscard]] constexpr T processOne() noexcept {
    return _nextSample++;
}

// sink (void return)
constexpr void processOne(const T& input) noexcept {
    _buffer.push_back(input);
}
```

### `processBulk` — span-based (resampling, variable-rate, tag access)

```cpp
[[nodiscard]] constexpr gr::work::Status processBulk(
        std::span<const T> input, std::span<T> output) noexcept {
    std::ranges::copy(input, output.begin());
    return gr::work::Status::OK;
}

// with InputSpanLike / OutputSpanLike for tag access and manual publish/consume
gr::work::Status processBulk(gr::InputSpanLike auto& inSpan,
                             gr::OutputSpanLike auto& outSpan) {
    const auto nSamples = std::min(inSpan.size(), outSpan.size());
    std::ranges::copy_n(inSpan.begin(), nSamples, outSpan.begin());
    outSpan.publish(nSamples); // optional, if ommitted then all samples are consumed/published
    return gr::work::Status::OK;
}

// source (output only)
gr::work::Status processBulk(gr::OutputSpanLike auto& outSpan) {
    std::ranges::fill(outSpan, T{});
    outSpan.publish(outSpan.size());
    return gr::work::Status::OK;
}

// multi-input (dynamic ports)
template<gr::InputSpanLike TInSpan>
gr::work::Status processBulk(std::span<TInSpan>& ins, gr::OutputSpanLike auto& out) {
    // ins[0], ins[1], ...
    return gr::work::Status::OK;
}

// device: the same name, taking a `gr::device::DeviceContext&` first. Runs on the host thread
// with the device queue in hand and owns its own consume/publish.
gr::work::Status processBulk(gr::device::DeviceContext& ctx,
                             gr::InputSpanLike auto& inSpan, gr::OutputSpanLike auto& outSpan) {
    gr::device::parallelFor(ctx, outSpan.size(), [/* captured pointers */] GR_DEVICE_LAMBDA(std::size_t i) { /*...*/ });
    return gr::work::Status::OK;
}
```

The device overload is still `processBulk`, so "implement exactly one" holds: there is no second spelling to
learn, and overload resolution picks it by the leading `DeviceContext&`. A block only needs it for work the
framework cannot place by itself — a `const processOne` or a `const processBulk` is dispatched to a device
unchanged. See [GPU blocks](USER_API_GPU_Blocks.md) for when each is required and what a device body may do.

### SIMD-aware `processOne`

When `processOne` is `const` and `noexcept`, the framework automatically vectorises it
using `vir::simd` / `std::simd`. The concept `gr::meta::t_or_simd<T>` accepts both
scalar `T` and SIMD vector types — no special code is needed:

```cpp
template<gr::meta::t_or_simd<T> V>
[[nodiscard]] constexpr V processOne(const V& a) const noexcept {
    if constexpr (gr::meta::any_simd<V>) {
        // optional: SIMD-specific path (rarely needed)
    } else {
        // scalar path
    }
    return a * static_cast<T>(gain);  // works for both scalar and SIMD
}
```

The framework determines the optimal SIMD width at compile time, packs input samples
into SIMD registers, calls `processOne` with the widened type, and scatters results
back to the output buffer — all transparently. A non-`const` or non-`noexcept`
`processOne` falls back to scalar-only evaluation.

### SIMD-aware source blocks

Processing blocks receive SIMD-widened inputs from the framework, so SIMD support
comes naturally via `t_or_simd<T>`. Source blocks have no inputs — they produce samples
from internal state. To enable SIMD output, provide a second `processOne` overload that
takes a compile-time width parameter:

```cpp
template<typename T>
struct MySource : gr::Block<MySource<T>> {
    gr::PortOut<T> out;
    GR_MAKE_REFLECTABLE(MySource, out);

    // scalar: produce one sample
    [[nodiscard]] constexpr T processOne() const noexcept { return T{}; }

    // SIMD: produce N samples at once (N is a compile-time constant)
    [[nodiscard]] constexpr auto processOne(gr::meta::constexpr_value auto N) const noexcept {
        return gr::meta::simdize<T, N>{};  // zero-filled SIMD vector
    }
};
```

The framework detects the width-accepting overload and calls it with the optimal SIMD
width instead of invoking the scalar `processOne()` in a loop. The width parameter `N`
is a `gr::meta::constexpr_value` — use it directly with `gr::meta::simdize<T, N>` to construct
SIMD return types.

The scalar `processOne()` (no arguments) is always required as the fallback — it is
used for non-SIMD types and for the epilogue when the sample count is not a multiple
of the SIMD width.

A stateful source (non-`const` `processOne`) can also provide the SIMD overload:

```cpp
[[nodiscard]] constexpr T processOne() noexcept {
    return static_cast<T>(count++);  // scalar fallback
}

[[nodiscard]] constexpr auto processOne(gr::meta::constexpr_value auto N) noexcept
requires std::is_arithmetic_v<T>
{
    gr::meta::simdize<T, N> result;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<T>(count++);
    }
    return result;
}
```

### `work::Status`

| Value                            | Meaning                               |
| -------------------------------- | ------------------------------------- |
| `OK` (0)                         | processed successfully                |
| `DONE` (-1)                      | block finished; flowgraph should stop |
| `INSUFFICIENT_INPUT_ITEMS` (-2)  | need more input samples               |
| `INSUFFICIENT_OUTPUT_ITEMS` (-3) | need a larger output buffer           |
| `ERROR` (-100)                   | error occurred                        |

Reference: [`NullSources.hpp`](../blocks/testing/include/gnuradio-4.0/testing/NullSources.hpp) (source), [`CommonBlocks.hpp`](../blocks/basic/include/gnuradio-4.0/basic/CommonBlocks.hpp) (1:1), [`time_domain_filter.hpp`](../blocks/filter/include/gnuradio-4.0/filter/time_domain_filter.hpp) (history)

## Resampling & decimation/interpolation

Resampling is a **first-class citizen** in GR4. Declare the ratio as a `Block` template
argument and the framework handles chunked scheduling, buffer sizing, and automatic
`sample_rate` tag adjustment.

### Declaring resampling

```cpp
// default: 1:1 fixed during compile-time (isConst = true)

// decimation 8:1 — for every 8 input samples, produce 1 output
template<typename T>
struct Decimator : gr::Block<Decimator<T>, gr::Resampling<8U, 1U, true>> { ... };

// interpolation 1:2 — for every 1 input sample, produce 2 outputs
template<typename T>
struct Upsampler : gr::Block<Upsampler<T>, gr::Resampling<1U, 2U, true>> { ... };

// runtime-configurable ratio (isConst = false)
template<typename T>
struct FlexResampler : gr::Block<FlexResampler<T>, gr::Resampling<10U, 1U>> { ... };
```

| Parameter                                | Default           | Purpose                                       |
| ---------------------------------------- | ----------------- | --------------------------------------------- |
| `Resampling<inChunk, outChunk, isConst>` | `<1U, 1U, false>` | decimation / interpolation ratio              |
| `Stride<N, isConst>`                     | `<0, false>`      | sample spacing between calls (0 = no overlap) |

### How it works

For `Resampling<N, M>`:

- the scheduler provides exactly `k * N` input samples and `k * M` output samples to `processBulk`
- settings `input_chunk_size` and `output_chunk_size` are auto-created on the block
- when `isConst = false` (default), these settings can be changed at runtime
- **automatic `sample_rate` tag adjustment**: when the framework forwards a `sample_rate`
  tag through a resampling block, it multiplies by `output_chunk_size / hop`, where the hop is
  `stride` when a non-zero one is declared and `input_chunk_size` otherwise

  The hop, not the input chunk, is what sets the output rate. A sliding window reads
  `input_chunk_size` samples but only advances by `stride`, so scaling by the chunk pair would
  rescale the axis of a block that does not resample at all -- a 16-tap FIR reading a 16-sample
  window and advancing by one is 1:1, not 1:16. `stride == 0` means back-to-back chunks, where the
  hop is the input chunk and a genuine decimator gets the ratio it expects.

### Stride (overlapping windows)

`Stride<N>` advances the input pointer by `N` samples between `processBulk` calls
instead of consuming the full input span. This enables overlapping-window processing
(e.g. FFT with 50 % overlap):

When the windows overlap (`0 < N < input_chunk_size`), the body is called once per window and sees
exactly that window -- on the host and on a device alike. Write it for one window; the framework
still reserves, consumes and publishes the whole batch in one go, so batching costs nothing extra.
A body that wants the whole batch instead takes `InputSpanLike`/`OutputSpanLike` arguments, which
means it owns its own `consume()`/`publish()` accounting, and can ask `gr::windowGeometry(...)` how
many windows the span holds.

```cpp
template<typename T>
struct WindowedFFT : gr::Block<WindowedFFT<T>, gr::Stride<512U>> { ... };
```

Reference: [`ConverterBlocks.hpp`](../blocks/basic/include/gnuradio-4.0/basic/ConverterBlocks.hpp) (`Resampling<1,2>` and `<2,1>`), [`time_domain_filter.hpp`](../blocks/filter/include/gnuradio-4.0/filter/time_domain_filter.hpp) (filter with history)

## Lifecycle methods

### State machine

The full state diagram including transition functions
(see also [`LifeCycle.hpp`](../core/include/gnuradio-4.0/LifeCycle.hpp)):

```
                Block<T>()              can be reached from
                   │                   anywhere and anytime.
              ┌─────┴────┐                   ┌────┴────┐
 ┌────────────┤   IDLE   │                   │  ERROR  │
 │            └────┬─────┘                   └────┬────┘
 │                 │ init()                       │ reset()
 │                 v                              │
 │         ┌───────┴───────┐                      │
 ├<────────┤  INITIALISED  ├<─────────────────────┤
 │         └───────┬───────┘                      │
 │                 │ start()                      │
 │                 v                              │
 │   stop() ┌──────┴──────┐                      │  ╓
 │ ┌────────┤   RUNNING   ├<──────────┐          │  ║
 │ │        └─────┬───────┘           │          │  ║  isActive(state) → true
 │ │              │ pause()           │          │  ║
 │ │              v                   │ resume() │  ║
 │ │    ┌─────────┴─────────┐   ┌─────┴─────┐   │  ║
 │ │    │  REQUESTED_PAUSE  ├──>┤  PAUSED   │   │  ║
 │ │    └──────────┬────────┘   └─────┬─────┘   │  ╙
 │ │               │ stop()           │ stop()  │
 │ │               v                  │         │  ╓
 │ │     ┌─────────┴────────┐         │         │  ║
 │ └────>┤  REQUESTED_STOP  ├<────────┘         │  ║
 │       └────────┬─────────┘                   │  ║  isShuttingDown(state) → true
 │                │                             │  ║
 │                v                             │  ║
 │          ┌─────┴─────┐ reset()               │  ║
 └─────────>│  STOPPED  ├──────────────────────>┘  ║
            └─────┬─────┘                          ╙
                  │
                  v
              ~Block<T>()
```

### Optional lifecycle overrides

All lifecycle methods are **optional** — implement only what your block needs:

```cpp
void start()  { /* acquire resources */ }
void stop()   { /* release resources */ }
void reset()  { /* clear internal state, return to INITIALISED */ }
void pause()  { /* suspend activity */ }
void resume() { /* resume after pause */ }
```

### Runtime control

```cpp
this->requestStop();                          // signal end from within processOne/processBulk
gr::lifecycle::isActive(this->state());       // true for RUNNING, REQUESTED_PAUSE, PAUSED
gr::lifecycle::isShuttingDown(this->state()); // true for REQUESTED_STOP, STOPPED
```

Reference: [`Soapy.hpp`](../blocks/soapy/include/gnuradio-4.0/soapy/Soapy.hpp) (start/stop with hardware), [`NullSources.hpp`](../blocks/testing/include/gnuradio-4.0/testing/NullSources.hpp) (`requestStop`)

## Settings change callback

Called automatically when settings are updated, **before** the next processing call.

### 2-argument variant

```cpp
void settingsChanged(const gr::property_map& oldSettings,
                     const gr::property_map& newSettings) {
    if (newSettings.contains("sample_rate") || newSettings.contains("frequency")) {
        _coeff = computeCoefficient(sample_rate, frequency);
    }
}
```

### 3-argument variant (modify downstream tags)

```cpp
void settingsChanged(const gr::property_map& oldSettings,
                     const gr::property_map& newSettings,
                     gr::property_map& forwardSettings) {
    if (newSettings.contains("sample_rate")) {
        forwardSettings["sample_rate"] = sample_rate.value;
    }
}
```

### Common patterns

**Paired port lists, sized together:**

```cpp
return gr::resizePairedPorts(inputs, "inputs", outputs, "outputs", newSettings);
```

**XOR constraint (mutually exclusive settings):**

```cpp
if (newSettings.contains("frequency_shift") && !newSettings.contains("phase_increment")) {
    phase_increment = 2.f * std::numbers::pi_v<float> * frequency_shift / sample_rate;
} else if (!newSettings.contains("frequency_shift") && newSettings.contains("phase_increment")) {
    frequency_shift = phase_increment / (2.f * std::numbers::pi_v<float>) * sample_rate;
}
```

Reference: [`Rotator.hpp`](../blocks/math/include/gnuradio-4.0/math/Rotator.hpp) (XOR), [`SyncBlock.hpp`](../blocks/basic/include/gnuradio-4.0/basic/SyncBlock.hpp) (paired port lists)

## Tags & streaming metadata

A tag is a `{index, property_map}` pair attached to a specific sample position.

### Tag access in `processOne`

```cpp
[[nodiscard]] constexpr T processOne(const T& input) noexcept {
    if (this->inputTagsPresent()) {
        const gr::Tag& tag = this->mergedInputTag();
        // read tag.map entries
    }
    this->publishTag({{"trigger_name", "my_event"}}, 0UZ);  // publish at current sample
    return input;
}
```

### Tag access in `processBulk`

```cpp
gr::work::Status processBulk(gr::InputSpanLike auto& inSpan,
                             gr::OutputSpanLike auto& outSpan) {
    // iterate over tags within current chunk
    for (const auto& [normalisedIndex, tagMap] : inSpan.tags()) {
        outSpan.publishTag(tagMap.get(), static_cast<std::size_t>(normalisedIndex));
    }

    // or access raw tags directly
    for (const auto& tag : inSpan.rawTags) { /* tag.index, tag.map */ }

    std::ranges::copy(inSpan, outSpan.begin());
    outSpan.publish(inSpan.size());
    return gr::work::Status::OK;
}
```

### Tag forwarding policy

By default, tags from all input ports are merged and forwarded to all output ports automatically.
To handle tags manually, disable default forwarding:

```cpp
template<typename T>
struct MyBlock : gr::Block<MyBlock<T>, gr::NoTagPropagation> { ... };
```

### End-of-stream

```cpp
this->publishEoS();  // convenience: publishes {gr::tag::kEndOfStream, true}
```

`publishEoS()` ends the stream for the blocks downstream only; the calling block keeps running.
To end the graph from `processOne` or `processBulk`, call `requestStop()`: the block publishes end-of-stream itself and, through `disconnect_on_done`, stops its upstream as well ([flowgraph termination](USER_API_advanced_work.md#flowgraph-termination)).

### End-of-stream epilogue — `processEpilogue()`

When `end_of_stream` arrives and the remaining input samples cannot form a complete chunk
(fewer than `input_chunk_size`), the default behaviour is to **drop the trailing samples** and
stop. For blocks that accumulate internal state (FFT windows, protocol framers, file writers),
provide `processEpilogue()` with the same signature as `processBulk()`:

```cpp
struct MyAccumulator : gr::Block<MyAccumulator, gr::Resampling<1024, 1024, true>> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;
    GR_MAKE_REFLECTABLE(MyAccumulator, in, out);

    gr::work::Status processBulk(InputSpanLike auto& input, OutputSpanLike auto& output) noexcept {
        // normal processing — input.size() == 1024
    }

    gr::work::Status processEpilogue(InputSpanLike auto& input, OutputSpanLike auto& output) noexcept {
        // trailing samples — input.size() < 1024
        const auto n = input.size();
        std::copy_n(input.begin(), n, output.begin());
        std::ranges::fill(output.subspan(n), 0.f); // zero-pad remainder
        output.publish(output.size());              // explicit publish required
        return gr::work::Status::OK;
    }
};
```

- **Opt-in**: detected via `if constexpr` — zero cost for blocks without it.
- **When**: on the host thread, on the end-of-stream path (an EOS tag, a shutdown, or an asynchronous EOS), once, immediately before
  the block moves to `REQUESTED_STOP`, publishes EOS and stops — a block defining it MUST NOT expect a further invocation.
  It is skipped when no input is synchronously available.
- **Input**: all input still synchronously available at EOS.
- **Output span size**: that input at the block's declared chunk ratio, at least `output_chunk_size`.
- **Accounting is opt-in but asymmetric**: an unrequested `publish` yields zero samples (call `output.publish(n)` explicitly), while an
  unrequested `consume` takes the whole input — a block that only wants to publish MUST still call `input.consume(n)` for the amount it used.
- **Without `processEpilogue()`**: trailing samples are silently dropped (existing behaviour).

### Standard tag keys

| Key                             | Type          | Description                        |
| ------------------------------- | ------------- | ---------------------------------- |
| `"sample_rate"`                 | `float`       | signal sample rate [Hz]            |
| `"signal_name"`                 | `std::string` | signal name                        |
| `"signal_quantity"`             | `std::string` | physical quantity (e.g. "voltage") |
| `"signal_unit"`                 | `std::string` | SI unit (e.g. "[V]")               |
| `"signal_min"` / `"signal_max"` | `float`       | expected value range               |
| `"trigger_name"`                | `std::string` | trigger identifier                 |
| `"trigger_time"`                | `uint64_t`    | UTC timestamp [ns]                 |
| `"trigger_offset"`              | `float`       | sample delay w.r.t. trigger [s]    |
| `"context"`                     | `std::string` | multiplexing context key           |
| `"end_of_stream"`               | `bool`        | end-of-stream marker               |
| `"reset_default"`               | `bool`        | reset block to stored defaults     |
| `"store_default"`               | `bool`        | store current settings as defaults |

Reference: [`TagMonitors.hpp`](../blocks/testing/include/gnuradio-4.0/testing/TagMonitors.hpp) (TagSource, TagMonitor), [`ClockSource.hpp`](../blocks/testing/include/gnuradio-4.0/testing/ClockSource.hpp)

## Graph & connections

```cpp
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

gr::Graph graph;

// emplace blocks with optional initial settings
auto& src  = graph.emplaceBlock<example::Source<float>>({{"n_samples_max", gr::Size_t(1024)}});
auto& gain = graph.emplaceBlock<example::Gain<float>>({{"gain", 2.0f}});
auto& sink = graph.emplaceBlock<example::Sink<float>>();

// connect by port name
graph.connect<"out">(src).to<"in">(gain);
graph.connect<"out">(gain).to<"in">(sink);

// run
gr::scheduler::Simple sched;
sched.exchange(std::move(graph));
sched.runAndWait();
```

## Block registration

`GR_REGISTER_BLOCK` is a marker macro parsed at build time by `parse_registrations`.
It **must** appear inside the namespace, immediately **before** the block's `template`
declaration. It does not generate code itself — the build tool scans for it and
generates the required template instantiations and registry entries.

Schedulers and sub-graph types are registered with `GR_REGISTER_SCHEDULER` and `GR_REGISTER_SUBGRAPH`,
which take the same arguments as `GR_REGISTER_BLOCK`.
A type under the wrong marker does not compile; the error names the right one.
Example: [`CoreRegistrations.hpp`](../blocks/core/include/gnuradio-4.0/core/CoreRegistrations.hpp).
Modules, registries and plugin files are described in [`USER_API_Block_Modules.md`](USER_API_Block_Modules.md).

### Syntax

```
GR_REGISTER_BLOCK(BlockType)
GR_REGISTER_BLOCK(BlockType, [T], [type1, type2, ...])
GR_REGISTER_BLOCK(BlockType, ([T], [U]), [types for T], [types for U])
GR_REGISTER_BLOCK(BlockType, ([T], 3UZ), [types for T])
GR_REGISTER_BLOCK("custom::name", BlockType, ([T], policy<[T]>), [types for T])
```

### Variants

```cpp
// non-template block
GR_REGISTER_BLOCK(my::BlockNoTemplates)

// single type parameter — [T] is expanded over [float, double]
GR_REGISTER_BLOCK(my::Gain, [T], [float, double])

// multiple type parameters — each [T], [U] has its own type list
GR_REGISTER_BLOCK(my::Converter, ([T], [U]), [float, double], [int, long])

// extra non-type template arguments (here: 2UZ)
GR_REGISTER_BLOCK("gr::blocks::sdr::SoapyDualSink", gr::blocks::sdr::SoapySink,
                   ([T], 2UZ), [uint8_t, int16_t, std::complex<float>])

// custom name + policy template argument — [T] inside policy is also expanded
GR_REGISTER_BLOCK("gr::blocks::math::AddConst", gr::blocks::math::ConstOp,
                   ([T], std::plus<[T]>), [float, double, std::complex<float>])
```

| Syntax element          | Meaning                                                      |
| ----------------------- | ------------------------------------------------------------ |
| `[T]`, `[U]`            | type parameters to expand                                    |
| `2UZ`, `std::plus<[T]>` | fixed non-type/type template arguments                       |
| `[float, double]`       | type list for expansion of corresponding `[T]`               |
| `"custom::name"`        | optional custom registered name (default: deduced from type) |

Reference: [`CommonBlocks.hpp`](../blocks/basic/include/gnuradio-4.0/basic/CommonBlocks.hpp), [`Math.hpp`](../blocks/math/include/gnuradio-4.0/math/Math.hpp), [`SoapySink.hpp`](../blocks/sdr/include/gnuradio-4.0/sdr/SoapySink.hpp), [`Soapy.hpp`](../blocks/soapy/include/gnuradio-4.0/soapy/Soapy.hpp)

## Default icon and shape

A block may declare how a graph editor draws it by default: a glyph, and an outline that is either a common shape or the block's own SVG.
A flow graph is then read like a circuit or control diagram: a reader who knows the domain but not GR4 recognises a Σ junction, a gain triangle or a multiplexer trapezoid without opening the block.

![the ten common outlines, each with a glyph of a block that uses it](images/block_icon_shapes.svg)

```cpp
#include <gnuradio-4.0/BlockGlyphs.hpp>

using Icon = gr::BlockIcon<gr::glyph::kSum, gr::BlockShape::circle>; // a glyph in a common outline
using Icon = gr::BlockIcon<gr::glyph::kFourier>;                     // a glyph; the outline stays a rectangle
using Icon = gr::BlockIcon<"", gr::BlockShape::merging>;              // an outline only
using Icon = gr::BlockIcon<kMyGlyph, kMyOutline>;                     // both as the block's own SVG
```

Both parameters are optional: the glyph defaults to empty and the outline to `rectangle`; a block without `Icon` has neither.
A glyph or outline SVG is one `<svg>` element of an allowlist, checked at compile time by `gr::isInertSvg` ([`annotated.hpp`](../core/include/gnuradio-4.0/annotated.hpp)), at most 4 KiB:
the elements `svg`, `g`, `path`, `circle`, `ellipse`, `rect`, `line`, `polyline` and `polygon`, presentation attributes with numbers, coordinates or keywords, and the colours of the next section; each element is closed by its own name, nested at most 16 deep.
There is no text (GR4 ships no fonts, so letters are drawn), no `style`, script, link or reference to another resource.

| `gr::BlockShape` | meant for                                                                                                                          |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `rectangle`      | the default: glyph and name in a header row, the main settings beneath                                                             |
| `circle`         | arithmetic junctions, clocks and time references only                                                                              |
| `triangle`       | gain, amplifier; the apex on the output side                                                                                       |
| `merging`        | routing only: a trapezoid wide at the inputs, `Mux`                                                                                |
| `splitting`      | routing only: a trapezoid wide at the outputs, `Demux`                                                                             |
| `pill`           | a null source or sink                                                                                                              |
| `cylinder`       | storage                                                                                                                            |
| `diamond`        | logic only: a condition (if-else), a tag, event or trigger filter; never a signal filter                                           |
| `source`         | a generator, or an input from a device or file: laid out like `rectangle`, outputs on a point at the right, a bar closing the left |
| `sink`           | a recorder, or an output to a device or file: laid out like `rectangle`, inputs in a notch at the left, a bar closing the right    |

Any other block, a converter included, stays a `rectangle`.
`rectangle`, `source` and `sink` show the glyph, the block's name and its main settings; the other shapes show only the glyph, which says what the block does.
By default the ports of a side sit at (i+½)/N of its length.
A circle and a diamond place the first input at the left, the first output at the right and further ports at the bottom, then at the top, as a mixer's oscillator enters from below.
A circle places more ports between these; a diamond has ports only at its four corners.

The declaration is held by the registry entry of the block's type and written with the same keys, `glyph` and either `shape` or `outline` (an empty glyph and a `rectangle` write none), in two places:
the family of a plugin's metadata, and the `icon` map of a block's serialised data, which the scheduler's block messages carry to a remote UI.
A saved graph leaves `icon` out: the registry that loads the graph supplies it again.
GR4 ships no drawing code; the application draws the common shapes and renders the SVGs.
The icon still belongs to the block, as its `Description` and port names do: the block's author knows what it computes, and the declaration travels with the block to every application, including blocks of a plugin the application was not built with.
An application therefore needs no table of its own per block type, and all of them draw the same notation.
The check at compile time lets an application render the SVG of a plugin it built against these headers without running anything from it.
The declaration of a family is that of its first registered instance, so a trait may choose it from a template argument (`ReduceOp` in [`Math.hpp`](../blocks/math/include/gnuradio-4.0/math/Math.hpp)):

```cpp
template<typename TOp>
struct ReduceIcon {
    using type = gr::BlockIcon<>;
};
template<typename T>
struct ReduceIcon<std::plus<T>> {
    using type = gr::BlockIcon<gr::glyph::kSum, gr::BlockShape::circle>;
};

template<typename T, typename op>
struct ReduceOp : Block<ReduceOp<T, op>> {
    using Icon = typename ReduceIcon<op>::type;
    // ...
};
```

### Drawing a glyph or an outline

Each glyph of [`BlockGlyphs.hpp`](../core/include/gnuradio-4.0/BlockGlyphs.hpp) is one complete SVG, so an editor such as Inkscape opens it as it is.
It is drawn in the square `viewBox="6 6 36 36"` of the 48 × 48 frame of the common outlines, ink inside that box, with 2.4-unit round strokes and fills.
The application maps that square onto the outline's symbol box, scaled.
Ink and fills use up to three tones: `currentColor`, and the placeholders `#1a73e8` and `#d9480f`, which the application replaces with its theme's two accent colours, so one glyph serves light and dark themes.
A glyph also reads in one colour.
A block's own outline SVG places its glyph and ports with a hidden layout layer:

```xml
<g id="gr-layout" visibility="hidden">
  <rect id="gr-symbol" x="16" y="15" width="18" height="18"/>
  <path id="gr-left"   d="M13 10 V38"/>
  <path id="gr-right"  d="M36 18 V30"/>
  <path id="gr-top"    d="M16 7 L33 12"/>
  <path id="gr-bottom" d="M16 41 L33 36"/>
</g>
```

![an own outline with its layout layer: the symbol box and the four sides, with three inputs on the left, one on the top and one output on the right](images/block_icon_layout.svg)

`gr-symbol` is the box of the glyph.
N ports on a side sit at the fractions (i+½)/N, i = 0…N-1, of the arc length of that side's path (`gr-left`, `gr-right`, `gr-top`, `gr-bottom`).
Without this layer the application places inputs on the left and outputs on the right.
The compile-time check covers only blocks built against these headers; the serialised data of a block leaves out an icon that fails the check, as a hand-built registry entry may carry one.
An application that renders the SVGs of a plugin file it did not build sanitises them first.

### Adding a glyph

The glyphs form one shared vocabulary in [`BlockGlyphs.hpp`](../core/include/gnuradio-4.0/BlockGlyphs.hpp), used by the blocks of every module, so that one concept has one glyph across the project.
To keep it generic:

- reuse first: a glyph names an operation (Σ, ∫, a filter response), not a block, so a new block usually takes an existing glyph and states its role through the outline;
- a new glyph follows a published form where one exists (IEC 60617 symbols, ISO 80000-2 mathematical signs), else the textbook form of the domain;
- it draws what the block does, not the data types of its ports (the application shows those), and no product logo unless the block runs that product's code (Python);
- it uses `currentColor` and at most the two accent placeholders, never another literal colour;
- it must still read when an editor zooms out and draws it a few text heights wide: details that merge at that size are left out.

The new constant goes next to the others, with the source of its form:

```cpp
inline constexpr gr::meta::fixed_string kIntegral = R"svg(<svg xmlns="http://www.w3.org/2000/svg" viewBox="6 6 36 36" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M33.38 9.5c-5.12 -2.56 -9.38 0 -9.38 5.97v17.06c0 5.97 -4.27 8.53 -9.38 5.97" stroke="currentColor"/></svg>)svg"; // ∫ integral (ISO 80000-2)
```

To edit a glyph in Inkscape, save the literal as an `.svg` file, open it, keep the document size and viewBox, and save as _Plain SVG_ with the preference _Store transformation: Optimised_ (a moved path keeps no `transform`).
Before pasting it back, remove what the allowlist refuses: the XML declaration, comments, `<metadata>`, `<defs>`, `sodipodi:` and `inkscape:` elements and attributes, `xmlns:` declarations other than SVG's, `version` and `id` attributes, and turn each `style="…"` into the attributes it lists.
A refused SVG fails the build with the `BlockIcon` assertion.
A glyph that no block declares is checked only by the list of every glyph in [`qa_ModuleMetadata.cpp`](../core/test/qa_ModuleMetadata.cpp), so a new glyph also goes into that list.

A glyph that only one out-of-tree plugin needs stays in that plugin's own header: `BlockIcon` takes any SVG that passes the check.

## Dos and don'ts

| Do                                                   | Don't                                                                                                  |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| use `struct` (default)                               | use `class` without a genuine invariant                                                                |
| `snake_case` for reflected settings                  | `camelCase` for settings                                                                               |
| `lowerCamelCase` for methods                         | `snake_case` for methods                                                                               |
| `Annotated<T, "name", ...>` for user-facing settings | bare fields for user-facing settings (no UI metadata)                                                  |
| `[[nodiscard]]`, `constexpr`, `noexcept`             | omit attributes on processing functions                                                                |
| `std::expected` / `std::optional` for errors         | throw exceptions in library code                                                                       |
| `vir::simd` / `std::simd` for SIMD                   | raw compiler intrinsics                                                                                |
| `gr::pmt::Value` for type-erased values              | `std::variant` for wire-format data                                                                    |
| default field initialisers + `settingsChanged()`     | custom constructors/destructors (break CRTP init, settings pipeline, `emplaceBlock` property_map init) |
| `std::ranges` / `std::algorithms` for transforms     | manual `for` loops when an algorithm exists                                                            |
| lean on the framework — focus on your algorithm      | re-implement scheduling, buffering, or tag forwarding                                                  |
| verify APIs against actual headers                   | assume/hallucinate API methods                                                                         |

## Advanced: custom `work()` function

For blocks that need full control over buffer acquisition, tag handling, and
publish/consume semantics, override `work()` directly. This bypasses the framework's
`processOne`/`processBulk` dispatch entirely — you are responsible for everything.

### Signature

```cpp
gr::work::Result work(std::size_t requestedWork = std::numeric_limits<std::size_t>::max()) noexcept {
    // ... custom implementation ...
    return { requestedWork, performedWork, gr::work::Status::OK };
}
```

### `work::Result`

```cpp
struct work::Result {
    std::size_t requested_work = std::numeric_limits<std::size_t>::max();
    std::size_t performed_work = 0;
    Status      status         = Status::OK;
};
```

### Direct port buffer access

Ports expose low-level reader/writer handles for direct buffer and tag manipulation:

```cpp
// input port — reading samples and tags
auto& reader    = in.streamReader();     // CircularBuffer reader
auto& tagReader = in.tagReader();        // tag ring-buffer reader

// output port — writing samples and tags
auto& writer    = out.streamWriter();    // CircularBuffer writer
auto& tagWriter = out.tagWriter();       // tag ring-buffer writer
```

_N.B. the reader/writer handler should be initialised and kept before the first call to `work()`.
The single producer buffer are not thread-safe and you should need to access only one at a time._

### Example: custom `work()` with manual tag handling

```cpp
gr::work::Result work(std::size_t requestedWork) noexcept {
    auto& reader = in.streamReader();
    auto& writer = out.streamWriter();

    const auto nAvailable = std::min(reader.available(), requestedWork);
    if (nAvailable == 0UZ) {
        return { requestedWork, 0UZ, gr::work::Status::INSUFFICIENT_INPUT_ITEMS };
    }

    // acquire input and output spans
    const auto inData  = reader.get(nAvailable);
    auto       outData = writer.tryReserve(nAvailable);
    if (outData.size() < nAvailable) {
        return { requestedWork, 0UZ, gr::work::Status::INSUFFICIENT_OUTPUT_ITEMS };
    }

    // process samples
    std::ranges::transform(inData, outData.begin(), [this](const auto& s) {
        return s * static_cast<T>(gain);
    });

    // manual tag forwarding
    const auto tags = in.tagReader().get();
    for (const auto& tag : tags) {
        if (tag.index >= reader.position() && tag.index < reader.position() + nAvailable) {
            out.publishTag(tag.map, tag.index - reader.position());
        }
    }
    in.tagReader().consume(tags.size());

    // publish output and consume input
    outData.publish(nAvailable);
    std::ignore = inData.consume(nAvailable);

    return { requestedWork, nAvailable, gr::work::Status::OK };
}
```

> **Prefer `processOne` or `processBulk`** unless you have a genuine need for
> manual buffer control. The framework's default `work()` implementation handles
> settings application, tag merging, SIMD vectorisation, resampling alignment, and
> lifecycle state checks — all of which you must replicate or forgo when overriding.

Reference: [`Block.hpp`](../core/include/gnuradio-4.0/Block.hpp) (`work()` implementation), [`Port.hpp`](../core/include/gnuradio-4.0/Port.hpp) (`streamReader`/`streamWriter`/`tagReader`/`tagWriter`)

## See also

- [`USER_API_Tensor_Value.md`](USER_API_Tensor_Value.md) — `pmt::Value` and `Tensor<T>`
- [`USER_API_handling_blocking_blocks.md`](USER_API_handling_blocking_blocks.md) — `BlockingSync<T>` pattern
- [`USER_API_Drawable_UI.md`](USER_API_Drawable_UI.md) — `Drawable<>` UI blocks
- [`USER_API_Block_Modules.md`](USER_API_Block_Modules.md) — block modules, registries and plugin files
- [`Block.hpp`](../core/include/gnuradio-4.0/Block.hpp) — `Block<Derived>` base class
- [`Port.hpp`](../core/include/gnuradio-4.0/Port.hpp) — port types and concepts
- [`annotated.hpp`](../core/include/gnuradio-4.0/annotated.hpp) — `Annotated<T>`, `Limits`, `Doc`, `Unit`, `Visible`
- [`Tag.hpp`](../core/include/gnuradio-4.0/Tag.hpp) — `Tag` struct and standard keys
- [`LifeCycle.hpp`](../core/include/gnuradio-4.0/LifeCycle.hpp) — state machine (canonical diagram)
- [`CommonBlocks.hpp`](../blocks/basic/include/gnuradio-4.0/basic/CommonBlocks.hpp) — simple reference blocks
- [`Selector.hpp`](../blocks/basic/include/gnuradio-4.0/basic/Selector.hpp) — dynamic ports, tag routing
- [`TagMonitors.hpp`](../blocks/testing/include/gnuradio-4.0/testing/TagMonitors.hpp) — tag handling patterns
- [`NullSources.hpp`](../blocks/testing/include/gnuradio-4.0/testing/NullSources.hpp) — source/sink patterns
- [`ConverterBlocks.hpp`](../blocks/basic/include/gnuradio-4.0/basic/ConverterBlocks.hpp) — resampling examples
