# GR4 block modules — User-API Reference

A module is a named, versioned set of blocks, schedulers and sub-graphs.
A flow graph builds its blocks either from C++ types that the compiler sees, or by registered name through a registry that modules fill.
This guide covers both, where modules come from, flow-graph files that require modules, and how to write an out-of-tree module.

## TL;DR

Types from headers: no registry, no module; this is also the `EMBEDDED` path.

```cpp
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/basic/DataSink.hpp>
#include <gnuradio-4.0/basic/SignalGenerator.hpp>

gr::Graph graph;
auto&     source = graph.emplaceBlock<gr::basic::SignalGenerator<float>>({{"amplitude", 2.f}});
auto&     sink   = graph.emplaceBlock<gr::basic::DataSink<float>>();
if (auto connected = graph.connect<"out", "in">(source, sink); !connected) { /* connected.error() */ }

gr::scheduler::Simple<> scheduler;
if (auto exchanged = scheduler.exchange(std::move(graph)); !exchanged) { /* exchanged.error() */ }
std::ignore = scheduler.runAndWait();
```

By name: the block types are text, resolved by the registry at run time.

```cpp
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

gr::Graph graph;
auto      source = graph.emplaceBlock("gr::basic::SignalGenerator<float32>", {{"amplitude", 2.f}});
auto      sink   = graph.emplaceBlock("gr::basic::DataSink<float32>", {});
if (!source || !sink) { /* the error names the type */ }
if (auto connected = graph.connect(*source, "out", *sink, "in"); !connected) { /* connected.error() */ }

gr::scheduler::Simple<> scheduler;
std::ignore = scheduler.exchange(std::move(graph));
std::ignore = scheduler.runAndWait();
```

## What a module is

One `gr_add_block_library(...)` call in CMake defines one module.
It has a name (`gr-basic`), a version, an SPDX licence identifier, a description, and the blocks, schedulers and sub-graphs that the `GR_REGISTER_*` markers of its headers list.
The registry attaches modules and creates blocks from them by registered name.
It is always present; `gr::globalBlockRegistry()` is the process-wide instance.

| module kind           | how it is built                            | how it reaches the registry                                           |
| --------------------- | ------------------------------------------ | --------------------------------------------------------------------- |
| built-in              | linked into the host                       | `gr::module::attachBuiltinModules(registry)`                          |
| linked shared library | `MAKE_SHARED_LIBRARY`, linked by the host  | attaches itself to `gr::globalBlockRegistry()` when the library loads |
| plugin file           | `MAKE_PLUGIN`, opened at run time          | `gr::module::attachFile` or `attachDirectories`                       |
| YAML sub-graph bundle | an `index.yaml` with sub-graph definitions | `gr::module::attachYamlBundle`                                        |

### Built-in modules

`GR4_BUILTIN_MODULES` (CMake cache variable, `blocks/CMakeLists.txt`) lists the block directories that `attachBuiltinModules` attaches.
The default is `basic;testing;math;fourier;filter;analog`, plus `core;audio;fileio;http` when the build is not `EMBEDDED`.
`core` is module `gr-core`: it registers the schedulers (`gr::scheduler::Simple`, `BreadthFirst`, `DepthFirst`) and the plain sub-graph `gr::Graph`, so that they can be created by name.
The generated header `<gnuradio-4.0/BuiltinModules.hpp>` declares `attachBuiltinModules`; link `gnuradio4::gnuradio-builtin-modules`.

### Plugin files

With `GR4_DYNAMIC_MODULES=ON` (the default for hosted builds), `MAKE_PLUGIN` builds a plugin file per module (`<Library>Plugin`, installed to `lib/gnuradio-4/plugins`) and hosts attach such files at run time.
Native hosts attach files with `attachFile` and `attachDirectories`; Emscripten hosts use `attachFilesAsync`.
`GR4_DYNAMIC_MODULES=OFF` builds no plugin files and no file loading (`attachFile`, `attachDirectories`, `attachFilesAsync`); YAML sub-graph bundles still attach.

### `EMBEDDED`

An `EMBEDDED` build (`CMAKE_BUILD_TYPE=MinSizeRel`, preset `mcu-minsizerel`) forces `GR4_DYNAMIC_MODULES=OFF`:
no plugin files, no `dlopen`, no `ModuleSources.hpp`, no auto-attachment.
Only the modules listed in `GR4_BUILTIN_MODULES` get a library.
Blocks are created by type from headers; a binary that does so links no registry code.
A hand-picked type enters a private registry with `registry.insert<T, "=name">()`, and a scheduler that answers registry requests needs `scheduler.attachBlockRegistry(registry)` before it starts.

## Creating blocks, schedulers and sub-graphs by name

The registry is the last argument of every call on the graph side and defaults to `gr::globalBlockRegistry()`.

```cpp
auto block = graph.emplaceBlock("gr::basic::SignalGenerator<float32>", {{"amplitude", 2.f}});             // global registry
auto other = graph.emplaceBlock("gr::basic::SignalGenerator<float32>", {{"amplitude", 2.f}}, registry);   // private registry
```

| call                                                                   | purpose                                                                   |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `graph.emplaceBlock(type, settings, registry)`                         | creates a block and adds it to the graph                                  |
| `graph.replaceBlock(uniqueName, type, settings, registry)`             | replaces a block by one of another type                                   |
| `graph.groupBlocks(blocks, schedulerType, registry)`                   | moves blocks into a sub-graph, optionally run by a scheduler of that type |
| `registry.create(type, settings)`, `createScheduler`, `createSubGraph` | creates the object without a graph                                        |

A scheduler or sub-graph is chosen by name in the same way:

```cpp
auto managed   = graph.groupBlocks(blocks, "gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::singleThreaded>"); // sub-graph run by that scheduler
auto unmanaged = graph.groupBlocks(blocks, "");                                                                      // plain gr::Graph: no scheduler, no own thread
```

A registered name is the portable key: flow-graph files, messages and remote clients use it.
A C++ type name is spelled as written where the type is used, so one type can have several (`gr::meta::type_name<gr::scheduler::Simple<>>()` spells `gr::scheduler::Simple<>`, which is not a registered name); code that selects a type by text passes the registered name.

### Loop and case regions

A sub-graph runs in one of three ways, chosen by its scheduler:

![three ways to run one sub-graph: transparently by the parent's scheduler, synchronously from the group's own work() as a → b → c, and threaded by a nested scheduler on its own thread](images/region_runners.svg)

- transparent: a plain `gr::Graph` (`groupBlocks(blocks, "")`), whose members the parent's scheduler runs with its own blocks;
- synchronous: `gr::DeviceGroup`, which runs its members in order from its own `work()`, with no thread of its own and on one compute domain;
- threaded: a nested scheduler (`groupBlocks(blocks, "gr::scheduler::Simple<…>")`) on a thread of its own.

A region is a sub-graph run by `gr::DeviceGroup` whose members include a `gr::basic::Loop` or `gr::basic::Case`, its head.
Values enter on the head's `in` and leave on its `result`; a `Loop` tags each result with `stop_reason` (`limit`, `converged`, `cancelled` or `error`) and `n_passes`.
Each value on a `Loop`'s `cancel` ends one invocation before its next pass, one that arrives between invocations the next one before its first; a body answer tagged `error` ends its invocation at once, its text forwarded under `error`.
An edge into a `Loop`'s `next` closes the body: it carries the loop's state to the next pass, is never primed, and is not a feedback edge in time like a primed loop at the top level.

![a Loop region: Loop sends the value on out through Trial, Evaluate and Update back to next; its test output feeds Converged?, which answers on more; result leaves the region](images/region_loop.svg)

`Loop` decides before each pass: Repeat N has no test, While tests before every pass, Until (`test_first = false`) runs at least once; Repeat(0) and a While false at the start return the initial value without running the body.
An edge into a `Case`'s `next#k` returns branch `k`'s answer, which the head publishes on `result`.

![a Case region: the value and its selector enter Case, which sends it on out#0 or out#1 to branch 0 or branch 1, takes the answer back on next#0 or next#1 and publishes it on result](images/region_case.svg)

`Case` takes no new value until the selected branch answered, so results keep their order; its end of stream reaches every branch, so the group finishes.

![nested regions inside one partition: a Loop region whose body is a Case region with branch 0 and branch 1, followed by Update, which returns on next; a Reduce after the loop](images/region_nesting.svg)

Regions nest: a group runs a member group like any member, and each level keeps its own state and stop reason.
A `DeviceGroup` runs its members synchronously from `work()` on one compute domain, so a region placed on a device keeps its values and loop state there.

```yaml
- id: SUBGRAPH
  parameters:
    name: region
    compute_domain: host
  scheduler:
    id: gr::DeviceGroup
  graph:
    blocks:
      - id: gr::basic::Loop<float32>
        parameters:
          name: loop
          max_iterations: !!uint32 3
      - id: gr::testing::Copy<float32>
        parameters:
          name: body
    connections:
      - [loop, out, body, in]
      - [body, out, loop, next]
    exported_ports:
      - [loop, INPUT, in, in]
      - [loop, OUTPUT, result, result]
```

### A private registry

A private registry isolates a test, a graph whose module version pins conflict with another's, or an `EMBEDDED` host.
It must outlive every scheduler, graph and block that uses it.

```cpp
gr::BlockRegistry registry;
std::ignore = registry.insert<gr::basic::SignalGenerator<float>, "=gr::basic::SignalGenerator<float32>">();

gr::Graph graph;
auto      source = graph.emplaceBlock("gr::basic::SignalGenerator<float32>", {}, registry);
auto      loaded = gr::loadGrc(grc, registry);

gr::scheduler::Simple<> scheduler;
scheduler.attachBlockRegistry(registry); // before the scheduler starts; hosted builds default to the global registry
```

## Where modules come from

Every source function takes the registry as its first argument; attach before the first block is created from the module.
Call the source functions from one thread at a time.

| source                                   | how it is attached                                                                               | header                                                                |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------- |
| linked `…Shared` block library (native)  | automatically at load, into `gr::globalBlockRegistry()`                                          | none                                                                  |
| built-in modules                         | `gr::module::attachBuiltinModules(registry)`                                                     | `<gnuradio-4.0/BuiltinModules.hpp>` (generated)                       |
| plugin files (native)                    | `gr::module::attachFile(registry, path)`, `gr::module::attachDirectories(registry, directories)` | [`ModuleSources.hpp`](../core/include/gnuradio-4.0/ModuleSources.hpp) |
| plugin files (Emscripten side modules)   | `gr::module::attachFilesAsync(registry, pathsOrUris, done)`, one after the other                 | [`ModuleSources.hpp`](../core/include/gnuradio-4.0/ModuleSources.hpp) |
| YAML sub-graph bundle                    | `gr::module::attachYamlBundle(registry, uri)` (reads `<uri>/index.yaml`)                         | [`ModuleSources.hpp`](../core/include/gnuradio-4.0/ModuleSources.hpp) |
| one hand-picked type (tests, `EMBEDDED`) | `registry.insert<T, "=name">()`                                                                  | [`BlockRegistry.hpp`](../core/include/gnuradio-4.0/BlockRegistry.hpp) |

```cpp
#include <gnuradio-4.0/ModuleSources.hpp>

for (const gr::Error& refused : gr::module::attachDirectories(registry, directories)) {
    gr::log::error("plugin refused: {}", refused); // one Error per refused file; the others are attached
}
if (auto attached = gr::module::attachFile(registry, "libMyBlocksPlugin.so"); !attached) {
    gr::log::error("plugin refused: {}", attached.error());
}
```

A plugin file stays mapped for the life of the process once it is opened.
Several registries may attach the same file.

## Plugin directories

A native build with `GR4_DYNAMIC_MODULES=ON` installs its libraries by role:
`<Library>Shared` and `<Library>Static` go to `<libdir>`, where the linker finds them; `<Library>Plugin` files go to `<libdir>/gnuradio-4/plugins`.
`GR_PLUGIN_INSTALL_DIR` (`<gnuradio-4.0/config.hpp>`, generated) is that absolute directory of the installed GR4, for a host to pass as its system directory.
It is fixed at configure time: an install relocated with `--prefix` or `DESTDIR` passes its own directory through the override path of `pluginDirectories`.

`gr::module::pluginDirectories(overridePath, home, systemDirectories)` returns the search order for `attachDirectories` and `attachRequired`:

1. the non-empty `:`-separated entries of `overridePath`;
2. `<home>/.local/lib/gnuradio-4/plugins`, unless `home` is empty;
3. `systemDirectories`.

The function reads nothing but its arguments.
A host reads `GNURADIO4_PLUGIN_PATH` and `HOME` itself; the core reads no environment variable.
Of several versions of one module the highest wins; of equal versions the file of the earlier directory wins, and a file whose module id and version are already attached is skipped with an info log line naming both files, so it is never opened.
A directory scan opens only files whose metadata frame it can read; every other file is skipped with an `Error` that names it.
A plain block library has no frame and is attached by path with `attachFile`.
Not available on Emscripten or `EMBEDDED`.

```cpp
#include <gnuradio-4.0/ModuleSources.hpp>
#include <gnuradio-4.0/config.hpp>

const char* const              overridePath = std::getenv("GNURADIO4_PLUGIN_PATH");
const char* const              home         = std::getenv("HOME");
const std::vector<std::string> system{GR_PLUGIN_INSTALL_DIR};
const std::vector<std::string> directories = gr::module::pluginDirectories(overridePath ? overridePath : "", home ? home : "", system);
for (const gr::Error& refused : gr::module::attachDirectories(registry, directories)) {
    gr::log::warning("plugin refused: {}", refused);
}
```

## Module metadata

A plugin file carries its catalogue in the `.gr4meta` section (ELF) or the data section (WASM side module), so that a host or tool reads names, ports and settings without loading the file.
`gr::module::readModuleMetadata(path)` ([`ModuleSources.hpp`](../core/include/gnuradio-4.0/ModuleSources.hpp)) returns it as one YAML document, or an `Error` that names the file.
It only reads the file: every offset is checked against the file size, and `attachDirectories` and `attachRequired` use it to skip files that are not modules.

The section holds frames, each a magic, the little-endian payload size and the payload ([`ModuleMetadata.hpp`](../core/include/gnuradio-4.0/ModuleMetadata.hpp)):

- one header frame per plugin file: module name, version, build information, licence, description, `abi`, and the lists `schedulers:`, `subgraphs:` and `blocks:` (the last one empty);
- one fragment frame per instantiation unit, with the `blocks:` items of the instances that unit compiles.

The reader sorts the fragments byte-wise and appends them to the header, so the order in which the linker places them does not matter.
A registration macro is split over units: its `family:` item comes from the unit of its first instance, and each unit adds an `instances_of:` item.
One family name may be registered by several macros, with different ports and settings, and then has one `family:` item per macro.
Both kinds of item carry `first:`, the instance name of the macro's first instance; a consumer joins them by `family` plus `first`:
an instance `family<name>` listed in an `instances_of:` item belongs to the `family:` item with the same `family` and `first`.

```yaml
blocks:
  - family: "good::cout_sink"
    first: "float32"
    description: "prints the last value it received"
    inputs: ["in"]
    outputs: []
    settings:
      - name: "total_count"
        type: "uint32"
      - name: "scale"
        type: "float32"
        description: "scale"
        documentation: 'factor, 0 to 10: a "quoted" word'
        unit: "V"
        visible: true
        min: 0
        max: 10
  - instances_of: "good::cout_sink"
    first: "float32"
    instances:
      - name: "float32"
        signature: "float32 ->"
      - name: "float64"
        signature: "float64 ->"
        types: { scale: "float64" }
```

A `family:` item also carries `glyph:` and `shape:` or `outline:` when the block declares them ([`Icon`](USER_API_Block_Development.md#default-icon-and-shape)).
An instance lists in `types:` only the settings whose type differs from the family's first instance.
Inputs and outputs name the ports; `[]` follows a dynamic port collection and `[N]` a fixed-size one.
Scheduler and sub-graph families carry their name only.

Absent from the metadata: default values of settings, and `min` and `max` that are not integral in value (a fractional or huge limit is left out).
A range that is empty or spans the whole type is not written either.
A host reads those from a created instance.

A frame exists only where plugin files do: with `GR4_DYNAMIC_MODULES=OFF` or under `EMBEDDED` nothing is written.
The header frame belongs to the plugin file alone.
A plugin must not whole-archive another module's block library, as its metadata would then list blocks it does not register; it names that library's module in `requires:`.
The fragments are part of the units that the `…Shared` and `…Static` libraries share, so those libraries and the built-in modules carry fragments but no header, and `readModuleMetadata` reports "no metadata frame" for them.
A section is capped at `kMaxMetadataSize` (1 MiB, `gr::module::kMaxMetadataSize`), and so is the sum of the frames' payloads; a module whose header or one unit's fragment exceeds it does not compile.

To read a native plugin file without the library, when the metadata is stored uncompressed:

```bash
readelf -p .gr4meta libMyBlocksPlugin.so
objcopy -O binary --only-section=.gr4meta libMyBlocksPlugin.so meta.bin
```

### Compressed metadata

The CMake option `GR4_COMPRESS_MODULE_METADATA` (default `OFF`) stores each frame as one gzip member.
The frames then carry other magics (`kMetadataCompressedMagic`, `kFactsCompressedMagic`), and `readelf -p` shows no text.
The reader accepts either encoding, but one file uses one: a file that mixes plain and compressed frames is refused.
The cap of `kMaxMetadataSize` holds for the stored bytes and, separately, for the inflated bytes, so a small frame cannot expand beyond it; a frame that does not inflate within the cap is refused.
Measured for the Trigger plugin: the section shrinks from 211,262 to 62,176 bytes, the plugin file by 0.09 %.

## Graphs attached to a block type

A block header can attach flow-graph files (`.grc`) to its type, so that a registry user, for example a remote GUI, can fetch the examples, tests or benchmarks of a block by its type name.

### TL;DR

```cpp
GR_REGISTER_BLOCK(gr::basic::Repeat, [T], [ float, double ])
GR_BLOCK_GRAPH(gr::basic::Repeat, gr::module::GraphRole::Example, "Repeat.grc") // path relative to this header

const gr::BlockRegistry::Snapshot snapshot = gr::globalBlockRegistry().snapshot();
if (const gr::module::InstanceEntry* entry = snapshot.entry("gr::basic::Repeat<float32>", gr::BlockRegistry::EntryKind::block)) {
    for (const gr::module::GraphFacts& graph : entry->facts->graphs) {
        const std::expected<std::string, gr::Error> yaml = gr::module::graphYaml(graph);
    }
}
```

The macro is written once per block template, one line each, with the role `Example`, `Test` or `Benchmark`.
The registry stores the file gzip-compressed; the `RegistryTypeFacts` reply carries `graphs`, a list of `role`, `name` and `yaml`.
Only `GR_REGISTER_BLOCK` types carry graphs, and plugin metadata (`.gr4meta`) does not list them.

## Flow-graph files

A `.grc` file lists the modules it needs in `requires:`.
Each entry names a `module:` (or a sub-graph `bundle:`) and an optional `version:` range.

```yaml
requires:
  - module: gr-basic
    version: ">=4.0.0 <5"
blocks:
  - id: gr::basic::SignalGenerator<float32>
    parameters:
      name: source
      amplitude: !!float32 2
  - id: gr::basic::DataSink<float32>
    parameters:
      name: sink
connections:
  - [source, 0, sink, 0]
```

Optional keys are `version:` and `uri:`; `sha256:` and `index:` are accepted, read as strings and logged, but neither verified nor fetched by this build.
Any other key is an `Error` that names it.

| function                                                 | behaviour                                                                                                                                                        |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gr::parseRequires(grc)`                                 | the entries as `std::vector<gr::Requirement>` (`position`, `kind` of `gr::RequirementKind::module` or `bundle`, `id`, `versionRange`, `uri`); reads nothing else |
| `gr::module::attachRequired(registry, grc, directories)` | attaches what the entries need and no attached module meets; never pins                                                                                          |
| `gr::loadGrc(grc, registry)`                             | builds the graph; refuses a file whose `requires:` the visible modules do not meet; never attaches a module; ignores `uri:`                                      |
| `gr::saveGrc(graph, registry)`                           | writes the graph, with a `requires:` entry for every module that is not built in or linked and that one of its blocks comes from                                 |

`saveGrc` writes `module:` (`bundle:` for a YAML bundle), `version:` as `>=<version> <next major>` and `uri:`, the path or URI the module was attached from:

```yaml
requires:
  - module: my-blocks
    version: ">=1.2.0 <2"
    uri: "/home/user/.local/lib/gnuradio-4/plugins/libMyBlocksPlugin.so"
  - bundle: lab-subgraphs
    version: ">=0.3.0 <1"
    uri: "https://example.org/gr4/lab-subgraphs"
```

A saved file may contain absolute local paths, which can include a user name; review it before sharing.
A module attached without a source gets an entry without `uri:`.

`attachRequired` takes each entry in file order:
a module that is already attached and in range is met;
a `module:` with a `uri:` that is a local plugin file is attached from it if the file's frame names the id, a version in range and the host's ABI;
a `bundle:` with a local `uri:` is attached with `attachYamlBundle`;
otherwise the highest in-range version among the plugin files of `directories` is attached, and of equal versions the earlier directory's.
An http(s) `uri:` is never fetched, and bundles are not searched in directories.
The first entry that stays unmet is an `Error` that names the entry, the `uri:` tried and the directories searched; the entries before it stay attached.

An in-range version that another version shadows counts as met for `attachRequired`; `loadGrc` then refuses the file and names the call that resolves it:
the host pins the version with `registry.pin("my-blocks", "1.2.0")`.
Pins are registry-wide: graphs whose ranges for one module do not overlap need separate registries.

```cpp
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>

if (auto attached = gr::module::attachRequired(registry, grc, directories); !attached) {
    gr::log::error("unmet requirement: {}", attached.error());
    return;
}
auto graph = gr::loadGrc(grc, registry);
if (!graph) {
    gr::log::error("{}", graph.error());
    return;
}
std::ignore       = scheduler.exchange(std::move(*graph));
const std::string saved = gr::saveGrc(scheduler.graph(), registry);
```

On Emscripten there is no `attachRequired` and no `pluginDirectories`: the host calls `gr::parseRequires`, maps each unmet entry to a URL by its own policy (for example the entry's `uri`) and passes the list to `gr::module::attachFilesAsync`.
Under `EMBEDDED`, `loadGrc`, `saveGrc` and `parseRequires` work on the attached modules; `saveGrc` writes no entry for built-in modules.

## Writing an out-of-tree block module

An out-of-tree module needs the installed `gnuradio4` and `GnuRadioBlockLib` CMake packages.
Its blocks live in headers that carry the registration markers ([`USER_API_Block_Development.md`](USER_API_Block_Development.md#block-registration)).

```cmake
cmake_minimum_required(VERSION 3.25)
project(MyBlocks VERSION 1.2.0 LANGUAGES CXX)

find_package(gnuradio4 CONFIG REQUIRED)
find_package(GnuRadioBlockLib CONFIG REQUIRED)

gr_add_block_library(
  MyBlocks
  MODULE my-blocks
  VERSION ${PROJECT_VERSION}
  LICENSE "LGPL-3.0-or-later"
  DESCRIPTION "gain blocks for my instrument"
  MAKE_SHARED_LIBRARY MAKE_PLUGIN
  HEADERS include/example/Gain.hpp
  LINK_LIBRARIES gnuradio4::gnuradio-core)
```

A project that pulls GR4 in with `FetchContent` already has `gr_add_block_library` and the GR4 targets in its build, and skips the second package:

```cmake
if(NOT COMMAND gr_add_block_library)
  find_package(GnuRadioBlockLib CONFIG REQUIRED)
endif()
```

The installed test and benchmark headers (`gnuradio-4.0/meta/UnitTestHelper.hpp`, `gnuradio-4.0/testing/StreamProbes.hpp`, `gnuradio-4.0/test/*.hpp`, `benchmark.hpp`) include `<boost/ut.hpp>`, which an installed GR4 does not ship.
A module that uses them fetches Boost.UT itself, at the commit GR4's top-level `CMakeLists.txt` pins.

```cpp
#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>

namespace example {

GR_REGISTER_BLOCK(example::Gain, [T], [float, double])
template<typename T>
struct Gain : gr::Block<Gain<T>> {
    using Description = gr::Doc<"multiplies the input by a constant gain">;

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    gr::Annotated<T, "gain", gr::Doc<"linear gain">> gain = T(1);

    GR_MAKE_REFLECTABLE(Gain, in, out, gain);

    [[nodiscard]] constexpr T processOne(T a) const noexcept { return a * gain; }
};

} // namespace example
```

`GR_REGISTER_BLOCK` registers `example::Gain<float>` and `example::Gain<double>` under the names `example::Gain<float32>` and `example::Gain<float64>`.
`GR_REGISTER_SCHEDULER` and `GR_REGISTER_SUBGRAPH` register schedulers and sub-graph types the same way.

### `gr_add_block_library` options

| option                                          | meaning                                                                                                                                                        |
| ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MODULE <name>`                                 | module name, the key of `requires:`; defaults to the library name                                                                                              |
| `VERSION <x.y.z>`                               | module version; defaults to `PROJECT_VERSION`                                                                                                                  |
| `LICENSE <spdx>`                                | SPDX licence identifier; required for a module outside the GR4 source tree, where its absence is a configure error; inside it, defaults to `LGPL-3.0-or-later` |
| `DESCRIPTION <text>`                            | one sentence that catalogues show                                                                                                                              |
| `HEADERS`, `SOURCES`, `LINK_LIBRARIES`          | the headers that carry the markers, further sources, the libraries to link                                                                                     |
| `MAKE_SHARED_LIBRARY`                           | target `<Library>Shared`; a host that links it finds the module without further calls                                                                          |
| `MAKE_STATIC_LIBRARY`                           | target `<Library>Static`, for `attachBuiltinModules` and static hosts                                                                                          |
| `MAKE_PLUGIN`                                   | target `<Library>Plugin`, a file that hosts open at run time; skipped when `GR4_DYNAMIC_MODULES=OFF`                                                           |
| `NO_INSTALL`                                    | does not install the plugin file                                                                                                                               |
| `SPLIT_BLOCK_INSTANTIATIONS`, `SPLIT_BATCH <n>` | spread the generated instantiations over several translation units to bound compile memory                                                                     |

Under `EMBEDDED`, a library whose directory is not in `GR4_BUILTIN_MODULES` is not built.

### A module built with Emscripten

An installed Emscripten GR4 passes the `-fexceptions` and `-pthread` it was built with on to the targets that link it, and `gr_add_block_library` adds them to a plugin's link, so a host loads the plugin into its shared memory.
The Emscripten toolchain file finds packages only below the roots in `CMAKE_FIND_ROOT_PATH`, which holds only its sysroot, so the GR4 install prefix goes there (`-DCMAKE_FIND_ROOT_PATH=/opt/gnuradio4`).
Boost.UT's `ut` target adds `-fwasm-exceptions`, which does not link with `-fexceptions` (`undefined symbol: __resumeException`); a project that fetches Boost.UT replaces it on that target, as GR4's top-level `CMakeLists.txt` does.
GR4 builds without `-msimd128`, so `vir::simd` operations compile to scalar instructions; WebAssembly SIMD instructions need the flag for GR4 (`-DCMAKE_CXX_FLAGS=-msimd128`) and the project alike, so both compile the shared header code the same way.

### Linking, loading and refusing

A host that links `<Library>Shared` needs no call: the library attaches its module to `gr::globalBlockRegistry()` when it loads (`GR_AUTO_REGISTER_MODULE`, generated; absent under `EMBEDDED` and Emscripten, where `attachBuiltinModules` is the path).
A host that does not link the library opens the plugin file:

```cpp
if (auto attached = gr::module::attachFile(gr::globalBlockRegistry(), "/opt/gr4/plugins/libMyBlocksPlugin.so"); !attached) {
    gr::log::error("{}", attached.error());
}
```

Every module records the application binary interface (ABI) it was built for: the library version, the compiler and standard library, the target and the layout of the shared types.
On a build that is not a clean release tag, the fingerprint ends with `headers=<16 hex>`: a hash of the core and meta headers that both sides of the module boundary compile.
It is the first 16 hexadecimal digits of the SHA-256 of the text made of, for each `.hpp` file below `core/include` and `meta/include/gnuradio-4.0/meta` in byte-wise order of its path relative to the source root, that path, a newline, the file's SHA-256 in lower-case hexadecimal and a newline ([`AbiHeadersHash.cmake`](../cmake/AbiHeadersHash.cmake)).
A module whose value differs from the host's is refused with an `Error` that names `headers`.
A descriptor without the field (`insert<T>()`, `makeDescriptor`) is accepted: the host leaves the field out of the comparison.
On a clean release tag the field is absent, and the version field alone identifies the headers.
The generated header `gnuradio-4.0/AbiHeadersHash.hpp` is installed, so an out-of-tree module compiles against the same value.
A plugin file of another ABI is refused, with the first differing field named, before the file is opened; a descriptor of another ABI that is attached directly is refused the same way.
A directory scan reads the metadata frame of each file first and opens only files that have one, so a file that is not a module is never loaded by it.
When a module registers a name that another module already provides, the attach logs one warning that names both modules and the first such name; the earliest attached module's entry is used.
The introspection endpoints `RegistryBlockTypes` and `RegistrySchedulerTypes` list the registered names only; where an entry has no registered name, its type name.
Publishing modules in repositories, signing them and checking checksums are a later change.

## Migration from `PluginLoader`

| before                                                                                             | after                                                                                                                                   |
| -------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `gr::PluginLoader loader(gr::globalBlockRegistry(), gr::globalSchedulerRegistry(), paths)`         | `gr::module::attachDirectories(gr::globalBlockRegistry(), paths)`; YAML bundles: `attachYamlBundle`                                     |
| `gr::globalPluginLoader()`                                                                         | `gr::globalBlockRegistry()`                                                                                                             |
| `graph.emplaceBlock(loader, type, settings)`                                                       | `graph.emplaceBlock(type, settings)`, or `graph.emplaceBlock(type, settings, registry)`                                                 |
| `graph.replaceBlock(loader, name, type, settings)`, `graph.groupBlocks(loader, blocks, scheduler)` | the same without `loader`; the registry comes last if it is not the global one                                                          |
| `gr::loadGrc(loader, yaml)`, `gr::saveGrc(loader, graph)`                                          | `gr::loadGrc(yaml)`, `gr::saveGrc(graph)`; the registry comes last if it is not the global one                                          |
| `gr::globalSchedulerRegistry().insert<gr::scheduler::Simple<>>()`                                  | one registry: module `gr-core` registers the schedulers; `insert<T>()` on `gr::globalBlockRegistry()` still works                       |
| `scheduler.attachBlockLoader(loader)`                                                              | `scheduler.attachBlockRegistry(registry)` (optional on hosted builds)                                                                   |
| `GR_PLUGIN(…)`, `gr_plugin_base`                                                                   | removed: `gr_add_block_library(… VERSION … LICENSE …)` generates the module descriptor                                                  |
| CMake `GR_ENABLE_BLOCK_REGISTRY`                                                                   | removed: the registry is always present                                                                                                 |
| environment `GNURADIO4_PLUGIN_DIRECTORIES`, read by `PluginLoader`                                 | the host reads its own variables (`GNURADIO4_PLUGIN_PATH`, `HOME`) and passes `gr::module::pluginDirectories(…)` to `attachDirectories` |
| `<Library>Shared` in `<libdir>/gnuradio-4/plugins`                                                 | installed to `<libdir>`; only `…Plugin` files stay in `gnuradio-4/plugins`                                                              |
| `gr::resolveRequires(grc, registry)`                                                               | `gr::module::attachRequired(registry, grc, directories)`; an out-of-range visible version: `registry.pin(id, version)`                  |
| CMake `INTERNAL_ENABLE_BLOCK_PLUGINS`                                                              | renamed `GR4_DYNAMIC_MODULES`                                                                                                           |

Block type names are unchanged.

## See also

- [`USER_API_Block_Development.md`](USER_API_Block_Development.md) — writing blocks and the registration markers
- [`USER_API_Connecting_Blocks.md`](USER_API_Connecting_Blocks.md) — runtime and compile-time connections
- [`BlockRegistry.hpp`](../core/include/gnuradio-4.0/BlockRegistry.hpp) — registry, markers, `GR_AUTO_REGISTER_MODULE`
- [`ModuleSources.hpp`](../core/include/gnuradio-4.0/ModuleSources.hpp) — plugin files, plugin directories, required modules and YAML bundles
- [`Graph_yaml_importer.hpp`](../core/include/gnuradio-4.0/Graph_yaml_importer.hpp) — `loadGrc`, `saveGrc`, `parseRequires`
- [`CoreRegistrations.hpp`](../blocks/core/include/gnuradio-4.0/core/CoreRegistrations.hpp) — scheduler and sub-graph registrations of module `gr-core`
