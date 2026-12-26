<p align="center">
<img src="docs/logo.png" width="65%" />
</p>

[![License](https://img.shields.io/badge/License-LGPL--3.0--or--later-blue.svg)](LICENSE)
[![CI](https://github.com/fair-acc/gnuradio4/actions/workflows/main.yml/badge.svg?branch=main)](https://github.com/fair-acc/gnuradio4/actions/workflows/main.yml)

<!-- ALL-CONTRIBUTORS-BADGE:START - Do not remove or modify this section -->

[![All Contributors](https://img.shields.io/badge/all_contributors-23-orange.svg?style=flat-square)](#contributors-)

<!-- ALL-CONTRIBUTORS-BADGE:END -->

# GNU Radio 4.0

> [!NOTE]
> This repository is GNU Radio 4.0 (GR4); GR4 bug reports go to its [issue tracker](https://github.com/fair-acc/gnuradio4/issues).
> GNU Radio 3 (GR3) is a separate code base at [github.com/gnuradio/gnuradio](https://github.com/gnuradio/gnuradio), with its own [issue tracker](https://github.com/gnuradio/gnuradio/issues).

GNU Radio is a free & open-source signal processing runtime and signal processing
software development toolkit. Originally developed for use with software-defined
radios and for simulating wireless communications, it's robust capabilities have
led to adoption in hobbyist, academic, and commercial environments. GNU Radio has
found use in software-defined radio, digital communications, nuclear physics, high-
energy particle physics, astrophysics, radio astronomy and more!

## Support & Expectations

GR4 is developed primarily by contributors at [GSI/FAIR](https://fair-center.eu/) and the wider community.
Maintainer time is limited; issue triage and reviews are best-effort, and no timelines are guaranteed.

We prioritise changes that improve correctness, maintainability, performance,
and long-term architectural coherence of the core.
GR4 is designed to be extended through out-of-tree (OOT) modules — see [SUPPORT.md](SUPPORT.md)
for details on the development model, how to get help, and how to contribute effectively.

## Binary builds

Our binary builds are generated with `CPACK_PACKAGING_INSTALL_PREFIX=/opt/gnuradio4` in
order to avoid clashing with distribution provided gnuradio, on client code
you might need to pass `CMAKE_PREFIX_PATH` in order to find it.

## Building

GNU Radio 4.0 uses modern C++ (C++23), and is tested for

- CMake (>= 3.25),
- GCC (>=14.3, better: >=15.2)
- Clang (>=20, recommended), and
- Emscripten (6.0.12).

**Git LFS is required.** The ONNX inference blocks ship their test fixtures and deployed models
under `blocks/onnx/models/` as [Git LFS](https://git-lfs.com) objects. Without `git-lfs` installed
_before_ cloning, those paths contain 132-byte pointer files instead of models, and the ONNX tests
fail with a misleading `Failed to load model because protobuf parsing failed`.

```bash
# once per machine
sudo apt-get install git-lfs   # or: brew install git-lfs / dnf install git-lfs
git lfs install
```

If you have already cloned without it, `git lfs install && git lfs pull` repairs the checkout in
place. To confirm a model is real rather than a pointer, `head -1` it: a pointer file starts with
`version https://git-lfs.github.com/spec/v1`.

**To build**:

```bash
git clone https://github.com/fair-acc/gnuradio4.git
cd gnuradio4

# (Optional) If you experience excessive gcc memory usage during builds (needs sudo):
sudo ./enableZRAM.sh

mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=RelWithAssert ..
cmake --build . -- -j$(nproc)
```

**Cleaning up zram** if used:

```bash
sudo swapoff /dev/zram0
echo 1 | sudo tee /sys/block/zram0/reset
```

### Key CMake Flags `-D...=<ON|OFF>`

- **`GR4_DYNAMIC_MODULES`** (default: ON): loads block modules from plugin files at run time; OFF gives fully static builds, and MinSizeRel forces it OFF.
- **`GR4_BUILTIN_MODULES`** (default: `basic;testing;math;fourier;filter;analog`, plus `core;audio;fileio;http` unless MinSizeRel): the block modules linked into `gnuradio-builtin-modules` and attached by `attachBuiltinModules()`.
  Under MinSizeRel, only these modules get a block library.
- **`WARNINGS_AS_ERRORS`** (default: ON): treats all compiler warnings as errors (`-Werror`).
- **`GR_ENABLE_RTTI`** (default: ON): compiles with run-time type information.
  Consumers inherit the setting, as a unit compiled with RTTI that instantiates GR4 types needs typeinfo that a GR4 built without it does not provide: code using `dynamic_cast` or `typeid` together with GR4 types needs a GR4 built with `-DGR_ENABLE_RTTI=ON`.
- **`GR_ENABLE_EXCEPTIONS`** (default: ON): compiles with exceptions; consumers inherit the setting.
  OFF leaves out what reports by throwing: the `onnx` and `sdr` modules, the ExprTk expression blocks and predicates, the Python blocks, the examples of `algorithm` and the benchmarks.
  AdaptiveCpp needs both RTTI and exceptions, Emscripten exceptions.
- **`-DCMAKE_BUILD_TYPE=MinSizeRel`** builds a microcontroller image: it defines `EMBEDDED` (code size and runtime features for constrained systems) for the tree and its consumers and builds without RTTI and exceptions, whatever `GR_ENABLE_RTTI` and `GR_ENABLE_EXCEPTIONS` say.
- **`TIMETRACE`** (default: OFF): activates Clang’s `-ftime-trace` for per-file compilation timing.
- **`ADDRESS_SANITIZER`** (default: OFF): enables AddressSanitizer (can be combined with `UB_SANITIZER`; not with `THREAD_SANITIZER`).
- **`UB_SANITIZER`** (default: OFF): enables undefined-behaviour checks (can be combined with `ADDRESS_SANITIZER`; not with `THREAD_SANITIZER`). On GCC, a few UBSan categories (`null`, `bounds`, `object-size`, `alignment`, `vptr`, nonnull attributes) are disabled so consteval code in the core still compiles; use the `ci-linux-asan` preset for the combined ASan+UBSan Debug workflow.
- **`THREAD_SANITIZER`** (default: OFF): enables threading checks (N.B. strong impact on performance; exclusive with the other sanitiser options).

### Example Combined Command

```bash
cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=RelWithAssert \
  -DWARNINGS_AS_ERRORS=ON \
  -DTIMETRACE=OFF \
  -DADDRESS_SANITIZER=OFF \
  -DUB_SANITIZER=OFF \
  -DTHREAD_SANITIZER=OFF
cmake --build build -- -j$(nproc)
```

Feel free to tweak these flags based on your needs (embedded targets, debugging, sanitising, etc.).
For more details, see [DEVELOPMENT.md](DEVELOPMENT.md) or comments in the `CMakeLists.txt` file that
describe how to set up a local development environment.

### Installing

A project finds an installed GR4 with `find_package(gnuradio4 CONFIG REQUIRED)` and links its targets, e.g. `gnuradio4::gnuradio-core`; the [module guide](docs/USER_API_Block_Modules.md) shows a complete project.
The prefix is chosen when GR4 is configured, as the installed `config.hpp` and `gnuradio4.pc` name it.

Into a prefix of your own, without root:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/.local -DENABLE_TESTING=OFF -DENABLE_EXAMPLES=OFF
cmake --build build --parallel <N>
cmake --install build
cmake -B my-build -S my-project -DCMAKE_PREFIX_PATH=$HOME/.local   # in your project
```

System-wide, into the default prefix `/usr/local`, which CMake searches without `CMAKE_PREFIX_PATH`:

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTING=OFF -DENABLE_EXAMPLES=OFF -DGR_DATA_CACHE_DIR=<directory its users can write>
cmake --build build -- -j<N>
sudo cmake --install build
sudo ldconfig   # if /usr/local/lib64 (or lib) is not yet in the loader's search path
```

YAML bundles cache their assets in `GR_DATA_CACHE_DIR`, by default inside the build directory; the environment variable of the same name overrides it.
`pkg-config --cflags --libs gnuradio4` serves build systems other than CMake.

## Helpful Links

GNU Radio 4.0 (GR4):

- [GitHub issue tracker for bug reports and feature requests](https://github.com/fair-acc/gnuradio4/issues)
- [GitHub discussions](https://github.com/fair-acc/gnuradio4/discussions)

GNU Radio 3 (GR3) project:

- [GNU Radio Website](https://gnuradio.org)
- [GNU Radio Wiki](https://wiki.gnuradio.org/)
- [View the GNU Radio Mailing List Archive](https://lists.gnu.org/archive/html/discuss-gnuradio/)
- [Subscribe to the GNU Radio Mailing List](https://lists.gnu.org/mailman/listinfo/discuss-gnuradio)
- [GNU Radio Chatroom on Matrix](https://chat.gnuradio.org/)

## What's New in GNU Radio 4.0?

- **Smooth Transition with Updated GR3 Paradigms**: User-defined blocks and flow-graphs continue to be accessible graphically, through Python, and using C++. Notable simplifications and streamlining have been made to the underlying low-level architecture and design, as described [here](https://github.com/fair-acc/gnuradio4/tree/main/core).
- **Enhanced Data Types**: Support for fundamental data types (i.e. ints, floats, complex numbers) as well as more complex, structured, and user-defined custom types.
- **Simplified Block Development**: Modern C++ and computing standards enable rapid development.
- **High-Performance Signal-Processing**: Significant performance boosts from lock-free buffers, compile-time optimisations, and built-in SIMD & SYCL support.
- **Flexible Scheduling**: An updated scheduling method improves performance and enables user-defined schedulers to balance throughput, parallelism, and latency depending on the application.
- **Recursive Directed Graphs**: Support for basic feedback loops.
- **Broadened Hardware Support**: Ready for CPUs, MCUs, GPUs, and aspirationally FPGAs.
- **Bridging R&D and Industrial Use**: Aims to bridge the gap between academics using GNU Radio for research, hobbyists using it for prototyping and safe operational use by research organizations and industry.

## License and Copyright

SPDX: `LGPL-3.0-or-later WITH LGPL-3.0-linking-exception`

GNU Radio 4.0 is licensed under the [GNU Lesser General Public License v3.0 or later](LICENSE)
with a [static linking exception](LINKING_EXCEPTION.md).

You may freely use GNU Radio 4.0 in any application — including proprietary, embedded,
and statically linked systems — without disclosing your own source code.
Modifications to the library itself must be shared back under the same terms.

This licensing reflects GSI/FAIR's commitment as a publicly funded research institution to the
[Public Money? Public Code!](https://publiccode.eu/) principles and the [FAIR data principles](https://www.go-fair.org/fair-principles/).

For contribution terms, see [CONTRIBUTING.md](CONTRIBUTING.md).

Copyright (C) GSI Helmholtzzentrum für Schwerionenforschung, Darmstadt, Germany<br>
Copyright (C) FAIR - Facility for Antiproton & Ion Research, Darmstadt, Germany<br>
and [contributors](#contributors-).

## Acknowledgements

GNU Radio 4.0 was designed and developed primarily at [GSI/FAIR](https://fair-center.eu/),
Darmstadt, Germany, with contributions from the wider GNU Radio community.

GNU Radio's history has deeply informed the development of GR4.
We gratefully acknowledge the pioneering work of [Eric Blossom](https://github.com/eblossom) who created GNU Radio,
[Tom Rondeau](https://github.com/trondeau) who led the project through its formative years,
[Derek Kozel](https://github.com/dkozel) and
[Josh Morman](https://github.com/mormj) for their leadership of the GNU Radio project,
and the many contributors who made GNU Radio what it is today.
We are committed to carrying that pioneering spirit forward.

Notably, we gratefully acknowledge all contributors listed below.

## Contributors

Thanks goes to these wonderful people ([emoji key](https://allcontributors.org/docs/en/emoji-key)):

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->

<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/wirew0rm"><img src="https://avatars.githubusercontent.com/u/1202371?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Alexander Krimm</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/noc0lour"><img src="https://avatars.githubusercontent.com/u/4438327?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Andrej Rode</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/gitXsingh"><img src="https://avatars.githubusercontent.com/u/149612072?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Anmolmeet Singh</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/cafeclimber"><img src="https://avatars.githubusercontent.com/u/10188900?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Bailey Campbell</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/pionpair"><img src="https://avatars.githubusercontent.com/u/218921483?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Bernd R. Schlei</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/chrisjohgorman"><img src="https://avatars.githubusercontent.com/u/29354995?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Chris Gorman</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://destevez.net"><img src="https://avatars.githubusercontent.com/u/15093841?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Daniel Estévez</b></sub></a></td>
    </tr><br />
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="http://dantti.wordpress.com/"><img src="https://avatars.githubusercontent.com/u/29507?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Daniel Nicoletti</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://dantalion.nl/"><img src="https://avatars.githubusercontent.com/u/5026295?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Dantali0n</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/dennisklein"><img src="https://avatars.githubusercontent.com/u/297548?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Dennis Klein</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/drslebedev"><img src="https://avatars.githubusercontent.com/u/25366186?v=4&size=100" width="100px;" alt=""/><br /><sub><b>drslebedev</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/frankosterfeld"><img src="https://avatars.githubusercontent.com/u/483854?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Frank Osterfeld</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/the-argus"><img src="https://avatars.githubusercontent.com/u/70479099?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Ian McFarlane</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://cukic.co"><img src="https://avatars.githubusercontent.com/u/90119?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Ivan Čukić</b></sub></a></td>
    </tr><br />
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/marcusmueller"><img src="https://avatars.githubusercontent.com/u/958972?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Marcus Müller</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://mattkretz.github.io/"><img src="https://avatars.githubusercontent.com/u/3306474?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Matthias Kretz</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/mohitt31"><img src="https://avatars.githubusercontent.com/u/250968468?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Mohit Prajapati</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/mormj"><img src="https://avatars.githubusercontent.com/u/34754695?v=4&size=100" width="100px;" alt=""/><br /><sub><b>mormj</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/eltos"><img src="https://avatars.githubusercontent.com/u/19860638?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Philipp Niedermayer</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/RalphSteinhagen"><img src="https://avatars.githubusercontent.com/u/46007894?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Ralph J. Steinhagen</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/iamsergio"><img src="https://avatars.githubusercontent.com/u/20387?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Sergio Martins</b></sub></a></td>
    </tr><br />
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/flynn378"><img src="https://avatars.githubusercontent.com/u/6114517?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Toby Flynn</b></sub></a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://zakyhermawan.medium.com/"><img src="https://avatars.githubusercontent.com/u/44158147?v=4&size=100" width="100px;" alt=""/><br /><sub><b>Zaky Hermawan</b></sub></a></td>
    </tr>
  </tbody>
  <tfoot>
    <tr>
      <td align="center" size="13px" colspan="7">
        <img src="https://raw.githubusercontent.com/all-contributors/all-contributors-cli/1b8533af435da9854653492b1327a23a4dbd0a10/assets/logo-small.svg">
          <a href="https://all-contributors.js.org/docs/en/bot/usage">Add your contributions</a>
        </img>
      </td>
    </tr>
  </tfoot>
</table>



<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->
