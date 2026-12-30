cmake_minimum_required(VERSION 3.27)

project(gnuradio VERSION 4.0.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(GR4_PKG_VERSION "${PROJECT_VERSION}-git" CACHE STRING "Version string used in gnuradio4.pc")

set(GR4_ABI_VERSION "${PROJECT_VERSION}-dev")
set(GR4_ABI_HASHES_HEADERS ON) # a clean release tag keeps the fingerprint of the tagged version, without `;headers=`
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} describe --tags --exact-match --match "[0-9]*" --match "v[0-9]*"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE _gr4_tag
    RESULT_VARIABLE _gr4_tag_result
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=no WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE _gr4_dirty ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_gr4_tag_result EQUAL 0 AND NOT _gr4_dirty)
    if(_gr4_tag MATCHES "^v?([0-9]+\\.[0-9]+)\\.[0-9]+$")
      set(GR4_ABI_VERSION "${CMAKE_MATCH_1}")
      set(GR4_ABI_HASHES_HEADERS OFF)
    elseif(_gr4_tag MATCHES "^v?([0-9]+\\.[0-9]+\\.[0-9]+-.+)$")
      set(GR4_ABI_VERSION "${CMAKE_MATCH_1}")
      set(GR4_ABI_HASHES_HEADERS OFF)
    endif()
  endif()
endif()

include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)

# limit parallel compile/link jobs to prevent OOM with template-heavy TUs override with -DGR_BUILD_PARALLEL_LEVEL=<N>
# (CI with more RAM can raise this)
set(GR_BUILD_PARALLEL_LEVEL "6" CACHE STRING "Maximum parallel compile/link jobs")
option(GR4_USE_THIN_ARCHIVES "Build static archives as thin archives (non-relocatable when installed)" OFF)
option(GR4_USE_LIBCXX "Force libc++ when compiling with Clang" ${PROJECT_IS_TOP_LEVEL})
if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS compile_pool=${GR_BUILD_PARALLEL_LEVEL} link_pool=2)
  set(CMAKE_JOB_POOL_COMPILE compile_pool)
  set(CMAKE_JOB_POOL_LINK link_pool)
endif()

if(CMAKE_CXX_COMPILER MATCHES "/em\\+\\+(-[a-zA-Z0-9.])?$") # if this hasn't been set before via e.g. emcmake
  message(" Transpiling to WASM: using: Emscripten (${CMAKE_CXX_COMPILER})")
  set(EMSCRIPTEN ON)
endif()

# default explicit compiler and linker flag optimisation per build type
if(NOT MSVC)
  # optional:  -fno-inline-functions -fvar-tracking-assignments
  set(CMAKE_CXX_FLAGS_DEBUG "-Og -g1 -gz -DDEBUG -fno-omit-frame-pointer -ffunction-sections -fdata-sections")
  set(CMAKE_CXX_FLAGS_RELEASE "-O2 -g0 -DNDEBUG -ffunction-sections -fdata-sections")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O2 -g1 -gz -DNDEBUG -ffunction-sections -fdata-sections")
  set(CMAKE_CXX_FLAGS_RELWITHASSERT "-O2 -DASSERT_ENABLED -ffunction-sections -fdata-sections")
  # '-s': strip debug symbols; MinSizeRel also defines `EMBEDDED` for the tree and its consumers (`gnuradio-options`)
  set(CMAKE_CXX_FLAGS_MINSIZEREL
      "-Os -g0 -DNDEBUG -ffunction-sections -fdata-sections -fno-asynchronous-unwind-tables -fno-unwind-tables")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(CMAKE_CXX_FLAGS_MINSIZEREL "${CMAKE_CXX_FLAGS_MINSIZEREL} -s")
  endif()
  # file names in log records, errors and assertions relative to the source tree, independent of where it is checked out;
  # debug information keeps absolute paths
  add_compile_options(-fmacro-prefix-map=${PROJECT_SOURCE_DIR}/=)

  if(GR4_USE_THIN_ARCHIVES)
    set(CMAKE_CXX_ARCHIVE_CREATE "<CMAKE_AR> crT <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_CXX_ARCHIVE_APPEND "<CMAKE_AR> rT <TARGET> <LINK_FLAGS> <OBJECTS>")
  else()
    set(CMAKE_CXX_ARCHIVE_CREATE "<CMAKE_AR> cr <TARGET> <LINK_FLAGS> <OBJECTS>")
    set(CMAKE_CXX_ARCHIVE_APPEND "<CMAKE_AR> r <TARGET> <LINK_FLAGS> <OBJECTS>")
  endif()

  set(_LD_GC_SECTIONS "-Wl,--gc-sections -ffunction-sections -fdata-sections")

  if(APPLE)
    # macOS Mach-O two-level namespace duplicates singletons (e.g. globalBlockRegistry()) when a static library is
    # linked into both the executable and shared plugins; -flat_namespace forces ELF-like single-level lookup ensuring
    # one instance. -stack_size 8 MiB matches the Linux default — macOS ARM64 non-main threads default to 512 KiB.
    string(APPEND _LD_GC_SECTIONS " -Wl,-flat_namespace")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-stack_size,0x800000")
  endif()

  # GCC's LTO objects need a linker that loads its plugin (mold or ld.bfd, not lld); each link runs at most
  # GR_BUILD_PARALLEL_LEVEL jobs, as `-flto=auto` starts one per thread
  set(_GCC_LTO_LINK FALSE)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(NOT DEFINED CMAKE_INTERPROCEDURAL_OPTIMIZATION AND CMAKE_BUILD_TYPE STREQUAL "MinSizeRel")
      set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
    endif()
    if(CMAKE_INTERPROCEDURAL_OPTIMIZATION)
      set(_GCC_LTO_LINK TRUE)
      string(APPEND _LD_GC_SECTIONS " -flto=${GR_BUILD_PARALLEL_LEVEL}")
    endif()
  endif()

  # prefer mold > lld > system linker (Linux/non-Emscripten only) --icf=safe (Identical Code Folding) is disabled under
  # sanitizers to avoid merging functions that sanitiser instrumentation needs to track separately
  set(_USE_ICF TRUE)
  if(ADDRESS_SANITIZER OR UB_SANITIZER OR THREAD_SANITIZER)
    set(_USE_ICF FALSE)
  endif()

  # user-facing override: USE_MOLD_LINKER=OFF forces fall-through to lld/default even if mold is installed.
  option(USE_MOLD_LINKER "Use mold as the linker when available (falls back to lld, then default)" ON)

  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set(_mold_usable FALSE)
    if(USE_MOLD_LINKER)
      find_program(MOLD_BIN ld.mold)
      if(MOLD_BIN)
        # mold < 3.0 does not parse the AS_NEEDED() directive used by some modern libatomic stubs (observed with GCC
        # 16's libatomic_asneeded.so; affects any compiler toolchain whose runtime ships an AS_NEEDED linker-script
        # stub). Auto-fall-through to lld / default in that case.
        execute_process(COMMAND "${MOLD_BIN}" --version OUTPUT_VARIABLE _mold_version_out
                        OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(_mold_version_out MATCHES "mold ([0-9]+)\\.([0-9]+)")
          if(CMAKE_MATCH_1 VERSION_LESS 3)
            message(
              STATUS "Skipping mold ${CMAKE_MATCH_1}.${CMAKE_MATCH_2} (AS_NEEDED() support requires mold >= 3.0).")
          else()
            set(_mold_usable TRUE)
          endif()
        else()
          # unknown format — assume usable, user can override via -DUSE_MOLD_LINKER=OFF
          set(_mold_usable TRUE)
        endif()
      endif()
    endif()

    if(_mold_usable)
      set(_LD_GC_SECTIONS "${_LD_GC_SECTIONS} -fuse-ld=mold")
      if(_USE_ICF)
        string(APPEND _LD_GC_SECTIONS " -Wl,--icf=safe")
      endif()
      message(STATUS "Using mold @ ${MOLD_BIN} as the linker.")
    else()
      find_program(
        LLD_BIN
        NAMES ld.lld
              ld.lld-23
              ld.lld-22
              ld.lld-21
              ld.lld-20)
      if(LLD_BIN AND NOT _GCC_LTO_LINK)
        get_filename_component(_lld_name "${LLD_BIN}" NAME)
        if(NOT _lld_name STREQUAL "ld.lld")
          # -fuse-ld=lld runs `ld.lld` from the -B prefixes and PATH, so a versioned lld is reached through a link in the
          # build tree
          file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/lld")
          file(CREATE_LINK "${LLD_BIN}" "${CMAKE_BINARY_DIR}/lld/ld.lld" SYMBOLIC)
          set(_LD_GC_SECTIONS "${_LD_GC_SECTIONS} -B${CMAKE_BINARY_DIR}/lld/")
        endif()
        set(_LD_GC_SECTIONS "${_LD_GC_SECTIONS} -fuse-ld=lld")
        if(_USE_ICF)
          string(APPEND _LD_GC_SECTIONS " -Wl,--icf=safe")
        endif()
        message(STATUS "Using lld @ ${LLD_BIN} as the linker.")
      else()
        message(STATUS "Using default system linker: no mold, and lld is missing or cannot link GCC's LTO objects.")
      endif()
    endif()
  endif()
  set(CMAKE_EXE_LINKER_FLAGS_DEBUG "${_LD_GC_SECTIONS}")
  set(CMAKE_SHARED_LINKER_FLAGS_DEBUG "${_LD_GC_SECTIONS}")
  set(CMAKE_EXE_LINKER_FLAGS_RELEASE "${_LD_GC_SECTIONS}")
  set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "${_LD_GC_SECTIONS}")
  set(CMAKE_EXE_LINKER_FLAGS_MINSIZEREL "${_LD_GC_SECTIONS}")
  set(CMAKE_SHARED_LINKER_FLAGS_MINSIZEREL "${_LD_GC_SECTIONS}")
  if(WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # we need to set -Wa,-mbig-obj or build fails with gcc
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wa,-mbig-obj")
    # on windows gcc requires stdc++exp to link for <format> and <print> functions
    set(CMAKE_CXX_STANDARD_LIBRARIES "${CMAKE_CXX_STANDARD_LIBRARIES} -lstdc++exp")
  endif()
elseif(MSVC)
  set(CMAKE_CXX_FLAGS_DEBUG "/Od /Zi /Zf /DDEBUG")
  set(CMAKE_CXX_FLAGS_RELEASE "/O2 /GL /DNDEBUG")
  set(CMAKE_CXX_FLAGS_RELWITHASSERT "/O2 /GL /DASSERT_ENABLED")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "/O2 /GL /Zi /Zf /DNDEBUG")
  set(CMAKE_CXX_FLAGS_MINSIZEREL "/O1 /Os /GL /DNDEBUG")

  set(LINK_RELEASE "/LTCG /OPT:REF /OPT:ICF")
  set(LINK_RELASSERT "${LINK_RELEASE}")
  set(LINK_RELDEBINFO "${LINK_RELEASE}")
  set(LINK_MINSIZE "${LINK_RELEASE} /DEBUG:NONE") # strip PDB
endif()

if(NOT CMAKE_BUILD_TYPE AND PROJECT_IS_TOP_LEVEL)
  set(CMAKE_BUILD_TYPE "RelWithAssert" CACHE STRING "Default build type" FORCE)
endif()
set_property(
  CACHE CMAKE_BUILD_TYPE
  PROPERTY STRINGS
           None
           Debug
           Release
           RelWithAssert
           RelWithDebInfo
           MinSizeRel)

# Determine if GR4 is built as a subproject (via add_subdirectory) or as the master project. Backed by CMake's built-in
# PROJECT_IS_TOP_LEVEL (3.21+); kept as named variable for downstream overrides and pre-existing references throughout
# the tree.
if(NOT DEFINED GR_TOPLEVEL_PROJECT)
  set(GR_TOPLEVEL_PROJECT ${PROJECT_IS_TOP_LEVEL})
  if(GR_TOPLEVEL_PROJECT)
    message(STATUS "CMake version: ${CMAKE_VERSION}")
  endif()
endif()

set(GR_USE_ADAPTIVE_CPP OFF) # Detect AdaptiveCpp via compiler executable name
if(CMAKE_CXX_COMPILER MATCHES ".*acpp.*" OR CMAKE_CXX_COMPILER MATCHES ".*adaptivecpp.*")
  set(GR_USE_ADAPTIVE_CPP ON)
  message(STATUS "Detected AdaptiveCpp based on compiler path: ${CMAKE_CXX_COMPILER}")

  # SYCL compilation targets (provider-neutral knob, maps to AdaptiveCpp's --acpp-targets today). Default 'generic' =
  # LLVM SSCP, JIT-compiled to the present CUDA/HIP/CPU device at runtime. Override via -DGR_SYCL_TARGETS=... or the
  # acpp-native ACPP_TARGETS env var (e.g. cuda:sm_86 for ahead-of-time PTX).
  if(DEFINED ENV{ACPP_TARGETS})
    set(_grSyclTargetsDefault "$ENV{ACPP_TARGETS}")
  else()
    set(_grSyclTargetsDefault "generic")
  endif()
  set(GR_SYCL_TARGETS "${_grSyclTargetsDefault}" CACHE STRING
                                                       "SYCL compilation targets (e.g. generic, cuda:sm_86, omp)")
  if(GR_SYCL_TARGETS)
    # C++ only: `acpp` is the C++ driver, while C units (the libsoundio FetchContent fallback) go through
    # CMAKE_C_COMPILER, which rejects the flag. The link flag needs no guard -- a static C library has no link step and
    # every executable here links through the C++ driver.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:--acpp-targets=${GR_SYCL_TARGETS}>)
    add_link_options(--acpp-targets=${GR_SYCL_TARGETS})
    message(STATUS "SYCL targets (AdaptiveCpp): ${GR_SYCL_TARGETS}")
  endif()
endif()

# The CUDA DeviceContext uses the CUDA RUNTIME api only, which is plain C: no nvcc, and no enable_language(CUDA) (which
# would be project-scoped once called). It proves the device contract carries a second backend; it does NOT make
# existing device blocks run on CUDA, which additionally needs every kernel body annotated and every device-block
# translation unit compiled by a CUDA compiler.
option(GR_ENABLE_CUDA "Build the CUDA DeviceContext (runtime API only, no nvcc)" OFF)
if(GR_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "CUDA DeviceContext enabled: ${CUDAToolkit_VERSION}")
endif()

# The ROCm counterpart, through HIP; verified against ROCm 6.4 on an RX 7700S (gfx1102) with GCC 15 and Clang 20.
option(GR_ENABLE_ROCM "Build the ROCm/HIP DeviceContext (runtime API only, no hipcc)" OFF)
if(GR_ENABLE_ROCM)
  find_package(hip REQUIRED)
  message(STATUS "ROCm DeviceContext enabled: ${hip_VERSION}")
endif()
option(USE_CCACHE "Use ccache if available" ON)
# ccache needs `sloppiness = pch_defines,time_macros`, or every unit misses the cache
option(GR4_USE_PRECOMPILED_HEADERS "Precompile the registry header for generated block libraries" ON)
# Block instantiations per generated translation unit. Measured on the 334-unit GrBasicBlocks target under GCC 16, as
# target wall time and peak RSS per unit:
#
# * 1 -> 1095 s / 1.19 GB
# * 4 -> 454 s / 1.91 GB
# * 8 -> 373 s / 2.37 GB
# * 16 -> 322 s / 3.02 GB
#
# 8 keeps most of the win; 16 would put six concurrent units over a 16 GB runner. A block library whose instantiations
# are unusually heavy can pass SPLIT_BATCH to gr_add_block_library() instead.
set(GR_SPLIT_BATCH "8" CACHE STRING "Block instantiations per generated translation unit (1 = one each)")
option(GR4_DYNAMIC_MODULES "Load block modules from plugin files at run time" ON)
option(
  GR4_COMPRESS_MODULE_METADATA
  "Store the metadata frames of plugin files as gzip members (smaller files, no readelf -p; the reader accepts either)"
  OFF)
option(WARNINGS_AS_ERRORS "Enable -Werror flags" ON)
option(TIMETRACE "Enable clang's -ftime-trace" OFF)
option(ADDRESS_SANITIZER "Enable address sanitizer" OFF)
option(UB_SANITIZER "Enable undefined behavior sanitizer" OFF)
option(THREAD_SANITIZER "Enable thread sanitizer" OFF)
option(ENABLE_TBB "Enable the TBB dependency for std::execution::par in gcc" OFF)
set(GR_EMBEDDED_BUILD OFF)
if(NOT MSVC AND CMAKE_BUILD_TYPE STREQUAL "MinSizeRel")
  set(GR_EMBEDDED_BUILD ON)
endif()
if(GR_EMBEDDED_BUILD)
  set(GR4_DYNAMIC_MODULES OFF)
endif()
if(GR_EMBEDDED_BUILD AND (GR_USE_ADAPTIVE_CPP OR EMSCRIPTEN))
  message(
    FATAL_ERROR
      "MinSizeRel builds a microcontroller image without RTTI and exceptions, which AdaptiveCpp and Emscripten need: build them as Release"
  )
endif()
option(GR_ENABLE_RTTI "Compile with run-time type information, which consumers inherit" ON)
option(GR_ENABLE_BLOCK_DOCS
       "Keep the descriptions, setting documentation and icon SVGs of block types in their registry facts" ON)
option(GR_ENABLE_EXCEPTIONS
       "Compile with exceptions, which consumers inherit; OFF leaves out the modules and tests that report by throwing"
       ON)
if(GR_EMBEDDED_BUILD AND (GR_ENABLE_RTTI OR GR_ENABLE_EXCEPTIONS))
  message(
    STATUS
      "MinSizeRel builds a microcontroller image without RTTI and exceptions, whatever GR_ENABLE_RTTI and GR_ENABLE_EXCEPTIONS say"
  )
  set(GR_ENABLE_RTTI OFF)
  set(GR_ENABLE_EXCEPTIONS OFF)
endif()
if(GR_USE_ADAPTIVE_CPP AND NOT (GR_ENABLE_RTTI AND GR_ENABLE_EXCEPTIONS))
  message(
    FATAL_ERROR
      "AdaptiveCpp's SYCL headers name kernels by `typeid` and report errors by throwing: GR_ENABLE_RTTI and GR_ENABLE_EXCEPTIONS must be ON"
  )
endif()
if(EMSCRIPTEN AND NOT GR_ENABLE_EXCEPTIONS)
  message(
    FATAL_ERROR "the Emscripten build compiles and links everything with -fexceptions: GR_ENABLE_EXCEPTIONS must be ON")
endif()
option(ENABLE_EXAMPLES "Enable Example Builds" ${GR_TOPLEVEL_PROJECT})
option(ENABLE_TESTING "Enable Test Builds" ${GR_TOPLEVEL_PROJECT})
option(ENABLE_BENCHMARKS "Enable Benchmark Builds" ${GR_TOPLEVEL_PROJECT})
# a fixed instruction set (e.g. x86-64-v3) makes instruction counts comparable across machines, and keeps AVX-512 away
# from valgrind
set(GR_BENCHMARK_ARCH "native" CACHE STRING "-march of the benchmarks")
option(PERMISSIVE_LICENSED_ONLY "Exclude modules with strong-copyleft (e.g. GPLv3) licences" OFF)

if(NOT DEFINED GR_DATA_CACHE_DIR)
  set(GR_DATA_CACHE_DIR "${CMAKE_CURRENT_BINARY_DIR}/gnuradio_cache"
      CACHE PATH "Writeable system path where GR should store its cached data (for example, /var/lib/gnuradio4/cache)")
endif()

set(GR_MAX_WASM_THREAD_COUNT 60 CACHE STRING "Max number of threads for WASM pthread pool")
set(GR_ENABLE_HTTP
    "ON"
    CACHE
      STRING
      "HTTP client support (libcurl wrapper): ON=enable and require libcurl (error if not found), OFF=disable, OPTIONAL=enable only if libcurl is found, otherwise disable"
)
set(GR4_PKGCONFIG_EXTRA_LIBS "")
set(GR4_PKGCONFIG_EXTRA_CFLAGS "")
set_property(CACHE GR_ENABLE_HTTP PROPERTY STRINGS ON OFF OPTIONAL)

if(ENABLE_TESTING AND (UNIX OR APPLE OR WIN32))
  include(CTest)
  list(APPEND CMAKE_CTEST_ARGUMENTS "--output-on-failure")
  enable_testing()
  message("Building Tests and benchmarks.")
endif()

# apply known LSAN suppressions to all tests
if(ADDRESS_SANITIZER OR UB_SANITIZER)
  set(ASAN_SUPPRESSION_FILE "${CMAKE_SOURCE_DIR}/cmake/asan_suppressions.supp")
  if(EXISTS "${ASAN_SUPPRESSION_FILE}")
    set(ENV_ASAN_OPTIONS "ASAN_OPTIONS=suppressions=${ASAN_SUPPRESSION_FILE}")
    message(STATUS "LeakSanitizer suppression enabled: ${ASAN_SUPPRESSION_FILE}")
  else()
    message(WARNING "AddressSanitizer suppression file not found: ${ASAN_SUPPRESSION_FILE}")
  endif()
  set(LSAN_SUPPRESSION_FILE "${CMAKE_SOURCE_DIR}/cmake/lsan_suppressions.supp")
  if(EXISTS "${LSAN_SUPPRESSION_FILE}")
    set(ENV_LSAN_OPTIONS "LSAN_OPTIONS=suppressions=${LSAN_SUPPRESSION_FILE}")
    message(STATUS "LeakSanitizer suppression enabled: ${LSAN_SUPPRESSION_FILE}")
  else()
    message(WARNING "LeakSanitizer suppression file not found: ${LSAN_SUPPRESSION_FILE}")
  endif()
  set_property(GLOBAL PROPERTY _GR_TEST_ENV "${ENV_ASAN_OPTIONS};${ENV_LSAN_OPTIONS}")
endif()

# A device test skips when its backend is not served, which is right on a machine that has none -- and wrong on a lane
# that was BUILT for that backend and then quietly stopped serving it, because the whole suite then passes having
# asserted nothing about the device. GR4_REQUIRE_DEVICE names the domains a run must actually reach; the tests fail
# instead of skipping for those. It is derived from the build configuration rather than set in CI, so a lane cannot
# forget to demand what it was configured for. `host:sycl` and not `gpu:sycl`: registerSyclRuntime() publishes a domain
# per device KIND that actually exists, and a GPU-less runner (ACPP_TARGETS=omp) has only the CPU one. Requiring the
# domain that is present whenever SYCL comes up at all is what makes this a skip-detector rather than a GPU-presence
# test.
if(GR_USE_ADAPTIVE_CPP)
  get_property(_gr_required_devices GLOBAL PROPERTY _GR_TEST_ENV)
  list(APPEND _gr_required_devices "GR4_REQUIRE_DEVICE=host:sycl")
  set_property(GLOBAL PROPERTY _GR_TEST_ENV "${_gr_required_devices}")
  message(STATUS "Device tests must reach host:sycl, not skip it (GR4_REQUIRE_DEVICE)")
endif()

# Runtime plugins are available on native and Emscripten (WASM side modules). Apps that load plugins on Emscripten must
# link gnuradio4::gnuradio-core-dynload (MAIN_MODULE=1, --export-all, WHOLE_ARCHIVE core, dynlink post-js); plain
# gnuradio-core stays free of that cost.
if(THREAD_SANITIZER AND (ADDRESS_SANITIZER OR UB_SANITIZER))
  message(FATAL_ERROR "THREAD_SANITIZER cannot be combined with ADDRESS_SANITIZER or UB_SANITIZER.")
endif()

if(GR_USE_ADAPTIVE_CPP AND ((ADDRESS_SANITIZER OR UB_SANITIZER OR THREAD_SANITIZER)))
  message(
    FATAL_ERROR
      "SYCL is incompatible with ADDRESS_SANITIZER=${ADDRESS_SANITIZER} or UB_SANITIZER=${UB_SANITIZER} or THREAD_SANITIZER=${THREAD_SANITIZER}."
  )
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(cmake/CompilerWarnings.cmake)
include(cmake/Dependencies.cmake)

gr4_declare_dependency(
  NAME TBB
  FIND_PACKAGE_NAME TBB
  FIND_PACKAGE_TARGETS TBB::tbb
  MODES system
  TYPE OPTIONAL
  DESCRIPTION "Intel Threading Building Blocks"
  PURPOSE "std::execution::par backend with libstdc++ (ENABLE_TBB)"
  URL "https://github.com/uxlfoundation/oneTBB")

# Drift check between gr4_declare_dependency() registry and DEPENDENCIES.md. Runs on every build (lightweight regex scan
# of two files); top-level only, so consuming projects via add_subdirectory() are not affected.
if(GR_TOPLEVEL_PROJECT AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/lint_dependencies.cmake"
   AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/DEPENDENCIES.md")
  add_custom_target(
    lint-dependencies ALL
    COMMAND ${CMAKE_COMMAND} -DROOT=${CMAKE_CURRENT_SOURCE_DIR} -P
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/lint_dependencies.cmake
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Checking DEPENDENCIES.md vs gr4_declare_dependency() registry"
    VERBATIM)
endif()

# blocklib_generator is a build process dependency, add it before everything
add_subdirectory(blocklib_generator)

add_library(gnuradio-options INTERFACE)
add_library(gnuradio4::gnuradio-options ALIAS gnuradio-options)
install(TARGETS gnuradio-options EXPORT gnuradio4Targets)
target_compile_features(gnuradio-options INTERFACE cxx_std_23)
string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -std=gnu++23")
# one setting for the tree and its consumers: a unit compiled with RTTI that instantiates GR4 types needs typeinfo that a
# core compiled without it does not provide
if(NOT GR_ENABLE_RTTI)
  target_compile_options(gnuradio-options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>)
  string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -fno-rtti")
endif()
# `EMBEDDED` (code size and features for microcontrollers) changes the core's ABI, e.g. what logging takes as format
# arguments, so an install built with it passes it on to its consumers
if(GR_EMBEDDED_BUILD)
  target_compile_definitions(gnuradio-options INTERFACE EMBEDDED)
  string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -DEMBEDDED")
endif()
# one flavour: the tree and its consumers compile without exceptions, and what needs them is left out of the build
if(NOT GR_ENABLE_EXCEPTIONS)
  target_compile_options(gnuradio-options INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
  string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -fno-exceptions")
endif()
# the inline thread limit reads it: a consumer compiled without it would take another limit, a different body
target_compile_definitions(gnuradio-options INTERFACE GR_MAX_WASM_THREAD_COUNT=${GR_MAX_WASM_THREAD_COUNT})
string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -DGR_MAX_WASM_THREAD_COUNT=${GR_MAX_WASM_THREAD_COUNT}")
# shared memory and JavaScript exceptions are part of the ABI: a consumer built without them does not link or aborts
if(EMSCRIPTEN)
  target_compile_options(gnuradio-options INTERFACE -fexceptions -pthread)
  target_link_options(gnuradio-options INTERFACE -fexceptions -pthread)
  string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -fexceptions -pthread")
  string(APPEND GR4_PKGCONFIG_EXTRA_LIBS " -fexceptions -pthread")
endif()

message(STATUS "Is plugin system enabled? ${GR4_DYNAMIC_MODULES}")

# clang-scan-deps in required by ccache
if(CMAKE_CXX_COMPILER_ID MATCHES ".*Clang")
  string(REGEX MATCH "^[0-9]+" CLANG_MAJOR "${CMAKE_CXX_COMPILER_VERSION}")
  find_program(CLANG_SCAN_DEPS_EXEC NAMES clang-scan-deps-${CLANG_MAJOR} clang-scan-deps)
  if(CLANG_SCAN_DEPS_EXEC)
    set(CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS "${CLANG_SCAN_DEPS_EXEC}" CACHE FILEPATH "" FORCE)
  else()
    message(WARNING "clang‑scan‑deps not found; module scanning will be disabled")
    set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
  endif()
endif()

# no translation unit declares or imports a module; delete when the first one does
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Use ccache if found and enabled
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM AND USE_CCACHE)
  message(STATUS "ccache found and will be used")
  set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_PROGRAM}")
  # ccache caches no link: GCC's incremental LTO state goes beside ccache's files, so a CI cache of them keeps it too
  if(_GCC_LTO_LINK)
    execute_process(COMMAND "${CCACHE_PROGRAM}" --get-config cache_dir OUTPUT_VARIABLE _ccacheDir
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
    file(MAKE_DIRECTORY "${_ccacheDir}/lto-gcc")
    add_link_options("-flto-incremental=${_ccacheDir}/lto-gcc")
  endif()
else()
  message(STATUS "ccache will not be used")
endif()

# Prefer forced colored compiler output if there's a chance we'd otherwise get none at all. Ninja and ccache "consume"
# the compiler output, breaking the terminal detection of compilers. ccache tries to solve the problem, but can only do
# so if it determines that it's calling GCC or Clang. It uses a very lightweight heuristic, which breaks easily.
if((CMAKE_GENERATOR STREQUAL "Ninja" OR (CCACHE_PROGRAM AND USE_CCACHE)) AND NOT DEFINED CMAKE_COLOR_DIAGNOSTICS)
  message(
    STATUS
      "Forcing compiler color output due to the use of Ninja and/or ccache. Use -DCMAKE_COLOR_DIAGNOSTICS=OFF to turn it off."
  )
  set(CMAKE_COLOR_DIAGNOSTICS ON)
endif()

set(CMAKE_EXT_DEP_WARNING_GUARD "")
if(DISABLE_EXTERNAL_DEPS_WARNINGS) # enable warnings for external dependencies
  set(CMAKE_EXT_DEP_WARNING_GUARD SYSTEM)
endif()

# Initialize a variable to hold all the compiler flags -> exported into global config.h(.in)
if(CMAKE_BUILD_TYPE MATCHES Debug)
  set(ALL_COMPILER_FLAGS "${CMAKE_CXX_FLAGS_DEBUG} ${CMAKE_CXX_FLAGS}")
elseif(CMAKE_BUILD_TYPE MATCHES Release)
  set(ALL_COMPILER_FLAGS "${CMAKE_CXX_FLAGS_RELEASE} ${CMAKE_CXX_FLAGS}")
elseif(CMAKE_BUILD_TYPE MATCHES RelWithAssert)
  set(ALL_COMPILER_FLAGS "${CMAKE_CXX_FLAGS_RELWITHASSERT} ${CMAKE_CXX_FLAGS}")
elseif(CMAKE_BUILD_TYPE MATCHES RelWithDebInfo)
  set(ALL_COMPILER_FLAGS "${CMAKE_CXX_FLAGS_RELWITHDEBINFO} ${CMAKE_CXX_FLAGS}")
elseif(CMAKE_BUILD_TYPE MATCHES MinSizeRel)
  set(ALL_COMPILER_FLAGS "${CMAKE_CXX_FLAGS_MINSIZEREL} ${CMAKE_CXX_FLAGS}")
endif()
# Replace ; with space
string(REPLACE ";" " " ALL_COMPILER_FLAGS "${ALL_COMPILER_FLAGS}")

if(CMAKE_CXX_COMPILER_ID MATCHES ".*Clang")
  if(NOT GR_USE_ADAPTIVE_CPP AND GR4_USE_LIBCXX AND NOT PROJECT_IS_TOP_LEVEL)
    message(
      WARNING
        "GR4_USE_LIBCXX=ON in a sub-project compiles gnuradio4 against libc++; the consumer must select libc++ for its own targets or the two standard libraries will not link."
    )
  endif()
  if(NOT GR_USE_ADAPTIVE_CPP AND GR4_USE_LIBCXX)
    message(STATUS "Using plain Clang – enabling libc++ (GR4_USE_LIBCXX=ON)")
    add_compile_options(-stdlib=libc++ -Wno-unused-command-line-argument)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -stdlib=libc++ -lc++")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -stdlib=libc++ -lc++")
  elseif(NOT GR_USE_ADAPTIVE_CPP)
    message(STATUS "Using plain Clang – using default C++ standard library")
  else()
    message(STATUS "AdaptiveCpp detected – skipping libc++ settings")
  endif()
  if(TIMETRACE)
    add_compile_options(-ftime-trace)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -ftime-trace")
    message(STATUS "Enable TIMETRACE: ${TIMETRACE}")
  endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # GCC's collector lets its heap grow to twice the live data between collections; 50 % lowers template-heavy units' peak
  add_compile_options(--param=ggc-min-expand=50)
  if(ENABLE_TBB)
    message(
      STATUS
        "ENABLE_TBB=ON requires system TBB. Install libtbb-dev/tbb-devel/tbb; use -DENABLE_TBB=OFF to disable the libstdc++ parallel STL backend."
    )
    gr4_resolve_dependency(TBB REQUIRED)
    target_link_libraries(gnuradio-options INTERFACE TBB::tbb)
    set(GR4_PKGCONFIG_EXTRA_LIBS "-ltbb")
  else()
    target_compile_definitions(gnuradio-options INTERFACE _GLIBCXX_USE_TBB_PAR_BACKEND=0)
    string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -D_GLIBCXX_USE_TBB_PAR_BACKEND=0")
  endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "(Clang|GNU)")
  # GCC 15 + full -fsanitize=undefined breaks on consteval/immediate code in ValueHelper (UBSAN_NULL / bounds
  # instrumentation escalates lambdas to immediate functions). Exclude those checks so ADDRESS+UB (and UB alone) remain
  # usable. Keep the string form for the install-consumer smoke flags too.
  set(GR4_UBSAN_EXCLUDE_FLAGS
      "-fno-sanitize=null,bounds,object-size,alignment,vptr,nonnull-attribute,returns-nonnull-attribute")
  if(ADDRESS_SANITIZER AND UB_SANITIZER)
    set(SANITIZER_FLAGS
        -fsanitize=address,undefined
        ${GR4_UBSAN_EXCLUDE_FLAGS}
        -fsanitize-address-use-after-scope
        -fsanitize=leak
        -fno-omit-frame-pointer
        -fstack-protector-strong)
  elseif(ADDRESS_SANITIZER)
    set(SANITIZER_FLAGS
        -fsanitize=address
        -fsanitize-address-use-after-scope
        -fsanitize=leak
        -fno-omit-frame-pointer
        -fstack-protector-strong)
  elseif(UB_SANITIZER)
    set(SANITIZER_FLAGS
        -fsanitize=undefined
        ${GR4_UBSAN_EXCLUDE_FLAGS}
        -fsanitize-address-use-after-scope
        -fsanitize=leak
        -fno-omit-frame-pointer
        -fstack-protector-strong)
  elseif(THREAD_SANITIZER)
    set(SANITIZER_FLAGS -fsanitize=thread)
  endif()

  if(DEFINED SANITIZER_FLAGS)
    add_compile_options(${SANITIZER_FLAGS} -fno-omit-frame-pointer -fstack-protector-strong)
    if(NOT EMSCRIPTEN)
      add_compile_options(${SANITIZER_FLAGS} -fstack-clash-protection)
    endif()
    add_link_options(${SANITIZER_FLAGS})
    message(STATUS "Enabled sanitizer flags: ${SANITIZER_FLAGS}")
  endif()
endif()

# Include What You Use tooling: https://github.com/include-what-you-use/include-what-you-use
find_program(INCLUDE_WHAT_YOU_USE_TOOL_PATH NAMES include-what-you-use iwyu)
if(INCLUDE_WHAT_YOU_USE_TOOL_PATH)
  message(" using 'Include What You Use' path: (${INCLUDE_WHAT_YOU_USE_TOOL_PATH})")
  set_property(GLOBAL PROPERTY CMAKE_CXX_INCLUDE_WHAT_YOU_USE ${INCLUDE_WHAT_YOU_USE_TOOL_PATH})
endif()

set_project_warnings(gnuradio-options)

# WebGPU, Emscripten only: the cache entry is the request, the normal variable of the same name the outcome every
# `if(GR_ENABLE_WEBGPU)` here reads; another project, FetchContent's caller say, sees the request, so
# gr_translate_webgpu_kernels tests GR_WASM2WGSL_EXECUTABLE, set only when WebGPU is on
if(EMSCRIPTEN)
  set(GR_ENABLE_WEBGPU AUTO
      CACHE STRING "serve gpu:webgpu/gpu:swift: AUTO where Tint and a host compiler with #embed are found, ON or OFF")
  set_property(CACHE GR_ENABLE_WEBGPU PROPERTY STRINGS AUTO ON OFF)
elseif(GR_ENABLE_WEBGPU)
  message(WARNING "GR_ENABLE_WEBGPU=${GR_ENABLE_WEBGPU} is ignored: WebGPU is served in Emscripten builds only")
endif()
unset(GR_WASM2WGSL_EXECUTABLE CACHE)
if(EMSCRIPTEN AND GR_ENABLE_WEBGPU)
  set(_webgpu_missing "")
  find_program(GR_TINT_EXECUTABLE tint DOC "Tint, Dawn's WGSL compiler: validates the translated kernels")
  if(NOT GR_TINT_EXECUTABLE)
    string(CONCAT _webgpu_missing "no Tint to validate the translated kernels: put 'tint' on PATH or set "
                  "GR_TINT_EXECUTABLE (docker/Dockerfile builds it from Dawn)")
  else()
    # the kernel translator runs on the build host after each link, so it is built with a native compiler, the one
    # blocklib_generator's parser tool uses; its legacy spelling is what CI passes
    set(_wasm2wgsl_build_dir "${PROJECT_BINARY_DIR}/wasm2wgsl_build")
    set(_wasm2wgsl_cmake_args
        -S
        ${PROJECT_SOURCE_DIR}/core/tools/wasm2wgsl
        -B
        ${_wasm2wgsl_build_dir}
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_TOOLCHAIN_FILE=
        -UCMAKE_SYSROOT
        -UCMAKE_C_COMPILER_TARGET
        -UCMAKE_CXX_COMPILER_TARGET)
    set(_host_cxx ${GNURADIO_PARSE_REGISTRATIONS_TOOL_CXX_COMPILER})
    if(NOT _host_cxx)
      set(_host_cxx ${GNURADIO_PARSE_REGISTRATIONS_TOOL_CXX_COMPLILER})
    endif()
    if(_host_cxx)
      list(APPEND _wasm2wgsl_cmake_args -DCMAKE_CXX_COMPILER=${_host_cxx})
    endif()
    set(_wasm2wgsl_env_cmd
        ${CMAKE_COMMAND}
        -E
        env
        --unset=CXX
        --unset=CC
        --unset=CXXFLAGS
        --unset=CFLAGS
        --unset=LDFLAGS
        --unset=CPPFLAGS
        --unset=CMAKE_TOOLCHAIN_FILE)
    # configured on every run: CMake starts the sub-build afresh when the named host compiler changed
    execute_process(COMMAND ${_wasm2wgsl_env_cmd} ${CMAKE_COMMAND} ${_wasm2wgsl_cmake_args} RESULT_VARIABLE _result
                    OUTPUT_VARIABLE _output ERROR_VARIABLE _error)
    if(_result EQUAL 0)
      execute_process(COMMAND ${_wasm2wgsl_env_cmd} ${CMAKE_COMMAND} --build ${_wasm2wgsl_build_dir}
                      RESULT_VARIABLE _result OUTPUT_VARIABLE _output ERROR_VARIABLE _error)
    endif()
    if(NOT _result EQUAL 0)
      string(
        CONCAT _webgpu_missing "wasm2wgsl, the build-host kernel translator, did not build: it needs a host C++ "
               "compiler with #embed (GCC 15+, Clang 19+), named by GNURADIO_PARSE_REGISTRATIONS_TOOL_CXX_COMPILER")
      set(_webgpu_detail "${_error} ${_output}")
    endif()
  endif()
  string(TOUPPER "${GR_ENABLE_WEBGPU}" _webgpu_request)
  if(_webgpu_missing STREQUAL "")
    set(GR_ENABLE_WEBGPU ON)
    set(GR_WASM2WGSL_EXECUTABLE "${_wasm2wgsl_build_dir}/wasm2wgsl" CACHE INTERNAL
                                                                          "build-host WebGPU kernel translator")
    # built while configuring, so an edit to its sources (C++, CMake or the embedded WGSL) configures again
    file(GLOB _wasm2wgsl_sources ${PROJECT_SOURCE_DIR}/core/tools/wasm2wgsl/*)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_wasm2wgsl_sources})
    # GR4's own executables: the browser main thread owns the GPUDevice and must stay free to settle its promises, so
    # main runs on a pthread, and the runtime exits once it returns (else node never exits). An application whose main
    # loop returns to the event loop every frame (SDL, emscripten_set_main_loop) needs neither.
    add_link_options("SHELL:-s PROXY_TO_PTHREAD=1" "SHELL:-s EXIT_RUNTIME=1")
  elseif(_webgpu_request STREQUAL "AUTO")
    message(STATUS "WebGPU off: ${_webgpu_missing}")
    set(GR_ENABLE_WEBGPU OFF)
  else()
    message(FATAL_ERROR "GR_ENABLE_WEBGPU=${GR_ENABLE_WEBGPU}: ${_webgpu_missing}\n${_webgpu_detail}")
  endif()
else()
  set(GR_ENABLE_WEBGPU OFF)
endif()

if(EMSCRIPTEN)
  set(CMAKE_EXECUTABLE_SUFFIX ".js")
  add_compile_options(-fexceptions -pthread -g)
  add_link_options(
    "SHELL:-s ALLOW_MEMORY_GROWTH=1"
    "SHELL:-s ASSERTIONS=1"
    "SHELL:-s INITIAL_MEMORY=256MB"
    "SHELL:-s STACK_SIZE=4194304"
    # "SHELL:-s SAFE_HEAP=1" # additional for debug "SHELL:-s ASSERTIONS=2" # additional for debug "SHELL:-s
    # STACK_OVERFLOW_CHECK=2" # additional for debug "SHELL:-g" # additional for debug "SHELL:-gsource-map" # additional
    # for debug "SHELL:--profiling-funcs" # additional for debug "SHELL:--emit-symbol-map" # additional for debug
    -fexceptions
    -pthread
    "SHELL:-s PTHREAD_POOL_SIZE=${GR_MAX_WASM_THREAD_COUNT}"
    "SHELL:-s PTHREAD_POOL_SIZE_STRICT=2"
    "SHELL:-s FETCH=1"
    "SHELL:-s WASM=1" # output as web-assembly
    "SHELL:-s EXPORTED_RUNTIME_METHODS=['ccall']"
    "SHELL:-s ENVIRONMENT=web,worker,node"
    "SHELL:--pre-js ${PROJECT_SOURCE_DIR}/core/src/BlockingNodeStdio.js")

  # Exclusive WASM packages: plugins (GR4_DYNAMIC_MODULES=ON)  → SIDE_MODULE *Plugin.wasm only static
  # (GR4_DYNAMIC_MODULES=OFF) → Gr*Blocks*.a only (SHARED collapses to .a)
  if(GR4_DYNAMIC_MODULES)
    set_property(GLOBAL PROPERTY TARGET_SUPPORTS_SHARED_LIBS TRUE)
    set(CMAKE_SHARED_LIBRARY_PREFIX "lib")
    set(CMAKE_SHARED_LIBRARY_SUFFIX ".wasm")
    set(CMAKE_SHARED_LIBRARY_SONAME_C_FLAG "")
    set(CMAKE_SHARED_LIBRARY_SONAME_CXX_FLAG "")
    set(CMAKE_SHARED_LIBRARY_CREATE_C_FLAGS "-sSIDE_MODULE=2")
    set(CMAKE_SHARED_LIBRARY_CREATE_CXX_FLAGS "-sSIDE_MODULE=2")
    set(CMAKE_C_CREATE_SHARED_LIBRARY
        "<CMAKE_C_COMPILER> <CMAKE_SHARED_LIBRARY_C_FLAGS> <LANGUAGE_COMPILE_FLAGS> <LINK_FLAGS> <CMAKE_SHARED_LIBRARY_CREATE_C_FLAGS> -o <TARGET> <OBJECTS> <LINK_LIBRARIES>"
    )
    set(CMAKE_CXX_CREATE_SHARED_LIBRARY
        "<CMAKE_CXX_COMPILER> <CMAKE_SHARED_LIBRARY_CXX_FLAGS> <LANGUAGE_COMPILE_FLAGS> <LINK_FLAGS> <CMAKE_SHARED_LIBRARY_CREATE_CXX_FLAGS> -o <TARGET> <OBJECTS> <LINK_LIBRARIES>"
    )
    set_property(GLOBAL PROPERTY GR_EMSCRIPTEN_SIDE_MODULE_READY TRUE)
    message(STATUS "Emscripten package mode: SIDE_MODULE plugins only")
  else()
    message(STATUS "Emscripten package mode: static Gr*Blocks*.a only")
  endif()
endif()

# include header-only libraries that have been inlined to simplify builds w/o requiring access to the internet
if(NOT (TARGET magic_enum))
  add_library(magic_enum INTERFACE)
  add_library(gnuradio4::magic_enum ALIAS magic_enum)
  target_include_directories(
    magic_enum ${CMAKE_EXT_DEP_WARNING_GUARD} INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/magic_enum/>
                                                        $<INSTALL_INTERFACE:include>)

  set(magic_enum_public_headers third_party/magic_enum/magic_enum.hpp third_party/magic_enum/magic_enum_utility.hpp)
  set_target_properties(magic_enum PROPERTIES PUBLIC_HEADER "${magic_enum_public_headers}")
  install(TARGETS magic_enum EXPORT gnuradio4Targets PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

# include exprtk header-only libraries available as a statically linked library to simplify/speed-up builds
add_library(
  exprtk STATIC "${CMAKE_CURRENT_SOURCE_DIR}/third_party/exprtk.hpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/third_party/exprtk.cpp" # dummy source file
)
add_library(gnuradio4::exprtk ALIAS exprtk)
target_include_directories(exprtk PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party>
                                         $<INSTALL_INTERFACE:include>)
if(EMSCRIPTEN)
  target_compile_options(exprtk PRIVATE -O1 -g0)
else()
  target_compile_options(exprtk PRIVATE -O1 -g0 -fvisibility=hidden)
endif()
set_source_files_properties(third_party/exprtk.cpp PROPERTIES COMPILE_OPTIONS "-fvisibility=hidden")
# emitted by the middle end inside exprtk, after system-header attribution is lost, so -isystem cannot silence it
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(exprtk INTERFACE -Wno-null-dereference)
endif()
install(TARGETS exprtk EXPORT gnuradio4Targets)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/exprtk.hpp" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
# include exprtk header-only - END

# All external dependencies are declared centrally in cmake/Dependencies.cmake (already included). Resolution is
# mode-driven (system | fetch | system-or-fetch); subdirectories that own optional features call
# gr4_resolve_dependency() locally and self-skip when the dep is unavailable.

gr4_declare_dependency(
  NAME ut
  FIND_PACKAGE_NAME ut
  FETCH_GIT https://github.com/boost-ext/ut.git
  FETCH_TAG 53e17f25119598c6458d30351b260193096ba67e
  FETCH_VARIABLES BOOST_UT_DISABLE_MODULE=ON
  TYPE OPTIONAL
  DESCRIPTION "Boost.UT C++20 unit-test framework"
  PURPOSE "GR4 unit tests and benchmarks (ENABLE_TESTING/ENABLE_BENCHMARKS)"
  URL "https://github.com/boost-ext/ut")

gr4_declare_dependency(
  NAME vir-simd
  FIND_PACKAGE_NAME vir-simd
  FIND_PACKAGE_ARGS CONFIG
  FIND_PACKAGE_TARGETS vir-simd::vir-simd
  FETCH_GIT https://github.com/mattkretz/vir-simd.git
  FETCH_TAG v0.4.4
  TYPE REQUIRED
  DESCRIPTION "C++ SIMD wrapper / std::simd shim"
  PURPOSE "core SIMD operations across all GR4 modules"
  URL "https://github.com/mattkretz/vir-simd")

gr4_declare_dependency(
  NAME cpp-httplib
  FIND_PACKAGE_NAME httplib
  FETCH_GIT https://github.com/yhirose/cpp-httplib.git
  FETCH_TAG v0.18.1
  TYPE OPTIONAL
  DESCRIPTION "Header-only HTTP client/server"
  PURPOSE "HTTP-based unit tests (ENABLE_TESTING)"
  URL "https://github.com/yhirose/cpp-httplib")

if(NOT EMSCRIPTEN)
  gr4_declare_dependency(
    NAME libsoundio
    FIND_PACKAGE_NAME LibSoundIo
    FIND_PACKAGE_TARGETS libsoundio_static
    FETCH_GIT https://github.com/andrewrk/libsoundio.git
    FETCH_TAG 49a1f78b50eb0f5a49d096786a95a93874a2592a
    FETCH_PATCH_COMMAND
      git
      apply
      --ignore-space-change
      --ignore-whitespace
      "${CMAKE_CURRENT_SOURCE_DIR}/patches/libsoundio-cmake4.diff"
      ||
      true
    FETCH_VARIABLES
      BUILD_STATIC_LIBS=ON
      BUILD_DYNAMIC_LIBS=OFF
      BUILD_EXAMPLE_PROGRAMS=OFF
      BUILD_TESTS=OFF
      ENABLE_JACK=OFF
    TYPE OPTIONAL
    DESCRIPTION "Cross-platform audio I/O"
    PURPOSE "blocks/audio source/sink (system shared lib via cmake/FindLibSoundIo.cmake, or patched fetch)"
    URL "http://libsound.io")

  # cpr is fetch-only by deliberate choice: upstream cprConfigVersion.cmake uses ExactVersion policy, so a system
  # minimum-version probe rejects newer-and-thus-safe installs too; Debian/Ubuntu still ship pre-1.12.0 cpr (no
  # cpr::BodyView, used in algorithm/fileio/FileIo.hpp); and we patch cpr on the fetch path (see FETCH_PATCH_COMMAND)
  # plus force ABI-shared to avoid ODR violations across plugin shared libraries, neither of which a system build is
  # guaranteed to match.
  gr4_declare_dependency(
    NAME cpr
    FIND_PACKAGE_NAME cpr
    FIND_PACKAGE_ARGS CONFIG
    FIND_PACKAGE_TARGETS cpr::cpr
    MODES fetch
    FETCH_GIT https://github.com/libcpr/cpr.git
    FETCH_TAG 1.14.1
    FETCH_PATCH_COMMAND
      git
      apply
      --ignore-space-change
      --ignore-whitespace
      "${CMAKE_CURRENT_SOURCE_DIR}/patches/cpr-disable-std-fs-test.diff"
      "${CMAKE_CURRENT_SOURCE_DIR}/patches/cpr-throw-ifdef-cppexceptions.diff"
      ||
      true
    FETCH_VARIABLES CPR_USE_SYSTEM_CURL=ON
    FETCH_INCLUDE_IN_ALL ON
    TYPE OPTIONAL
    DESCRIPTION "C++ HTTP/REST client (libcurl wrapper)"
    PURPOSE
      "native HTTP(S) for gnuradio-algorithm fileio; patched + ABI-shared (fetch-only); emits its own cprConfig for downstream find_dependency"
    URL "https://github.com/libcpr/cpr")

  gr4_declare_dependency(
    NAME SoapySDR
    FIND_PACKAGE_NAME SoapySDR
    FIND_PACKAGE_ARGS CONFIG
    FIND_PACKAGE_TARGETS SoapySDR
    MODES system
    TYPE OPTIONAL
    DESCRIPTION "SDR hardware abstraction"
    PURPOSE "blocks/sdr (system version may be incompatible with libc++)"
    URL "https://github.com/pothosware/SoapySDR")
endif()

# vir-simd is pulled in by every module — resolve here so vir-simd_SOURCE_DIR is known when we wrap it as gnuradio4::vir
# below.
gr4_resolve_dependency(vir-simd REQUIRED)

# ut is consumed by tests AND benchmarks (also by the public meta/UnitTestHelper.hpp and bench/benchmark.hpp
# infrastructure headers). Resolve here so the Emscripten fix-up below can patch its compile/link options before any
# consumer pulls it in.
if(ENABLE_TESTING OR ENABLE_BENCHMARKS)
  gr4_resolve_dependency(ut)

  # ut.hpp is third-party and cannot be fixed here, so it is consumed as SYSTEM regardless of
  # DISABLE_EXTERNAL_DEPS_WARNINGS -- a dependency must not break our -Werror build.
  if(TARGET ut)
    get_target_property(_ut_incs ut INTERFACE_INCLUDE_DIRECTORIES)
    if(_ut_incs)
      set_target_properties(ut PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_ut_incs}")
    endif()
    # emitted by the middle end, after system-header attribution is lost, so -isystem cannot silence it; scoped to ut's
    # consumers so library code keeps the warning
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(ut INTERFACE -Wno-null-dereference)
    endif()
  endif()

  if(EMSCRIPTEN AND TARGET ut)
    # Boost.UT upstream adds -fwasm-exceptions which conflicts with our -fexceptions (JS exceptions). JS-based
    # exceptions are required for Asyncify compatibility.
    get_target_property(_ut_copts ut INTERFACE_COMPILE_OPTIONS)
    get_target_property(_ut_lopts ut INTERFACE_LINK_OPTIONS)
    if(_ut_copts)
      list(REMOVE_ITEM _ut_copts -fwasm-exceptions)
      list(APPEND _ut_copts -fexceptions)
      set_target_properties(ut PROPERTIES INTERFACE_COMPILE_OPTIONS "${_ut_copts}")
    endif()
    if(_ut_lopts)
      list(REMOVE_ITEM _ut_lopts -fwasm-exceptions)
      list(APPEND _ut_lopts -fexceptions)
      set_target_properties(ut PROPERTIES INTERFACE_LINK_OPTIONS "${_ut_lopts}")
    endif()
  endif()
endif()

# cpp-httplib is purely test-only (mock HTTP servers / clients in qa_*.cpp).
if(ENABLE_TESTING)
  # a system httplib is typically built against libstdc++; linking it into a libc++ build mismatches the std:: ABI
  # (undefined httplib symbols at link, runtime corruption), so build it from source when using libc++.
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND GR4_USE_LIBCXX AND NOT DEFINED GR4_DEP_CPP-HTTPLIB_MODE)
    set(GR4_DEP_CPP-HTTPLIB_MODE fetch)
  endif()
  gr4_resolve_dependency(cpp-httplib)
  if(NOT GR_ENABLE_EXCEPTIONS)
    get_target_property(_httplibTarget httplib::httplib ALIASED_TARGET)
    if(NOT _httplibTarget)
      set(_httplibTarget httplib::httplib)
    endif()
    set_property(TARGET ${_httplibTarget} APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS CPPHTTPLIB_NO_EXCEPTIONS)
  endif()
endif()

# vir-simd → gnuradio4::vir: stable internal alias regardless of which path satisfied the dep. When fetched: install the
# headers as part of the GR4 install so downstream consumers don't need vir-simd separately. When found via
# find_package: link the system imported target and let the Config template emit find_dependency(vir-simd) for
# downstreams.
add_library(vir INTERFACE)
add_library(gnuradio4::vir ALIAS vir)
if(TARGET vir-simd::vir-simd)
  set(GR4_VIR_SIMD_SYSTEM TRUE)
  target_link_libraries(vir INTERFACE vir-simd::vir-simd)
elseif(DEFINED vir-simd_SOURCE_DIR)
  set(GR4_VIR_SIMD_SYSTEM FALSE)
  target_include_directories(vir SYSTEM INTERFACE $<BUILD_INTERFACE:${vir-simd_SOURCE_DIR}/>
                                                  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  install(DIRECTORY ${vir-simd_SOURCE_DIR}/vir DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
else()
  message(FATAL_ERROR "gr4 dep 'vir-simd': neither system imported target nor fetched source available")
endif()
install(TARGETS vir EXPORT gnuradio4Targets)

# the script configure won't run on win32 without asking bash to do it
if(WIN32)
  set(BASH "bash.exe")
else()
  set(BASH "")
endif()

# check for CPython and Numpy dependencies (Python integration is optional — only enables `setup_test()` linking and the
# NumPy Python check below).
find_package(Python3 3.12 COMPONENTS Interpreter Development NumPy)

set(PYTHON_AVAILABLE OFF)
if(Python3_FOUND AND NOT EMSCRIPTEN AND GR_ENABLE_EXCEPTIONS)
  execute_process(COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNumPy.py"
                  RESULT_VARIABLE NUMPY_NOT_FOUND OUTPUT_VARIABLE NUMPY_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)

  # If NumPy is found, set PYTHON_AVAILABLE to ON
  if(NOT NUMPY_NOT_FOUND)
    set(PYTHON_AVAILABLE ON)
    message(STATUS "Using Python Include Dirs: ${Python3_INCLUDE_DIRS} and ${NUMPY_INCLUDE_DIR}")
  else()
    message(STATUS "Python and Numpy Include headers not found!!")
  endif()
endif()

if(ENABLE_BENCHMARKS AND NOT GR_ENABLE_EXCEPTIONS)
  message(STATUS "ENABLE_BENCHMARKS set to OFF: the benchmark harness reports through exceptions")
  set(ENABLE_BENCHMARKS OFF)
endif()

add_subdirectory(bench) # custom ut addon for microbenchmarking

add_subdirectory(core)
add_subdirectory(meta)
add_subdirectory(algorithm)
add_subdirectory(blocks)

option(GR_BUILD_DEVTOOLS "Build devtools/code-metrics and devtools/naming-check (needs libclang 20 or later)" OFF)
if(GR_BUILD_DEVTOOLS AND NOT EMSCRIPTEN)
  add_subdirectory(devtools)
endif()

# Manifest of SIDE_MODULE plugin basenames for Emscripten hosts (plugin loading / packaging).
if(EMSCRIPTEN AND GR4_DYNAMIC_MODULES)
  get_property(_gr4_wasm_plugin_files GLOBAL PROPERTY GR4_WASM_PLUGIN_FILES)
  if(_gr4_wasm_plugin_files)
    set(_gr4_wasm_plugins_txt "${CMAKE_CURRENT_BINARY_DIR}/wasm_plugins.txt")
    string(REPLACE ";" "\n" _gr4_wasm_plugins_body "${_gr4_wasm_plugin_files}")
    file(WRITE "${_gr4_wasm_plugins_txt}" "${_gr4_wasm_plugins_body}\n")
    install(FILES "${_gr4_wasm_plugins_txt}" DESTINATION "${CMAKE_INSTALL_DATADIR}/gnuradio4")
  endif()
endif()

if(ENABLE_TESTING AND (UNIX OR APPLE OR WIN32) AND ENABLE_COVERAGE)
  message("Coverage reporting enabled")
  include(cmake/CodeCoverage.cmake) # https://github.com/bilke/cmake-modules/blob/master/CodeCoverage.cmake #
  # (License: BSL-1.0)
  target_compile_options(
    gnuradio-options INTERFACE --coverage -Og -g1 -gz # -gdwarf-2 -gstrict-dwarf -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0
  ) # fortify_source is not possible without optimization
  target_link_libraries(gnuradio-options INTERFACE --coverage)
  append_coverage_compiler_flags()
  set(GCOVR_ADDITIONAL_ARGS "--merge-mode-functions=merge-use-line-min"
                            "--gcov-ignore-parse-errors=negative_hits.warn_once_per_file")
  setup_target_for_coverage_gcovr_xml(
    NAME
    coverage
    EXECUTABLE
    ctest
    EXECUTABLE_ARGS
    "--output-on-failure"
    DEPENDENCIES
    qa_buffer
    qa_DataSink
    qa_DynamicPort
    qa_DynamicBlock
    qa_UnmanagedSubGraph
    qa_ManagedSubGraph
    qa_filter
    qa_Settings
    qa_Tags
    qa_Scheduler
    qa_thread_pool
    qa_thread_affinity
    qa_YamlPmt
    EXCLUDE
    "$CMAKE_BUILD_DIR/*")
  setup_target_for_coverage_gcovr_html(
    NAME
    coverage_html
    EXECUTABLE
    ctest
    EXECUTABLE_ARGS
    "--output-on-failure"
    DEPENDENCIES
    qa_buffer
    qa_DataSink
    qa_DynamicPort
    qa_DynamicBlock
    qa_UnmanagedSubGraph
    qa_ManagedSubGraph
    qa_filter
    qa_Settings
    qa_Tags
    qa_Scheduler
    qa_thread_pool
    qa_thread_affinity
    qa_YamlPmt
    EXCLUDE
    "$CMAKE_BUILD_DIR/*")
endif()

# Configure and install the pkg-config file TODO: This should become more granular - .pc for each in-tree module
if(GR_HTTP_ENABLED)
  string(APPEND GR4_PKGCONFIG_EXTRA_CFLAGS " -DGR_HTTP_ENABLED=1")
endif()
configure_file(cmake/gnuradio4.pc.in ${CMAKE_CURRENT_BINARY_DIR}/gnuradio4.pc @ONLY)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/gnuradio4.pc DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig # Standard location
        # for .pc files
)

set(GR_CMAKECONFIG_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/gnuradio4")

# Capture which optional system deps were actually consumed; gnuradio4Config.cmake.in uses these flags to emit
# conditional find_dependency() calls without leaking the build-time fetch policy to consumers.
get_property(GR4_HAS_SOAPYSDR GLOBAL PROPERTY GR4_HAS_SOAPYSDR)
if(NOT GR4_HAS_SOAPYSDR)
  set(GR4_HAS_SOAPYSDR FALSE)
endif()
get_property(GR4_HAS_SYSTEM_LIBSOUNDIO GLOBAL PROPERTY GR4_HAS_SYSTEM_LIBSOUNDIO)
if(NOT GR4_HAS_SYSTEM_LIBSOUNDIO)
  set(GR4_HAS_SYSTEM_LIBSOUNDIO FALSE)
endif()

configure_package_config_file(cmake/gnuradio4Config.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/gnuradio4Config.cmake"
                              INSTALL_DESTINATION "${GR_CMAKECONFIG_INSTALL_DIR}")

write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/gnuradio4ConfigVersion.cmake" VERSION "${GR4_PKG_VERSION}"
                                 COMPATIBILITY SameMajorVersion)

install(EXPORT gnuradio4Targets FILE gnuradio4Targets.cmake NAMESPACE gnuradio4::
        DESTINATION "${GR_CMAKECONFIG_INSTALL_DIR}")

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/gnuradio4Config.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/gnuradio4ConfigVersion.cmake" DESTINATION "${GR_CMAKECONFIG_INSTALL_DIR}")
install(FILES cmake/WebGpuKernels.cmake DESTINATION "${GR_CMAKECONFIG_INSTALL_DIR}")

# When gnuradio4 was built against a system libsoundio, downstream consumers need our Find module so
# find_dependency(LibSoundIo) (in the Config template) can re-locate the IMPORTED target on their side.
if(GR4_HAS_SYSTEM_LIBSOUNDIO)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindLibSoundIo.cmake" DESTINATION "${GR_CMAKECONFIG_INSTALL_DIR}")
endif()

# End-to-end out-of-tree smoke test: install GR4 to a throw-away prefix and run a clean `find_package(gnuradio4)` from a
# tiny consumer project. Catches broken Config templates, missing transitive find_dependency() calls, and
# fetched-but-not-installed deps. Sanitizer and libc++ flags from the parent build are forwarded to the consumer's
# configure so its tiny executable can link against a static archive built with those instrumentation/stdlib choices —
# any real downstream of a sanitized or libc++-linked install would need the same flags too.
option(GR4_ENABLE_INSTALL_SMOKE_TEST "Add a CTest exercising the install + downstream find_package round-trip" ON)
set(_gr4SmokeFlags "")
if(ADDRESS_SANITIZER AND UB_SANITIZER)
  string(APPEND _gr4SmokeFlags " -fsanitize=address,undefined ${GR4_UBSAN_EXCLUDE_FLAGS}")
elseif(ADDRESS_SANITIZER)
  string(APPEND _gr4SmokeFlags " -fsanitize=address")
elseif(UB_SANITIZER)
  string(APPEND _gr4SmokeFlags " -fsanitize=undefined ${GR4_UBSAN_EXCLUDE_FLAGS}")
elseif(THREAD_SANITIZER)
  string(APPEND _gr4SmokeFlags " -fsanitize=thread")
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES ".*Clang" AND NOT GR_USE_ADAPTIVE_CPP AND GR4_USE_LIBCXX)
  string(APPEND _gr4SmokeFlags " -stdlib=libc++")
endif()
string(STRIP "${_gr4SmokeFlags}" _gr4SmokeFlags)
if(ENABLE_TESTING AND GR_TOPLEVEL_PROJECT AND GR4_ENABLE_INSTALL_SMOKE_TEST AND NOT EMSCRIPTEN)
  add_test(
    NAME install_consumer_smoke
    COMMAND
      ${CMAKE_COMMAND} "-DGR4_BUILD_DIR=${CMAKE_BINARY_DIR}"
      "-DGR4_CONSUMER_SRC=${CMAKE_CURRENT_SOURCE_DIR}/cmake/install-consumer"
      "-DGR4_TEST_PREFIX=${CMAKE_BINARY_DIR}/install_consumer_smoke" "-DGR4_GENERATOR=${CMAKE_GENERATOR}"
      "-DGR4_BUILD_TYPE=${CMAKE_BUILD_TYPE}" "-DGR4_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DGR4_EXTRA_FLAGS=${_gr4SmokeFlags}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/install_consumer_smoke.cmake")
  set_tests_properties(install_consumer_smoke PROPERTIES LABELS "install-smoke")
endif()

# dependency status (system / fetch / not-found) via FeatureSummary
gr4_dependency_summary()

# print effective options
message(STATUS "================================================")
message(STATUS "GR4 build configuration")
message(STATUS "------------------------------------------------")
message(STATUS "GR_TOPLEVEL_PROJECT          : ${GR_TOPLEVEL_PROJECT}")
message(STATUS "GR_DEPENDENCY_MODE           : ${GR4_DEPENDENCY_MODE}")
message(STATUS "GR4_DYNAMIC_MODULES         : ${GR4_DYNAMIC_MODULES}")
message(STATUS "USE_CCACHE                   : ${USE_CCACHE}")
message(STATUS "WARNINGS_AS_ERRORS           : ${WARNINGS_AS_ERRORS}")
message(STATUS "TIMETRACE                    : ${TIMETRACE}")
message(STATUS "ADDRESS_SANITIZER            : ${ADDRESS_SANITIZER}")
message(STATUS "UB_SANITIZER                 : ${UB_SANITIZER}")
message(STATUS "THREAD_SANITIZER             : ${THREAD_SANITIZER}")
message(STATUS "ENABLE_TBB                   : ${ENABLE_TBB}")
message(STATUS "ENABLE_EXAMPLES              : ${ENABLE_EXAMPLES}")
message(STATUS "ENABLE_TESTING               : ${ENABLE_TESTING}")
message(STATUS "ENABLE_BENCHMARKS            : ${ENABLE_BENCHMARKS}")
message(STATUS "ENABLE_COVERAGE              : ${ENABLE_COVERAGE}")
message(STATUS "GR_MAX_WASM_THREAD_COUNT     : ${GR_MAX_WASM_THREAD_COUNT}")
message(STATUS "GR_ENABLE_HTTP               : ${GR_ENABLE_HTTP}")
message(STATUS "GR_ENABLE_WEBGPU             : ${GR_ENABLE_WEBGPU}")
message(STATUS "------------------------------------------------")

string(TOUPPER "${CMAKE_BUILD_TYPE}" _BT)
set(_config_cxx_flags "${CMAKE_CXX_FLAGS_${_BT}}")
set(_config_link_flags "${CMAKE_EXE_LINKER_FLAGS_${_BT}}")
set(_base_cxx_flags "${CMAKE_CXX_FLAGS}")
set(_base_link_flags "${CMAKE_EXE_LINKER_FLAGS}")
get_directory_property(_dir_compile_opts COMPILE_OPTIONS)
get_directory_property(_dir_link_opts LINK_OPTIONS)
get_target_property(_t_copts gnuradio-options INTERFACE_COMPILE_OPTIONS)
get_target_property(_t_lopts gnuradio-options INTERFACE_LINK_OPTIONS)
if(_t_lopts STREQUAL "_t_lopts-NOTFOUND")
  unset(_t_lopts)
endif()

string(
  JOIN
  " "
  _final_compile_opts
  ${_base_cxx_flags}
  ${_config_cxx_flags}
  ${_dir_compile_opts}
  ${_t_copts})
string(
  JOIN
  " "
  _final_link_opts
  ${_base_link_flags}
  ${_config_link_flags}
  ${_dir_link_opts}
  ${_t_lopts})

message(STATUS "Effective compiler flags : ${_final_compile_opts}")
message(STATUS "Effective linker flags   : ${_final_link_opts}")
message(STATUS "------------------------------------------------")
message(STATUS "Toolchain details")
message(STATUS "------------------------------------------------")
message(STATUS "C++ compiler ID          : ${CMAKE_CXX_COMPILER_ID}")
message(STATUS "GR_USE_ADAPTIVE_CPP?     : ${GR_USE_ADAPTIVE_CPP}")
message(STATUS "C++ compiler path        : ${CMAKE_CXX_COMPILER}")
message(STATUS "C++ compiler version     : ${CMAKE_CXX_COMPILER_VERSION}")
string(REGEX MATCH "-fuse-ld=([a-zA-Z0-9._-]+)" _linker_backend "${_final_link_opts}")
if(_linker_backend MATCHES "-fuse-ld=([a-zA-Z0-9._-]+)")
  set(_detected_linker "${CMAKE_CXX_COMPILER} with ${CMAKE_MATCH_1}")
else()
  set(_detected_linker "${CMAKE_LINKER} (default/provided linker)")
endif()
message(STATUS "Linker                   : ${_detected_linker}")

if(CCACHE_PROGRAM)
  execute_process(COMMAND ${CCACHE_PROGRAM} --version OUTPUT_VARIABLE CCACHE_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE
                                                                                     ERROR_QUIET)
  string(REGEX MATCH "[^\n]*" CCACHE_VERSION_LINE "${CCACHE_VERSION}")
  message(STATUS "ccache                   : ${CCACHE_VERSION_LINE}")
else()
  message(STATUS "ccache                   : not found or disabled")
endif()

message(STATUS "================================================")

include(cmake/CPackConfig.cmake)
