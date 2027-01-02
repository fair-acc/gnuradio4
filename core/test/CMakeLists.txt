set(TESTS_BINARY_PATH ${CMAKE_CURRENT_BINARY_DIR})
set(TESTS_SOURCE_PATH ${CMAKE_CURRENT_SOURCE_DIR})

configure_file(build_configure.hpp.in build_configure.hpp @ONLY)

# runs the Emscripten page PAGE, from this directory or devtools/browser, in headless Chrome (exit 77: no browser)
function(add_browser_test TEST_NAME PAGE)
  if(EMSCRIPTEN)
    add_test(NAME ${TEST_NAME}
             COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} ${PROJECT_SOURCE_DIR}/devtools/browser/run_wasm_test.mjs
                     ${CMAKE_CURRENT_BINARY_DIR} "${PAGE}")
    set_tests_properties(${TEST_NAME} PROPERTIES LABELS browser SKIP_RETURN_CODE 77)
    # every test a browser runs carries its translated WebGPU kernels; the page names the executable as ?test=
    string(REGEX MATCH "test=([A-Za-z0-9_]+)" _page_test "${PAGE}")
    if(_page_test AND TARGET ${CMAKE_MATCH_1})
      gr_translate_webgpu_kernels(${CMAKE_MATCH_1})
    endif()
  endif()
endfunction()

function(setup_test_no_asan TEST_NAME)
  target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_BINARY_DIR}/include ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(
    ${TEST_NAME}
    PRIVATE gnuradio-options
            gnuradio-core
            gnuradio-blocklib-core
            gr-basic
            gr-fileio
            gr-math
            gr-testing
            gr-basic
            gr-filter
            ut)
  add_test(NAME ${TEST_NAME} COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME})
  add_browser_test(${TEST_NAME}_browser "wasm_test.html?test=${TEST_NAME}")
endfunction()

function(setup_test TEST_NAME)
  if(PYTHON_AVAILABLE)
    target_include_directories(${TEST_NAME} PRIVATE ${Python3_INCLUDE_DIRS} ${NUMPY_INCLUDE_DIR})
    target_link_libraries(${TEST_NAME} PRIVATE ${Python3_LIBRARIES})
  endif()

  setup_test_no_asan(${TEST_NAME})
endfunction()

function(add_ut_test TEST_NAME)
  add_executable(${TEST_NAME} ${TEST_NAME}.cpp)
  setup_test(${TEST_NAME})
  get_property(_env GLOBAL PROPERTY _GR_TEST_ENV)
  if(_env)
    set_tests_properties(${TEST_NAME} PROPERTIES ENVIRONMENT "${_env}")
  endif()
  target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR})
endfunction()

function(add_app_test TEST_NAME)
  add_executable(${TEST_NAME} ${TEST_NAME}.cpp)
  setup_test(${TEST_NAME})
  target_link_libraries(${TEST_NAME} PRIVATE gnuradio-core gnuradio-blocklib-core gnuradio-plugin)
  add_dependencies(
    ${TEST_NAME}
    GoodBasePlugin
    good_math_plugin
    good_conversion_plugin
    bad_plugin)
endfunction()

if(GR_ENABLE_CUDA)
  add_ut_test(qa_DeviceContextCuda)
  target_link_libraries(qa_DeviceContextCuda PRIVATE CUDA::cudart)
  target_compile_definitions(qa_DeviceContextCuda PRIVATE GR_ENABLE_CUDA=1)
endif()

if(GR_ENABLE_ROCM)
  add_ut_test(qa_DeviceContextRocm)
  target_link_libraries(qa_DeviceContextRocm PRIVATE hip::host)
  target_compile_definitions(qa_DeviceContextRocm PRIVATE GR_ENABLE_ROCM=1)
endif()

add_ut_test(qa_buffer)
add_ut_test(qa_ByteRingBuffer)
add_ut_test(qa_ChunkPool)
add_ut_test(qa_ChunkBuffer)
add_ut_test(qa_AtomicBitset)
add_ut_test(qa_AtomicRef)
add_ut_test(qa_CRC)
add_ut_test(qa_Compression)
add_ut_test(qa_WireFormat)
add_ut_test(qa_Value)
add_ut_test(qa_ModuleDescriptor)
add_custom_command(
  OUTPUT ${CMAKE_BINARY_DIR}/include/gnuradio-4.0/AbiHeadersHashFixture.hpp
  COMMAND
    ${CMAKE_COMMAND} -DROOT=${CMAKE_CURRENT_SOURCE_DIR}/assets/abi_hash -DDIRS=. -DMACRO=GR4_ABI_FIXTURE_FIELD
    -DOUTPUT=${CMAKE_BINARY_DIR}/include/gnuradio-4.0/AbiHeadersHashFixture.hpp -P
    ${PROJECT_SOURCE_DIR}/cmake/AbiHeadersHash.cmake
  DEPENDS assets/abi_hash/a.hpp assets/abi_hash/sub/b.hpp ${PROJECT_SOURCE_DIR}/cmake/AbiHeadersHash.cmake)
add_custom_target(qa_ModuleDescriptor_fixture
                  DEPENDS ${CMAKE_BINARY_DIR}/include/gnuradio-4.0/AbiHeadersHashFixture.hpp)
add_dependencies(qa_ModuleDescriptor qa_ModuleDescriptor_fixture)
add_ut_test(qa_BlockRegistry)
add_ut_test(qa_ValueHelper)
add_ut_test(qa_ValueMap)
add_ut_test(qa_ValueMapDevice)
if(GR_USE_ADAPTIVE_CPP)
  set_property(
    TEST qa_ValueMapDevice APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")
endif()
add_ut_test(qa_Complex)
add_ut_test(qa_ComputeDomain)
add_ut_test(qa_DataSet)
add_ut_test(qa_DynamicBlock)
add_ut_test(qa_DynamicPort)
add_ut_test(qa_Block)
add_ut_test(qa_WindowGeometry)
add_ut_test(qa_WorkStatus)
add_ut_test(qa_BlockingSync)
add_ut_test(qa_BlockModel)
add_ut_test(qa_LifeCycle)
add_ut_test(qa_MemoryAllocators)

# the device layer's own contracts: the shadow and the PMR resource need no backend, so they run in every build
add_ut_test(qa_UsmMemoryResource)
add_ut_test(qa_DeviceBlockShadow)

# device test helpers (parallelFor wrappers)
add_library(device_test_helpers STATIC device_test_helpers.cpp)
target_link_libraries(
  device_test_helpers PUBLIC gnuradio-options gnuradio-core ut) # the sweep helpers it re-exports live beside the
                                                                # boost::ut integration

# device tests
add_ut_test(qa_DeviceContext)
target_link_libraries(qa_DeviceContext PRIVATE device_test_helpers)
add_ut_test(qa_DeviceRelocatable)
add_ut_test(qa_DeviceContextWebGpu)
add_ut_test(qa_Wasm2Wgsl)
if(GR_ENABLE_EXCEPTIONS)
  add_ut_test(qa_WgslKernel)
  # the translator's own sources, built with its own flags: a system include keeps the project's stricter warnings off them
  target_include_directories(qa_WgslKernel SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/core/tools/wasm2wgsl)
endif()
add_ut_test(qa_DeviceBlockStyles)

add_ut_test(qa_DeviceDspChain)
set_tests_properties(qa_DeviceDspChain PROPERTIES TIMEOUT 120)
# The JIT cache is per build tree, not per machine: a fixed /tmp path is shared between users and the second run hits EACCES.
set_property(
  TEST qa_DeviceDspChain
  PROPERTY ENVIRONMENT_MODIFICATION
           "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")

add_ut_test(qa_DeviceSeam)
add_ut_test(qa_HostToDevice)
add_ut_test(qa_DeviceMultiplyConst)
target_link_libraries(qa_DeviceMultiplyConst PRIVATE device_test_helpers)
add_executable(qa_DeviceSyclBulkTraits qa_DeviceSyclBulkTraits.cpp)
target_link_libraries(qa_DeviceSyclBulkTraits PRIVATE gnuradio-core)
add_test(NAME qa_DeviceSyclBulkTraits COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:qa_DeviceSyclBulkTraits>)
set_tests_properties(qa_DeviceSyclBulkTraits PROPERTIES TIMEOUT 30)
if(GR_USE_ADAPTIVE_CPP)
  set_tests_properties(qa_DeviceSyclBulkTraits PROPERTIES LABELS "sycl;adaptivecpp")
endif()
add_ut_test(qa_PmtCollections)
add_ut_test(qa_Port)
add_ut_test(qa_Profiler)
add_ut_test(qa_Scheduler)
add_ut_test(qa_Graph)
add_ut_test(qa_DeviceTestHelper)
add_ut_test(qa_EventMarbles)
add_ut_test(qa_GraphFixture)
add_ut_test(qa_Merge)
add_ut_test(qa_ManagedSubGraph)
add_ut_test(qa_UnmanagedSubGraph)
add_ut_test(qa_DispatchGroup)
add_ut_test(qa_DeviceGroup)
add_ut_test(qa_DeviceGroupVertical)
target_link_libraries(qa_DeviceGroupVertical PRIVATE gr-basic gr-testing device_test_helpers)
add_ut_test(qa_reader_writer_lock)
add_ut_test(qa_Tags)
add_ut_test(qa_TimeBase)
add_ut_test(qa_Tensor)
add_ut_test(qa_TensorMath)
add_ut_test(qa_SVD)
add_ut_test(qa_FairSelector)
add_ut_test(qa_TriggerMatcher)
add_ut_test(qa_TriggerMatcherDevice)
if(GR_USE_ADAPTIVE_CPP)
  set_property(
    TEST qa_TriggerMatcherDevice APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")
endif()
add_ut_test(qa_Messages)
add_ut_test(qa_thread_affinity)
add_ut_test(qa_thread_pool)
add_ut_test(qa_BlockHouseKeeping)
add_ut_test(qa_YamlPmt)
add_ut_test(qa_PortableTypeName)
add_ut_test(qa_EventTransmission)
if(GR_USE_ADAPTIVE_CPP)
  set_property(
    TEST qa_EventTransmission APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")
endif()

add_ut_test(qa_TensorPort)
if(GR_USE_ADAPTIVE_CPP)
  set_property(
    TEST qa_TensorPort APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")
endif()

add_ut_test(qa_Logger)
add_ut_test(qa_SharedLibrary)
add_ut_test(qa_MemoryMonitor)
add_ut_test(qa_ScopedFd)
target_link_libraries(qa_ScopedFd PRIVATE gnuradio4::gr-common)

if(NOT THREAD_SANITIZER)
  add_ut_test(qa_NoHeapScheduler)
  add_ut_test(qa_Embedded)
  if(NOT GR_USE_ADAPTIVE_CPP)
    target_compile_options(qa_Embedded PRIVATE -fno-rtti -fno-exceptions)
    if(GR_EMBEDDED_BUILD AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_link_options(qa_Embedded PRIVATE "LINKER:-Map=$<TARGET_FILE:qa_Embedded>.map")
    endif()
  endif()
else()
  message(
    "Disabling qa_NoHeapScheduler and qa_Embedded under TSAN. They depends on defining new/delete which conflicts with TSAN"
  )
endif()

# the YAML bundles of ModuleSources.hpp are not part of an EMBEDDED image
if(NOT GR_EMBEDDED_BUILD)
  add_ut_test(qa_SubGraphAssets)
  set(_QA_SUBGRAPH_HTTP_PORT 18765)
  target_compile_definitions(qa_SubGraphAssets PRIVATE HTTP_SERVER_PORT=${_QA_SUBGRAPH_HTTP_PORT})
  if(EMSCRIPTEN)
    set(ASSETS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/assets")
    set(HTTP_SERVER_PORT ${_QA_SUBGRAPH_HTTP_PORT})
    configure_file(subgraph_assets_pre.js.in subgraph_assets_pre.js @ONLY)
    target_link_options(qa_SubGraphAssets PRIVATE --pre-js=${CMAKE_CURRENT_BINARY_DIR}/subgraph_assets_pre.js
                        "SHELL:-s PROXY_TO_PTHREAD=1")
    set_property(TARGET qa_SubGraphAssets APPEND PROPERTY LINK_DEPENDS
                                                          ${CMAKE_CURRENT_BINARY_DIR}/subgraph_assets_pre.js)
    set_tests_properties(qa_SubGraphAssets_browser PROPERTIES DISABLED TRUE)
  else()
    target_link_libraries(qa_SubGraphAssets PRIVATE httplib::httplib)
  endif()
  if(GR4_DYNAMIC_MODULES AND NOT EMSCRIPTEN)
    add_dependencies(qa_SubGraphAssets GoodBasePlugin)
  endif()
endif()

# Native plugin tests: sync directory scan + shared blocklibs. Emscripten: SIDE_MODULE artefacts are built under
# core/test/plugins and loaded asynchronously by qa_ModuleSources (MAIN_MODULE + gnuradio-core-dynload).
if(GR4_DYNAMIC_MODULES AND NOT EMSCRIPTEN)
  add_ut_test(qa_Settings)

  add_app_test(qa_grc)
  gr_generate_block_instantiations(qa_grc MODULE gr-test-grc HEADERS CollectionTestBlocks.hpp)
  target_link_libraries(qa_grc PUBLIC gnuradio4::GrBasicBlocksShared gnuradio4::GrTestingBlocksShared
                                      gnuradio4::GrFilterBlocksShared)
  add_dependencies(qa_grc GrCoreBlocksPlugin)
  target_compile_definitions(qa_grc PRIVATE GR4_CORE_PLUGIN_FILE="$<TARGET_FILE:GrCoreBlocksPlugin>")

  add_ut_test(qa_GraphMessages)
  target_link_libraries(qa_GraphMessages PUBLIC gnuradio4::GrBasicBlocksShared gnuradio4::GrTestingBlocksShared)
  target_compile_definitions(
    qa_GraphMessages
    PRIVATE GR4_REPEAT_GRAPH="${PROJECT_SOURCE_DIR}/blocks/basic/include/gnuradio-4.0/basic/Repeat.grc")

  add_ut_test(qa_SchedulerMessages)
  target_link_libraries(qa_SchedulerMessages PUBLIC gnuradio4::GrBasicBlocksShared gnuradio4::GrTestingBlocksShared)
  add_dependencies(qa_SchedulerMessages GoodBasePlugin versioned_frame_plugin_1.5.0 versioned_frame_plugin_2.0.0)

  add_subdirectory(plugins)
  add_app_test(qa_plugins_test)
  target_link_libraries(qa_plugins_test PUBLIC gnuradio4::GrBasicBlocksShared gnuradio4::GrTestingBlocksShared)

  add_app_test(qa_plugin_schedulers_test)
  target_link_libraries(qa_plugin_schedulers_test PUBLIC gnuradio4::GrBasicBlocksShared gnuradio4::GrCoreBlocksShared
                                                         gnuradio4::GrTestingBlocksShared)

  add_ut_test(qa_ModuleSources)
  add_dependencies(
    qa_ModuleSources
    good_math_plugin
    good_conversion_plugin
    bad_plugin
    foreign_frame_plugin
    GoodBasePlugin
    versioned_frame_plugin_1.2.0
    versioned_frame_plugin_1.5.0
    versioned_frame_plugin_2.0.0
    gnuradio4::GrBasicBlocksShared)
  target_compile_definitions(qa_ModuleSources
                             PRIVATE PLAIN_BLOCKLIB_PATH="$<TARGET_FILE:gnuradio4::GrBasicBlocksShared>")

  add_ut_test(qa_ModuleMessages)
  target_link_libraries(qa_ModuleMessages PUBLIC gnuradio4::GrBasicBlocksShared gnuradio4::GrTestingBlocksShared)
  add_dependencies(
    qa_ModuleMessages
    bad_plugin
    foreign_frame_plugin
    GoodBasePlugin
    versioned_frame_plugin_1.2.0
    versioned_frame_plugin_1.5.0
    versioned_frame_plugin_2.0.0)

  add_ut_test(qa_ModuleLoading)
  add_dependencies(
    qa_ModuleLoading
    GoodBasePlugin
    versioned_frame_plugin_1.2.0
    versioned_frame_plugin_1.5.0
    versioned_frame_plugin_2.0.0)
  target_compile_definitions(qa_ModuleLoading PRIVATE GR_TEST_PROJECT_VERSION="${PROJECT_VERSION}")

  add_ut_test(qa_ModuleMetadata)
  add_dependencies(qa_ModuleMetadata GoodBasePlugin good_math_plugin)
  target_compile_definitions(qa_ModuleMetadata PRIVATE GR_TEST_PROJECT_VERSION="${PROJECT_VERSION}")

  add_ut_test(qa_ModuleLifetime)
  target_link_libraries(qa_ModuleLifetime PRIVATE gnuradio-blocklib-core)
  add_dependencies(
    qa_ModuleLifetime
    lifetime_plugin_v1
    lifetime_plugin_v2
    lifetime_plugin_provider
    bad_plugin
    gnuradio4::GrBasicBlocksShared)
  target_compile_definitions(
    qa_ModuleLifetime
    PRIVATE LIFETIME_PLUGIN_V1_PATH="$<TARGET_FILE:lifetime_plugin_v1>"
            LIFETIME_PLUGIN_V2_PATH="$<TARGET_FILE:lifetime_plugin_v2>"
            LIFETIME_PLUGIN_PROVIDER_PATH="$<TARGET_FILE:lifetime_plugin_provider>"
            PLAIN_BLOCKLIB_PATH="$<TARGET_FILE:gnuradio4::GrBasicBlocksShared>")

  # a module reads the registry through exported accessors only: its object code names no `BlockRegistry::Slot`
  add_test(
    NAME qa_PluginSlotSymbols
    COMMAND
      sh -c
      "symbols=$(${CMAKE_NM} -C \"$<TARGET_FILE:lifetime_plugin_v1>\") && ! printf '%s' \"$symbols\" | grep -q 'BlockRegistry::Slot'"
  )

  if(GR_ENABLE_EXCEPTIONS AND NOT GR_USE_ADAPTIVE_CPP AND NOT THREAD_SANITIZER)
    add_ut_test(qa_ModuleFlavour)
    add_dependencies(qa_ModuleFlavour flavour_plugin_nortti)
    target_compile_definitions(qa_ModuleFlavour PRIVATE FLAVOUR_PLUGIN_PATH="$<TARGET_FILE:flavour_plugin_nortti>")

    add_executable(qa_ModuleFlavour_nortti qa_ModuleFlavour.cpp)
    setup_test(qa_ModuleFlavour_nortti)
    add_dependencies(qa_ModuleFlavour_nortti flavour_plugin)
    target_compile_definitions(qa_ModuleFlavour_nortti PRIVATE FLAVOUR_PLUGIN_PATH="$<TARGET_FILE:flavour_plugin>")
    target_compile_options(qa_ModuleFlavour_nortti PRIVATE -fno-rtti -fno-exceptions)
  endif()
elseif(GR4_DYNAMIC_MODULES AND EMSCRIPTEN)
  add_subdirectory(plugins)

  add_ut_test(qa_ModuleSources)
  target_link_libraries(qa_ModuleSources PRIVATE gnuradio-core-dynload)
  target_link_options(qa_ModuleSources PRIVATE "SHELL:-s PROXY_TO_PTHREAD=1")
  add_dependencies(
    qa_ModuleSources
    good_math_plugin
    good_conversion_plugin
    bad_plugin
    foreign_frame_plugin)

  add_ut_test(qa_ModuleLoading)
  target_link_libraries(qa_ModuleLoading PRIVATE gnuradio-core-dynload)
  target_link_options(qa_ModuleLoading PRIVATE "SHELL:-s PROXY_TO_PTHREAD=1")
  target_compile_definitions(qa_ModuleLoading PRIVATE GR_TEST_PROJECT_VERSION="${PROJECT_VERSION}")
  add_dependencies(qa_ModuleLoading GoodBasePlugin)

  # the reader scans the side module's bytes, so the file travels inside the test
  add_ut_test(qa_ModuleMetadata)
  target_link_options(qa_ModuleMetadata PRIVATE
                      "SHELL:--embed-file $<TARGET_FILE:GoodBasePlugin>@/plugins/libGoodBasePlugin.wasm")
  set_target_properties(qa_ModuleMetadata PROPERTIES LINK_DEPENDS $<TARGET_FILE:GoodBasePlugin>)
  add_dependencies(qa_ModuleMetadata GoodBasePlugin)
endif()

if(GR_USE_ADAPTIVE_CPP)
  # real SYCL CPU/GPU kernels: built and run under AdaptiveCpp only
  add_ut_test(qa_DeviceAutoParallel)

  add_ut_test(qa_DeviceSpans)
  set_tests_properties(qa_DeviceSpans PROPERTIES LABELS "sycl;adaptivecpp" TIMEOUT 90)
  set_property(
    TEST qa_DeviceSpans APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")

  add_ut_test(qa_DevicePerformance)
  set_tests_properties(qa_DevicePerformance PROPERTIES LABELS "sycl;adaptivecpp" TIMEOUT 120)
  set_property(
    TEST qa_DevicePerformance APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")
  set_tests_properties(qa_DeviceAutoParallel PROPERTIES LABELS "sycl;adaptivecpp" TIMEOUT 90)
  set_property(
    TEST qa_DeviceAutoParallel APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")

  add_ut_test(qa_DeviceResidency)
  set_tests_properties(qa_DeviceResidency PROPERTIES LABELS "sycl;adaptivecpp" TIMEOUT 120)
  set_property(
    TEST qa_DeviceResidency APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")

  add_ut_test(qa_DeviceLoggerBackend)
  set_tests_properties(qa_DeviceLoggerBackend PROPERTIES LABELS "sycl;adaptivecpp" TIMEOUT 90)
  set_property(
    TEST qa_DeviceLoggerBackend APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")

  add_ut_test(qa_DeviceErrorChannel)
  set_tests_properties(
    qa_DeviceErrorChannel
    PROPERTIES LABELS
               "sycl;adaptivecpp"
               TIMEOUT
               60
               SKIP_RETURN_CODE
               77)
  set_property(
    TEST qa_DeviceErrorChannel APPEND
    PROPERTY ENVIRONMENT_MODIFICATION
             "ACPP_APPDB_DIR=set:${CMAKE_BINARY_DIR}/acpp-appdb;XDG_DATA_HOME=set:${CMAKE_BINARY_DIR}/acpp-data")
endif()
