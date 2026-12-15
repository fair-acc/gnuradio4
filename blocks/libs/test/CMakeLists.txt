if(TARGET gnuradio4::gnuradio-builtin-modules)
  add_ut_test(qa_BuiltinModules)
  target_link_libraries(qa_BuiltinModules PRIVATE gnuradio4::gnuradio-builtin-modules)
  target_compile_definitions(qa_BuiltinModules PRIVATE GR4_BUILTIN_MODULE_IDS="${GR4_BUILTIN_MODULE_IDS}")
endif()

if(NOT EMSCRIPTEN AND NOT GR_EMBEDDED_BUILD AND TARGET gnuradio4::GrBasicBlocksShared)
  add_ut_test(qa_KnownSharedLibBlocks)
  target_link_libraries(
    qa_KnownSharedLibBlocks
    PRIVATE gnuradio-core
            gnuradio4::GrAnalogBlocksShared
            gnuradio4::GrDigitalBlocksShared
            gnuradio4::GrAudioBlocksShared
            gnuradio4::GrTestingBlocksShared
            gnuradio4::GrFileIoBlocksShared
            gnuradio4::GrBasicBlocksShared
            gnuradio4::GrElectricalBlocksShared
            gnuradio4::GrHttpBlocksShared
            gnuradio4::GrFilterBlocksShared
            gnuradio4::GrFourierBlocksShared
            gnuradio4::GrTriggerBlocksShared)

  add_executable(qa_apptest_KnownStaticLibBlocks qa_apptest_KnownStaticLibBlocks.cpp)
  setup_test(qa_apptest_KnownStaticLibBlocks)
  target_link_libraries(qa_apptest_KnownStaticLibBlocks PRIVATE gnuradio-core gnuradio4::GrBasicBlocksStatic)

  if(GR4_DYNAMIC_MODULES)
    add_executable(qa_apptest_LoadingPlainBlocklibs qa_apptest_LoadingPlainBlocklibs.cpp)
    setup_test(qa_apptest_LoadingPlainBlocklibs)
    target_link_libraries(qa_apptest_LoadingPlainBlocklibs PRIVATE gnuradio-core gnuradio-blocklib-core)
    target_compile_definitions(qa_apptest_LoadingPlainBlocklibs
                               PRIVATE PLAIN_BLOCKLIB_DIRECTORY="${CMAKE_CURRENT_BINARY_DIR}/../../../blocks/basic")

    add_ut_test(qa_InTreePlugins)
    target_link_libraries(qa_InTreePlugins PRIVATE gnuradio-core)
    target_compile_definitions(qa_InTreePlugins PRIVATE GR4_BLOCKS_BINARY_DIR="${PROJECT_BINARY_DIR}/blocks")

    if(GR4_COMPRESS_MODULE_METADATA AND TARGET GrTriggerBlocksPlugin)
      add_ut_test(qa_CompressedMetadata)
      target_link_libraries(qa_CompressedMetadata PRIVATE gnuradio-core)
      target_compile_definitions(qa_CompressedMetadata PRIVATE PLUGIN_FILE="$<TARGET_FILE:GrTriggerBlocksPlugin>")
      add_dependencies(qa_CompressedMetadata GrTriggerBlocksPlugin)
    endif()
  endif()

endif()

if(NOT EMSCRIPTEN)
  add_test(
    NAME qa_LicenceRequired
    COMMAND ${CMAKE_COMMAND} "-DGR4_MACROS=${PROJECT_BINARY_DIR}/blocklib_generator/GnuRadioBlockLibMacros.cmake" -P
            "${CMAKE_CURRENT_SOURCE_DIR}/qa_LicenceRequired.cmake")

  if(TARGET gnuradio4::GrMeasurementBlocksShared AND TARGET gnuradio4::GrMeasurementBlocksStatic
     AND TARGET GrMeasurementBlocksPlugin)
    add_test(
      NAME qa_InstallLayout
      COMMAND
        ${CMAKE_COMMAND} "-DMODULE_INSTALL_SCRIPT=${PROJECT_BINARY_DIR}/blocks/measurement/cmake_install.cmake"
        -DMODULE=GrMeasurementBlocks "-DPREFIX=${PROJECT_BINARY_DIR}/install_layout" -P
        "${CMAKE_CURRENT_SOURCE_DIR}/qa_InstallLayout.cmake")
  endif()
endif()
