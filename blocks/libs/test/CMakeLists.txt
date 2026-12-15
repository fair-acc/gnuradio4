if(TARGET gnuradio4::gnuradio-builtin-modules)
  add_ut_test(qa_BuiltinModules)
  target_link_libraries(qa_BuiltinModules PRIVATE gnuradio4::gnuradio-builtin-modules)
  target_compile_definitions(qa_BuiltinModules PRIVATE GR4_BUILTIN_MODULE_IDS="${GR4_BUILTIN_MODULE_IDS}")
endif()

if(NOT EMSCRIPTEN AND TARGET gnuradio4::GrBasicBlocksShared)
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

  if(INTERNAL_ENABLE_BLOCK_PLUGINS)
    add_executable(qa_apptest_LoadingPlainBlocklibs qa_apptest_LoadingPlainBlocklibs.cpp)
    setup_test(qa_apptest_LoadingPlainBlocklibs)
    target_link_libraries(qa_apptest_LoadingPlainBlocklibs PRIVATE gnuradio-core gnuradio-blocklib-core)
    target_compile_definitions(qa_apptest_LoadingPlainBlocklibs
                               PRIVATE PLAIN_BLOCKLIB_DIRECTORY="${CMAKE_CURRENT_BINARY_DIR}/../../../blocks/basic")
  endif()

endif()
