if(ENABLE_EXAMPLES)
  add_executable(main main.cpp)
  target_include_directories(main PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../test)
  target_link_libraries(main PUBLIC gnuradio-options gnuradio-core magic_enum)

  add_executable(mainGraph mainGraph.cpp)
  target_include_directories(mainGraph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../test)
  target_link_libraries(mainGraph PUBLIC gnuradio-options gnuradio-core gnuradio-blocklib-core magic_enum)

  # like a microcontroller image: not position independent, so the size gate counts their constant tables as `.rodata`,
  # and their own code without exceptions (the core's objects keep theirs; AdaptiveCpp's SYCL headers need them)
  if(NOT EMSCRIPTEN AND NOT GR_USE_ADAPTIVE_CPP AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_target_properties(main mainGraph PROPERTIES POSITION_INDEPENDENT_CODE OFF)
    target_compile_options(main PRIVATE -fno-pie -fno-exceptions)
    target_compile_options(mainGraph PRIVATE -fno-pie -fno-exceptions)
    target_link_options(main PRIVATE -no-pie)
    target_link_options(mainGraph PRIVATE -no-pie)
  endif()

endif()
