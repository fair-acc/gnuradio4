if(ENABLE_EXAMPLES)
  add_executable(main main.cpp)
  target_include_directories(main PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../test)
  target_link_libraries(main PUBLIC gnuradio-options gnuradio-core magic_enum)

  add_executable(mainGraph mainGraph.cpp)
  target_include_directories(mainGraph PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../test)
  target_link_libraries(mainGraph PUBLIC gnuradio-options gnuradio-core gnuradio-blocklib-core magic_enum)

  # the control plane of a firmware image: a scheduler that creates and replaces blocks by type name needs the registry,
  # which MinSizeRel leaves out unless `GR_ENABLE_BLOCK_REGISTRY` is ON
  if(GR_ENABLE_BLOCK_REGISTRY)
    add_executable(mainScheduler mainScheduler.cpp)
    target_include_directories(mainScheduler PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../test)
    target_link_libraries(mainScheduler PUBLIC gnuradio-options gnuradio-core gnuradio-blocklib-core magic_enum)
  endif()

  # like a microcontroller image: not position independent, so the size gate counts their constant tables as `.rodata`,
  # and their own code without RTTI and exceptions
  if(NOT EMSCRIPTEN AND NOT GR_USE_ADAPTIVE_CPP AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(probe IN ITEMS main mainGraph mainScheduler)
      if(TARGET ${probe})
        set_target_properties(${probe} PROPERTIES POSITION_INDEPENDENT_CODE OFF)
        target_compile_options(${probe} PRIVATE -fno-pie -fno-rtti -fno-exceptions)
        target_link_options(${probe} PRIVATE -no-pie)
        # a linker reading archives in order takes libstdc++'s terminate handler unless the core's is named first
        if(GR_EMBEDDED_BUILD AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
          target_link_options(
            ${probe}
            PRIVATE
            -static-libstdc++
            -static-libgcc
            "LINKER:-Map=$<TARGET_FILE:${probe}>.map"
            "LINKER:--undefined=_ZN9__gnu_cxx27__verbose_terminate_handlerEv")
        endif()
      endif()
    endforeach()
  endif()

endif()
