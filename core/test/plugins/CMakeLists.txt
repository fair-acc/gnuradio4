# Plugins based on the blocklib generator
gr_add_block_library(
  GoodBase
  MODULE gr-test-goodbase DESCRIPTION "blocks the plugin tests load: a \"quoted\" word and a colon: here"
  MAKE_PLUGIN NO_INSTALL
  SOURCES good_base_plugin.cpp
  HEADERS good_base_plugin.hpp)

# Ordinary plugins
function(add_non_blocklib_plugin PLUGIN_NAME)
  set(PLUGIN_SOURCE ${PLUGIN_NAME}.cpp)
  if(ARGC GREATER 1)
    set(PLUGIN_SOURCE ${ARGV1})
  endif()
  add_library(${PLUGIN_NAME} MODULE ${PLUGIN_SOURCE})

  # target_compile_options(${PLUGIN_NAME} PRIVATE -fsanitize=address -Wall)
  target_compile_options(${PLUGIN_NAME} PRIVATE -Wall)

  target_include_directories(${PLUGIN_NAME} PUBLIC ${CMAKE_BINARY_DIR}/include)
  target_link_libraries(${PLUGIN_NAME} PUBLIC gnuradio-options gnuradio-core gnuradio-plugin)
  if(EMSCRIPTEN)
    target_link_options(${PLUGIN_NAME} PRIVATE "-sSIDE_MODULE=2" "-sEXPORTED_FUNCTIONS=_gr_module_descriptor_v1")
    set_target_properties(${PLUGIN_NAME} PROPERTIES PREFIX "lib" SUFFIX ".wasm")
  else()
    # a scheduler falls back to gnuradio-core's globalBlockRegistry(), which calls into the shared gnuradio-blocklib-core
    target_link_libraries(${PLUGIN_NAME} PRIVATE gnuradio-blocklib-core)
  endif()
endfunction()

add_non_blocklib_plugin(good_math_plugin)
add_non_blocklib_plugin(good_conversion_plugin)
add_non_blocklib_plugin(bad_plugin)
add_non_blocklib_plugin(foreign_frame_plugin)

# one source as module `lifetime` in two versions, one directory each, so both can be loaded side by side
if(NOT EMSCRIPTEN)
  foreach(LIFETIME_MAJOR 1 2)
    set(LIFETIME_TARGET lifetime_plugin_v${LIFETIME_MAJOR})
    add_non_blocklib_plugin(${LIFETIME_TARGET} lifetime_plugin.cpp)
    target_compile_definitions(${LIFETIME_TARGET} PRIVATE LIFETIME_VERSION="${LIFETIME_MAJOR}.0.0")
    set_target_properties(
      ${LIFETIME_TARGET} PROPERTIES OUTPUT_NAME lifetime_plugin LIBRARY_OUTPUT_DIRECTORY
                                                                ${CMAKE_CURRENT_BINARY_DIR}/lifetime_v${LIFETIME_MAJOR})
  endforeach()

  # module `gr-test-versioned` with a metadata frame, one file per version, so that a directory scan can choose among them
  foreach(VERSIONED_VERSION 1.2.0 1.5.0 2.0.0)
    set(VERSIONED_TARGET versioned_frame_plugin_${VERSIONED_VERSION})
    add_non_blocklib_plugin(${VERSIONED_TARGET} versioned_frame_plugin.cpp)
    target_compile_definitions(${VERSIONED_TARGET} PRIVATE VERSIONED_FRAME_VERSION="${VERSIONED_VERSION}")
    set_target_properties(
      ${VERSIONED_TARGET}
      PROPERTIES OUTPUT_NAME versioned_frame_plugin LIBRARY_OUTPUT_DIRECTORY
                                                    ${CMAKE_CURRENT_BINARY_DIR}/versioned_${VERSIONED_VERSION})
  endforeach()

  # version 1 whose static initialiser registers a compute provider process-wide
  add_non_blocklib_plugin(lifetime_plugin_provider lifetime_plugin.cpp)
  target_compile_definitions(lifetime_plugin_provider PRIVATE LIFETIME_VERSION="1.0.0" LIFETIME_REGISTERS_PROVIDER)
  set_target_properties(
    lifetime_plugin_provider PROPERTIES OUTPUT_NAME lifetime_plugin LIBRARY_OUTPUT_DIRECTORY
                                                                    ${CMAKE_CURRENT_BINARY_DIR}/lifetime_provider)
endif()

if(NOT EMSCRIPTEN AND GR_ENABLE_EXCEPTIONS AND NOT GR_USE_ADAPTIVE_CPP AND NOT THREAD_SANITIZER)
  foreach(FLAVOUR_PLUGIN flavour_plugin flavour_plugin_nortti)
    add_library(${FLAVOUR_PLUGIN} MODULE flavour_plugin.cpp)
    target_compile_options(${FLAVOUR_PLUGIN} PRIVATE -Wall)
    target_include_directories(${FLAVOUR_PLUGIN} PUBLIC ${CMAKE_BINARY_DIR}/include)
    target_link_libraries(${FLAVOUR_PLUGIN} PUBLIC gnuradio-options gnuradio-core)
    set_target_properties(${FLAVOUR_PLUGIN} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/flavour)
  endforeach()
  target_compile_options(flavour_plugin_nortti PRIVATE -fno-rtti -fno-exceptions)
endif()
