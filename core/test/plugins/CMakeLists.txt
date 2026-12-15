# Plugins based on the blocklib generator
gr_add_block_library(
  GoodBase
  MODULE gr-test-goodbase
  MAKE_PLUGIN NO_INSTALL
  SOURCES good_base_plugin.cpp
  HEADERS good_base_plugin.hpp)

# Ordinary plugins
function(add_non_blocklib_plugin PLUGIN_NAME)
  add_library(${PLUGIN_NAME} MODULE ${PLUGIN_NAME}.cpp)

  # target_compile_options(${PLUGIN_NAME} PRIVATE -fsanitize=address -Wall)
  target_compile_options(${PLUGIN_NAME} PRIVATE -Wall)

  target_include_directories(${PLUGIN_NAME} PUBLIC ${CMAKE_BINARY_DIR}/include)
  target_link_libraries(${PLUGIN_NAME} PUBLIC gnuradio-options gnuradio-core gnuradio-plugin)
  if(EMSCRIPTEN)
    target_link_options(${PLUGIN_NAME} PRIVATE "-sSIDE_MODULE=2" "-sEXPORTED_FUNCTIONS=_gr_plugin_make,_gr_plugin_free")
    set_target_properties(${PLUGIN_NAME} PROPERTIES PREFIX "lib" SUFFIX ".wasm")
  else()
    # a scheduler falls back to gnuradio-core's globalPluginLoader(), which calls into the shared gnuradio-blocklib-core
    target_link_libraries(${PLUGIN_NAME} PRIVATE gnuradio-blocklib-core)
  endif()
endfunction()

add_non_blocklib_plugin(good_math_plugin)
add_non_blocklib_plugin(good_conversion_plugin)
add_non_blocklib_plugin(bad_plugin)

if(GR_ENABLE_EXCEPTIONS AND NOT GR_USE_ADAPTIVE_CPP AND NOT THREAD_SANITIZER)
  foreach(FLAVOUR_PLUGIN flavour_plugin flavour_plugin_nortti)
    add_library(${FLAVOUR_PLUGIN} MODULE flavour_plugin.cpp)
    target_compile_options(${FLAVOUR_PLUGIN} PRIVATE -Wall)
    target_include_directories(${FLAVOUR_PLUGIN} PUBLIC ${CMAKE_BINARY_DIR}/include)
    target_link_libraries(${FLAVOUR_PLUGIN} PUBLIC gnuradio-options gnuradio-core)
    set_target_properties(${FLAVOUR_PLUGIN} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/flavour)
  endforeach()
  target_compile_options(flavour_plugin_nortti PRIVATE -fno-rtti -fno-exceptions)
endif()
