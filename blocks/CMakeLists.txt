set(GR_BLOCK_MODULES
    core
    analog
    audio
    localisation
    beamforming
    common
    basic
    digital
    electrical
    fileio
    filter
    fourier
    http
    math
    measurement
    onnx
    sdr
    testing
    timing
    trigger)
if(NOT GR_ENABLE_EXCEPTIONS)
  list(REMOVE_ITEM GR_BLOCK_MODULES onnx sdr)
endif()

set(GR4_BUILTIN_MODULES_DEFAULT
    basic
    testing
    math
    fourier
    filter
    analog)
if(NOT GR_EMBEDDED_BUILD)
  list(
    APPEND
    GR4_BUILTIN_MODULES_DEFAULT
    core
    audio
    fileio
    http)
endif()
set(GR4_BUILTIN_MODULES "${GR4_BUILTIN_MODULES_DEFAULT}"
    CACHE STRING "block module directories attached by attachBuiltinModules() (gnuradio-builtin-modules)")
foreach(module IN LISTS GR4_BUILTIN_MODULES)
  if(NOT module IN_LIST GR_BLOCK_MODULES)
    message(FATAL_ERROR "GR4_BUILTIN_MODULES lists '${module}', which is not in GR_BLOCK_MODULES (${GR_BLOCK_MODULES})")
  endif()
endforeach()

foreach(module IN LISTS GR_BLOCK_MODULES)
  add_subdirectory(${module})
endforeach()

gr_generate_builtin_modules("${GR4_BUILTIN_MODULES}")

# shared library that contains all registered blocks
add_subdirectory(libs)
