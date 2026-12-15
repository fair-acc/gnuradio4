# usage: cmake -DMODULE_INSTALL_SCRIPT=<build>/blocks/<module>/cmake_install.cmake -DMODULE=<name> -DPREFIX=<dir> -P qa_InstallLayout.cmake
file(REMOVE_RECURSE "${PREFIX}")
execute_process(COMMAND "${CMAKE_COMMAND}" "-DCMAKE_INSTALL_PREFIX=${PREFIX}" -P "${MODULE_INSTALL_SCRIPT}"
                RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "installing ${MODULE} failed")
endif()

file(GLOB_RECURSE installed RELATIVE "${PREFIX}" "${PREFIX}/lib*/*")
file(GLOB_RECURSE sharedPath RELATIVE "${PREFIX}" "${PREFIX}/lib*/lib${MODULE}Shared.so")
cmake_path(GET sharedPath PARENT_PATH libDir)
foreach(expected IN ITEMS "${libDir}/lib${MODULE}Shared.so" "${libDir}/lib${MODULE}Static.a"
                          "${libDir}/gnuradio-4/plugins/lib${MODULE}Plugin.so")
  if(NOT expected IN_LIST installed)
    message(FATAL_ERROR "${expected} is missing; installed: ${installed}")
  endif()
endforeach()
list(LENGTH installed nInstalled)
if(NOT nInstalled EQUAL 3)
  message(FATAL_ERROR "unexpected files below the library directory: ${installed}")
endif()
