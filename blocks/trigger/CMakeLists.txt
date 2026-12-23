add_library(gr-trigger INTERFACE)
add_library(gnuradio4::gr-trigger ALIAS gr-trigger)
target_include_directories(gr-trigger INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/>
                                                $<INSTALL_INTERFACE:include/>)
target_link_libraries(gr-trigger INTERFACE gnuradio-core gnuradio-algorithm gr-common)

install(TARGETS gr-trigger EXPORT gnuradio4Targets)
install(
  FILES include/gnuradio-4.0/trigger/EventReduce.hpp
        include/gnuradio-4.0/trigger/Buffer.hpp
        include/gnuradio-4.0/trigger/ClockedTriggers.hpp
        include/gnuradio-4.0/trigger/Coincidence.hpp
        include/gnuradio-4.0/trigger/EventShaping.hpp
        include/gnuradio-4.0/trigger/DigitalLine.hpp
        include/gnuradio-4.0/trigger/EventFilter.hpp
        include/gnuradio-4.0/trigger/EventReference.hpp
        include/gnuradio-4.0/trigger/EventStore.hpp
        include/gnuradio-4.0/trigger/Events.hpp
        include/gnuradio-4.0/trigger/Gate.hpp
        include/gnuradio-4.0/trigger/TagBridge.hpp
        include/gnuradio-4.0/trigger/StreamOps.hpp
        include/gnuradio-4.0/trigger/MultiChannelRecorder.hpp
        include/gnuradio-4.0/trigger/PatternTrigger.hpp
        include/gnuradio-4.0/trigger/SampleAndHold.hpp
        include/gnuradio-4.0/trigger/SampleTest.hpp
        include/gnuradio-4.0/trigger/SchmittTrigger.hpp
        include/gnuradio-4.0/trigger/Segments.hpp
        include/gnuradio-4.0/trigger/StateLogic.hpp
        include/gnuradio-4.0/trigger/TakeSkip.hpp
        include/gnuradio-4.0/trigger/TagToEvent.hpp
        include/gnuradio-4.0/trigger/TimeInterval.hpp
        include/gnuradio-4.0/trigger/TriggerWatchdog.hpp
        include/gnuradio-4.0/trigger/ValueTrigger.hpp
        include/gnuradio-4.0/trigger/While.hpp
        include/gnuradio-4.0/trigger/WindowCollector.hpp
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gnuradio-4.0/trigger")

# On Emscripten, MAKE_SHARED_LIBRARY already produces a .a; Static would be a duplicate.
set(_trigger_static_opt)
if(NOT EMSCRIPTEN)
  list(APPEND _trigger_static_opt MAKE_STATIC_LIBRARY)
endif()

set(GrTriggerBlocks_HDRS
    include/gnuradio-4.0/trigger/Buffer.hpp
    include/gnuradio-4.0/trigger/ClockedTriggers.hpp
    include/gnuradio-4.0/trigger/Coincidence.hpp
    include/gnuradio-4.0/trigger/EventFilter.hpp
    include/gnuradio-4.0/trigger/EventReduce.hpp
    include/gnuradio-4.0/trigger/EventShaping.hpp
    include/gnuradio-4.0/trigger/Gate.hpp
    include/gnuradio-4.0/trigger/MultiChannelRecorder.hpp
    include/gnuradio-4.0/trigger/PatternTrigger.hpp
    include/gnuradio-4.0/trigger/SampleAndHold.hpp
    include/gnuradio-4.0/trigger/SchmittTrigger.hpp
    include/gnuradio-4.0/trigger/StateLogic.hpp
    include/gnuradio-4.0/trigger/StreamOps.hpp
    include/gnuradio-4.0/trigger/TagBridge.hpp
    include/gnuradio-4.0/trigger/TakeSkip.hpp
    include/gnuradio-4.0/trigger/TimeInterval.hpp
    include/gnuradio-4.0/trigger/TriggerWatchdog.hpp
    include/gnuradio-4.0/trigger/ValueTrigger.hpp
    include/gnuradio-4.0/trigger/TagToEvent.hpp
    include/gnuradio-4.0/trigger/While.hpp)
if(TARGET gnuradio-expression)
  target_link_libraries(gr-trigger INTERFACE gnuradio4::gnuradio-expression)
  list(APPEND GrTriggerBlocks_HDRS include/gnuradio-4.0/trigger/Predicate.hpp
       include/gnuradio-4.0/trigger/PredicateSwitch.hpp)
  install(FILES include/gnuradio-4.0/trigger/Predicate.hpp include/gnuradio-4.0/trigger/PredicateSwitch.hpp
                include/gnuradio-4.0/trigger/SamplePredicate.hpp
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/gnuradio-4.0/trigger")
endif()

gr_add_block_library(
  GrTriggerBlocks
  MODULE gr-trigger
  MAKE_SHARED_LIBRARY MAKE_PLUGIN ${_trigger_static_opt}
  HEADERS ${GrTriggerBlocks_HDRS}
  LINK_LIBRARIES gnuradio4::gr-trigger gnuradio4::gnuradio-algorithm)

if(ENABLE_TESTING)
  add_subdirectory(test)
endif()

if(ENABLE_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(ENABLE_EXAMPLES)
  add_subdirectory(src)
endif()
