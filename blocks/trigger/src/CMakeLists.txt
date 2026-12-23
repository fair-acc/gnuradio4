set(trigger_examples ex_context_cycle ex_rf_pulse_modes ex_event_recorder)
foreach(example IN LISTS trigger_examples)
  add_executable(${example} ${example}.cpp)
  # gnuradio-core before gnuradio-blocklib-core, as in blocks/fourier/src
  target_link_libraries(
    ${example}
    PRIVATE gnuradio-options
            gnuradio-core
            gnuradio-blocklib-core
            gr-trigger
            gr-basic
            gr-filter
            gr-math
            gr-testing)
endforeach()
