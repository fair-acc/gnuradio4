set(basic_examples ex_loop_parameter_scan ex_loop_model_fit ex_case_beam_present ex_case_packet_decoder)
foreach(example IN LISTS basic_examples)
  add_executable(${example} ${example}.cpp)
  # gnuradio-core before gnuradio-blocklib-core, as in blocks/fourier/src
  target_link_libraries(
    ${example}
    PRIVATE gnuradio-options
            gnuradio-core
            gnuradio-blocklib-core
            gr-basic
            gr-math
            gr-testing)
endforeach()
