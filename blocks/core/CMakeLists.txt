gr_add_block_library(
  GrCoreBlocks
  MODULE gr-core DESCRIPTION "what gnuradio-core itself provides by name: the schedulers and the plain sub-graph"
  MAKE_SHARED_LIBRARY MAKE_PLUGIN
  HEADERS include/gnuradio-4.0/core/CoreRegistrations.hpp
  LINK_LIBRARIES gnuradio4::gnuradio-core)
