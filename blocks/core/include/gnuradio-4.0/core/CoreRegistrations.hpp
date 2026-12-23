#ifndef GNURADIO_CORE_REGISTRATIONS_HPP
#define GNURADIO_CORE_REGISTRATIONS_HPP

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/DeviceGroup.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Scheduler.hpp>

GR_REGISTER_SUBGRAPH(gr::Graph)
GR_REGISTER_SCHEDULER(gr::DeviceGroup)
GR_REGISTER_SCHEDULER("gr::scheduler::Simple", gr::scheduler::Simple, [T], [ gr::scheduler::ExecutionPolicy::singleThreaded, gr::scheduler::ExecutionPolicy::multiThreaded ])
GR_REGISTER_SCHEDULER("gr::scheduler::BreadthFirst", gr::scheduler::BreadthFirst, [T], [ gr::scheduler::ExecutionPolicy::singleThreaded, gr::scheduler::ExecutionPolicy::multiThreaded ])
GR_REGISTER_SCHEDULER("gr::scheduler::DepthFirst", gr::scheduler::DepthFirst, [T], [ gr::scheduler::ExecutionPolicy::singleThreaded, gr::scheduler::ExecutionPolicy::multiThreaded ])

#endif // GNURADIO_CORE_REGISTRATIONS_HPP
