#pragma once

#include <array>

#include <gnuradio-4.0/CircularBuffer.hpp>
#include <gnuradio-4.0/ComputeDomain.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/device/DeviceContextRegistry.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

namespace lifetime {

constexpr std::size_t kProcessObjectCount = 6UZ;

[[nodiscard]] inline std::array<const void*, kProcessObjectCount> processObjects() { return {&gr::thread_pool::Manager::instance(), &gr::scheduler::detail::WatchdogService::instance(), gr::double_mapped_memory_resource::defaultAllocator(), &gr::ComputeRegistry::instance(), &gr::device::DeviceContextRegistry::instance(), &gr::log::detail::activeBackendStorage()}; }

} // namespace lifetime
