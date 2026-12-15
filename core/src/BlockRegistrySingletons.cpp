#include <array>

#include <gnuradio-4.0/CircularBuffer.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/device/DeviceContextRegistry.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

namespace gr {

// the shared library owns the one copy of each process-wide object; modules linking the core statically bind to it
[[gnu::used]] const std::array kProcessSingletons{
    reinterpret_cast<void*>(&thread_pool::Manager::instance),
    reinterpret_cast<void*>(&scheduler::detail::WatchdogService::instance),
    reinterpret_cast<void*>(&double_mapped_memory_resource::defaultAllocator),
    reinterpret_cast<void*>(&ComputeRegistry::instance),
    reinterpret_cast<void*>(&device::DeviceContextRegistry::instance),
    reinterpret_cast<void*>(&log::detail::activeBackendStorage),
    reinterpret_cast<void*>(&nextUniqueId),
};

} // namespace gr
