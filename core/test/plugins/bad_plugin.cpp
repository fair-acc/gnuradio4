#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>

namespace {

constexpr gr::module::Tables     kTables{};
constexpr gr::module::Descriptor kDescriptor{gr::module::kDescriptorMagic, gr::module::kDescriptorLayoutVersion, "gr4=0.0.0;compiler=unknown", "gr-test-bad", "0.0.0", "Public Domain", nullptr, &kTables};

} // namespace

extern "C" GNURADIO_EXPORT const gr::module::Descriptor* gr_module_descriptor_v1() noexcept { return &kDescriptor; }
