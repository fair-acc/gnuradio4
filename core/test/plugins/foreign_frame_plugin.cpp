#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/ModuleMetadata.hpp>

namespace {

constexpr gr::module::Tables     kTables{};
constexpr gr::module::Descriptor kDescriptor = gr::module::makeDescriptor("gr-test-foreign-frame", "1.0.0", "LGPL-3.0-or-later", kTables);

constexpr std::string_view                                                                                     kMetadataYaml = "module: gr-test-foreign-frame\nabi: \"gr4=0.0.0;compiler=unknown\"\nblocks:\n";
[[gnu::section(".gr4meta"), gnu::used, gnu::retain]] constexpr gr::module::MetadataFrame<kMetadataYaml.size()> kMetadata{.payload = gr::module::payloadBytes<kMetadataYaml.size()>(kMetadataYaml)};

} // namespace

extern "C" GNURADIO_EXPORT const gr::module::Descriptor* gr_module_descriptor_v1() noexcept { return &kDescriptor; }
