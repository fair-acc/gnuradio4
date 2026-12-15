#include <string>

#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/ModuleMetadata.hpp>

#ifndef VERSIONED_FRAME_VERSION
#error "VERSIONED_FRAME_VERSION must name the module version, e.g. \"1.5.0\""
#endif

namespace {

constexpr gr::module::Tables     kTables{};
constexpr gr::module::Descriptor kDescriptor = gr::module::makeDescriptor("gr-test-versioned", VERSIONED_FRAME_VERSION, "LGPL-3.0-or-later", kTables);

constexpr std::string metadataYaml() {
    std::string out{"module: gr-test-versioned\nversion: " VERSIONED_FRAME_VERSION "\nabi: \""};
    out += gr::module::kAbiFingerprint.view();
    out += "\"\nblocks:\n";
    return out;
}
constexpr std::size_t                                                                                       kMetadataYamlSize = metadataYaml().size();
[[gnu::section(".gr4meta"), gnu::used, gnu::retain]] constexpr gr::module::MetadataFrame<kMetadataYamlSize> kMetadata{.payload = gr::module::payloadBytes<kMetadataYamlSize>(metadataYaml())};

} // namespace

extern "C" GNURADIO_EXPORT const gr::module::Descriptor* gr_module_descriptor_v1() noexcept { return &kDescriptor; }
