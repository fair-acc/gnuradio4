#include <array>
#include <expected>
#include <source_location>
#include <span>
#include <string>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>

#ifndef LIFETIME_VERSION
#error "LIFETIME_VERSION must name the module version, e.g. \"1.0.0\""
#endif

namespace lifetime {

struct Probe : gr::Block<Probe> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    gr::Annotated<std::string, "module_version", gr::Doc<"version of the module the block was created from">> module_version = LIFETIME_VERSION;

    GR_MAKE_REFLECTABLE(Probe, in, out, module_version);

    [[nodiscard]] constexpr float processOne(float a) const noexcept { return a; }

    [[nodiscard]] std::expected<void, gr::Error> start() { return std::unexpected(gr::Error{"started a lifetime probe", std::source_location::current()}); }
};

} // namespace lifetime

namespace {

constexpr std::array                                                kBlocks{gr::module::instanceEntry<lifetime::Probe>()};
constexpr std::array<std::span<const gr::module::InstanceEntry>, 1> kUnits{std::span<const gr::module::InstanceEntry>{kBlocks}};
constexpr gr::module::Tables                                        kTables{kUnits, {}};
constexpr gr::module::Descriptor                                    kDescriptor = gr::module::makeDescriptor("lifetime", LIFETIME_VERSION, "LGPL-3.0-or-later", kTables);

} // namespace

extern "C" GNURADIO_EXPORT const gr::module::Descriptor* gr_module_descriptor_v1() noexcept { return &kDescriptor; }
