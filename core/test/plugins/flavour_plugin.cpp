#include <array>
#include <stdexcept>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockModel.hpp>
#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>

namespace flavour {

struct Passthrough : gr::Block<Passthrough> {
    using Description = gr::Doc<"doubles each sample; built with and without RTTI and exceptions">;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(Passthrough, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return 2.f * x; }
};

#if __cpp_exceptions
struct Thrower : gr::Block<Thrower> {
    using Description = gr::Doc<"throws from init() and work()">;

    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(Thrower, out);

    void             init(std::shared_ptr<gr::Sequence> /*progress*/, std::string_view /*ioThreadPool*/) { throw std::runtime_error("init failed"); }
    gr::work::Result work(std::size_t /*requestedWork*/ = std::numeric_limits<std::size_t>::max(), gr::device::DeviceContext& /*computeBackend*/ = gr::device::hostBackend()) { throw std::runtime_error("work failed"); }
};
#endif

constexpr std::array kInstances = {
    gr::module::instanceEntry<Passthrough, "=flavour::Passthrough">(),
#if __cpp_exceptions
    gr::module::instanceEntry<Thrower, "=flavour::Thrower">(),
#endif
};

constexpr std::array<std::span<const gr::module::InstanceEntry>, 1> kUnits = {std::span<const gr::module::InstanceEntry>{kInstances}};

} // namespace flavour

extern "C" GNURADIO_EXPORT const gr::module::Descriptor* gr_module_flavour_test_descriptor() {
    static const gr::module::Tables     tables{flavour::kUnits, {}, {}};
    static const gr::module::Descriptor descriptor{gr::module::kDescriptorMagic, gr::module::kDescriptorLayoutVersion, gr::module::kAbiFingerprint.c_str(), "flavour-test", "1.0.0", "LGPL-3.0-or-later", nullptr, &tables};
    return &descriptor;
}
