#include <array>
#include <span>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>

namespace good {

template<typename From, typename To>
class convert : public gr::Block<convert<From, To>> {
public:
    gr::PortIn<From> in;
    gr::PortOut<To>  out;

    GR_MAKE_REFLECTABLE(convert, in, out);

    [[nodiscard]] constexpr auto processOne(From value) const noexcept { return static_cast<To>(value); }
};

} // namespace good

namespace {

constexpr std::array                                                kBlocks{gr::module::instanceEntry<good::convert<double, float>>(), gr::module::instanceEntry<good::convert<float, double>>()};
constexpr std::array<std::span<const gr::module::InstanceEntry>, 1> kUnits{std::span<const gr::module::InstanceEntry>{kBlocks}};
constexpr gr::module::Tables                                        kTables{kUnits, {}, {}};
constexpr gr::module::Descriptor                                    kDescriptor = gr::module::makeDescriptor("gr-test-good-conversion", "1.0.0", "LGPL-3.0-or-later", kTables);

} // namespace

extern "C" GNURADIO_EXPORT const gr::module::Descriptor* gr_module_descriptor_v1() noexcept { return &kDescriptor; }
