#include <array>
#include <charconv>
#include <span>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/SchedulerModel.hpp>

namespace good {

template<typename T>
auto factor(const gr::property_map& params) {
    T factor = 1;
    if (auto it = params.find("factor"); it != params.end()) {
        const gr::Value variant = (*it).second; // ValueMap iter yields ValueView; get_if<T> on inline scalar T works on ValueView
        auto            ptr     = gr::checked_access_ptr{variant.template get_if<T>()};
        if (ptr != nullptr) {
            factor = *ptr;
        }
    }
    return factor;
}

template<typename T>
class math_base {
protected:
    T _factor = static_cast<T>(1.0f);

public:
    gr::PortIn<T, gr::RequiredSamples<1, 1024>>  in;
    gr::PortOut<T, gr::RequiredSamples<1, 1024>> out;

    math_base() = delete;

    explicit math_base(const gr::property_map& params) : _factor(factor<T>(params)) {}
};

template<typename T>
class multiply : public gr::Block<multiply<T>>, public math_base<T> {
public:
    using math_base<T>::math_base;
    using math_base<T>::in;
    using math_base<T>::out;

    GR_MAKE_REFLECTABLE(multiply, in, out);

    template<gr::meta::t_or_simd<T> V>
    [[nodiscard]] constexpr auto processOne(const V& a) const noexcept {
        return a * math_base<T>::_factor;
    }
};

template<typename T>
class divide : public gr::Block<divide<T>>, public math_base<T> {
public:
    using math_base<T>::math_base;
    using math_base<T>::in;
    using math_base<T>::out;

    GR_MAKE_REFLECTABLE(divide, in, out);

    template<gr::meta::t_or_simd<T> V>
    [[nodiscard]] constexpr auto processOne(const V& a) const noexcept {
        return a / math_base<T>::_factor;
    }
};

} // namespace good

namespace bts = gr::traits::block;

static_assert(bts::all_input_ports<good::multiply<float>>::size == 1);
static_assert(std::is_same_v<bts::all_input_port_types<good::multiply<float>>, gr::meta::typelist<float>>);
static_assert(bts::stream_input_ports<good::multiply<float>>::size == 1);
static_assert(std::is_same_v<bts::stream_input_port_types<good::multiply<float>>, gr::meta::typelist<float>>);
static_assert(bts::all_output_ports<good::multiply<float>>::size == 1);
static_assert(std::is_same_v<bts::all_output_port_types<good::multiply<float>>, gr::meta::typelist<float>>);
static_assert(bts::stream_output_ports<good::multiply<float>>::size == 1);
static_assert(std::is_same_v<bts::stream_output_port_types<good::multiply<float>>, gr::meta::typelist<float>>);

namespace good {

class GoodMathScheduler : public gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::multiThreaded> {
public:
    explicit GoodMathScheduler(const gr::property_map& = {}) : gr::scheduler::Simple<gr::scheduler::ExecutionPolicy::multiThreaded>({}) {}
};

} // namespace good

namespace {

constexpr std::array                                                kBlocks{gr::module::instanceEntry<good::multiply<float>>(), gr::module::instanceEntry<good::multiply<double>>(), gr::module::instanceEntry<good::divide<float>>(), gr::module::instanceEntry<good::divide<double>>()};
constexpr std::array                                                kSchedulers{gr::module::instanceEntry<good::GoodMathScheduler>()};
constexpr std::array<std::span<const gr::module::InstanceEntry>, 1> kUnits{std::span<const gr::module::InstanceEntry>{kBlocks}};
constexpr gr::module::Tables                                        kTables{kUnits, kSchedulers, {}};
constexpr gr::module::Descriptor                                    kDescriptor = gr::module::makeDescriptor("gr-test-good-math", "1.0.0", "LGPL-3.0-or-later", kTables);

} // namespace

extern "C" GNURADIO_EXPORT const gr::module::Descriptor* gr_module_descriptor_v1() noexcept { return &kDescriptor; }
