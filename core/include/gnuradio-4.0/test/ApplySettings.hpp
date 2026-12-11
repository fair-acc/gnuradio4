#ifndef GNURADIO_TEST_APPLY_SETTINGS_HPP
#define GNURADIO_TEST_APPLY_SETTINGS_HPP

#include <tuple>

#include <gnuradio-4.0/Tag.hpp>

namespace gr::testing {

template<typename TBlock>
[[nodiscard]] property_map applySettings(TBlock& block, const property_map& parameters) {
    property_map refused = block.settings().set(parameters);
    std::ignore          = block.settings().activateContext();
    std::ignore          = block.settings().applyStagedParameters();
    return refused;
}

} // namespace gr::testing

#endif // GNURADIO_TEST_APPLY_SETTINGS_HPP
