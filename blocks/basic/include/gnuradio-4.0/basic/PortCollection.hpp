#ifndef GNURADIO_BASIC_PORTCOLLECTION_HPP
#define GNURADIO_BASIC_PORTCOLLECTION_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <expected>
#include <format>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

namespace gr::basic::detail {

/** `nPorts` 0: a port list, sized at run time; N: N ports fixed at compile time */
template<typename TPort, std::size_t nPorts>
using PortsOf = std::conditional_t<nPorts == 0UZ, std::vector<TPort>, std::array<TPort, nPorts>>;

/** the ports a block starts with, each configured by `config`: `listDefault` of them in a list, else nPorts */
template<typename TPort, std::size_t nPorts>
[[nodiscard]] PortsOf<TPort, nPorts> makePorts(std::size_t listDefault, PortConfig config = {}) {
    if constexpr (nPorts == 0UZ) {
        std::vector<TPort> ports;
        std::ignore = resizePorts(ports, listDefault, config); // an empty list holds no connected port to refuse
        return ports;
    } else {
        return [&]<std::size_t... index>(std::index_sequence<index...>) { return PortsOf<TPort, nPorts>{((void)index, TPort(config))...}; }(std::make_index_sequence<nPorts>());
    }
}

inline constexpr gr::Size_t kMaxRunLength = 1U << 24U;

[[nodiscard]] inline property_map sampleRateTag(float rate) { return property_map{{std::string(gr::tag::kSampleRate.key()), rate}}; }

/** the data pointers of a port set, for a kernel that indexes ports by number */
template<typename TPointer>
[[nodiscard]] std::array<TPointer, gr::port::kMaxPorts> dataOf(auto& spans) noexcept {
    std::array<TPointer, gr::port::kMaxPorts> pointers{};
    for (std::size_t port = 0UZ; port < spans.size(); ++port) {
        pointers[port] = spans[port].data();
    }
    return pointers;
}

/** true when a connected port's buffer holds `chunk` samples; else the block reports `what` and stops */
[[nodiscard]] bool chunkFitsBuffer(auto& block, const auto& port, std::size_t chunk, std::string_view what) {
    if (port.isConnected() && chunk > port.bufferSize()) [[unlikely]] {
        block.emitErrorMessage("settingsChanged()", std::format("{} exceeds the buffer of {} samples", what, port.bufferSize()));
        block.requestStop();
        return false;
    }
    return true;
}

} // namespace gr::basic::detail

#endif // GNURADIO_BASIC_PORTCOLLECTION_HPP
