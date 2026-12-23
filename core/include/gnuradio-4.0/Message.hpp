#ifndef GNURADIO_MESSAGE_HPP
#define GNURADIO_MESSAGE_HPP

#include <gnuradio-4.0/Buffer.hpp>
#include <gnuradio-4.0/CircularBuffer.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/formatter/ValueFormatter.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

#include <cassert>
#include <chrono>
#include <expected>
#include <source_location>
#include <string_view>

namespace gr {

namespace message {
/**
 * @brief Follows the OpenCMW command structure.
 * https://github.com/fair-acc/opencmw-cpp/blob/main/docs/Majordomo_protocol_comparison.pdf
 * derived from: https://rfc.zeromq.org/spec/7/ and https://rfc.zeromq.org/spec/18/
 */
enum class Command : std::uint8_t {
    Invalid     = 0x00,
    Get         = 0x01,
    Set         = 0x02,
    Partial     = 0x03,
    Final       = 0x04,
    Ready       = 0x05, ///< optional for client
    Disconnect  = 0x06, ///< optional for client
    Subscribe   = 0x07, ///< client-only
    Unsubscribe = 0x08, ///< client-only
    Notify      = 0x09, ///< worker-only
    Heartbeat   = 0x0a  ///< optional for client
};

inline constexpr std::string_view kDefaultBlockProtocol = "MDPW03";

namespace key { // header fields; the payload is `gr::tag::kUserData`
inline constexpr DefaultTag<"cmd", std::uint8_t, "", "the gr::message::Command">                                                   kCmd;
inline constexpr DefaultTag<"endpoint", std::string, "", "the property addressed or notified, e.g. Settings">                      kEndpoint;
inline constexpr DefaultTag<"service_name", std::string, "", "unique name of the block addressed or replying; empty: every block"> kServiceName;
inline constexpr DefaultTag<"client_request_id", std::string, "", "the client's request id, mirrored in the reply">                kClientRequestID;
inline constexpr DefaultTag<"error", property_map, "", "the error of a reply, in place of a payload">                              kError;
inline constexpr DefaultTag<"protocol", std::string, "", "protocol name and version, e.g. MDPW03; absent: the default">            kProtocol;
inline constexpr DefaultTag<"rbac", std::string, "", "role-based access-control token; absent: none">                              kRbac;

inline constexpr auto kHeaderKeyList = std::make_tuple(kCmd, kEndpoint, kServiceName, kClientRequestID, kError, kProtocol, kRbac);

// the payload fields of the core properties (`block::property`, `graph::property`, `scheduler::property`); settings stay keyed by setting name
inline constexpr DefaultTag<"heartbeat", std::uint64_t, "ns", "UTC time of a block's heartbeat">                                                  kHeartbeat;
inline constexpr DefaultTag<"state", std::string, "", "lifecycle state name, e.g. RUNNING">                                                       kState;
inline constexpr DefaultTag<"parameters", pmt::Value, "", "setting names to read, or setting values, of a settings context">                      kParameters;
inline constexpr DefaultTag<"failed_to_set", property_map, "", "the settings a context refused, with their values">                               kFailedToSet;
inline constexpr DefaultTag<"contexts", pmt::Value, "", "names of a block's settings contexts">                                                   kContexts;
inline constexpr DefaultTag<"times", pmt::Value, "ns", "activation times of a block's settings contexts">                                         kTimes;
inline constexpr DefaultTag<"warning", std::string, "", "a refusal or loss a block reports, and went on">                                         kWarning;
inline constexpr DefaultTag<"types", pmt::Value, "", "registered block or scheduler type names">                                                  kTypes;
inline constexpr DefaultTag<"unique_name", std::string, "", "unique name of the block addressed, created, grouped or whose port is exported">     kUniqueName;
inline constexpr DefaultTag<"unique_names", pmt::Value, "", "unique names of the blocks to group">                                                kUniqueNames;
inline constexpr DefaultTag<"serialization_format", std::string, "", "yaml: the reply carries GRC YAML text; otherwise a map">                    kSerializationFormat;
inline constexpr DefaultTag<"port_direction", std::string, "", "input or output">                                                                 kPortDirection;
inline constexpr DefaultTag<"port_name", std::string, "", "name of the inner port to export">                                                     kPortName;
inline constexpr DefaultTag<"export_flag", bool, "", "true: export the port; false: withdraw it">                                                 kExportFlag;
inline constexpr DefaultTag<"exported_name", std::string, "", "name of the port on the subgraph; empty: the inner name">                          kExportedName;
inline constexpr DefaultTag<"type", std::string, "", "registered type name of the block to create">                                               kType;
inline constexpr DefaultTag<"properties", property_map, "", "initial settings of the block to create">                                            kProperties;
inline constexpr DefaultTag<"yaml", std::string, "", "a block or graph as GRC YAML text; in an emplace request, in place of type and properties"> kYaml;
inline constexpr DefaultTag<"target_graph", std::string, "", "unique name of the (sub)graph a change applies to; absent: the root graph">         kTargetGraph;
inline constexpr DefaultTag<"source_block", std::string, "", "unique name of an edge's source block">                                             kSourceBlock;
inline constexpr DefaultTag<"source_port", std::string, "", "name of an edge's source port">                                                      kSourcePort;
inline constexpr DefaultTag<"destination_block", std::string, "", "unique name of an edge's destination block">                                   kDestinationBlock;
inline constexpr DefaultTag<"destination_port", std::string, "", "name of an edge's destination port">                                            kDestinationPort;
inline constexpr DefaultTag<"min_buffer_size", gr::Size_t, "", "minimum buffer size of an edge; undefined_Size: the default">                     kMinBufferSize;
inline constexpr DefaultTag<"weight", std::int32_t, "", "scheduling weight of an edge">                                                           kWeight;
inline constexpr DefaultTag<"edge_name", std::string, "", "name of an edge">                                                                      kEdgeName;
inline constexpr DefaultTag<"original_scheduler_state", std::int32_t, "", "the scheduler's lifecycle state before the graph was exchanged">       kOriginalSchedulerState;
inline constexpr DefaultTag<"replaced_block_unique_name", std::string, "", "unique name of the block that was replaced">                          kReplacedBlockUniqueName;

inline constexpr auto kPayloadKeyList = std::make_tuple(kHeartbeat, kState, kParameters, kFailedToSet, kContexts, kTimes, kWarning, kTypes, kUniqueName, kUniqueNames, kSerializationFormat, kPortDirection, kPortName, kExportFlag, kExportedName, kType, kProperties, kYaml, kTargetGraph, kSourceBlock, kSourcePort, kDestinationBlock, kDestinationPort, kMinBufferSize, kWeight, kEdgeName, kOriginalSchedulerState, kReplacedBlockUniqueName);
static_assert(std::apply([](const auto&... keys) { return (tag::hasCanonicalKey(keys) && ...); }, std::tuple_cat(kHeaderKeyList, kPayloadKeyList)), "every message key has a canonical key of the same unit and wire type");
static_assert(std::ranges::is_permutation(std::apply([](const auto&... keys) { return std::array{std::string_view(keys)...}; }, std::tuple_cat(kHeaderKeyList, kPayloadKeyList)), std::span(pmt::keys::kCanonical).subspan(pmt::keys::kFirstMessageKeyId - 1U, pmt::keys::kFirstAppendedTagKeyId - pmt::keys::kFirstMessageKeyId) | std::views::transform(&pmt::keys::CanonicalKey::name)), "the canonical ids from kFirstMessageKeyId to kFirstAppendedTagKeyId are exactly the message keys");
} // namespace key

} // namespace message

/**
 * A message of OpenCMW's Majordomo protocol, held as a `ValueMap`: its header under `message::key`, its payload under `tag::kUserData`, or, for a failed reply, `message::key::kError` in place of the payload.
 * Build one with `message::make`, read it with `message::cmd`, `message::endpoint`, ..., `message::data`.
 */
using Message = property_map;

/// a port of kind `MESSAGE`; `PortType` is not visible here, `Port.hpp` includes this header
template<typename TPort>
concept MessagePortLike = std::same_as<typename std::remove_cvref_t<TPort>::value_type, Message> && (std::remove_cvref_t<TPort>::kPortType == std::remove_cv_t<decltype(std::remove_cvref_t<TPort>::kPortType)>::MESSAGE);

/** where `gr::emit` addresses a message; designated initialisers keep `endpoint` and `serviceName` from being swapped, e.g. `{.endpoint = "Settings", .serviceName = ""}` */
struct MessageTarget {
    std::string_view endpoint;
    std::string_view serviceName     = "";
    std::string_view clientRequestID = "";
};

/// the reads assert the wire type of a present field (no validation at the boundary); an absent optional field reads as the protocol's default
namespace message {
namespace detail {
[[nodiscard]] inline std::string_view headerText(const ValueMapView& message, std::string_view key) noexcept {
    const std::optional<std::string_view> value = message.get_if<std::string_view>(key);
    assert((value.has_value() || !message.contains(key)) && "a message header field is a string");
    return value.value_or(std::string_view{});
}
} // namespace detail

[[nodiscard]] inline Command cmd(const ValueMapView& message) noexcept {
    const std::uint8_t* command = message.get_if<std::uint8_t>(std::string_view(key::kCmd));
    assert(command != nullptr && *command <= std::to_underlying(Command::Heartbeat) && "a message carries its command");
    return command != nullptr ? static_cast<Command>(*command) : Command::Invalid;
}

[[nodiscard]] inline std::string_view endpoint(const ValueMapView& message) noexcept { return detail::headerText(message, key::kEndpoint); }
[[nodiscard]] inline std::string_view serviceName(const ValueMapView& message) noexcept { return detail::headerText(message, key::kServiceName); }
[[nodiscard]] inline std::string_view clientRequestID(const ValueMapView& message) noexcept { return detail::headerText(message, key::kClientRequestID); }
[[nodiscard]] inline std::string_view rbac(const ValueMapView& message) noexcept { return detail::headerText(message, key::kRbac); }

[[nodiscard]] inline std::string_view protocol(const ValueMapView& message) noexcept {
    const std::string_view name = detail::headerText(message, key::kProtocol);
    return name.empty() ? kDefaultBlockProtocol : name;
}

inline constexpr std::string_view kErrorMessage  = "message";  // the fields of `key::kError`
inline constexpr std::string_view kErrorLocation = "location"; // `file:line` of the sender
inline constexpr std::string_view kErrorTime     = "time";     // ns since the epoch

/// the payload, an empty map if absent; or the error of a failed reply, whose call site stays in the map as text
[[nodiscard]] inline std::expected<ValueMapView, Error> data(const ValueMapView& message) {
    if (const std::optional<ValueMapView> error = message.get_if<ValueMapView>(std::string_view(key::kError))) {
        const std::uint64_t* timeNs = error->get_if<std::uint64_t>(kErrorTime);
        const auto           time   = std::chrono::system_clock::time_point{std::chrono::duration_cast<std::chrono::system_clock::duration>(std::chrono::nanoseconds{timeNs != nullptr ? *timeNs : 0U})};
        return std::unexpected(Error(error->get_if<std::string_view>(kErrorMessage).value_or(std::string_view{}), log::CallSite{0, ""}, time));
    }
    return message.get_if<ValueMapView>(std::string_view(tag::kUserData)).value_or(ValueMapView{});
}

[[nodiscard]] inline property_map errorEntry(const Error& error) {
    const auto timeNs = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(error.errorTime.time_since_epoch()).count());
    return property_map{{kErrorMessage, error.message}, {kErrorLocation, error.location()}, {kErrorTime, timeNs}};
}

namespace detail {
inline constexpr std::uint32_t kRecordHeadroomBytes = 256U; // the header fields' record headers and alignment, beyond their text

/// an empty service name or client request id is left out; reserves room for a payload of `payloadBytes`, so that building a message allocates once
[[nodiscard]] inline Message header(Command command, const MessageTarget& target, std::uint32_t payloadBytes = 0U) {
    constexpr std::uint32_t kEntries = 5U; // cmd, endpoint, service name, client request id, payload or error
    Message                 message;
    message.reserve(kEntries, kRecordHeadroomBytes + payloadBytes + static_cast<std::uint32_t>(target.endpoint.size() + target.serviceName.size() + target.clientRequestID.size()));
    message.insert_or_assign(std::string_view(key::kCmd), std::to_underlying(command));
    message.insert_or_assign(std::string_view(key::kEndpoint), target.endpoint);
    if (!target.serviceName.empty()) {
        message.insert_or_assign(std::string_view(key::kServiceName), target.serviceName);
    }
    if (!target.clientRequestID.empty()) {
        message.insert_or_assign(std::string_view(key::kClientRequestID), target.clientRequestID);
    }
    return message;
}
} // namespace detail

[[nodiscard]] inline Message make(Command command, const MessageTarget& target, property_map payload = {}) {
    Message message = detail::header(command, target, static_cast<std::uint32_t>(payload.blob().size()));
    message.insert_or_assign(std::string_view(tag::kUserData), std::move(payload));
    return message;
}

[[nodiscard]] inline Message make(Command command, const MessageTarget& target, const Error& error) {
    Message message = detail::header(command, target);
    message.insert_or_assign(std::string_view(key::kError), errorEntry(error));
    return message;
}
} // namespace message

/// `request` turned into its reply carrying `payload`, for a property callback to return; moves from `request`
[[nodiscard]] inline Message toReply(Message& request, property_map payload) {
    request.erase(std::string_view(message::key::kError));
    request.insert_or_assign(std::string_view(tag::kUserData), std::move(payload));
    return std::move(request);
}

/// `request` turned into its error reply, for a property callback to return; moves from `request`
[[nodiscard]] inline Message toErrorReply(Message& request, const Error& error) {
    request.erase(std::string_view(tag::kUserData));
    request.insert_or_assign(std::string_view(message::key::kError), message::errorEntry(error));
    return std::move(request);
}

[[nodiscard]] inline Message toErrorReply(Message& request, std::string_view text, log::CallSite location = {}) { return toErrorReply(request, Error(text, location)); }

namespace detail {
template<message::Command cmd, MessagePortLike TPort>
void emit(TPort& port, Message message) {
    using enum gr::message::Command;
    static_assert(TPort::kIsMultiProducer, "emit() requires a multi-producer message port");
    BufferWriterLike auto writer  = port.streamWriter().buffer().new_writer();
    WriterSpanLike auto   msgSpan = cmd == Notify ? writer.template tryReserve<SpanReleasePolicy::ProcessAll>(1UZ) : writer.template reserve<SpanReleasePolicy::ProcessAll>(1UZ);
    if (msgSpan.empty()) {
        return;
    }
    msgSpan[0] = std::move(message);
    msgSpan.publish(1UZ);
}
} // namespace detail

/** sends a message on a multi-producer message port, from any thread; `Notify` drops when the port is full, every other command waits for space */
template<message::Command cmd = message::Command::Notify>
void emit(MessagePortLike auto& port, property_map data, const MessageTarget& target) {
    if (port.isConnected()) {
        detail::emit<cmd>(port, message::make(cmd, target, std::move(data)));
    }
}

template<message::Command cmd = message::Command::Notify>
void emit(MessagePortLike auto& port, std::initializer_list<std::pair<std::string_view, Value>> data, const MessageTarget& target) {
    if (port.isConnected()) {
        detail::emit<cmd>(port, message::make(cmd, target, property_map(data)));
    }
}

template<message::Command cmd = message::Command::Notify>
void emit(MessagePortLike auto& port, const Error& error, const MessageTarget& target) {
    if (port.isConnected()) {
        detail::emit<cmd>(port, message::make(cmd, target, error));
    }
}

} // namespace gr

template<>
struct std::formatter<gr::Error> {
    char presentation = 's';

    constexpr auto parse(format_parse_context& ctx) -> decltype(ctx.begin()) {
        auto it = ctx.begin(), end = ctx.end();
        if (it != end && (*it == 'f' || *it == 't' || *it == 's')) {
            presentation = *it++;
        }
        if (it != end && *it != '}') {
            gr::rejectFormatSpecifier("gr::Error");
        }
        return it;
    }

    // 's' (default) and 'f': "{file}:{line}: {message}"; 't': the ISO time first
    template<typename FormatContext>
    auto format(const gr::Error& err, FormatContext& ctx) const {
        std::string text = presentation == 't' ? err.timeText() + ": " : std::string{};
        gr::appendText(text, err);
        return std::ranges::copy(text, ctx.out()).out;
    }
};

template<>
struct std::formatter<gr::message::Command> {
    constexpr auto parse(format_parse_context& ctx) -> decltype(ctx.begin()) { return ctx.begin(); }

    template<typename FormatContext>
    auto format(const gr::message::Command& command, FormatContext& ctx) const -> decltype(ctx.out()) {
        return std::format_to(ctx.out(), "{}", gr::meta::enumName(command).value_or(""));
    }
};

inline std::ostream& operator<<(std::ostream& os, const gr::message::Command& command) { return os << gr::meta::enumName(command).value_or(""); }

#endif // include guard
