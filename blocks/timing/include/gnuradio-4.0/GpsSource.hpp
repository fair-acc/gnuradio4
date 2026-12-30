#ifndef GNURADIO_GPS_SOURCE_HPP
#define GNURADIO_GPS_SOURCE_HPP

#include <array>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/thread/thread_pool.hpp>

#include <gnuradio-4.0/NMEADevice.hpp>
#include <gnuradio-4.0/NMEAParser.hpp>

namespace gr::timing {

GR_REGISTER_BLOCK("gr::timing::GpsSource", gr::timing::GpsSource)

struct GpsSource : gr::Block<GpsSource> {
    using Description = Doc<R"(@brief a GPS/GNSS timing source: reads NMEA sentences from a serial port (`device_path`, empty: auto-detected) on an I/O thread; POSIX, Win32 and WASM (WebSerial).

At each GPS second it emits one sample (`emit_mode` `ppsOnly`) or `sample_rate` samples (`clock`), the first tagged with:

| key                     | value                                                       |
| ----------------------- | ----------------------------------------------------------- |
| `gr:trigger_name`       | `trigger_name`, with `(unlocked)` without a fix             |
| `gr:trigger_time`       | UTC of that second in ns from the fix, else the local clock |
| `gr:trigger_offset`     | 0                                                           |
| `gr:ctx`, `gr:ctx_time` | `context` and the `gr:trigger_time`, when `context` is set  |
| `gr:trigger_meta_info`  | with `emit_meta_info`, the keys below                       |

- `gr:trigger_meta_info`: `geolocation` (a GeoJSON point), `local_time`, `satellites`, `hdop`, `fix_type`, `speed_kmh`, `heading_deg`, and `device_info` with `emit_device_info`;
- a GNSS receiver's PPS output, accurate to well below a microsecond, can also discipline SDRs that lack a time reference of their own.)">;
    using Icon        = gr::BlockIcon<gr::glyph::kGnss, gr::BlockShape::circle>;

    gr::PortOut<std::uint8_t> out;

    Annotated<std::string, "device_path", Doc<"serial device path, empty for auto-detect">>                                       device_path;
    Annotated<std::string, "device_name", Visible, Doc<"resolved device description, set on open">>                               device_name;
    gr::TriggerName                                                                                                               trigger_name = std::string("GPS_PPS");
    gr::Context                                                                                                                   context;
    Annotated<EmitMode, "emit_mode", Visible, Doc<"ppsOnly: 1 sample/PPS, clock: sample_rate samples/s">>                         emit_mode        = EmitMode::ppsOnly;
    Annotated<float, "sample_rate", Visible, Unit<"Hz">, Doc<"1 Hz in ppsOnly, user-defined in clock mode">, Limits<1.f, 100e6f>> sample_rate      = 1.f;
    Annotated<bool, "emit_meta_info", Doc<"include geolocation and satellite details in tags">>                                   emit_meta_info   = true;
    Annotated<bool, "emit_device_info", Doc<"include device_name in trigger_meta_info">>                                          emit_device_info = true;
    Annotated<BaudRate, "baud_rate">                                                                                              baud_rate        = BaudRate::Baud9600;
    Annotated<std::uint32_t, "update_rate_ms", Doc<"GPS update interval request [ms]">>                                           update_rate_ms   = 1000U;

    GR_MAKE_REFLECTABLE(GpsSource, out, device_path, device_name, trigger_name, context, emit_mode, sample_rate, emit_meta_info, emit_device_info, baud_rate, update_rate_ms);

    SerialPort _serialPort;
    NMEAParser _parser;

    gr::thread_pool::PooledIoTask _ioTask;

    void start() {
        _parser = NMEAParser{};
        configureDefaultBaudRate(baud_rate);
        _ioTask.start([this]() { ioReadLoop(); });
    }

    void stop() {
        if (!_ioTask.stopAndJoin()) {
            return;
        }
        _serialPort.close();
    }

    work::Result work(std::size_t requestedWork = std::numeric_limits<std::size_t>::max(), [[maybe_unused]] gr::device::DeviceContext& computeBackend = gr::device::hostBackend()) noexcept {
        if (auto done = this->ioTaskDone(requestedWork, _ioTask)) {
            return *done;
        }
        return {requestedWork, 1UZ, work::Status::OK};
    }

    void publishPps(const GpsFix& fix, std::uint64_t localTimeNs) {
        std::size_t nSamples = (emit_mode == EmitMode::ppsOnly) ? 1UZ : static_cast<std::size_t>(sample_rate);
        auto        span     = out.streamWriter().template tryReserve<SpanReleasePolicy::ProcessNone>(nSamples);
        if (span.empty()) {
            return;
        }
        std::ranges::fill(span, std::uint8_t{0});

        bool locked     = fix.hasTime && fix.fixType != FixType::none;
        auto triggerUtc = locked ? fix.utcTimestampNs : localTimeNs;

        auto tagMap = out.makeTagMap();
        tag::put(tagMap, tag::kTriggerName, locked ? trigger_name.value : trigger_name.value + "(unlocked)");
        tag::put(tagMap, tag::kTriggerTime, triggerUtc);
        tag::put(tagMap, tag::kTriggerOffset, 0.f);

        if (emit_meta_info) {
            auto metaInfo = out.makeTagMap();
            auto geoJson  = out.makeTagMap();
            tag::put(geoJson, "type", std::string("Point"));
            tag::put(geoJson, "coordinates", std::vector<float>{fix.longitude, fix.latitude, fix.altitude});
            tag::put(metaInfo, "geolocation", std::move(geoJson));
            tag::put(metaInfo, "local_time", localTimeNs);
            tag::put(metaInfo, "satellites", fix.satellites);
            tag::put(metaInfo, "hdop", fix.hdop);
            tag::put(metaInfo, "fix_type", std::string(magic_enum::enum_name(fix.fixType)));
            tag::put(metaInfo, "speed_kmh", fix.speedKmh);
            tag::put(metaInfo, "heading_deg", fix.headingDeg);
            if (emit_device_info) {
                tag::put(metaInfo, "device_info", device_name.value);
            }
            tag::put(tagMap, tag::kTriggerMetaInfo, std::move(metaInfo));
        }
        if (!context.value.empty()) {
            tag::put(tagMap, tag::kContext, context.value);
            tag::put(tagMap, tag::kContextTime, triggerUtc);
        }
        out.publishTag(std::move(tagMap), 0UZ);
        span.publish(span.size());

        this->progress->incrementAndGet();
        this->progress->notify_all();
    }

    bool tryOpenSerialPort() {
        if (_serialPort.isOpen()) {
            return true;
        }

        std::string deviceToOpen = device_path.value;

        if (deviceToOpen.empty()) {
            auto deviceResult = autoDetectNMEADevice();
            if (!deviceResult) {
                return false;
            }
            deviceToOpen      = deviceResult->devicePath;
            auto& d           = *deviceResult;
            device_name.value = (d.vendorId != 0) ? std::format("{} [VID:{:04x} PID:{:04x}] {} - {}", d.devicePath, d.vendorId, d.productId, d.vendor, d.model) : d.model.empty() ? d.devicePath : std::format("{} - {}", d.devicePath, d.model);
        } else {
            device_name.value = deviceToOpen;
        }

        auto portResult = SerialPort::open(deviceToOpen, baud_rate);
        if (!portResult) {
            return false;
        }
        _serialPort = std::move(*portResult);
        _parser     = NMEAParser{};
        return true;
    }

    void ioReadLoop() {
        thread_pool::thread::setThreadName(std::format("gps:{}", this->name.value));

        std::string             buffer;
        std::array<char, 512UZ> temp{};

        while (lifecycle::isActive(this->state())) {
            this->applyChangedSettings();

            if (!_serialPort.isOpen()) {
                if (!tryOpenSerialPort()) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    continue;
                }
                std::println("[GPS] serial port opened: {}", device_name.value);
            }

            auto n = _serialPort.read(std::span(temp), std::chrono::milliseconds{update_rate_ms});
            if (n > 0) {
                auto localTime = detail::wallClockNs();
                buffer.append(temp.data(), n);

                std::size_t pos;
                while ((pos = buffer.find('\n')) != std::string::npos) {
                    auto lineView = std::string_view(buffer).substr(0, pos);
                    if (!lineView.empty() && lineView.back() == '\r') {
                        lineView.remove_suffix(1);
                    }

                    if (auto fix = _parser.parseLine(lineView, localTime)) {
                        publishPps(*fix, localTime);
                    }
                    buffer.erase(0, pos + 1);
                }
            }
        }
    }
};

} // namespace gr::timing

#endif // GNURADIO_GPS_SOURCE_HPP
