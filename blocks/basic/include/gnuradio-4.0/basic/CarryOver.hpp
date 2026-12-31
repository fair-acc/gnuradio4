#ifndef GNURADIO_BASIC_CARRY_OVER_HPP
#define GNURADIO_BASIC_CARRY_OVER_HPP

#include <algorithm>
#include <optional>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/DataSet.hpp>
#include <gnuradio-4.0/basic/Loop.hpp>

namespace gr::basic {

GR_REGISTER_BLOCK(gr::basic::CarryOver, [T], [gr::DataSet<float>])

template<typename T>
struct CarryOver : gr::Block<CarryOver<T>> {
    using Description = gr::Doc<R""(Drives a Loop region from its own results: sends in an input, then the region's result again and again, until `max_passes` passes are done.

- `out` goes to the region, `back` returns its result;
- the passes the results report add up; at `max_passes` it starts over from the next input;
- an input waits while a result is due.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kCounter>;

    gr::PortIn<T>                          in;
    gr::PortIn<T, gr::Async, gr::Optional> back;
    gr::PortOut<T, gr::Async>              out;

    gr::Annotated<gr::Size_t, "max passes", gr::Doc<"passes after which it starts over">, gr::Visible, gr::Limits<gr::Size_t{1U}, gr::Size_t{1U << 20U}>> max_passes = 200U;

    GR_MAKE_REFLECTABLE(CarryOver, in, back, out, max_passes);

    gr::Size_t       _passes  = 0U; // reported by the results since the last start
    bool             _waiting = false;
    std::optional<T> _carried;

    void start() {
        _passes  = 0U;
        _waiting = false;
        _carried.reset();
    }

    gr::work::Status processBulk(gr::InputSpanLike auto& inputs, gr::InputSpanLike auto& results, gr::OutputSpanLike auto& outputs) {
        std::size_t nResults = 0UZ;
        std::size_t nSent    = 0UZ;
        for (; nSent < inputs.size() && nSent < outputs.size(); ++nSent) {
            while (_waiting && nResults < results.size()) {
                const auto passesOf = [&](const gr::Tag& tag) { return tag.index == results.streamIndex + nResults && tag.map.contains(kPassesKey); };
                const auto tags     = results.rawTags();
                const auto tag      = std::ranges::find_if(tags, passesOf);
                if (tag != tags.end()) { // without passes it is no Loop's result but the value the scheduler primes a feedback loop with
                    _passes += gr::Tag(*tag).map.template value_or<gr::Size_t>(kPassesKey, 0U);
                    _carried = results[nResults];
                    _waiting = false;
                }
                ++nResults;
            }
            if (_waiting) {
                break;
            }
            if (!_carried || _passes >= max_passes) {
                _carried = inputs[nSent];
                _passes  = 0U;
            }
            outputs[nSent] = *_carried;
            _waiting       = true;
        }
        std::ignore = inputs.consume(nSent);
        std::ignore = results.consume(nResults);
        outputs.publish(nSent);
        return gr::work::Status::OK;
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_CARRY_OVER_HPP
