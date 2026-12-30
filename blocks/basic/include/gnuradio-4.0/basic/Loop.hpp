#ifndef GNURADIO_BASIC_LOOP_HPP
#define GNURADIO_BASIC_LOOP_HPP

#include <chrono>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/DataSet.hpp>
#include <gnuradio-4.0/Port.hpp>
#include <gnuradio-4.0/device/DeviceContext.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>

namespace gr::basic {

inline constexpr std::string_view kStopReasonKey  = "stop_reason"; // on Loop's `result`: "limit", "deadline", "converged", "cancelled" or "error"
inline constexpr std::string_view kPassesKey      = "n_passes";
inline constexpr std::string_view kCancelEndpoint = "cancel"; // a Set to Loop's endpoint ends the running invocation as a value on `cancel` does
inline constexpr std::string_view kErrorKey       = "error";  // on the body's answer on `next`: ends that invocation, its value forwarded on `result`

/// the tags on the value a head takes from `in`, which the region's body and `result` carry for it (its context above all); a region's own keys and the end of stream stay behind
[[nodiscard]] inline property_map invocationTagsAt(InputSpanLike auto& inSpan) {
    property_map tags;
    for (const auto& raw : inSpan.rawTags()) {
        if (raw.index != inSpan.streamIndex) {
            continue;
        }
        for (const auto& [key, value] : gr::Tag(raw).map) {
            const std::string_view name{key};
            if (name != kStopReasonKey && name != kPassesKey && name != kErrorKey && name != gr::tag::kEndOfStream.key()) {
                tags.insert_or_assign(key, value);
            }
        }
    }
    return tags;
}

/**
 * The head of a region: it sends one value into the region's body and waits for the body's answer on an interior back
 * edge, which no scheduler primes. Placed in a synchronous group (DeviceGroup), whose members run depth-first from the
 * group's inputs, a back edge is the last hop of one work() call.
 */
GR_REGISTER_BLOCK(gr::basic::Loop, [T], [ int32_t, float, double, gr::DataSet<float> ])

template<typename T>
struct Loop : Block<Loop<T>, NoTagPropagation> {
    using Description = Doc<R""(@brief the head of a loop region: sends a value into the body on `out`, takes the body's answer back on `next`, and publishes the last value on `result` once a limit or a condition stops it.

An invocation ends with one of these reasons, which `result` carries as a tag with the number of passes:

| reason      | ends                                                                                       |
| ----------- | ------------------------------------------------------------------------------------------ |
| `limit`     | before a pass, after `max_iterations` passes                                               |
| `deadline`  | before a pass, once a pass has ended past `max_duration`                                   |
| `converged` | before a pass, with `test` connected: the value goes out on `test` and `more` answers zero |
| `cancelled` | before its next pass, for each value on `cancel` or a `Set` on the `cancel` endpoint       |
| `error`     | at once, for an answer on `next` tagged `error`; the tag's text is forwarded               |

- `index` carries the number of the pass, from 0, with each value on `out`;
- a value on `cancel` that arrives between invocations ends the next one before its first pass; a `Set` on the `cancel` endpoint with no invocation running is refused;
- `test_first = false` runs the first pass untested (do-while); `max_iterations = 0` publishes the initial value without a pass;
- the head takes its next initial value once it has published a result;
- the tags on an initial value (its context, `ctx_time`) go with its first value on `out` and on `test`, and with its result.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kCounter>;

    PortIn<T, Async, Optional>            in; // Optional: the head, not the framework, ends once its last value is back
    PortIn<T, Async, Optional>            next;
    PortIn<std::uint8_t, Async, Optional> more; // non-zero: go round again, as `math::Comparator` answers
    PortIn<std::uint8_t, Async, Optional> cancel;
    PortOut<T, Async>                     out;
    PortOut<gr::Size_t, Async, Optional>  index;
    PortOut<T, Async, Optional>           test;
    PortOut<T, Async>                     result;

    Annotated<gr::Size_t, "max iterations", Doc<"passes at most; 0 publishes the initial value without a pass">>                                max_iterations = std::numeric_limits<gr::Size_t>::max();
    Annotated<bool, "test first", Doc<"test before the first pass as well (while), else only after each pass (do-while)">>                      test_first     = true;
    Annotated<double, "max duration", Unit<"s">, Doc<"an invocation ends after the pass that exceeds it, on the host's steady clock; 0: none">> max_duration   = 0.;
    Annotated<gr::Size_t, "n passes", Doc<"passes of the running invocation, else of the last one; written by the head, for display">>          n_passes       = 0U;

    GR_MAKE_REFLECTABLE(Loop, in, next, more, cancel, out, index, test, result, max_iterations, test_first, max_duration, n_passes);

    enum class Phase : std::uint8_t { idle, running, testingIn, testingNext }; // a value under test waits, unconsumed, on its input
    Phase                                 _phase           = Phase::idle;
    gr::Size_t                            _passes          = 0U;
    bool                                  _cancelRequested = false;
    property_map                          _invocationTags;
    bool                                  _tagsOnTest = false;
    std::chrono::steady_clock::time_point _invocationStart{};

    void reset() {
        _phase           = Phase::idle;
        _cancelRequested = false;
        _passes          = 0U;
        n_passes         = 0U;
        _invocationTags.clear();
    }

    std::expected<void, gr::Error> start() {
        if (test.isConnected() != more.isConnected()) {
            return std::unexpected(gr::Error("`test` and `more` are connected together or not at all: a condition answers on `more` each value it gets on `test`"));
        }
        this->propertyCallbacks[std::pmr::string(kCancelEndpoint)] = static_cast<BlockBase::PropertyCallback>(&Loop::propertyCallbackCancel);
        return {};
    }

    std::optional<Message> propertyCallbackCancel(Message request) {
        if (message::cmd(request) != message::Command::Set) {
            return gr::toErrorReply(request, "`cancel` takes a Set");
        }
        if (_phase == Phase::idle) {
            return gr::toErrorReply(request, std::format("{}: nothing is running to cancel", this->name.value));
        }
        _cancelRequested = true;
        return request;
    }

    gr::work::Status processBulk(InputSpanLike auto& inSpan, InputSpanLike auto& nextSpan, InputSpanLike auto& moreSpan, InputSpanLike auto& cancelSpan, OutputSpanLike auto& outSpan, OutputSpanLike auto& indexSpan, OutputSpanLike auto& testSpan, OutputSpanLike auto& resultSpan) { return processBulk(device::hostBackend(), inSpan, nextSpan, moreSpan, cancelSpan, outSpan, indexSpan, testSpan, resultSpan); }

    /// the decisions stay on the host: the value moves only through `ctx`, and `more`, a control word, is all it reads back
    gr::work::Status processBulk(device::DeviceContext& ctx, InputSpanLike auto& inSpan, InputSpanLike auto& nextSpan, InputSpanLike auto& moreSpan, InputSpanLike auto& cancelSpan, OutputSpanLike auto& outSpan, OutputSpanLike auto& indexSpan, OutputSpanLike auto& testSpan, OutputSpanLike auto& resultSpan) {
        enum class Step : std::uint8_t { none, pass, testValue, limit, deadline, converged, cancelled, error };
        const bool isCancelled = _cancelRequested || cancelSpan.size() > 0UZ;
        const auto stepAfter   = [&](gr::Size_t passes) {
            if (isCancelled) {
                return Step::cancelled;
            }
            if (passes >= max_iterations.value) {
                return Step::limit;
            }
            if (passes > 0U && max_duration.value > 0. && std::chrono::duration<double>(std::chrono::steady_clock::now() - _invocationStart).count() > max_duration.value) {
                return Step::deadline;
            }
            return test.isConnected() && (test_first.value || passes > 0U) ? Step::testValue : Step::pass;
        };
        const auto errorOfAnswer = [&]() -> std::optional<gr::Tag> {
            const auto atAnswer = [&](const gr::Tag& tag) { return tag.index == nextSpan.streamIndex && tag.map.contains(kErrorKey); };
            const auto tags     = nextSpan.rawTags();
            const auto found    = std::ranges::find_if(tags, atAnswer);
            return found == tags.end() ? std::nullopt : std::optional<gr::Tag>(*found);
        };
        const auto moreAnswer = [&] {
            std::uint8_t answer = 0U;
            ctx.copy(&answer, moreSpan.data(), sizeof(answer));
            return answer;
        };

        const Phase from   = _phase;
        Step        step   = Step::none;
        gr::Size_t  passes = _passes;
        switch (from) {
        case Phase::idle:
            if (inSpan.size() > 0UZ) {
                passes = 0U;
                step   = stepAfter(passes);
            }
            break;
        case Phase::running:
            if (nextSpan.size() > 0UZ) {
                passes = _passes + 1U;
                step   = errorOfAnswer() ? Step::error : stepAfter(passes);
            }
            break;
        case Phase::testingIn:
        case Phase::testingNext:
            if (moreSpan.size() > 0UZ && isCancelled) {
                step = Step::cancelled;
            } else if (moreSpan.size() > 0UZ) {
                step = moreAnswer() != 0U ? Step::pass : Step::converged;
            }
            break;
        }

        const bool ends         = step != Step::none && step != Step::pass && step != Step::testValue;
        const bool goesOut      = step == Step::pass && outSpan.size() > 0UZ && (!index.isConnected() || indexSpan.size() > 0UZ);
        const bool goesToTest   = step == Step::testValue && testSpan.size() > 0UZ;
        const bool goesToResult = ends && resultSpan.size() > 0UZ;
        const bool taken        = goesOut || goesToTest || goesToResult; // a full output leaves the head as it was
        const bool onIn         = from == Phase::idle || from == Phase::testingIn;
        const T*   value        = onIn ? inSpan.data() : nextSpan.data();
        const auto send         = [&](OutputSpanLike auto& to) {
            if constexpr (std::is_trivially_copyable_v<T>) {
                ctx.copy(to.data(), value, sizeof(T));
            } else {
                to[0UZ] = *value;
            }
        };
        if (taken) {
            _passes  = passes;
            n_passes = passes;
            if (from == Phase::idle) {
                _invocationStart = std::chrono::steady_clock::now(); // also without a deadline: one set mid-invocation counts from here
                _invocationTags  = invocationTagsAt(inSpan);
                _tagsOnTest      = false;
            }
        }
        const auto carryTags = [&](OutputSpanLike auto& to) {
            if (!_invocationTags.empty()) {
                to.publishTag(_invocationTags, 0UZ);
            }
        };
        if (goesOut) {
            send(outSpan);
            if (passes == 0U) {
                carryTags(outSpan);
            }
            if (index.isConnected()) {
                ctx.copy(indexSpan.data(), &passes, sizeof(passes));
            }
            _phase = Phase::running;
        } else if (goesToTest) {
            send(testSpan);
            if (!std::exchange(_tagsOnTest, true)) {
                carryTags(testSpan);
            }
            _phase = onIn ? Phase::testingIn : Phase::testingNext;
        } else if (goesToResult) {
            property_map reason = std::exchange(_invocationTags, {});
            reason.insert_or_assign(std::pmr::string(kStopReasonKey), std::string(gr::meta::enumName(step).value_or("")));
            reason.insert_or_assign(std::pmr::string(kPassesKey), passes);
            if (const std::optional<gr::Tag> error = step == Step::error ? errorOfAnswer() : std::nullopt) {
                reason.insert_or_assign(std::pmr::string(kErrorKey), std::string(error->map.value_or<std::string_view>(kErrorKey, "")));
            }
            send(resultSpan);
            resultSpan.publishTag(std::move(reason), 0UZ);
            _phase = Phase::idle;
        }

        const bool        valueLeaves = goesOut || goesToResult;
        const std::size_t nIn         = valueLeaves && onIn ? 1UZ : 0UZ;
        std::ignore                   = inSpan.consume(nIn);
        std::ignore                   = nextSpan.consume(valueLeaves && !onIn ? 1UZ : 0UZ);
        std::ignore                   = moreSpan.consume(taken && (from == Phase::testingIn || from == Phase::testingNext) ? 1UZ : 0UZ);
        std::ignore                   = cancelSpan.consume(goesToResult && step == Step::cancelled && !_cancelRequested ? 1UZ : 0UZ);
        _cancelRequested              = _cancelRequested && !goesToResult;
        outSpan.publish(goesOut ? 1UZ : 0UZ);
        indexSpan.publish(goesOut && index.isConnected() ? 1UZ : 0UZ);
        testSpan.publish(goesToTest ? 1UZ : 0UZ);
        resultSpan.publish(goesToResult ? 1UZ : 0UZ);

        const bool inEnded = inSpan.size() == nIn && gr::endsStreamAt(in, inSpan.streamIndex + inSpan.size());
        return _phase == Phase::idle && inEnded ? gr::work::Status::DONE : gr::work::Status::OK;
    }
};

GR_REGISTER_BLOCK(gr::basic::Case, [T], [ int32_t, float, double, gr::DataSet<float> ])

template<typename T>
struct Case : Block<Case<T>, NoTagPropagation> {
    using Description = Doc<R""(@brief the head of a case region: sends each value into one branch, on `out#k`, and publishes that branch's answer, from `next#k`, on `result`.

| `select`    | branch of each value                                       |
| ----------- | ---------------------------------------------------------- |
| connected   | the `select` value that comes with it                      |
| unconnected | `active_branch`, a setting; a new one takes the next value |

- the head takes the next value only once the selected branch has answered, so results keep the order of their values;
- `out` and `next` hold one port per branch, two unless set, and are sized together, by a setting or by an edge to a port past the end of either;
- a branch outside [0, branches) stops the block with an error; with `select` unconnected and no branch named, the start is refused;
- the head ends once `in`, or a connected `select`, has ended and the last selected branch has answered;
- the tags on a value (its context, `ctx_time`) go with it into the branch and with its result.)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kSwitch>;

    PortIn<T, Async, Optional>              in; // Optional: the head, not the framework, ends once its last value is back
    PortIn<gr::Size_t, Async, Optional>     select;
    std::vector<PortIn<T, Async, Optional>> next = std::vector<PortIn<T, Async, Optional>>(2UZ);
    std::vector<PortOut<T, Async>>          out  = std::vector<PortOut<T, Async>>(2UZ);
    PortOut<T, Async>                       result;

    Annotated<gr::Size_t, "active branch", Doc<"branch of the running, else the last invocation, and with `select` unconnected the branch of each value; the branch count: none">> active_branch = 2U;

    GR_MAKE_REFLECTABLE(Case, in, select, next, out, result, active_branch);

    std::optional<std::size_t> _waitingOn; // the branch whose answer the head waits for
    property_map               _invocationTags;

    void reset() {
        _waitingOn.reset();
        _invocationTags.clear();
    }

    std::expected<void, gr::Error> start() {
        if (!select.isConnected() && active_branch.value >= out.size()) {
            return std::unexpected(gr::Error(std::format("`select` is not connected and active_branch {} names no branch of the {}: each value waits for the branch it names", active_branch.value, out.size())));
        }
        return {};
    }

    std::expected<void, gr::Error> settingsChanged(const property_map& oldSettings, const property_map& newSettings) {
        if (!newSettings.contains("out") && !newSettings.contains("next")) {
            return {};
        }
        if (std::expected<void, gr::Error> paired = resizePairedPorts(out, "out", next, "next", newSettings); !paired) {
            return paired;
        }
        const std::size_t branchCount    = out.size();
        const auto        oldBranchCount = oldSettings.value_or<gr::Size_t>("out", static_cast<gr::Size_t>(branchCount));
        const bool        namedNone      = active_branch.value >= oldBranchCount && !gr::settings::changesValue(oldSettings, newSettings, "active_branch");
        if (namedNone || active_branch.value >= branchCount) {
            active_branch = static_cast<gr::Size_t>(branchCount);
        }
        return {};
    }

    template<InputSpanLike TNext, OutputSpanLike TOut>
    gr::work::Status processBulk(InputSpanLike auto& inSpan, InputSpanLike auto& selectSpan, std::span<TNext>& nextSpans, const std::span<TOut>& outSpans, OutputSpanLike auto& resultSpan) {
        return processBulk(device::hostBackend(), inSpan, selectSpan, nextSpans, outSpans, resultSpan);
    }

    /// the decisions stay on the host: values move only through `ctx`, and `select`, a control word, is all it reads back
    gr::work::Status processBulk(device::DeviceContext& ctx, InputSpanLike auto& inSpan, InputSpanLike auto& selectSpan, auto& nextSpans, auto& outSpans, OutputSpanLike auto& resultSpan) {
        const auto move = [&](T* to, const T* from) {
            if constexpr (std::is_trivially_copyable_v<T>) {
                ctx.copy(to, from, sizeof(T));
            } else {
                *to = *from;
            }
        };
        std::size_t                nIn       = 0UZ;
        std::size_t                nAnswered = 0UZ;
        std::optional<std::size_t> sentTo;
        if (_waitingOn) {
            auto& answer = nextSpans[*_waitingOn];
            if (answer.size() > 0UZ && resultSpan.size() > 0UZ) {
                move(resultSpan.data(), answer.data());
                if (!_invocationTags.empty()) {
                    resultSpan.publishTag(std::exchange(_invocationTags, {}), 0UZ);
                }
                std::ignore = answer.consume(1UZ);
                nAnswered   = 1UZ;
                _waitingOn.reset();
            }
        } else if (inSpan.size() > 0UZ && (selectSpan.size() > 0UZ || !select.isConnected())) {
            gr::Size_t selected = active_branch.value;
            if (select.isConnected()) {
                ctx.copy(&selected, selectSpan.data(), sizeof(selected));
            }
            const std::size_t branch = selected;
            if (branch >= outSpans.size()) [[unlikely]] {
                this->emitErrorMessage("processBulk()", std::format("{} {} names no branch of the {}", select.isConnected() ? "select" : "active_branch", branch, outSpans.size()));
                return gr::work::Status::ERROR;
            }
            if (outSpans[branch].size() > 0UZ) {
                move(outSpans[branch].data(), inSpan.data());
                _invocationTags = invocationTagsAt(inSpan);
                if (!_invocationTags.empty()) {
                    outSpans[branch].publishTag(_invocationTags, 0UZ);
                }
                nIn           = 1UZ;
                sentTo        = branch;
                _waitingOn    = branch;
                active_branch = selected;
            }
        }
        for (std::size_t branch = 0UZ; branch < outSpans.size(); ++branch) {
            outSpans[branch].publish(sentTo == branch ? 1UZ : 0UZ);
        }
        std::ignore = inSpan.consume(nIn);
        std::ignore = selectSpan.consume(select.isConnected() ? nIn : 0UZ);
        resultSpan.publish(nAnswered);

        const bool inEnded     = inSpan.size() == nIn && gr::endsStreamAt(in, inSpan.streamIndex + inSpan.size());
        const bool selectEnded = select.isConnected() && selectSpan.size() == nIn && gr::endsStreamAt(select, selectSpan.streamIndex + selectSpan.size());
        return !_waitingOn && (inEnded || selectEnded) ? gr::work::Status::DONE : gr::work::Status::OK;
    }
};

} // namespace gr::basic

#endif // GNURADIO_BASIC_LOOP_HPP
