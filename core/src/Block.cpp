#include <gnuradio-4.0/Block.hpp>

namespace gr {

namespace {
[[nodiscard]] Message unsupportedCommand(const BlockBase& block, Message& message, log::CallSite location = {}) { return toErrorReply(message, gr::format("block {} property {} does not implement command {}, msg: {}", block.cbUniqueName(), message.endpoint, message.cmd, message), location); }

[[nodiscard]] Message missingData(const BlockBase& block, Message& message, log::CallSite location = {}) { return toErrorReply(message, gr::format("block {} (aka. {}) cannot set {} w/o data msg: {}", block.cbUniqueName(), block.cbName(), message.endpoint, message), location); }

/// the context and its time, each under its full key or else its short key; nullopt without a context string
[[nodiscard]] std::optional<SettingsCtx> settingsCtxOf(const property_map& data) {
    std::optional<std::string_view> context = data.get_if<std::string_view>(std::string_view{gr::tag::kContext});
    if (!context.has_value()) {
        context = data.get_if<std::string_view>(gr::tag::kContext.shortKey());
    }
    if (!context.has_value()) {
        return std::nullopt;
    }
    const std::uint64_t* time = data.get_if<std::uint64_t>(std::string_view{gr::tag::kContextTime});
    if (time == nullptr) {
        time = data.get_if<std::uint64_t>(gr::tag::kContextTime.shortKey());
    }
    return SettingsCtx{.time = time != nullptr ? *time : 0U, .context = std::string(*context)};
}
} // namespace

void BlockBase::emitMessage(std::string_view endpoint, property_map message, std::string_view clientRequestID) noexcept { emit(_accessors->messageOut(_blockSelf), std::move(message), {.endpoint = endpoint, .serviceName = cbUniqueName(), .clientRequestID = clientRequestID}); }

void BlockBase::notifyListeners(std::string_view endpoint, const property_map& message) noexcept {
    const auto it = propertySubscriptions.find(endpoint); // transparent lookup, no std::string temporary
    if (it != propertySubscriptions.end()) {
        for (const auto& clientID : it->second) {
            emitMessage(endpoint, message, clientID);
        }
    }
}

void BlockBase::emitErrorMessage(std::string_view endpoint, std::string_view errorMsg, std::string_view clientRequestID, log::CallSite location) noexcept { emitErrorMessage(endpoint, Error(errorMsg, location), clientRequestID); }

void BlockBase::emitErrorMessage(std::string_view endpoint, Error e, std::string_view clientRequestID) noexcept { emit(_accessors->messageOut(_blockSelf), std::move(e), {.endpoint = endpoint, .serviceName = cbUniqueName(), .clientRequestID = clientRequestID}); }

void BlockBase::reportRefusedSettings(const property_map& refused) noexcept {
    if (refused.empty()) [[likely]] {
        return;
    }
    reportRefusedSettings(gr::format("settings refused, previous values kept: {}", refused));
}

void BlockBase::reportRefusedSettings(std::string_view reason) noexcept {
    gr::log::warning("{}: {}", cbName(), reason);
    emitMessage("settings", property_map{{"error", std::string(reason)}});
}

void BlockBase::publishPendingNotifications() {
    if (std::optional<property_map> appliedParameters = cbSettings().takeDeferredNotification()) {
        if (!appliedParameters->empty()) {
            notifyListeners(block::property::kStagedSetting, *appliedParameters);
        }
        if (propertySubscriptions.contains(block::property::kSetting)) {
            notifyListeners(block::property::kSetting, cbSettings().get());
        }
    }

    // skip the heartbeat property_map when nobody is subscribed — the common MCU case, where
    // building (and discarding) it every cycle would otherwise be a steady-state allocation.
    if (propertySubscriptions.contains(block::property::kHeartbeat)) {
        using namespace std::chrono;
        const auto nanosecondsCount = static_cast<uint64_t>(duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count());
        notifyListeners(block::property::kHeartbeat, property_map{{"heartbeat", nanosecondsCount}});
    }
}

void BlockBase::initStandardPropertyCallbacks() noexcept {
    auto* alloc = propertyCallbacks.get_allocator().resource();
    auto  add   = [&](std::string_view key, PropertyCallback cb) { propertyCallbacks.try_emplace(std::pmr::string(key, alloc), cb); };
    add(block::property::kHeartbeat, &BlockBase::propertyCallbackHeartbeat);
    add(block::property::kEcho, &BlockBase::propertyCallbackEcho);
    add(block::property::kLifeCycleState, &BlockBase::propertyCallbackLifecycleState);
    add(block::property::kSetting, &BlockBase::propertyCallbackSettings);
    add(block::property::kStagedSetting, &BlockBase::propertyCallbackStagedSettings);
    add(block::property::kStoreDefaults, &BlockBase::propertyCallbackStoreDefaults);
    add(block::property::kResetDefaults, &BlockBase::propertyCallbackResetDefaults);
    add(block::property::kActiveContext, &BlockBase::propertyCallbackActiveContext);
    add(block::property::kSettingsCtx, &BlockBase::propertyCallbackSettingsCtx);
    add(block::property::kSettingsContexts, &BlockBase::propertyCallbackSettingsContexts);
    add(block::property::kMetaInformation, &BlockBase::propertyCallbackMetaInformation);
    add(block::property::kUiConstraints, &BlockBase::propertyCallbackUiConstraints);
}

void BlockBase::processMessages([[maybe_unused]] const MsgPortInBuiltin& port, std::span<const Message> messages) {
    using enum gr::message::Command;
    assert(std::addressof(port) == std::addressof(_accessors->messageIn(_blockSelf)) && "got a message on wrong port");
    const std::string_view uniqueName = cbUniqueName();

    for (const auto& message : messages) {
        if (!message.serviceName.empty() && message.serviceName != uniqueName && message.serviceName != cbName()) {
            continue;
        }

        auto it = propertyCallbacks.find(message.endpoint);
        if (it == propertyCallbacks.end()) {
            continue;
        }

        if (message.cmd == Subscribe || message.cmd == Unsubscribe) {
            const auto alloc = propertySubscriptions.get_allocator();
            if (message.cmd == Subscribe) {
                if (!message.clientRequestID.empty()) {
                    propertySubscriptions[std::pmr::string(message.endpoint, alloc)].insert(std::pmr::string(message.clientRequestID, alloc));
                }
            } else if (const auto subscribed = propertySubscriptions.find(message.endpoint); subscribed != propertySubscriptions.end()) {
                subscribed->second.erase(std::pmr::string(message.clientRequestID, alloc));
                if (subscribed->second.empty()) {
                    propertySubscriptions.erase(subscribed); // keeps `contains()` the "anyone subscribed?" check of publishPendingNotifications
                }
            }
            continue;
        }
        BlockBase::PropertyCallback callback = it->second;

        std::optional<Message> retMessage;
#if __cpp_exceptions
        try {
            retMessage = (this->*callback)(message);
        } catch (const gr::exception& e) {
            retMessage       = Message{message};
            retMessage->data = std::unexpected(Error(e));
        } catch (const std::exception& e) {
            retMessage       = Message{message};
            retMessage->data = std::unexpected(Error(e));
        } catch (...) {
            retMessage       = Message{message};
            retMessage->data = std::unexpected(Error(gr::format("unknown exception in Block {} property '{}'\n request message: {} ", uniqueName, message.endpoint, message)));
        }
#else
        retMessage = (this->*callback)(message);
#endif

        if (!retMessage.has_value()) {
            continue;
        }

        sendReply(std::move(*retMessage), uniqueName);
    }
}

void BlockBase::sendReply(Message reply, std::string_view serviceName) {
    reply.cmd                 = message::Command::Final;
    reply.serviceName         = serviceName;
    MsgPortOutBuiltin& msgOut = _accessors->messageOut(_blockSelf);
    if (!msgOut.isConnected()) {
        return; // an unconnected msgOut has a zero-capacity buffer: the reply is dropped
    }
    WriterSpanLike auto msgSpan = msgOut.streamWriter().tryReserve<SpanReleasePolicy::ProcessAll>(1UZ);
    if (msgSpan.empty()) [[unlikely]] {
        if (std::has_single_bit(++_repliesDroppedOnFullMsgOut)) { // a reader that lags is a runtime condition: warn at 1, 2, 4, … drops
            gr::log::warning("block '{}': msgOut is full, {} replies dropped so far (latest: '{}')", cbUniqueName(), _repliesDroppedOnFullMsgOut, reply.endpoint);
        }
        return;
    }
    msgSpan[0] = std::move(reply);
}

std::optional<Message> BlockBase::propertyCallbackHeartbeat(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set || message.cmd == Get) {
        auto nanosecondsCount = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
        message.data          = property_map{{"heartbeat", nanosecondsCount}};
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackEcho(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set) {
        return message; // mirror message as is
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackLifecycleState(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set) {
        const std::optional<std::string_view> stateName = message.data.has_value() ? message.data->get_if<std::string_view>("state") : std::nullopt;
        if (!stateName.has_value()) {
            return toErrorReply(message, gr::format("propertyCallbackLifecycleState - cannot set block state w/o 'state' string, msg: {}", message));
        }

        const auto state = gr::meta::parseEnum<lifecycle::State>(*stateName);
        if (!state.has_value()) {
            return toErrorReply(message, gr::format("propertyCallbackLifecycleState - invalid lifecycle::State conversion from {}, msg: {}", *stateName, message));
        }

        if (auto e = cbChangeStateTo(state.value()); !e) {
            return toErrorReply(message, gr::format("propertyCallbackLifecycleState - error in state transition - what: {}", e.error().message));
        }

        return std::nullopt;
    }

    if (message.cmd == Get) {
        message.data = property_map{{"state", std::string(gr::meta::enumName(cbState()).value_or(""))}};
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackSettings(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set) { // only staged: settings are applied at the next work(...) call, which decouples real-time from non-real-time
        std::optional<Message> staged = propertyCallbackStagedSettings(std::move(message));
        return staged.has_value() && !staged->data.has_value() ? std::move(staged) : std::nullopt;
    }

    if (message.cmd == Get) {
        message.data = cbSettings().get();
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackStagedSettings(Message message) {
    using enum gr::message::Command;
    const auto keys = [](const property_map& map) { return gr::join(map | std::views::transform([](const auto& entry) { return entry.first; })); };

    if (message.cmd == Set) {
        if (!message.data.has_value()) {
            return missingData(*this, message);
        }

        property_map notSet = cbSettings().setStaged(*message.data);
        if (message.serviceName.empty() && !notSet.empty()) {
            const property_map available = cbSettings().get();
            std::ignore                  = gr::pmt::erase_if(notSet, [&available](const auto& entry) { return !available.contains(entry.first); });
        }
        property_map stagedParameter = cbSettings().stagedParameters();

        if (notSet.empty()) {
            if (!message.clientRequestID.empty()) {
                message.cmd  = Final;
                message.data = std::move(stagedParameter);
                return message;
            }
            return std::nullopt;
        }

        return toErrorReply(message, gr::format("propertyCallbackStagedSettings - could not set fields: {}\nvs. available: {}", keys(notSet), keys(cbSettings().get())));
    }

    if (message.cmd == Get) {
        message.data = cbSettings().stagedParameters();
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackStoreDefaults(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set) {
        cbSettings().storeDefaults();
        return std::nullopt;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackResetDefaults(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set) {
        cbSettings().resetDefaults();
        return std::nullopt;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackActiveContext(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set) {
        if (!message.data.has_value()) {
            return missingData(*this, message);
        }

        const std::optional<SettingsCtx> ctx = settingsCtxOf(*message.data);
        if (!ctx.has_value()) {
            return toErrorReply(message, gr::format("propertyCallbackActiveContext - context name missing or not a string, msg: {}", message));
        }

        if (!cbSettings().activateContext(*ctx).has_value()) {
            return toErrorReply(message, gr::format("propertyCallbackActiveContext - failed to activate context {}, msg: {}", ctx->context, message));
        }
    }

    if (message.cmd == Get || message.cmd == Set) {
        const auto& ctx = cbSettings().activeContext();
        message.data    = property_map{
               {std::string_view{gr::tag::kContext}, ctx.context}, //
               {std::string_view{gr::tag::kContextTime}, ctx.time} //
        };
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackSettingsCtx(Message message) {
    using enum gr::message::Command;
    if (!message.data.has_value()) {
        return missingData(*this, message);
    }

    const property_map&              dataMap = message.data.value();
    const std::optional<SettingsCtx> ctx     = settingsCtxOf(dataMap);
    if (!ctx.has_value()) {
        return toErrorReply(message, gr::format("propertyCallbackSettingsCtx - context name missing or not a string, msg: {}", message));
    }

    property_map parameters;
    if (message.cmd == Get) {
        Tensor<Value> paramKeys;
        auto          itParam = dataMap.find("parameters");
        if (itParam != dataMap.end()) {
            const Value keysEntry = (*itParam).second; // bind to lvalue; ValueMap iter yields by value
            if (auto keys = keysEntry.get_if<TensorView<Value>>()) {
                paramKeys = keys->owned();
            } else {
                gr::println("Warning: keys are not Tensor<Value>");
            }
        }

        auto paramKeyStrings =                                                                                                                         //
            paramKeys | std::views::transform([](const auto& keyValue) { return keyValue.value_or(std::string()); }) | std::ranges::to<std::vector>(); //
        if (auto params = cbSettings().getStored(paramKeyStrings, *ctx); params.has_value()) {
            parameters = params.value();
        }
        message.data = property_map{{"parameters", parameters}};
        return message;
    }

    if (message.cmd == Set) {
        if (const std::optional<ValueMapView> params = dataMap.get_if<ValueMapView>("parameters")) {
            parameters = property_map(*params);
        }

        message.data = property_map{{"failed_to_set", cbSettings().set(parameters, *ctx)}};
        return message;
    }

    if (message.cmd == Disconnect) { // removes the context
        if (ctx->context.empty()) {
            return toErrorReply(message, gr::format("propertyCallbackSettingsCtx - cannot delete default context, msg: {}", message));
        }

        if (!cbSettings().removeContext(*ctx)) {
            return toErrorReply(message, gr::format("propertyCallbackSettingsCtx - could not delete context {}, msg: {}", ctx->context, message));
        }
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackSettingsContexts(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Get) {
        const auto& stored = cbSettings().getStoredAll();

        Tensor<Value>         contexts;
        Tensor<std::uint64_t> times;
        for (const auto& [ctxName, ctxParameters] : stored) {
            for (const auto& [ctx, properties] : ctxParameters) {
                contexts.push_back(ctx.context);
                times.push_back(ctx.time);
            }
        }

        message.data = property_map{
            {"contexts", std::move(contexts)},
            {"times", std::move(times)},
        };
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackMetaInformation(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Get) {
        message.data = cbMetaInformation();
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackUiConstraints(Message message) {
    using enum gr::message::Command;
    if (message.cmd == Set) {
        return propertyCallbackSettings(std::move(message));
    }

    if (message.cmd == Get) {
        message.data = cbUiConstraints();
        return message;
    }

    return unsupportedCommand(*this, message);
}

std::optional<Message> BlockBase::propertyCallbackSubgraphExport(Message message) {
    if (_subgraphExportHandler != nullptr) {
        return _subgraphExportHandler(_subgraphExportContext, std::move(message));
    }
    return std::nullopt;
}

} // namespace gr
