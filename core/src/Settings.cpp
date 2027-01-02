#include <algorithm>
#include <cassert>
#include <ranges>

#include <gnuradio-4.0/ContextSelector.hpp>
#include <gnuradio-4.0/Settings.hpp>
#include <gnuradio-4.0/meta/Format.hpp>

namespace gr {

void SettingsBase::setChanged(bool b) noexcept { gr::atomic_ref(_changed).store_release(b); }

void SettingsBase::setInitBlockParameters(const property_map& parameters) { _initBlockParameters = parameters; }

SettingsCtx SettingsBase::activeContext() const noexcept {
    std::lock_guard lg(_mutex);
    return _activeCtx;
}

SettingsCtx SettingsBase::liveContext() const noexcept {
    std::lock_guard lg(_mutex);
    return _liveCtx;
}

const property_map& SettingsBase::defaultParameters() const noexcept { return _defaultParameters; }

const property_map& SettingsBase::activeParameters() const noexcept { return _activeParameters; }

property_map SettingsBase::get(std::span<const std::string> parameterKeys) const noexcept {
    std::lock_guard lg(_mutex);
    if (parameterKeys.empty()) {
        return property_map{_activeParameters, _activeParameters.resource()};
    }
    return _activeParameters.project(parameterKeys | std::views::transform([](const std::string& k) { return std::string(gr::tag::settingsKey(convert_string_domain(k))); }));
}

std::optional<Value> SettingsBase::get(const std::string& parameterKey) const noexcept {
    std::lock_guard lg(_mutex);
    if (auto v = _activeParameters.find_value(std::string(gr::tag::settingsKey(convert_string_domain(parameterKey))))) {
        return Value{*v, std::pmr::get_default_resource()};
    }
    return std::nullopt;
}

std::optional<property_map> SettingsBase::getStored(std::span<const std::string> parameterKeys, SettingsCtx ctx) const noexcept {
    std::lock_guard lg(_mutex);
    if (ctx.time == 0ULL) {
        ctx.time = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
    }
#ifdef __EMSCRIPTEN__
    ctx.time += _timePrecisionTolerance;
#endif
    std::optional<property_map> allBestMatchParameters = this->getBestMatchStoredParameters(ctx);

    if (allBestMatchParameters == std::nullopt) {
        return std::nullopt;
    }

    if (parameterKeys.empty()) {
        return allBestMatchParameters;
    }
    return allBestMatchParameters->project(parameterKeys | std::views::transform([](const std::string& k) { return std::string(gr::tag::settingsKey(convert_string_domain(k))); }));
}

std::optional<Value> SettingsBase::getStored(const std::string& parameterKey, SettingsCtx ctx) const noexcept {
    auto res = getStored(std::array<std::string, 1>({parameterKey}), ctx);
    if (!res) {
        return std::nullopt;
    }
    if (auto v = res->find_value(std::string(gr::tag::settingsKey(convert_string_domain(parameterKey))))) {
        return Value{*v, std::pmr::get_default_resource()};
    }
    return std::nullopt;
}

gr::Size_t SettingsBase::getNStoredParameters() const noexcept {
    std::lock_guard lg(_mutex);
    gr::Size_t      nParameters{0};
    for (const auto& stored : _storedParameters) {
        nParameters += static_cast<gr::Size_t>(stored.second.size());
    }
    return nParameters;
}

gr::Size_t SettingsBase::getNAutoUpdateParameters() const noexcept {
    std::lock_guard lg(_mutex);
    return static_cast<gr::Size_t>(_autoUpdateParameters.size());
}

SettingsBase::StoredParametersMap SettingsBase::getStoredAll() const noexcept {
    std::lock_guard lg(_mutex);
    return _storedParameters;
}

property_map SettingsBase::stagedParameters() const {
    std::lock_guard lg(_mutex);
    return _stagedParameters;
}

std::pmr::vector<std::string_view> SettingsBase::autoUpdateParameters(SettingsCtx ctx) noexcept {
    std::lock_guard lg(_mutex);
    const auto      bestMatchSettingsCtx = findBestMatchSettingsCtx(ctx);
    const auto      it                   = bestMatchSettingsCtx ? _autoUpdateParameters.find(*bestMatchSettingsCtx) : _autoUpdateParameters.end();
    if (it == _autoUpdateParameters.end()) {
        return {};
    }
    return std::views::zip(_layout->rows | std::views::transform(&SettingRow::name), it->second) | std::views::filter([](const auto& nameAndBit) { return static_cast<bool>(std::get<1>(nameAndBit)); }) | std::views::keys | std::ranges::to<std::pmr::vector<std::string_view>>();
}

property_map SettingsBase::setStaged(const property_map& parameters) {
    std::lock_guard    lg(_mutex);
    const property_map refused  = stage(parameters);
    auto [followsTag, inserted] = _autoUpdateParameters.try_emplace(_activeCtx);
    if (inserted) {
        auto inherited     = getBestMatchAutoUpdateParameters(_activeCtx);
        followsTag->second = inherited ? std::move(*inherited) : allWritableBits();
    }
    _autoUpdateRestoredOnRefusal.try_emplace(_activeCtx, followsTag->second);
    for (const auto& [key, value] : parameters) {
        const std::string_view fieldKey = gr::tag::settingsKey(key);
        if (const SettingRow* row = findRow(fieldKey); row != nullptr && !refused.contains(fieldKey)) {
            followsTag->second[rowIndex(*row)] = false;
        }
    }
    return refused;
}

std::optional<SettingsCtx> SettingsBase::activateContext(SettingsCtx ctx) {
    std::lock_guard lg(_mutex);
    return activateContextUnlocked(std::move(ctx));
}

std::optional<SettingsCtx> SettingsBase::activateContextUnlocked(SettingsCtx ctx) {
    if (ctx.time == 0ULL) {
        ctx.time = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
#ifdef __EMSCRIPTEN__
        ctx.time += _timePrecisionTolerance;
#endif
    }

    const std::optional<SettingsCtx> bestMatchSettingsCtx = findBestMatchSettingsCtx(ctx);
    constexpr std::size_t            kMaxWarnedContexts   = 16UZ;
    const bool                       fellBackToDefault    = !ctx.context.empty() && bestMatchSettingsCtx.has_value() && bestMatchSettingsCtx->context.empty();
    const bool                       storesOtherContexts  = _storedParameters.size() > 1UZ; // else every context-agnostic block would warn
    const bool                       mayWarn              = fellBackToDefault && storesOtherContexts && _warnedContexts.size() < kMaxWarnedContexts;
    if (mayWarn && !_warnedContexts.contains(std::string_view{ctx.context})) [[unlikely]] {
        _warnedContexts.emplace(ctx.context);
        gr::log::warning("block '{}': no settings for context '{}', the default context applies", _layout->blockName(_block), ctx.context);
    }
    if (!bestMatchSettingsCtx || bestMatchSettingsCtx == _activeCtx) {
        return bestMatchSettingsCtx;
    }

    if (bestMatchSettingsCtx.value().context == _activeCtx.context) {
        std::optional<property_map> parameters = getBestMatchStoredParameters(ctx);
        if (parameters) {
            if (!_autoUpdateParameters.contains(bestMatchSettingsCtx.value())) {
                auto inherited                                      = getBestMatchAutoUpdateParameters(bestMatchSettingsCtx.value());
                _autoUpdateParameters[bestMatchSettingsCtx.value()] = inherited ? std::move(*inherited) : allWritableBits();
            }
            const AutoUpdateBits& currentAutoUpdateParams = _autoUpdateParameters.find(*bestMatchSettingsCtx)->second;

            const auto followsTags = [&](std::string_view name) {
                const SettingRow* row = findRow(name);
                return row != nullptr && rowIndex(*row) < currentAutoUpdateParams.size() && currentAutoUpdateParams[rowIndex(*row)];
            };
            property_map notAutoUpdateParams;
            for (const auto& pair : parameters.value()) {
                if (!followsTags(std::string_view{pair.first})) {
                    notAutoUpdateParams.insert(pair);
                }
            }

            std::ignore = stage(notAutoUpdateParams);
            _activeCtx  = bestMatchSettingsCtx.value();
            setChanged(true);
        }
    } else {
        std::optional<property_map> bestMatchParameters = getBestMatchStoredParameters(ctx);
        if (bestMatchParameters) {
            auto& parameters = *bestMatchParameters;
            _stagedParameters.insert(parameters.begin(), parameters.end());
            _activeCtx = bestMatchSettingsCtx.value();
            setChanged(true);
        } else {
            return std::nullopt;
        }
    }

    return bestMatchSettingsCtx;
}

bool SettingsBase::removeContext(SettingsCtx ctx) {
    if (ctx.context.empty()) {
        return false; // Forbid removing default context
    }

    std::lock_guard lg(_mutex);
    auto            it = _storedParameters.find(ctx.context);
    if (it == _storedParameters.end()) {
        return false;
    }

    if (ctx.time == 0ULL) {
        ctx.time = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
#ifdef __EMSCRIPTEN__
        ctx.time += _timePrecisionTolerance;
#endif
    }

    std::vector<CtxSettingsPair>& vec     = it->second;
    auto                          exactIt = std::find_if(vec.begin(), vec.end(), [&ctx](const auto& pair) { return pair.context.time == ctx.time; });

    if (exactIt == vec.end()) {
        return false;
    }
    vec.erase(exactIt);

    if (vec.empty()) {
        _storedParameters.erase(it);
        if (const auto seen = _contextLastSeen.find(ctx.context); seen != _contextLastSeen.end()) {
            _contextLastSeen.erase(seen);
        }
    }

    if (_activeCtx.context == ctx.context) {
        std::ignore = activateContextUnlocked({}); // Activate default context
    }

    return true;
}

void SettingsBase::deferNotification(const property_map& appliedParameters) {
    std::lock_guard lg(_mutex);
    for (const auto& [key, value] : appliedParameters) {
        _deferredNotification.insert_or_assign(key, value);
    }
    gr::atomic_ref(_notificationPending).store_release(true);
}

std::optional<property_map> SettingsBase::takeDeferredNotification() {
    if (!gr::atomic_ref(_notificationPending).load_acquire()) {
        return std::nullopt;
    }
    std::lock_guard lg(_mutex);
    gr::atomic_ref(_notificationPending).store_release(false);
    property_map applied = _deferredNotification;
    _deferredNotification.clear();
    return applied;
}

void SettingsBase::assignFrom(const SettingsBase& other) {
    const bool      thisFirst = std::less<>{}(&_mutex, &other._mutex);
    std::lock_guard firstLock(thisFirst ? _mutex : other._mutex);
    std::lock_guard secondLock(thisFirst ? other._mutex : _mutex);
    gr::atomic_ref(_changed).store_release(gr::atomic_ref(other._changed).load_acquire());
    _storedParameters            = other._storedParameters;
    _defaultParameters           = other._defaultParameters;
    _initBlockParameters         = other._initBlockParameters;
    _autoUpdateParameters        = other._autoUpdateParameters;
    _autoUpdateRestoredOnRefusal = other._autoUpdateRestoredOnRefusal;
    _latestTagTime               = other._latestTagTime;
    _warnedContexts              = other._warnedContexts;
    _contextLastSeen             = other._contextLastSeen;
    _activeCtx                   = other._activeCtx;
    _liveCtx                     = other._liveCtx;
    _stagedParameters            = other._stagedParameters;
    _activeParameters            = other._activeParameters;
}

void SettingsBase::assignFrom(SettingsBase&& other) noexcept {
    const bool      thisFirst = std::less<>{}(&_mutex, &other._mutex);
    std::lock_guard firstLock(thisFirst ? _mutex : other._mutex);
    std::lock_guard secondLock(thisFirst ? other._mutex : _mutex);
    gr::atomic_ref(_changed).store_release(gr::atomic_ref(other._changed).load_acquire());
    _storedParameters            = std::move(other._storedParameters);
    _defaultParameters           = std::move(other._defaultParameters);
    _initBlockParameters         = std::move(other._initBlockParameters);
    _autoUpdateParameters        = std::move(other._autoUpdateParameters);
    _autoUpdateRestoredOnRefusal = std::move(other._autoUpdateRestoredOnRefusal);
    _latestTagTime               = std::exchange(other._latestTagTime, 0ULL);
    _warnedContexts              = std::move(other._warnedContexts);
    _contextLastSeen             = std::move(other._contextLastSeen);
    _activeCtx                   = std::exchange(other._activeCtx, {});
    _liveCtx                     = std::exchange(other._liveCtx, {});
    _stagedParameters            = std::move(other._stagedParameters);
    _activeParameters            = std::move(other._activeParameters);
}

std::optional<std::string> SettingsBase::findBestMatchCtx(std::string_view contextToSearch, std::uint64_t time) const {
    const auto validAt       = [time](const auto& stored) { return !stored.second.empty() && (time == 0ULL || stored.second.front().context.time <= time); }; // versions are sorted by time
    auto       validContexts = _storedParameters | std::views::filter(validAt) | std::views::keys;
    if (const auto found = context_selector::bestMatch(validContexts, contextToSearch); found != validContexts.end()) {
        return std::string(std::string_view{*found});
    }
    if (const auto defaultContext = _storedParameters.find(std::string_view{}); defaultContext != _storedParameters.end() && validAt(*defaultContext)) {
        return std::string();
    }
    return std::nullopt;
}

std::optional<SettingsCtx> SettingsBase::findBestMatchSettingsCtx(const SettingsCtx& ctx) const {
    const auto bestMatchCtx = findBestMatchCtx(ctx.context, ctx.time);
    if (bestMatchCtx == std::nullopt) {
        return std::nullopt;
    }
    auto storedIt = _storedParameters.find(std::string_view{bestMatchCtx.value()});
    if (storedIt == _storedParameters.end() || storedIt->second.empty()) {
        return std::nullopt;
    }
    const auto& vec = storedIt->second;
    if (ctx.time == 0ULL || vec.back().context.time <= ctx.time) {
        return vec.back().context;
    } else {
        auto lower = std::ranges::lower_bound(vec, ctx.time, {}, [](const auto& a) { return a.context.time; });
        if (lower == vec.end()) {
            return vec.back().context;
        } else {
            if (lower->context.time == ctx.time) {
                return lower->context;
            } else if (lower != vec.begin()) {
                --lower;
                return lower->context;
            }
        }
    }
    return std::nullopt;
}

std::optional<property_map> SettingsBase::getBestMatchStoredParameters(const SettingsCtx& ctx) const {
    const auto bestMatchSettingsCtx = findBestMatchSettingsCtx(ctx);
    if (bestMatchSettingsCtx == std::nullopt) {
        return std::nullopt;
    }
    auto vecIt = _storedParameters.find(std::string_view{bestMatchSettingsCtx.value().context});
    if (vecIt == _storedParameters.end()) {
        return std::nullopt;
    }
    const auto& vec        = vecIt->second;
    const auto  parameters = std::ranges::find_if(vec, [&](const CtxSettingsPair& contextSettings) { return contextSettings.context == bestMatchSettingsCtx.value(); });

    return parameters != vec.end() ? std::optional(parameters->settings) : std::nullopt;
}

AutoUpdateBits SettingsBase::allWritableBits() const { return AutoUpdateBits(_layout->rows.size(), true, _autoUpdateParameters.get_allocator().resource()); }

std::optional<AutoUpdateBits> SettingsBase::getBestMatchAutoUpdateParameters(const SettingsCtx& ctx) const {
    const auto bestMatchSettingsCtx = findBestMatchSettingsCtx(ctx);
    if (!bestMatchSettingsCtx) {
        return std::nullopt;
    }
    const auto found = _autoUpdateParameters.find(*bestMatchSettingsCtx);
    return found != _autoUpdateParameters.end() ? std::optional(found->second) : std::nullopt;
}

void SettingsBase::resolveDuplicateTimestamp(SettingsCtx& ctx) {
    const auto vecIt = _storedParameters.find(ctx.context);
    if (vecIt == _storedParameters.end() || vecIt->second.empty()) {
        return;
    }
    const auto&       vec       = vecIt->second;
    const std::size_t tolerance = 1000; // ns
    // find the last context in sorted vector such that `ctx.time <= ctxToFind <= ctx.time + tolerance`
    const auto lower = std::ranges::lower_bound(vec, ctx.time, {}, [](const auto& elem) { return elem.context.time; });
    const auto upper = std::ranges::upper_bound(vec, ctx.time + tolerance, {}, [](const auto& elem) { return elem.context.time; });
    if (lower != upper && lower != vec.end()) {
        ctx.time = (*(upper - 1)).context.time + 1;
    }
}

void SettingsBase::addStoredParameters(const property_map& newParameters, const SettingsCtx& ctx, bool timed) {
    if (!_autoUpdateParameters.contains(ctx)) {
        auto inherited             = getBestMatchAutoUpdateParameters(ctx);
        _autoUpdateParameters[ctx] = inherited ? std::move(*inherited) : allWritableBits();
    }

    auto                          ctxKey                 = std::pmr::string(ctx.context, _storedParameters.get_allocator().resource());
    std::vector<CtxSettingsPair>& sortedVectorForContext = _storedParameters[std::move(ctxKey)];
    // binary search and merge-sort
    auto it = std::ranges::lower_bound(sortedVectorForContext, ctx.time, std::less<>{}, [](const auto& pair) { return pair.context.time; });
    sortedVectorForContext.insert(it, {ctx, newParameters, timed});
}

void SettingsBase::amendStoredParameters(const property_map& staged, const property_map& kept) {
    const auto vecIt = _storedParameters.find(_activeCtx.context);
    if (kept.empty() || vecIt == _storedParameters.end()) {
        return;
    }
    for (CtxSettingsPair& entry : vecIt->second) {
        for (const auto& [key, value] : kept) {
            const auto stored = entry.settings.find(key);
            const auto asked  = staged.find(key);
            if (stored != entry.settings.end() && asked != staged.end() && (*stored).second == (*asked).second) {
                entry.settings.insert_or_assign(key, value);
            }
        }
    }
}

void SettingsBase::removeExpiredStoredParameters() {
    const auto removeFromAutoUpdateParameters = [this](const auto& begin, const auto& end) {
        for (auto it = begin; it != end; it++) {
            _autoUpdateParameters.erase(it->context);
            _autoUpdateRestoredOnRefusal.erase(it->context);
        }
    };
    std::uint64_t wallClock = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
#ifdef __EMSCRIPTEN__
    wallClock += _timePrecisionTolerance;
#endif
    const std::uint64_t now = _latestTagTime != 0ULL ? _latestTagTime : wallClock;
    for (auto& [ctx, vec] : _storedParameters) {
        // remove all expired parameters
        if (expiry_time != std::numeric_limits<std::uint64_t>::max()) {
            const auto [first, last] = std::ranges::remove_if(vec, [&](const auto& elem) { return elem.context.time + expiry_time <= now; });
            removeFromAutoUpdateParameters(first, last);
            vec.erase(first, last);
        }

        if (vec.empty()) {
            continue;
        }
        // always keep at least one past parameter set
        auto lower = std::ranges::lower_bound(vec, now, {}, [](const auto& elem) { return elem.context.time; });
        if (lower == vec.end()) {
            removeFromAutoUpdateParameters(vec.begin(), vec.end() - 1);
            vec.erase(vec.begin(), vec.end() - 1);
        } else {
            if (lower->context.time == now) {
                removeFromAutoUpdateParameters(vec.begin(), lower);
                vec.erase(vec.begin(), lower);
            } else if (lower != vec.begin() && lower - 1 != vec.begin()) {
                removeFromAutoUpdateParameters(vec.begin(), lower - 1);
                vec.erase(vec.begin(), lower - 1);
            }
        }
    }
}

void SettingsBase::expireContexts(std::uint64_t before, std::optional<std::string_view> target, std::string_view exempt) {
    const auto expires = [before](const CtxSettingsPair& version) { return version.timed && version.context.time < before; };
    for (auto stored = _storedParameters.begin(); stored != _storedParameters.end();) {
        const std::string_view        context{stored->first};
        std::vector<CtxSettingsPair>& versions = stored->second;
        const auto                    seen     = _contextLastSeen.find(context);
        const std::uint64_t           lastSeen = seen != _contextLastSeen.end() ? seen->second : (versions.empty() ? 0ULL : versions.back().context.time); // never seen: its newest version's time
        const bool                    covered  = target ? context_selector::selects(*target, context).value_or(*target == context) : context != exempt && lastSeen < before;
        if (context.empty() || !covered) {
            ++stored;
            continue;
        }
        for (const CtxSettingsPair& version : versions | std::views::filter(expires)) {
            if (version.context != _activeCtx) { // the active context's bits hold until the next switch
                _autoUpdateParameters.erase(version.context);
                _autoUpdateRestoredOnRefusal.erase(version.context);
            }
        }
        std::erase_if(versions, expires);
        if (!versions.empty()) {
            ++stored;
            continue;
        }
        if (seen != _contextLastSeen.end()) {
            _contextLastSeen.erase(seen);
        }
        stored = _storedParameters.erase(stored);
    }
}

std::optional<std::string> SettingsBase::contextInTag(const property_map_view& tagMap) const {
    for (const auto& [key, value] : tagMap) {
        if (gr::tag::settingsKey(key) == gr::tag::kContext.shortKey()) {
            const auto context = value.value_or(std::string_view{});
            return context.data() == nullptr ? std::nullopt : std::optional<std::string>(context);
        }
    }
    return std::nullopt;
}

std::optional<std::uint64_t> SettingsBase::contextTimeInTag(const property_map_view& tagMap) const {
    std::optional<std::uint64_t> contextTime;
    for (const auto& [key, value] : tagMap) {
        const std::string_view stripped = gr::tag::settingsKey(key);
        if (stripped == gr::tag::kTriggerTime.shortKey()) {
            const auto time = pmt::convert_safely<std::uint64_t>(value);
            return time ? std::optional<std::uint64_t>(*time) : std::nullopt;
        }
        if (stripped == gr::tag::kContextTime.shortKey()) {
            const auto time = pmt::convert_safely<std::uint64_t>(value);
            contextTime     = time ? std::optional<std::uint64_t>(*time) : std::nullopt;
        }
    }
    return contextTime;
}

std::optional<SettingsCtx> SettingsBase::createSettingsCtxFromTag(const property_map_view& tagMap) const {
    // If CONTEXT is not present then return std::nullopt

    if (auto ctxValue = contextInTag(tagMap); ctxValue.has_value()) {
        SettingsCtx ctx{};
        ctx.context = ctxValue.value();

        if (auto contextTime = contextTimeInTag(tagMap); contextTime.has_value()) {
            ctx.time = contextTime.value();
        }
        if (ctx.time == 0ULL) {
            ctx.time = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
#ifdef __EMSCRIPTEN__
            ctx.time += _timePrecisionTolerance;
#endif
        }
        return ctx;
    } else {
        return std::nullopt;
    }
}

namespace {
void stageDefaultsControl(std::string_view name, const ValueView& value, property_map& staged) {
    if (pmt::convert_safely<bool>(value).value_or(false)) {
        staged.insert_or_assign(name, pmt::Value(true));
    }
}

// a block that refuses may already have sized a partner list, so every list returns to the size it had, not only the one that was set
void restorePortLists(std::span<const SettingsBase::PortListRow> lists, void* block, const property_map& oldSettings) {
    for (const SettingsBase::PortListRow& list : lists) {
        const auto                      previous     = oldSettings.find(list.name);
        const std::optional<gr::Size_t> previousSize = previous != oldSettings.end() ? detail::stagedAs<gr::Size_t>(list.name, (*previous).second) : std::nullopt;
        [[maybe_unused]] const bool     restored     = previousSize.has_value() && (list.size(block) == *previousSize || list.resize(block, *previousSize).has_value());
        assert(restored && "a port list returns to the size it had");
    }
}
} // namespace

const SettingsBase::SettingRow* SettingsBase::findRow(std::string_view name) const noexcept {
    const std::span<const SettingRow> rows = _layout->rows;
    const auto                        it   = std::ranges::lower_bound(rows, name, {}, &SettingRow::name);
    return it != rows.end() && it->name == name ? std::to_address(it) : nullptr;
}

const SettingsBase::PortListRow* SettingsBase::findPortList(std::string_view name) const noexcept {
    const std::span<const PortListRow> lists = _layout->portLists;
    const auto                         it    = std::ranges::lower_bound(lists, name, {}, &PortListRow::name);
    return it != lists.end() && it->name == name ? std::to_address(it) : nullptr;
}

property_map SettingsBase::stage(const property_map& parameters) {
    property_map ret;
    for (const auto& [key, value] : parameters) {
        const auto fieldKey = gr::tag::settingsKey(key);
        if (const SettingRow* row = findRow(fieldKey)) {
            if (auto error = row->set(fieldKey, value, _stagedParameters)) {
                gr::log::warning(*error);
                ret.insert_or_assign(fieldKey, value);
            }
        } else if (findPortList(fieldKey) != nullptr) {
            if (auto error = detail::setParameterImpl<gr::Size_t>(fieldKey, value, _stagedParameters)) {
                gr::log::warning(*error);
                ret.insert_or_assign(fieldKey, value);
            }
        } else if (isDefaultsControl(fieldKey) || fieldKey == gr::tag::kContextReset.shortKey()) {
            stageDefaultsControl(fieldKey, value, _stagedParameters);
        } else {
            ret.insert_or_assign(fieldKey, value);
        }
    }
    if (!_stagedParameters.empty()) {
        setChanged(true);
    }
    return ret;
}

property_map SettingsBase::init() {
    storeDefaults();

    property_map refused = set(_initBlockParameters);

    if (const auto failed = activateContext(); failed == std::nullopt) {
        gr::log::fatal("Settings for context could not be activated");
    }
    return refused;
}

property_map SettingsBase::set(const property_map& parameters, SettingsCtx ctx) {
    property_map    refused;
    std::lock_guard lg(_mutex);
    const bool      timed = ctx.time != 0ULL;
    if (ctx.time == 0ULL) {
        ctx.time = settings::convertTimePointToUint64Ns(std::chrono::system_clock::now());
    }
#ifdef __EMSCRIPTEN__
    resolveDuplicateTimestamp(ctx);
#endif
    if (!context_selector::isValid(ctx.context)) {
        gr::log::warning("block '{}': settings context '{}' is not a valid context selector and is refused", _layout->blockName(_block), ctx.context);
        return parameters;
    }
    auto storedContexts = _storedParameters | std::views::keys;
    if (const auto rival = context_selector::ambiguousWith(storedContexts, ctx.context); rival != storedContexts.end()) {
        const std::string_view rivalContext{*rival};
        gr::log::warning("block '{}': context '{}' refused: as specific as the stored '{}', and a context matches both", _layout->blockName(_block), ctx.context, rivalContext);
        return parameters;
    }
    property_map newParameters = getBestMatchStoredParameters(ctx).value_or(_defaultParameters);
    if (!_autoUpdateParameters.contains(ctx)) {
        auto inherited             = getBestMatchAutoUpdateParameters(ctx);
        _autoUpdateParameters[ctx] = inherited ? std::move(*inherited) : allWritableBits();
        if (const auto origin = findBestMatchSettingsCtx(ctx); origin.has_value()) {
            if (const auto pending = _autoUpdateRestoredOnRefusal.find(*origin); pending != _autoUpdateRestoredOnRefusal.end()) {
                _autoUpdateRestoredOnRefusal.try_emplace(ctx, pending->second);
            }
        }
    }
    auto& currentAutoUpdateParameters = _autoUpdateParameters[ctx];
    _autoUpdateRestoredOnRefusal.try_emplace(ctx, currentAutoUpdateParameters);

    for (const auto& [key, value] : parameters) {
        if (value.is_monostate()) {
            continue;
        }

        const auto fieldKey = gr::tag::settingsKey(key);
        if (const SettingRow* row = findRow(fieldKey)) {
            if (auto error = row->set(fieldKey, value, newParameters)) {
                gr::log::warning(*error);
                refused.insert_or_assign(fieldKey, value);
                continue;
            }
            currentAutoUpdateParameters[rowIndex(*row)] = false;
        } else if (findPortList(fieldKey) != nullptr && ctx.context.empty()) { // staged rather than stored: a port list does not vary by context
            property_map portList;
            portList.insert_or_assign(fieldKey, value);
            for (const auto& [notStaged, notStagedValue] : stage(portList)) {
                refused.insert_or_assign(notStaged, notStagedValue);
            }
        } else {
            refused.insert_or_assign(fieldKey, value);
        }
    }
    addStoredParameters(newParameters, ctx, timed);
    removeExpiredStoredParameters();

    return refused;
}

void SettingsBase::storeDefaults() {
    std::lock_guard lg(_mutex);
    storeDefaultsUnlocked();
}

void SettingsBase::storeDefaultsUnlocked() {
    storeCurrentParameters(_defaultParameters);
    for (const PortListRow& list : _layout->portLists) {
        _defaultParameters.erase(list.name);
    }
}

void SettingsBase::resetDefaults() {
    // add default parameters to stored and apply the parameters
    auto ctx = SettingsCtx{settings::convertTimePointToUint64Ns(std::chrono::system_clock::now()), std::string()};
    {
        std::lock_guard lg(_mutex);
#ifdef __EMSCRIPTEN__
        resolveDuplicateTimestamp(ctx);
#endif
        addStoredParameters(_defaultParameters, ctx, false);
        std::ignore = activateContextUnlocked({});
    }
    std::ignore = applyStagedParameters();
    {
        std::lock_guard lg(_mutex);
        removeExpiredStoredParameters();
    }

    if (_layout->reset != nullptr) {
        _layout->reset(_block);
    }
}

void SettingsBase::autoUpdate(const property_map_view& tagMap) {
    auto tagCarriesRelevantKey = [&]() noexcept {
        if (tagMap.empty()) {
            return false;
        }
        // recognise both the short ("sample_rate", "context") and the prefixed wire-format form ("gr:sample_rate", "gr:context")
        const CanonicalIdFlags& relevantIds = *_layout->relevantIds;
        const auto              keys        = tagMap.keys();
        for (auto it = keys.begin(); it != keys.end(); ++it) {                                                     // alloc-free key-only iter
            if (const std::uint16_t id = it.keyId(); id != gr::pmt::keys::kIdUnknown && id < relevantIds.size()) { // canonical → O(1) relevance test
                if (relevantIds[id]) {
                    return true;
                }
                continue;
            }
            const std::string_view fieldKey = gr::tag::settingsKey(*it);
            if (findRow(fieldKey) != nullptr || isDefaultsControl(fieldKey) || isContextControl(fieldKey)) {
                return true;
            }
        }
        return false;
    };
    if (!tagCarriesRelevantKey()) {
        if (!gr::atomic_ref(_changed).load_acquire()) {
            return;
        }
        std::lock_guard lg(_mutex);
        if (_stagedParameters.empty()) {
            setChanged(false);
        }
        return;
    }

    std::lock_guard                    lg(_mutex);
    const std::optional<std::uint64_t> expiresBefore = [&tagMap] -> std::optional<std::uint64_t> {
        for (const auto& [key, value] : tagMap) {
            if (gr::tag::settingsKey(key) == gr::tag::kContextExpire.shortKey()) {
                const auto time = pmt::convert_safely<std::uint64_t>(value);
                return time ? std::optional<std::uint64_t>(*time) : std::nullopt;
            }
        }
        return std::nullopt;
    }();
    const std::optional<std::string> tagContext    = contextInTag(tagMap);
    const bool                       targetsExpiry = expiresBefore.has_value() && tagContext.has_value() && !contextTimeInTag(tagMap).has_value(); // expires what the context selects, switches to nothing
    const auto                       tagCtx        = targetsExpiry ? std::nullopt : createSettingsCtxFromTag(tagMap);
    const auto                       previousCtx   = _activeCtx; // capture before activateContext may change it
    if (expiresBefore.has_value()) {
        const std::string exempt = tagCtx.has_value() ? findBestMatchCtx(tagCtx->context, tagCtx->time).value_or(std::string()) : std::string(); // the stored context the tag switches to
        expireContexts(*expiresBefore, targetsExpiry ? std::optional<std::string_view>(*tagContext) : std::nullopt, exempt);
    }
    if (tagCtx.has_value()) {
        _latestTagTime = contextTimeInTag(tagMap).value_or(_latestTagTime);
        _liveCtx       = *tagCtx;
    }

    SettingsCtx ctx = _activeCtx;
    if (tagCtx.has_value()) {
        const std::optional<SettingsCtx> resolved = activateContextUnlocked(*tagCtx);
        if (resolved.has_value() && !resolved->context.empty()) {
            _contextLastSeen.insert_or_assign(std::pmr::string(resolved->context, _contextLastSeen.get_allocator().resource()), tagCtx->time);
        }
        ctx = resolved.value_or(_activeCtx); // `_activeCtx` is read after activateContext, which may switch it
    }

    const bool activeCtxChanged = previousCtx != ctx;
    if (activeCtxChanged) {
        const auto previousVersions = _storedParameters.find(std::string_view{previousCtx.context});
        const bool previousExpired  = previousVersions == _storedParameters.end() || !std::ranges::contains(previousVersions->second, previousCtx, &CtxSettingsPair::context);
        if (previousExpired) {
            _autoUpdateParameters.erase(previousCtx);
            _autoUpdateRestoredOnRefusal.erase(previousCtx);
        }
    }

    // fuzzy-match auto-update parameters (exact lookup may fail due to timestamp mismatch)
    auto [paramIt, inserted] = _autoUpdateParameters.try_emplace(ctx);
    if (inserted) {
        auto inherited  = getBestMatchAutoUpdateParameters(ctx);
        paramIt->second = inherited ? std::move(*inherited) : allWritableBits();
    }
    const AutoUpdateBits& followsTag = paramIt->second;

    bool wasChanged = false;
    for (const auto& [key, value] : tagMap) {
        const std::string_view stripped = gr::tag::settingsKey(key);
        if (isDefaultsControl(stripped) || stripped == gr::tag::kContextReset.shortKey()) {
            stageDefaultsControl(stripped, value, _stagedParameters);
            wasChanged = true;
            continue;
        }
        if (targetsExpiry && stripped == gr::tag::kContext.shortKey()) {
            continue;
        }
        if (const SettingRow* row = findRow(stripped); row != nullptr && followsTag[rowIndex(*row)]) {
            if (!activeCtxChanged) {
                if (auto active = _activeParameters.find(stripped); active != _activeParameters.end() && (*active).second == value) {
                    continue;
                }
            }
            if (const auto error = row->set(stripped, value, _stagedParameters)) [[unlikely]] {
                gr::log::warning("block '{}': tag value dropped: {}", _layout->blockName(_block), *error);
                continue;
            }
            wasChanged = true;
        }
    }

    if (tagCtx == std::nullopt && !wasChanged && _stagedParameters.empty()) {
        setChanged(false);
    } else if (activeCtxChanged || wasChanged) {
        setChanged(true);
    }
}

ApplyStagedParametersResult SettingsBase::applyStagedParameters() {
    ApplyStagedParametersResult result;
    const auto [resetRequested, storeRequested, stateResetRequested] = [this] {
        std::lock_guard lg(_mutex);
        const bool      reset      = _stagedParameters.erase(gr::tag::kResetDefaults.shortKey()) > 0UZ;
        const bool      store      = _stagedParameters.erase(gr::tag::kStoreDefaults.shortKey()) > 0UZ;
        const bool      stateReset = _stagedParameters.erase(gr::tag::kContextReset.shortKey()) > 0UZ;
        return std::tuple{reset, store, stateReset};
    }();
    if (resetRequested) {
        resetDefaults();
        if (storeRequested) {
            storeDefaults();
        }
        return result;
    }
    const gr::on_scope_exit resetStateAfterApplying{[this, stateResetRequested] { // after `lg` releases the mutex, as resetDefaults() calls reset()
        if (stateResetRequested && _layout->reset != nullptr) {
            _layout->reset(_block);
        }
    }};
    std::lock_guard         lg(_mutex);

    const bool   hasSettingsChanged = _layout->acceptsSettings != nullptr;
    property_map oldSettings;
    if (hasSettingsChanged) {
        storeCurrentParameters(oldSettings);
    }

    const auto resizeTo = [this](const PortListRow& list, std::string_view key, const ValueView& stagedValue) -> std::expected<void, Error> {
        const std::optional<gr::Size_t> size = detail::stagedAs<gr::Size_t>(key, stagedValue);
        if (!size.has_value()) {
            return std::unexpected(Error(gr::format("port list '{}' needs a port count", key)));
        }
        if (*size == list.size(_block)) { // a client writing back what it read
            return {};
        }
        if (_layout->isRunning != nullptr && _layout->isRunning(_block)) {
            return std::unexpected(Error(gr::format("port list '{}' keeps its {} ports while the block runs", key, list.size(_block))));
        }
        return list.resize(_block, std::min<std::size_t>(*size, port::kMaxPorts));
    };

    property_map staged;
    for (const auto& [key, stagedValue] : _stagedParameters) {
        if (const PortListRow* list = findPortList(key)) {
            if (const std::expected<void, Error> resized = resizeTo(*list, key, stagedValue); !resized) {
                gr::log::warning("block '{}': {}", _layout->blockName(_block), resized.error().message);
                result.refusedParameters.insert_or_assign(key, stagedValue);
            } else {
                result.appliedParameters.insert_or_assign(key, stagedValue);
                if (hasSettingsChanged) {
                    staged.insert_or_assign(key, stagedValue);
                }
            }
        } else if (const SettingRow* row = findRow(key)) {
            if (!row->applyStaged(_block, key, stagedValue)) {
                result.refusedParameters.insert_or_assign(key, stagedValue);
            } else {
                result.appliedParameters.insert_or_assign(key, stagedValue);
                if (hasSettingsChanged) {
                    staged.insert_or_assign(key, stagedValue);
                }
            }
            // forwarded whether or not validation accepted the value
            if (gr::pmt::keys::lookupShortId(std::string_view{key}) != gr::pmt::keys::kIdUnknown) {
                result.forwardParameters.insert_or_assign(key, stagedValue);
            }
        }
    }

    updateActiveParametersUnlocked();

    if (!staged.empty() && !_layout->acceptsSettings(_block, oldSettings, staged, result.forwardParameters)) {
        const auto autoUpdateBefore = _autoUpdateRestoredOnRefusal.find(_activeCtx);
        restorePortLists(_layout->portLists, _block, oldSettings);
        for (const auto& applied : result.appliedParameters) {
            if (findPortList(applied.first) != nullptr) {
                continue;
            }
            const auto                  previous = oldSettings.find(applied.first);
            const SettingRow&           row      = *findRow(applied.first);
            [[maybe_unused]] const bool restored = previous != oldSettings.end() && row.restoreUnvalidated(_block, applied.first, (*previous).second);
            assert(restored && "a value the block held converts back");
            if (autoUpdateBefore != _autoUpdateRestoredOnRefusal.end()) {
                _autoUpdateParameters[_activeCtx][rowIndex(row)] = autoUpdateBefore->second[rowIndex(row)];
            }
        }
        result.appliedParameters.clear();
        result.forwardParameters.clear();
    }
    _autoUpdateRestoredOnRefusal.erase(_activeCtx);

    updateActiveParametersUnlocked();

    property_map kept; // what the block holds instead of what was staged: refused, or put back by settingsChanged
    for (const auto& [key, stagedValue] : _stagedParameters) {
        if (const auto active = _activeParameters.find(key); active != _activeParameters.end() && !((*active).second == stagedValue)) {
            kept.insert_or_assign(key, (*active).second);
            if (findPortList(key) != nullptr) { // the cap, or the block itself, set another size
                result.refusedParameters.insert_or_assign(key, stagedValue);
            }
        }
    }
    amendStoredParameters(_stagedParameters, kept);

    if (storeRequested) {
        storeDefaultsUnlocked();
    }
    _stagedParameters.clear();
    gr::atomic_ref(_changed).store_release(false);
    return result;
}

void SettingsBase::updateActiveParameters() noexcept {
    std::lock_guard lg(_mutex);
    updateActiveParametersUnlocked();
}

std::expected<void, Error> SettingsBase::loadParametersFromPropertyMap(const property_map& parameters, const SettingsCtx& ctx) {
    property_map reported;
    storeCurrentParameters(reported);
    property_map newProperties;
    for (const auto& [key, value] : parameters) {
        if (findRow(key) != nullptr || findPortList(key) != nullptr) {
            newProperties.insert_or_assign(key, value);
            continue;
        }
        if (reported.find(key) == reported.end()) {
            gr::log::warning("block '{}': '{}' is not a setting", _layout->blockName(_block), key);
        }
    }

    if (const property_map failed = set(newProperties, ctx); !failed.empty()) {
        return std::unexpected(Error(gr::format("settings from property_map could not be loaded: {}", failed)));
    }
    return {};
}

void SettingsBase::updateActiveParametersUnlocked() noexcept { storeCurrentParameters(_activeParameters); }

void SettingsBase::storeCurrentParameters(property_map& parameters) const {
    for (const ParameterReader reader : _layout->readers) {
        reader(_block, parameters);
    }
    for (const PortListRow& list : _layout->portLists) {
        parameters.insert_or_assign(list.name, static_cast<gr::Size_t>(list.size(_block)));
    }
}

std::expected<void, Error> SettingsBase::resizePortList(std::string_view name, std::size_t n) {
    const PortListRow* list = findPortList(name);
    if (list == nullptr) {
        return std::unexpected(Error(gr::format("block '{}' has no port list '{}'", _layout->blockName(_block), name)));
    }
    if (n > port::kMaxPorts) {
        return std::unexpected(Error(gr::format("port list '{}' of block '{}' holds at most {} ports, not {}", name, _layout->blockName(_block), port::kMaxPorts, n)));
    }
    std::lock_guard   lg(_mutex);
    const std::size_t previousSize = list->size(_block);
    if (n == previousSize) {
        return {};
    }
    property_map oldSettings;
    storeCurrentParameters(oldSettings);
    if (std::expected<void, Error> resized = list->resize(_block, n); !resized) {
        return resized;
    }
    property_map newSettings;
    newSettings.insert_or_assign(name, static_cast<gr::Size_t>(n));
    property_map forwardSettings;
    if (_layout->acceptsSettings != nullptr && !_layout->acceptsSettings(_block, oldSettings, newSettings, forwardSettings)) {
        restorePortLists(_layout->portLists, _block, oldSettings);
        return std::unexpected(Error(gr::format("block '{}' refused {} ports on '{}'", _layout->blockName(_block), n, name)));
    }
    updateActiveParametersUnlocked();
    if (const std::size_t kept = list->size(_block); kept != n) {
        return std::unexpected(Error(gr::format("block '{}' keeps {} ports on '{}', not {}", _layout->blockName(_block), kept, name, n)));
    }
    return {};
}

} // namespace gr
