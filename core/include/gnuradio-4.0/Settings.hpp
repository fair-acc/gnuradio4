#ifndef GNURADIO_SETTINGS_HPP
#define GNURADIO_SETTINGS_HPP

#include <array>
#include <chrono>
#include <concepts>
#include <expected>
#include <format>
#include <mutex>
#include <optional>
#include <set>
#include <variant>

#include <gnuradio-4.0/AtomicRef.hpp>
#include <gnuradio-4.0/BlockTraits.hpp>
#include <gnuradio-4.0/Complex.hpp>
#include <gnuradio-4.0/LifeCycle.hpp>
#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/ValueHelper.hpp>
#include <gnuradio-4.0/WaitStrategy.hpp>
#include <gnuradio-4.0/annotated.hpp>
#include <gnuradio-4.0/config.hpp>
#include <gnuradio-4.0/meta/Format.hpp>
#include <gnuradio-4.0/meta/InlineHints.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>
#include <gnuradio-4.0/meta/immutable.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>
#include <gnuradio-4.0/meta/utils.hpp>

namespace gr {

namespace settings {

template<typename T>
constexpr bool isSupportedVectorOrTensorType() {
    if constexpr (gr::meta::vector_type<T> || gr::meta::array_type<T> || is_tensor<T>) {
        using ValueType = typename T::value_type;
        // TODO(follow-up PR): remove Value as collection element — it bypasses C++ type safety and breaks settings introspection
        return std::is_arithmetic_v<ValueType> || std::is_same_v<ValueType, std::string> || std::is_same_v<ValueType, std::pmr::string> || std::is_same_v<ValueType, std::complex<double>> || std::is_same_v<ValueType, std::complex<float>> || std::is_same_v<ValueType, gr::complex<double>> || std::is_same_v<ValueType, gr::complex<float>> || std::is_enum_v<ValueType> || std::is_same_v<ValueType, Value>;
    } else {
        return false;
    }
}

template<typename T>
constexpr bool isReadableMember() {
    auto isReadableImmutable = [] {
        if constexpr (gr::meta::is_immutable<T>{}) {
            return isReadableMember<typename T::value_type>();
        } else if constexpr (is_annotated<T>{}) {
            return isReadableMember<typename T::value_type>();

        } else {
            return false;
        }
    };
    // TODO(follow-up PR): remove Value as settings type — it erases type information, prevents validation, and complicates GRC YAML serialisation
    return std::is_arithmetic_v<T> || std::is_same_v<T, std::string> || std::is_same_v<T, std::pmr::string> || isSupportedVectorOrTensorType<T>() || std::is_same_v<T, property_map> //
           || std::is_same_v<T, std::complex<double>> || std::is_same_v<T, std::complex<float>> || std::is_same_v<T, gr::complex<double>> || std::is_same_v<T, gr::complex<float>> || std::is_enum_v<T> || std::is_same_v<T, Value> || isReadableImmutable();
}

template<typename T, typename TMember>
constexpr bool isWritableMember() {
    return isReadableMember<T>() && !std::is_const_v<T> && !std::is_const_v<TMember> && !gr::meta::is_immutable<TMember>{};
}

/// `CORE_NAMING_GUIDELINE.md` reserves a leading underscore for non-public fields. Such a member may still be
/// reflected -- that is what carries it with the block -- but it is off the public settings surface: it is neither
/// settable nor reported among the block's parameters, and `resetDefaults()` does not restore it.
[[nodiscard]] constexpr bool isPublicSettingName(std::string_view name) noexcept { return !name.starts_with('_'); }

/// the single test every walk over reflected members applies, so that no walk can forget it
template<typename TBlock, auto kIdx>
inline constexpr bool kIsPublicSetting = isPublicSettingName(refl::data_member_name<TBlock, kIdx>.view());

inline constexpr uint64_t convertTimePointToUint64Ns(const std::chrono::time_point<std::chrono::system_clock>& tp) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count();
    return static_cast<uint64_t>(ns);
}

/// what a type states about one of its public settings: constant, the same for every block of that type
struct SettingFacts {
    using Limit = std::variant<std::monostate, std::int64_t, std::uint64_t, double>; // in the setting's own type; monostate: no limit, or a range that is empty or spans the type
    std::string_view                  name;
    std::string_view                  valueType; // portable type name, `string` for both string types
    std::string_view                  enumType;  // empty: not an enum
    std::span<const std::string_view> enumValues;
    std::string_view                  description; // empty without `GR_ENABLE_BLOCK_DOCS`, as is `documentation`
    std::string_view                  documentation;
    std::string_view                  unit;
    bool                              visible = false;
    Limit                             min;
    Limit                             max;
};

template<typename T>
constexpr std::string_view portableTypeName() {
    if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::pmr::string>) {
        return "string";
    } else {
        return meta::type_name<T>();
    }
}

template<typename E>
inline constexpr auto kEnumNames = [] {
    constexpr auto                       values = gr::meta::enumValues<E>();                                                                                              // gr:ignore computed from template parameters (CLAUDE.md §3)
    constexpr auto                       nNamed = static_cast<std::size_t>(std::ranges::count_if(values, [](E value) { return gr::meta::enumName(value).has_value(); })); // gr:ignore computed from template parameters (CLAUDE.md §3)
    std::array<std::string_view, nNamed> names{};
    std::size_t                          i = 0UZ;
    for (E value : values) {
        if (const auto name = gr::meta::enumName(value)) {
            names[i++] = *name;
        }
    }
    return names;
}();

template<typename Type, typename TLimits>
constexpr std::pair<SettingFacts::Limit, SettingFacts::Limit> limitsOf() {
    using LimitValue          = typename TLimits::ValueType;
    constexpr bool kSpansType = [] {
        if constexpr (std::numeric_limits<LimitValue>::is_specialized) {
            return TLimits::MinRange == std::numeric_limits<LimitValue>::lowest() && TLimits::MaxRange == std::numeric_limits<LimitValue>::max();
        } else {
            return false;
        }
    }();
    const auto asLimit = [](auto bound) -> SettingFacts::Limit {
        if constexpr (std::floating_point<Type>) {
            return static_cast<double>(static_cast<Type>(bound));
        } else if constexpr (std::signed_integral<Type>) {
            return static_cast<std::int64_t>(static_cast<Type>(bound));
        } else if constexpr (std::unsigned_integral<Type> && !std::is_same_v<Type, bool>) {
            return static_cast<std::uint64_t>(static_cast<Type>(bound));
        } else {
            return std::monostate{};
        }
    };
    if constexpr (TLimits::MinRange != TLimits::MaxRange && !kSpansType) {
        return {asLimit(TLimits::MinRange), asLimit(TLimits::MaxRange)};
    } else {
        return {};
    }
}

} // namespace settings

struct ApplyStagedParametersResult {
    property_map forwardParameters; // parameters that should be forwarded to dependent child blocks
    property_map appliedParameters;
    property_map refusedParameters; // staged values the block did not take: outside their `Limits<>` or of the wrong type
};

namespace detail {

#ifdef __EMSCRIPTEN__
template<typename TValue>
auto castToGrSizeIfNeeded(const TValue& value) {
    if constexpr (std::is_same_v<TValue, std::size_t>) {
        return static_cast<gr::Size_t>(value);
    } else {
        return value;
    }
};
#else
template<typename TValue>
auto castToGrSizeIfNeeded(const TValue& value) {
    return value;
};
#endif

template<typename T>
auto unwrap_decorated_value(const T& value) {
    if constexpr (AnnotatedType<T>) {
        return castToGrSizeIfNeeded(value.value);
    } else if constexpr (meta::ImmutableType<T>) {
        return castToGrSizeIfNeeded(value.value());
    } else {
        return castToGrSizeIfNeeded(value);
    }
}

template<typename T>
const auto& unwrap_decorated_reference(const T& value) {
    if constexpr (AnnotatedType<T>) {
        return value.value;
    } else if constexpr (meta::ImmutableType<T>) {
        return value.value();
    } else {
        return value;
    }
};

std::size_t computeHash(const ValueView& value);

template<class T>
constexpr std::size_t hash_combine(std::size_t seed, const T& v) noexcept {
    std::hash<T> hasher;
    seed ^= hasher(v) + 0x9e3779b9UZ + (seed << 6) + (seed >> 2);
    return seed;
}

inline const auto computeValueHash = meta::overloaded([](const std::string_view& sv) { return std::hash<std::string_view>()(sv); }, //
    []<typename T>(const gr::Tensor<T>& tensor) {
        std::size_t seed = 9UZ;
        for (const auto& v : tensor) {
            seed = detail::hash_combine(seed, computeHash(Value(v)));
        }
        return seed;
    }, //
    [](const gr::property_map& map) {
        std::size_t seed = 0UZ;
        for (const auto& [k, v] : map) {
            std::size_t kv_seed = std::hash<std::string_view>()(k);
            seed                = detail::hash_combine(kv_seed, computeHash(v));
            seed                = detail::hash_combine(seed, kv_seed);
        }
        return seed;
    }, //
    [](const std::monostate) {
        // arbitrary constant seed
        return 0x9e3779b9UZ;
    }, //
    []<typename VT>(const std::complex<VT>& v) {
        std::hash<VT> hasher;
        std::size_t   seed = hasher(v.real());
        seed ^= hasher(v.imag()) + 0x9e3779b9UZ + (seed << 6) + (seed >> 2);
        return seed;
    }, //
    []<typename T>(const T& v) {
        if constexpr (gr::meta::complex_like<std::remove_cvref_t<T>>) {
            using value_t           = typename T::value_type;
            std::size_t        seed = std::hash<value_t>()(v.real());
            std::hash<value_t> hasher;
            seed ^= hasher(v.imag()) + 0x9e3779b9UZ + (seed << 6) + (seed >> 2);
            return seed;
        } else {
            return std::hash<T>()(v);
        }
    });

inline std::size_t computeHash(const ValueView& value) {
    std::size_t result = 0UZ;
    pmt::ValueVisitor([&result](const auto& v) { result = computeValueHash(v); }).visit(value);
    return result;
}

template<typename TCollection>
auto collectionToTensor(const TCollection& collection) {
    using TValue       = typename TCollection::value_type;
    using TTensorValue = std::conditional_t<std::is_same_v<std::string, TValue> || std::is_same_v<std::pmr::string, TValue>, Value, TValue>;
    Tensor<TTensorValue> result(extents_from, {collection.size()});
    std::ranges::copy(collection, result.begin());
    return result;
}

template<typename T, typename U = unwrap_if_wrapped_t<std::remove_cvref_t<T>>>
constexpr bool isEnumOrAnnotatedEnum = std::is_enum_v<U>;

template<typename T>
requires isEnumOrAnnotatedEnum<T>
std::expected<T, std::string> tryExtractEnumValue(const ValueView& pmt, std::string_view key) {

    auto str = pmt.value_or(std::string_view{});
    if (str.data() == nullptr) {
        return std::unexpected(gr::format("Field '{}' expects enum string, got different type", key));
    }

    if (auto opt = gr::meta::parseEnum<T>(str); opt.has_value()) {
        return *opt;
    }

    return std::unexpected(gr::format("Invalid enum value '{}' for key '{}'", str, key));
}

template<typename T, typename U = std::remove_cvref_t<T>>
requires isEnumOrAnnotatedEnum<U>
constexpr std::string_view enumToString(T&& enum_value) noexcept {
    // enumName returns a view into static reflection data; the map insert copies it into the blob.
    if constexpr (is_annotated<U>()) {
        return gr::meta::enumName(enum_value.value).value_or("");
    } else {
        return gr::meta::enumName(enum_value).value_or("");
    }
}

} // namespace detail

struct SettingsCtx {
    std::uint64_t time    = 0ULL; // UTC-based time-stamp in ns, time from which the setting is valid, 0U is undefined time
    std::string   context = {};   // user-defined multiplexing context for which the setting is valid

    auto operator<=>(const SettingsCtx&) const = default;

    [[nodiscard]] std::size_t hash() const noexcept { return detail::hash_combine(std::hash<std::uint64_t>()(time), context); }
};

template<typename TResult>
concept SettingsChangedResult = std::is_void_v<TResult> || std::same_as<TResult, std::expected<void, Error>>;

/**
 * @brief a concept verifying whether a processing block optionally provides a `settingsChanged` callback to react to
 * block configuration changes and/or to influence forwarded downstream parameters.
 *
 * Implementers may have:
 * 1. `settingsChanged(oldSettings, newSettings)`
 * 2. `settingsChanged(oldSettings, newSettings, forwardSettings)`
 *    - `forwardSettings` influences subsequent blocks.
 *      A forwarded `sample_rate` is the block's input rate. Block converts it when publishing an output tag.
 * `newSettings` holds every key staged for the active context, changed or not: `settings::changesValue` tells which carry a new value.
 * Returning `std::unexpected` refuses the change as a whole: every key of `newSettings` gets its previous value back.
 */
template<typename BlockType>
concept HasSettingsChangedCallback = requires(BlockType* block, const property_map& oldSettings, property_map& newSettings) {
    { block->settingsChanged(oldSettings, newSettings) } -> SettingsChangedResult;
} or requires(BlockType* block, const property_map& oldSettings, property_map& newSettings, property_map& forwardSettings) {
    { block->settingsChanged(oldSettings, newSettings, forwardSettings) } -> SettingsChangedResult;
};

/**
 * @brief a concept verifying whether a processing block optionally provides a `reset` callback to react to
 * block reset requests (being called after the settings have been reverted(.
 */
template<typename TBlock>
concept HasSettingsResetCallback = requires(TBlock* block) {
    { block->reset() };
};

namespace settings {
[[nodiscard]] inline bool changesValue(const property_map& oldSettings, const property_map& newSettings, std::string_view key) {
    const auto requested = newSettings.find(key);
    if (requested == newSettings.end()) {
        return false;
    }
    const auto previous = oldSettings.find(key);
    return previous == oldSettings.end() || !((*previous).second == (*requested).second);
}

/**
 * @brief Convert the given `value` to type `T`. If conversion fails or return diagnostic text.
 */
template<typename T>
[[nodiscard]] std::expected<T, std::string> convertParameter(std::string_view key, const ValueView& value) {
    if constexpr (std::is_enum_v<T>) {
        return detail::tryExtractEnumValue<T>(value, key);
    } else {
        if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::pmr::string>) {
            auto sv = value.value_or(std::string_view{});
            if (sv.data()) {
                return T(sv);
            } else {
                return std::unexpected(gr::format("value {} for key '{}' has wrong type {} {}, needs {}", value, key, value.value_type(), value.container_type(), std::string(meta::type_name<T>())));
            }

        } else if constexpr (meta::array_or_vector_type<T>) {
            using TValue      = typename T::value_type;
            using TTensorElem = std::conditional_t<std::is_same_v<TValue, std::string> || std::is_same_v<TValue, std::pmr::string>, Value, TValue>;
            Value                                  materialised; // owns the bytes tensorValue aliases (Tensor<Value> branch); declared here so the view outlives the if-constexpr block
            std::optional<TensorView<TTensorElem>> tensorValue;
            if constexpr (std::is_same_v<TTensorElem, Value>) {
                materialised = value.owned();
                tensorValue  = materialised.get_if<TensorView<TTensorElem>>();
            } else {
                tensorValue = value.template get_if<TensorView<TTensorElem>>();
            }
            if (!tensorValue) {
                return std::unexpected(gr::format("Value {} is not a tensor of {}", value, meta::type_name<TTensorElem>()));
            }
            T converted;
            if constexpr (meta::array_type<T>) {
                if (tensorValue->size() != std::tuple_size_v<T>) {
                    return std::unexpected(gr::format("tensor size {} does not match array size {}", tensorValue->size(), std::tuple_size_v<T>));
                }
            } else {
                converted.resize(tensorValue->size());
            }
            if constexpr (std::is_same_v<TValue, std::string> || std::is_same_v<TValue, std::pmr::string>) {
                std::ranges::transform(*tensorValue, converted.begin(), [](const Value& in) { return TValue(in.value_or(std::string_view{})); });
            } else {
                std::ranges::copy(*tensorValue, converted.begin());
            }
            return converted;

        } else {
            constexpr bool strictChecks = false;
            auto           converted    = pmt::convert_safely<T, strictChecks>(value);
            if (!converted) {
                return std::unexpected(gr::format("value {} for key '{}' has wrong type {} {}, needs {}", value, key, value.value_type(), value.container_type(), std::string(meta::type_name<T>())));
            }
            return *converted;
        }
    }
}

} // namespace settings

namespace detail {
// Free templates (not CtxSettings<TBlock>::) so the bodies instantiate once per Type
// instead of once per (TBlock, Type).
template<typename Type>
inline std::optional<std::string> setParameterImpl(std::string_view key, const ValueView& value, property_map& newParameters) {
    if (auto convertedValue = settings::convertParameter<Type>(key, value); convertedValue) [[likely]] {
        if constexpr (detail::isEnumOrAnnotatedEnum<Type>) {
            newParameters.insert_or_assign(key, detail::enumToString(convertedValue.value()));
        } else if constexpr (meta::array_or_vector_type<Type>) {
            newParameters.insert_or_assign(key, Value(detail::collectionToTensor(*convertedValue)));
        } else {
            newParameters.insert_or_assign(key, detail::castToGrSizeIfNeeded(convertedValue.value()));
        }
        return std::nullopt;
    } else {
        return convertedValue.error();
    }
}

/// a staged value, already in its setting's wire type, as the member's type; nullopt when it holds another type
template<typename Type>
[[nodiscard]] std::optional<Type> stagedAs(std::string_view key, const ValueView& staged) {
    const auto converted = [&] {
        auto value = settings::convertParameter<Type>(key, staged);
        return value ? std::optional<Type>(std::move(*value)) : std::nullopt;
    };
    if constexpr (std::is_enum_v<Type>) {
        return converted();
    } else if constexpr (std::is_same_v<Type, std::string> || std::is_same_v<Type, std::pmr::string>) {
        const auto text = staged.value_or(std::string_view{});
        return text.data() != nullptr ? std::optional<Type>(Type(text)) : std::nullopt;
    } else if constexpr (meta::array_or_vector_type<Type>) {
        return converted();
#ifdef __EMSCRIPTEN__
    } else if constexpr (std::is_same_v<Type, std::size_t> && !std::is_same_v<std::size_t, gr::Size_t>) {
        const auto* size = staged.get_if<gr::Size_t>(); // raw ptr (checked_access_ptr terminates on null)
        return size != nullptr ? std::optional<Type>(static_cast<std::size_t>(*size)) : std::nullopt;
#endif
    } else if constexpr (std::is_same_v<Type, property_map>) {
        const auto map = staged.template get_if<property_map>();
        return map ? std::optional<Type>(map->owned()) : std::nullopt;
    } else if constexpr (gr::TensorLike<Type>) {
        using Element = std::remove_const_t<typename Type::value_type>;
        if constexpr (std::same_as<Element, pmt::Value>) {
            const pmt::Value owned(staged);
            return owned.template get_if<gr::TensorView<Element>>().has_value() ? std::optional<Type>(owned.template value_or<Type>(Type{})) : std::nullopt;
        } else {
            return staged.template get_if<gr::TensorView<Element>>().has_value() ? std::optional<Type>(staged.template value_or<Type>(Type{})) : std::nullopt;
        }
    } else {
        const auto* value = staged.get_if<Type>(); // raw ptr (checked_access_ptr terminates on null)
        return value != nullptr ? std::optional<Type>(*value) : std::nullopt;
    }
}
} // namespace detail

/** one bit per public writable setting, by its row in the block's name-sorted settings table: set = the setting follows tags */
using AutoUpdateBits = std::pmr::vector<bool>;

struct SettingsBase {
    struct CtxSettingsPair {
        SettingsCtx  context;
        property_map settings;
        bool         timed = false; // stored with an explicit time; only a timed version expires by `gr:ctx_expire`
    };
    virtual ~SettingsBase() = default;

    /**
     * @brief returns if there are stored settings that haven't been applied yet.
     */
    [[nodiscard]] virtual bool changed() const noexcept    = 0;
    virtual void               setChanged(bool b) noexcept = 0;

    /**
     * @brief Set initial parameters provided in the Block constructor to ensure they are available during Settingd::init()
     */
    virtual void setInitBlockParameters(const property_map& parameters) = 0;

    /// applies the init parameters provided in the Block constructor; returns those it could not apply, which keep their defaults
    virtual property_map init() = 0;

    /**
     * @brief Add new key-value pairs to stored parameters.
     * N.B. settings become staged after calling activateContext(), and after executing 'applyStagedParameters()' settings are applied (usually done early on in the 'Block::work()' function)
     * @return key-value pairs that could not be set
     */
    [[nodiscard]] virtual property_map set(const property_map& parameters, SettingsCtx ctx = {}) = 0;

    /**
     * @brief Add new key-value pairs to stagedParameters. The changes do not affect storedParameters.
     * @return key-value pairs that could not be set
     */
    [[nodiscard]] virtual property_map setStaged(const property_map& parameters) = 0;

    virtual void storeDefaults() = 0;
    virtual void resetDefaults() = 0;

    /**
     * @brief return the name of the active context
     */
    [[nodiscard]] virtual const SettingsCtx& activeContext() const noexcept = 0;

    /**
     * @brief removes the given context
     * @return true on success
     */
    [[nodiscard]] virtual bool removeContext(SettingsCtx ctx) = 0;

    /**
     * @brief Set new activate context and set staged parameters
     * @return best match context or std::nullopt if best match context is not found in storage
     */
    [[nodiscard]] virtual std::optional<SettingsCtx> activateContext(SettingsCtx ctx = {}) = 0;

    /**
     * @brief updates parameters based on block input tags for those with keys stored in `autoUpdateParameters()`
     * a changed standard setting (`gr::tag::kDefaultTags`) is published downstream as a tag; other settings stay local
     */
    virtual void autoUpdate(const property_map_view& tagMap) = 0;

    /**
     * @brief return all (or for selected multiple keys) available active block settings as key-value pairs
     */
    [[nodiscard]] virtual property_map get(std::span<const std::string> parameter_keys = {}) const noexcept = 0;

    /**
     * @brief return available active block setting as key-value pair for a single key
     */
    [[nodiscard]] virtual std::optional<Value> get(const std::string& parameter_key) const noexcept = 0;

    /**
     * @brief return all (or for selected multiple keys) stored block settings for provided context as key-value pairs
     */
    [[nodiscard]] virtual std::optional<property_map> getStored(std::span<const std::string> parameterKeys = {}, SettingsCtx ctx = {}) const noexcept = 0;

    /**
     * @brief return available stored block setting for provided context as key-value pair for a single key
     */
    [[nodiscard]] virtual std::optional<Value> getStored(const std::string& parameter_key, SettingsCtx ctx = {}) const noexcept = 0;

    /**
     * @brief return number of all sets of stored parameters
     */
    [[nodiscard]] virtual gr::Size_t getNStoredParameters() const noexcept = 0;

    /**
     * @brief return number of sets of auto update parameters
     */
    [[nodiscard]] virtual gr::Size_t getNAutoUpdateParameters() const noexcept = 0;

    // transparent string-view comparator: cross-allocator lookups (std::string ↔ std::pmr::string ↔ string_view).
    struct PmrStringLess {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept { return a < b; }
    };
    using StoredParametersMap = std::pmr::map<std::pmr::string, std::vector<CtxSettingsPair>, PmrStringLess>;

    /**
     * @brief return _storedParameters
     */
    [[nodiscard]] virtual StoredParametersMap getStoredAll() const noexcept = 0;

    /**
     * @brief returns the staged/not-yet-applied new parameters
     */
    [[nodiscard]] virtual const property_map& stagedParameters() const = 0;

    /** the names of the settings that follow tags, sorted; a copy taken under the settings mutex */
    [[nodiscard]] virtual std::pmr::vector<std::string_view> autoUpdateParameters(SettingsCtx ctx = {}) noexcept = 0;

    [[nodiscard]] virtual const property_map& defaultParameters() const noexcept = 0;

    /** unlocked: the block's work thread writes it (applyStagedParameters, updateActiveParameters) and is the only thread that may read it by reference; others use get() */
    [[nodiscard]] virtual const property_map& activeParameters() const noexcept = 0;

    /**
     * @brief synchronise map-based with actual block field-based settings
     * returns map with key-value tags that should be forwarded
     * to dependent/child blocks.
     */
    [[nodiscard]] virtual ApplyStagedParametersResult applyStagedParameters() = 0;

    /**
     * @brief synchronises the map-based with the block's field-based parameters
     * (N.B. usually called after the staged parameters have been synchronised)
     */
    virtual void updateActiveParameters() noexcept = 0;

    virtual void deferNotification(const property_map& appliedParameters) = 0;

    [[nodiscard]] virtual std::optional<property_map> takeDeferredNotification() = 0;

    /**
     * @brief Loads parameters from a property_map by matching pmt keys to TBlock's writable data members.
     * Handles type conversion and special cases, such as std::vector<bool>.
     */
    [[nodiscard]] virtual std::expected<void, Error> loadParametersFromPropertyMap(const property_map& parameters, const SettingsCtx& ctx = {}) = 0;

    /// the context of the latest context tag, as the stream carries it, before it resolved to `activeContext()`; empty before the first one and after one that ends its context
    [[nodiscard]] virtual const SettingsCtx& liveContext() const noexcept = 0;

    /// sizes the port list `name` to `n` ports, as connecting an edge past its end does: only this row applies, and `settingsChanged` may refuse it;
    /// the caller holds the block still (stopped, or its workers paused)
    [[nodiscard]] virtual std::expected<void, Error> resizePortList(std::string_view name, std::size_t n) = 0;
}; // struct SettingsBase

/**
 * @brief Non-templated base class for CtxSettings containing all type-independent data and logic.
 * This is compiled once in Settings.cpp rather than instantiated per block type. (Optimization I)
 */
class CtxSettingsBase : public SettingsBase {
public:
    /// one public writable setting: `set` converts a value into a parameter map, `applyStaged` writes it into the block's member
    struct SettingRow {
        std::string_view name;
        std::optional<std::string> (*set)(std::string_view key, const ValueView& value, property_map& parameters);
        bool (*applyStaged)(void* block, std::string_view key, const ValueView& value);
        bool (*restoreUnvalidated)(void* block, std::string_view key, const ValueView& value);
    };
    /// a port list (a std::vector of ports), sized like a setting under its own name, but neither stored per context, restored as a default nor set by a tag
    struct PortListRow {
        std::string_view name;
        std::size_t (*size)(const void* block);
        std::expected<void, Error> (*resize)(void* block, std::size_t n);
    };
    using ParameterReader  = void (*)(const void* block, property_map& parameters);
    using CanonicalIdFlags = std::array<bool, gr::pmt::keys::kCanonical.size() + 1UZ>;

    /// the type-dependent half of a block's settings, built once per block type by `CtxSettings<TBlock>`; a callback is nullptr when the block has none
    struct SettingsLayout {
        std::span<const SettingRow>      rows;      // sorted by name
        std::span<const PortListRow>     portLists; // sorted by name
        std::span<const ParameterReader> readers;
        const CanonicalIdFlags*          relevantIds                                                                              = nullptr; // the canonical tag keys `autoUpdate` acts on
        std::string_view (*blockName)(const void* block)                                                                          = nullptr;
        bool (*acceptsSettings)(void* block, property_map& oldSettings, property_map& newSettings, property_map& forwardSettings) = nullptr;
        void (*reset)(void* block)                                                                                                = nullptr;
        bool (*isRunning)(const void* block)                                                                                      = nullptr; // a running block's port lists stay as they are
    };

    [[nodiscard]] static constexpr bool isDefaultsControl(std::string_view name) noexcept { return name == gr::tag::kResetDefaults.shortKey() || name == gr::tag::kStoreDefaults.shortKey(); }
    [[nodiscard]] static constexpr bool isContextControl(std::string_view name) noexcept { return name == gr::tag::kContext.shortKey() || name == gr::tag::kContextExpire.shortKey() || name == gr::tag::kContextReset.shortKey(); }

protected:
    const SettingsLayout* _layout;
    void*                 _block;

    mutable bool              _changed{false};
    mutable gr::AtomicMutex<> _mutex{};

    // all routed through the block's mechanics resource (captured via TLS at construction)
    mutable StoredParametersMap                _storedParameters{std::pmr::polymorphic_allocator<>{ResourceProfile::currentTls().mechanicsResource()}};
    property_map                               _defaultParameters{ResourceProfile::currentTls().mechanicsResource()};
    property_map                               _initBlockParameters{ResourceProfile::currentTls().mechanicsResource()};
    std::pmr::map<SettingsCtx, AutoUpdateBits> _autoUpdateParameters{std::pmr::polymorphic_allocator<>{ResourceProfile::currentTls().mechanicsResource()}};
    std::pmr::map<SettingsCtx, AutoUpdateBits> _autoUpdateRestoredOnRefusal{std::pmr::polymorphic_allocator<>{ResourceProfile::currentTls().mechanicsResource()}};
    SettingsCtx                                _activeCtx{};
    SettingsCtx                                _liveCtx{};
    property_map                               _stagedParameters{ResourceProfile::currentTls().mechanicsResource()};
    property_map                               _activeParameters{ResourceProfile::currentTls().mechanicsResource()};
    mutable bool                               _notificationPending{false};
    property_map                               _deferredNotification{ResourceProfile::currentTls().mechanicsResource()};

    std::uint64_t                                                 _latestTagTime = 0ULL; // UTC ns of the latest context tag applied, 0: none yet; the clock expiry runs on
    std::pmr::set<std::pmr::string, std::less<>>                  _warnedContexts{std::pmr::polymorphic_allocator<>{ResourceProfile::currentTls().mechanicsResource()}};
    std::pmr::map<std::pmr::string, std::uint64_t, PmrStringLess> _contextLastSeen{std::pmr::polymorphic_allocator<>{ResourceProfile::currentTls().mechanicsResource()}}; // UTC ns of the latest context tag resolved to a stored context

    const std::size_t _timePrecisionTolerance = 100; // ns, now used for emscripten

    CtxSettingsBase(const SettingsLayout& layout, void* block) noexcept : _layout(&layout), _block(block) {}

public:
    // Settings configuration
    std::uint64_t expiry_time{std::numeric_limits<std::uint64_t>::max()};

    // --- Type-independent virtual method implementations (defined in Settings.cpp) ---

    [[nodiscard]] bool changed() const noexcept override { return gr::atomic_ref(_changed).load_acquire(); }
    void               setChanged(bool b) noexcept override;
    void               setInitBlockParameters(const property_map& parameters) override;

    [[nodiscard]] const SettingsCtx& activeContext() const noexcept override;
    [[nodiscard]] const SettingsCtx& liveContext() const noexcept override;

    [[nodiscard]] const property_map& defaultParameters() const noexcept override;
    [[nodiscard]] const property_map& activeParameters() const noexcept override;

    [[nodiscard]] property_map         get(std::span<const std::string> parameterKeys = {}) const noexcept override;
    [[nodiscard]] std::optional<Value> get(const std::string& parameterKey) const noexcept override;

    [[nodiscard]] std::optional<property_map> getStored(std::span<const std::string> parameterKeys = {}, SettingsCtx ctx = {}) const noexcept override;
    [[nodiscard]] std::optional<Value>        getStored(const std::string& parameterKey, SettingsCtx ctx = {}) const noexcept override;

    [[nodiscard]] gr::Size_t getNStoredParameters() const noexcept override;
    [[nodiscard]] gr::Size_t getNAutoUpdateParameters() const noexcept override;

    [[nodiscard]] StoredParametersMap getStoredAll() const noexcept override;

    [[nodiscard]] const property_map& stagedParameters() const override;

    [[nodiscard]] std::pmr::vector<std::string_view> autoUpdateParameters(SettingsCtx ctx = {}) noexcept override;

    [[nodiscard]] property_map setStaged(const property_map& parameters) override;

    void                                      deferNotification(const property_map& appliedParameters) override;
    [[nodiscard]] std::optional<property_map> takeDeferredNotification() override;

    [[nodiscard]] std::optional<SettingsCtx> activateContext(SettingsCtx ctx = {}) override;
    [[nodiscard]] bool                       removeContext(SettingsCtx ctx) override;

    void assignFrom(const CtxSettingsBase& other);
    void assignFrom(CtxSettingsBase&& other) noexcept;

    property_map                              init() override;
    [[nodiscard]] property_map                set(const property_map& parameters, SettingsCtx ctx = {}) override;
    void                                      storeDefaults() override;
    void                                      resetDefaults() override;
    void                                      autoUpdate(const property_map_view& tagMap) override;
    [[nodiscard]] ApplyStagedParametersResult applyStagedParameters() override;
    void                                      updateActiveParameters() noexcept override;
    [[nodiscard]] std::expected<void, Error>  loadParametersFromPropertyMap(const property_map& parameters, const SettingsCtx& ctx = {}) override;
    [[nodiscard]] std::expected<void, Error>  resizePortList(std::string_view name, std::size_t n) override;

protected:
    [[nodiscard]] const SettingRow*  findRow(std::string_view name) const noexcept;
    [[nodiscard]] const PortListRow* findPortList(std::string_view name) const noexcept;
    [[nodiscard]] std::size_t        rowIndex(const SettingRow& row) const noexcept { return static_cast<std::size_t>(&row - _layout->rows.data()); }
    [[nodiscard]] property_map       stage(const property_map& parameters); // the caller holds `_mutex`
    void                             storeCurrentParameters(property_map& parameters) const;
    void                             updateActiveParametersUnlocked() noexcept;

    // --- Private helpers (defined in Settings.cpp) ---
    [[nodiscard]] std::optional<std::string>    findBestMatchCtx(std::string_view contextToSearch, std::uint64_t time) const; // time 0: any version
    [[nodiscard]] std::optional<SettingsCtx>    findBestMatchSettingsCtx(const SettingsCtx& ctx) const;
    [[nodiscard]] std::optional<property_map>   getBestMatchStoredParameters(const SettingsCtx& ctx) const;
    [[nodiscard]] std::optional<AutoUpdateBits> getBestMatchAutoUpdateParameters(const SettingsCtx& ctx) const;
    [[nodiscard]] AutoUpdateBits                allWritableBits() const;
    void                                        resolveDuplicateTimestamp(SettingsCtx& ctx);
    void                                        addStoredParameters(const property_map& newParameters, const SettingsCtx& ctx, bool timed);
    void                                        removeExpiredStoredParameters();
    void                                        expireContexts(std::uint64_t before, std::optional<std::string_view> target, std::string_view exempt); // `gr:ctx_expire`
    void                                        amendStoredParameters(const property_map& staged, const property_map& kept);                           // a stored value equal to a refused staged one becomes the kept one
    [[nodiscard]] std::optional<std::string>    contextInTag(const property_map_view& tagMap) const;
    [[nodiscard]] std::optional<std::uint64_t>  contextTimeInTag(const property_map_view& tagMap) const;
    [[nodiscard]] std::optional<SettingsCtx>    createSettingsCtxFromTag(const property_map_view& tagMap) const;
}; // class CtxSettingsBase

template<typename TBlock>
class CtxSettings : public CtxSettingsBase {
    template<std::size_t kIdx, typename RawType, typename Type, bool kValidate>
    static bool applyStagedImpl(void* block, std::string_view key, const ValueView& stagedValue) {
        auto&               member = refl::data_member<kIdx>(*static_cast<TBlock*>(block));
        std::optional<Type> value  = detail::stagedAs<Type>(key, stagedValue);
        if constexpr (is_annotated<RawType>() && kValidate) {
            return value && member.validate_and_set(*value);
        } else if constexpr (is_annotated<RawType>()) {
            if (value) {
                member.value = std::move(*value);
            }
            return value.has_value();
        } else {
            if (value) {
                member = std::move(*value);
            }
            return value.has_value();
        }
    }

    template<std::size_t kIdx, typename Type>
    static void readParameterImpl(const void* block, property_map& parameters) {
        constexpr std::string_view key    = refl::data_member_name<TBlock, kIdx>.view();
        const auto&                member = refl::data_member<kIdx>(*static_cast<const TBlock*>(block));
        if constexpr (detail::isEnumOrAnnotatedEnum<Type>) {
            parameters.insert_or_assign(key, detail::enumToString(member));
        } else if constexpr (meta::array_or_vector_type<Type>) {
            parameters.insert_or_assign(key, Value(detail::collectionToTensor(detail::unwrap_decorated_reference(member))));
        } else {
            parameters.insert_or_assign(key, detail::unwrap_decorated_value(member));
        }
    }

public:
    template<std::size_t kIdx>
    static constexpr settings::SettingFacts kFacts = [] {
        using RawType = std::remove_cvref_t<refl::data_member_type<TBlock, kIdx>>;
        using Type    = unwrap_if_wrapped_t<RawType>;
        settings::SettingFacts setting{};
        setting.name      = refl::data_member_name<TBlock, kIdx>.view();
        setting.valueType = settings::portableTypeName<Type>();
        if constexpr (std::is_enum_v<Type>) {
            setting.enumType   = gr::meta::type_name<Type>();
            setting.enumValues = settings::kEnumNames<Type>;
        }
        if constexpr (AnnotatedType<RawType>) {
            if constexpr (GR_ENABLE_BLOCK_DOCS) {
                setting.description   = RawType::description();
                setting.documentation = RawType::documentation();
            }
            setting.unit                       = RawType::unit();
            setting.visible                    = RawType::visible();
            std::tie(setting.min, setting.max) = settings::limitsOf<Type, typename RawType::LimitType>();
        }
        return setting;
    }();

    template<std::size_t kIdx>
    static constexpr bool kIsSettingMember = [] {
        using MemberType = refl::data_member_type<TBlock, kIdx>;
        using Type       = unwrap_if_wrapped_t<std::remove_cvref_t<MemberType>>;
        return settings::isWritableMember<Type, MemberType>() && settings::kIsPublicSetting<TBlock, kIdx>;
    }();

    /// the facts of the public settings `TBlock` declares itself, or with `kInherited` those of its `gr::Block` base, in declaration order
    template<bool kInherited>
    static constexpr auto kSettingFacts = [] {
        constexpr std::size_t kBaseCount = [] {
            if constexpr (requires { typename TBlock::base_t; }) {
                return refl::data_member_count<typename TBlock::base_t>;
            } else {
                return 0UZ;
            }
        }();
        constexpr auto                              isListed = []<std::size_t kI>() { return kIsSettingMember<kI> && (kI < kBaseCount) == kInherited; };
        constexpr std::size_t                       nListed  = [&isListed]<std::size_t... kIs>(std::index_sequence<kIs...>) { return (std::size_t{isListed.template operator()<kIs>()} + ... + 0UZ); }(std::make_index_sequence<refl::data_member_count<TBlock>>{});
        std::array<settings::SettingFacts, nListed> facts{};
        std::size_t                                 next = 0UZ;
        refl::for_each_data_member_index<TBlock>([&facts, &next, &isListed](auto kIdx) {
            if constexpr (isListed.template operator()<decltype(kIdx)::value>()) {
                facts[next++] = kFacts<decltype(kIdx)::value>;
            }
        });
        return facts;
    }();

    [[nodiscard]] static consteval auto makeSettingRows() {
        constexpr std::size_t         nRows = []<std::size_t... kIs>(std::index_sequence<kIs...>) { return (std::size_t{kIsSettingMember<kIs>} + ... + 0UZ); }(std::make_index_sequence<refl::data_member_count<TBlock>>{});
        std::array<SettingRow, nRows> rows{};
        std::size_t                   row = 0UZ;
        refl::for_each_data_member_index<TBlock>([&rows, &row](auto kIdx) {
            constexpr std::size_t kI = decltype(kIdx)::value;
            using RawType            = std::remove_cvref_t<refl::data_member_type<TBlock, kI>>;
            using Type               = unwrap_if_wrapped_t<RawType>;
            if constexpr (kIsSettingMember<kI>) {
                static_assert(tag::hasCanonicalSettingType<Type>(refl::data_member_name<TBlock, kI>.view()), "a setting named like a canonical tag key must have the tag's value type, or a std::vector of it");
                rows[row++] = SettingRow{refl::data_member_name<TBlock, kI>.view(), &detail::setParameterImpl<Type>, &applyStagedImpl<kI, RawType, Type, true>, &applyStagedImpl<kI, RawType, Type, false>};
            }
        });
        std::ranges::sort(rows, {}, &SettingRow::name);
        return rows;
    }

    [[nodiscard]] static constexpr std::span<const SettingRow> settingRows() noexcept {
        static constexpr auto kRows = makeSettingRows();
        return kRows;
    }

    [[nodiscard]] static constexpr bool isSetting(std::string_view name) noexcept { return std::ranges::binary_search(settingRows(), name, {}, &SettingRow::name); }

    [[nodiscard]] static constexpr const CanonicalIdFlags& canonicalSettingIds() noexcept {
        static constexpr auto kIds = gr::pmt::keys::idFlagsWhere([](std::string_view name) { return isSetting(name); });
        return kIds;
    }

    [[nodiscard]] static constexpr const CanonicalIdFlags& canonicalRelevantIds() noexcept {
        static constexpr auto kIds = gr::pmt::keys::idFlagsWhere([](std::string_view name) { return isSetting(name) || isDefaultsControl(name) || isContextControl(name); });
        return kIds;
    }

    template<std::size_t kIdx>
    static constexpr bool kIsPortListMember = [] {
        using MemberType = std::remove_cvref_t<refl::data_member_type<TBlock, kIdx>>;
        if constexpr (meta::is_instantiation_of<MemberType, std::vector>) {
            return traits::port::is_port_v<typename MemberType::value_type> && settings::kIsPublicSetting<TBlock, kIdx>;
        } else {
            return false;
        }
    }();

    template<std::size_t kIdx>
    static std::expected<void, Error> resizePortListImpl(void* block, std::size_t n) {
        TBlock&                          typed   = *static_cast<TBlock*>(block);
        const std::expected<void, Error> resized = resizePorts(refl::data_member<kIdx>(typed), n);
        if constexpr (requires { typed.inputStreamCache.invalidateConfig(); }) {
            typed.inputStreamCache.invalidateConfig();
            typed.outputStreamCache.invalidateConfig();
        }
        return resized;
    }

    [[nodiscard]] static consteval auto makePortListRows() {
        constexpr std::size_t          nRows = []<std::size_t... kIs>(std::index_sequence<kIs...>) { return (std::size_t{kIsPortListMember<kIs>} + ... + 0UZ); }(std::make_index_sequence<refl::data_member_count<TBlock>>{});
        std::array<PortListRow, nRows> rows{};
        std::size_t                    row = 0UZ;
        refl::for_each_data_member_index<TBlock>([&rows, &row](auto kIdx) {
            constexpr std::size_t kI = decltype(kIdx)::value;
            if constexpr (kIsPortListMember<kI>) {
                rows[row++] = PortListRow{refl::data_member_name<TBlock, kI>.view(), [](const void* block) { return refl::data_member<kI>(*static_cast<const TBlock*>(block)).size(); }, &resizePortListImpl<kI>};
            }
        });
        std::ranges::sort(rows, {}, &PortListRow::name);
        return rows;
    }

    template<std::size_t kIdx>
    static constexpr bool kHasParameterReader = settings::isReadableMember<unwrap_if_wrapped_t<std::remove_cvref_t<refl::data_member_type<TBlock, kIdx>>>>() && settings::kIsPublicSetting<TBlock, kIdx>;

    [[nodiscard]] static consteval auto makeParameterReaders() {
        constexpr std::size_t                 nReaders = []<std::size_t... kIs>(std::index_sequence<kIs...>) { return (std::size_t{kHasParameterReader<kIs>} + ... + 0UZ); }(std::make_index_sequence<refl::data_member_count<TBlock>>{});
        std::array<ParameterReader, nReaders> readers{};
        std::size_t                           reader = 0UZ;
        refl::for_each_data_member_index<TBlock>([&readers, &reader](auto kIdx) {
            if constexpr (kHasParameterReader<kIdx>) {
                readers[reader++] = &readParameterImpl<kIdx, unwrap_if_wrapped_t<std::remove_cvref_t<refl::data_member_type<TBlock, kIdx>>>>;
            }
        });
        return readers;
    }

    [[nodiscard]] static constexpr const SettingsLayout& layout() noexcept {
        static constexpr auto           kReaders   = makeParameterReaders();
        static constexpr auto           kPortLists = makePortListRows();
        static constexpr SettingsLayout kLayout    = [] {
            SettingsLayout result;
            result.rows        = settingRows();
            result.portLists   = kPortLists;
            result.readers     = kReaders;
            result.relevantIds = &canonicalRelevantIds();
            result.blockName   = [](const void* block) -> std::string_view {
                if constexpr (requires(const TBlock& typed) { std::string_view{typed.name.value}; }) {
                    return std::string_view{static_cast<const TBlock*>(block)->name.value};
                } else {
                    return gr::meta::type_name<TBlock>();
                }
            };
            if constexpr (HasSettingsChangedCallback<TBlock>) {
                result.acceptsSettings = [](void* block, property_map& oldSettings, property_map& newSettings, property_map& forwardSettings) -> bool {
                    TBlock&    typed               = *static_cast<TBlock*>(block);
                    const auto callSettingsChanged = [&] {
                        if constexpr (requires { typed.settingsChanged(oldSettings, newSettings); }) {
                            return typed.settingsChanged(oldSettings, newSettings);
                        } else {
                            return typed.settingsChanged(oldSettings, newSettings, forwardSettings);
                        }
                    };
                    if constexpr (std::is_void_v<decltype(callSettingsChanged())>) {
                        callSettingsChanged();
                    } else if (std::expected<void, Error> accepted = callSettingsChanged(); !accepted) [[unlikely]] {
                        typed.reportRefusedSettings(accepted.error().message + "; keeping the previous settings");
                        return false;
                    }
                    return true;
                };
            }
            if constexpr (requires(const TBlock& typed) { typed.state(); }) {
                result.isRunning = [](const void* block) { return lifecycle::isActive(static_cast<const TBlock*>(block)->state()); };
            }
            if constexpr (HasSettingsResetCallback<TBlock>) {
                result.reset = [](void* block) {
                    TBlock& typed = *static_cast<TBlock*>(block);
                    if constexpr (std::is_void_v<decltype(typed.reset())>) {
                        typed.reset();
                    } else if (std::expected<void, Error> done = typed.reset(); !done) [[unlikely]] {
                        typed.emitErrorMessage("reset()", std::move(done.error()));
                        std::ignore = typed.changeStateTo(std::remove_cvref_t<decltype(typed.state())>::ERROR);
                    }
                };
            }
            return result;
        }();
        return kLayout;
    }

    explicit CtxSettings(TBlock& block) noexcept : CtxSettingsBase(layout(), &block) {
        static_assert(refl::reflectable<TBlock>, "a block's settings are its reflected members");
        if constexpr (requires { &TBlock::settingsChanged; }) { // if settingsChanged is defined
            static_assert(HasSettingsChangedCallback<TBlock>, "if provided, settingsChanged must have either a `(const property_map& old, property_map& new, property_map& fwd)`"
                                                              "or `(const property_map& old, property_map& new)` parameter signature, and return `void` or `std::expected<void, gr::Error>`.");
        }

        if constexpr (requires { &TBlock::reset; }) { // if reset is defined
            static_assert(HasSettingsResetCallback<TBlock>, "if provided, reset() may have no function parameters");
        }
    }

    // Not safe as CtxSettings has a pointer back to the block
    // that owns it
    CtxSettings(const CtxSettings& other)            = delete;
    CtxSettings(CtxSettings&& other)                 = delete;
    CtxSettings& operator=(const CtxSettings& other) = delete;
    CtxSettings& operator=(CtxSettings&& other)      = delete;

    CtxSettings(TBlock& block, const CtxSettings& other) : CtxSettingsBase(layout(), &block) { assignFrom(other); }

    CtxSettings(TBlock& block, CtxSettings&& other) noexcept : CtxSettingsBase(layout(), &block) { assignFrom(std::move(other)); }
}; // class CtxSettings

} // namespace gr

namespace std {
template<>
struct hash<gr::SettingsCtx> {
    [[nodiscard]] size_t operator()(const gr::SettingsCtx& ctx) const noexcept { return ctx.hash(); }
};
} // namespace std

#endif // GNURADIO_SETTINGS_HPP
