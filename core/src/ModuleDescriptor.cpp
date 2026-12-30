#include <gnuradio-4.0/ModuleDescriptor.hpp>

#include <gnuradio-4.0/AbiHeadersHash.hpp>
#include <gnuradio-4.0/Compression.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <compare>
#include <format>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

namespace gr::module {

namespace {

struct Field {
    std::string_view key;
    std::string_view value;

    bool operator==(const Field&) const = default;
};

std::vector<Field> splitFields(std::string_view fingerprint) {
    auto toField = [](const auto& token) {
        const std::string_view text{token.begin(), token.end()};
        const std::size_t      eq = text.find('=');
        return Field{text.substr(0, eq), eq == std::string_view::npos ? std::string_view{} : text.substr(eq + 1)};
    };
    return fingerprint | std::views::split(';') | std::views::transform(toField) | std::ranges::to<std::vector>();
}

template<typename... Args>
std::unexpected<Error> refuse(std::format_string<Args...> format, Args&&... args) {
    return std::unexpected(Error{std::format(format, std::forward<Args>(args)...)});
}

struct VersionParts {
    std::array<std::uint64_t, 3> core{};
    std::string_view             preRelease;
};

std::expected<VersionParts, Error> parseVersion(std::string_view text) {
    const auto       isIdentifierChar = [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '-'; };
    const auto       areIdentifiers   = [&isIdentifierChar](std::string_view identifiers) { return !identifiers.empty() && std::ranges::all_of(identifiers | std::views::split('.'), [&isIdentifierChar](const auto& identifier) { return !identifier.empty() && std::ranges::all_of(identifier, isIdentifierChar); }); };
    std::string_view version          = text.substr(0, text.find('+'));
    const bool       hasBuild         = version.size() < text.size();
    const bool       buildIsOkay      = !hasBuild || areIdentifiers(text.substr(version.size() + 1UZ));
    version                           = version.starts_with('v') ? version.substr(1) : version;
    const std::size_t      dash       = version.find('-');
    const std::string_view number     = version.substr(0, dash);
    VersionParts           parts{.preRelease = dash == std::string_view::npos ? std::string_view{} : version.substr(dash + 1)};
    const bool             preReleaseIsOkay = dash == std::string_view::npos || areIdentifiers(parts.preRelease);

    const auto parseField = [](std::string_view field, std::uint64_t& value) {
        const std::from_chars_result parsed = std::from_chars(field.data(), field.data() + field.size(), value);
        return parsed.ec == std::errc{} && parsed.ptr == field.data() + field.size();
    };
    std::size_t nFields       = 0UZ;
    bool        fieldsAreOkay = true;
    for (const auto field : number | std::views::split('.')) {
        fieldsAreOkay = fieldsAreOkay && nFields < parts.core.size() && parseField(std::string_view{field.begin(), field.end()}, parts.core[nFields]);
        ++nFields;
    }
    if (!fieldsAreOkay || !preReleaseIsOkay || !buildIsOkay) {
        return refuse("malformed version '{}': expected [v]MAJOR[.MINOR[.PATCH]][-pre-release][+build] with numeric fields that fit 64 bits", text);
    }
    return parts;
}

bool isDigit(char c) { return c >= '0' && c <= '9'; }

// runs of digits compare numerically, runs of anything else in ASCII: RC3 < RC10, RC2 < dev
std::strong_ordering compareIdentifiers(std::string_view a, std::string_view b) {
    const bool numericA = std::ranges::all_of(a, isDigit);
    const bool numericB = std::ranges::all_of(b, isDigit);
    if (numericA != numericB) { // a numeric identifier ranks below an alphanumeric one
        return numericA ? std::strong_ordering::less : std::strong_ordering::greater;
    }
    while (!a.empty() && !b.empty()) {
        const bool digits = isDigit(a.front()) && isDigit(b.front());
        const auto runEnd = [digits](std::string_view text) { return std::ranges::find_if(text, [digits](char c) { return isDigit(c) != digits; }) - text.begin(); };
        const auto runA   = a.substr(0, static_cast<std::size_t>(runEnd(a)));
        const auto runB   = b.substr(0, static_cast<std::size_t>(runEnd(b)));
        a.remove_prefix(runA.size());
        b.remove_prefix(runB.size());
        std::strong_ordering order = std::strong_ordering::equal;
        if (digits) { // compared as numbers of any length: without leading zeros, the longer run is the larger
            const auto withoutLeadingZeros = [](std::string_view run) { return run.substr(std::min(run.find_first_not_of('0'), run.size())); };
            const auto numberA             = withoutLeadingZeros(runA);
            const auto numberB             = withoutLeadingZeros(runB);
            order                          = numberA.size() != numberB.size() ? numberA.size() <=> numberB.size() : numberA.compare(numberB) <=> 0;
        } else {
            order = runA.compare(runB) <=> 0;
        }
        if (order != 0) {
            return order;
        }
    }
    return a.size() <=> b.size();
}

} // namespace

std::expected<void, Error> checkVersion(std::string_view version) noexcept {
    return parseVersion(version).transform([](const VersionParts&) {});
}

std::strong_ordering compareVersions(std::string_view a, std::string_view b) noexcept {
    const VersionParts partsA = parseVersion(a).value_or(VersionParts{});
    const VersionParts partsB = parseVersion(b).value_or(VersionParts{});
    if (const auto order = partsA.core <=> partsB.core; order != 0) {
        return order;
    }
    if (partsA.preRelease.empty() || partsB.preRelease.empty()) {
        return partsA.preRelease.empty() <=> partsB.preRelease.empty(); // a release ranks above its pre-releases
    }
    const auto identifiersOf = [](std::string_view preRelease) { return preRelease | std::views::split('.') | std::views::transform([](const auto& token) { return std::string_view{token.begin(), token.end()}; }); };
    auto       identifiersA  = identifiersOf(partsA.preRelease);
    auto       identifiersB  = identifiersOf(partsB.preRelease);
    return std::lexicographical_compare_three_way(identifiersA.begin(), identifiersA.end(), identifiersB.begin(), identifiersB.end(), compareIdentifiers);
}

std::expected<bool, Error> satisfies(std::string_view version, std::string_view range) noexcept {
    constexpr std::array<std::string_view, 5> kOperators{">=", "<=", ">", "<", "="};
    const auto                                isBlank = [](char c) { return c == ' ' || c == '\t'; };
    const auto                                toToken = [](const auto& chunk) { return std::string_view{chunk.begin(), chunk.end()}; };
    const auto                                isToken = [&isBlank](std::string_view chunk) { return !isBlank(chunk.front()); };
    auto                                      tokens  = range | std::views::chunk_by([&isBlank](char a, char b) { return isBlank(a) == isBlank(b); }) | std::views::transform(toToken) | std::views::filter(isToken);

    const auto isVersionChar = [](char c) { return isDigit(c) || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '.' || c == '+' || c == '-'; };
    if (const std::expected<void, Error> checked = checkVersion(version); !checked) {
        return std::unexpected(checked.error());
    }
    bool holdsAll = true;
    bool anyToken = false;
    for (const std::string_view token : tokens) {
        anyToken                      = true;
        const auto             op     = std::ranges::find_if(kOperators, [token](std::string_view candidate) { return token.starts_with(candidate); });
        const std::string_view bound  = token.substr(op != kOperators.end() ? op->size() : 0UZ);
        const std::string_view digits = bound.starts_with('v') ? bound.substr(1) : bound;
        if (digits.empty() || !isDigit(digits.front()) || !std::ranges::all_of(bound, isVersionChar)) {
            return refuse("malformed version comparator '{}'", token);
        }
        const std::expected<VersionParts, Error> boundParts = parseVersion(bound);
        if (!boundParts) {
            return refuse("malformed version comparator '{}': {}", token, boundParts.error().message);
        }
        const std::strong_ordering order  = compareVersions(version, bound);
        const std::string_view     symbol = op != kOperators.end() ? *op : "=";
        bool                       holds  = false;
        if (symbol == ">=") {
            holds = order >= 0;
        } else if (symbol == "<=") {
            holds = order <= 0;
        } else if (symbol == ">") {
            holds = order > 0;
        } else if (symbol == "<") {
            holds = boundParts->preRelease.empty() ? parseVersion(version)->core < boundParts->core : order < 0; // `<5` must not admit 5.0.0-RC1
        } else {
            holds = order == 0;
        }
        holdsAll = holdsAll && holds;
    }
    if (!anyToken) {
        return refuse("empty version range");
    }
    return holdsAll;
}

std::string compatibleRange(std::string_view version) noexcept {
    version                       = version.substr(0, version.find('+'));
    version                       = version.starts_with('v') ? version.substr(1) : version;
    const std::uint64_t nextMajor = parseVersion(version).value_or(VersionParts{}).core[0] + 1U;
    return std::format(">={} <{}", version, nextMajor);
}

namespace {
constexpr auto kHostAbiFingerprint = kAbiFingerprint + gr::meta::fixed_string{GR4_ABI_HEADERS_FIELD};
}

std::string_view hostAbiFingerprint() noexcept { return kHostAbiFingerprint.view(); }

std::expected<void, Error> checkAbi(const Descriptor& module, std::string_view hostAbi) noexcept {
    const std::string_view name = module.moduleId != nullptr ? module.moduleId : "<unnamed>";
    if (module.magic != kDescriptorMagic) {
        return refuse("module '{}' has no GR4 module descriptor (magic {:#x})", name, module.magic);
    }
    if (module.layoutVersion != kDescriptorLayoutVersion) {
        return refuse("module '{}' has descriptor layout version {}, this host reads version {}", name, module.layoutVersion, kDescriptorLayoutVersion);
    }
    if (module.abiFingerprint == nullptr) {
        return refuse("module '{}' has no ABI fingerprint", name);
    }
    return checkAbiFingerprint(name, module.abiFingerprint, hostAbi);
}

std::expected<void, Error> checkAbiFingerprint(std::string_view name, std::string_view moduleAbi, std::string_view hostAbi) noexcept {
    if (moduleAbi == hostAbi) {
        return {};
    }
    constexpr std::string_view kHeadersField = ";headers=";
    if (const std::size_t headersAt = hostAbi.find(kHeadersField); headersAt != std::string_view::npos && !moduleAbi.contains(kHeadersField)) { // equal but for the host's header hash, compared without allocating (qa_Embedded)
        const std::string_view beforeHeaders = hostAbi.substr(0UZ, headersAt);
        const std::string_view afterHeaders  = hostAbi.substr(std::min(hostAbi.find(';', headersAt + 1UZ), hostAbi.size()));
        if (moduleAbi.size() == beforeHeaders.size() + afterHeaders.size() && moduleAbi.starts_with(beforeHeaders) && moduleAbi.ends_with(afterHeaders)) {
            return {};
        }
    }

    const std::vector<Field> moduleFields     = splitFields(moduleAbi);
    std::vector<Field>       hostFields       = splitFields(hostAbi);
    const bool               moduleHasHeaders = std::ranges::any_of(moduleFields, [](const Field& field) { return field.key == "headers"; });
    if (!moduleHasHeaders) { // makeDescriptor() and insert<T>() descriptors carry no header hash
        std::erase_if(hostFields, [](const Field& field) { return field.key == "headers"; });
    }
    const auto [moduleField, hostField] = std::ranges::mismatch(moduleFields, hostFields);
    const bool moduleEnded              = moduleField == moduleFields.end();
    const bool hostEnded                = hostField == hostFields.end();
    if (moduleEnded && hostEnded) {
        return {};
    }
    if (moduleEnded) {
        return refuse("module '{}' lacks field '{}' of this host ({}={})", name, hostField->key, hostField->key, hostField->value);
    }
    if (hostEnded) {
        return refuse("module '{}' has field '{}' that this host lacks ({}={})", name, moduleField->key, moduleField->key, moduleField->value);
    }
    if (moduleField->key != hostField->key) {
        return refuse("module '{}' has field '{}' where this host has '{}'", name, moduleField->key, hostField->key);
    }
    return refuse("module '{}' was built for {}={}, this host has {}={}", name, moduleField->key, moduleField->value, hostField->key, hostField->value);
}

namespace {
struct InheritedSettingsProbe : Block<InheritedSettingsProbe> {
    using Description = Doc<"stands for every block type: only the settings of its `gr::Block` base are read">;
    PortIn<float>  in;
    PortOut<float> out;
    GR_MAKE_REFLECTABLE(InheritedSettingsProbe, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};
} // namespace

std::expected<std::string, Error> graphYaml(const GraphFacts& graph) noexcept {
    const auto text = gr::compression::decompress(graph.gzipped, gr::compression::Format::gzip);
    if (!text.has_value()) {
        return std::unexpected(Error(std::format("graph '{}' does not decompress: {}", graph.name, gr::meta::enumName(text.error()).value_or("unknown"))));
    }
    return std::string(reinterpret_cast<const char*>(text->data()), text->size());
}

std::span<const settings::SettingFacts> inheritedSettingFacts() noexcept { return CtxSettings<InheritedSettingsProbe>::kSettingFacts<true>; }

} // namespace gr::module
