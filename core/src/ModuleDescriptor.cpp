#include <gnuradio-4.0/ModuleDescriptor.hpp>

#include <gnuradio-4.0/AbiHeadersHash.hpp>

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

VersionParts parseVersion(std::string_view version) {
    version                       = version.substr(0, version.find('+'));
    version                       = version.starts_with('v') ? version.substr(1) : version;
    const std::size_t      dash   = version.find('-');
    const std::string_view number = version.substr(0, dash);
    VersionParts           parts{.preRelease = dash == std::string_view::npos ? std::string_view{} : version.substr(dash + 1)};
    std::size_t            index = 0;
    for (const auto field : number | std::views::split('.') | std::views::take(parts.core.size())) {
        const std::string_view text{field.begin(), field.end()};
        std::from_chars(text.data(), text.data() + text.size(), parts.core[index++]);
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

std::strong_ordering compareVersions(std::string_view a, std::string_view b) noexcept {
    const VersionParts partsA = parseVersion(a);
    const VersionParts partsB = parseVersion(b);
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

} // namespace gr::module
