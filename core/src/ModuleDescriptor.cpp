#include <gnuradio-4.0/ModuleDescriptor.hpp>

#include <gnuradio-4.0/AbiHeadersHash.hpp>

#include <algorithm>
#include <charconv>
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

} // namespace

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

    const std::vector<Field> moduleFields     = splitFields(module.abiFingerprint);
    std::vector<Field>       hostFields       = splitFields(hostAbi);
    const bool               moduleHasHeaders = std::ranges::any_of(moduleFields, [](const Field& field) { return field.key == "headers"; });
    if (!moduleHasHeaders) {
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
