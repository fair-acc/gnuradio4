#ifndef GNURADIO_DEVICE_CONTEXT_REGISTRY_HPP
#define GNURADIO_DEVICE_CONTEXT_REGISTRY_HPP

#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <gnuradio-4.0/ComputeDomain.hpp>
#include <gnuradio-4.0/Export.hpp>
#include <gnuradio-4.0/device/DeviceContext.hpp>

namespace gr::device {

/**
 * Singleton registry mapping `compute_domain` strings to device contexts.
 *
 * Contexts are keyed by canonical name, so every spelling of one device names one context. A domain that no
 * rung of the ladder serves yields nullptr — the caller decides whether that is a skip or an error.
 * Registration may run at any time, also while other threads resolve: contexts and aliases live in append-only
 * tables (`ComputeDomain.hpp`), so lookups take no lock and a context once handed out is never freed.
 */
class DeviceContextRegistry {
public:
    static constexpr std::size_t kMaxContexts = 32UZ;
    static constexpr std::size_t kMaxAliases  = 16UZ; // registrations, a spelling registered again included

private:
    AppendOnlyTable<std::unique_ptr<DeviceContext>, kMaxContexts> _contexts;
    AppendOnlyTable<std::string, kMaxAliases>                     _aliases; // canonical spelling -> the indexed name that owns the context

    /// the entry serving `canonical`, following an alias when one is registered, or nullptr when none does
    [[nodiscard]] const auto* entry(std::string_view canonical) const {
        const auto* alias = _aliases.find(canonical);
        return _contexts.find(alias != nullptr ? std::string_view(alias->value) : canonical);
    }

    [[nodiscard]] std::optional<std::string> ownerOf(std::string_view canonical) const {
        const auto* owner = entry(canonical);
        return owner != nullptr ? std::optional<std::string>(owner->name) : std::nullopt;
    }

    [[nodiscard]] DeviceContext* served(std::string_view canonical) const {
        const auto* owner = entry(canonical);
        return owner != nullptr ? owner->value.get() : nullptr;
    }

    /// `host:native` — the CPU backing, served in every build whatever backends were compiled in. It is spelled with
    /// a backend for symmetry with `host:sycl`/`gpu:sycl`, and it is deliberately NOT the default: plain `host` stays
    /// unserved, so `tryResolve("host")` still reports absence and a device domain that downgrades to `host` still
    /// refuses rather than silently running on a CPU context. A block reaches this only by asking for it by name.
    /// It is also off the downgrade ladder (`resolveComputeDomain` walks declared → un-indexed → the host rung of
    /// the declared backend, e.g. `gpu:cuda` falls to `host:cuda`, not `host:sycl` -- then finally to plain `host`).
    DeviceContextRegistry() { _contexts.append(canonicalDomainName(ComputeDomain::parse("host:native")), std::make_unique<DeviceContextCpu>()); }

public:
    GNURADIO_EXPORT static DeviceContextRegistry& instance() {
        // never destroyed, as the queues it holds: a `DeviceContextSycl` owns a `sycl::queue` by value, and
        // destroying one at exit races the CUDA driver's own deinitialisation (`~cuda_queue`, CUDA error 4).
        static auto& r = *new DeviceContextRegistry();
        return r;
    }

    /// false when the name is already served or the table is full; two registrations of one name racing each other
    /// may both succeed, and lookups then serve the newer
    bool registerContext(std::string_view name, std::unique_ptr<DeviceContext> ctx) {
        const std::string canonical = canonicalDomainName(ComputeDomain::parse(name));
        return _contexts.find(canonical) == nullptr && _contexts.append(canonical, std::move(ctx));
    }

    /// false when the table is full; a spelling registered again follows its newest owner
    bool registerAlias(std::string_view spelling, std::string_view owner) { return _aliases.append(canonicalDomainName(ComputeDomain::parse(spelling)), canonicalDomainName(ComputeDomain::parse(owner))); }

    [[nodiscard]] DomainResolution resolve(std::string_view computeDomain) const {
        return resolveComputeDomain(computeDomain, [this](std::string_view rung) { return ownerOf(rung); });
    }

    /// nullptr when no rung of the ladder is served — never a silent CPU fallback
    [[nodiscard]] DeviceContext* tryResolve(std::string_view computeDomain) const { return served(resolve(computeDomain).resolved); }

    /// this domain, rather than whatever its ladder falls to: `tryResolve` answers for the whole ladder, so asking
    /// it whether 'gpu:sycl' is served says yes on a machine that serves only the SYCL CPU device
    [[nodiscard]] bool isServedExactly(std::string_view computeDomain) const {
        const DomainResolution resolution = resolve(computeDomain);
        return !resolution.downgraded && served(resolution.resolved) != nullptr;
    }
};

/// What a declared compute domain resolves to, and what the caller owes the user if it is not what was asked for.
struct DomainOutcome {
    DeviceContext* context = nullptr; // nullptr means run on the host, whether by choice or by refusal
    bool           refused = false;   // a domain spelled with '!' that could not be served: the caller must stop
    std::string    declared;          // canonical spelling of the request, for the message
    std::string    reason;            // empty when the request was met exactly
};

/**
 * Resolve a declared compute domain, applying the '!'-required and downgrade policy.
 *
 * One decision for every driver of blocks. A scheduler and a sub-graph both place blocks, and when each resolved
 * for itself the two disagreed: a member declaring a required domain could be answered by a different device and
 * run there silently, because only one of them checked. What the caller still owns is how to say so -- a scheduler
 * raises an error message, a group puts its members into ERROR -- which is why this reports rather than logs.
 */
[[nodiscard]] inline DomainOutcome resolveDeclaredDomain(std::string_view declaredDomain) {
    const ComputeDomain parsed = ComputeDomain::parse(declaredDomain);
    if (!parsed.isDevice()) {
        return {};
    }
    const DomainResolution resolution = DeviceContextRegistry::instance().resolve(declaredDomain);
    DeviceContext* const   served     = DeviceContextRegistry::instance().tryResolve(resolution.resolved);
    if (served != nullptr && !resolution.downgraded) {
        return {.context = served, .refused = false, .declared = resolution.declared, .reason = {}};
    }
    return {.context = nullptr,
        .refused     = parsed.required,
        .declared    = resolution.declared, //
        .reason      = resolution.downgraded ? std::format("is not available, and '{}' answered instead", resolution.resolved) : "is not available"};
}

} // namespace gr::device

#endif // GNURADIO_DEVICE_CONTEXT_REGISTRY_HPP
