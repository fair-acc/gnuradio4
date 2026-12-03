#include <boost/ut.hpp>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <memory>
#include <numeric>
#include <string_view>
#include <thread>
#include <vector>

#include "device_test_helpers.hpp"
#include <gnuradio-4.0/Complex.hpp>
#include <gnuradio-4.0/device/DeviceContext.hpp>
#include <gnuradio-4.0/device/DeviceContextRegistry.hpp>
#include <gnuradio-4.0/device/SyclRuntime.hpp>

using namespace boost::ut;
using namespace std::string_view_literals;

#if GR_DEVICE_HAS_SYCL
#include <gnuradio-4.0/device/DeviceContextSycl.hpp>

const suite<"device::syclContextFor"> syclContextOwnership = [] {
    using namespace boost::ut;

    "one queue always resolves to one context"_test = [] {
        gr::device::SyclQueue queue{sycl::cpu_selector_v};
        gr::device::SyclQueue sameQueue = queue; // a SYCL queue is a handle; a copy denotes the same queue

        expect(std::addressof(gr::device::syclContextFor(queue)) == std::addressof(gr::device::syclContextFor(sameQueue))) //
            << "a block asking twice, or two blocks sharing a queue, must get the same scratch";
    };

    "a different queue gets its own context"_test = [] {
        gr::device::SyclQueue first{sycl::cpu_selector_v};
        gr::device::SyclQueue second{sycl::cpu_selector_v};

        expect(std::addressof(gr::device::syclContextFor(first)) != std::addressof(gr::device::syclContextFor(second))) //
            << "otherwise the second queue would silently run on the first one's context";
    };

    "the context outlives the caller's queue"_test = [] {
        gr::device::DeviceContextSycl* ctx = nullptr;
        {
            gr::device::SyclQueue local{sycl::cpu_selector_v};
            ctx = std::addressof(gr::device::syclContextFor(local));
        } // the caller's queue dies here; a block freeing scratch in its destructor still needs the context
        expect(ctx != nullptr);
        auto buffer = ctx->allocateShared<float>(4UZ);
        expect(static_cast<bool>(buffer)) << "the context must still be usable after the queue that made it went away";
        ctx->deallocate(buffer);
    };
};

const suite<"device::DeviceContextRegistry"> registryResolution = [] {
    using namespace boost::ut;
    using namespace std::string_literals;

    "every spelling of one device names one context"_test = [] {
        if (!gr::device::registerSyclRuntime()) {
            return;
        }
        std::ignore                                 = gr::test::requireHostSycl();
        gr::device::DeviceContextRegistry& registry = gr::device::DeviceContextRegistry::instance();

        if (!gr::device::DeviceContextRegistry::instance().isServedExactly("gpu:sycl")) {
            return; // this machine serves no GPU
        }
        gr::device::DeviceContext* viaCanonical = registry.tryResolve("gpu:sycl");

        expect(registry.tryResolve("gpu") == viaCanonical) << "'gpu' must name the device that serves it";

        const gr::DomainResolution canonical = registry.resolve("gpu:sycl");
        expect(!canonical.downgraded) << "'gpu:sycl' is served, so nothing was downgraded";
        expect(registry.tryResolve(canonical.resolved) == viaCanonical) << "resolution must name the context it just found";

        expect(eq(registry.resolve("gpu").resolved, canonical.resolved)) << "both spellings must resolve to one name, or edge placement splits them";
        expect(eq(registry.resolve("gpu:sycl:0").resolved, canonical.resolved)) << "an explicit index for the same device must not read as a second domain";
    };

#if GR_DEVICE_HAS_SYCL
    "every served SYCL context's device allocates shared USM"_test = [] {
        if (!gr::device::registerSyclRuntime()) {
            return;
        }
        gr::device::DeviceContextRegistry& registry = gr::device::DeviceContextRegistry::instance();
        for (const std::string_view domain : {"host:sycl", "gpu:sycl"}) {
            gr::device::DeviceContext* const served  = registry.tryResolve(domain);
            auto* const                      context = served != nullptr ? served->as<gr::device::DeviceContextSycl>() : nullptr;
            if (context == nullptr) {
                continue; // this machine serves no such device
            }
            expect(context->queue->get_device().has(sycl::aspect::usm_shared_allocations)) << std::format("{}: the edge allocator hands kernels shared USM", domain);
        }
    };
#endif

    "'host:native' is served in every build, and plain 'host' still is not"_test = [] {
        gr::device::DeviceContextRegistry& registry = gr::device::DeviceContextRegistry::instance();

        expect(registry.tryResolve("host:native") != nullptr) << "the CPU backing is served whatever backends were compiled in";
        expect(registry.tryResolve("host") == nullptr) << "plain host must stay unserved, or a downgraded device domain would silently dispatch to a CPU context";

        // and it is off the downgrade ladder: an unserved device domain walks declared -> un-indexed -> host:sycl,
        // and ends at plain 'host' when none of those is served. It must never land here.
        const gr::DomainResolution resolution = registry.resolve("fpga:nothing-serves-this");
        expect(resolution.resolved != "host:native"s) << std::format("the ladder must not reach the CPU backing, got '{}'", resolution.resolved);
    };

    "the plain host domain is never promoted onto a device"_test = [] {
        if (!gr::device::registerSyclRuntime()) {
            return;
        }
        gr::device::DeviceContextRegistry& registry = gr::device::DeviceContextRegistry::instance();

        const gr::DomainResolution resolution = registry.resolve("host");
        expect(eq(resolution.resolved, "host"s));
        expect(!resolution.downgraded);
        expect(registry.tryResolve("host") == nullptr) << "a host graph must not acquire a device context";
    };

    "an index nobody serves stays on the same device rather than dropping to the host"_test = [] {
        if (!gr::device::registerSyclRuntime()) {
            return;
        }
        gr::device::DeviceContextRegistry& registry = gr::device::DeviceContextRegistry::instance();
        if (!gr::device::DeviceContextRegistry::instance().isServedExactly("gpu:sycl")) {
            return; // no GPU on this machine
        }

        const gr::DomainResolution resolution = registry.resolve("gpu:sycl:31");
        expect(resolution.downgraded) << "an index that is not served is a downgrade, and must be announced";
        expect(eq(resolution.declared, "gpu:sycl:31"s)) << "the warning has to name what was asked for";
        expect(registry.tryResolve(resolution.resolved) == registry.tryResolve("gpu:sycl")) //
            << "it must land on the GPU: the host:sycl rung would hand a device-only ring to a CPU kernel";
    };
};
#endif

const suite<"device::DeviceContextRegistry lookups"> registryLookups = [] {
    "threads resolving after registration all get the context registered for their domain"_test = [] {
        constexpr std::size_t              kResolvers = 8UZ;
        constexpr std::size_t              kLookups   = 10'000UZ;
        gr::device::DeviceContextRegistry& registry   = gr::device::DeviceContextRegistry::instance();
        gr::device::DeviceContext* const   native     = registry.tryResolve("host:native");
        std::atomic<std::size_t>           wrong{0UZ};
        std::vector<std::thread>           resolvers;
        for (std::size_t i = 0UZ; i < kResolvers; ++i) {
            resolvers.emplace_back([&registry, native, &wrong] {
                for (std::size_t k = 0UZ; k < kLookups; ++k) {
                    const bool asRegistered = registry.tryResolve("host:native") == native && registry.tryResolve("host") == nullptr;
                    wrong.fetch_add(asRegistered ? 0UZ : 1UZ, std::memory_order_relaxed);
                }
            });
        }
        std::ranges::for_each(resolvers, &std::thread::join);
        expect(native != nullptr) << "the registry serves 'host:native' from its construction";
        expect(eq(wrong.load(), 0UZ)) << "a concurrent lookup returned another context than the one registered";
    };

    "a context registered while other threads resolve is served to them from then on, and only once"_test = [] {
        constexpr std::size_t              kResolvers = 4UZ;
        constexpr std::string_view         kDomain    = "gpu:late-registration:0";
        gr::device::DeviceContextRegistry& registry   = gr::device::DeviceContextRegistry::instance();
        auto                               owned      = std::make_unique<gr::device::DeviceContextCpu>();
        gr::device::DeviceContext* const   context    = owned.get();
        std::atomic<bool>                  registered{false};
        std::atomic<std::size_t>           wrong{0UZ};
        std::vector<std::thread>           resolvers;
        for (std::size_t i = 0UZ; i < kResolvers; ++i) {
            resolvers.emplace_back([&registry, context, kDomain, &registered, &wrong] {
                bool done = false;
                while (!done) {
                    done                                  = registered.load(std::memory_order_acquire); // one more lookup after the registration returned
                    gr::device::DeviceContext* const seen = registry.tryResolve(kDomain);
                    wrong.fetch_add(seen == context || (seen == nullptr && !done) ? 0UZ : 1UZ, std::memory_order_relaxed);
                }
            });
        }
        expect(registry.registerContext(kDomain, std::move(owned)));
        registered.store(true, std::memory_order_release);
        std::ranges::for_each(resolvers, &std::thread::join);

        expect(eq(wrong.load(), 0UZ)) << "a lookup returned another context, or none after the registration returned";
        expect(!registry.registerContext(kDomain, std::make_unique<gr::device::DeviceContextCpu>())) << "a served name is not registered again";
        expect(registry.tryResolve(kDomain) == context);
        expect(registry.registerAlias("gpu:late-registration", kDomain));
        expect(registry.tryResolve("gpu:late-registration") == context) << "the alias follows its owner";
    };
};

const suite<"device::DeviceContext"> tests = [] {
    "an over-aligned request comes back over-aligned, on every residency the context serves"_test = [] {
        gr::device::DeviceContextCpu cpuCtx;
#if GR_DEVICE_HAS_SYCL
        gr::device::SyclQueue      queue{sycl::cpu_selector_v};
        gr::device::DeviceContext* contexts[] = {&cpuCtx, &gr::device::syclContextFor(queue)};
#else
        gr::device::DeviceContext* contexts[] = {&cpuCtx};
#endif
        for (gr::device::DeviceContext* ctxPtr : contexts) {
            auto& ctx = *ctxPtr;
            for (const std::size_t align : {std::size_t{16}, std::size_t{64}, std::size_t{128}}) {
                for (const gr::device::Residency residency : {gr::device::Residency::host, gr::device::Residency::shared, gr::device::Residency::devicePtr}) {
                    // a contract assertion, not a regression detector: measured 2026-09-02, AdaptiveCpp's host
                    // backend returns the same pointer for aligned_alloc_* as for malloc_* (0/8 satisfied a
                    // 128-byte request in isolation), but whether a given allocation is under-aligned depends on
                    // allocator state, so this cannot be made to fail reliably on one machine
                    for (int attempt = 0; attempt < 8; ++attempt) {
                        gr::device::DeviceBuffer buf = ctx.allocate(256UZ, align, residency);
                        if (!buf) {
                            break; // a context need not serve every residency
                        }
                        expect(eq(buf.token % align, std::uintptr_t{0})) << std::format("residency {} at align {} came back under-aligned", static_cast<int>(residency), align);
                        expect(ge(buf.align, align)) << "the buffer must record at least the alignment it was asked for";
                        ctx.deallocate(buf);
                    }
                }
            }
        }
    };

    "allocate and deallocate host memory"_test = [] {
        gr::device::DeviceContextCpu ctx;
        auto                         buf = ctx.allocateHost<float>(4096);
        expect(static_cast<bool>(buf));
        ctx.deallocate(buf);
    };

    "CPU backend refuses devicePtr residency rather than lying about it"_test = [] {
        gr::device::DeviceContextCpu ctx;
        const auto                   buf = ctx.allocate(4096 * sizeof(float), alignof(float), gr::device::Residency::devicePtr);
        expect(!static_cast<bool>(buf)) << "CPU has no true device memory; invalid, never a lying token";
    };

    "allocate and deallocate shared memory"_test = [] {
        gr::device::DeviceContextCpu ctx;
        auto                         buf = ctx.allocateShared<float>(4096);
        expect(static_cast<bool>(buf));
        float* ptr = buf.devicePointer<float>();
        for (std::size_t i = 0; i < 4096; ++i) {
            ptr[i] = static_cast<float>(i);
        }
        expect(eq(ptr[0], 0.f));
        expect(eq(ptr[4095], 4095.f));
        ctx.deallocate(buf);
    };

    "copy host to device and back"_test = [] {
        gr::device::DeviceContextCpu ctx;
        constexpr std::size_t        N = 1024;

        std::vector<float> host(N);
        std::iota(host.begin(), host.end(), 1.f);

        auto device = ctx.allocateShared<float>(N);
        ctx.copyHostToDevice(host.data(), device, N);

        std::vector<float> result(N, 0.f);
        ctx.copyDeviceToHost(device, result.data(), N);

        for (std::size_t i = 0; i < N; ++i) {
            expect(eq(result[i], host[i]));
        }
        ctx.deallocate(device);
    };

    "parallelFor multiplies array via helper TU"_test = [] {
        constexpr std::size_t N = 512;
        std::vector<float>    input(N);
        std::iota(input.begin(), input.end(), 0.f);
        std::vector<float> output(N, 0.f);

        gr::test::deviceParallelMultiply(input.data(), output.data(), N, 2.f);

        for (std::size_t i = 0; i < N; ++i) {
            expect(eq(output[i], static_cast<float>(i) * 2.f));
        }
    };

    "parallelFor with gr::complex via helper TU"_test = [] {
        constexpr std::size_t           N = 256;
        std::vector<gr::complex<float>> input(N);
        for (std::size_t i = 0; i < N; ++i) {
            input[i] = {static_cast<float>(i), static_cast<float>(i * 2)};
        }

        std::vector<gr::complex<float>> output(N);
        gr::test::deviceParallelComplexRotate(input.data(), output.data(), N, {2.f, 0.f});

        for (std::size_t i = 0; i < N; ++i) {
            expect(eq(output[i].re, static_cast<float>(i) * 2.f));
            expect(eq(output[i].im, static_cast<float>(i * 2) * 2.f));
        }
    };

    "CPU fallback produces correct results"_test = [] {
        gr::device::DeviceContextCpu ctx;
        expect(ctx.backend() == gr::device::DeviceBackend::CPU_Fallback);

        constexpr std::size_t N    = 100;
        auto                  buf  = ctx.allocateShared<int>(N);
        int*                  data = buf.devicePointer<int>();
        for (std::size_t i = 0; i < N; ++i) {
            data[i] = static_cast<int>(i * i);
        }

        for (std::size_t i = 0; i < N; ++i) {
            expect(eq(data[i], static_cast<int>(i * i)));
        }
        ctx.deallocate(buf);
    };

    "backend reports CPU_Fallback"_test = [] {
        gr::device::DeviceContextCpu ctx;
        expect(ctx.backend() == gr::device::DeviceBackend::CPU_Fallback);
        expect(ctx.name() == "CPU fallback");
        expect(ctx.shortName() == "CPU");
    };
};

const suite<"device::AsyncErrorState"> asyncErrorLatch = [] {
    using gr::device::AsyncErrorState;

    "the first recorded fault wins and the latch stays poisoned"_test = [] {
        AsyncErrorState latch;
        expect(!latch.isPoisoned());
        expect(latch.messageCopy().empty());
        latch.record("first");
        latch.record("second");
        expect(latch.isPoisoned());
        expect(eq(latch.messageCopy(), std::string("first")));
    };

    "every recorder sees the latch poisoned once its record returns, whichever thread wins"_test = [] {
        constexpr std::size_t    kRecorders = 8UZ;
        AsyncErrorState          latch;
        std::atomic<std::size_t> notPoisonedAfterRecord{0UZ};
        std::vector<std::thread> recorders;
        for (std::size_t i = 0UZ; i < kRecorders; ++i) {
            recorders.emplace_back([&latch, &notPoisonedAfterRecord, i] {
                latch.record(std::format("fault {}", i));
                notPoisonedAfterRecord.fetch_add(latch.isPoisoned() ? 0UZ : 1UZ);
            });
        }
        std::ranges::for_each(recorders, &std::thread::join);
        expect(eq(notPoisonedAfterRecord.load(), 0UZ));
        expect(latch.messageCopy().starts_with("fault ")) << "one recorder's message, intact";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
