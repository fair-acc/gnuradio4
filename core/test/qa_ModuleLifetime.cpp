#include "PluginLoadingFixture.hpp"

#include <atomic>
#include <format>

#include <dlfcn.h>

#include <boost/ut.hpp>

#if defined(__SANITIZE_ADDRESS__)
inline constexpr bool kAddressSanitizer = true; // interposes dlclose itself
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
inline constexpr bool kAddressSanitizer = true;
#else
inline constexpr bool kAddressSanitizer = false;
#endif
#else
inline constexpr bool kAddressSanitizer = false;
#endif

namespace {

std::atomic<int> gCloseCalls{0};

int (*realDlclose())(void*) {
    using Close              = int (*)(void*);
    static const Close close = reinterpret_cast<Close>(dlsym(RTLD_NEXT, "dlclose"));
    return close;
}

} // namespace

// the ground truth of how often gnuradio-core closed a library: the test executable's dlclose shadows libc's for the statically linked core
extern "C" [[gnu::visibility("default")]] int dlclose(void* handle) {
    gCloseCalls.fetch_add(1, std::memory_order_relaxed);
    return realDlclose()(handle);
}

namespace {

constexpr std::string_view kProbe = "lifetime::Probe";

[[nodiscard]] bool isMapped(std::string_view path) {
    void* const handle = dlopen(std::string(path).c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
        return false;
    }
    realDlclose()(handle);
    return true;
}

[[nodiscard]] int closesSince(int before) { return gCloseCalls.load(std::memory_order_relaxed) - before; }

void expectStillMapped(std::string_view path, int before) {
    using namespace boost::ut;
    if constexpr (!kAddressSanitizer) {
        expect(eq(closesSince(before), 0)) << "dlclose calls for " << path;
    }
    expect(isMapped(path)) << path << " is not mapped";
}

[[nodiscard]] const gr::module::Descriptor* attach(gr::BlockRegistry& registry, std::string_view path) {
    using namespace boost::ut;
    const auto attached = gr::module::attachFile(registry, path);
    expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
    expect(fatal(*attached != nullptr));
    return attached->get(); // the registry slot keeps the module
}

[[nodiscard]] std::shared_ptr<gr::BlockModel> createProbe(const gr::BlockRegistry& registry) {
    using namespace boost::ut;
    auto created = registry.create(kProbe, {});
    expect(fatal(created.has_value())) << [&] { return created ? std::string() : created.error().message; };
    return *created;
}

[[nodiscard]] std::string versionOf(gr::BlockModel& block) { // settings are active once the block is initialised
    if (block.state() == gr::lifecycle::State::IDLE) {
        block.init(std::make_shared<gr::Sequence>(), gr::thread_pool::kDefaultIoPoolId);
    }
    const std::optional<gr::Value> version = block.settings().get("module_version");
    return version ? version->value_or(std::string("<not a string>")) : std::string("<missing>");
}

const std::string kV1 = LIFETIME_PLUGIN_V1_PATH;
const std::string kV2 = LIFETIME_PLUGIN_V2_PATH;

} // namespace

const boost::ut::suite<"module lifetime"> tests = [] {
    using namespace boost::ut;

    "a block outlives the detach of its module and still works"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry registry;
        const auto*       descriptor = attach(registry, kV1);
        auto              block      = createProbe(registry);

        expect(registry.detach(*descriptor).has_value());
        expect(!registry.contains(kProbe));
        expect(isMapped(kV1)) << "a plugin file stays mapped";
        expect(eq(closesSince(before), 0));
        expect(eq(versionOf(*block), std::string("1.0.0")));

        block.reset();
        expectStillMapped(kV1, before);
    };

    "one file attached to two registries is opened once and stays mapped after both detaches and all their blocks"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry first;
        gr::BlockRegistry second;
        const auto*       descriptorFirst  = attach(first, kV1);
        const auto*       descriptorSecond = attach(second, kV1);
        expect(descriptorFirst == descriptorSecond) << "one open file";
        auto blockFirst  = createProbe(first);
        auto blockSecond = createProbe(second);

        expect(first.detach(*descriptorFirst).has_value());
        expect(second.detach(*descriptorSecond).has_value());
        blockFirst.reset();
        expect(eq(closesSince(before), 0));
        expect(isMapped(kV1));

        blockSecond.reset();
        expectStillMapped(kV1, before);
    };

    "a newer version attached while an older block lives creates its blocks from the newer one"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry registry;
        const auto*       older    = attach(registry, kV1);
        auto              oldBlock = createProbe(registry);
        const auto*       newer    = attach(registry, kV2);
        auto              newBlock = createProbe(registry);

        expect(eq(versionOf(*newBlock), std::string("2.0.0")));
        expect(eq(versionOf(*oldBlock), std::string("1.0.0"))) << "the old block keeps its code";
        expect(registry.detach(*older).has_value());
        expect(eq(closesSince(before), 0));

        oldBlock.reset();
        expectStillMapped(kV1, before);
        expect(isMapped(kV2)) << "the newer version is attached";
        expect(eq(versionOf(*newBlock), std::string("2.0.0")));

        expect(registry.detach(*newer).has_value());
        newBlock.reset();
        expectStillMapped(kV2, before);
    };

    "a module attached again after its detach is served from the same mapped file"_test = [] {
        const int                     before          = gCloseCalls.load();
        const gr::module::Descriptor* firstDescriptor = nullptr;
        gr::BlockRegistry             registry;
        for (int round = 1; round <= 2; ++round) {
            const auto* descriptor = attach(registry, kV1);
            if (round == 1) {
                firstDescriptor = descriptor;
            }
            expect(descriptor == firstDescriptor) << "the open file is reused";
            auto block = createProbe(registry);
            expect(eq(versionOf(*block), std::string("1.0.0"))) << "round " << round;
            expect(registry.detach(*descriptor).has_value());
            expect(!registry.contains(kProbe));
            block.reset();
            expectStillMapped(kV1, before);
        }
    };

    "a plain block library is never closed"_test = [] {
        const int before = gCloseCalls.load();
        {
            gr::BlockRegistry registry;
            const auto        attached = gr::module::attachFile(registry, PLAIN_BLOCKLIB_PATH);
            expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
            expect(*attached == nullptr) << "a plain block library has no module";
            expect(fatal(gr::module::attachFile(registry, PLAIN_BLOCKLIB_PATH).has_value())) << "the second attach reuses it";
        }
        expect(gr::globalBlockRegistry().contains("gr::basic::SignalGenerator<float32>")) << "the library attached itself";
        expect(isMapped(PLAIN_BLOCKLIB_PATH));
        expect(eq(closesSince(before), 0));
    };

    "an Error created in a module names its file after the module's detach and the release of its last block"_test = [] {
        const int         before = gCloseCalls.load();
        gr::BlockRegistry registry;
        const auto*       descriptor = attach(registry, kV1);
        auto              block      = createProbe(registry);
        block->init(std::make_shared<gr::Sequence>(), gr::thread_pool::kDefaultIoPoolId);
        const std::expected<void, gr::Error> started = block->changeStateTo(gr::lifecycle::State::RUNNING);
        expect(fatal(!started.has_value())) << "the probe's start() fails";
        const gr::Error error = started.error();

        expect(error.location().contains("lifetime_plugin.cpp")) << error.location();
        expect(std::format("{}", error).contains("lifetime_plugin.cpp"));

        expect(registry.detach(*descriptor).has_value());
        block.reset();
        expectStillMapped(kV1, before);
        expect(error.location().contains("lifetime_plugin.cpp")) << error.location();
        expect(error.message.contains("started a lifetime probe")) << "the message is the Error's own string";
    };
};

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
