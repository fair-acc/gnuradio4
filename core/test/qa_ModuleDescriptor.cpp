#include <boost/ut.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <compare>
#include <filesystem>
#include <format>
#include <fstream>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gnuradio-4.0/AbiHeadersHash.hpp>
#include <gnuradio-4.0/AbiHeadersHashFixture.hpp>
#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>

using namespace gr::module;

namespace {

Descriptor descriptorWith(const char* fingerprint, const char* moduleId = "gr-math") { return Descriptor{kDescriptorMagic, kDescriptorLayoutVersion, fingerprint, moduleId, "1.0", "LGPL-3.0-or-later", "test", nullptr}; }

std::string fieldValue(std::string_view fingerprint, std::string_view key) {
    const std::string needle = std::string{key} + "=";
    const std::size_t begin  = fingerprint.find(needle);
    if (begin == std::string_view::npos) {
        return {};
    }
    const std::size_t valueBegin = begin + needle.size();
    return std::string{fingerprint.substr(valueBegin, fingerprint.find(';', valueBegin) - valueBegin)};
}

constexpr std::string_view kHostAbi = "gr4=1.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-x86_64;embedded=0;glibcxx-debug=0;descriptor=1;modules=256;layout=A:8/8,B:16/8";

} // namespace

namespace module_table {

template<typename T>
struct Scaled : gr::Block<Scaled<T>> {
    using Description = gr::Doc<"templated block with one type parameter">;

    gr::PortIn<T>  in;
    gr::PortOut<T> out;

    GR_MAKE_REFLECTABLE(Scaled, in, out);

    [[nodiscard]] constexpr T processOne(T x) const noexcept { return x; }
};

struct Plain : gr::Block<Plain> {
    using Description = gr::Doc<"non-templated block">;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(Plain, in, out);

    [[nodiscard]] constexpr float processOne(float x) const noexcept { return x; }
};

} // namespace module_table

static_assert(instanceName<module_table::Scaled<float>>() == gr::meta::type_name<module_table::Scaled<float>>());
static_assert(instanceName<module_table::Plain>() == gr::meta::type_name<module_table::Plain>());
static_assert(SubGraphLike<gr::Graph> && !SubGraphLike<module_table::Plain> && !SchedulerLike<gr::Graph>);

const boost::ut::suite<"module ABI fingerprint"> abiTests = [] {
    using namespace boost::ut;

    "a descriptor with this build's fingerprint is accepted"_test = [] {
        const Descriptor module = descriptorWith(hostAbiFingerprint().data());
        expect(checkAbi(module).has_value());
        expect(checkAbi(descriptorWith(kAbiFingerprint.c_str())).has_value());
    };

    "a fingerprint differing in one field is refused naming the field and both values"_test = [] {
        struct Case {
            std::string_view fingerprint;
            std::string_view expectedMessage;
        };
        const std::vector<Case> cases = {
            {"gr4=2.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-x86_64;embedded=0;glibcxx-debug=0;descriptor=1;modules=256;layout=A:8/8,B:16/8", "gr4=2.0, this host has gr4=1.0"},
            {"gr4=1.0;compiler=clang-21;stdlib=libstdc++-15;target=linux-x86_64;embedded=0;glibcxx-debug=0;descriptor=1;modules=256;layout=A:8/8,B:16/8", "built for compiler=clang-21, this host has compiler=gcc-15"},
            {"gr4=1.0;compiler=gcc-15;stdlib=libc++-21-abi1;target=linux-x86_64;embedded=0;glibcxx-debug=0;descriptor=1;modules=256;layout=A:8/8,B:16/8", "stdlib=libc++-21-abi1, this host has stdlib=libstdc++-15"},
            {"gr4=1.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-aarch64;embedded=0;glibcxx-debug=0;descriptor=1;modules=256;layout=A:8/8,B:16/8", "target=linux-aarch64, this host has target=linux-x86_64"},
            {"gr4=1.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-x86_64;embedded=1;glibcxx-debug=0;descriptor=1;modules=256;layout=A:8/8,B:16/8", "embedded=1, this host has embedded=0"},
            {"gr4=1.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-x86_64;embedded=0;glibcxx-debug=1;descriptor=1;modules=256;layout=A:8/8,B:16/8", "glibcxx-debug=1, this host has glibcxx-debug=0"},
            {"gr4=1.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-x86_64;embedded=0;glibcxx-debug=0;descriptor=2;modules=256;layout=A:8/8,B:16/8", "descriptor=2, this host has descriptor=1"},
            {"gr4=1.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-x86_64;embedded=0;glibcxx-debug=0;descriptor=1;modules=256;layout=A:8/8,B:24/8", "layout=A:8/8,B:24/8, this host has layout=A:8/8,B:16/8"},
            {"gr4=1.0;compiler=gcc-15;stdlib=libstdc++-15;target=linux-x86_64;embedded=0;glibcxx-debug=0;descriptor=1;modules=16;layout=A:8/8,B:16/8", "modules=16, this host has modules=256"},
        };
        for (const Case& testCase : cases) {
            const std::string fingerprint{testCase.fingerprint};
            const auto        result = checkAbi(descriptorWith(fingerprint.c_str()), kHostAbi);
            expect(!result.has_value()) << fingerprint;
            if (!result.has_value()) {
                expect(result.error().message.find("module 'gr-math'") != std::string::npos) << result.error().message;
                expect(result.error().message.find(testCase.expectedMessage) != std::string::npos) << result.error().message;
            }
        }
    };

    "the first differing field is reported when several differ"_test = [] {
        const auto result = checkAbi(descriptorWith("gr4=1.0;compiler=clang-21;stdlib=libc++-21-abi1"), kHostAbi);
        expect(!result.has_value());
        expect(result.error().message.find("compiler=clang-21, this host has compiler=gcc-15") != std::string::npos) << result.error().message;
    };

    "a field missing on one side is named"_test = [] {
        const auto shorter = checkAbi(descriptorWith("gr4=1.0;compiler=gcc-15"), kHostAbi);
        expect(!shorter.has_value());
        expect(shorter.error().message.find("lacks field 'stdlib'") != std::string::npos) << shorter.error().message;

        const auto longer = checkAbi(descriptorWith("gr4=1.0;compiler=gcc-15;extra=1"), "gr4=1.0;compiler=gcc-15");
        expect(!longer.has_value());
        expect(longer.error().message.find("field 'extra'") != std::string::npos) << longer.error().message;
    };

    "a wrong magic or layout version is refused before the fingerprint is read"_test = [] {
        Descriptor wrongMagic  = descriptorWith(nullptr);
        wrongMagic.magic       = 0xdeadbeefU;
        const auto magicResult = checkAbi(wrongMagic);
        expect(!magicResult.has_value());
        expect(magicResult.error().message.find("no GR4 module descriptor") != std::string::npos) << magicResult.error().message;

        for (const std::uint32_t wrongVersion : {1U, kDescriptorLayoutVersion + 1U}) {
            Descriptor wrongLayout    = descriptorWith(nullptr);
            wrongLayout.layoutVersion = wrongVersion;
            const auto layoutResult   = checkAbi(wrongLayout);
            expect(!layoutResult.has_value());
            expect(layoutResult.error().message.find(std::format("layout version {}", wrongVersion)) != std::string::npos) << layoutResult.error().message;
        }
    };

    "a null fingerprint is refused"_test = [] { expect(!checkAbi(descriptorWith(nullptr)).has_value()); };

    "the header hash of a two-file fixture equals the digest computed with sha256sum"_test = [] {
        // cd core/test/assets/abi_hash; for f in a.hpp sub/b.hpp; do printf '%s\n%s\n' "$f" "$(sha256sum < $f | cut -d' ' -f1)"; done | sha256sum | cut -c1-16
        expect(eq(std::string_view{GR4_ABI_FIXTURE_FIELD}, std::string_view{";headers=3fd150b9b97c48f3"}));
    };

    "a module whose headers field differs from the host's is refused, and the error names headers"_test = [] {
        const auto result = checkAbiFingerprint("gr-math", "gr4=1.0;compiler=gcc-15;headers=0123456789abcdef", "gr4=1.0;compiler=gcc-15;headers=fedcba9876543210");
        expect(!result.has_value());
        expect(result.error().message.contains("headers=0123456789abcdef, this host has headers=fedcba9876543210")) << result.error().message;
    };

    "a descriptor without a headers field is accepted by a host that has one"_test = [] {
        expect(checkAbiFingerprint("gr-math", "gr4=1.0;compiler=gcc-15", "gr4=1.0;compiler=gcc-15;headers=fedcba9876543210").has_value());
        expect(!checkAbiFingerprint("gr-math", "gr4=1.0;compiler=clang-21", "gr4=1.0;compiler=gcc-15;headers=fedcba9876543210").has_value());
        expect(checkAbi(descriptorWith(kAbiFingerprint.c_str())).has_value());

        gr::BlockRegistry registry;
        expect(registry.insert<module_table::Plain, "">().has_value());
    };

    "the host fingerprint is the compiled fingerprint plus the generated headers field, which is empty on a clean release tag"_test = [] {
        expect(eq(std::string_view{GR4_ABI_HEADERS_FIELD}.empty(), !hostAbiFingerprint().contains(";headers=")));
        if (std::string_view{GR4_ABI_HEADERS_FIELD}.empty()) {
            expect(eq(hostAbiFingerprint(), kAbiFingerprint.view()));
        }
    };

    "the fingerprint names this compiler and standard library"_test = [] {
        const std::string_view fingerprint = hostAbiFingerprint();
        int                    major       = 0;
        const std::string_view version     = CXX_COMPILER_VERSION;
        std::from_chars(version.data(), version.data() + version.size(), major);
        const std::string compilerId{CXX_COMPILER_ID};
        const std::string expectedCompiler = (compilerId == "GNU" ? "gcc-" : "clang-") + std::to_string(major);
        expect(eq(fieldValue(fingerprint, "compiler"), expectedCompiler));

        const std::string stdlib = fieldValue(fingerprint, "stdlib");
#if defined(_GLIBCXX_RELEASE)
        expect(eq(stdlib, "libstdc++-" + std::to_string(_GLIBCXX_RELEASE)));
#else
        expect(stdlib.starts_with("libc++-")) << stdlib;
#endif
        expect(eq(fieldValue(fingerprint, "gr4"), std::string{GR4_ABI_VERSION}));
        expect(eq(fieldValue(fingerprint, "descriptor"), std::to_string(kDescriptorLayoutVersion)));
    };

    "the layout field lists the size and alignment of each listed type"_test = [] {
        const auto layoutOf = []<typename... Ts>() {
            std::string layout;
            ((layout += std::format("{}{}/{}", layout.empty() ? "" : ",", sizeof(Ts), alignof(Ts))), ...);
            return layout;
        };
        const std::string expected = layoutOf.operator()<gr::BlockModel, gr::Tag, gr::property_map, gr::pmt::Value, gr::Error, gr::Message, gr::PortMetaInfo, gr::DynamicPort, gr::Edge, gr::work::Result, gr::Sequence, Tables, InstanceEntry, CreateContext, gr::ModuleRecord>();
        expect(eq(fieldValue(hostAbiFingerprint(), "layout"), expected));
    };

    "the fingerprint names the registry capacity and lists fifteen layout entries"_test = [] {
        const std::string_view fingerprint = hostAbiFingerprint();
#if defined(EMBEDDED)
        expect(fingerprint.contains(";modules=16;")) << fingerprint;
#else
        expect(fingerprint.contains(";modules=256;")) << fingerprint;
#endif
        const std::string layout = fieldValue(fingerprint, "layout");
        expect(eq(std::ranges::count(layout, ',') + 1, 15L)) << layout;
    };
};

const boost::ut::suite<"module version precedence"> versionTests = [] {
    using namespace boost::ut;

    const auto expectAscending = [](std::span<const std::string_view> versions) {
        for (std::size_t i = 0UZ; i < versions.size(); ++i) {
            for (std::size_t j = i + 1UZ; j < versions.size(); ++j) {
                expect(std::is_lt(compareVersions(versions[i], versions[j]))) << versions[i] << " < " << versions[j];
                expect(std::is_gt(compareVersions(versions[j], versions[i]))) << versions[j] << " > " << versions[i];
            }
        }
    };

    "the semver.org 2.0.0 section 11 chain is strictly ascending"_test = [&] {
        constexpr std::array<std::string_view, 8> kChain{"1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"};
        expectAscending(kChain);
    };

    "major, minor and patch compare numerically, not as text"_test = [&] {
        constexpr std::array<std::string_view, 3> kMinors{"1.9.0", "1.10.0", "1.11.0"};
        constexpr std::array<std::string_view, 3> kPatches{"2.0.0", "2.1.0", "2.1.1"};
        constexpr std::array<std::string_view, 3> kMajors{"2.0.0", "10.0.0", "10.0.1"};
        expectAscending(kMinors);
        expectAscending(kPatches);
        expectAscending(kMajors);
    };

    "letters followed by digits compare the letters, then the digits numerically"_test = [&] {
        constexpr std::array<std::string_view, 3> kReleaseCandidates{"4.0.0-RC3", "4.0.0-RC10", "4.0.0"};
        constexpr std::array<std::string_view, 3> kMixed{"4.0.0-RC2", "4.0.0-dev", "4.0.0"};
        expectAscending(kReleaseCandidates);
        expectAscending(kMixed);
    };

    "pre-release numbers of any length compare numerically, leading zeros of a letter-digit run ignored"_test = [&] {
        constexpr std::array<std::string_view, 4> kBeyond64Bits{"1.0.0-rc.9", "1.0.0-rc.18446744073709551615", "1.0.0-rc.18446744073709551616", "1.0.0-rc.99999999999999999999999"};
        expectAscending(kBeyond64Bits);
        expect(compareVersions("1.0.0-rc01", "1.0.0-rc1") == 0);
        expect(compareVersions("1.0.0-rc.18446744073709551616", "1.0.0-rc.18446744073709551616") == 0);
    };

    "a pre-release ranks below its own release but above the previous release"_test = [&] {
        constexpr std::array<std::string_view, 3> kVersions{"1.0.0", "1.0.1-alpha", "1.0.1"};
        expectAscending(kVersions);
    };

    "build metadata and a leading v do not change the precedence"_test = [] {
        expect(compareVersions("1.2.3+build.5", "1.2.3+other") == 0);
        expect(compareVersions("v1.2.3", "1.2.3") == 0);
        expect(compareVersions("1.2.3-rc.1+x", "1.2.3-rc.1") == 0);
        expect(compareVersions("4.0.0", "4.0.0") == 0);
    };
};

const boost::ut::suite<"module version ranges"> rangeTests = [] {
    using namespace boost::ut;

    const auto holds = [](std::string_view version, std::string_view range) {
        const auto result = satisfies(version, range);
        return result.has_value() && *result;
    };
    const auto refusal = [](std::string_view range) {
        const auto result = satisfies("1.0.0", range);
        return result.has_value() ? std::string{"accepted"} : result.error().message;
    };

    "comparators follow the semver.org 2.0.0 section 11 chain"_test = [&] {
        constexpr std::array<std::string_view, 8> kChain{"1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"};
        for (std::size_t i = 0UZ; i + 1UZ < kChain.size(); ++i) {
            const std::string a{kChain[i]};
            const std::string b{kChain[i + 1UZ]};
            const bool        last = i + 2UZ == kChain.size();
            expect(holds(b, ">" + a)) << b << " > " << a;
            expect(!holds(b, "<=" + a)) << b << " <= " << a;
            if (last) {
                expect(holds(a, "<=" + b)) << a << " <= " << b;
                expect(!holds(a, "<" + b)) << "<V of a release excludes its own pre-releases: " << a << " < " << b;
            } else {
                expect(holds(a, "<" + b)) << a << " < " << b;
            }
        }
    };

    "the range >=4.1.0 <5 admits 4.1.0 to 4.9.9 and no pre-release of the bounds"_test = [&] {
        constexpr std::string_view kRange = ">=4.1.0 <5";
        expect(!holds("4.0.9", kRange));
        expect(holds("4.1.0", kRange));
        expect(!holds("4.1.0-RC1", kRange));
        expect(holds("4.9.9", kRange));
        expect(!holds("5.0.0-RC1", kRange));
        expect(!holds("5.0.0", kRange));
    };

    "a pre-release bound compares its release-candidate number numerically"_test = [&] {
        expect(holds("4.0.0-RC3", ">=4.0.0-RC3 <5"));
        expect(!holds("4.0.0-RC3", ">=4.0.0-RC10"));
        expect(holds("4.0.0-RC3", "=4.0.0-RC3"));
        expect(holds("4.0.0-RC3", "4.0.0-RC3"));
        expect(holds("4.0.0-RC3", "<=4.0.0"));
    };

    "a leading v and build metadata are ignored, tabs and runs of blanks separate comparators"_test = [&] {
        expect(holds("v4.1.0+build7", "=4.1.0"));
        expect(holds("4.2.0", ">=4.1.0\t \t<5"));
        expect(!holds("5.0.0", "  >=4.1.0  <5  "));
    };

    "a malformed range is an error naming the token"_test = [&] {
        expect(eq(refusal(""), std::string{"empty version range"}));
        expect(eq(refusal("   "), std::string{"empty version range"}));
        expect(eq(refusal(">="), std::string{"malformed version comparator '>='"}));
        expect(eq(refusal(">= 4.1"), std::string{"malformed version comparator '>='"}));
        expect(eq(refusal("^1.2"), std::string{"malformed version comparator '^1.2'"}));
        expect(eq(refusal("~1.2"), std::string{"malformed version comparator '~1.2'"}));
        expect(eq(refusal("abc"), std::string{"malformed version comparator 'abc'"}));
        expect(eq(refusal(">=4.1,<5"), std::string{"malformed version comparator '>=4.1,<5'"}));
    };

    "compatibleRange runs up to the next major"_test = [] {
        expect(eq(compatibleRange("4.2.1"), std::string{">=4.2.1 <5"}));
        expect(eq(compatibleRange("v4.0.0-RC3"), std::string{">=4.0.0-RC3 <5"}));
        expect(eq(compatibleRange("1.0.0+build.7"), std::string{">=1.0.0 <2"}));
    };

    "a version satisfies its own compatibleRange and neither the next major nor its pre-release"_test = [&] {
        constexpr std::array<std::pair<std::string_view, std::string_view>, 4> kVersionAndNextMajor{{{"0.3.0", "1"}, {"4.2.1", "5"}, {"4.0.0-RC3", "5"}, {"12.0.0-dev", "13"}}};
        for (const auto& [version, nextMajor] : kVersionAndNextMajor) {
            const std::string range = compatibleRange(version);
            expect(holds(version, range)) << version << " in " << range;
            expect(!holds(std::string{nextMajor} + ".0.0", range)) << nextMajor << ".0.0 in " << range;
            expect(!holds(std::string{nextMajor} + ".0.0-RC1", range)) << nextMajor << ".0.0-RC1 in " << range;
        }
    };

    "both functions are noexcept"_test = [] {
        static_assert(noexcept(satisfies(std::declval<std::string_view&>(), std::declval<std::string_view&>())));
        static_assert(noexcept(compatibleRange(std::declval<std::string_view&>())));
    };
};

const boost::ut::suite<"module version parsing"> strictVersionTests = [] {
    using namespace boost::ut;
    using module_table::Scaled;

    constexpr std::array<std::string_view, 8> kMalformed{"1.x", "banana", "1.2.3abc", "99999999999999999999.0.0", "1..2", "1.2.3.4", "1.2.3-", "1.2.3+"};
    constexpr std::array<std::string_view, 9> kWellFormed{"0", "1", "1.2", "1.2.3", "v1.2.3", "1.2.3-rc.1", "1.2.3+build.5", "1.2.3-rc.1+x", "4.0.0-RC3"};

    "a malformed bound in a range is an error naming its text"_test = [&] {
        for (const std::string_view version : kMalformed) {
            const auto result = satisfies("1.0.0", std::format(">={}", version));
            expect(!result.has_value()) << version;
            expect(!result.has_value() && result.error().message.contains(version)) << version << ": " << (result.has_value() ? std::string{"accepted"} : result.error().message);
        }
    };

    "a malformed version tested against a range is an error naming its text"_test = [&] {
        for (const std::string_view version : kMalformed) {
            const auto result = satisfies(version, ">=1.0.0");
            expect(!result.has_value()) << version;
            expect(!result.has_value() && result.error().message.contains(version)) << version << ": " << (result.has_value() ? std::string{"accepted"} : result.error().message);
        }
    };

    "every well-formed form is still accepted as a version and as a bound"_test = [&] {
        for (const std::string_view version : kWellFormed) {
            expect(checkVersion(version).has_value()) << version;
            expect(satisfies(version, std::format(">={}", version)).value_or(false)) << version;
        }
    };

    "a malformed version is refused when its module is attached, naming the text"_test = [&] {
        const Descriptor base = gr::module::detail::SingleEntryModule<Scaled<float>, "">::kDescriptor;
        for (const std::string_view version : kMalformed) {
            const std::string text{version};
            auto              descriptor = std::make_shared<Descriptor>(base);
            descriptor->version          = text.c_str();
            gr::BlockRegistry registry;
            const auto        attached = registry.attach(descriptor, gr::ModuleOrigin::builtin);
            expect(!attached.has_value()) << version;
            expect(!attached.has_value() && attached.error().message.contains(version)) << version << ": " << (attached.has_value() ? std::string{"accepted"} : attached.error().message);
        }
        for (const std::string_view version : kWellFormed) {
            const std::string text{version};
            auto              descriptor = std::make_shared<Descriptor>(base);
            descriptor->version          = text.c_str();
            gr::BlockRegistry registry;
            expect(registry.attach(descriptor, gr::ModuleOrigin::builtin).has_value()) << version;
        }
    };

#ifndef __EMSCRIPTEN__ // a bundle is read from a local file
    "a malformed bundle version is refused naming the text, a well-formed one is not"_test = [&] {
        const std::filesystem::path directory = std::filesystem::temp_directory_path() / "gr4_qa_module_descriptor_bundle";
        std::filesystem::create_directories(directory);
        const auto attachBundleOfVersion = [&](std::string_view version) {
            std::ofstream(directory / "index.yaml") << std::format("bundle: gr-test-version\nversion: \"{}\"\nlicense: LGPL-3.0\nassets: []\n", version);
            gr::BlockRegistry registry;
            return gr::module::attachYamlBundle(registry, directory.string());
        };
        for (const std::string_view version : kMalformed) {
            const auto attached = attachBundleOfVersion(version);
            expect(!attached.has_value()) << version;
            expect(!attached.has_value() && attached.error().message.contains(version)) << version << ": " << (attached.has_value() ? std::string{"accepted"} : attached.error().message);
        }
        const auto wellFormed = attachBundleOfVersion("1.2.3");
        expect(wellFormed.has_value()) << (wellFormed.has_value() ? std::string{} : wellFormed.error().message);
        std::filesystem::remove_all(directory);
    };
#endif
};

#ifdef GR_ENABLE_BLOCK_REGISTRY
const boost::ut::suite<"module tables"> tableTests = [] {
    using namespace boost::ut;
    using module_table::Plain;
    using module_table::Scaled;

    "a module table entry carries the name insert registers and the type name a created block reports"_test = [] {
        const auto expectEntry = []<typename TBlock, gr::meta::fixed_string OverrideName>(std::string_view expectedName, std::string_view expectedTypeName) {
            const InstanceEntry entry = instanceEntry<TBlock, OverrideName>();
            expect(eq(entry.name, expectedName));
            expect(eq(entry.typeName, expectedTypeName));

            gr::BlockRegistry registry;
            expect(registry.insert<TBlock, OverrideName>().has_value());
            const auto registered = registry.create(expectedName, {});
            expect(fatal(registered.has_value())) << expectedName;
            expect(eq(registry.snapshot().registeredName((*registered)->typeName()), expectedName));
            expect(eq((*registered)->typeName(), expectedTypeName));

            const auto created = entry.create(CreateContext{registry, gr::module::detail::SingleEntryModule<TBlock, OverrideName>::kDescriptor, entry}, {});
            expect(fatal(created.has_value()));
            const std::unique_ptr<gr::BlockModel> owned(*created);
            expect(eq(owned->typeName(), entry.typeName));
        };
        expectEntry.operator()<Scaled<float>, "">("module_table::Scaled<float32>", "module_table::Scaled<float32>");
        expectEntry.operator()<Scaled<float>, "CustomScaled">("CustomScaled", "module_table::Scaled<float32>");
        expectEntry.operator()<Scaled<float>, "=custom::Scaled<float32>">("custom::Scaled<float32>", "module_table::Scaled<float32>");
        expectEntry.operator()<Plain, "">("module_table::Plain", "module_table::Plain");
    };

    "an entry without an override name shares the text of its type name, one with an override has its own"_test = [] {
        const InstanceEntry plain = instanceEntry<Scaled<float>>();
        expect(plain.name.data() == plain.typeName.data());
        const InstanceEntry renamed = instanceEntry<Scaled<float>, "CustomScaled">();
        expect(renamed.name.data() != renamed.typeName.data());
        expect(eq(renamed.name, std::string_view("CustomScaled")));
    };
};
#endif

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
