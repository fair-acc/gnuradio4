#include "PluginLoadingFixture.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>

#ifndef __EMSCRIPTEN__
#include <dlfcn.h>
#include <elf.h>
#endif

#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Compression.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/Graph_yaml_importer.hpp>
#include <gnuradio-4.0/ModuleMetadata.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>

#include <boost/ut.hpp>

using namespace std::string_literals;
using namespace std::string_view_literals;
using gr::module::kFactsCompressedMagic;
using gr::module::kFactsMagic;
using gr::module::kMaxMetadataSize;
using gr::module::kMetadataCompressedMagic;
using gr::module::kMetadataMagic;
using gr::pmt::Value;
using gr::testing::TempDirectory;

namespace {

constexpr std::array<std::string_view, 4> kGoodBaseInstances{"good::cout_sink<float32>", "good::cout_sink<float64>", "good::fixed_source<float32>", "good::fixed_source<float64>"};

#ifndef __EMSCRIPTEN__
[[nodiscard]] std::string readFile(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
#endif

[[nodiscard]] std::string frameOf(std::string_view payload, std::span<const char> magic = kMetadataMagic) {
    std::string frame(magic.data(), magic.size());
    for (const unsigned shift : {0U, 8U, 16U, 24U}) {
        frame += static_cast<char>((payload.size() >> shift) & 0xffU);
    }
    return frame += payload;
}

[[nodiscard]] std::string leb128(std::uint64_t value) {
    std::string bytes;
    do {
        const auto low = static_cast<std::uint8_t>(value & 0x7fU);
        value >>= 7U;
        bytes += static_cast<char>(value != 0U ? low | 0x80U : low);
    } while (value != 0U);
    return bytes;
}

[[nodiscard]] std::expected<std::string, gr::Error> readWasm(const TempDirectory& directory, std::string_view name, std::string_view content) {
    const std::string wasmHeader = "\0asm\x01\x00\x00\x00"s;
    return gr::module::readModuleMetadata(directory.write(name, wasmHeader + "\x0b"s + leb128(content.size()) + std::string(content)));
}

[[nodiscard]] Value fieldOf(const gr::property_map& map, std::string_view key) {
    const auto it = map.find(key);
    return it == map.cend() ? Value{} : Value((*it).second);
}

[[nodiscard]] std::string textOf(const gr::property_map& map, std::string_view key) { return fieldOf(map, key).value_or(std::string{}); }

[[nodiscard]] std::vector<Value> elementsOf(const Value& list) {
    const auto view = list.get_if<gr::TensorView<Value>>();
    if (!view) {
        return {};
    }
    const gr::Tensor<Value> owned = view->owned();
    return std::vector<Value>(owned.begin(), owned.end());
}

[[nodiscard]] std::vector<gr::property_map> mapsOf(const Value& list) {
    std::vector<gr::property_map> maps;
    for (const Value& element : elementsOf(list)) {
        if (const auto map = element.get_if<gr::property_map>()) {
            maps.push_back(map->owned());
        }
    }
    return maps;
}

[[nodiscard]] std::vector<std::string> stringsOf(const Value& list) {
    std::vector<std::string> strings;
    for (const Value& element : elementsOf(list)) {
        strings.push_back(element.value_or(std::string{}));
    }
    return strings;
}

/// the registered names of every `instances_of` item, joined to their family by name
[[nodiscard]] std::vector<std::string> instancesOf(const gr::property_map& document) {
    std::vector<std::string> names;
    for (const gr::property_map& item : mapsOf(fieldOf(document, "blocks"))) {
        const std::string family = textOf(item, "instances_of");
        for (const gr::property_map& instance : mapsOf(fieldOf(item, "instances"))) {
            const std::string name = textOf(instance, "name");
            names.push_back(name.empty() ? family : family + '<' + name + '>');
        }
    }
    std::ranges::sort(names);
    return names;
}

#ifndef __EMSCRIPTEN__
[[nodiscard]] std::optional<gr::property_map> familyItem(const gr::property_map& document, std::string_view family) {
    for (gr::property_map& item : mapsOf(fieldOf(document, "blocks"))) {
        if (textOf(item, "family") == family) {
            return std::move(item);
        }
    }
    return std::nullopt;
}

/// the text after the `blocks:` line of a joined document: the items of the fragments, sorted
[[nodiscard]] std::string_view blockItemsOf(std::string_view document) {
    const std::size_t at = document.find("\nblocks:\n");
    return at == std::string_view::npos ? std::string_view{} : document.substr(at + 9UZ);
}
#endif

constexpr gr::meta::fixed_string kPlusGlyph     = R"(<svg viewBox="6 6 36 36"><path d="M12 24H36M24 12V36"/></svg>)";
constexpr std::string_view       kPlusGlyphYaml = R"(    glyph: "<svg viewBox=\"6 6 36 36\"><path d=\"M12 24H36M24 12V36\"/></svg>")";

struct IconBlock : gr::Block<IconBlock> {
    using Description = gr::Doc<"adds a \"constant\"">;
    using Icon        = gr::BlockIcon<kPlusGlyph, gr::BlockShape::circle>;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(IconBlock, in, out);

    [[nodiscard]] float processOne(float value) const noexcept { return value; }
};

struct ShapeOnlyBlock : gr::Block<ShapeOnlyBlock> {
    using Icon = gr::BlockIcon<"", gr::BlockShape::merging>;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(ShapeOnlyBlock, in, out);

    [[nodiscard]] float processOne(float value) const noexcept { return value; }
};

struct GlyphOnlyBlock : gr::Block<GlyphOnlyBlock> {
    using Icon = gr::BlockIcon<kPlusGlyph>;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(GlyphOnlyBlock, in, out);

    [[nodiscard]] float processOne(float value) const noexcept { return value; }
};

constexpr gr::meta::fixed_string kSquareOutline = R"(<svg viewBox="0 0 8 8"><rect width="8" height="8"/><g id="gr-layout" visibility="hidden"><path id="gr-left" d="M0 0V8"/></g></svg>)";

struct OutlineBlock : gr::Block<OutlineBlock> {
    using Icon = gr::BlockIcon<kPlusGlyph, kSquareOutline>;

    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(OutlineBlock, in, out);

    [[nodiscard]] float processOne(float value) const noexcept { return value; }
};

struct PlainBlock : gr::Block<PlainBlock> {
    gr::PortIn<float>  in;
    gr::PortOut<float> out;

    GR_MAKE_REFLECTABLE(PlainBlock, in, out);

    [[nodiscard]] float processOne(float value) const noexcept { return value; }
};

template<typename T>
struct Scaled : gr::Block<Scaled<T>> {
    std::vector<gr::PortIn<T>> in;
    gr::PortOut<T>             out;

    gr::Annotated<T, "gain", gr::Visible, gr::Limits<0, 4>> gain = 1;
    std::pmr::string                                        label;

    GR_MAKE_REFLECTABLE(Scaled, in, out, gain, label);

    [[nodiscard]] T processOne(T value) const noexcept { return value; }
};

[[nodiscard]] gr::property_map parseDocument(std::string_view yaml) {
    auto document = gr::pmt::yaml::deserialize(yaml);
    boost::ut::expect(boost::ut::fatal(document.has_value())) << [&] { return document ? std::string() : document.error().message; };
    return std::move(*document);
}

} // namespace

constexpr auto moduleMetadataTests = [] {
    using namespace boost::ut;

    "a YAML string with quote, backslash, newline, tab and colon comes back unchanged"_test = [] {
        constexpr std::string_view kAwkward = "a \"quote\", a back\\slash, a\nnewline, a\ttab and key: value";
        std::string                text     = "key: ";
        gr::module::appendYamlString(text, kAwkward);
        const gr::property_map document = parseDocument(text);
        expect(eq(textOf(document, "key"), std::string(kAwkward)));

        std::string escaped;
        gr::module::appendYamlString(escaped, "a\r\nb");
        expect(eq(escaped, "\"a\\nb\""s)) << "a carriage return is dropped";
    };

    "the glyph and the shape or outline of a block are written when declared and left out otherwise"_test = [] {
        const auto familyText = [](auto type, std::string_view name) {
            std::string out;
            gr::module::appendFamilyFacts<decltype(type)>(out, name);
            return out;
        };
        expect(eq(familyText(IconBlock{}, "qa::IconBlock"), "  - family: \"qa::IconBlock\"\n    first: \"\"\n    description: \"adds a \\\"constant\\\"\"\n"s + std::string(kPlusGlyphYaml) + "\n    shape: circle\n    inputs: [\"in\"]\n    outputs: [\"out\"]\n"));
        expect(eq(familyText(ShapeOnlyBlock{}, "qa::ShapeOnlyBlock"), "  - family: \"qa::ShapeOnlyBlock\"\n    first: \"\"\n    shape: merging\n    inputs: [\"in\"]\n    outputs: [\"out\"]\n"s)) << "no glyph, so no glyph line";
        expect(eq(familyText(GlyphOnlyBlock{}, "qa::GlyphOnlyBlock"), "  - family: \"qa::GlyphOnlyBlock\"\n    first: \"\"\n"s + std::string(kPlusGlyphYaml) + "\n    inputs: [\"in\"]\n    outputs: [\"out\"]\n")) << "a rectangle writes no shape line";
        expect(eq(familyText(OutlineBlock{}, "qa::OutlineBlock"), "  - family: \"qa::OutlineBlock\"\n    first: \"\"\n"s + std::string(kPlusGlyphYaml) +
                                                                      R"(
    outline: "<svg viewBox=\"0 0 8 8\"><rect width=\"8\" height=\"8\"/><g id=\"gr-layout\" visibility=\"hidden\"><path id=\"gr-left\" d=\"M0 0V8\"/></g></svg>"
    inputs: ["in"]
    outputs: ["out"]
)")) << "an SVG outline replaces the shape line";
        expect(eq(familyText(PlainBlock{}, "qa::PlainBlock"), "  - family: \"qa::PlainBlock\"\n    first: \"\"\n    inputs: [\"in\"]\n    outputs: [\"out\"]\n"s)) << "neither glyph nor shape without an Icon";
    };

    "a registered block's registry entry carries the glyph and the shape or outline its type declares"_test = [] {
        gr::BlockRegistry registry;
        expect(fatal(registry.insert<IconBlock>().has_value() && registry.insert<ShapeOnlyBlock>().has_value() && registry.insert<GlyphOnlyBlock>().has_value() && registry.insert<OutlineBlock>().has_value() && registry.insert<PlainBlock>().has_value()));
        const gr::BlockRegistry::Snapshot snapshot = registry.snapshot();
        const auto                        entryOf  = [&snapshot]<typename TBlock>() -> const gr::module::InstanceEntry& {
            const gr::module::InstanceEntry* entry = snapshot.entry(gr::meta::type_name<TBlock>(), gr::BlockRegistry::EntryKind::block);
            expect(fatal(entry != nullptr));
            return *entry;
        };

        const gr::module::InstanceEntry& icon = entryOf.operator()<IconBlock>();
        expect(eq(icon.glyph, kPlusGlyph.view()) && icon.shape == gr::BlockShape::circle && icon.outline.empty());
        const gr::module::InstanceEntry& shapeOnly = entryOf.operator()<ShapeOnlyBlock>();
        expect(shapeOnly.glyph.empty() && shapeOnly.shape == gr::BlockShape::merging) << "no glyph";
        const gr::module::InstanceEntry& glyphOnly = entryOf.operator()<GlyphOnlyBlock>();
        expect(eq(glyphOnly.glyph, kPlusGlyph.view()) && glyphOnly.shape == gr::BlockShape::rectangle) << "a rectangle is the default frame";
        const gr::module::InstanceEntry& outline = entryOf.operator()<OutlineBlock>();
        expect(eq(outline.outline, kSquareOutline.view())) << "an SVG outline replaces the shape";
        const gr::module::InstanceEntry& plain = entryOf.operator()<PlainBlock>();
        expect(plain.glyph.empty() && plain.outline.empty() && plain.shape == gr::BlockShape::rectangle) << "neither glyph nor outline without an Icon";
    };

    "a module whose hand-built icon SVG fails the allowlist is refused at attach, naming the block type"_test = [] {
        static constexpr std::array                                                kEntries{[] {
            gr::module::InstanceEntry entry = gr::module::instanceEntry<IconBlock>();
            entry.glyph                     = R"svg(<svg viewBox="6 6 36 36" onload="f()"></svg>)svg";
            return entry;
        }()};
        static constexpr std::array<std::span<const gr::module::InstanceEntry>, 1> kUnits{std::span<const gr::module::InstanceEntry>{kEntries}};
        static constexpr gr::module::Tables                                        kTables{kUnits, {}, {}};
        static constexpr gr::module::Descriptor                                    kDescriptor = gr::module::makeDescriptor("gr-test-hostile-icon", "1.0.0", "LGPL-3.0-or-later", kTables);
        gr::BlockRegistry                                                          registry;
        const std::expected<void, gr::Error>                                       attached = registry.attach(kDescriptor, gr::ModuleOrigin::file);
        expect(fatal(!attached.has_value()));
        expect(attached.error().message.contains(gr::meta::type_name<IconBlock>())) << attached.error().message;
        expect(!registry.create(gr::meta::type_name<IconBlock>(), {}).has_value()) << "nothing of the module is attached";
    };

    "a type's facts state its description, drawable category, own settings and port lists, and its registry entry points to them"_test = [] {
        gr::BlockRegistry registry;
        expect(fatal(registry.insert<IconBlock>().has_value()));
        const gr::BlockRegistry::Snapshot snapshot = registry.snapshot();
        const gr::module::InstanceEntry*  entry    = snapshot.entry(gr::meta::type_name<IconBlock>(), gr::BlockRegistry::EntryKind::block);
        expect(fatal(entry != nullptr && entry->facts == &gr::module::kTypeFacts<IconBlock>));
        expect(eq(entry->facts->description, GR_ENABLE_BLOCK_DOCS ? "adds a \"constant\""sv : ""sv) && entry->facts->drawableCategory == gr::UICategory::None);

        const gr::module::TypeFacts& scaledFacts = gr::module::kTypeFacts<Scaled<float>>;
        const auto                   gain        = std::ranges::find(scaledFacts.settings, "gain"sv, &gr::settings::SettingFacts::name);
        expect(fatal(gain != scaledFacts.settings.end()));
        expect(gain->min == gr::settings::SettingFacts::Limit{0.0} && gain->max == gr::settings::SettingFacts::Limit{4.0} && gain->visible) << "Limits<0, 4> and Visible, as `gain` declares them";
        expect(std::ranges::equal(scaledFacts.settings | std::views::transform(&gr::settings::SettingFacts::name), std::array{"gain"sv, "label"sv})) << "only the settings the type declares itself";
        expect(eq(std::ranges::find(scaledFacts.settings, "label"sv, &gr::settings::SettingFacts::name)->valueType, "string"sv)) << "a pmr::string is a portable string";

        expect(fatal(eq(scaledFacts.ports.size(), 2UZ)));
        const gr::module::PortFacts& in  = scaledFacts.ports[0];
        const gr::module::PortFacts& out = scaledFacts.ports[1];
        expect(eq(in.name, "in"sv) && eq(in.valueType, "float32"sv) && eq(in.count, 0UZ) && gr::port::any(in.mask, gr::port::BitMask::Input)) << "a vector of ports is a list sized at run time";
        expect(eq(out.name, "out"sv) && eq(out.count, 1UZ) && !gr::port::any(out.mask, gr::port::BitMask::Input)) << "a single output port";
    };

    "a saved graph carries no icon of its blocks"_test = [] {
        gr::BlockRegistry registry;
        expect(fatal(registry.insert<IconBlock>().has_value()));
        gr::Graph graph;
        std::ignore                                = graph.emplaceBlock<IconBlock>();
        const std::vector<gr::property_map> blocks = mapsOf(fieldOf(parseDocument(gr::saveGrc(graph, registry)), "blocks"));
        expect(fatal(eq(blocks.size(), 1UZ)));
        expect(!blocks.front().contains("icon"));
    };

    "the instances of a family name their signature and the settings that differ in type from the family's first instance"_test = [] {
        std::string out;
        gr::module::appendFamilyFacts<Scaled<float>>(out, "qa::Scaled<float32>");
        gr::module::appendInstanceFacts<Scaled<float>, Scaled<double>>(out, std::array<std::string_view, 1>{"qa::Scaled<float64>"}, "qa::Scaled<float32>");
        expect(eq(out, "  - family: \"qa::Scaled\"\n"
                       "    first: \"float32\"\n"
                       "    inputs: [\"in[]\"]\n"
                       "    outputs: [\"out\"]\n"
                       "    settings:\n"
                       "      - name: \"gain\"\n"
                       "        type: \"float32\"\n"
                       "        description: \"gain\"\n"
                       "        visible: true\n"
                       "        min: 0\n"
                       "        max: 4\n"
                       "      - name: \"label\"\n"
                       "        type: \"string\"\n"
                       "  - instances_of: \"qa::Scaled\"\n"
                       "    first: \"float32\"\n"
                       "    instances:\n"
                       "      - name: \"float64\"\n"
                       "        signature: \"float64[] -> float64\"\n"
                       "        types: {gain: \"float64\"}\n"s));

        std::string same;
        gr::module::appendInstanceFacts<Scaled<float>, Scaled<float>>(same, std::array<std::string_view, 1>{"qa::Scaled<float32>"}, "qa::Scaled<float32>");
        expect(eq(same, "  - instances_of: \"qa::Scaled\"\n    first: \"float32\"\n    instances:\n      - name: \"float32\"\n        signature: \"float32[] -> float32\"\n"s)) << "an instance of the family's first type lists no types";
    };

    "a module without any block lists no blocks"_test = [] {
        const gr::property_map document = parseDocument("module: empty\nblocks:\nschedulers:\nsubgraphs:\n");
        expect(eq(textOf(document, "module"), "empty"s));
        expect(eq(elementsOf(fieldOf(document, "blocks")).size(), 0UZ));
        expect(eq(elementsOf(fieldOf(document, "schedulers")).size(), 0UZ));
        expect(eq(elementsOf(fieldOf(document, "subgraphs")).size(), 0UZ));
    };

    "a frame is the magic, the little endian payload size and the payload"_test = [] {
        constexpr gr::module::MetadataFrame<3UZ> kFrame{.payload = {std::byte{'a'}, std::byte{'b'}, std::byte{'c'}}};
        static_assert(sizeof(kFrame) == 14UZ);
        constexpr std::array<std::byte, 14UZ> kExpected{std::byte{0x7f}, std::byte{'G'}, std::byte{'R'}, std::byte{'4'}, std::byte{'M'}, std::byte{'D'}, std::byte{'\n'}, std::byte{3}, std::byte{0}, std::byte{0}, std::byte{0}, std::byte{'a'}, std::byte{'b'}, std::byte{'c'}};
        expect(std::bit_cast<std::array<std::byte, 14UZ>>(kFrame) == kExpected);

        constexpr gr::module::MetadataFrame<258UZ> kLongerFrame{.payload = {}};
        expect(kLongerFrame.size == std::array<std::byte, 4UZ>{std::byte{0x02}, std::byte{0x01}, std::byte{0}, std::byte{0}}) << "258 = 0x0102, low byte first";
    };

#ifndef __EMSCRIPTEN__
    "the metadata of a real plugin is read without loading it"_test = [] {
        const std::string path     = gr::testing::pluginPath("GoodBasePlugin");
        const auto        metadata = gr::module::readModuleMetadata(path);
        expect(fatal(metadata.has_value())) << [&] { return metadata ? std::string() : metadata.error().message; };
        const gr::property_map document = parseDocument(*metadata);

        expect(eq(textOf(document, "module"), "gr-test-goodbase"s));
        expect(eq(textOf(document, "version"), std::string(GR_TEST_PROJECT_VERSION)));
        expect(eq(textOf(document, "platform"), std::string(gr::module::kPlatformKey.view())));
        expect(eq(textOf(document, "abi"), std::string(gr::module::hostAbiFingerprint())));
        expect(eq(textOf(document, "license"), "LGPL-3.0-or-later"s));
        expect(eq(textOf(document, "description"), "blocks the plugin tests load: a \"quoted\" word and a colon: here"s));
        expect(instancesOf(document) == std::vector<std::string>(kGoodBaseInstances.begin(), kGoodBaseInstances.end()));
        expect(document.find("schedulers") != document.cend() && document.find("subgraphs") != document.cend()) << "the frame always carries the three lists";
        expect(eq(elementsOf(fieldOf(document, "schedulers")).size() + elementsOf(fieldOf(document, "subgraphs")).size(), 0UZ));
        expect(dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD) == nullptr) << "reading the metadata did not load the file";

        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachFile(registry, path);
        expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
        std::vector<std::string> registered;
        const auto               snapshot = registry.snapshot();
        std::ranges::transform(snapshot.blocks(), std::back_inserter(registered), [](const gr::module::InstanceEntry& entry) { return std::string(entry.name); });
        std::ranges::sort(registered);
        expect(registered == instancesOf(document)) << "the registry holds the names the metadata announced";
    };

    "the block facts of the test plugin are the document written by hand from its source"_test = [] {
        const auto metadata = gr::module::readModuleMetadata(gr::testing::pluginPath("GoodBasePlugin"));
        expect(fatal(metadata.has_value())) << [&] { return metadata ? std::string() : metadata.error().message; };
        // one fragment per instantiation unit, sorted byte-wise by the reader: the cout_sink unit, then the fixed_source unit
        constexpr std::string_view kExpected = "  - family: \"good::cout_sink\"\n"
                                               "    first: \"float32\"\n"
                                               "    description: \"prints the last value it received\"\n"
                                               "    inputs: [\"in\"]\n"
                                               "    outputs: []\n"
                                               "    settings:\n"
                                               "      - name: \"total_count\"\n"
                                               "        type: \"uint32\"\n"
                                               "      - name: \"scale\"\n"
                                               "        type: \"float32\"\n"
                                               "        description: \"scale\"\n"
                                               "        documentation: \"factor, 0 to 10: a \\\"quoted\\\" word\"\n"
                                               "        unit: \"V\"\n"
                                               "        visible: true\n"
                                               "        min: 0\n"
                                               "        max: 10\n"
                                               "  - instances_of: \"good::cout_sink\"\n"
                                               "    first: \"float32\"\n"
                                               "    instances:\n"
                                               "      - name: \"float32\"\n"
                                               "        signature: \"float32 ->\"\n"
                                               "      - name: \"float64\"\n"
                                               "        signature: \"float64 ->\"\n"
                                               "        types: {scale: \"float64\"}\n"
                                               "  - family: \"good::fixed_source\"\n"
                                               "    first: \"float32\"\n"
                                               "    description: \"counts up from one\"\n"
                                               R"(    glyph: "<svg viewBox=\"6 6 36 36\"><path d=\"M16 30 L32 18 V30\"/></svg>")"
                                               "\n"
                                               "    shape: triangle\n"
                                               "    inputs: []\n"
                                               "    outputs: [\"out\"]\n"
                                               "    settings:\n"
                                               "      - name: \"event_count\"\n"
                                               "        type: \"uint32\"\n"
                                               "  - instances_of: \"good::fixed_source\"\n"
                                               "    first: \"float32\"\n"
                                               "    instances:\n"
                                               "      - name: \"float32\"\n"
                                               "        signature: \"-> float32\"\n"
                                               "      - name: \"float64\"\n"
                                               "        signature: \"-> float64\"\n";
        expect(eq(std::string(blockItemsOf(*metadata)), std::string(kExpected)));
    };

    "what the frame says of a family equals what its created instances report"_test = [] {
        const std::string path = gr::testing::pluginPath("GoodBasePlugin");
        gr::BlockRegistry registry;
        const auto        attached = gr::module::attachFile(registry, path);
        expect(fatal(attached.has_value())) << [&] { return attached ? std::string() : attached.error().message; };
        const auto metadata = gr::module::readModuleMetadata(path);
        expect(fatal(metadata.has_value()));
        const gr::property_map document = parseDocument(*metadata);

        const auto portNames = [](gr::BlockModel::DynamicPorts& ports) {
            std::vector<std::string> names;
            std::ranges::transform(ports, std::back_inserter(names), [](const auto& port) { return gr::BlockModel::portName(port); });
            return names;
        };
        const auto portTypes = [](gr::BlockModel::DynamicPorts& ports) {
            std::vector<std::string> types;
            for (const auto& port : ports) {
                types.push_back(std::get<gr::DynamicPort>(port).typeName());
            }
            return types;
        };
        const auto joined = [](const std::vector<std::string>& texts) {
            std::string text;
            for (const std::string& entry : texts) {
                text += (text.empty() ? "" : ", ") + entry;
            }
            return text;
        };

        std::size_t nInstances = 0UZ;
        for (const gr::property_map& item : mapsOf(fieldOf(document, "blocks"))) {
            if (const std::string family = textOf(item, "instances_of"); !family.empty()) {
                for (const gr::property_map& instance : mapsOf(fieldOf(item, "instances"))) {
                    const auto block = registry.create(family + '<' + textOf(instance, "name") + '>', {});
                    expect(fatal(block.has_value())) << family;
                    ++nInstances;
                    const std::string signature = joined(portTypes((*block)->dynamicInputPorts())) + (portTypes((*block)->dynamicInputPorts()).empty() ? "->" : " ->") + (portTypes((*block)->dynamicOutputPorts()).empty() ? "" : " ") + joined(portTypes((*block)->dynamicOutputPorts()));
                    expect(eq(textOf(instance, "signature"), signature)) << family;
                }
                continue;
            }
            const std::string              family     = textOf(item, "family");
            const std::vector<std::string> registered = instancesOf(document);
            const auto                     name       = std::ranges::find_if(registered, [&](const std::string& instance) { return instance.starts_with(family + '<'); });
            expect(fatal(name != registered.end())) << family;
            const auto block = registry.create(*name, {});
            expect(fatal(block.has_value())) << family;
            const gr::BlockRegistry::Snapshot snapshot = registry.snapshot();
            const gr::module::InstanceEntry*  entry    = snapshot.entry(*name, gr::BlockRegistry::EntryKind::block);
            expect(fatal(entry != nullptr && entry->facts != nullptr)) << family;
            const gr::module::TypeFacts& facts = *entry->facts;
            expect(eq(textOf(item, "description"), facts.description)) << family;
            expect(stringsOf(fieldOf(item, "inputs")) == portNames((*block)->dynamicInputPorts())) << family << " inputs";
            expect(stringsOf(fieldOf(item, "outputs")) == portNames((*block)->dynamicOutputPorts())) << family << " outputs";
            for (const gr::property_map& setting : mapsOf(fieldOf(item, "settings"))) {
                const auto fact = std::ranges::find(facts.settings, textOf(setting, "name"), &gr::settings::SettingFacts::name);
                expect(fatal(fact != facts.settings.end())) << textOf(setting, "name");
                expect(eq(textOf(setting, "description"), fact->description)) << textOf(setting, "name");
                expect(eq(textOf(setting, "documentation"), fact->documentation)) << textOf(setting, "name");
                expect(eq(textOf(setting, "unit"), fact->unit)) << textOf(setting, "name");
                expect(eq(fieldOf(setting, "visible").value_or(false), fact->visible)) << textOf(setting, "name") << ": an absent visible is false";
            }
        }
        expect(eq(nInstances, kGoodBaseInstances.size()));
    };

    "a family with an icon has glyph and shape keys and one without has neither"_test = [] {
        const gr::property_map document = parseDocument(*gr::module::readModuleMetadata(gr::testing::pluginPath("GoodBasePlugin")));
        const auto             withIcon = familyItem(document, "good::fixed_source");
        const auto             without  = familyItem(document, "good::cout_sink");
        expect(fatal(withIcon.has_value() && without.has_value()));
        expect(eq(textOf(*withIcon, "glyph"), R"(<svg viewBox="6 6 36 36"><path d="M16 30 L32 18 V30"/></svg>)"s) && eq(textOf(*withIcon, "shape"), "triangle"s));
        expect(without->find("glyph") == without->cend() && without->find("shape") == without->cend());
    };

    "a plugin file mutated to be hostile is refused with an error naming the file"_test = [] {
        const std::string original = readFile(gr::testing::pluginPath("GoodBasePlugin"));
        expect(fatal(original.size() > sizeof(Elf64_Ehdr)));
        Elf64_Ehdr header;
        std::memcpy(&header, original.data(), sizeof(header));

        const auto sectionHeaderOffset = [&](std::size_t index) { return static_cast<std::size_t>(header.e_shoff) + index * sizeof(Elf64_Shdr); };
        const auto sectionHeader       = [&](std::size_t index) {
            Elf64_Shdr section;
            std::memcpy(&section, original.data() + sectionHeaderOffset(index), sizeof(section));
            return section;
        };
        const Elf64_Shdr names         = sectionHeader(header.e_shstrndx);
        std::size_t      metadataIndex = header.e_shnum;
        for (std::size_t i = 0UZ; i < header.e_shnum; ++i) {
            if (std::string_view(original.data() + names.sh_offset + sectionHeader(i).sh_name) == ".gr4meta"sv) {
                metadataIndex = i;
            }
        }
        expect(fatal(metadataIndex < header.e_shnum)) << "GoodBasePlugin carries a .gr4meta section";
        const Elf64_Shdr metadataSection = sectionHeader(metadataIndex);

        const auto withSectionHeader = [&](auto&& edit) {
            std::string mutated = original;
            Elf64_Shdr  edited  = metadataSection;
            edit(edited, mutated);
            std::memcpy(mutated.data() + sectionHeaderOffset(metadataIndex), &edited, sizeof(edited));
            return mutated;
        };

        TempDirectory directory("metadata");
        const auto    expectRefused = [&](std::string_view name, std::string_view bytes, std::string_view reason) {
            const auto file   = directory.write(name, bytes);
            const auto result = gr::module::readModuleMetadata(file);
            expect(!result.has_value()) << name;
            if (!result) {
                expect(result.error().message.contains(file.string())) << name << ": " << result.error().message;
                expect(result.error().message.contains(reason)) << name << ": " << result.error().message;
            }
        };

        expectRefused("beyond.so", withSectionHeader([&](Elf64_Shdr& edited, std::string&) { edited.sh_offset = original.size() - 4UZ; }), "beyond the file size");

        expectRefused("truncated.so", std::string_view(original).substr(0UZ, sectionHeaderOffset(1UZ) + sizeof(Elf64_Shdr) / 2UZ), "beyond the file size");

        std::string badStringTable = original;
        header.e_shstrndx          = header.e_shnum;
        std::memcpy(badStringTable.data(), &header, sizeof(header));
        expectRefused("stringTable.so", badStringTable, "section name table");

        expectRefused("oversized.so", withSectionHeader([](Elf64_Shdr& edited, std::string&) { edited.sh_size = kMaxMetadataSize + 1UZ; }), std::to_string(kMaxMetadataSize));

        expectRefused("math.so", readFile(gr::testing::pluginPath("good_math_plugin")), "no .gr4meta section");
        expectRefused("text.so", "this is not a plugin file"sv, "neither an ELF nor a WASM file");
        expectRefused("empty.so", ""sv, "beyond the file size");

        const auto missing = gr::module::readModuleMetadata(directory.path / "missing.so");
        expect(!missing.has_value() && missing.error().message.contains("missing.so"));
    };
    "fragments without a header frame are no plugin file and a directory scan refuses them"_test = [] {
        std::string       fragmentsOnly = readFile(gr::testing::pluginPath("GoodBasePlugin"));
        const std::string otherMagic("\x7fGR4XX\n", 7UZ);
        std::size_t       replaced = 0UZ;
        for (const auto& magic : {kMetadataMagic, kMetadataCompressedMagic}) {
            const std::string headerMagic(magic.data(), magic.size());
            for (std::size_t at = fragmentsOnly.find(headerMagic); at != std::string::npos; at = fragmentsOnly.find(headerMagic, at + 1UZ)) {
                fragmentsOnly.replace(at, otherMagic.size(), otherMagic);
                ++replaced;
            }
        }
        expect(fatal(replaced >= 1UZ)) << "the header frame of the plugin was found";

        TempDirectory directory("metadata");
        const auto    file   = directory.write("libGoodBaseShared.so", fragmentsOnly);
        const auto    result = gr::module::readModuleMetadata(file);
        expect(!result.has_value() && result.error().message.contains("no metadata frame") && result.error().message.contains(file.string()));

        gr::BlockRegistry              registry;
        const std::vector<std::string> directories{directory.path.string()};
        const auto                     refusals = gr::module::attachDirectories(registry, directories);
        expect(eq(refusals.size(), 1UZ));
        expect(!refusals.empty() && refusals.front().message.contains("no metadata frame"));
        expect(eq(std::ranges::distance(registry.snapshot().blocks()), 0)) << "nothing of the file is attached";
    };
#endif

    "a WASM image assembled from the binary format yields the payload of its frame"_test = [] {
        const std::string moduleText = "module: wasm-probe\nplatform: wasm32-emscripten\n";
        const std::string blocksText = "blocks:\n  - family: \"probe\"\n    instances: [\"float32\"]\n";
        std::string       dataContent(100UZ, '\xaa');
        dataContent += std::string(kMetadataMagic.data(), kMetadataMagic.size()) + std::string("\xff\xff\xff\x00", 4UZ); // a magic with a size beyond the section
        dataContent += std::string(7UZ, '\0');
        dataContent += frameOf(moduleText + blocksText);
        dataContent += std::string(40UZ, '\xcc');
        expect(fatal(dataContent.size() > 127UZ)) << "the section size needs two LEB128 bytes";

        const std::string header = "\0asm\x01\x00\x00\x00"s;
        const std::string custom = "\x00"s + leb128(3UZ) + "abc";
        const std::string data   = "\x0b"s + leb128(dataContent.size()) + dataContent;

        TempDirectory directory("metadata");
        const auto    result = gr::module::readModuleMetadata(directory.write("probe.wasm", header + custom + data));
        expect(fatal(result.has_value())) << [&] { return result ? std::string() : result.error().message; };
        expect(eq(*result, moduleText + blocksText));

        const auto beyond = gr::module::readModuleMetadata(directory.write("beyond.wasm", header + "\x0b"s + leb128(dataContent.size() + 1000UZ) + dataContent));
        expect(!beyond.has_value() && beyond.error().message.contains("beyond.wasm")) << "a section size beyond the file";

        const auto longLeb = gr::module::readModuleMetadata(directory.write("leb.wasm", header + "\x0b\x80\x80\x80\x80\x80\x01"s + dataContent));
        expect(!longLeb.has_value() && longLeb.error().message.contains("leb.wasm")) << "a section size of six LEB128 bytes";

        const auto noModule = gr::module::readModuleMetadata(directory.write("noModule.wasm", header + "\x0b"s + leb128(1UZ) + "x"));
        expect(!noModule.has_value() && noModule.error().message.contains("no metadata frame"));
    };

    "a header and fragments in any order read as one document with the fragments sorted"_test = [] {
        const std::string wasmHeader = "\0asm\x01\x00\x00\x00"s;
        const auto        wasmImage  = [&](std::string_view content) { return wasmHeader + "\x0b"s + leb128(content.size()) + std::string(content); };
        const std::string headerText = "module: joined\nblocks:\n";
        const std::string first      = "  - family: \"a\"\n";
        const std::string second     = "  - family: \"b\"\n";
        const std::string third      = "  - instances_of: \"a\"\n";
        TempDirectory     directory("metadata");
        const auto        joinedFrom = [&](std::string_view name, std::string_view content) { return gr::module::readModuleMetadata(directory.write(name, wasmImage(content))); };

        const auto result = joinedFrom("joined.wasm", frameOf(third, kFactsMagic) + std::string(9UZ, '\x55') + frameOf(headerText) + frameOf(second, kFactsMagic) + frameOf(first, kFactsMagic));
        expect(fatal(result.has_value())) << [&] { return result ? std::string() : result.error().message; };
        expect(eq(*result, headerText + first + second + third)) << "byte-wise order of the fragments, whatever the link order";

        const auto noHeader = joinedFrom("noHeader.wasm", frameOf(first, kFactsMagic) + frameOf(second, kFactsMagic));
        expect(!noHeader.has_value() && noHeader.error().message.contains("no metadata frame") && noHeader.error().message.contains("noHeader.wasm")) << "fragments alone are no plugin file";

        const auto twoHeaders = joinedFrom("twoHeaders.wasm", frameOf(headerText) + frameOf(first, kFactsMagic) + frameOf(headerText));
        expect(!twoHeaders.has_value() && twoHeaders.error().message.contains("more than one module header frame"));

        const std::string big(600UZ * 1024UZ, 'x');
        const auto        tooLarge = joinedFrom("tooLarge.wasm", frameOf(headerText) + frameOf(big, kFactsMagic) + frameOf(big, kFactsMagic));
        expect(!tooLarge.has_value() && tooLarge.error().message.contains(std::to_string(kMaxMetadataSize))) << "each frame is below the cap, the sum is not";
    };

    "a family split over two units reads back as one family item and two instances items"_test = [] {
        std::string firstUnit;
        gr::module::appendFamilyFacts<Scaled<float>>(firstUnit, "qa::Scaled<float32>");
        gr::module::appendInstanceFacts<Scaled<float>, Scaled<float>>(firstUnit, std::array<std::string_view, 1>{"qa::Scaled<float32>"}, "qa::Scaled<float32>");
        std::string secondUnit;
        gr::module::appendInstanceFacts<Scaled<float>, Scaled<double>>(secondUnit, std::array<std::string_view, 1>{"qa::Scaled<float64>"}, "qa::Scaled<float32>");

        const std::string wasmHeader = "\0asm\x01\x00\x00\x00"s;
        const std::string content    = frameOf(secondUnit, kFactsMagic) + frameOf("module: split\nblocks:\n") + frameOf(firstUnit, kFactsMagic);
        TempDirectory     directory("metadata");
        const auto        result = gr::module::readModuleMetadata(directory.write("split.wasm", wasmHeader + "\x0b"s + leb128(content.size()) + content));
        expect(fatal(result.has_value())) << [&] { return result ? std::string() : result.error().message; };

        const gr::property_map document = parseDocument(*result);
        const auto             items    = mapsOf(fieldOf(document, "blocks"));
        expect(eq(std::ranges::count_if(items, [](const auto& item) { return item.contains("family"); }), 1));
        expect(eq(std::ranges::count_if(items, [](const auto& item) { return item.contains("instances_of"); }), 2));
        expect(instancesOf(document) == std::vector<std::string>{"qa::Scaled<float32>", "qa::Scaled<float64>"});
    };

    "two registration macros of one family name give two family items, each joined by its first instance to its own instances item"_test = [] {
        std::string macroA;
        gr::module::appendFamilyFacts<IconBlock>(macroA, "qa::Mixed<alpha>");
        gr::module::appendInstanceFacts<IconBlock, IconBlock>(macroA, std::array<std::string_view, 1>{"qa::Mixed<alpha>"}, "qa::Mixed<alpha>");
        std::string macroB;
        gr::module::appendFamilyFacts<Scaled<float>>(macroB, "qa::Mixed<beta>");
        gr::module::appendInstanceFacts<Scaled<float>, Scaled<float>, Scaled<double>>(macroB, std::array<std::string_view, 2>{"qa::Mixed<beta>", "qa::Mixed<gamma>"}, "qa::Mixed<beta>");
        expect(eq(macroA, "  - family: \"qa::Mixed\"\n    first: \"alpha\"\n    description: \"adds a \\\"constant\\\"\"\n"s + std::string(kPlusGlyphYaml) +
                              "\n    shape: circle\n    inputs: [\"in\"]\n    outputs: [\"out\"]\n"
                              "  - instances_of: \"qa::Mixed\"\n    first: \"alpha\"\n    instances:\n      - name: \"alpha\"\n        signature: \"float32 -> float32\"\n"s));

        const std::string content = frameOf(macroB, kFactsMagic) + frameOf("module: mixed\nblocks:\n") + frameOf(macroA, kFactsMagic);
        TempDirectory     directory("metadata");
        const auto        result = readWasm(directory, "mixed.wasm", content);
        expect(fatal(result.has_value())) << [&] { return result ? std::string() : result.error().message; };
        const auto items = mapsOf(fieldOf(parseDocument(*result), "blocks"));

        std::vector<std::string> familyKeys;
        for (const gr::property_map& item : items) {
            if (item.contains("family")) {
                familyKeys.push_back(textOf(item, "family") + '|' + textOf(item, "first"));
            }
        }
        std::ranges::sort(familyKeys);
        expect(familyKeys == std::vector<std::string>{"qa::Mixed|alpha", "qa::Mixed|beta"});

        std::size_t nJoined = 0UZ;
        for (const gr::property_map& item : items) {
            if (!item.contains("instances_of")) {
                continue;
            }
            const auto owner = std::ranges::find_if(items, [&](const gr::property_map& candidate) { return candidate.contains("family") && textOf(candidate, "family") == textOf(item, "instances_of") && textOf(candidate, "first") == textOf(item, "first"); });
            expect(fatal(owner != items.end())) << textOf(item, "first");
            const std::vector<std::string> expectedInputs = textOf(item, "first") == "alpha" ? std::vector<std::string>{"in"} : std::vector<std::string>{"in[]"};
            expect(stringsOf(fieldOf(*owner, "inputs")) == expectedInputs) << "the family item of first " << textOf(item, "first");
            ++nJoined;
        }
        expect(eq(nJoined, 2UZ));
        expect(instancesOf(parseDocument(*result)) == std::vector<std::string>{"qa::Mixed<alpha>", "qa::Mixed<beta>", "qa::Mixed<gamma>"});
    };

    "an icon SVG holds only the elements, attributes and colours of the allowlist"_test = [] {
        static_assert(gr::isInertSvg("") && gr::isInertSvg(kPlusGlyph.view()) && gr::isInertSvg(kSquareOutline.view()) && gr::isInertSvg(R"(<svg viewBox="0 0 4 4"><circle r="1" fill="currentColor"/></svg>)"));
        static_assert(gr::isInertSvg(R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox="6 6 36 36" fill="none" stroke-width="2.4"><path d="M8 8h4" stroke="#1a73e8"/><path d="M9 9a1 1 0 1 0 2 0Z" fill="#d9480f" stroke="none" fill-rule="evenodd"/></svg>)"));
        static_assert(!gr::isInertSvg("<path d=\"M0 0\"/>") && !gr::isInertSvg("<svg></svg><svg></svg>") && !gr::isInertSvg("<svg><text>+</text></svg>") && !gr::isInertSvg("<svg><script/></svg>"));
        static_assert(!gr::isInertSvg("<svg><foreignObject/></svg>") && !gr::isInertSvg(R"(<svg><use href="#a"/></svg>)") && !gr::isInertSvg(R"svg(<svg onload="f()"></svg>)svg"));
        static_assert(!gr::isInertSvg("<svg><style>path{fill:red}</style></svg>") && !gr::isInertSvg(R"svg(<svg><path fill="url(#g)"/></svg>)svg") && !gr::isInertSvg(R"(<svg><path fill="red"/></svg>)"));
        static_assert(!gr::isInertSvg(R"(<svg><path style="fill:red"/></svg>)") && !gr::isInertSvg(R"(<svg><image width="1"/></svg>)") && !gr::isInertSvg(R"(<svg><a><path/></a></svg>)"));
        static_assert(!gr::isInertSvg("<svg><!-- a --></svg>") && !gr::isInertSvg(R"(<svg id="glyph"></svg>)") && !gr::isInertSvg(R"(<svg><path d="M0 0" d2="1"/></svg>)") && !gr::isInertSvg(R"(<svg><path d="M0 0"stroke="none"/></svg>)"));
        static_assert(!gr::isInertSvg("<svg><path d=\"M0 0\"></svg>") && !gr::isInertSvg("<svg>&amp;</svg>") && !gr::isInertSvg(R"(<svg><animate attributeName="d"/></svg>)"));
        static_assert(!gr::isInertSvg("<svg><g></path></svg>") && !gr::isInertSvg("<svg><g></svg></g>") && gr::isInertSvg("<svg><g><g></g></g></svg>"), "each element is closed by its own name");
        static_assert(gr::isInertSvg(gr::glyph::kPython.view()), "the longest glyph GR4 ships, within the constexpr step limits of Clang and AdaptiveCpp");
        static_assert(gr::isBlockOutline(gr::BlockShape::diamond) && gr::isBlockOutline(kSquareOutline) && !gr::isBlockOutline(gr::meta::fixed_string("")));
        static_assert(gr::isSquareGlyph("") && gr::isSquareGlyph(kPlusGlyph.view()) && !gr::isSquareGlyph(R"(<svg viewBox="0 0 48 48"><g viewBox="6 6 36 36"/></svg>)"));

        const std::string atTheLimit = std::format("<svg>{}</svg>", std::string(gr::kMaxIconSvgBytes - 11UZ, ' '));
        expect(eq(atTheLimit.size(), gr::kMaxIconSvgBytes) && gr::isInertSvg(atTheLimit) && !gr::isInertSvg(atTheLimit.substr(0UZ, 5UZ) + " " + atTheLimit.substr(5UZ))) << "at most kMaxIconSvgBytes";
    };

    "every glyph GR4 ships passes the allowlist and is drawn in the square box"_test = [] {
        for (const std::string_view glyph : {gr::glyph::kAbsolute.view(), gr::glyph::kAllPass.view(), gr::glyph::kAmDemodulator.view(), gr::glyph::kAmModulator.view(), gr::glyph::kAnd.view(), gr::glyph::kAngle.view(), gr::glyph::kAntenna.view(), gr::glyph::kAntennaRx.view(), gr::glyph::kAntennaTx.view(), gr::glyph::kArgmax.view(), gr::glyph::kAutomaticGainControl.view(), gr::glyph::kAverage.view(), gr::glyph::kAverageSquare.view(), gr::glyph::kBandPass.view(), gr::glyph::kBandStop.view(), gr::glyph::kChannelizer.view(), gr::glyph::kClock.view(), gr::glyph::kCompare.view(), gr::glyph::kConjugate.view(), gr::glyph::kConjugateProduct.view(), gr::glyph::kConstant.view(), gr::glyph::kConstellation.view(), gr::glyph::kConvert.view(), gr::glyph::kConvolution.view(), gr::glyph::kCopy.view(), gr::glyph::kCorrelation.view(), gr::glyph::kCostasLoop.view(), gr::glyph::kCounter.view(), gr::glyph::kCrossSpectralMatrix.view(), gr::glyph::kCrossbar.view(), gr::glyph::kDeemphasis.view(), gr::glyph::kDeinterleave.view(), gr::glyph::kDelayEstimate.view(), gr::glyph::kDelayFractional.view(), gr::glyph::kDelaySamples.view(), gr::glyph::kDelta.view(), gr::glyph::kDivide.view(), gr::glyph::kDownsample.view(), gr::glyph::kEqual.view(), gr::glyph::kEventStatistics.view(), gr::glyph::kFir.view(), gr::glyph::kFmDemodulator.view(), gr::glyph::kFmModulator.view(), gr::glyph::kFourier.view(), gr::glyph::kFrequency.view(), gr::glyph::kFrequencyEstimate.view(), gr::glyph::kFrequencyTranslation.view(), gr::glyph::kFunction.view(), gr::glyph::kGnss.view(), gr::glyph::kHighPass.view(), gr::glyph::kHilbert.view(), gr::glyph::kHistogram.view(), gr::glyph::kHttp.view(), gr::glyph::kHttps.view(), gr::glyph::kHysteresis.view(), gr::glyph::kIir.view(), gr::glyph::kImag.view(), gr::glyph::kIntegral.view(), gr::glyph::kInterleave.view(), gr::glyph::kInverseFourier.view(), gr::glyph::kInverseStft.view(), gr::glyph::kIqDemodulator.view(), gr::glyph::kLimiter.view(), gr::glyph::kLog10.view(),
                 gr::glyph::kLowPass.view(), gr::glyph::kMagPhaseToComplex.view(), gr::glyph::kMagnitudeNormalise.view(), gr::glyph::kMagnitudeSquared.view(), gr::glyph::kManchester.view(), gr::glyph::kMatrix.view(), gr::glyph::kMaximum.view(), gr::glyph::kMerge.view(), gr::glyph::kMicrophone.view(), gr::glyph::kMinimum.view(), gr::glyph::kMinus.view(), gr::glyph::kMixer.view(), gr::glyph::kMultiChannelRecorder.view(), gr::glyph::kMultiplyByMatrix.view(), gr::glyph::kNeuralNetwork.view(), gr::glyph::kNoise.view(), gr::glyph::kNot.view(), gr::glyph::kNull.view(), gr::glyph::kOr.view(), gr::glyph::kPattern.view(), gr::glyph::kPeak.view(), gr::glyph::kPeriod.view(), gr::glyph::kPhase.view(), gr::glyph::kPhaseUnwrap.view(), gr::glyph::kPlus.view(), gr::glyph::kPmDemodulator.view(), gr::glyph::kPmModulator.view(), gr::glyph::kPower.view(), gr::glyph::kPowerFactor.view(), gr::glyph::kPowerMetrics.view(), gr::glyph::kPreemphasis.view(), gr::glyph::kProduct.view(), gr::glyph::kPulse.view(), gr::glyph::kPython.view(), gr::glyph::kRaisedCosine.view(), gr::glyph::kRds.view(), gr::glyph::kReal.view(), gr::glyph::kRealImagToComplex.view(), gr::glyph::kRepackBits.view(), gr::glyph::kResample.view(), gr::glyph::kResampleArbitrary.view(), gr::glyph::kResampleDrift.view(), gr::glyph::kResampleRational.view(), gr::glyph::kRisingEdge.view(), gr::glyph::kRotator.view(), gr::glyph::kSignalGenerator.view(), gr::glyph::kSine.view(), gr::glyph::kSinglePulse.view(), gr::glyph::kSpeaker.view(), gr::glyph::kSpeechShapedNoise.view(), gr::glyph::kSplit.view(), gr::glyph::kSquare.view(), gr::glyph::kSquareRoot.view(), gr::glyph::kStdDev.view(), gr::glyph::kStereoDecoder.view(), gr::glyph::kStft.view(), gr::glyph::kSum.view(), gr::glyph::kSwitch.view(), gr::glyph::kSync.view(), gr::glyph::kSynthesizer.view(), gr::glyph::kSystemUnbalance.view(), gr::glyph::kTag.view(), gr::glyph::kTensorMerge.view(), gr::glyph::kTensorSplit.view(), gr::glyph::kTestSpectrum.view(), gr::glyph::kTimeDelay.view(),
                 gr::glyph::kTimes.view(), gr::glyph::kToDevice.view(), gr::glyph::kToHost.view(), gr::glyph::kUncertainty.view(), gr::glyph::kUnequal.view(), gr::glyph::kUnitDelay.view(), gr::glyph::kUpsample.view(), gr::glyph::kVariable.view(), gr::glyph::kVariance.view(), gr::glyph::kWave.view(), gr::glyph::kXor.view(), gr::glyph::kZeroOrderHold.view()}) {
            expect(gr::isInertSvg(glyph) && gr::isSquareGlyph(glyph) && !glyph.empty()) << glyph;
        }
    };

    "compressed frames made by gzip -9 from a hand-written text read back as that text"_test = [] {
        // `gzip -9 -n` of kHeaderText and kFragmentText
        constexpr std::array<std::uint8_t, 61>  kHeaderGzip{0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xcb, 0xcd, 0x4f, 0x29, 0xcd, 0x49, 0xb5, 0x52, 0x48, 0xaf, 0xd2, 0x2d, 0x28, 0xca, 0x4f, 0x4a, 0xe5, 0x2a, 0xc8, 0x49, 0x2c, 0x49, 0xcb, 0x2f, 0xca, 0xb5, 0x52, 0xc8, 0xc9, 0xcc, 0x2b, 0xad, 0xe0, 0x4a, 0xca, 0xc9, 0x4f, 0xce, 0x2e, 0xb6, 0xe2, 0x02, 0x00, 0x74, 0x44, 0x1a, 0x34, 0x29, 0x00, 0x00, 0x00};
        constexpr std::array<std::uint8_t, 122> kFragmentGzip{0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0x53, 0x50, 0xd0, 0x55, 0x48, 0x4b, 0xcc, 0xcd, 0xcc, 0xa9, 0xb4, 0x52, 0x50, 0x2a, 0x28, 0xca, 0x4f, 0x4a, 0x55, 0xe2, 0x52, 0x00, 0x82, 0x94, 0xd4, 0xe2, 0xe4, 0xa2, 0xcc, 0x82, 0x92, 0xcc, 0xfc, 0x3c, 0xa0, 0x44, 0xa2, 0x02, 0x58, 0x4a, 0x47, 0x01, 0x9d, 0x01, 0x51, 0x9c, 0x99, 0x57, 0x50, 0x5a, 0x52, 0x6c, 0xa5, 0x10, 0xad, 0x94, 0x96, 0x93, 0x9f, 0x58, 0x62, 0x6c, 0xa4, 0x14, 0x0b, 0x16, 0xcf, 0x2f, 0x2d, 0xc1, 0x26, 0xa1, 0x0b, 0xd4, 0x50, 0x5c, 0x92, 0x98, 0x97, 0x9c, 0x5a, 0x1c, 0x9f, 0x9f, 0x86, 0x6a, 0x2f, 0x5c, 0xc6, 0x0a, 0xcc, 0x05, 0x29, 0xce, 0x4b, 0xcc, 0x4d, 0x05, 0x2a, 0x82, 0x99, 0xc0, 0x05, 0x00, 0xf9, 0xd8, 0x71, 0x72, 0xb3, 0x00, 0x00, 0x00};
        constexpr std::string_view              kHeaderText   = "module: gz-probe\nplatform: linux\nblocks:\n";
        constexpr std::string_view              kFragmentText = "  - family: \"probe\"\n    description: \"a probe, a probe, a probe\"\n    inputs: [\"float32\"]\n    outputs: [\"float32\"]\n  - instances_of: \"probe\"\n    instances:\n      - name: \"float32\"\n";
        const auto                              bytesOf       = [](const auto& array) { return std::string(reinterpret_cast<const char*>(array.data()), array.size()); };

        const std::string image = frameOf(bytesOf(kFragmentGzip), kFactsCompressedMagic) + frameOf(bytesOf(kHeaderGzip), kMetadataCompressedMagic);
        TempDirectory     directory("metadata");
        const auto        result = readWasm(directory, "compressed.wasm", image);
        expect(fatal(result.has_value())) << [&] { return result ? std::string() : result.error().message; };
        expect(eq(*result, std::string(kHeaderText) + std::string(kFragmentText)));

        std::string trailerLies = bytesOf(kFragmentGzip);
        trailerLies[trailerLies.size() - 4UZ] ^= 0x01; // ISIZE
        const auto lying = readWasm(directory, "lying.wasm", frameOf(bytesOf(kHeaderGzip), kMetadataCompressedMagic) + frameOf(trailerLies, kFactsCompressedMagic));
        expect(!lying.has_value() && lying.error().message.contains("does not inflate")) << "a damaged gzip trailer";
    };

    "a compressed frame that inflates beyond the cap and a mix of encodings are refused"_test = [] {
        const auto compressed = [](std::string_view text) {
            const auto packed = gr::compression::compress(std::as_bytes(std::span(text)));
            expect(fatal(packed.has_value()));
            return std::string(reinterpret_cast<const char*>(packed->data()), packed->size());
        };
        const std::string headerText = "module: bomb\nblocks:\n";
        const std::string zeros(600UZ * 1024UZ, '\0');
        const std::string packedZeros = compressed(zeros);
        expect(fatal(packedZeros.size() < 4096UZ)) << "a small frame that expands a hundredfold";

        TempDirectory directory("metadata");
        const auto    cap           = std::to_string(kMaxMetadataSize);
        const auto    expectRefused = [&](std::string_view name, std::string_view image, std::string_view reason) {
            const auto result = readWasm(directory, name, image);
            expect(!result.has_value()) << name;
            if (!result) {
                expect(result.error().message.contains(reason)) << name << ": " << result.error().message;
            }
        };
        expectRefused("single.wasm", frameOf(compressed(std::string(kMaxMetadataSize + 1UZ, '\0')), kMetadataCompressedMagic), cap);
        expectRefused("sum.wasm", frameOf(compressed(headerText), kMetadataCompressedMagic) + frameOf(packedZeros, kFactsCompressedMagic) + frameOf(packedZeros, kFactsCompressedMagic), cap);
        expectRefused("plainHeader.wasm", frameOf(headerText) + frameOf(compressed("  - family: \"a\"\n"), kFactsCompressedMagic), "plain and compressed");
        expectRefused("plainFragment.wasm", frameOf(compressed(headerText), kMetadataCompressedMagic) + frameOf("  - family: \"a\"\n", kFactsMagic), "plain and compressed");
        expectRefused("garbage.wasm", frameOf("this is no gzip member", kMetadataCompressedMagic), "does not inflate");
    };

#ifdef __EMSCRIPTEN__
    "the side module of a real plugin carries its metadata in the data section"_test = [] {
        const auto metadata = gr::module::readModuleMetadata(gr::testing::pluginPath("GoodBasePlugin"));
        expect(fatal(metadata.has_value())) << [&] { return metadata ? std::string() : metadata.error().message; };
        const gr::property_map document = parseDocument(*metadata);
        expect(eq(textOf(document, "module"), "gr-test-goodbase"s));
        expect(eq(textOf(document, "platform"), "wasm32-emscripten"s));
        expect(instancesOf(document) == std::vector<std::string>(kGoodBaseInstances.begin(), kGoodBaseInstances.end()));
    };
#endif
};

int main() {
    boost::ut::suite<"module metadata">{moduleMetadataTests};
    return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0;
}
