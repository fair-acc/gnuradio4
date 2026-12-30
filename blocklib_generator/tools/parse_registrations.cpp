/// parse_registrations.cpp
/// ---------------------------------------------------------------------------
/// This parser scans a single .hpp for lines containing:
///
///   GR_REGISTER_BLOCK("OptionalQuotedName", MyTemplate, (paramPack?), [ expansions ]...)
///   GR_REGISTER_SCHEDULER(...) and GR_REGISTER_SUBGRAPH(...) with the same arguments
///
/// for example:
///   GR_REGISTER_BLOCK("MyBlockName", gr::basic::Block1, ([T], [U]), [ float, double ], [int])
///   GR_REGISTER_BLOCK(gr::basic::Block0)
///   GR_REGISTER_BLOCK("blockN.hpp", gr::basic::BlockN, ([T],[U],3UZ,SomeAlgo<[T]>), [ short, int], [double])
///
/// * each GR_REGISTER_* macro must be on a single line (no multi-line support).
/// * GR_BLOCK_GRAPH(type, role, "file.grc") attaches the file to every GR_REGISTER_BLOCK of that type in this header: one unit `#embed`s and gzips it, the others declare the table.
///
/// Usage:
///   parse_registrations <headerFile.hpp> <outputDir> --module <cid> [--split | -s] [--split-batch <n>] [--compress]
///   e.g. parse_registrations block0.hpp build/generated --module gr_basic
///        parse_registrations blockN.hpp build/generated --module gr_basic --split
/// * default: each macro line => one .cpp file holding one `gr_module_<cid>_unit_<stem>_<macro>[_<batch>]` instance table.
/// * --split (-s): cartesian expansion -> each batch of block-type combinations generates its own .cpp.
/// * --module <cid>: the module id as a C identifier, part of every generated symbol name.
/// * each unit ends with a `.gr4meta` fragment frame holding the facts of its instances (`appendFamilyFacts` in the unit of the macro's first instance, `appendInstanceFacts` in every unit),
///   compiled under `GR4_DYNAMIC_MODULES && !EMBEDDED`: the units are shared by `…Shared`, `…Static` and `…Plugin`, and only a plugin file adds the header frame that makes them readable.
///   the facts are written once per registration macro, not once per family: every batch passes the macro's first instance name, which with the family name is the key joining its items.
/// * a GR_REGISTER_SCHEDULER or GR_REGISTER_SUBGRAPH macro writes no unit, but `<stem>_<macro>_<scheduler|subgraph>_entries|checks|names.hpp.in`:
///   the entries of the module's flat table, the `static_assert` that the types are of that kind, and the `appendFamilyFacts`/`appendInstanceFacts` lines.

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

enum class RegistrationKind { block, scheduler, subgraph };

struct Marker {
    RegistrationKind kind;
    std::string_view macroName;
    std::string_view fragmentWord; // `<stem>_<macro>_<fragmentWord>_entries.hpp.in` of a flat-table marker
    std::string_view kindConcept;  // of the types it registers
    std::string_view kindMessage;  // of the `static_assert` that checks them
};

constexpr std::array kMarkers{
    Marker{RegistrationKind::block, "GR_REGISTER_BLOCK", "", "", "GR_REGISTER_BLOCK on a scheduler or sub-graph type: use GR_REGISTER_SCHEDULER or GR_REGISTER_SUBGRAPH"},
    Marker{RegistrationKind::scheduler, "GR_REGISTER_SCHEDULER", "scheduler", "gr::module::SchedulerLike", "GR_REGISTER_SCHEDULER on a type that is no scheduler"},
    Marker{RegistrationKind::subgraph, "GR_REGISTER_SUBGRAPH", "subgraph", "gr::module::SubGraphLike", "GR_REGISTER_SUBGRAPH on a type that is no sub-graph"},
};

constexpr std::string_view kGraphMacro = "GR_BLOCK_GRAPH";

namespace detail {

[[nodiscard]] constexpr std::string_view trim(std::string_view sv) noexcept {
    constexpr static auto is_space = [](unsigned char c) constexpr { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; };
    constexpr static auto notSpace = [](char c) constexpr { return !is_space(c); };

    const auto first = std::ranges::find_if(sv, notSpace);
    if (first == sv.end()) {
        return {};
    }
    const auto last = std::ranges::find_if(sv.rbegin(), sv.rend(), notSpace).base();
    return sv.substr(static_cast<std::size_t>(first - sv.begin()), static_cast<std::size_t>(last - first));
}

constexpr std::expected<std::vector<std::string_view>, std::string> splitTopLevelCommaSeparatedValues(std::string_view input) {
    std::vector<std::string_view> tokens;
    std::vector<char>             bracketStack;
    std::size_t                   start = 0;

    input = trim(input);
    for (std::size_t i = 0; i < input.size(); ++i) {
        char c = input[i];
        if (c == '(' || c == '[') {
            bracketStack.push_back(c == '(' ? ')' : ']');
        } else if (c == ')' || c == ']') {
            if (bracketStack.empty() || bracketStack.back() != c) {
                return std::unexpected("mismatched bracket");
            }
            bracketStack.pop_back();
        } else if (c == ',' && bracketStack.empty()) {
            tokens.push_back(trim(input.substr(start, i - start)));
            start = i + 1;
        }
    }

    if (!bracketStack.empty()) {
        return std::unexpected("mismatched bracket");
    }

    tokens.push_back(trim(input.substr(start)));
    return tokens;
}

} // namespace detail

struct Options {
    std::filesystem::path headerPath;
    std::filesystem::path outDir;
    std::string           moduleCid;

    bool        expansionsSplit = false; // true: each block instantiation creates its own file
    std::size_t expansionsBatch = 1UZ;   // instantiations per generated file when splitting
    bool        compressFacts   = false; // true: the facts fragment of a unit is one gzip member (`GR4_COMPRESS_MODULE_METADATA`)

    Options(int argc, char** argv) {
        headerPath = argv[1];
        outDir     = argv[2];
        for (int index = 3; index < argc; index++) {
            if ((std::strcmp(argv[index], "--split") == 0) || (std::strcmp(argv[index], "-s") == 0)) {
                expansionsSplit = true;
            } else if (std::strcmp(argv[index], "--compress") == 0) {
                compressFacts = true;
            } else if (argc > index + 1 && (std::strcmp(argv[index], "--split-batch") == 0)) {
                expansionsBatch = std::max(1UL, std::strtoul(argv[index + 1], nullptr, 10));
            } else if (argc > index + 1 && (std::strcmp(argv[index], "--module") == 0)) {
                moduleCid = argv[index + 1];
            }
        }
    }
};

struct RegisterBlock {
    std::string_view                           baseName;     // e.g. "MyBlock" if quoted
    std::string_view                           templateName; // e.g. "gr::basic::Block1"
    std::string_view                           paramPack;    // e.g. "([T], [U])"
    std::vector<std::vector<std::string_view>> expansions;   // e.g. [float, double], [int] => expansions = { {"float","double"}, {"int"} }
};

struct BlockGraph {
    std::string           type;
    std::string           role;
    std::filesystem::path file;
};

static std::expected<BlockGraph, std::string> parseBlockGraphMacro(std::string_view line, const std::filesystem::path& headerDirectory) {
    const std::size_t open  = line.find('(', line.find(kGraphMacro));
    const std::size_t close = line.rfind(')');
    if (open == std::string_view::npos || close == std::string_view::npos || close <= open) {
        return std::unexpected("expected GR_BLOCK_GRAPH(type, role, \"file\")");
    }
    const auto parts = detail::splitTopLevelCommaSeparatedValues(line.substr(open + 1, close - open - 1));
    if (!parts.has_value() || parts->size() != 3UZ || (*parts)[2].size() < 3UZ || !(*parts)[2].starts_with('"') || !(*parts)[2].ends_with('"')) {
        return std::unexpected("expected GR_BLOCK_GRAPH(type, role, \"file\")");
    }
    std::string_view role = (*parts)[1];
    if (const std::size_t scope = role.rfind("::"); scope != std::string_view::npos) {
        role.remove_prefix(scope + 2UZ);
    }
    const std::filesystem::path file = std::filesystem::absolute(headerDirectory / (*parts)[2].substr(1, (*parts)[2].size() - 2)).lexically_normal();
    std::error_code             error;
    if (const auto size = std::filesystem::file_size(file, error); error || size == 0U) {
        return std::unexpected(std::format("graph file '{}' is missing or empty", file.string()));
    }
    return BlockGraph{std::string((*parts)[0]), std::string(role), file};
}

std::ofstream openFile(std::string fileName) {
    std::cout << std::format("\t=> Generating file: '{}'\n", fileName);
    std::ofstream result(fileName);
    if (!result.is_open()) {
        throw std::format("Failed to open '{}' for writing", fileName);
    }
    return result;
}

static std::expected<RegisterBlock, std::string> parseRegisterBlockMacro(std::string_view line, std::string_view macroName) {
    auto macroPos = line.find(macroName);
    if (macroPos == std::string_view::npos) {
        return std::unexpected("no macro found on this line.");
    }

    std::size_t open = line.find('(', macroPos + macroName.size());
    if (open == std::string::npos) {
        return std::unexpected("missing '(' after macro");
    }
    std::size_t close = line.rfind(')');
    if ((close == std::string::npos) || (close <= open)) {
        return std::unexpected("missing ')' after macro");
    }

    std::string_view macroContent = detail::trim(line.substr(open + 1, close - open - 1));
    auto             exParts      = detail::splitTopLevelCommaSeparatedValues(macroContent);
    if (!exParts.has_value()) {
        return std::unexpected("erroneous or empty macro body?");
    }
    auto parts = exParts.value();

    RegisterBlock rb;
    std::size_t   idx = 0;

    // if first part is quoted => user-defined baseName
    if ((parts[idx].size() >= 2) && (parts[idx].front() == '"') && (parts[idx].back() == '"')) { // remove outer quotes
        rb.baseName = {parts[idx].data() + 1, parts[idx].size() - 2};
        idx++;
    }

    // parse template base name
    if (idx >= parts.size()) {
        return std::unexpected("missing templateName argument");
    }
    rb.templateName = detail::trim(parts[idx]);
    idx++;

    // parse template type/NTTP parameter list
    if (idx < parts.size()) {
        rb.paramPack = detail::trim(parts[idx]);
        idx++;
    }

    // remainder: parse specific template types [T] that need to be instantiated, e.g. "[ int, float, double, ], [ int, short], ..."
    for (; idx < parts.size(); idx++) {
        auto chunk = detail::trim(parts[idx]);
        if ((chunk.size() >= 2) && (chunk.front() == '[') && (chunk.back() == ']')) {
            chunk = detail::trim(chunk.substr(1, chunk.size() - 2));
        }
        auto exSub = detail::splitTopLevelCommaSeparatedValues(chunk);
        if (!exSub.has_value()) {
            return std::unexpected(std::format("couldn't parse '{}' error: {}", chunk, exSub.error()));
        }
        std::vector<std::string_view> sub = exSub.value();
        std::vector<std::string_view> group;
        group.reserve(sub.size());
        for (const auto& sv : sub) {
            auto val = detail::trim(sv);
            if (!val.empty()) {
                group.emplace_back(val);
            }
        }
        if (!group.empty()) {
            rb.expansions.push_back(std::move(group));
        }
    }

    return rb;
}

// cartesianProduct => expansions => combos
static std::vector<std::vector<std::string_view>> cartesianProduct(const std::vector<std::vector<std::string_view>>& groups) {
    if (groups.empty()) {
        return {{}};
    }
    std::vector<std::vector<std::string_view>> result{{}};
    for (auto& g : groups) {
        std::vector<std::vector<std::string_view>> temp;
        for (const auto& prefix : result) {
            for (auto& val : g) {
                auto row = prefix;
                row.push_back(val);
                temp.push_back(std::move(row));
            }
        }
        result = std::move(temp);
    }
    return result;
}

// replacePlaceholders => paramPack="([T],[U])" => expansions => "float,int"
static std::string replacePlaceholders(std::string param, const std::vector<std::string_view>& vars) {
    // remove leading '(' or ' ' and trailing ')' or ' '
    while (!param.empty() && ((param.front() == '(') || (param.front() == ' '))) {
        param.erase(param.begin());
    }
    while (!param.empty() && ((param.back() == ')') || (param.back() == ' '))) {
        param.pop_back();
    }

    constexpr std::array placeholders = {"[T]", "[U]", "[A]", "[B]", "[X]", "[Y]", "[Z]", "[S]"};
    for (int i = 0; (i < placeholders.size()) && (i < static_cast<int>(vars.size())); i++) {
        auto&       val = vars[i];
        auto        ph  = placeholders[i];
        std::size_t pos = 0;
        while ((pos = param.find(ph, pos)) != std::string::npos) {
            param.replace(pos, std::strlen(ph), val);
            pos += val.size();
        }
    }
    return param;
}

int main(int argc, char** argv) try {
    std::filesystem::path commandPath = argv[0];
    if (argc < 3) {
        std::cerr << std::format("Usage: {} <header.hpp> <outputDir> --module <cid> [--split | -s] [--split-batch <n>] [--compress]\n", commandPath.string());
        return 1;
    }

    Options options(argc, argv);
    if (options.moduleCid.empty()) {
        std::cerr << "error: --module <cid> is required.\n";
        return 1;
    }

    std::cout << std::format("parsing header: '{}' -> '{}'  split: {} \n", options.headerPath.string(), options.outDir.string(), options.expansionsSplit ? "Yes" : "No");

    if (!std::filesystem::exists(options.headerPath)) {
        std::cerr << std::format("error: file '{}' not found.\n", options.headerPath.string());
        return 1;
    }

    std::ifstream fin(options.headerPath);
    if (!fin.is_open()) {
        throw std::format("cannot open '{}' for writing", options.headerPath.string());
    }

    std::filesystem::create_directories(options.outDir);

    auto stem       = options.headerPath.stem().string();
    int  macroCount = 0UZ;
    int  fileCount  = 0UZ;

    std::vector<std::string> lines;
    for (std::string line; std::getline(fin, line);) {
        lines.push_back(std::move(line));
    }

    std::vector<BlockGraph> graphs;
    for (const std::string& line : lines) {
        const auto trimmed = detail::trim(line);
        if (trimmed.starts_with("//") || !trimmed.contains(kGraphMacro) || trimmed.starts_with("#define")) {
            continue;
        }
        auto graph = parseBlockGraphMacro(trimmed, options.headerPath.parent_path());
        if (!graph.has_value()) {
            throw std::format("{}: {}", options.headerPath.string(), graph.error());
        }
        graphs.push_back(std::move(*graph));
    }
    std::vector<std::string> definedGraphTypes;
    std::vector<std::string> attachedGraphTypes;

    std::size_t lineNum = 0UZ;
    for (const std::string& line : lines) {
        lineNum++;
        auto       trimmed = detail::trim(line);
        const auto marker  = std::ranges::find_if(kMarkers, [&trimmed](const Marker& candidate) { return trimmed.contains(candidate.macroName); });
        if (trimmed.empty() || trimmed.starts_with("//") || marker == kMarkers.end()) {
            continue;
        }

        std::cout << std::format("\tfound macro on line {}: '{}'\n", lineNum, trimmed);

        auto maybe = parseRegisterBlockMacro(trimmed, marker->macroName);
        if (!maybe) {
            std::cerr << std::format("\terror: parse failure in {}:{} => {}\n", options.headerPath.filename().string(), lineNum, maybe.error());
            continue;
        }
        auto& info = *maybe;

        const auto typeAndNameFor = [&info](const std::vector<std::string_view>& vars) {
            const auto        replaced     = replacePlaceholders(std::string(info.paramPack), vars);
            const std::string finalName    = (!info.baseName.empty() && !replaced.empty()) ? std::format("{}<{}>", info.baseName, replaced) : std::string(info.baseName);
            const std::string templateName = std::format("{}{}", info.templateName, replaced.empty() ? "" : std::format("<{}>", replaced));
            return std::pair{templateName, finalName};
        };
        std::vector<std::size_t> graphIndices;
        for (std::size_t i = 0UZ; marker->kind == RegistrationKind::block && i < graphs.size(); ++i) {
            if (graphs[i].type == info.templateName) {
                graphIndices.push_back(i);
            }
        }
        const std::string graphTable = graphIndices.empty() ? std::string{} : std::format("gr_module_{}_graphs_{}_{}", options.moduleCid, stem, graphIndices.front());
        const std::string graphArray = std::format("std::array<gr::module::GraphFacts, {}>", graphIndices.size());
        if (!graphTable.empty()) {
            attachedGraphTypes.emplace_back(info.templateName);
        }
        const auto entryFor = [&typeAndNameFor, &graphTable](const std::vector<std::string_view>& vars) {
            const auto [templateName, finalName] = typeAndNameFor(vars);
            const std::string facts              = graphTable.empty() ? std::string{} : std::format("gr::module::kTypeFacts<{}, {}>", templateName, graphTable);
            return std::format("gr::module::instanceEntry<{}, \"{}\">({})", templateName, finalName, facts);
        };
        // the declaration of the type's graph table, preceded in one unit by its definition
        const auto graphLines = [&]() {
            std::string declaration = std::format("[[gnu::visibility(\"hidden\")]] extern const {} {};\n", graphArray, graphTable);
            if (std::ranges::contains(definedGraphTypes, info.templateName)) {
                return declaration;
            }
            definedGraphTypes.emplace_back(info.templateName);
            std::string files;
            std::string table;
            for (const std::size_t i : graphIndices) {
                files += std::format("constexpr unsigned char kGraphFile{0}[] = {{\n#embed \"{1}\"\n}};\n"
                                     "constexpr auto          kGraphPacked{0} = gr::compression::gzip<std::bit_cast<std::array<std::byte, sizeof(kGraphFile{0})>>(kGraphFile{0}), gr::compression::CompressionLevel::fast>();\n",
                    i, graphs[i].file.generic_string());
                table += std::format("    gr::module::GraphFacts{{.role = gr::module::GraphRole::{}, .name = \"{}\", .gzipped = kGraphPacked{}}},\n", graphs[i].role, graphs[i].file.stem().string(), i);
            }
            return std::format("#include <bit>\n#include <gnuradio-4.0/Compression.hpp>\n"
                               "#if defined(__clang__)\n#pragma clang diagnostic push\n#pragma clang diagnostic ignored \"-Wc23-extensions\"\n#else\n#pragma GCC diagnostic push\n#pragma GCC diagnostic ignored \"-Wc++26-extensions\"\n#endif\n"
                               "namespace {{\n{}}} // namespace\n"
                               "#if defined(__clang__)\n#pragma clang diagnostic pop\n#else\n#pragma GCC diagnostic pop\n#endif\n"
                               "{}extern const {} {}{{\n{}}};\n",
                files, declaration, graphArray, graphTable, table);
        };

        const auto  combos = cartesianProduct(info.expansions);
        std::string entryLines;
        std::string kindChecks;
        for (const auto& combo : combos) {
            entryLines += std::format("    {},\n", entryFor(combo));
            kindChecks += std::format("{}{}<{}>", kindChecks.empty() ? "" : " && ", marker->kindConcept, typeAndNameFor(combo).first);
        }
        // the facts lines of the combos [batchBegin, batchEnd): the family item (first instance of the macro) and the item of these instances
        const auto factsLines = [&](std::size_t batchBegin, std::size_t batchEnd) {
            std::string names;
            std::string types;
            for (std::size_t comboIdx = batchBegin; comboIdx < batchEnd; ++comboIdx) {
                const auto [templateName, finalName] = typeAndNameFor(combos[comboIdx]);
                names += std::format("{}gr::module::instanceName<{}, \"{}\">()", names.empty() ? "" : ", ", templateName, finalName);
                types += std::format(", {}", templateName);
            }
            const auto [firstType, firstName] = typeAndNameFor(combos.front());
            const auto  firstRegisteredName   = std::format("gr::module::instanceName<{}, \"{}\">()", firstType, firstName);
            std::string lines;
            if (batchBegin == 0UZ) {
                lines += std::format("    gr::module::appendFamilyFacts<{}>(out, {});\n", firstType, firstRegisteredName);
            }
            return lines + std::format("    gr::module::appendInstanceFacts<{}{}>(out, std::array<std::string_view, {}>{{{}}}, {});\n", firstType, types, batchEnd - batchBegin, names, firstRegisteredName);
        };
        if (marker->kind != RegistrationKind::block) {
            const auto fragment = [&](std::string_view part) { return (options.outDir / std::format("{}_{}_{}_{}.hpp.in", stem, macroCount, marker->fragmentWord, part)).string(); };
            std::ofstream{fragment("entries")} << entryLines;
            std::ofstream{fragment("checks")} << std::format("static_assert({}, \"{}\");\n", kindChecks, marker->kindMessage);
            std::ofstream{fragment("names")} << factsLines(0UZ, combos.size());
            fileCount += 3;
            macroCount++;
            std::cout << std::endl;
            continue;
        }
        // one unit per macro, or per batch of expansions when splitting
        const std::size_t batchSize = options.expansionsSplit ? options.expansionsBatch : combos.size();
        for (std::size_t batchStart = 0UZ, batchIdx = 0UZ; batchStart < combos.size(); batchStart += batchSize, ++batchIdx) {
            const auto        unitSuffix  = options.expansionsSplit ? std::format("{}_{}_{}", stem, macroCount, batchIdx) : std::format("{}_{}", stem, macroCount);
            const auto        unitSymbol  = std::format("gr_module_{}_unit_{}", options.moduleCid, unitSuffix);
            const std::size_t batchEnd    = std::min(batchStart + batchSize, combos.size());
            const auto        arrayType   = std::format("std::array<gr::module::InstanceEntry, {}>", batchEnd - batchStart);
            const auto        outFileBase = (options.outDir / unitSuffix).string();

            std::ofstream unit = openFile(outFileBase + ".cpp");
            unit << std::format("// auto-generated by {}, do not edit.\n", commandPath.string());
            unit << std::format("#include <array>\n#include <gnuradio-4.0/ModuleDescriptor.hpp>\n#include \"{0}\" // for details: {0}:{1}\n\n", options.headerPath.string(), lineNum);
            if (!graphTable.empty()) {
                unit << graphLines();
            }
            unit << std::format("[[gnu::visibility(\"hidden\")]] extern const {} {}{{\n", arrayType, unitSymbol);
            for (std::size_t comboIdx = batchStart; comboIdx < batchEnd; ++comboIdx) {
                unit << std::format("    {},\n", entryFor(combos[comboIdx]));
            }
            unit << "};\n";
            std::string notBlock;
            for (std::size_t comboIdx = batchStart; comboIdx < batchEnd; ++comboIdx) {
                const std::string type = typeAndNameFor(combos[comboIdx]).first;
                notBlock += std::format("{}gr::module::SchedulerLike<{}> || gr::module::SubGraphLike<{}>", notBlock.empty() ? "" : " || ", type, type);
            }
            unit << std::format("static_assert(!({}), \"{}\");\n", notBlock, marker->kindMessage);
            const std::string_view compressionInclude = options.compressFacts ? "#include <gnuradio-4.0/Compression.hpp>\n" : "";
            const std::string_view factsFrame         = options.compressFacts ? R"frame(constexpr auto kFactsText   = gr::module::payloadBytes<kFactsSize>(factsYaml());
constexpr auto kFactsPacked = gr::compression::gzip<kFactsText, gr::compression::CompressionLevel::best>();
[[gnu::section(".gr4meta"), gnu::used, gnu::retain]] constexpr gr::module::MetadataFrame<kFactsPacked.size()> kFacts{.magic = gr::module::kFactsCompressedMagic, .payload = kFactsPacked};
)frame"
                                                                              : R"frame([[gnu::section(".gr4meta"), gnu::used, gnu::retain]] constexpr gr::module::MetadataFrame<kFactsSize> kFacts{.magic = gr::module::kFactsMagic, .payload = gr::module::payloadBytes<kFactsSize>(factsYaml())};
)frame";
            unit << std::format(R"fragment(
#if defined(GR4_DYNAMIC_MODULES) && !defined(EMBEDDED)
#include <gnuradio-4.0/ModuleMetadata.hpp>
{}namespace {{
constexpr std::string factsYaml() {{
    std::string out;
{}    return out;
}}
constexpr std::size_t kFactsSize = factsYaml().size();
static_assert(kFactsSize <= gr::module::kMaxMetadataSize, "the facts of this unit exceed gr::module::kMaxMetadataSize");
{}}} // namespace
#endif
)fragment",
                compressionInclude, factsLines(batchStart, batchEnd), factsFrame);

            std::ofstream{outFileBase + "_declarations.hpp.in"} << std::format("[[gnu::visibility(\"hidden\")]] extern const {} {};\n", arrayType, unitSymbol);
            std::ofstream{outFileBase + "_spans.hpp.in"} << std::format("std::span<const gr::module::InstanceEntry>{{{}}},\n", unitSymbol);
            fileCount++;
        }

        macroCount++;
        std::cout << std::endl;
    }

    if (const auto unused = std::ranges::find_if(graphs, [&attachedGraphTypes](const BlockGraph& graph) { return !std::ranges::contains(attachedGraphTypes, graph.type); }); unused != graphs.end()) {
        throw std::format("{}: GR_BLOCK_GRAPH names '{}', which no GR_REGISTER_BLOCK of this header registers", options.headerPath.string(), unused->type);
    }

    std::cout << std::format("parse_registrations: Wrote {} file(s) for {} macro definition(s).\n", fileCount, macroCount);
    return 0;
} catch (const std::string& error) {
    std::cerr << "ERROR: " << error << '\n';
    return EXIT_FAILURE;
}
