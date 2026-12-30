#include <boost/ut.hpp>

#include <algorithm>
#include <filesystem>
#include <format>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gnuradio-4.0/ModuleMetadata.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>
#include <gnuradio-4.0/SharedLibrary.hpp>
#include <gnuradio-4.0/YamlPmt.hpp>

using gr::pmt::Value;

const boost::ut::suite<"in-tree plugins"> tests = [] {
    using namespace boost::ut;

    "the metadata of every plugin file the build produced names what its attached descriptor registers"_test = [] {
        std::vector<std::filesystem::path> plugins;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(GR4_BLOCKS_BINARY_DIR)) {
            if (entry.is_regular_file() && gr::detail::isPluginFileExtension(entry.path()) && entry.path().stem().string().ends_with("Plugin")) {
                plugins.push_back(entry.path());
            }
        }
        expect(fatal(!plugins.empty())) << "no plugin file below " << GR4_BLOCKS_BINARY_DIR;

        const auto textOf = [](const gr::property_map& map, std::string_view key) {
            const auto it = map.find(key);
            return it == map.cend() ? std::string{} : Value((*it).second).value_or(std::string{});
        };
        const auto itemsOf = [](const gr::property_map& map, std::string_view key) {
            std::vector<gr::property_map> items;
            const auto                    it = map.find(key);
            if (it == map.cend()) {
                return items;
            }
            const Value list((*it).second);
            if (const auto view = list.get_if<gr::TensorView<Value>>()) {
                const gr::Tensor<Value> owned = view->owned();
                for (const Value& element : owned) {
                    if (const auto item = element.get_if<gr::property_map>()) {
                        items.push_back(item->owned());
                    }
                }
            }
            return items;
        };

        for (const std::filesystem::path& plugin : plugins) {
            const auto metadata = gr::module::readModuleMetadata(plugin);
            expect(metadata.has_value()) << plugin.string() << ": " << [&] { return metadata ? std::string() : metadata.error().message; }();
            if (!metadata) {
                continue;
            }
            expect(le(metadata->size(), gr::module::kMaxMetadataSize)) << plugin.string();
            const auto document = gr::pmt::yaml::deserialize(*metadata);
            expect(document.has_value()) << plugin.string() << ": " << [&] { return document ? std::string() : document.error().message; }();

            gr::BlockRegistry registry;
            const auto        attached = gr::module::attachFile(registry, plugin);
            expect(attached.has_value()) << plugin.string() << ": " << [&] { return attached ? std::string() : attached.error().message; }();
            if (!document || !attached) {
                continue;
            }
            const auto snapshot = registry.snapshot();
            auto       modules  = snapshot.modules();
            expect(fatal(std::ranges::distance(modules) == 1)) << plugin.string() << " attaches exactly one module";
            const gr::module::Descriptor& descriptor = *(*modules.begin()).descriptor;
            expect(eq(textOf(*document, "module"), std::string(descriptor.moduleId))) << plugin.string();
            expect(eq(textOf(*document, "version"), std::string(descriptor.version))) << plugin.string();

            std::vector<std::string> registered;
            const auto               addName = [&registered](const gr::module::InstanceEntry& entry) { registered.emplace_back(entry.name); };
            std::ranges::for_each(snapshot.blocks(), addName);
            std::ranges::for_each(snapshot.schedulers(), addName);
            std::ranges::for_each(snapshot.subgraphs(), addName);

            std::vector<std::string>                                   announced;
            std::map<std::pair<std::string, std::string>, std::size_t> nFamilyItems;
            std::vector<gr::property_map>                              blocks;
            for (const std::string_view list : {"blocks", "schedulers", "subgraphs"}) {
                std::ranges::move(itemsOf(*document, list), std::back_inserter(blocks));
            }
            for (const gr::property_map& item : blocks) {
                if (item.contains("family")) {
                    ++nFamilyItems[{textOf(item, "family"), textOf(item, "first")}];
                }
            }
            for (const gr::property_map& item : blocks) {
                if (!item.contains("instances_of")) {
                    continue;
                }
                const std::string family = textOf(item, "instances_of");
                for (const gr::property_map& instance : itemsOf(item, "instances")) {
                    const std::string name = textOf(instance, "name");
                    announced.push_back(name.empty() ? family : family + '<' + name + '>');
                }
                expect(eq(nFamilyItems[{family, textOf(item, "first")}], 1UZ)) << plugin.string() << ": " << family << " first " << textOf(item, "first");
            }
            std::ranges::sort(registered);
            std::ranges::sort(announced);
            announced.erase(std::ranges::unique(announced).begin(), announced.end());
            expect(announced == registered) << plugin.string() << ": the names of the instances_of items equal the entries of the descriptor";
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
