#include <array>
#include <span>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/PluginLoader.hpp>

#include <boost/ut.hpp>

namespace gr::testing {

template<typename TBlock, meta::fixed_string Name, meta::fixed_string Id, meta::fixed_string Version>
struct SingleBlockModule {
    static constexpr std::array<module::InstanceEntry, 1>                  kEntries{module::instanceEntry<TBlock, Name>()};
    static constexpr std::array<std::span<const module::InstanceEntry>, 1> kUnits{std::span<const module::InstanceEntry>{kEntries}};
    static constexpr module::Tables                                        kTables{kUnits, {}};
    static constexpr module::Descriptor                                    kDescriptor = module::makeDescriptor(Id.c_str(), Version.c_str(), "LGPL-3.0-or-later", kTables);
};

} // namespace gr::testing

#ifndef __EMSCRIPTEN__
using paths = std::vector<std::string>;

struct TestContext {
    gr::BlockRegistry registry;
    std::size_t       nRefusedModules;
    gr::PluginLoader  loader;

    template<typename... Args>
    TestContext(std::vector<std::string> pluginPaths, Args*... args) : nRefusedModules((args(registry) + ... + 0UZ)), loader(registry, std::move(pluginPaths)) {}
};
#endif
