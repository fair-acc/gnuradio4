#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>

#include <algorithm>
#include <cassert>
#include <print>
#include <string>
#include <vector>

// This tests automatic loading of .so files that are not
// plugins, but ordinary dynamic block libraries -- they
// just need to be in a directory the application attaches.
//
// This is intentionally not a ut test as it tests
// how a normal application would use the global block
// registry in the lifetime of main

using namespace std::string_literals;

int main() {
    const std::vector<std::string> directories{PLAIN_BLOCKLIB_DIRECTORY};
    for (const gr::Error& refused : gr::module::attachDirectories(gr::globalBlockRegistry(), directories)) {
        std::println("plugin file refused: {}", refused.message);
    }

    std::vector<std::string> known;
    for (const gr::module::InstanceEntry& entry : gr::globalBlockRegistry().snapshot().blocks()) {
        known.emplace_back(entry.name);
        known.emplace_back(entry.typeName);
    }
    std::ranges::sort(known);
    std::vector<std::string> desired{
        //
        "builtin_counter<float32>"s,              //
        "builtin_counter<float64>"s,              //
        "builtin_multiply<float32>"s,             //
        "builtin_multiply<float64>"s,             //
        "gr::basic::DataSink<float32>"s,          //
        "gr::basic::DataSink<float64>"s,          //
        "gr::basic::DataSetSink<float32>"s,       //
        "gr::basic::DataSetSink<float64>"s,       //
        "gr::basic::FunctionGenerator<float32>"s, //
        "gr::basic::FunctionGenerator<float64>"s, //
        "gr::basic::Selector<float32>"s,          //
        "gr::basic::Selector<float64>"s,          //
        "gr::basic::SignalGenerator<float32>"s,   //
        "gr::basic::SignalGenerator<float64>"s    //
    };
    std::ranges::sort(desired);

    assert((std::ranges::includes(known, desired)));
    std::println("All ok");
}
