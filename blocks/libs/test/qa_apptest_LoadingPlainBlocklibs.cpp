#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/ModuleSources.hpp>

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <print>
#include <string>
#include <vector>

// This tests loading of .so files that are not
// plugins, but ordinary dynamic block libraries -- they
// are attached by path, a directory scan opens only
// files with a plugin metadata frame.
//
// This is intentionally not a ut test as it tests
// how a normal application would use the global block
// registry in the lifetime of main

using namespace std::string_literals;

int main() {
    const std::filesystem::path blocklib = std::filesystem::path(PLAIN_BLOCKLIB_DIRECTORY) / "libGrBasicBlocksShared.so";
    if (const auto attached = gr::module::attachFile(gr::globalBlockRegistry(), blocklib); !attached) {
        std::println("plain block library refused: {}", attached.error().message);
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
