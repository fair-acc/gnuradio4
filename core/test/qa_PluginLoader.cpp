#include "PluginLoadingFixture.hpp"

#include <boost/ut.hpp>

using namespace std::string_view_literals;
using gr::testing::pluginPath;
using gr::testing::SequentialLoad;

const boost::ut::suite<"PluginLoader sequential loading"> sequentialTests = [] {
    using namespace boost::ut;

    "plugins listed for sequential loading all attach, in the listed order"_test = [] {
        SequentialLoad inOrder;
        inOrder.loadSequentially({pluginPath("good_math_plugin"), pluginPath("good_conversion_plugin")});

        expect(fatal(inOrder.waitForCompletion())) << "done did not run within the deadline";
        expect(eq(inOrder.completions.size(), 1UZ)) << "done runs once, after the last plugin";
        expect(inOrder.completions.front().has_value());
        expect(inOrder.loader.isBlockAvailable("good::multiply<float32>"));
        expect(inOrder.loader.isBlockAvailable("good::convert<float32, float64>"));
        expect(fatal(eq(inOrder.loader.plugins().size(), 2UZ)));
        expect(eq(std::string_view(inOrder.loader.plugins()[0].descriptor()->moduleId), "gr-test-good-math"sv));
        expect(eq(std::string_view(inOrder.loader.plugins()[1].descriptor()->moduleId), "gr-test-good-conversion"sv));
    };

    "a plugin that fails to load is reported, and the plugins after it still load"_test = [] {
        SequentialLoad afterMissing;
        afterMissing.loadSequentially({pluginPath("does_not_exist"), pluginPath("good_math_plugin")});

        expect(fatal(afterMissing.waitForCompletion())) << "done did not run within the deadline";
        expect(eq(afterMissing.completions.size(), 1UZ)) << "done runs once, after the last plugin";
        expect(!afterMissing.completions.front().has_value()) << "the failure reaches done";
        expect(afterMissing.loader.failedPlugins().contains(pluginPath("does_not_exist")));
        expect(afterMissing.loader.isBlockAvailable("good::multiply<float32>"));
    };
};

int main(int, char**) { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
