#include <memory>
#include <ranges>
#include <utility>
#include <vector>

#include <boost/ut.hpp>

#include <gnuradio-4.0/BlockRegistry.hpp>
#include <gnuradio-4.0/Graph.hpp>
#include <gnuradio-4.0/ModuleDescriptor.hpp>
#include <gnuradio-4.0/Scheduler.hpp>
#include <gnuradio-4.0/SharedLibrary.hpp>
#include <gnuradio-4.0/testing/TagMonitors.hpp>

using namespace boost::ut;
using namespace gr;

namespace {

using DescriptorFn = const module::Descriptor*();

const module::InstanceEntry& findInstance(const module::Descriptor& descriptor, std::string_view name) {
    const auto& tables = *static_cast<const module::Tables*>(descriptor.tables);
    for (const std::span<const module::InstanceEntry> unit : tables.units) {
        if (const auto it = std::ranges::find(unit, name, &module::InstanceEntry::name); it != unit.end()) {
            return *it;
        }
    }
    std::unreachable();
}

} // namespace

const suite<"module flavour"> tests = [] {
    SharedLibrary library;
    expect(fatal(library.load(FLAVOUR_PLUGIN_PATH).has_value()));
    const auto descriptorFn = library.resolve<DescriptorFn>("gr_module_flavour_test_descriptor");
    expect(fatal(descriptorFn.has_value()));
    const module::Descriptor& descriptor = *(*descriptorFn)();

    const BlockRegistry registryOfCreate;
    const auto          createFlavour = [&](std::string_view name) {
        const module::InstanceEntry& entry = findInstance(descriptor, name);
        return entry.create(module::CreateContext{registryOfCreate, descriptor, entry}, {});
    };

    "a module of either flavour passes the ABI check of a host of the other flavour"_test = [&] { expect(module::checkAbi(descriptor).has_value()); };

#if __cpp_exceptions
    "a block from a module built without RTTI and exceptions is created, works and is destroyed by a host built with them"_test = [&] {
        using enum gr::lifecycle::State;
        constexpr Size_t kSamples = 16U;

        std::expected<BlockModel*, Error> created = createFlavour("flavour::Passthrough");
        expect(fatal(created.has_value()));
        std::shared_ptr<BlockModel> passthrough(*created);

        Graph graph;
        auto& source = graph.emplaceBlock<testing::TagSource<float, testing::ProcessFunction::USE_PROCESS_ONE>>({{"n_samples_max", kSamples}, {"mark_tag", false}});
        auto& sink   = graph.emplaceBlock<testing::TagSink<float, testing::ProcessFunction::USE_PROCESS_ONE>>();
        graph.addBlock(passthrough);
        expect(fatal(graph.connect(graph::findBlock(graph, source).value(), 0, passthrough, 0).has_value()));
        expect(fatal(graph.connect(passthrough, 0, graph::findBlock(graph, sink).value(), 0).has_value()));

        scheduler::Simple<> scheduler;
        expect(fatal(scheduler.exchange(std::move(graph)).has_value()));
        expect(scheduler.runAndWait().has_value());

        const std::vector<float> expected = std::views::iota(1U, kSamples + 1U) | std::views::transform([](Size_t i) { return 2.f * static_cast<float>(i); }) | std::ranges::to<std::vector>();
        expect(std::ranges::equal(sink._samples, expected)) << "the sink receives 2, 4, ..., 32";
    };
#else
    "a throwing work() in a module built with exceptions gives status ERROR in a host built without them"_test = [&] {
        std::unique_ptr<BlockModel> thrower(*createFlavour("flavour::Thrower"));
        expect(thrower->work(1UZ, device::hostBackend()).status == work::Status::ERROR);
    };

    "a throwing init() in that module leaves the block in ERROR"_test = [&] {
        std::unique_ptr<BlockModel> thrower(*createFlavour("flavour::Thrower"));
        thrower->init(std::make_shared<Sequence>(), gr::thread_pool::kDefaultIoPoolId);
        expect(thrower->state() == lifecycle::State::ERROR);
    };
#endif
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
