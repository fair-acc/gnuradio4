#include <boost/ut.hpp>

#include <cstdio>

#include <gnuradio-4.0/DataSet.hpp>
#include <gnuradio-4.0/MemoryAllocators.hpp>
#include <gnuradio-4.0/test/AbortsWith.hpp>

static_assert(gr::refl::data_member_name<gr::DataSet<float>, 0> == "default_value", "DataSet::default_value is reflected");
static_assert(gr::refl::data_member_name<gr::Packet<float>, 0> == "default_value", "Packet::default_value is reflected");

const boost::ut::suite<"DataSet<T>"> _dataSetAPI = [] {
    using namespace boost::ut;
#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
#endif
    using namespace boost::ut::literals;
    using namespace std::string_view_literals;

    "a DataSet built on a memory resource keeps all its storage there, and a copy can move it elsewhere"_test = [] {
        gr::allocator::pmr::CountingResource deviceLike;
        gr::DataSet<float>                   ds{gr::DataSet<float>::allocator_type{&deviceLike}};
        ds.signal_names = {"a signal name too long for the small-string buffer"};
        ds.signal_values.assign(1024UZ, 1.f);
        ds.axis_values.emplace_back(16UZ, 0.f);
        ds.meta_information.emplace_back();
        ds.timing_events.emplace_back().emplace_back(0, gr::property_map{});

        expect(ds.get_allocator().resource() == &deviceLike);
        expect(ds.signal_names[0].get_allocator().resource() == &deviceLike) << "nested strings follow the DataSet's resource";
        expect(ds.axis_values[0].get_allocator().resource() == &deviceLike) << "nested vectors follow the DataSet's resource";
        expect(ds.meta_information[0].resource() == &deviceLike) << "meta information follows the DataSet's resource";
        expect(ds.timing_events[0][0].second.resource() == &deviceLike) << "timing events follow the DataSet's resource";
        expect(gt(deviceLike.allocCount, 0UZ));

        const gr::DataSet<float> hostCopy{ds, gr::DataSet<float>::allocator_type{std::pmr::new_delete_resource()}};
        expect(hostCopy.get_allocator().resource() == std::pmr::new_delete_resource());
        expect(hostCopy.signal_names[0].get_allocator().resource() == std::pmr::new_delete_resource());
        expect(std::ranges::equal(hostCopy.signal_values, ds.signal_values));
        expect(eq(hostCopy.signalName(0), ds.signalName(0)));
    };

    "a Packet built on a memory resource keeps its storage there"_test = [] {
        gr::allocator::pmr::CountingResource deviceLike;
        gr::Packet<float>                    packet{gr::Packet<float>::allocator_type{&deviceLike}};
        packet.signal_values.assign(64UZ, 2.f);
        packet.meta_information.emplace_back();
        expect(packet.get_allocator().resource() == &deviceLike);
        expect(packet.meta_information[0].resource() == &deviceLike);
    };

    "DataSet axis + signal access"_test = [&] {
        gr::DataSet<float> ds;

        ds.axis_names  = {"Time", "Frequency"};
        ds.axis_units  = {"s", "Hz"};
        ds.axis_values = {
            {0.f, 1.f, 2.f, 3.f},        // axis=0
            {100.f, 200.f, 300.f, 400.f} // axis=1
        };

        ds.signal_names      = {"sigA", "sigB"};
        ds.signal_quantities = {"quantityA", "quantityB"};
        ds.signal_units      = {"unitA", "unitB"};

        ds.signal_values = {
            0.f, 1.f, 2.f, 3.f,    // data for sigA
            10.f, 11.f, 12.f, 13.f // data for sigB
        };
        ds.signal_ranges = {
            {0.f, 3.f},  // for sigA
            {10.f, 13.f} // for sigB
        };

        expect(eq(ds.axisCount(), 2UZ));
        expect(eq(ds.size(), 2UZ));

        "non-const usage - axes"_test = [&] {
            ds.axisName(0) = "Time_modified";
            expect(eq(ds.axisName(0), "Time_modified"sv));

            ds.axisUnit(1) = "kHz";
            expect(eq(ds.axisUnit(1), "kHz"sv));

            auto timeVals = ds.axisValues(0);
            expect(eq(timeVals.size(), 4UZ));
            timeVals[2] = 42.f;
            expect(eq(ds.axisValues(0)[2], 42.f));
        };

        "non-const usage - signals"_test = [&] {
            ds.signalName(1) = "sigB_mod";
            expect(eq(ds.signalName(1), "sigB_mod"sv));

            auto sA = ds.signalValues(0);
            expect(eq(sA.size(), 4UZ));
            sA[3] = 99.f;
            expect(eq(ds.signalValues(0)[3], 99.f));

            ds.signalRange(1).min = 9.f;  // set min
            ds.signalRange(1).max = 15.f; // set max
            expect(eq(ds.signalRange(1).min, 9.f));
            expect(eq(ds.signalRange(1).max, 15.f));
        };

        "const usage - reading axes"_test = [&] {
            const auto& constDs = ds; // forces use of const methods

            expect(eq(constDs.axisCount(), 2UZ));
            expect(eq(constDs.axisName(0), "Time_modified"sv));
            expect(eq(constDs.axisUnit(1), "kHz"sv));
            expect(eq(constDs.axisValues(0)[2], 42.f));
        };

        "const usage - reading signals"_test = [&] {
            const auto& constDs = ds; // forces use of const methods
            expect(eq(constDs.signalName(1), "sigB_mod"sv));
            expect(eq(constDs.signalValues(0)[3], 99.f));
            expect(eq(constDs.signalRange(1).max, 15.f));
        };

#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
        "an axis index beyond axis_names or axis_values aborts"_test = [&] {
            expect(gr::test::abortsWith("axis out of range", [&] { std::ignore = ds.axisName(99); }));
            expect(gr::test::abortsWith("axis out of range", [&] { std::ignore = ds.axisUnit(99); }));
            expect(gr::test::abortsWith("axis out of range", [&] { std::ignore = ds.axisValues(2); }));
        };

        "a signal index beyond size() aborts"_test = [&] {
            expect(gr::test::abortsWith("out of range: i=", [&] { std::ignore = ds.signalName(99); }));
            expect(gr::test::abortsWith("out of range: i=", [&] { std::ignore = ds.signalValues(99); }));
            expect(gr::test::abortsWith("out of range: i=", [&] { std::ignore = ds.signalRange(99); }));
        };
#endif
    };

#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
    "axis index within axis_names but beyond axis_values aborts"_test = [&] {
        gr::DataSet<float> inconsistent;
        inconsistent.axis_names  = {"Time", "Frequency"};
        inconsistent.axis_values = {{0.f, 1.f, 2.f}}; // fewer axis_values entries than axis_names

        expect(gr::test::abortsWith(">= axis_values", [&] { std::ignore = inconsistent.axisUnit(1); })) << "index passes the axis_names check but must still abort on the axis_values check";
    };
#endif
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
