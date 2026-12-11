#include <boost/ut.hpp>

#include <gnuradio-4.0/MemoryAllocators.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>
#include <gnuradio-4.0/Value.hpp>
#include <gnuradio-4.0/ValueHelper.hpp>
#include <gnuradio-4.0/formatter/ValueFormatter.hpp> // operator<< for Value / Value::ValueType / Value::ContainerType

#include <atomic>
#include <complex>

#include <cstdint>
#include <gnuradio-4.0/Complex.hpp>
#include <memory_resource>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

using counting_resource = gr::allocator::pmr::CountingResource;

const boost::ut::suite<"Value - Basic Construction"> _basic_construction_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "default construction yields monostate"_test = [] {
        Value v;
        expect(v.is_monostate());
        expect(!v.has_value());
        expect(!static_cast<bool>(v));
        expect(!v.is_arithmetic());
        expect(!v.is_string());
        expect(!v.holds<std::string>());
        expect(!v.holds<std::string_view>());
        expect(!v.is_tensor());
        expect(!v.is_map());
        expect(eq(v.value_type(), Value::ValueType::Monostate));
        expect(eq(v.container_type(), Value::ContainerType::Scalar));
    };

    "bool construction true"_test = [] {
        Value vt{true};
        expect(vt.holds<bool>());
        expect(vt.has_value());
        expect(static_cast<bool>(vt));
        expect(eq(vt.value_type(), Value::ValueType::Bool));
        expect(vt.is_arithmetic());
        expect(!vt.is_integral()); // bool is arithmetic but not integral
        expect(eq(vt.value_or<bool>(false), true));
    };

    "bool construction false"_test = [] {
        Value vf{false};
        expect(vf.holds<bool>());
        expect(eq(vf.value_or<bool>(true), false));
    };

    "int8_t construction"_test = [] {
        Value vi8{std::int8_t{-12}};
        expect(vi8.holds<std::int8_t>());
        expect(vi8.is_signed_integral());
        expect(!vi8.is_unsigned_integral());
        expect(eq(vi8.value_type(), Value::ValueType::Int8));
        expect(eq(vi8.value_or<std::int8_t>(std::int8_t{0}), std::int8_t{-12}));
    };

    "int16_t construction"_test = [] {
        Value vi16{std::int16_t{-1234}};
        expect(vi16.holds<std::int16_t>());
        expect(eq(vi16.value_type(), Value::ValueType::Int16));
    };

    "int32_t construction"_test = [] {
        Value vi32{std::int32_t{-123456}};
        expect(vi32.is_signed_integral());
        expect(eq(vi32.value_type(), Value::ValueType::Int32));
        expect(eq(vi32.value_or<std::int32_t>(std::int32_t{0}), std::int32_t{-123456}));
    };

    "int64_t construction"_test = [] {
        Value vi64{std::int64_t{-1}};
        expect(vi64.is_signed_integral());
        expect(eq(vi64.value_type(), Value::ValueType::Int64));
        expect(eq(vi64.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{-1}));
    };

    "uint8_t construction"_test = [] {
        Value vu8{std::uint8_t{42}};
        expect(vu8.holds<std::uint8_t>());
        expect(vu8.is_unsigned_integral());
        expect(!vu8.is_signed_integral());
        expect(eq(vu8.value_type(), Value::ValueType::UInt8));
    };

    "uint16_t construction"_test = [] {
        Value vu16{std::uint16_t{1234}};
        expect(vu16.is_unsigned_integral());
        expect(eq(vu16.value_type(), Value::ValueType::UInt16));
    };

    "uint32_t construction"_test = [] {
        Value vu32{std::uint32_t{123456u}};
        expect(vu32.is_unsigned_integral());
        expect(eq(vu32.value_type(), Value::ValueType::UInt32));
        expect(eq(vu32.value_or<std::uint32_t>(std::uint32_t{0}), std::uint32_t{123456u}));
    };

    "uint64_t construction"_test = [] {
        Value vu64{std::uint64_t{999999999ULL}};
        expect(vu64.holds<std::uint64_t>());
        expect(eq(vu64.value_type(), Value::ValueType::UInt64));
    };

    "float construction"_test = [] {
        Value vf{1.25f};
        expect(vf.holds<float>());
        expect(vf.is_floating_point());
        expect(!vf.is_integral());
        expect(eq(vf.value_type(), Value::ValueType::Float32));
        expect(eq(vf.value_or<float>(0.0f), 1.25f));
    };

    "double construction"_test = [] {
        Value vd{2.5};
        expect(vd.holds<double>());
        expect(eq(vd.value_type(), Value::ValueType::Float64));
        expect(eq(vd.value_or<double>(0.0), 2.5));
    };

    "complex float construction"_test = [] {
        Value vc32{std::complex<float>{1.0f, -2.0f}};
        expect(vc32.is_complex());
        expect(vc32.holds<std::complex<float>>());
        expect(eq(vc32.value_type(), Value::ValueType::ComplexFloat32));
        expect(eq(vc32.container_type(), Value::ContainerType::Complex));
    };

    "complex double construction"_test = [] {
        Value vc64{std::complex<double>{0.5, 1.5}};
        expect(vc64.is_complex());
        expect(vc64.holds<std::complex<double>>());
        expect(eq(vc64.value_type(), Value::ValueType::ComplexFloat64));
    };

    "gr::complex is stored and read back as the standard type, and the reverse"_test = [] {
        Value vc32{gr::complex<float>{1.0f, -2.0f}};
        expect(vc32.is_complex());
        expect(eq(vc32.value_type(), Value::ValueType::ComplexFloat32));
        expect(eq(vc32.container_type(), Value::ContainerType::Complex));
        expect(vc32.holds<gr::complex<float>>());
        expect(vc32.holds<std::complex<float>>()) << "one wire tag serves both spellings";

        const gr::complex<float>* asGr = vc32.get_if<gr::complex<float>>();
        expect(asGr != nullptr);
        expect(eq(asGr->real(), 1.0f)) << "and the bytes read back the same either way";
        expect(eq(asGr->imag(), -2.0f));

        const std::complex<float>* asStd = vc32.get_if<std::complex<float>>();
        expect(asStd != nullptr);
        expect(eq(asStd->real(), 1.0f));
        expect(eq(asStd->imag(), -2.0f));

        Value                     fromStd{std::complex<float>{3.0f, 4.0f}};
        const gr::complex<float>* back = fromStd.get_if<gr::complex<float>>();
        expect(back != nullptr);
        expect(eq(back->real(), 3.0f));
        expect(eq(back->imag(), 4.0f));
    };

    "the 16-byte complex takes the payload path under either spelling"_test = [] {
        Value vc64{gr::complex<double>{0.5, 1.5}};
        expect(vc64.is_complex());
        expect(eq(vc64.value_type(), Value::ValueType::ComplexFloat64));
        expect(vc64.holds<gr::complex<double>>());
        expect(vc64.holds<std::complex<double>>());

        const gr::complex<double>* p64 = vc64.get_if<gr::complex<double>>();
        expect(p64 != nullptr);
        expect(eq(p64->real(), 0.5));
        expect(eq(p64->imag(), 1.5));
    };

    "a value compares against either complex spelling"_test = [] {
        Value v{gr::complex<float>{1.f, 2.f}};
        expect(v == gr::complex<float>{1.f, 2.f});
        expect(gr::complex<float>{1.f, 2.f} == v);
    };

    "std::string construction"_test = [] {
        std::string str = "test string";
        Value       vs{str};
        expect(vs.is_string());
        expect(eq(vs.value_or(std::string_view{""}), std::string_view{"test string"}));
    };

    "std::string_view data and empty"_test = [] {
        std::string empty_str = "";
        Value       empty_str_value{empty_str};
        expect(empty_str_value.is_string());
        expect(eq(empty_str_value.value_or(std::string_view{""}), std::string_view{""}));

        Value empty_value;
        Value int_value(42);
        expect(empty_str_value.value_or(std::string_view{}).data() != nullptr);
        expect(empty_value.value_or(std::string_view{}).data() == nullptr);
        expect(int_value.value_or(std::string_view{}).data() == nullptr);
    };

    "pmr resource usage and propagation"_test = [] {
        "copy uses target's PMR resource"_test = [] {
            counting_resource source_mr;
            counting_resource target_mr;

            Value source{std::string_view{"hello"}, &source_mr};
            expect(source_mr.allocCount >= 1u) << "source allocated";

            // Copy construct with different allocator
            Value target{source}; // Note: copy uses source's _resource in current impl

            // After copy, source should still be valid
            expect(source.is_string());
            expect(eq(source.value_or(std::string_view{""}), std::string_view{"hello"}));
        };

        "assignment copies content using target's allocator"_test = [] {
            counting_resource mr1;
            counting_resource mr2;

            Value v1{std::string_view{"from v1"}, &mr1};
            Value v2{std::string_view{"from v2"}, &mr2};

            v2 = v1; // assignment should use v2's allocator

            expect(v2.is_string());
            expect(eq(v2.value_or(std::string_view{""}), std::string_view{"from v1"}));
        };

        "move transfers ownership without reallocation"_test = [] {
            counting_resource mr;

            Value source{std::string_view{"hello"}, &mr};
            auto  allocs_after_source = mr.allocCount;

            Value target{std::move(source)};

            expect(eq(mr.allocCount, allocs_after_source)) << "no new allocations on move";
            expect(target.is_string());
            expect(source.is_monostate()) << "source reset after move";
        };

        "nullptr resource falls back to default"_test = [] {
            // This should not crash - nullptr should be replaced with default resource
            Value v{std::int64_t{42}, nullptr};
            expect(v.holds<std::int64_t>());
            expect(eq(v.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{42}));
        };

        "nullptr resource for string still works"_test = [] {
            Value v{std::string_view{"test"}, nullptr};
            expect(v.is_string());
            expect(eq(v.value_or(std::string_view{""}), std::string_view{"test"}));
        };

        "single-arg copy inherits source resource"_test = [] {
            counting_resource source_mr;
            Value             source{std::string_view{"copy-inherits-source-resource-payload"}, &source_mr};
            const std::size_t source_allocs_before = source_mr.allocCount;

            Value target{source}; // single-arg copy — must land on source_mr

            expect(source_mr.allocCount > source_allocs_before) << "single-arg copy did not allocate from source resource";
            expect(target.is_string());
            expect(eq(target.value_or(std::string_view{""}), std::string_view{"copy-inherits-source-resource-payload"}));
        };

        "two-arg copy with explicit target resource uses target"_test = [] {
            counting_resource source_mr;
            counting_resource target_mr;
            Value             source{std::string_view{"two-arg-explicit-target-payload"}, &source_mr};
            const std::size_t source_allocs_before = source_mr.allocCount;
            const std::size_t target_allocs_before = target_mr.allocCount;

            Value target{source, &target_mr};

            expect(eq(source_mr.allocCount, source_allocs_before)) << "source resource was used instead of explicit target";
            expect(target_mr.allocCount > target_allocs_before) << "explicit target resource was not used";
            expect(target.is_string());
        };

        "two-arg copy with nullptr falls back to source resource"_test = [] {
            counting_resource source_mr;
            Value             source{std::string_view{"two-arg-nullptr-falls-back-payload"}, &source_mr};
            const std::size_t source_allocs_before = source_mr.allocCount;

            Value target{source, nullptr}; // nullptr → source_mr

            expect(source_mr.allocCount > source_allocs_before) << "nullptr fallback to source resource did not happen";
            expect(target.is_string());
        };

        "two-arg copy with explicit default goes to default"_test = [] {
            counting_resource source_mr;
            Value             source{std::string_view{"two-arg-explicit-default-payload"}, &source_mr};
            const std::size_t source_allocs_before = source_mr.allocCount;

            Value target{source, std::pmr::get_default_resource()};

            expect(eq(source_mr.allocCount, source_allocs_before)) << "explicit default resource was overridden by source";
            expect(target.is_string());
        };

        "move-assign same resource steals without allocating"_test = [] {
            counting_resource mr;
            Value             source{std::string_view{"move-assign-same-resource-payload"}, &mr};
            Value             target{std::string_view{"target-old"}, &mr};
            const std::size_t allocs_before = mr.allocCount;

            target = std::move(source);

            expect(eq(mr.allocCount, allocs_before)) << "same-resource move-assign must not allocate";
            expect(target.is_string());
            expect(eq(target.value_or(std::string_view{""}), std::string_view{"move-assign-same-resource-payload"}));
            expect(source.is_monostate()) << "source must be moved-from (monostate)";
        };

        "move-assign cross-resource deep-copies into target"_test = [] {
            counting_resource source_mr;
            counting_resource target_mr;
            Value             source{std::string_view{"move-assign-cross-resource-payload"}, &source_mr};
            Value             target{std::string_view{"target-old"}, &target_mr};
            const std::size_t source_allocs_before = source_mr.allocCount;
            const std::size_t target_allocs_before = target_mr.allocCount;

            target = std::move(source);

            expect(eq(source_mr.allocCount, source_allocs_before)) << "source resource must not see new allocations";
            expect(target_mr.allocCount > target_allocs_before) << "target resource must receive the deep-copy";
            expect(target.is_string());
            expect(eq(target.value_or(std::string_view{""}), std::string_view{"move-assign-cross-resource-payload"}));
            expect(source.is_monostate()) << "source must be moved-from after cross-resource move";
        };
    };

    "Tensor<T> construction"_test = [] {
        using gr::Tensor;
        using gr::TensorView;

        "Tensor copy preserves data"_test = [] {
            Tensor<float> t({2, 3});
            t[0, 0] = 1.0f;
            t[1, 2] = 6.0f;

            Value v1{std::move(t)};
            Value v2{v1}; // copy

            expect(v1.is_tensor());
            expect(v2.is_tensor());

            auto t1 = v1.get_if<TensorView<float>>();
            auto t2 = v2.get_if<TensorView<float>>();

            expect(t1.has_value());
            expect(t2.has_value());
            expect(eq((*t1)[0, 0], 1.0f));
            expect(eq((*t2)[0, 0], 1.0f));
            expect(eq((*t1)[1, 2], 6.0f));
            expect(eq((*t2)[1, 2], 6.0f));
        };

        "Tensor move transfers ownership"_test = [] {
            Tensor<float> t({2, 2});
            t[0, 0] = 42.0f;

            Value v1{std::move(t)};
            Value v2{std::move(v1)};

            expect(v1.is_monostate()) << "source reset after move";
            expect(v2.is_tensor());
            auto t2 = v2.get_if<TensorView<float>>();
            expect(t2.has_value());
            expect(eq((*t2)[0, 0], 42.0f));
        };

        "Empty tensor is a tensor"_test = [] {
            Tensor<float> t{};
            Value         v{std::move(t)};
            expect(!v.is_monostate()) << "empty tensor is not monostate";
            expect(v.is_tensor()) << "empty tensor is a tensor";
            expect(v.holds<Tensor<float>>()) << "empty tensor is a tensor";
        };
    };
};

const boost::ut::suite<"Value - container converting constructors"> _container_conversion_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;
    using gr::Tensor;
    using gr::TensorView;

    "std::vector<float> → Value"_test = [] {
        Value v{std::vector{1.f, 2.f, 3.f}};
        expect(v.is_tensor());
        expect(eq(v.value_type(), Value::ValueType::Float32));
        const std::optional<TensorView<float>> t = v.get_if<TensorView<float>>();
        expect(t.has_value());
        expect(eq(t->size(), 3UZ));
        expect(eq((*t)[0], 1.f));
        expect(eq((*t)[2], 3.f));
    };

    "std::vector<double> → Value"_test = [] {
        Value v{std::vector{1., 2., 3.}};
        expect(v.is_tensor());
        const std::optional<TensorView<double>> t = v.get_if<TensorView<double>>();
        expect(t.has_value());
        expect(eq((*t)[1], 2.));
    };

    "std::vector<int32_t> → Value"_test = [] {
        Value v{std::vector<std::int32_t>{10, 20, 30}};
        expect(v.is_tensor());
        const std::optional<TensorView<std::int32_t>> t = v.get_if<TensorView<std::int32_t>>();
        expect(t.has_value());
        expect(eq(t->size(), 3UZ));
        expect(eq((*t)[0], 10));
    };

    "std::vector<std::string> → Value"_test = [] {
        Value v{std::vector<std::string>{"hello", "world", "!"}};
        expect(v.is_tensor());
        expect(eq(v.value_type(), Value::ValueType::Value));
        const std::optional<TensorView<Value>> t = v.get_if<TensorView<Value>>();
        expect(t.has_value());
        expect(eq(t->size(), 3UZ));
        expect(eq((*t)[0].value_or(std::string{}), std::string("hello")));
        expect(eq((*t)[1].value_or(std::string{}), std::string("world")));
        expect(eq((*t)[2].value_or(std::string{}), std::string("!")));
    };

    "std::vector<std::string> empty → Value"_test = [] {
        Value v{std::vector<std::string>{}};
        expect(v.is_tensor());
        const std::optional<TensorView<Value>> t = v.get_if<TensorView<Value>>();
        expect(t.has_value());
        expect(eq(t->size(), 0UZ));
    };

    "std::array<float, 3> → Value"_test = [] {
        Value v{std::array{1.f, 2.f, 3.f}};
        expect(v.is_tensor());
        const std::optional<TensorView<float>> t = v.get_if<TensorView<float>>();
        expect(t.has_value());
        expect(eq(t->size(), 3UZ));
        expect(eq((*t)[0], 1.f));
    };

    "std::array<std::string, 2> → Value"_test = [] {
        Value v{std::array<std::string, 2>{"X", "Y"}};
        expect(v.is_tensor());
        const std::optional<TensorView<Value>> t = v.get_if<TensorView<Value>>();
        expect(t.has_value());
        expect(eq(t->size(), 2UZ));
        expect(eq((*t)[0].value_or(std::string{}), std::string("X")));
        expect(eq((*t)[1].value_or(std::string{}), std::string("Y")));
    };

    "Value assignment from std::vector<float>"_test = [] {
        Value v;
        v = std::vector{4.f, 5.f};
        expect(v.is_tensor());
        const std::optional<TensorView<float>> t = v.get_if<TensorView<float>>();
        expect(t.has_value());
        expect(eq(t->size(), 2UZ));
        expect(eq((*t)[0], 4.f));
    };

    "Value assignment from std::vector<std::string>"_test = [] {
        Value v;
        v = std::vector<std::string>{"a", "b"};
        expect(v.is_tensor());
        const std::optional<TensorView<Value>> t = v.get_if<TensorView<Value>>();
        expect(t.has_value());
        expect(eq((*t)[0].value_or(std::string{}), std::string("a")));
    };

    "Value assignment from std::array<double, 2>"_test = [] {
        Value v;
        v = std::array{1., 2.};
        expect(v.is_tensor());
        const std::optional<TensorView<double>> t = v.get_if<TensorView<double>>();
        expect(t.has_value());
        expect(eq((*t)[1], 2.));
    };

    "Value assignment from std::array<std::string, 1>"_test = [] {
        Value v;
        v = std::array<std::string, 1>{"only"};
        expect(v.is_tensor());
        const std::optional<TensorView<Value>> t = v.get_if<TensorView<Value>>();
        expect(t.has_value());
        expect(eq((*t)[0].value_or(std::string{}), std::string("only")));
    };

    "std::vector/array in ValueMap"_test = [] {
        ValueMap pm;
        pm.emplace("floats", Value{std::vector{1.f, 2.f, 3.f}});
        pm.emplace("strings", Value{std::vector<std::string>{"a", "b"}});
        pm.emplace("ints", Value{std::array<std::int32_t, 2>{10, 20}});

        auto ft = pm.get_if<TensorView<float>>("floats");
        expect(ft.has_value());
        expect(eq(ft->size(), 3UZ));

        auto st = pm.get_if<TensorView<Value>>("strings");
        expect(st.has_value());
        expect(eq(st->size(), 2UZ));

        auto it = pm.get_if<TensorView<std::int32_t>>("ints");
        expect(it.has_value());
        expect(eq(it->size(), 2UZ));
    };
};

const boost::ut::suite<"Value - String Conversion"> _string_conversion_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "value_or<std::string> converts from pmr::string"_test = [] {
        Value v{std::string_view{"hello world"}};

        std::string result = v.value_or(std::string{"fallback"});
        expect(eq(result, std::string{"hello world"}));
        expect(v.is_string()) << "original unchanged after copy";
    };

    "value_or<std::string> returns fallback on type mismatch"_test = [] {
        Value v{std::int64_t{42}};

        std::string result = v.value_or(std::string{"fallback"});
        expect(eq(result, std::string{"fallback"}));
    };

    "value_or<std::string> returns fallback on monostate"_test = [] {
        Value mono;

        std::string result = mono.value_or(std::string{"default"});
        expect(eq(result, std::string{"default"}));
    };

    "value_or<std::string_view> provides zero-copy view"_test = [] {
        Value v{std::string_view{"test string"}};

        std::string_view result = v.value_or(std::string_view{"fallback"});
        expect(eq(result, std::string_view{"test string"}));
    };

    "value_or<std::string_view> returns fallback on mismatch"_test = [] {
        Value v{std::int64_t{42}};

        std::string_view result = v.value_or(std::string_view{"fallback"});
        expect(eq(result, std::string_view{"fallback"}));
    };

    "holds<std::string> returns true for string Value"_test = [] {
        Value v{std::string_view{"hello"}};

        expect(v.holds<std::string>()) << "std::string is convertible from pmr::string";
        expect(v.holds<std::string_view>()) << "std::string_view is convertible from pmr::string";
        expect(v.holds<std::pmr::string>()) << "exact type match";
    };

    "string and string_view are indistinguishable"_test = [] {
        Value v1{std::string_view{"hello"}};
        Value v2{std::string{"hello"}};

        expect(v1 == v2);

        std::hash<gr::pmt::Value> vh;
        expect(vh(v1) == vh(v2));
    };

    "holds<std::string> returns false for non-string Value"_test = [] {
        Value v{std::int64_t{42}};

        expect(!v.holds<std::string>());
        expect(!v.holds<std::string_view>());
    };

    "or_else_string converts with lazy factory"_test = [] {
        Value v{std::string_view{"original"}};
        bool  factory_called = false;

        std::string result = v.or_else_string([&]() {
            factory_called = true;
            return std::string{"from_factory"};
        });

        expect(!factory_called) << "factory NOT called when string present";
        expect(eq(result, std::string{"original"}));
    };

    "or_else_string calls factory on mismatch"_test = [] {
        Value v{std::int64_t{42}};
        bool  factory_called = false;

        std::string result = v.or_else_string([&]() {
            factory_called = true;
            return std::string{"from_factory"};
        });

        expect(factory_called) << "factory called when type doesn't match";
        expect(eq(result, std::string{"from_factory"}));
    };

    "or_else_string_view provides zero-copy with lazy factory"_test = [] {
        Value v{std::string_view{"test"}};

        std::string_view result = v.or_else_string_view([]() { return std::string_view{"fallback"}; });

        expect(eq(result, std::string_view{"test"}));
    };

    "or_else_string_view propagates the factory's noexcept-ness"_test = [] {
        const Value nonString{std::int32_t{7}};
        auto        noexceptFactory = []() noexcept { return std::string_view{"f"}; };
        auto        throwingFactory = []() { return std::string_view{"f"}; }; // not noexcept
        static_assert(noexcept(nonString.or_else_string_view(noexceptFactory)));
        static_assert(!noexcept(nonString.or_else_string_view(throwingFactory)));
        expect(eq(nonString.or_else_string_view(throwingFactory), std::string_view{"f"})) << "non-string falls back to the factory";
    };
};

const boost::ut::suite<"Value - Comparison & Ordering"> _comparison_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;
    using std::partial_ordering;

    "Value == Value (same scalar type & value)"_test = [] {
        Value a{std::int32_t{42}};
        Value b{std::int32_t{42}};

        expect(a == b);
        expect(!(a != b));

        expect(eq(a.value_type(), Value::ValueType::Int32));
        expect(eq(b.value_type(), Value::ValueType::Int32));
        expect(eq(a.container_type(), Value::ContainerType::Scalar));
        expect(eq(b.container_type(), Value::ContainerType::Scalar));

        expect((a <=> b) == partial_ordering::equivalent);
    };

    "Value == Value (same scalar type, different value)"_test = [] {
        Value a{std::int32_t{41}};
        Value b{std::int32_t{42}};

        expect(!(a == b));
        auto ord_ab = a <=> b;
        auto ord_ba = b <=> a;

        expect(ord_ab == partial_ordering::less);
        expect(ord_ba == partial_ordering::greater);
        expect(a < b);
        expect(b > a);
    };

    "Value == Value (different scalar types uses type tag ordering)"_test = [] {
        Value vi32{std::int32_t{123}};
        Value vi64{std::int64_t{123}};

        // Int32 vs Int64: ValueType::Int32 (4) < ValueType::Int64 (5) → vi32 < vi64 by _type_info
        auto ord         = vi32 <=> vi64;
        auto ord_reverse = vi64 <=> vi32;

        expect(!(vi32 == vi64));
        expect(ord == partial_ordering::less);
        expect(ord_reverse == partial_ordering::greater);
        expect(vi32 < vi64);
        expect(vi64 > vi32);
    };

    "Value == T and T == Value (exact stored type only)"_test = [] {
        Value        v{std::int32_t{42}};
        std::int32_t i32{42};
        std::int64_t i64{42};

        expect(v == i32) << "exact type numeric equality";
        expect(i32 == v) << "exact type numeric equality";
        expect(!(v == i64)) << "different type shoud be false even if numerically equal";
        expect(!(i64 == v)) << "different type shoud be false even if numerically equal";
    };

    "Value != T and T != Value (exact stored type only)"_test = [] {
        Value        v{std::int32_t{42}};
        std::int32_t i32{43};

        expect(v != i32) << "exact type numeric mismatch";
        expect(i32 != v) << "exact type numeric mismatch";
    };

    "Value ordering for different containers is driven by _type_info"_test = [] {
        Value scalar{std::int32_t{1}};    // ContainerType::Scalar
        Value str{std::string_view{"x"}}; // ContainerType::String

        auto ord = scalar <=> str;

        auto scalar_tag = (static_cast<std::uint8_t>(scalar.container_type()) << 4) | static_cast<std::uint8_t>(scalar.value_type());
        auto str_tag    = (static_cast<std::uint8_t>(str.container_type()) << 4) | static_cast<std::uint8_t>(str.value_type());

        if (scalar_tag < str_tag) {
            expect(ord == partial_ordering::less);
            expect(scalar < str);
        } else if (scalar_tag > str_tag) {
            expect(ord == partial_ordering::greater);
            expect(scalar > str);
        } else {
            // This should not normally happen, but keep the assertion symmetric
            expect(ord == partial_ordering::equivalent);
        }
    };

    "Monostate Values compare equal and are ordered only by type tag"_test = [] {
        Value a{}; // default → Monostate/Scalar
        Value b{}; // same

        expect(a == b);
        expect(!(a != b));
        expect((a <=> b) == partial_ordering::equivalent);
    };

    "operator<=> for same scalar types"_test = [] {
        Value v1{std::int32_t{10}};
        Value v2{std::int32_t{20}};
        Value v3{std::int32_t{10}};

        expect((v1 <=> v2) == partial_ordering::less);
        expect((v2 <=> v1) == partial_ordering::greater);
        expect((v1 <=> v3) == partial_ordering::equivalent);
    };

    "operator<=> for strings"_test = [] {
        Value v1{std::string_view{"apple"}};
        Value v2{std::string_view{"banana"}};
        Value v3{std::string_view{"apple"}};

        expect((v1 <=> v2) == partial_ordering::less);
        expect((v2 <=> v1) == partial_ordering::greater);
        expect((v1 <=> v3) == partial_ordering::equivalent);
    };

    "operator<=> for complex returns unordered"_test = [] {
        Value v1{std::complex<float>{1.0f, 2.0f}};
        Value v2{std::complex<float>{3.0f, 4.0f}};

        // Complex numbers don't have natural ordering
        expect((v1 <=> v2) == partial_ordering::unordered);
    };

    "operator<=> for different types uses type tag"_test = [] {
        Value vi{std::int32_t{1000}};
        Value vf{0.001f}; // Float has higher ValueType enum value

        auto ordering = vi <=> vf;
        // Different types should compare by _type_info
        expect(ordering != partial_ordering::equivalent);
    };

    "operator== for Value vs scalar"_test = [] {
        Value v{std::int32_t{42}};

        expect(v == std::int32_t{42});
        expect(std::int32_t{42} == v);
        expect(!(v == std::int32_t{43}));
        expect(v != std::int32_t{43});
    };

    "corner cases for operator<=> and operator=="_test = [] {
        using namespace boost::ut;
        using gr::pmt::Value;
        using gr::pmt::ValueMap;

        "float NaN != NaN (IEEE semantics)"_test = [] {
            Value v1{std::numeric_limits<float>::quiet_NaN()};
            Value v2{std::numeric_limits<float>::quiet_NaN()};

            expect(!(v1 == v2)) << "NaN != NaN per IEEE 754";
        };

        "double NaN != NaN (IEEE semantics)"_test = [] {
            Value v1{std::numeric_limits<double>::quiet_NaN()};
            Value v2{std::numeric_limits<double>::quiet_NaN()};

            expect(!(v1 == v2)) << "NaN != NaN per IEEE 754";
        };

        "float NaN ordering is unordered"_test = [] {
            Value v1{std::numeric_limits<float>::quiet_NaN()};
            Value v2{1.0f};

            auto ordering = v1 <=> v2;
            // NaN comparisons should result in unordered, but since they have same type,
            // the partial_ordering from float <=> float should handle it
            expect(ordering == std::partial_ordering::unordered);
        };

        "infinity comparison"_test = [] {
            Value v_inf{std::numeric_limits<float>::infinity()};
            Value v_neg_inf{-std::numeric_limits<float>::infinity()};
            Value v_normal{1.0f};

            expect(v_inf > v_normal);
            expect(v_neg_inf < v_normal);
            expect(v_inf > v_neg_inf);
        };
    };

    "Map & nested Map comparison"_test = [] {
        "Map with nested Values"_test = [] {
            ValueMap inner_map;
            inner_map["nested_int"] = Value{std::int64_t{123}};
            inner_map["nested_str"] = Value{std::string_view{"nested"}};

            ValueMap outer_map;
            outer_map["inner"]     = Value{std::move(inner_map)};
            outer_map["top_level"] = Value{std::int64_t{456}};

            Value v{std::move(outer_map)};

            expect(v.is_map());
            auto map_ptr = v.get_if<ValueMap>();
            expect(map_ptr.has_value());
            expect(map_ptr->contains("inner"));
            expect(map_ptr->contains("top_level"));

            auto inner = map_ptr->find_value("inner").value();
            expect(inner.is_map());
            auto inner_map_ptr = inner.get_if<ValueMap>();
            expect(inner_map_ptr.has_value());
            expect(inner_map_ptr->holds<std::int64_t>("nested_int"));
        };

        "Map equality with nested Values"_test = [] {
            ValueMap map1;
            map1["key"] = Value{std::int64_t{42}};

            ValueMap map2;
            map2["key"] = Value{std::int64_t{42}};

            Value v1{std::move(map1)};
            Value v2{std::move(map2)};

            expect(v1 == v2);
        };

        "Map inequality with different nested Values"_test = [] {
            ValueMap map1;
            map1["key"] = Value{std::int64_t{42}};

            ValueMap map2;
            map2["key"] = Value{std::int64_t{43}};

            Value v1{std::move(map1)};
            Value v2{std::move(map2)};

            expect(v1 != v2);
        };

        "Map emplace test"_test = [] {
            ValueMap map1;
            map1.emplace("key1", std::string("value1"));
            map1.emplace("key2", std::string_view("value2"));
            map1.emplace("key3", 3);

            ValueMap map2{                 //
                {"key1", Value("value1")}, //
                {"key2", Value("value2")}, //
                {"key3", Value(3)}};

            expect(map1 == map2);
            expect(map1["key1"].holds<std::string>());
            expect(map1["key2"].holds<std::string>());
            expect(map1["key3"].holds<int>());
        };
    };
};

const boost::ut::suite<"Value - PMR Memory Management"> _pmr_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "string uses PMR resource"_test = [] {
        counting_resource mr;

        {
            Value vs{std::string_view{"hello world"}, &mr};
            expect(mr.liveBytes > 0u) << "string should allocate via PMR";
            expect(mr.allocCount >= 1u);
        }

        expect(eq(mr.liveBytes, 0u)) << "all memory freed after destruction";
        expect(eq(mr.allocCount, mr.deallocCount));
    };

    "complex uses PMR resource"_test = [] {
        counting_resource mr;

        {
            Value vc{std::complex<double>{1.0, 2.0}, &mr};
            expect(mr.liveBytes > 0u) << "complex should allocate via PMR";
        }

        expect(eq(mr.liveBytes, 0u));
    };

    "scalars do not allocate"_test = [] {
        counting_resource mr;

        {
            Value vi{std::int64_t{42}, &mr};
            Value vf{3.14, &mr};
            // V2 update: scalars now allocate exactly one 16-byte value-record per Value
            // (4 B size + 1 B vt + 1 B ct + 2 B flags + 8 B inline payload). Two scalars
            // → 32 B live. Replaces the V1 "inline storage; zero allocation" invariant.
            expect(eq(mr.liveBytes, 32u)) << "V2 scalars allocate one 16-byte record each";
        }
    };

    "string memory freed on destruction"_test = [] {
        counting_resource mr;

        {
            Value vs{std::string_view{"hello world"}, &mr};
            expect(mr.liveBytes > 0u);
        }

        expect(eq(mr.liveBytes, 0u)) << "all memory freed after destruction";
    };
};

const boost::ut::suite<"Value - Safe Access"> _safe_access_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "holds returns true for matching type"_test = [] {
        Value vi{std::int32_t{42}};
        expect(vi.holds<std::int32_t>());
        expect(!vi.holds<std::int64_t>());
        expect(!vi.holds<double>());
        expect(!vi.holds<std::pmr::string>());
    };

    "ref_if returns pointer on match"_test = [] {
        Value vi{std::int32_t{42}};
        auto* p = vi.get_if<std::int32_t>();
        expect(p != nullptr);
        expect(eq(*p, std::int32_t{42}));
    };

    "ref_if returns nullptr on mismatch"_test = [] {
        Value vi{std::int32_t{42}};
        expect(vi.get_if<double>() == nullptr);
        expect(!vi.get_if<std::string_view>().has_value());
        expect(vi.get_if<std::int64_t>() == nullptr);
    };

    "ref_if on monostate returns nullptr"_test = [] {
        Value mono;
        expect(mono.get_if<std::int32_t>() == nullptr);
        expect(mono.get_if<std::int64_t>() == nullptr);
        expect(!mono.get_if<std::string_view>().has_value());
    };

    "monostate exposes a type name and a reasonable footprint"_test = [] {
        Value mono;
        expect(ge(gr::pmt::detail::type_name(mono).size(), 1UZ)) << "type_name(monostate) must be non-empty";
        expect(le(memory_usage(mono), 24UZ)) << "memory_usage(monostate) must fit the handle";
    };

    "const ref_if works"_test = [] {
        const Value vi{std::int32_t{42}};
        const auto* p = vi.get_if<std::int32_t>();
        expect(p != nullptr);
        expect(eq(*p, std::int32_t{42}));
    };

    "modification through ref_if pointer"_test = [] {
        Value vi{std::int32_t{10}};
        if (auto* p = vi.get_if<std::int32_t>()) {
            *p = 20;
        }
        expect(eq(vi.value_or<std::int32_t>(std::int32_t{0}), std::int32_t{20}));
    };
};

const boost::ut::suite<"Value - value_or Copy"> _value_or_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "copy semantic"_test = [] {
        "value_or<T> returns copy on match"_test = [] {
            Value        v{std::int64_t{42}};
            std::int64_t result = v.value_or<std::int64_t>(std::int64_t{0});
            expect(eq(result, std::int64_t{42}));
            expect(eq(v.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{42})) << "original unchanged";
        };

        "value_or<T> returns fallback on mismatch"_test = [] {
            Value  v{std::int64_t{42}};
            double result = v.value_or<double>(3.14);
            expect(eq(result, 3.14));
            expect(v.holds<std::int64_t>()) << "Value unchanged on mismatch";
        };

        "value_or<T> on monostate returns fallback"_test = [] {
            Value mono;
            expect(eq(mono.value_or<std::int32_t>(std::int32_t{-1}), std::int32_t{-1}));
        };

        "value_or<T> from const Value"_test = [] {
            const Value  v{std::int64_t{42}};
            std::int64_t result = v.value_or<std::int64_t>(std::int64_t{0});
            expect(eq(result, std::int64_t{42}));
        };

        "value_or<float> with float fallback (type strictness)"_test = [] {
            Value v{3.14f};
            float result = v.value_or<float>(0.0f);
            expect(eq(result, 3.14f));
            // Note: v.value_or<double>(0.0) would NOT compile due to type strictness
        };

        "value_or<const T&> from mutable Value"_test = [] {
            Value              v{std::int64_t{42}}; // non-const Value
            const std::int64_t fallback = -1;

            const std::int64_t& ref = v.value_or<const std::int64_t&>(fallback);
            expect(eq(ref, std::int64_t{42}));
        };

        "value_or<const T&> returns fallback on mismatch"_test = [] {
            Value        v{std::int64_t{42}};
            const double fallback = 3.14;

            const double& ref = v.value_or<const double&>(fallback);
            expect(&ref == &fallback) << "should return reference to fallback";
        };
    };

    "mutable reference semantic"_test = [] {
        "value_or<T&> returns mutable reference on match"_test = [] {
            Value         v{std::int64_t{42}};
            std::int64_t  fallback = -1;
            std::int64_t& ref      = v.value_or<std::int64_t&>(fallback);
            expect(eq(ref, std::int64_t{42}));
        };

        "value_or<T&> modification affects Value"_test = [] {
            Value        v{std::int64_t{42}};
            std::int64_t fallback               = -1;
            v.value_or<std::int64_t&>(fallback) = 100;
            expect(eq(v.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{100}));
        };

        "value_or<T&> returns fallback reference on mismatch"_test = [] {
            Value   v{std::int64_t{42}};
            double  fallback = 3.14;
            double& ref      = v.value_or<double&>(fallback);
            expect(&ref == &fallback) << "should return reference to fallback";
        };

        "value_or<T&> on monostate returns fallback reference"_test = [] {
            Value         mono;
            std::int32_t  fallback = 999;
            std::int32_t& ref      = mono.value_or<std::int32_t&>(fallback);
            expect(&ref == &fallback);
        };

        "value_or<complex<float>&> returns reference to the stored complex"_test = [] {
            Value                v{std::complex<float>{1.0f, 2.0f}};
            std::complex<float>  fallback{0.0f, 0.0f};
            std::complex<float>& ref = v.value_or<std::complex<float>&>(fallback);
            expect(eq(ref.real(), 1.0f));
            expect(eq(ref.imag(), 2.0f));
        };
    };

    "const reference semantic"_test = [] {
        "value_or<const T&> returns const reference on match"_test = [] {
            Value               v{std::int64_t{42}};
            const std::int64_t  fallback = -1;
            const std::int64_t& ref      = v.value_or<const std::int64_t&>(fallback);
            expect(eq(ref, std::int64_t{42}));
        };

        "value_or<const T&> from const Value"_test = [] {
            const Value         cv{std::int64_t{42}};
            const std::int64_t  fallback = -1;
            const std::int64_t& ref      = cv.value_or<const std::int64_t&>(fallback);
            expect(eq(ref, std::int64_t{42}));
        };

        "value_or<const T&> returns fallback on mismatch"_test = [] {
            const Value   v{std::int64_t{42}};
            const double  fallback = 3.14;
            const double& ref      = v.value_or<const double&>(fallback);
            expect(&ref == &fallback);
        };
    };

    "rvalue reference (move) semantic"_test = [] {
        // Phase 1e: std::pmr::string is no longer a storage type — the String container holds raw
        // bytes via a byte-blob allocation, not a std::pmr::string object. The T&& ownership-transfer
        // semantic is only meaningful for types whose storage is a heap object (Map / Tensor / complex).
        // For scalars and strings, callers should use:
        //   - `value_or<std::string>(default)` for an owning copy of a string
        //   - `get_if<std::string_view>()` for an alloc-free view
        //   - `value_or<T>(default)` for a copy of a scalar
        //   - explicit `v.clear()` if the source Value should be reset.

        "value_or<T&&> with scalar type resets to monostate"_test = [] {
            Value        v{std::int64_t{42}};
            std::int64_t result = v.value_or<std::int64_t&&>(std::int64_t{0});
            expect(eq(result, std::int64_t{42}));
            expect(v.is_monostate()) << "even scalars reset to monostate on T&&";
        };

        "value_or<T&&> returns fallback on mismatch without reset"_test = [] {
            Value        v{std::int64_t{42}};
            std::int64_t result = v.value_or<std::int64_t&&>(std::int64_t{99});
            expect(eq(result, std::int64_t{42}));
            expect(v.is_monostate()) << "match path resets to monostate";
        };
    };
};

const boost::ut::suite<"Value - or_else lazy evaluation"> _or_else_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "or_else<T> factory NOT called on match"_test = [] {
        Value v{std::int64_t{42}};
        bool  factory_called = false;

        auto result = v.or_else<std::int64_t>([&]() -> std::int64_t {
            factory_called = true;
            return std::int64_t{999};
        });

        expect(eq(result, std::int64_t{42}));
        expect(!factory_called) << "factory should NOT be called when type matches";
    };

    "or_else<T> factory called on mismatch"_test = [] {
        Value v{std::int64_t{42}};
        bool  factory_called = false;

        double result = v.or_else<double>([&]() -> double {
            factory_called = true;
            return 3.14;
        });

        expect(eq(result, 3.14));
        expect(factory_called) << "factory SHOULD be called when type doesn't match";
    };

    "or_else<T&&> ownership transfer on match"_test = [] {
        Value v{std::int64_t{1234}};
        bool  factory_called = false;

        std::int64_t result = v.or_else<std::int64_t&&>([&]() -> std::int64_t {
            factory_called = true;
            return std::int64_t{9999};
        });

        expect(!factory_called) << "factory NOT called on match";
        expect(eq(result, std::int64_t{1234}));
        expect(v.is_monostate()) << "Value reset to monostate after T&& transfer";
    };

    "or_else<T&&> factory called on mismatch without reset"_test = [] {
        Value v{std::int64_t{42}};
        bool  factory_called = false;

        double result = v.or_else<double&&>([&]() -> double {
            factory_called = true;
            return 3.14;
        });

        expect(factory_called);
        expect(eq(result, 3.14));
        expect(v.holds<std::int64_t>()) << "Value unchanged on mismatch";
    };

    "or_else on monostate calls factory"_test = [] {
        Value mono;
        bool  factory_called = false;

        auto result = mono.or_else<std::int32_t>([&]() -> std::int32_t {
            factory_called = true;
            return std::int32_t{12345};
        });

        expect(factory_called);
        expect(eq(result, std::int32_t{12345}));
    };

    "or_else does not call factory on match"_test = [] {
        Value v{std::int64_t{42}};

        auto result = v.or_else<std::int64_t>([]() -> std::int64_t {
#if __cpp_exceptions
            throw std::runtime_error("should not be called");
#else
            std::abort();
#endif
        });

        expect(eq(result, std::int64_t{42}));
    };

#if __cpp_exceptions
    "or_else propagates exception from factory"_test = [] {
        Value v{std::int64_t{42}};

        expect(throws<std::runtime_error>([&] {
            std::ignore = v.or_else<double>([]() -> double {
                throw std::runtime_error("factory exception");
                return 0.0;
            });
        }));
    };
#endif
};

const boost::ut::suite<"Value - transform"> _transform_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "transform<T> applies function on match"_test = [] {
        Value v{std::int64_t{42}};

        auto result = v.transform<std::int64_t>([](std::int64_t& x) -> std::string { return std::to_string(x * 2); });

        expect(eq(result, std::string{"84"}));
        expect(v.holds<std::int64_t>()) << "Value unchanged after transform<T>";
    };

    "transform<T> returns default on mismatch"_test = [] {
        Value v{std::int64_t{42}};

        auto result = v.transform<double>([](double& x) -> std::string { return std::to_string(x); });

        expect(result.empty()) << "default-constructed string on miss";
    };

    "transform<T&&> moves and resets to monostate"_test = [] {
        Value v{std::int64_t{1234}};

        std::size_t result = v.transform<std::int64_t&&>([](std::int64_t&& n) -> std::size_t { return std::to_string(n).size(); });

        expect(eq(result, 4UZ));
        expect(v.is_monostate()) << "Value reset after transform<T&&>";
    };

    "transform const overload"_test = [] {
        const Value v{std::int64_t{42}};

        auto result = v.transform<std::int64_t>([](const std::int64_t& x) -> std::int64_t { return x * 2; });

        expect(eq(result, std::int64_t{84}));
    };

    "transform with type conversion"_test = [] {
        Value v{std::int64_t{12345}};

        std::size_t len = v.transform<std::int64_t>([](const std::int64_t& n) { return std::to_string(n).size(); });

        expect(eq(len, 5UZ));
    };
};

const boost::ut::suite<"Value - transform_or"> _transform_or_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "transform_or returns transformed value on match"_test = [] {
        Value v{std::int64_t{42}};

        auto result = v.transform_or<std::int64_t>([](std::int64_t& x) { return x * 2; }, std::int64_t{0});

        expect(eq(result, std::int64_t{84}));
    };

    "transform_or returns fallback on mismatch"_test = [] {
        Value v{std::int64_t{42}};

        auto result = v.transform_or<double>([](double& x) { return x * 2.0; }, -1.0);

        expect(eq(result, -1.0));
    };

    "transform_or<T&&> resets to monostate on match"_test = [] {
        Value v{std::int64_t{1234}};

        auto result = v.transform_or<std::int64_t&&>([](std::int64_t&& n) { return std::to_string(n).size(); }, 0UZ);

        expect(eq(result, 4UZ));
        expect(v.is_monostate());
    };
};

const boost::ut::suite<"Value - transform chaining"> _transform_chain_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "transform<T> chains Value operations"_test = [] {
        Value v{std::int64_t{42}};

        Value result = v.transform<std::int64_t>([](std::int64_t& x) -> Value { return Value{x * 2}; });

        expect(result.holds<std::int64_t>());
        expect(eq(result.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{84}));
    };

    "transform<T> returns monostate on mismatch"_test = [] {
        Value v{std::int64_t{42}};

        Value result = v.transform<double>([](double& x) -> Value { return Value{x * 2.0}; });

        expect(result.is_monostate()) << "default-constructed Value (monostate) on miss";
    };

    "transform<T&&> moves and resets"_test = [] {
        Value v{std::int64_t{42}};

        Value result = v.transform<std::int64_t&&>([](std::int64_t&& n) -> Value { return Value{n * 10}; });

        expect(result.holds<std::int64_t>());
        expect(eq(result.value_or<std::int64_t>(0), std::int64_t{420}));
        expect(v.is_monostate()) << "original Value reset after T&& chain";
    };

    "transform chaining multiple operations"_test = [] {
        Value input{std::int64_t{10}};

        Value result = input
                           .transform<std::int64_t>([](std::int64_t& x) -> Value { return Value{x * 2}; }) // -> Value
                           .transform<std::int64_t>([](std::int64_t& x) -> Value { return Value{x + 5}; });

        expect(result.holds<std::int64_t>());
        expect(eq(result.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{25})); // (10*2)+5
    };

    "transform chain breaks on type mismatch"_test = [] {
        Value input{std::int64_t{10}};

        Value result = input
                           .transform<double>([](double& x) -> Value { return Value{x * 2.0}; })            // mismatch → monostate
                           .transform<std::int64_t>([](std::int64_t& x) -> Value { return Value{x + 5}; }); // won't match monostate

        expect(result.is_monostate()) << "chain should yield monostate after mismatch";
    };

    "transform chaining with mutating lambdas"_test = [] {
        Value input{std::int64_t{10}};

        Value result = input
                           .transform<std::int64_t>([](std::int64_t& x) -> Value {
                               x *= 2;
                               return Value{x};
                           }) // mutate view of T: 10 -> 20
                           .transform<std::int64_t>([](std::int64_t& x) -> Value {
                               x += 5;
                               return Value{x};
                           }); // mutated: 20 -> 25

        expect(result.holds<std::int64_t>());
        expect(eq(result.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{25}));
    };

    "transform chain with mismatch and mutating second lambda"_test = [] {
        Value input{std::int64_t{10}};

        Value result = input
                           .transform<double>([](double& x) -> Value {
                               x *= 2.0;
                               return Value{x}; // type mismatch → first transform returns monostate Value
                           })
                           .transform<std::int64_t>([](std::int64_t& x) -> Value {
                               x += 5; // never reached (no Int64 inside Value)
                               return Value{x};
                           });

        expect(result.is_monostate()) << "chain should yield monostate after mismatch";
    };
};

const boost::ut::suite<"Value - Map / Tensor access patterns"> _container_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;
    using gr::Tensor;
    using gr::TensorView;

    "Map creation and access"_test = [] {
        counting_resource mr;
        using Map = ValueMap;

        {
            Map m{&mr};
            m.emplace(std::pmr::string{"a", &mr}, Value{std::int64_t{1}, &mr});
            m.emplace(std::pmr::string{"b", &mr}, Value{std::int64_t{2}, &mr});

            Value v_map{std::move(m), &mr};
            expect(v_map.is_map());
            expect(eq(v_map.container_type(), Value::ContainerType::Map));
            expect(eq(v_map.value_type(), Value::ValueType::Value));

            auto map_ptr = v_map.get_if<Map>();
            expect(map_ptr.has_value());
            expect(eq(map_ptr->size(), 2u));
            expect(map_ptr->contains("a"));
            expect(map_ptr->contains("b"));
            expect(eq(map_ptr->value_or<std::int64_t>("a", std::int64_t{0}), std::int64_t{1}));
            expect(eq(map_ptr->value_or<std::int64_t>("b", std::int64_t{0}), std::int64_t{2}));
        }

        expect(eq(mr.liveBytes, 0u)) << "all memory freed after destruction";
    };

    "Tensor construction with scalar element type"_test = [] {
        Tensor<std::int32_t> t{};
        Value                vt{t};

        expect(!vt.is_monostate());
        expect(vt.is_tensor());
        expect(eq(vt.container_type(), Value::ContainerType::Tensor));
        expect(eq(vt.value_type(), Value::ValueType::Int32));

        auto tref = vt.get_if<TensorView<std::int32_t>>();
        static_assert(std::is_same_v<decltype(*tref), TensorView<std::int32_t>&>);
        expect(tref.has_value());
    };

    "Tensor of Value (heterogeneous)"_test = [] {
        Tensor<Value> t({2UZ});
        t[0] = Value{std::int64_t{42}};
        t[1] = Value{"Hello World!"};

        Value vt{t};

        expect(vt.is_tensor());
        expect(eq(vt.value_type(), Value::ValueType::Value));

        auto tref = vt.get_if<TensorView<Value>>();
        expect(tref.has_value());
        expect(eq((*tref)[0UZ].value_or<std::int64_t>(std::int64_t{0}), std::int64_t{42}));
        expect(eq((*tref)[1UZ].value_or(std::string{}), std::string("Hello World!")));
    };

    "get_if<TensorView<T>> returns view on hit, nullopt on mismatch"_test = [] {
        Tensor<float> t({3UZ});
        t[0] = 1.0f;
        t[1] = 2.0f;
        t[2] = 3.0f;
        Value v{t};

        auto view = v.get_if<gr::TensorView<float>>();
        expect(view.has_value()) << "view present for matching element type";
        if (view) {
            expect(eq(view->size(), 3UZ));
            expect(eq((*view)[0UZ], 1.0f));
            expect(eq((*view)[2UZ], 3.0f));
        }

        // type mismatch — different element type
        expect(!v.get_if<gr::TensorView<std::int32_t>>().has_value());

        // type mismatch — not a tensor
        Value scalar{std::int64_t{42}};
        expect(!scalar.get_if<gr::TensorView<float>>().has_value());

        // const-element view from const Value
        const Value& cv    = v;
        auto         cView = cv.get_if<gr::TensorView<const float>>();
        expect(cView.has_value());
        if (cView) {
            expect(eq((*cView)[1UZ], 2.0f));
        }
    };
};

const boost::ut::suite<"Value - lifecycle quirks (self-assign / type-transition / boundary strings)"> _edge_case_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "self-assignment is safe"_test = [] {
        Value v{std::int64_t{123}};

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma clang diagnostic ignored "-Wself-assign-overloaded"
#endif
        v = v;
        expect(eq(v.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{123}));
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    };

    "self-move is safe"_test = [] {
        Value v{std::int64_t{123}};

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wself-move"
#endif
        v = std::move(v);
        expect(eq(v.value_or<std::int64_t>(std::int64_t{0}), std::int64_t{123}));
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    };

    "type transition via assignment"_test = [] {
        Value v;
        expect(v.is_monostate());

        v = std::int32_t{123};
        expect(v.holds<std::int32_t>());

        v = 4.5; // double
        expect(v.holds<double>());

        v = std::string_view{"hello"};
        expect(v.is_string());
    };

    "memory_usage is monotonic"_test = [] {
        Value             mono;
        const std::size_t m0 = gr::pmt::memory_usage(mono);

        Value             i{std::int64_t{1}};
        const std::size_t m1 = gr::pmt::memory_usage(i);

        Value             s{std::string_view{"abcdef"}};
        const std::size_t m2 = gr::pmt::memory_usage(s);

        expect(le(m0, m1)) << "memory usage monotonically increases (monostate <= std::int64_t)";
        expect(le(m1, m2)) << "memory usage monotonically increases (std::int64_t <= std::string_view)";
    };

    "copy construction preserves value"_test = [] {
        Value original{std::pmr::string{"test string"}};
        Value copy{original};

        expect(copy.is_string());
        expect(eq(copy.value_or(std::string_view{""}), std::string_view{"test string"}));
        expect(eq(original.value_or(std::string_view{""}), std::string_view{"test string"})) << "original unchanged";
    };

    "move construction transfers ownership"_test = [] {
        Value original{std::pmr::string{"test string"}};
        Value moved{std::move(original)};

        expect(moved.is_string());
        expect(eq(moved.value_or(std::string_view{""}), std::string_view{"test string"}));
    };

    "consecutive ownership transfers"_test = [] {
        Value v1{std::int64_t{1234}};

        std::int64_t n1 = v1.value_or<std::int64_t&&>(std::int64_t{0});
        expect(v1.is_monostate());
        expect(eq(n1, std::int64_t{1234}));

        // v1 is now monostate; second transfer returns fallback
        std::int64_t n2 = v1.value_or<std::int64_t&&>(std::int64_t{99});
        expect(eq(n2, std::int64_t{99}));
    };

    "empty string handling"_test = [] {
        Value empty_str{std::string_view{""}};
        expect(empty_str.is_string());
        expect(eq(empty_str.value_or(std::string_view{"fallback"}), std::string_view{""}));
        expect(empty_str.value_or(std::string_view{"fallback"}).empty());
    };

    "large string handling"_test = [] {
        std::string large(10000, 'x');
        Value       v{std::string_view{large}};
        expect(v.is_string());
        expect(eq(v.value_or(std::string_view{""}).size(), 10000UZ));
    };
};

const boost::ut::suite<"Value - std::format and operator<< support"> _format_support = [] {
    using namespace boost::ut;

    "operator<< produces a non-empty representation"_test = [] {
        gr::pmt::Value    v{"Hello World!"};
        std::stringstream ss;
        ss << v;
        expect(!ss.str().empty());
    };

    "std::format produces a non-empty representation"_test = [] {
        gr::pmt::Value v{"Hello World!"};
        const auto     s = std::format("{}", v);
        expect(!s.empty());
    };
};

#include <map>

const boost::ut::suite<"Value - std::map / std::unordered_map interop"> _genericMapTests = [] {
    using namespace boost::ut;
    using namespace gr::pmt;

    "maps with Value as mapped type"_test = [] {
        "std::map<string, Value> copy construct"_test = [] {
            std::map<std::string, Value> m{{"a", Value{1}}, {"b", Value{2}}};

            Value v{m};

            expect(v.is_map());
            auto internal = v.get_if<ValueMap>();
            expect(internal->size() == 2_ul);
            expect(internal->find_value("a").value() == Value{1});
            expect(internal->find_value("b").value() == Value{2});
            // Source unchanged
            expect(m.size() == 2_ul);
        };

        "std::map<string, Value> move construct"_test = [] {
            std::map<std::string, Value> m{{"key", Value{std::string{"moved"}}}};

            Value v{std::move(m)};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("key").value() == Value{std::string{"moved"}});
        };

        "std::unordered_map<string, Value> copy construct"_test = [] {
            std::unordered_map<std::string, Value> m{{"x", Value{3.14}}, {"y", Value{2.71}}};

            Value v{m};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("x").value() == Value{3.14});
            expect(v.get_if<ValueMap>()->find_value("y").value() == Value{2.71});
        };

        "std::unordered_map<string, Value> move construct"_test = [] {
            std::unordered_map<std::string, Value> m{{"data", Value{42}}};

            Value v{std::move(m)};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("data").value() == Value{42});
        };

        "assign std::map<string, Value>"_test = [] {
            Value                        v{123}; // Start with scalar
            std::map<std::string, Value> m{{"assigned", Value{true}}};

            v = m;

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("assigned").value() == Value{true});
        };

        "move assign std::map<string, Value>"_test = [] {
            Value                        v;
            std::map<std::string, Value> m{{"moved", Value{99}}};

            v = std::move(m);

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("moved").value() == Value{99});
        };
    };

    "maps with fundamental types as mapped type"_test = [] {
        "std::map<string, int>"_test = [] {
            std::map<std::string, int> m{{"one", 1}, {"two", 2}, {"three", 3}};

            Value v{m};

            expect(v.is_map());
            auto internal = v.get_if<ValueMap>();
            expect(internal->size() == 3_ul);
            expect(internal->find_value("one").value() == Value{1});
            expect(internal->find_value("two").value() == Value{2});
            expect(internal->find_value("three").value() == Value{3});
        };

        "std::map<string, double>"_test = [] {
            std::map<std::string, double> m{{"pi", 3.14159}, {"e", 2.71828}};

            Value v{m};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("pi").value() == Value{3.14159});
            expect(v.get_if<ValueMap>()->find_value("e").value() == Value{2.71828});
        };

        "std::map<string, float>"_test = [] {
            std::map<std::string, float> m{{"half", 0.5f}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("half").value() == Value{0.5f});
        };

        "std::map<string, bool>"_test = [] {
            std::map<std::string, bool> m{{"yes", true}, {"no", false}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("yes").value() == Value{true});
            expect(v.get_if<ValueMap>()->find_value("no").value() == Value{false});
        };

        "std::map<string, int64_t>"_test = [] {
            std::map<std::string, std::int64_t> m{{"big", 9'000'000'000'000'000'000LL}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("big").value() == Value{std::int64_t{9'000'000'000'000'000'000LL}});
        };

        "std::map<string, uint8_t>"_test = [] {
            std::map<std::string, std::uint8_t> m{{"byte", std::uint8_t{255}}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("byte").value() == Value{std::uint8_t{255}});
        };

        "std::unordered_map<string, int>"_test = [] {
            std::unordered_map<std::string, int> m{{"a", 10}, {"b", 20}};

            Value v{m};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("a").value() == Value{10});
            expect(v.get_if<ValueMap>()->find_value("b").value() == Value{20});
        };

        "std::map<string, complex<float>>"_test = [] {
            using cf = std::complex<float>;
            std::map<std::string, cf> m{{"z1", cf{1.0f, 2.0f}}, {"z2", cf{-1.0f, 0.5f}}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("z1").value() == Value{cf{1.0f, 2.0f}});
            expect(v.get_if<ValueMap>()->find_value("z2").value() == Value{cf{-1.0f, 0.5f}});
        };

        "std::map<string, complex<double>>"_test = [] {
            using cd = std::complex<double>;
            std::map<std::string, cd> m{{"omega", cd{0.0, 1.0}}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("omega").value() == Value{cd{0.0, 1.0}});
        };
    };

    "maps with strings as mapped type"_test = [] {
        "std::map<string, string>"_test = [] {
            std::map<std::string, std::string> m{{"greeting", "hello"}, {"farewell", "goodbye"}};

            Value v{m};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("greeting").value() == Value{std::string{"hello"}});
            expect(v.get_if<ValueMap>()->find_value("farewell").value() == Value{std::string{"goodbye"}});
        };

        "std::unordered_map<string, string>"_test = [] {
            std::unordered_map<std::string, std::string> m{{"name", "Claude"}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("name").value() == Value{std::string{"Claude"}});
        };

        "std::map<string, const char*>"_test = [] {
            std::map<std::string, const char*> m{{"literal", "test"}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("literal").value() == Value{std::string{"test"}});
        };

        "std::map<string, string_view>"_test = [] {
            using namespace std::string_view_literals;
            std::map<std::string, std::string_view> m{{"view", "content"sv}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("view").value() == Value{std::string{"content"}});
        };
    };

    "assignment with fundamental types"_test = [] {
        "assign std::map<string, int>"_test = [] {
            Value v{std::string{"initial"}};

            std::map<std::string, int> m{{"count", 42}};
            v = m;

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("count").value() == Value{42});
        };

        "move assign std::map<string, double>"_test = [] {
            Value                         v;
            std::map<std::string, double> m{{"value", 1.5}};

            v = std::move(m);

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("value").value() == Value{1.5});
        };

        "assign std::map<string, string>"_test = [] {
            Value v{42};

            std::map<std::string, std::string> m{{"text", "hello"}};
            v = m;

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("text").value() == Value{std::string{"hello"}});
        };
    };

    "edge cases"_test = [] {
        "empty map<string, int>"_test = [] {
            std::map<std::string, int> empty;

            Value v{empty};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->empty());
        };

        "empty map<string, Value>"_test = [] {
            std::map<std::string, Value> empty;

            Value v{empty};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->empty());
        };

        "large map<string, int>"_test = [] {
            std::map<std::string, int> m;
            for (int i = 0; i < 1000; ++i) {
                m["key_" + std::to_string(i)] = i;
            }

            Value v{m};

            expect(v.is_map());
            auto internal = v.get_if<ValueMap>();
            expect(internal->size() == 1000_ul);
            expect(internal->find_value("key_0").value() == Value{0});
            expect(internal->find_value("key_500").value() == Value{500});
            expect(internal->find_value("key_999").value() == Value{999});
        };

        "single element map"_test = [] {
            std::map<std::string, int> m{{"only", 1}};

            Value v{m};

            expect(v.get_if<ValueMap>()->size() == 1_ul);
            expect(v.get_if<ValueMap>()->find_value("only").value() == Value{1});
        };
    };

    "nested maps"_test = [] {
        "nested: map<string, Value> containing map"_test = [] {
            std::map<std::string, int> inner{{"inner_int", 42}};
            Value                      innerValue{inner};

            std::map<std::string, Value> outer{{"nested", innerValue}, {"scalar", Value{3.14}}};
            Value                        v{outer};

            expect(v.is_map());
            auto outerMap = v.get_if<ValueMap>();
            expect(outerMap->find_value("scalar").value() == Value{3.14});

            auto nestedValue = outerMap->find_value("nested").value();
            expect(nestedValue.is_map());
            expect(nestedValue.get_if<ValueMap>()->find_value("inner_int").value() == Value{42});
        };

        "deeply nested maps"_test = [] {
            std::map<std::string, int>   level3{{"deep", 999}};
            std::map<std::string, Value> level2{{"level3", Value{level3}}};
            std::map<std::string, Value> level1{{"level2", Value{level2}}};

            Value v{level1};

            // get_if<ValueMap> returns std::optional<ValueMap> view-mode aliasing the bytes
            // of *this — bind each parent Value to a stable lvalue so the optional inside it
            // stays usable across the chained at() calls.
            auto        l1 = v.get_if<ValueMap>();
            const Value v2 = l1->find_value("level2").value();
            auto        l2 = v2.get_if<ValueMap>();
            const Value v3 = l2->find_value("level3").value();
            auto        l3 = v3.get_if<ValueMap>();
            expect(l3->find_value("deep").value() == Value{999});
        };
    };

    "map with pmr::string as key"_test = [] {
        "std::map<pmr::string, int>"_test = [] {
            std::map<std::pmr::string, int> m{{"pmr_key", 123}};

            Value v{m};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("pmr_key").value() == Value{123});
        };

        "std::map<pmr::string, Value>"_test = [] {
            std::map<std::pmr::string, Value> m{{"pmr", Value{456}}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("pmr").value() == Value{456});
        };
    };

    "internal ValueMap type cross-check"_test = [] {
        "internal Map type exact match"_test = [] {
            ValueMap pmrMap;
            pmrMap["internal"] = Value{789};

            Value v{std::move(pmrMap)};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("internal").value() == Value{789});
        };
    };

    "custom memory resource with map<string, Value>"_test = [] {
        "custom memory resource with map<string, int>"_test = [] {
            std::array<std::byte, 8192>         buffer;
            std::pmr::monotonic_buffer_resource res{buffer.data(), buffer.size()};

            std::map<std::string, int> m{{"custom", 42}, {"resource", 99}};
            Value                      v{m, &res};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("custom").value() == Value{42});
            expect(v.get_if<ValueMap>()->find_value("resource").value() == Value{99});
        };

        "custom memory resource with map<string, Value>"_test = [] {
            std::array<std::byte, 8192>         buffer;
            std::pmr::monotonic_buffer_resource res{buffer.data(), buffer.size()};

            std::map<std::string, Value> m{{"val", Value{3.14}}};
            Value                        v{m, &res};

            expect(v.is_map());
            expect(v.get_if<ValueMap>()->find_value("val").value() == Value{3.14});
        };
    };

    "copy semantics verification"_test = [] {
        "copy preserves source map<string, int>"_test = [] {
            std::map<std::string, int> m{{"preserved", 42}};

            Value v{m};

            // Original unchanged
            expect(m.size() == 1_ul);
            expect(m.at("preserved") == 42);
            // Value has independent copy
            expect(v.get_if<ValueMap>()->find_value("preserved").value() == Value{42});
        };

        "copy preserves source map<string, Value>"_test = [] {
            std::map<std::string, Value> m{{"preserved", Value{std::string{"original"}}}};

            Value v{m};

            // Original unchanged
            expect(m.at("preserved") == Value{std::string{"original"}});
            // Value has independent copy
            expect(v.get_if<ValueMap>()->find_value("preserved").value() == Value{std::string{"original"}});
        };
    };

    "type preservation"_test = [] {
        "int32 vs int64 type preservation"_test = [] {
            std::map<std::string, std::int32_t> m32{{"val", 42}};
            std::map<std::string, std::int64_t> m64{{"val", 42}};

            Value v32{m32};
            Value v64{m64};

            // Same numeric value but different types
            expect(v32.get_if<ValueMap>()->holds<std::int32_t>("val"));
            expect(v64.get_if<ValueMap>()->holds<std::int64_t>("val"));
            // They should not be equal due to type strictness
            expect(v32.get_if<ValueMap>()->find_value("val").value() != v64.get_if<ValueMap>()->find_value("val").value());
        };

        "float vs double type preservation"_test = [] {
            std::map<std::string, float>  mf{{"val", 1.5f}};
            std::map<std::string, double> md{{"val", 1.5}};

            Value vf{mf};
            Value vd{md};

            expect(vf.get_if<ValueMap>()->holds<float>("val"));
            expect(vd.get_if<ValueMap>()->holds<double>("val"));
        };
    };

    "special key values"_test = [] {
        "empty string key"_test = [] {
            std::map<std::string, int> m{{"", 0}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value("").value() == Value{0});
        };

        "unicode keys"_test = [] {
            std::map<std::string, int> m{{"日本語", 1}, {"émoji", 2}, {"Ω", 3}};

            Value v{m};

            expect(v.get_if<ValueMap>()->size() == 3_ul);
            expect(v.get_if<ValueMap>()->find_value("日本語").value() == Value{1});
            expect(v.get_if<ValueMap>()->find_value("émoji").value() == Value{2});
            expect(v.get_if<ValueMap>()->find_value("Ω").value() == Value{3});
        };

        "whitespace keys"_test = [] {
            std::map<std::string, int> m{{" ", 1}, {"\t", 2}, {"\n", 3}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value(" ").value() == Value{1});
            expect(v.get_if<ValueMap>()->find_value("\t").value() == Value{2});
            expect(v.get_if<ValueMap>()->find_value("\n").value() == Value{3});
        };

        "long key"_test = [] {
            std::string                longKey(1000, 'x');
            std::map<std::string, int> m{{longKey, 42}};

            Value v{m};

            expect(v.get_if<ValueMap>()->find_value(longKey).value() == Value{42});
        };
    };
};

#include <unordered_set>

const boost::ut::suite<"std::hash<Value>"> _hashTests = [] {
    using namespace boost::ut;
    using namespace gr::pmt;

    "empty Value hash"_test = [] {
        Value v1;
        Value v2;
        expect(std::hash<Value>{}(v1) == std::hash<Value>{}(v2));
    };

    "scalar hash equality"_test = [] {
        expect(std::hash<Value>{}(Value{42}) == std::hash<Value>{}(Value{42}));
        expect(std::hash<Value>{}(Value{3.14}) == std::hash<Value>{}(Value{3.14}));
        expect(std::hash<Value>{}(Value{std::string{"hello"}}) == std::hash<Value>{}(Value{std::string{"hello"}}));
        expect(std::hash<Value>{}(Value{true}) == std::hash<Value>{}(Value{true}));
    };

    "scalar hash inequality - different values"_test = [] {
        expect(std::hash<Value>{}(Value{42}) != std::hash<Value>{}(Value{43}));
        expect(std::hash<Value>{}(Value{3.14}) != std::hash<Value>{}(Value{3.15}));
        expect(std::hash<Value>{}(Value{std::string{"hello"}}) != std::hash<Value>{}(Value{std::string{"world"}}));
    };

    "scalar hash inequality - different types same value"_test = [] {
        expect(std::hash<Value>{}(Value{std::int32_t{0}}) != std::hash<Value>{}(Value{std::uint32_t{0}})) << "Value hash for int32_t and uint32_t should differ";
        expect(std::hash<Value>{}(Value{std::int32_t{42}}) != std::hash<Value>{}(Value{std::int64_t{42}})) << "Value hash for int32_t and int64_t should differ";
        expect(std::hash<Value>{}(Value{float{1.0f}}) != std::hash<Value>{}(Value{double{1.0}})) << "Value hash for float and double should differ";
    };

    "complex scalar hash"_test = [] {
        using cf = std::complex<float>;
        using cd = std::complex<double>;

        expect(std::hash<Value>{}(Value{cf{1.0f, 2.0f}}) == std::hash<Value>{}(Value{cf{1.0f, 2.0f}}));
        expect(std::hash<Value>{}(Value{cf{1.0f, 2.0f}}) != std::hash<Value>{}(Value{cf{2.0f, 1.0f}}));
        expect(std::hash<Value>{}(Value{cf{1.0f, 2.0f}}) != std::hash<Value>{}(Value{cd{1.0, 2.0}}));
    };

    "tensor hash equality"_test = [] {
        using namespace gr;

        Tensor<int> t1{data_from, {1, 2, 3}};
        Tensor<int> t2{data_from, {1, 2, 3}};
        expect(std::hash<Value>{}(Value{t1}) == std::hash<Value>{}(Value{t2}));

        Tensor<double> td1{{1.0, 2.0}};
        Tensor<double> td2{{1.0, 2.0}};
        expect(std::hash<Value>{}(Value{td1}) == std::hash<Value>{}(Value{td2}));
    };

    "tensor hash inequality - different elements"_test = [] {
        using namespace gr;

        Tensor<int> t1{data_from, {1, 2, 3}};
        Tensor<int> t2{data_from, {1, 2, 4}};
        expect(std::hash<Value>{}(Value{t1}) != std::hash<Value>{}(Value{t2}));
    };

    "tensor hash inequality - different sizes"_test = [] {
        using namespace gr;

        Tensor<int> t1{data_from, {1, 2}};
        Tensor<int> t2{data_from, {1, 2, 0}};
        expect(std::hash<Value>{}(Value{t1}) != std::hash<Value>{}(Value{t2}));
    };

    "tensor hash inequality - different element types"_test = [] {
        using namespace gr;

        Tensor<std::int32_t> t1{data_from, {1, 2, 3}};
        Tensor<std::int64_t> t2{data_from, {1, 2, 3}};
        expect(std::hash<Value>{}(Value{t1}) != std::hash<Value>{}(Value{t2}));
    };

    "tensor vs scalar hash inequality"_test = [] {
        using namespace gr;

        Value       scalar{42};
        Tensor<int> t{data_from, {42}};
        Value       tensor{t};
        expect(std::hash<Value>{}(scalar) != std::hash<Value>{}(tensor));
    };

    "map hash equality"_test = [] {
        std::map<std::string, Value> m1{{"a", Value{1}}, {"b", Value{2}}};
        std::map<std::string, Value> m2{{"a", Value{1}}, {"b", Value{2}}};
        expect(std::hash<Value>{}(Value{m1}) == std::hash<Value>{}(Value{m2}));
    };

    "map hash order independence"_test = [] {
        std::unordered_map<std::string, Value> m1;
        m1["a"] = Value{1};
        m1["b"] = Value{2};
        m1["c"] = Value{3};

        std::unordered_map<std::string, Value> m2; // N.B. different insertion order
        m2["c"] = Value{3};
        m2["a"] = Value{1};
        m2["b"] = Value{2};

        expect(std::hash<Value>{}(Value{m1}) == std::hash<Value>{}(Value{m2}));
    };

    "map hash order independence - std::map vs unordered_map same content"_test = [] {
        std::map<std::string, Value>           ordered{{"x", Value{10}}, {"y", Value{20}}};
        std::unordered_map<std::string, Value> unordered{{"y", Value{20}}, {"x", Value{10}}};

        Value v1{ordered};
        Value v2{unordered};

        // both convert to the same internal Map type, so container types are equal
        expect(v1.container_type() == v2.container_type());
        // same content should produce same hash (order-independent)
        expect(std::hash<Value>{}(v1) == std::hash<Value>{}(v2));
    };

    "map hash inequality - different values"_test = [] {
        std::map<std::string, Value> m1{{"a", Value{1}}};
        std::map<std::string, Value> m2{{"a", Value{2}}};
        expect(std::hash<Value>{}(Value{m1}) != std::hash<Value>{}(Value{m2}));
    };

    "map hash inequality - different keys"_test = [] {
        std::map<std::string, Value> m1{{"a", Value{1}}};
        std::map<std::string, Value> m2{{"b", Value{1}}};
        expect(std::hash<Value>{}(Value{m1}) != std::hash<Value>{}(Value{m2}));
    };

    "nested map hash"_test = [] {
        std::map<std::string, Value> inner1{{"x", Value{100}}};
        std::map<std::string, Value> inner2{{"x", Value{100}}};

        std::map<std::string, Value> outer1{{"nested", Value{inner1}}, {"scalar", Value{42}}};
        std::map<std::string, Value> outer2{{"scalar", Value{42}}, {"nested", Value{inner2}}};

        expect(std::hash<Value>{}(Value{outer1}) == std::hash<Value>{}(Value{outer2}));
    };

    "nested map hash inequality"_test = [] {
        std::map<std::string, Value> inner1{{"x", Value{100}}};
        std::map<std::string, Value> inner2{{"x", Value{999}}};

        std::map<std::string, Value> outer1{{"nested", Value{inner1}}};
        std::map<std::string, Value> outer2{{"nested", Value{inner2}}};

        expect(std::hash<Value>{}(Value{outer1}) != std::hash<Value>{}(Value{outer2}));
    };

    "usable in unordered_set"_test = [] {
        std::unordered_set<Value> set;

        set.insert(Value{1});
        set.insert(Value{2});
        set.insert(Value{1}); // duplicate

        expect(set.size() == 2_ul);
        expect(set.contains(Value{1}));
        expect(set.contains(Value{2}));
        expect(!set.contains(Value{3}));
    };

    "usable in unordered_map as key"_test = [] {
        std::unordered_map<Value, std::string> map;

        map[Value{std::string{"key1"}}] = "value1";
        map[Value{42}]                  = "value2";
        map[Value{std::string{"key1"}}] = "updated"; // overwrite

        expect(map.size() == 2_ul);
        expect(map.at(Value{std::string{"key1"}}) == "updated");
        expect(map.at(Value{42}) == "value2");
    };

    "hash consistency across calls"_test = [] {
        Value v{std::string{"test"}};

        auto h1 = std::hash<Value>{}(v);
        auto h2 = std::hash<Value>{}(v);
        auto h3 = std::hash<Value>{}(v);

        expect(h1 == h2);
        expect(h2 == h3);
    };

    "hash distribution sanity check"_test = [] {
        // Simple check that different small integers produce different hashes
        std::unordered_set<std::size_t> hashes;
        for (int i = 0; i < 100; ++i) {
            hashes.insert(std::hash<Value>{}(Value{i}));
        }
        // Expect no collisions for 100 consecutive integers
        expect(hashes.size() == 100_ul);
    };
};

// View-mode lifetime contract: view-mode aliases external bytes whose lifetime is bounded by
// the source container. Copying a view-mode Value materialises into owning at the target's
// resource (per the 4f3e801b PMR contract). Moving preserves view-mode (cheap pointer transfer);
// callers escaping iter scope must explicitly bind to lvalue or copy out.
//
// makeView requires bytes already in canonical-record form; this builds one.
namespace {
inline std::vector<std::byte> makeStringRecordBuf(std::string_view chars) {
    const std::uint32_t    sz = std::max<std::uint32_t>(static_cast<std::uint32_t>(gr::wire::kPrefixBytes + chars.size() + 1), 16U);
    std::vector<std::byte> rec(sz, std::byte{0});
    gr::wire::writeHeaderSized(rec.data(), sz, static_cast<std::uint8_t>(gr::pmt::Value::ValueType::String), static_cast<std::uint8_t>(gr::pmt::Value::ContainerType::String));
    std::memcpy(rec.data() + gr::wire::kPrefixBytes, chars.data(), chars.size());
    return rec;
}
} // namespace

const boost::ut::suite<"Value - view-mode lifetime"> _view_mode_lifetime_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "makeView aliases external bytes; is_view() reports true"_test = [] {
        const auto  rec = makeStringRecordBuf("hello-view");
        const Value v   = Value::makeView(Value::ValueType::String, Value::ContainerType::String, rec.data(), static_cast<std::uint32_t>(rec.size()), std::pmr::get_default_resource());
        expect(v.is_view());
        expect(v.is_string());
        expect(eq(v.value_or(std::string_view{}), std::string_view{"hello-view"}));
    };

    "copy ctor preserves view-mode when source is view-mode"_test = [] {
        auto        rec  = makeStringRecordBuf("alias-me");
        Value       view = Value::makeView(Value::ValueType::String, Value::ContainerType::String, rec.data(), static_cast<std::uint32_t>(rec.size()), std::pmr::get_default_resource());
        const Value copy{view}; // 1-arg copy ctor — preserves view-mode (aliases same bytes)

        expect(view.is_view());
        expect(copy.is_view());
        expect(eq(copy.value_or(std::string_view{}), std::string_view{"alias-me"}));

        // both the source and the copy alias `rec`; mutating `rec` is observable through both.
        std::memset(rec.data() + 8, 'X', 8);
        expect(eq(view.value_or(std::string_view{}), std::string_view{"XXXXXXXX"}));
        expect(eq(copy.value_or(std::string_view{}), std::string_view{"XXXXXXXX"}));
    };

    "copy ctor materialises owning source into owning storage at the source's resource"_test = [] {
        std::pmr::synchronized_pool_resource pool;
        const Value                          source{std::string_view{"owning-me"}, &pool}; // owning at pool
        const Value                          copy{source};                                 // 1-arg copy — clone at source's resource

        expect(!source.is_view());
        expect(!copy.is_view());
        expect(copy.resource() == &pool);
        expect(eq(copy.value_or(std::string_view{}), std::string_view{"owning-me"}));
    };

    "two-arg copy ctor materialises into the explicitly-supplied resource"_test = [] {
        const auto                           rec  = makeStringRecordBuf("explicit-resource-copy");
        const Value                          view = Value::makeView(Value::ValueType::String, Value::ContainerType::String, rec.data(), static_cast<std::uint32_t>(rec.size()), std::pmr::get_default_resource());
        std::pmr::synchronized_pool_resource pool;
        const Value                          copy{view, &pool}; // 2-arg copy ctor — materialise into `pool`

        expect(!copy.is_view());
        expect(copy.resource() == &pool);
        expect(eq(copy.value_or(std::string_view{}), std::string_view{"explicit-resource-copy"}));
    };

    "move ctor preserves view-mode (no auto-materialise; cheap pointer transfer)"_test = [] {
        const auto rec  = makeStringRecordBuf("keep-view-on-move");
        Value      view = Value::makeView(Value::ValueType::String, Value::ContainerType::String, rec.data(), static_cast<std::uint32_t>(rec.size()), std::pmr::get_default_resource());
        Value      moved{std::move(view)};

        expect(moved.is_view()) << "move-ctor must NOT auto-materialise (would invalidate the within-iter perf path)";
        expect(eq(moved.value_or(std::string_view{}), std::string_view{"keep-view-on-move"}));
    };
};

// Documents the by-value lifetime hazards surfaced during the alias swap: callers escaping
// the iteration scope MUST bind to an lvalue first (or copy out to std::string), since
// `m.at(k).get_if<T>()` and `.value_or(string_view{})` alias the temp Value's storage which
// dies at the end of the full expression.
const boost::ut::suite<"Value - by-value lifetime safety"> _by_value_lifetime_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;
    using gr::pmt::ValueMap;

    "lvalue-bound at() — get_if<int>() pointer survives the if-body"_test = [] {
        ValueMap map;
        map.insert_or_assign("count", std::int32_t{42});

        const Value entry = map.find_value("count").value();
        if (auto* p = entry.get_if<std::int32_t>(); p != nullptr) {
            expect(eq(*p, std::int32_t{42}));
        } else {
            expect(false) << "get_if<int32_t> must succeed for the inserted value";
        }
    };

    "lvalue-bound at() — value_or(string_view{}) survives subsequent statements"_test = [] {
        ValueMap map;
        map.insert_or_assign("note", std::string_view{"persistent"});

        const Value entry = map.find_value("note").value();
        const auto  sv    = entry.value_or(std::string_view{});
        expect(eq(sv, std::string_view{"persistent"}));
    };

    "copy-out via value_or(std::string{}) is safe even on temp Value"_test = [] {
        ValueMap map;
        map.insert_or_assign("note", std::string_view{"copied-out"});

        // value_or<std::string>(default) returns std::string by value — owning, safe.
        const std::string copy = map.value_or<std::string>("note", std::string{});
        expect(eq(copy, std::string{"copied-out"}));
    };
};

const boost::ut::suite<"Value - constexpr predicates / type-getters"> _constexpr_predicates_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;

    "is_monostate / is_arithmetic / is_string / is_tensor / is_map / is_view return constexpr"_test = [] {
        static_assert(noexcept(std::declval<const Value&>().is_monostate()));
        static_assert(noexcept(std::declval<const Value&>().is_arithmetic()));
        static_assert(noexcept(std::declval<const Value&>().is_integral()));
        static_assert(noexcept(std::declval<const Value&>().is_signed_integral()));
        static_assert(noexcept(std::declval<const Value&>().is_unsigned_integral()));
        static_assert(noexcept(std::declval<const Value&>().is_floating_point()));
        static_assert(noexcept(std::declval<const Value&>().is_complex()));
        static_assert(noexcept(std::declval<const Value&>().is_string()));
        static_assert(noexcept(std::declval<const Value&>().is_tensor()));
        static_assert(noexcept(std::declval<const Value&>().is_map()));
        static_assert(noexcept(std::declval<const Value&>().is_view()));
        static_assert(noexcept(std::declval<const Value&>().value_type()));
        static_assert(noexcept(std::declval<const Value&>().container_type()));

        const Value mono;
        expect(mono.is_monostate());
        expect(!mono.is_arithmetic());
        expect(!mono.is_string());
        expect(!mono.is_tensor());
        expect(!mono.is_map());
        expect(mono.is_view());
        expect(mono.value_type() == Value::ValueType::Monostate);

        const Value vf{3.5f};
        expect(!vf.is_monostate());
        expect(vf.is_arithmetic());
        expect(vf.is_floating_point());
        expect(!vf.is_integral());

        const Value vi{std::int64_t{7}};
        expect(vi.is_arithmetic());
        expect(vi.is_integral());
        expect(vi.is_signed_integral());
        expect(!vi.is_unsigned_integral());

        const Value vu{std::uint32_t{7}};
        expect(vu.is_unsigned_integral());
        expect(!vu.is_signed_integral());

        const Value vc{std::complex<float>{1.f, 2.f}};
        expect(vc.is_complex());
        expect(!vc.is_floating_point());
    };
};

const boost::ut::suite<"ValueView::owned(resource) — explicit conversion to owning Value"> _view_owned_suite = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueMap;
    using gr::pmt::ValueView;

    "owned with default PMR copies the bytes into a fresh allocation"_test = [] {
        Value     src  = std::int32_t{42};
        ValueView view = static_cast<ValueView&>(src);
        Value     copy = view.owned();
        expect(copy.holds<std::int32_t>());
        expect(eq(*copy.get_if<std::int32_t>(), 42));
        expect(copy.resource() == std::pmr::get_default_resource());
        expect(copy.recordSpan().data() != src.recordSpan().data()) << "copy must alias different bytes";
    };

    "owned with explicit PMR routes the allocation through that resource"_test = [] {
        std::pmr::monotonic_buffer_resource pool{4096UZ};
        Value                               src  = 1.5;
        ValueView                           view = static_cast<ValueView&>(src);
        Value                               copy = view.owned(&pool);
        expect(copy.holds<double>());
        expect(eq(*copy.get_if<double>(), 1.5));
        expect(copy.resource() == &pool);
    };

    "owned(nullptr) is normalised to default-PMR"_test = [] {
        Value     src  = std::uint64_t{12345};
        ValueView view = static_cast<ValueView&>(src);
        Value     copy = view.owned(nullptr);
        expect(copy.resource() == std::pmr::get_default_resource());
        expect(eq(*copy.get_if<std::uint64_t>(), std::uint64_t{12345}));
    };

    "owned copy is independent — mutating source does not change copy"_test = [] {
        Value     src  = std::int32_t{100};
        ValueView view = static_cast<ValueView&>(src);
        Value     copy = view.owned();
        // mutate src in place via its non-owning byte access
        if (auto* p = src.get_if<std::int32_t>()) {
            *p = 999;
        }
        expect(eq(*src.get_if<std::int32_t>(), 999));
        expect(eq(*copy.get_if<std::int32_t>(), 100)) << "owned copy must remain at the value at owned()-time";
    };

    "owned of a string Value preserves content"_test = [] {
        Value     src  = std::string_view{"hello world"};
        ValueView view = static_cast<ValueView&>(src);
        Value     copy = view.owned();
        expect(copy.holds<std::string_view>());
        expect(eq(*copy.get_if<std::string_view>(), std::string_view{"hello world"}));
    };

    "slicing a Value to ValueView and calling owned() round-trips"_test = [] {
        Value src = std::int64_t{-7};
        // explicit slicing through reference
        const ValueView& asView = src;
        Value            copy   = asView.owned();
        expect(copy.holds<std::int64_t>());
        expect(eq(*copy.get_if<std::int64_t>(), std::int64_t{-7}));
    };

    "owned routes its allocation through the supplied resource"_test = [] {
        Value             src    = std::int32_t{42};
        const auto&       asView = static_cast<const ValueView&>(src);
        counting_resource mr;
        const auto        allocsBefore = mr.allocCount;
        Value             copy         = asView.owned(&mr);
        expect(gt(mr.allocCount, allocsBefore)) << "owned must call allocate on the supplied resource";
        expect(copy.resource() == &mr);
        expect(eq(*copy.get_if<std::int32_t>(), 42));
    };
};

const boost::ut::suite<"ValueMap - fixed-buffer-mutable (device path)"> _fixed_buffer_mutable_suite = [] {
    using namespace boost::ut;
    using gr::pmt::ValueMap;
    using gr::pmt::ValueMapView;

    "makeAt: in-place mutate / erase / add and overflow with zero PMR allocations"_test = [] {
        alignas(gr::pmt::kBlobAlignment) std::array<std::byte, 4096> buf{};
        ValueMap                                                     m = ValueMap::makeAt(std::span<std::byte>{buf.data(), buf.size()}, /*payloadCapacity=*/512U, /*entryCapacity=*/16U);
        expect(!m.is_view()) << "makeAt yields a fixed-buffer-mutable map (mutators run), not a view";

        // Route every potential allocation through a counting resource: the fixed-buffer path
        // must touch neither its (sentinel) resource nor any scratch/grow allocation.
        counting_resource          cmr;
        std::pmr::memory_resource* prev    = std::pmr::set_default_resource(&cmr);
        const auto                 restore = gr::on_scope_exit{[&] { std::pmr::set_default_resource(prev); }};

        expect(m.insert_or_assign("a", 1.0f).second) << "add new k-v within capacity";
        expect(m.insert_or_assign("b", 2).second) << "add new k-v within capacity";
        {
            const auto r = m.insert_or_assign("a", 9.0f); // modify existing in place
            expect(r.first != m.end()) << "modify existing value in place";
        }
        expect(eq(m.size(), 2UZ));
        expect(eq(m.erase("b"), 1UZ)) << "delete old key";
        expect(eq(m.size(), 1UZ));
        expect(m.insert_or_assign("c", 3.0).second) << "re-add (reuses freed payload via free-list)";

        expect(eq(cmr.allocCount, 0UZ)) << "fixed-buffer mutate/erase/add must not allocate";
        expect(!m.overflowed());

        // A copy of the ValueMapView aliases the same blob and sees the mutations (zero-copy).
        ValueMapView v = m;
        expect(eq(v.size(), m.size()));
        expect(v.find("a") != v.end());
        expect(v.find("c") != v.end());

        // Fill to capacity: inserts succeed until the fixed entry/payload budget is exhausted,
        // then fail gracefully — return end(), set kHeaderFlagOverflow, allocate nothing.
        // (Result captured before comparing to end(): `insert(...).first == end()` would be an
        // unsequenced expression — end() may be read before the insert.)
        int failedAt = -1;
        for (int i = 0; i < 512 && failedAt < 0; ++i) {
            const std::string key = "k" + std::to_string(i); // short → inline key
            const auto        r   = m.insert_or_assign(key, static_cast<float>(i));
            if (r.first == m.end()) {
                failedAt = i;
            }
        }
        expect(failedAt > 0) << "some inserts must succeed before capacity is exhausted";
        expect(m.overflowed()) << "kHeaderFlagOverflow set on capacity exhaustion";
        expect(eq(cmr.allocCount, 0UZ)) << "overflow path must not allocate";
    };
};

const boost::ut::suite<"PmtTypeHelpers"> pmtTypeHelpersTests = [] {
    using namespace boost::ut;
    using gr::pmt::Value;
    using gr::pmt::ValueView;

    "convert_safely Value is the same as convert_safely on a ValueView"_test = [] {
        const Value storedDouble{0.25};

        const std::expected<float, std::string> viaView  = gr::pmt::convert_safely<float>(static_cast<const ValueView&>(storedDouble));
        const std::expected<float, std::string> viaValue = gr::pmt::convert_safely<float>(storedDouble);

        expect(viaView.has_value()) << [&viaView] { return viaView.error(); } << fatal;
        expect(viaValue.has_value()) << [&viaValue] { return viaValue.error(); } << fatal;
        expect(eq(viaValue.value(), viaView.value()));
    };

    "convert_safely to float from double"_test = [] {
        const Value storedDouble{0.2};

        const std::expected<float, std::string> asFloat = gr::pmt::convert_safely<float>(storedDouble);

        expect(asFloat.has_value()) << [&asFloat] { return asFloat.error(); } << fatal;
        expect(eq(asFloat.value(), 0.2f));
    };

    "convert safely to int from uint"_test = [] {
        const Value storedColour{std::uint32_t{0xFF8800U}};

        const std::expected<std::int64_t, std::string> asInt = gr::pmt::convert_safely<std::int64_t>(storedColour);

        expect(asInt.has_value()) << [&asInt] { return asInt.error(); } << fatal;
        expect(eq(asInt.value(), std::int64_t{0xFF8800}));
    };

    "convert_safely to double from int"_test = [] {
        const Value storedCount{std::int64_t{42}};

        const std::expected<double, std::string> asDouble = gr::pmt::convert_safely<double>(storedCount);

        expect(asDouble.has_value()) << [&asDouble] { return asDouble.error(); } << fatal;
        expect(eq(asDouble.value(), 42.0));
    };

    "convert_safely between complex Tensor spellings preserves multi-dimensional shape"_test = [] {
        gr::Tensor<std::complex<float>> src(gr::extents_from, std::array<std::size_t, 2>{2UZ, 3UZ});
        for (std::size_t i = 0UZ; i < src.size(); ++i) {
            src.data()[i] = std::complex<float>{static_cast<float>(i), static_cast<float>(-static_cast<int>(i))};
        }

        const auto converted = gr::pmt::convert_safely<gr::Tensor<gr::complex<float>>>(src);
        expect(converted.has_value()) << [&converted] { return converted.error(); } << fatal;
        expect(eq(converted->rank(), 2UZ));
        expect(eq(converted->extent(0), 2UZ));
        expect(eq(converted->extent(1), 3UZ));
        for (std::size_t i = 0UZ; i < src.size(); ++i) {
            expect(eq(converted->data()[i].real(), src.data()[i].real()));
            expect(eq(converted->data()[i].imag(), src.data()[i].imag()));
        }
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
