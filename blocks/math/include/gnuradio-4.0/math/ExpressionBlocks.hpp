#ifndef EXPRESSIONBLOCKS_HPP
#define EXPRESSIONBLOCKS_HPP

#include <algorithm>
#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/BlockGlyphs.hpp>
#include <gnuradio-4.0/BlockRegistry.hpp>

#include <gnuradio-4.0/algorithm/Expression.hpp>

namespace gr::blocks::math {

GR_REGISTER_BLOCK(gr::blocks::math::ExpressionSISO, [T], [ float, double ]);

template<typename T>
requires gr::algorithm::ExpressionValueType<T>
struct ExpressionSISO : Block<ExpressionSISO<T>> {
    using Description = Doc<R""(@brief evaluates a user-defined expression for each input sample (Single-Input-Single-Output, SISO).

This block uses ExprTK to compute a user-defined expression for each input sample.
The input sample is referenced by the variable `x`, and the output is produced as the evaluated expression.

Examples:

| expression                 | effect                                       |
| -------------------------- | -------------------------------------------- |
| `y := a * x + b`           | simple linear scaling                        |
| `a * x + b`                | as above, the 'y:=' is optional              |
| `y := sin(pi * x)`         | non-linear transformation                    |
| `y := y + 0.1*x`           | recursive IIR-like update using `y` as state |
| `y := clamp(-1.0, x, 1.0)` | clamping the input range                     |

For full syntax, conditionals, loops, and advanced features:

- see https://www.partow.net/programming/exprtk/index.html
- see https://github.com/ArashPartow/exprtk
)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kFunction>;

    PortIn<T>  in;
    PortOut<T> out;

    A<std::string, "expr string", Doc<"for syntax see: https://github.com/ArashPartow/exprtk">, Visible> expr_string = "clamp(-1.0, sin(2 * pi * x) + cos(x / 2 * pi), +1.0)";
    A<T, "a", Doc<"free parameter 'a' for use in expressions">>                                          param_a     = T(1.0);
    A<T, "b", Doc<"free parameter 'b' for use in expressions">>                                          param_b     = T(0.0);
    A<T, "c", Doc<"free parameter 'c' for use in expressions">>                                          param_c     = T(0.0);

    GR_MAKE_REFLECTABLE(ExpressionSISO, in, out, expr_string, param_a, param_b, param_c);

    gr::algorithm::Expression<T> _expression;
    T                            _in;
    T                            _out;

    std::expected<void, Error> initExpression() {
        gr::algorithm::Expression<T> expression;
        expression.bindVariable("x", _in);
        expression.bindVariable("y", _out);
        gr::algorithm::bindSettings(expression, *this);
        return expression.compile(expr_string.value).transform([&] {
            reset();
            _expression = std::move(expression);
        });
    }

    std::expected<void, Error> settingsChanged(const property_map& oldSettings, const property_map& newSettings) {
        if (lifecycle::isActive(this->state()) && gr::settings::changesValue(oldSettings, newSettings, "expr_string")) {
            return initExpression();
        }
        return {};
    }

    std::expected<void, Error> start() { return initExpression(); }

    void reset() {
        _in  = T(0);
        _out = T(0);
    }

    [[nodiscard]] constexpr T processOne(T input) {
        _in  = input;
        _out = _expression.evaluate(); // evaluate expression, _out == 'y' defined to allow for recursion
        return _out;
    }
};

GR_REGISTER_BLOCK(gr::blocks::math::ExpressionDISO, [T], [ float, double ]);

template<typename T>
requires gr::algorithm::ExpressionValueType<T>
struct ExpressionDISO : Block<ExpressionDISO<T>> {
    using Description = Doc<R""(@brief evaluates a user-defined expression from two input samples (Dual-Input-Single-Output, DISO).

This block uses ExprTK to compute a user-defined expression from two input samples.
The two input samples are referenced by variables `x` and `y`, and the output is `z` (the evaluated expression).

Examples:

| expression                             | effect                                     |
| -------------------------------------- | ------------------------------------------ |
| `z := a * (x + y)`                     | combining two inputs linearly              |
| `a * (x + y)`                          | as above, the `z :=` is optional          |
| `z := sin(x) * cos(y)`                 | more complex trigonometric transformations |
| `z := z + (x - y)`                     | recursive usage: `z` can store state       |
| `z := inrange(-1, x+y, 1) ? (x+y) : 0` | conditional logic                          |

For full syntax, conditionals, loops, and advanced features:

- see https://www.partow.net/programming/exprtk/index.html
- see https://github.com/ArashPartow/exprtk
)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kFunction>;

    PortIn<T>  in0;
    PortIn<T>  in1;
    PortOut<T> out;

    A<std::string, "expr string", Doc<"for syntax see: https://github.com/ArashPartow/exprtk">, Visible> expr_string = "a*(x+y)";
    A<T, "a", Doc<"free parameter 'a' for use in expressions">>                                          param_a     = T(1.0);
    A<T, "b", Doc<"free parameter 'b' for use in expressions">>                                          param_b     = T(0.0);
    A<T, "c", Doc<"free parameter 'c' for use in expressions">>                                          param_c     = T(0.0);

    GR_MAKE_REFLECTABLE(ExpressionDISO, in0, in1, out, expr_string, param_a, param_b, param_c);

    gr::algorithm::Expression<T> _expression;
    T                            _in0;
    T                            _in1;
    T                            _out;

    std::expected<void, Error> initExpression() {
        gr::algorithm::Expression<T> expression;
        expression.bindVariable("x", _in0);
        expression.bindVariable("y", _in1);
        expression.bindVariable("z", _out);
        gr::algorithm::bindSettings(expression, *this);
        return expression.compile(expr_string.value).transform([&] {
            reset();
            _expression = std::move(expression);
        });
    }

    std::expected<void, Error> settingsChanged(const property_map& oldSettings, const property_map& newSettings) {
        if (lifecycle::isActive(this->state()) && gr::settings::changesValue(oldSettings, newSettings, "expr_string")) {
            return initExpression();
        }
        return {};
    }

    std::expected<void, Error> start() { return initExpression(); }

    void reset() {
        _in0 = T(0);
        _in1 = T(0);
        _out = T(0);
    }

    [[nodiscard]] constexpr T processOne(T input0, T input1) {
        _in0 = input0;
        _in1 = input1;
        _out = _expression.evaluate(); // evaluate expression, _out == 'y' defined to allow for recursion
        return _out;
    }
};

GR_REGISTER_BLOCK(gr::blocks::math::ExpressionBulk, [T], [ float, double ]);

template<typename T>
requires gr::algorithm::ExpressionValueType<T>
struct ExpressionBulk : Block<ExpressionBulk<T>> {
    using Description = Doc<R""(@brief evaluates a user-defined expression over arrays of samples (bulk array expression evaluator).

This block uses ExprTK to process arrays of input samples (`vecIn`) and produce arrays of output samples (`vecOut`) per work call.
The user-defined expression can manipulate entire arrays at once.

For example:

| expression                                          | effect                                     |
| --------------------------------------------------- | ------------------------------------------ |
| `vecOut := a * vecIn;`                              | simple scaling of all input samples        |
| `for (i,0,vecIn.size()) vecOut[i] := vecIn[i] + c;` | element-wise operations                    |
| `vecOut := vecOut + a * vecIn;`                     | recursive updates across consecutive calls |

Complex operations (e.g., loops, conditions, indexing) are supported by ExprTK.
For full syntax, conditionals, loops, and advanced features:

- see https://www.partow.net/programming/exprtk/index.html
- see https://github.com/ArashPartow/exprtk
)"">;
    using Icon        = gr::BlockIcon<gr::glyph::kFunction>;

    PortIn<T>  in;
    PortOut<T> out;

    A<std::string, "expr string", Doc<"for syntax see: https://github.com/ArashPartow/exprtk">, Visible> expr_string    = "vecOut := a * vecIn;";
    A<T, "a", Doc<"free parameter 'a' for use in expressions">>                                          param_a        = T(1.0);
    A<T, "b", Doc<"free parameter 'b' for use in expressions">>                                          param_b        = T(0.0);
    A<T, "c", Doc<"free parameter 'c' for use in expressions">>                                          param_c        = T(0.0);
    A<bool, "runtime_checks", Doc<"e.g. vector index range checks etc.">>                                runtime_checks = true;

    GR_MAKE_REFLECTABLE(ExpressionBulk, in, out, expr_string, param_a, param_b, param_c, runtime_checks);

    static constexpr std::size_t kMaxBaseSize = 1UZ << 16; // the most samples per call: ExprTk fixes a vector's capacity when it is bound

    std::vector<T>               _vecInData{};
    std::vector<T>               _vecOutData{};
    gr::algorithm::Expression<T> _expression;

    std::expected<void, Error> initExpression() {
        gr::algorithm::Expression<T> expression;
        if (_vecInData.empty()) {
            _vecInData.resize(1UZ);
        }
        if (_vecOutData.empty()) {
            _vecOutData.resize(1UZ);
        }
        expression.bindVector("vecIn", _vecInData, kMaxBaseSize);
        expression.bindVector("vecOut", _vecOutData, kMaxBaseSize);
        gr::algorithm::bindSettings(expression, *this);
        const auto access = runtime_checks ? gr::algorithm::VectorAccess::checked : gr::algorithm::VectorAccess::unchecked;
        return expression.compile(expr_string.value, gr::algorithm::UnknownIdentifiers::refuse, access).transform([&] { _expression = std::move(expression); });
    }

    std::expected<void, Error> settingsChanged(const gr::property_map& oldSettings, const gr::property_map& newSettings) {
        if (lifecycle::isActive(this->state()) && gr::settings::changesValue(oldSettings, newSettings, "expr_string")) {
            return initExpression();
        }
        return {};
    }

    std::expected<void, Error> start() { return initExpression(); }

    work::Status processBulk(InputSpanLike auto& inputSpan, OutputSpanLike auto& outputSpan) {
        if (inputSpan.empty() || outputSpan.empty()) { // an ExprTk vector view cannot be empty
            return inputSpan.empty() ? work::Status::INSUFFICIENT_INPUT_ITEMS : work::Status::INSUFFICIENT_OUTPUT_ITEMS;
        }
        if (inputSpan.size() != _vecInData.size() || outputSpan.size() != _vecOutData.size()) {
            _vecInData.resize(std::min(inputSpan.size(), kMaxBaseSize));
            _vecOutData.resize(std::min(outputSpan.size(), kMaxBaseSize));
            _expression.rebaseVector("vecIn", _vecInData);
            _expression.rebaseVector("vecOut", _vecOutData);
        }

        using PtrDiff_t = std::iter_difference_t<decltype(inputSpan.begin())>;
        std::ranges::copy_n(inputSpan.begin(), static_cast<PtrDiff_t>(_vecInData.size()), _vecInData.begin());
        std::ignore = _expression.evaluate();
        if (const std::string violation = _expression.takeVectorAccessError(); !violation.empty()) {
            this->emitErrorMessage("processBulk()", gr::Error(violation));
            return work::Status::ERROR;
        }
        std::ranges::copy_n(_vecOutData.begin(), static_cast<PtrDiff_t>(_vecOutData.size()), outputSpan.begin());

        std::ignore = inputSpan.consume(_vecInData.size());
        outputSpan.publish(_vecOutData.size());
        return work::Status::OK;
    }
};

} // namespace gr::blocks::math

#endif // EXPRESSIONBLOCKS_HPP
