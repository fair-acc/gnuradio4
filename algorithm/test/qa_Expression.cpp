#include <boost/ut.hpp>

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include <gnuradio-4.0/Block.hpp>
#include <gnuradio-4.0/algorithm/Expression.hpp>

namespace {
struct Thresholds : gr::Block<Thresholds> {
    gr::PortIn<double>  in;
    gr::PortOut<double> out;

    gr::Annotated<double, "limit">       threshold = 2.0;
    gr::Annotated<float, "single scale"> scale     = 3.f;

    GR_MAKE_REFLECTABLE(Thresholds, in, out, threshold, scale);

    [[nodiscard]] constexpr double processOne(double x) const noexcept { return x; }
};
} // namespace

const boost::ut::suite<"Expression"> expressionTests = [] {
    using namespace boost::ut;
    using gr::algorithm::Expression;
    using gr::algorithm::UnknownIdentifiers;
    using gr::algorithm::VectorAccess;

    "a setting is bound by its name and by its description, by reference"_test = [] {
        Thresholds         block;
        Expression<double> byName;
        Expression<double> byDescription;
        gr::algorithm::bindSettings(byName, block);
        gr::algorithm::bindSettings(byDescription, block);
        expect(byName.compile("threshold * 2").has_value());
        expect(byDescription.compile("limit * 2").has_value());
        block.threshold = 5.0;
        expect(eq(byName.evaluate(), 10.0)) << "a later change of the setting is seen without recompiling";
        expect(eq(byDescription.evaluate(), 10.0));
    };

    "a setting of another type is not bound"_test = [] {
        Thresholds         block;
        Expression<double> expression;
        gr::algorithm::bindSettings(expression, block);
        expect(!expression.compile("scale").has_value()) << "a float setting does not alias a double variable";
    };

    "an unknown identifier is refused unless it may come from a tag"_test = [] {
        Expression<double> expression;
        expect(!expression.compile("sampel_rate > 1").has_value()) << "by default a typo stays a compile error";
    };

    "a name is bound once"_test = [] {
        Expression<double> expression;
        double             x = 1.0;
        double             y = 2.0;
        expect(expression.bindVariable("x", x));
        expect(!expression.bindVariable("x", y)) << "the first binding stays";
        expect(!expression.bindVariable("not an identifier", y));
        expect(expression.compile("x").has_value());
        expect(eq(expression.evaluate(), 1.0));
    };

    "a tag field is NaN until a tag carries it, then keeps the last value"_test = [] {
        Expression<double> expression;
        double             x = 1.0;
        expression.bindVariable("x", x);
        expect(expression.compile("x + sample_rate", UnknownIdentifiers::readFromTags).has_value()) << fatal;
        expect(eq(expression._tagFields.size(), 1UZ));
        expect(std::isnan(expression.evaluate()));

        expression.readTagFields(gr::property_map_view{gr::property_map{{std::string(gr::tag::kSampleRate.key()), 1000.f}}});
        expect(eq(expression.evaluate(), 1001.0)) << "the gr:-prefixed key and a float value are both accepted";
        expression.readTagFields(gr::property_map_view{gr::property_map{{"unrelated", 1}}});
        expect(eq(expression.evaluate(), 1001.0)) << "a tag without the field leaves it unchanged";
        expression.readTagFields(gr::property_map_view{gr::property_map{{"sample_rate", 2000.0}}});
        expect(eq(expression.evaluate(), 2001.0)) << "an unprefixed key is read too";
    };

    "a tag field and a setting with the same name resolve to the setting"_test = [] {
        Thresholds         block;
        Expression<double> expression;
        gr::algorithm::bindSettings(expression, block);
        expect(expression.compile("threshold", UnknownIdentifiers::readFromTags).has_value());
        expect(expression._tagFields.empty()) << "a bound setting is never a tag field";
        expression.readTagFields(gr::property_map_view{gr::property_map{{"threshold", 9.0}}});
        expect(eq(expression.evaluate(), 2.0));
    };

    "a bound vector is read and written in place and follows a rebase, also after a move"_test = [] {
        std::vector<float> in{1.f, 2.f, 3.f};
        std::vector<float> out(3UZ, 0.f);
        Expression<float>  bound;
        expect(bound.bindVector("vecIn", in, 8UZ));
        expect(bound.bindVector("vecOut", out, 8UZ));
        expect(bound.compile("vecOut := 2 * vecIn").has_value()) << fatal;
        Expression<float> expression = std::move(bound);
        std::ignore                  = expression.evaluate();
        expect(out == std::vector{2.f, 4.f, 6.f});

        std::vector<float> longerIn{1.f, 2.f, 3.f, 4.f, 5.f};
        std::vector<float> longerOut(5UZ, 0.f);
        expression.rebaseVector("vecIn", longerIn);
        expression.rebaseVector("vecOut", longerOut);
        std::ignore = expression.evaluate();
        expect(longerOut == std::vector{2.f, 4.f, 6.f, 8.f, 10.f}) << "the rebased vectors, with their new size";
    };

    "a checked access outside a vector uses element 0 and is reported once"_test = [] {
        std::vector<double> in{7.0, 8.0};
        double              index = 5.0; // bound, so that only the run-time check can see it
        Expression<double>  expression;
        expression.bindVector("vecIn", in, 2UZ);
        expression.bindVariable("i", index);
        const auto compiled = expression.compile("vecIn[i]", UnknownIdentifiers::refuse, VectorAccess::checked);
        expect(compiled.has_value()) << (compiled ? std::string() : compiled.error().message) << fatal;
        expect(eq(expression.evaluate(), 7.0)) << "element 0 stands in for the access outside";
        expect(eq(expression.takeVectorAccessError(), std::string("vector access 'vecIn[5]' outside of [0, 2[ (typesize: 8)")));
        expect(expression.takeVectorAccessError().empty()) << "reported once";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
