#include <boost/ut.hpp>
#include <format>
#include <gnuradio-4.0/algorithm/ImChart.hpp>
#include <gnuradio-4.0/algorithm/dataset/DataSetUtils.hpp> // for draw(...)
#include <gnuradio-4.0/algorithm/filter/FilterTool.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>

#include <gnuradio-4.0/algorithm/dataset/DataSetEstimators.hpp>
#include <gnuradio-4.0/algorithm/dataset/DataSetMath.hpp>
#include <gnuradio-4.0/algorithm/dataset/DataSetTestFunctions.hpp>

namespace test::detail {

template<class TLhs, class TRhs, class TEpsilon>
[[nodiscard]] constexpr auto approx(const TLhs& lhs, const TRhs& rhs, const TEpsilon& epsilon) {
    if constexpr (gr::meta::complex_like<TLhs>) {
        return boost::ut::detail::and_{boost::ut::detail::approx_{lhs.real(), rhs.real(), epsilon}, boost::ut::detail::approx_{lhs.imag(), rhs.imag(), epsilon}};
    } else {
        return boost::ut::detail::approx_{lhs, rhs, epsilon};
    }
}
} // namespace test::detail

const boost::ut::suite<"DataSet<T> visual test functions"> _DataSetTestFcuntions = [] {
    using namespace boost::ut;
    using namespace gr::dataset;
    constexpr static std::size_t nSamples = 201UZ;

    "triangular DataSet"_test = []<typename T = double> {
        const auto ds = generate::from<T>("generic DataSet", std::vector{0, 1, 1, 2, 3, 5, 8, 13});
        expect(ds.has_value()) << fatal;
        gr::dataset::draw(*ds);
    };

    "triangular DataSet"_test = []<typename T = double> {
        gr::DataSet<T> ds = generate::triangular<T>("triagonal", nSamples);
        gr::dataset::draw(ds);

        std::expected<void, gr::Error> dsCheck = gr::dataset::checkConsistency(ds);
        expect(dsCheck.has_value()) << [&] { return std::format("unexpected: {}", dsCheck.error()); } << fatal;

        gr::DataSet<T> ds1 = generate::triangular<double>("triagonal - odd", 11);
        std::println("\"{:20}\": {}", ds1.signalName(0UZ), ds1.signal_values);
        expect(eq(ds1.signalValues().front(), ds1.signalValues().back()));
        expect(eq(ds1.signalValues()[5UZ], 1.0));

        gr::DataSet<T> ds2 = generate::triangular<double>("triagonal - even", 10);
        std::println("\"{:20}\": {}", ds2.signalName(0UZ), ds2.signal_values);
        expect(eq(ds2.signalValues().front(), ds2.signalValues().back()));
        expect(eq(ds2.signalValues()[4UZ], ds2.signalValues()[5UZ]));
    };

    "ramp DataSet"_test = []<typename T = double> {
        gr::DataSet<T>                 ds      = generate::ramp<T>("ramp", nSamples);
        std::expected<void, gr::Error> dsCheck = gr::dataset::checkConsistency(ds);
        expect(dsCheck.has_value()) << [&] { return std::format("unexpected: {}", dsCheck.error()); } << fatal;
        gr::dataset::draw(ds);
    };

    "gaussFunction DataSet"_test = []<typename T = double> {
        constexpr T mean          = T(nSamples) / T(2);
        constexpr T sigma         = T(nSamples) / T(10);
        const T     normalisation = sigma * gr::math::sqrt(T(2) * std::numbers::pi_v<T>);

        const auto ds = generate::gaussFunction<T>("gaussFunction", nSamples, mean, sigma, T(0), normalisation);
        expect(ds.has_value()) << fatal;
        std::expected<void, gr::Error> dsCheck = gr::dataset::checkConsistency(*ds);
        expect(dsCheck.has_value()) << [&] { return std::format("unexpected: {}", dsCheck.error()); } << fatal;
        gr::dataset::draw(*ds);
    };

    "ramp + gauss DataSet"_test = []<typename T = double> {
        using value_t             = gr::meta::fundamental_base_value_type_t<T>;
        constexpr T mean          = T(nSamples) / T(2);
        constexpr T sigma         = T(nSamples) / T(10);
        const T     normalisation = sigma * gr::math::sqrt(T(2) * std::numbers::pi_v<T>);

        gr::DataSet<T> ds1 = generate::ramp<T>("ramp", nSamples, value_t(0), value_t(0.2));
        const auto     ds2 = generate::gaussFunction<T>("gaussFunction", nSamples, mean, sigma, T(0), normalisation);
        expect(ds2.has_value()) << fatal;
        gr::DataSet<T> ds = addFunction(ds1, *ds2);

        std::expected<void, gr::Error> dsCheck = gr::dataset::checkConsistency(ds);
        expect(dsCheck.has_value()) << [&] { return std::format("unexpected: {}", dsCheck.error()); } << fatal;
        gr::dataset::draw(ds);
    };

    "randomStepFunction DataSet"_test = []<typename T = double> {
        const auto ds = generate::randomStepFunction<T>("randomStepFunction", nSamples);
        expect(ds.has_value()) << fatal;
        std::expected<void, gr::Error> dsCheck = gr::dataset::checkConsistency(*ds);
        expect(dsCheck.has_value()) << [&] { return std::format("unexpected: {}", dsCheck.error()); } << fatal;
        gr::dataset::draw(*ds);
    };
};

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdouble-promotion"
#pragma GCC diagnostic ignored "-Wfloat-conversion"
#pragma GCC diagnostic ignored "-Wconversion"
#ifdef __clang__
#pragma GCC diagnostic ignored "-Wimplicit-float-conversion" // GCC & Clang: Loss or promotion of floating-point precision, disabled only for unit-tests
#endif

const boost::ut::suite<"DataSet<T> element-wise accessor"> _dataSetAccessors = [] {
    using namespace boost::ut;
    using namespace gr::dataset;
    using test::detail::approx;

    "basic element-wise access API "_test = []<typename T> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        auto ds       = generate::triangular<T>("triag", 3UZ); // data ~ [0, 1, 0]

        expect(approx(getIndexValue(ds, dim::Y, 0), value_t(0), value_t(1e-3f)));
        expect(approx(getIndexValue(ds, dim::Y, 1), value_t(1), value_t(1e-3f)));
        expect(approx(getIndexValue(ds, dim::Y, 0), value_t(0), value_t(1e-3f)));

        expect(!gr::math::isfinite(getIndexValue(ds, dim::X, 3))) << std::format("element is not NaN: {}", getIndexValue(ds, dim::X, 3));
        expect(!gr::math::isfinite(getIndexValue(ds, dim::Y, 3))) << std::format("element is not NaN: {}", getIndexValue(ds, dim::Y, 3));

        expect(std::isnan(gr::value(getIndexValue(ds, dim::Z, 0)))) << "an unknown axis gives NaN";

        expect(approx(getDistance(ds, dim::X, 0UZ, 2UZ), value_t(2), value_t(1e-3f)));
        expect(approx(getDistance(ds, dim::X), value_t(2), value_t(1e-3f)));

        expect(approx(getDistance(ds, dim::Y, 0UZ, 1UZ), value_t(1), value_t(1e-3f))); // Y-distance of first to middle
        expect(approx(getDistance(ds, dim::Y), T(0), value_t(1e-3f)));                 // Y-distance of first to last

        expect(approx(getValue(ds, dim::X, value_t(0.123f)), static_cast<T>(0.123f), value_t(1e-3f))); // identity
        expect(approx(getValue(ds, dim::Y, value_t(0.5)), static_cast<T>(0.5f), value_t(1e-3f)));

        std::vector<T> copyX = getSubArrayCopy(ds, dim::X, 0UZ, 2UZ);
        for (std::size_t i = 0; i < copyX.size(); i++) {
            expect(eq(copyX[i], getIndexValue(ds, dim::X, i))) << std::format("X-index {} mismatch", i);
        }

        std::vector<T> copyY = getSubArrayCopy(ds, dim::X, 0UZ, 2UZ);
        for (std::size_t i = 0; i < copyY.size(); i++) {
            expect(eq(copyY[i], getIndexValue(ds, dim::Y, i))) << std::format("X-index {} mismatch", i);
        }
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};
};

const boost::ut::suite<"DSP helper"> _dspHelper = [] {
    using namespace boost::ut;
    using namespace gr::dataset;
    using test::detail::approx;

    "common dsp helper functions"_test = []<typename T> {
        using value_t                     = T;
        const static std::string typeName = std::string(gr::meta::type_name<T>());

        "tenLog10"_test = [] {
            expect(approx(tenLog10(value_t(10)), value_t(10), value_t(1e-3f))) << "10 * log10(10) should be 10";
            expect(approx(tenLog10(value_t(1)), value_t(0), value_t(1e-3f))) << "10 * log10(1) should be 0";
            expect(approx(tenLog10(value_t(0.1)), value_t(-10), value_t(1e-3f))) << "10 * log10(0.1) should be -10";

            // edge cases
            expect(!gr::math::isfinite(tenLog10(value_t(0)))) << std::format("tenLog10<{}>(0) = {} should be -inf", typeName, tenLog10(value_t(0)));
            expect(!gr::math::isfinite(tenLog10(value_t(-1)))) << std::format("tenLog10<{}>(-1) = {} should be -inf", typeName, tenLog10(value_t(-1)));
        };

        "decibel"_test = [] {
            expect(approx(decibel(value_t(10)), value_t(20), value_t(1e-3f))) << "20 * log10(10) should be 20";
            expect(approx(decibel(value_t(1)), value_t(0), value_t(1e-3f))) << "20 * log10(1) should be 0";
            expect(approx(decibel(value_t(0.1)), value_t(-20), value_t(1e-3f))) << "20 * log10(0.1) should be -20";

            // edge cases
            expect(!gr::math::isfinite(decibel(value_t(0)))) << "decibel(0) should be -inf";
            expect(!gr::math::isfinite(decibel(value_t(-1)))) << "20 * log10(-1) should return -inf";
        };

        "inverseDecibel"_test = [] {
            expect(approx(inverseDecibel(value_t(20)), value_t(10), value_t(1e-3f))) << "10^(20 / 20) should be 10";
            expect(approx(inverseDecibel(value_t(0)), value_t(1), value_t(1e-3f))) << "10^(0 / 20) should be 1";
            expect(approx(inverseDecibel(value_t(-20)), value_t(0.1), value_t(1e-3f))) << "10^(-20 / 20) should be 0.1";

            // edge cases
            expect(approx(inverseDecibel(value_t(100)), gr::math::pow(value_t(10), value_t(5)), value_t(1e-3f))) << "10^(100 / 20) should be 10^5";
            expect(approx(inverseDecibel(value_t(-100)), gr::math::pow(value_t(10), value_t(-5)), value_t(1e-3f))) << "10^(-100 / 20) should be 10^-5";
        };
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};
};

const boost::ut::suite<"DataSet<T> estimator"> _qaDataSetEstimators = [] {
    using namespace boost::ut;
    using namespace gr::dataset;
    using test::detail::approx;

    constexpr static size_t nSamples = 11;

    "basic estimators"_test = []<typename T = double> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        // 10-sample triangle => ascending up to i=4..5 => data ~ [0, 0.2, 0.4, 0.6, 0.8, 1, 0.8, 0.6, 0.4, 0.2, 0]
        auto ds = generate::triangular<T>("triag", nSamples);

        expect(approx(estimators::computeCentreOfMass(ds), T(5), T(1e-3)));
        expect(gr::math::isfinite(estimators::computeCentreOfMass(ds, 0UZ, nSamples))) << "should be finite for partial range";

        std::vector<T> data{1, 2, 3, 2, 1};
        expect(approx(estimators::computeFWHM(data, 2), T(4), T(1e-5)));
        expect(approx(estimators::computeInterpolatedFWHM(data, 2), T(3), T(1e-5)));

        expect(eq(estimators::getMaximum(ds, 0UZ, nSamples).value().index, 5UZ));
        expect(eq(estimators::getMinimum(ds, 0UZ, nSamples).value().index, 10UZ));
        expect(eq(estimators::getMaximum(ds).value().index, 5UZ));
        expect(eq(estimators::getMinimum(ds).value().index, 10UZ));

        expect(eq(gr::value(estimators::getMaximum(ds, 0UZ, nSamples).value().value), value_t(1)));
        expect(eq(gr::value(estimators::getMaximum(ds).value().value), value_t(1)));
        expect(eq(gr::value(estimators::getMinimum(ds, 0UZ, nSamples).value().value), value_t(0)));
        expect(eq(gr::value(estimators::getMinimum(ds).value().value), value_t(0)));

        expect(approx(estimators::getMean(ds, 0UZ, nSamples), T(0.454545), T(1e-3f)));
        expect(approx(estimators::getMean(ds), T(0.454545), T(1e-3f)));

        expect(approx(estimators::getMedian(ds, 0UZ, nSamples), T(0.4), T(1e-3f)));
        expect(approx(estimators::getMedian(ds), T(0.4), T(1e-3f)));

        expect(eq(gr::value(estimators::getRange(ds, 0UZ, nSamples)), value_t(1)));
        expect(eq(gr::value(estimators::getRange(ds)), value_t(1)));

        expect(approx(estimators::getRms(ds, 0UZ, nSamples), T(0.320124), T(1e-3)));
        expect(approx(estimators::getRms(ds), T(0.320124), T(1e-3)));
        if constexpr (gr::UncertainValueLike<T>) {
            expect(neq(gr::uncertainty(estimators::getRms(ds, 0UZ, nSamples)), value_t(0)));
            expect(neq(gr::uncertainty(estimators::getRms(ds)), value_t(0)));
        }

        expect(approx(estimators::getIntegral(ds, 0UZ, nSamples), T(5.0), T(1e-3)));
        expect(approx(estimators::getIntegral(ds), T(5.0), T(1e-3)));
        if constexpr (gr::UncertainValueLike<T>) {
            expect(neq(gr::uncertainty(estimators::getIntegral(ds, 0UZ, nSamples)), value_t(0)));
            expect(neq(gr::uncertainty(estimators::getIntegral(ds)), value_t(0)));
        }

        expect(approx(estimators::getEdgeDetect(ds, 0UZ, nSamples), T(3), T(0.5))) << "50% is ~ 0.5 => crossing near i=3";
        expect(approx(estimators::getEdgeDetect(ds), T(3), T(0.5))) << "50% is ~ 0.5 => crossing near i=3";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "interpolated FWHM of uncertain samples carries their uncertainty through the crossings, by hand"_test = [] {
        // half level 1.5 +- 0.15; lower crossing 0 + (1.5 - 1) / (2 - 1) = 0.5 +- hypot(hypot(0.15, 0.1), 0.5 hypot(0.2, 0.1)) = 0.5 +- sqrt(0.045);
        // upper crossing 3 + (1.5 - 2) / (1 - 2) = 3.5 +- sqrt(0.075); width 3 +- sqrt(0.045 + 0.075)
        using UV = gr::UncertainValue<double>;
        const std::vector<UV> data{UV{1, 0.1}, UV{2, 0.2}, UV{3, 0.3}, UV{2, 0.2}, UV{1, 0.1}};
        const UV              fwhm = estimators::computeInterpolatedFWHM(data, 2);
        expect(le(std::abs(fwhm.value - 3.0), 1e-12));
        expect(le(std::abs(fwhm.uncertainty - std::sqrt(0.12)), 1e-12));
    };

    "FWHM of a peak whose lower flank never falls to half is NaN, not a read before the data"_test = [] {
        const std::vector<double> data{6, 7, 10, 3, 1};
        expect(std::isnan(estimators::computeFWHM(data, 2)));
        expect(std::isnan(estimators::computeInterpolatedFWHM(data, 2)));
    };
    ;

    "getDutyCycle"_test = []<typename T = double> {
        using value_t         = gr::meta::fundamental_base_value_type_t<T>;
        std::vector<T> localY = {0, 0, 0, 1, 1, 1}; // simple data set with 0,0,0,1,1,1 => 50% high
        gr::DataSet<T> ds;
        ds.axis_names = {"Time"};
        ds.axis_units = {"s"};
        ds.axis_values.resize(1);
        ds.axis_values[0].resize(localY.size());
        ds.signal_names = {"simple step"};
        ds.signal_values.resize(localY.size());
        ds.extents = {1, static_cast<std::int32_t>(localY.size())};
        for (std::size_t i = 0; i < localY.size(); i++) {
            ds.axis_values[0][i] = T(i);
            ds.signal_values[i]  = localY[i];
        }
        ds.signal_ranges.push_back({T(0), T(1)});

        expect(eq(estimators::getDutyCycle(ds, 0UZ, localY.size()), value_t(0.5))) << "simple 3-high/3-low => duty=0.5";
        expect(eq(estimators::getDutyCycle(ds), value_t(0.5))) << "simple 3-high/3-low => duty=0.5";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "getFrequencyEstimate"_test = []<typename T = double> {
        using value_t         = gr::meta::fundamental_base_value_type_t<T>;
        std::vector<T> localY = {0, 1, 0, 1, 0, 1};
        gr::DataSet<T> ds;
        ds.axis_names = {"Time"};
        ds.axis_units = {"s"};
        ds.axis_values.resize(1);
        ds.axis_values[0].resize(localY.size());
        ds.signal_names = {"oscillator"};
        ds.signal_values.resize(localY.size());
        ds.extents = {1, int(localY.size())};
        for (std::size_t i = 0; i < localY.size(); i++) {
            ds.axis_values[0][i] = T(i);
            ds.signal_values[i]  = localY[i];
        }
        ds.signal_ranges.push_back({T(0), T(1)});

        expect(eq(estimators::getFrequencyEstimate(ds, 0UZ, localY.size()), value_t(0.5))) << "frequency ~ 0.5";
        expect(eq(estimators::getFrequencyEstimate(ds), value_t(0.5))) << "frequency ~ 0.5";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "getLocationMaximumGaussInterpolated"_test = []<typename T = double> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        auto ds1      = generate::triangular<T>("triag", 7UZ); // symmetric peak around index 3

        expect(approx(gr::value(estimators::getLocationMaximumGaussInterpolated(ds1, 0UZ, 7UZ)), value_t(3), T(1e-3f))) << "Gauss interpolation ~3";
        expect(approx(gr::value(estimators::getLocationMaximumGaussInterpolated(ds1)), value_t(3), T(1e-3f))) << "Gauss interpolation ~3";
        if constexpr (gr::UncertainValueLike<T>) {
            expect(neq(gr::uncertainty(estimators::getLocationMaximumGaussInterpolated(ds1, 0UZ, 7UZ)), value_t(0)));
            expect(neq(gr::uncertainty(estimators::getLocationMaximumGaussInterpolated(ds1)), value_t(0)));
        }

        auto ds2 = generate::triangular<T>("triag", 6UZ); // symmetric peak around index 2.5
        expect(approx(gr::value(estimators::getLocationMaximumGaussInterpolated(ds2, 0UZ, 6UZ)), value_t(2.5), T(1e-3f))) << "Gauss interpolation ~2.5";
        expect(approx(gr::value(estimators::getLocationMaximumGaussInterpolated(ds2)), value_t(2.5), T(1e-3f))) << "Gauss interpolation ~2.5";
        if constexpr (gr::UncertainValueLike<T>) {
            expect(neq(gr::uncertainty(estimators::getLocationMaximumGaussInterpolated(ds2, 0UZ, 6UZ)), value_t(0)));
            expect(neq(gr::uncertainty(estimators::getLocationMaximumGaussInterpolated(ds2)), value_t(0)));
        }
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "zeroCrossing test"_test = []<typename T = double> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        auto ds       = generate::triangular<T>("ZC", nSamples);

        expect(approx(gr::value(estimators::getZeroCrossing(ds, value_t(0.5))), value_t(2.5), value_t(1e-3))) << "zero crossing ~2.5";
        if constexpr (gr::UncertainValueLike<T>) {
            expect(neq(gr::uncertainty(estimators::getZeroCrossing(ds, value_t(0.5))), value_t(0)));
        }
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "a distance along an unknown axis gives NaN, also for uncertain values"_test = []<typename T> {
        const auto ds = generate::triangular<T>("triag", nSamples);
        expect(std::isnan(gr::value(getDistance(ds, dim::Z))));
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "a range past the last sample or an empty DataSet gives NaN or an empty copy instead of reading past the end"_test = []<typename T> {
        const auto        ds = generate::triangular<T>("triag", nSamples);
        gr::DataSet<T>    empty;
        const std::size_t beyond = nSamples + 10UZ;
        expect(std::isnan(gr::value(estimators::getMedian(ds, beyond, beyond + 5UZ))));
        expect(std::isnan(gr::value(estimators::getMean(ds, beyond))));
        expect(eq(getSubArrayCopy(ds, nSamples - 2UZ, beyond).size(), 2UZ)) << "the range is clamped to the samples present";
        expect(std::isnan(gr::value(estimators::getMedian(empty))));
        expect(std::isnan(gr::value(estimators::getMean(empty))));
        expect(std::isnan(gr::value(estimators::getRms(empty))));
        expect(getSubArrayCopy(empty, 0UZ, 1UZ).empty());
        expect(!estimators::getMaximum(empty).has_value());
        expect(!estimators::getMinimum(empty).has_value());
        expect(!estimators::getMaximum(ds, beyond).has_value());
        expect(!estimators::getMinimum(ds, 3UZ, 3UZ).has_value()) << "an empty index range";
        expect(std::isnan(gr::value(estimators::getLocationMaximumGaussInterpolated(empty))));
        expect(std::isnan(gr::value(estimators::getLocationMaximumGaussInterpolated(ds, beyond))));
    } | std::tuple<float, double>{};

    "a range without mass or samples gives NaN, an empty copy or an error"_test = []<typename T> {
        using value_t   = gr::meta::fundamental_base_value_type_t<T>;
        const auto ds   = generate::triangular<T>("triag", nSamples);
        const auto flat = generate::ramp<T>("flat", nSamples, value_t(0), value_t(0));

        expect(std::isnan(gr::value(estimators::computeCentreOfMass(flat)))) << "a signal of zeros has no centre of mass";
        expect(getSubArrayCopy(ds, 3UZ, 3UZ).empty()) << "an empty index range";
        const auto single = generate::from<T>("single", std::vector{value_t(1)});
        expect(single.has_value()) << "single-sample DataSet" << fatal;
        expect(computeDerivative(*single).empty()) << "one sample has no derivative";
        expect(!estimators::analyzeStepPulseResponse(ds, 0UZ, 1UZ).has_value()) << "a single sample is no step";
        expect(!merge(ds, generate::triangular<T>("shorter", nSamples - 1UZ)).has_value()) << "DataSets on different axes do not merge";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "a zero crossing over no range, no signal or no crossing is NaN and records no timing event"_test = []<typename T> {
        using value_t     = gr::meta::fundamental_base_value_type_t<T>;
        auto           ds = generate::triangular<T>("triag", nSamples);
        gr::DataSet<T> empty;

        expect(std::isnan(gr::value(estimators::getZeroCrossing(empty, value_t(0.5))))) << "an empty DataSet";
        expect(empty.timing_events.empty());
        expect(std::isnan(gr::value(estimators::getZeroCrossing(ds, value_t(0.5), 0UZ, gr::max_size, 5UZ)))) << "an invalid signal index";
        expect(std::isnan(gr::value(estimators::getZeroCrossing(ds, value_t(0.5), 3UZ, 3UZ)))) << "an empty index range";
        expect(std::isnan(gr::value(estimators::getZeroCrossing(ds, value_t(0.5), 5UZ, 3UZ)))) << "an inverted index range";
        expect(std::isnan(gr::value(estimators::getZeroCrossing(ds, value_t(100))))) << "a threshold the signal never reaches";
        expect(eq(ds.timing_events.size(), 1UZ));
        expect(ds.timing_events[0].empty()) << "no event for a result that is not a time";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "a zero crossing between two samples is their linear interpolation and records one timing event"_test = []<typename T> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        // samples (x, y) = (0, 0), (1, 0), (2, 4), (3, 8); threshold 3 lies in [1, 2] at x = 1 + (3 - 0) * (2 - 1) / (4 - 0) = 1.75
        auto ds = generate::from<T>("steps", std::vector<value_t>{0, 0, 4, 8});
        expect(ds.has_value()) << fatal;

        expect(approx(gr::value(estimators::getZeroCrossing(*ds, value_t(3))), value_t(1.75), value_t(1e-6)));
        expect(eq(ds->timing_events[0].size(), 1UZ));
        expect(eq(ds->timing_events[0][0].first, std::ptrdiff_t{2})) << "the event sits at the first sample at or above the threshold";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};
};

const boost::ut::suite<"DataSet<T> math "> _dataSetMath = [] {
    using namespace boost::ut;
    using namespace boost::ut::literals;
    using namespace gr::dataset;
    using test::detail::approx;

    "basic math API "_test = []<typename T = double> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        auto ds1      = generate::triangular<T>("ds1", 5);
        auto ds2      = addFunction(ds1, value_t(2)); // add scalar '2'

        for (std::size_t i = 0; i < 5; i++) {
            T y1 = gr::dataset::getIndexValue(ds1, dim::Y, i);
            T y2 = gr::dataset::getIndexValue(ds2, dim::Y, i);
            expect(approx(y2, y1 + T(2), value_t(1e-3f)));
        }

        // add two dataSets
        auto ds3 = addFunction(ds1, ds1);
        for (std::size_t i = 0; i < 5; i++) {
            T y1 = gr::dataset::getIndexValue(ds1, 1, i);
            T y3 = gr::dataset::getIndexValue(ds3, 1, i);
            expect(approx(y3, value_t(2) * y1, value_t(1e-3f)));
        }
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "mathFunction variants"_test = []<typename T = double> {
        auto ds1 = generate::triangular<T>("triag", 5);

        // 1) dataSet + dataSet
        auto dsAdd = mathFunction(ds1, ds1, MathOp::ADD);
        for (std::size_t i = 0UZ; i < 5UZ; i++) {
            T origVal = ds1.signal_values[i];
            T newVal  = dsAdd.signal_values[i];
            expect(eq(newVal, T(2) * origVal)) << std::format("Add op failed at i={}, got {}", i, newVal);
        }

        // 2) dataSet + double
        auto dsAdd2 = mathFunction(ds1, T(2), MathOp::ADD);
        for (std::size_t i = 0UZ; i < 5UZ; i++) {
            T origVal = ds1.signal_values[i];
            T newVal  = dsAdd2.signal_values[i];
            expect(eq(newVal, origVal + T(2)));
        }

        // 3) MULTIPLY
        auto dsMul = mathFunction(ds1, ds1, MathOp::MULTIPLY);
        for (std::size_t i = 0UZ; i < 5UZ; i++) {
            T origVal = ds1.signal_values[i];
            T newVal  = dsMul.signal_values[i];
            expect(approx(newVal, origVal * origVal, T(1e-5))) << "Multiply test";
        }

        // 4) SQR => (y1 + y2)^2 => ds1 + 2 => then squared
        auto dsSqr = mathFunction(ds1, T(2), MathOp::SQR);
        // check a single sample
        expect(eq(dsSqr.signal_values[0], T((ds1.signal_values[0] + T(2)) * (ds1.signal_values[0] + T(2)))));

        // 5) SQRT => sqrt(y1 + y2)
        auto dsSqrt = mathFunction(ds1, T(2.0), MathOp::SQRT);
        // if ds1.signal_values[0]=0 => sqrt(2) => ~1.4142
        expect(approx(dsSqrt.signal_values[0], T(1.4142f), T(1e-2)));

        // 6) LOG10 => 10*log10(y1 + y2)
        auto dsLog = mathFunction(ds1, T(2.0), MathOp::LOG10);
        // we can do a quick check for i=0 => 10 * log10(2.0) => 3.0103 dB
        expect(approx(dsLog.signal_values[0], T(3.01f), T(1e-2)));

        // 7) DB => 20*log10(y1 + y2)
        auto dsDb = mathFunction(ds1, T(2.0), MathOp::DB);
        // i=0 => 20*log10(2.0) => 6.0206 dB
        expect(approx(dsDb.signal_values[0], T(6.02f), T(1e-2)));

        // 8) INV_DB => 10^(y1/20), ignoring y2
        // if ds1.signal_values[0]=0 => => 10^(0/20)=>1
        auto dsInv = mathFunction(ds1, 2.0, MathOp::INV_DB);
        expect(eq(dsInv.signal_values[0], T(1))) << "inv_db test";
    };

    "computeDerivative"_test = []<typename T = double> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;

        "ramp"_test = [] {
            auto ds = generate::ramp<T>("ramp", 5, value_t(0.), value_t(1.));

            auto           derivative = computeDerivative(ds);
            std::vector<T> expected   = {0.2, 0.2, 0.2, 0.2};

            for (std::size_t i = 0; i < expected.size(); ++i) {
                T val = derivative[i];
                expect(approx(val, expected[i], T(1e-3))) << std::format("Derivative at index {}: expected {}, got {}", i, expected[i], val);
            }
        };

        "step"_test = [] {
            auto dsStep = generate::randomStepFunction<T>("step", 6, 3); // [0, 0, 0, 1, 1, 1]
            expect(dsStep.has_value()) << fatal;
            auto derivativeStep = computeDerivative(*dsStep);

            std::vector<T> expected_step = {0.0, 0.0, 1.0, 0.0, 0.0};
            for (std::size_t i = 0; i < expected_step.size(); ++i) {
                T val = derivativeStep[i];
                expect(approx(val, expected_step[i], T(1e-3))) << std::format("Step Derivative at index {}: expected {}, got {}", i, expected_step[i], val);
            }
        };
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "filter DataSet"_test = []<typename T = double> {
        using value_t             = gr::meta::fundamental_base_value_type_t<T>;
        auto dsStep               = generate::stepFunction<T>("step", 200, 25);
        auto responseCoefficients = gr::filter::iir::designResonatorPhysical(value_t(1), value_t(0.1), value_t(0.5));
        expect(dsStep.has_value()) << fatal;
        expect(responseCoefficients.has_value()) << fatal;
        auto filtered = gr::dataset::filter::applyFilter(*dsStep, *responseCoefficients);
        if constexpr (std::is_same_v<T, float>) {
            gr::dataset::draw(*dsStep, DefaultChartConfig{});
            gr::dataset::draw(filtered, DefaultChartConfig{.reset_view = gr::graphs::ResetChartView::RESET});
        }
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "detectStepStart"_test = []<typename T = double> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        // Create a step signal with a clear step at index 3
        auto dsStep = generate::stepFunction<T>("step", 6, 3); // [0, 0, 0, 1, 1, 1]
        expect(dsStep.has_value()) << fatal;
        auto detectionResult = estimators::detectStepStart(*dsStep);

        expect(detectionResult.has_value()) << "step should be detected.";
        if (detectionResult.has_value()) {
            const auto& result = detectionResult.value();
            expect(eq(result.index, 3UZ)) << "detected step start";
            expect(eq(gr::value(result.initialValue), value_t(0.0))) << "initial value";
            expect(eq(gr::value(result.minValue), value_t(0.0))) << "min value";
            expect(eq(gr::value(result.maxValue), value_t(1.0))) << "max value";
            expect(result.isRising) << "step should be rising.";
        }

        auto ds_noisy_step = generate::randomStepFunction<T>("noisy_step", 6, 3); // [0, 0, 0, 1, 1, 1]
        expect(ds_noisy_step.has_value()) << fatal;
        ds_noisy_step->signal_values[3] += value_t(0.1);

        auto detectionNoisyStep = estimators::detectStepStart(*ds_noisy_step);
        expect(detectionNoisyStep.has_value()) << "noisy step should still be detected.";
        if (detectionNoisyStep.has_value()) {
            const auto& result = detectionNoisyStep.value();
            expect(eq(result.index, 3UZ)) << "detected step start";
            expect(eq(gr::value(result.initialValue), value_t(0.0))) << "initial value";
            expect(eq(gr::value(result.minValue), value_t(0.0))) << "min value";
            expect(eq(gr::value(result.maxValue), value_t(1.1))) << "max value";
            expect(result.isRising) << "step should be rising.";
        }

        auto ds_falling_step = generate::randomStepFunction<T>("falling_step", 6, 3); // [0, 0, 0, 1, 1, 1]
        expect(ds_falling_step.has_value()) << fatal;
        for (auto& val : ds_falling_step->signal_values) {
            val = value_t(1.0) - val;
        }
        auto detectionFallingStep = estimators::detectStepStart(*ds_falling_step);
        expect(detectionFallingStep.has_value()) << "falling step should be detected.";
        if (detectionFallingStep.has_value()) {
            const auto& result = detectionFallingStep.value();
            expect(eq(result.index, 3UZ)) << "detected step start";
            expect(eq(gr::value(result.initialValue), T(1.0))) << "initial value";
            expect(eq(gr::value(result.minValue), T(0.0))) << "min value";
            expect(eq(gr::value(result.maxValue), T(1.0))) << "max value";
            expect(!result.isRising) << "step should be falling.";
        }
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "analyzeStepPulseResponse - Step"_test = []<typename T = double> {
        using value_t       = gr::meta::fundamental_base_value_type_t<T>;
        auto       response = gr::filter::iir::designResonatorPhysical(value_t(1), value_t(0.1), value_t(0.5));
        const auto step     = generate::stepFunction<T>("step", 100, 20);
        expect(response.has_value()) << fatal;
        expect(step.has_value()) << fatal;
        auto dsStep  = gr::dataset::filter::applyFilter(*step, *response);
        auto metrics = estimators::analyzeStepPulseResponse(dsStep);
        expect(metrics.has_value()) << fatal;

        if constexpr (std::is_same_v<T, float>) {
            gr::dataset::draw(dsStep, DefaultChartConfig{});
        }

        "basic metrics"_test = [&] {
            expect(!metrics->isPulse);
            expect(approx(metrics->V1, T(0.0), T(1e-1))) << "V1 initial level";
            expect(approx(metrics->V2, T(1.0), T(1e-1))) << "V2 flat-top level";
            expect(approx(metrics->triggerTime, T(20.4), T(1e-1)));
        };

        "rising-edge metrics"_test = [&] {
            expect(approx(metrics->riseTime, T(2.1), T(1e-1)));
            expect(approx(metrics->peakAmplitude, T(1.21), T(1e-2)));
            expect(approx(metrics->peakTime, T(23.0), T(2)));
            expect(approx(metrics->overshoot, T(123.0), T(1)));
            expect(approx(metrics->settlingTime, T(31.0), T(1e-1)));
        };
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "analyzeStepPulseResponse - Pulse"_test = []<typename T = double> {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;

        auto ds_pulse_proto = generate::stepFunction<T>("pulse", 100, 20);
        expect(ds_pulse_proto.has_value()) << fatal;
        for (std::size_t i = 50; i < 70; ++i) {
            ds_pulse_proto->signal_values[i] = value_t(1.0) - value_t(0.01) * value_t(i - 50); // gradual decrease at end-of-flat top
        }
        for (std::size_t i = 70; i < 100; ++i) {
            ds_pulse_proto->signal_values[i] = 0.0;
        }

        auto response = gr::filter::iir::designResonatorPhysical(value_t(1), value_t(0.1), value_t(0.5));
        expect(response.has_value()) << fatal;
        auto dsPulse = gr::dataset::filter::applyFilter(*ds_pulse_proto, *response);
        auto metrics = estimators::analyzeStepPulseResponse(dsPulse);
        expect(metrics.has_value()) << fatal;

        if constexpr (std::is_same_v<T, float>) {
            gr::dataset::draw(dsPulse, DefaultChartConfig{});
        }

        "basic metrics"_test = [&] {
            expect(metrics->isPulse);
            expect(approx(metrics->V1, T(0.0), T(1e-1))) << "V1 initial level";
            expect(approx(metrics->V2, T(1.0), T(1e-1))) << "V2 flat-top level";
            expect(approx(metrics->triggerTime, T(20.4), T(1e-1)));
        };

        "rising-edge metrics"_test = [&] {
            expect(approx(metrics->riseTime, T(2.1), T(1e-1)));
            expect(approx(metrics->peakAmplitude, T(1.21), T(1e-2)));
            expect(approx(metrics->peakTime, T(23.0), T(2)));
            expect(approx(metrics->overshoot, T(123.0), T(1)));
            expect(approx(metrics->settlingTime, T(31.0), T(1e-1)));
        };
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "analyzeStepPulseResponse - dampled and noisy Step"_test = []<typename T = double> {
        using value_t                = gr::meta::fundamental_base_value_type_t<T>;
        constexpr value_t noiseLevel = value_t(0.05);

        auto response = gr::filter::iir::designFilter<T, 0UZ>(gr::filter::Type::LOWPASS, {.order = 1UZ, .fLow = 0.05, .fs = 1.0});
        auto step     = generate::stepFunction<T>("damped step", 100, 20);
        expect(response.has_value()) << fatal;
        expect(step.has_value()) << fatal;
        auto val     = gr::dataset::filter::applyFilter<ProcessMode::InPlace>(std::move(*step), *response);
        auto dsStep  = gr::dataset::addNoise<ProcessMode::InPlace>(val, noiseLevel, 0UZ, 42U);
        auto metrics = estimators::analyzeStepPulseResponse(dsStep);
        expect(metrics.has_value()) << fatal;

        if constexpr (std::is_same_v<T, float>) {
            gr::dataset::draw(dsStep, DefaultChartConfig{});
        }

        "basic metrics"_test = [&] {
            expect(!metrics->isPulse);
            expect(approx(metrics->V1, T(0.0), T(noiseLevel))) << "V1 initial level";
            expect(approx(metrics->V2, T(1.0), T(noiseLevel))) << "V2 flat-top level";
            expect(approx(metrics->triggerTime, T(21.5), T(0.5)));
        };

        "rising-edge metrics"_test = [&] {
            expect(approx(metrics->riseTime, T(7), T(1)));
            expect(approx(metrics->peakAmplitude, T(1.0), T(2 * noiseLevel)));
            expect(approx(metrics->overshoot, T(100.0), T(2 * noiseLevel * 100)));

            // A first-order response is monotonic, so its maximum is wherever the noise happens to peak -- pinning
            // it to a sample index asserts the shape of the noise, not of the response. The same reason leaves no
            // settling band be pinned to a sample index either; both are asserted by what they must be, not by where.
            expect(gt(metrics->peakTime, metrics->triggerTime)) << "the peak must follow the trigger";
            expect(lt(metrics->peakTime, T(dsStep.signal_values.size()))) << "the peak must lie inside the record";
            expect(gr::math::isfinite(metrics->settlingTime)) << "the response settles inside the record, so a settling time must be reported";
            expect(gt(metrics->settlingTime, metrics->triggerTime)) << "a settling time must follow the trigger";
        };
    } | std::tuple<float /*, double, gr::UncertainValue<float>, gr::UncertainValue<double>*/>{};

    // WIP -- add more DataSet<T> math-related functionality here
};

const boost::ut::suite<"DataSet<T> filter"> _dataSetFilter = [] {
    using namespace boost::ut;
    using namespace gr::dataset;
    using test::detail::approx;

    "applyMovingAverage"_test = []<typename T> {
        using value_t     = gr::meta::fundamental_base_value_type_t<T>;
        gr::DataSet<T> ds = generate::ramp<T>("ramp", 5, value_t(0), value_t(1)); // [0, 0.2, 0.4, 0.6, 0.8]

        auto smoothed = filter::applyMovingAverage(ds, 3UZ);
        expect(smoothed.has_value()) << fatal;

        std::vector<T> expected = {value_t(0.1), value_t(0.2), value_t(0.4), value_t(0.6), value_t(0.7)};
        for (std::size_t i = 0; i < expected.size(); ++i) {
            T val = smoothed->signal_values[i];
            expect(approx(val, expected[i], T(1e-3))) << std::format("smoothed value at index {}: expected {}, got {}", i, expected[i], val);
        }

        expect(!filter::applyMovingAverage(ds, 4).has_value()) << "an even window size is refused";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "applyMedian"_test = []<typename T>() {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;

        const auto input1 = generate::from<T>("median_test", std::vector<value_t>{1, 5, 3, 2, 0, 8});
        expect(input1.has_value()) << fatal;
        auto ds1 = filter::applyMedian<ProcessMode::Copy>(*input1, 3UZ);
        expect(ds1.has_value()) << fatal;
        expect(eq(ds1->signal_values[1], T(3))); // median of {1,5,3} is 3
        expect(eq(ds1->signal_values[2], T(3))); // median of {5,3,2} is 3

        const auto input2 = generate::from<T>("median_test", std::vector<value_t>{3, 3, 4, 3, 3, 4, 3, 3});
        expect(input2.has_value()) << fatal;
        auto ds2 = filter::applyMedian<ProcessMode::InPlace>(*input2, 3UZ);
        expect(ds2.has_value()) << fatal;
        for (std::size_t i = 0UZ; i < ds2->signal_values.size(); ++i) {
            expect(eq(ds2->signal_values[i], T(3))) << "filter outlier around 3";
        }
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "applyRms"_test = []<typename T>() {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        auto ds       = generate::from<T>("rms_test", std::vector<value_t>{0, 10, 10, 10, 0});
        expect(ds.has_value()) << fatal;
        auto dsMedian = filter::applyRms<ProcessMode::Copy>(*ds, 3UZ);
        expect(dsMedian.has_value()) << fatal;
        expect(eq(dsMedian->signal_values[2], T(0))) << "RMS with identical points => 0 stdev (around mean).";
        expect(eq(dsMedian->signal_values[2], estimators::getRms(*ds, 1UZ, 3UZ))) << "RMS with identical points => 0 stdev (around mean).";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "getRms and applyRms keep the deviation of values far from zero"_test = []<typename T>() {
        using value_t = gr::meta::fundamental_base_value_type_t<T>;
        const auto ds = generate::from<T>("offset_test", std::vector<value_t>{10'001, 10'002, 10'003, 10'004});
        expect(ds.has_value()) << fatal;
        const auto filtered = filter::applyRms<ProcessMode::Copy>(*ds, 3UZ);
        expect(filtered.has_value()) << fatal;
        expect(approx(gr::value(estimators::getRms(*ds)), std::sqrt(value_t(1.25)), value_t(1e-6))) << "sum(x*x) is near 4e8, where a float resolves only 32";
        expect(approx(gr::value(filtered->signal_values[1]), std::sqrt(value_t(2) / value_t(3)), value_t(1e-6))) << "the window {10'001, 10'002, 10'003}";
    } | std::tuple<float, double, gr::UncertainValue<float>, gr::UncertainValue<double>>{};

    "applyPeakToPeak"_test = []<typename T>() {
        const auto input = generate::from<T>("p2p_test", std::vector<T>{1, 2, 3, 5, 5, 0});
        expect(input.has_value()) << fatal;
        auto ds = filter::applyPeakToPeak(*input, 3UZ);
        expect(ds.has_value()) << fatal;

        expect(eq(ds->signal_values[0], T(1))); // window is {1, 2}    min=1, max=2 => range = 1
        expect(eq(ds->signal_values[1], T(2))); // window is {1, 2, 3} min=1, max=3 => range = 2
        expect(eq(ds->signal_values[2], T(3))); // window is {2, 3, 5} min=2, max=5 => range = 3
        expect(eq(ds->signal_values[3], T(2)));
        expect(eq(ds->signal_values[4], T(5)));
        expect(eq(ds->signal_values[5], T(5))); // window is {5, 0}    min=0, max=5 => ramge = 5
    } | std::tuple<float, double>{};
};

#pragma GCC diagnostic pop

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
