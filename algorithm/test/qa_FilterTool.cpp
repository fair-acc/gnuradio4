#include <boost/ut.hpp>

#include <cmath>
#include <complex>
#include <numbers>

#if __cpp_exceptions // the benchmark harness reports by throwing
#include <benchmark.hpp>
#endif

#include <algorithm>
#include <format>
#include <numeric>
#include <ranges>
#include <vector>

#include <gnuradio-4.0/algorithm/ImChart.hpp>
#include <gnuradio-4.0/algorithm/filter/FilterTool.hpp>
#include <gnuradio-4.0/meta/UnitTestHelper.hpp>
#include <gnuradio-4.0/meta/formatter.hpp>

template<gr::filter::ResponseType responseType, std::floating_point T>
[[nodiscard]] std::vector<T> calculateFrequencyResponse(const std::vector<T>& frequencies, const gr::filter::iir::PoleZeroLocations& value) {
    using namespace gr::filter;
    std::vector<double> response(frequencies.size());
    std::ranges::transform(frequencies, response.begin(), [&](const double& frequency) { return calculateResponse<Frequency::Hertz, responseType>(frequency, value); });
    return response;
}

template<gr::filter::ResponseType responseType, std::floating_point T, typename... TFilterCoefficients>
std::vector<double> calculateFrequencyResponse(const std::vector<double>& frequencies, T fs, TFilterCoefficients&&... filterCoefficients) {
    std::vector<gr::filter::FilterCoefficients<T>> collection{std::forward<TFilterCoefficients>(filterCoefficients)...};

    std::vector<double> response;
    response.reserve(frequencies.size());
    for (auto freq : frequencies) {
        auto transform = [normDigitalFrequency = static_cast<T>(freq) / fs](auto& filterSection) { return calculateResponse<gr::filter::Frequency::Normalised, responseType>(normDigitalFrequency, filterSection); };

        if constexpr (responseType == gr::filter::ResponseType::Magnitude) {
            // Magnitude combines multiplicative
            response.emplace_back(std::transform_reduce(collection.cbegin(), collection.cend(), static_cast<T>(1), std::multiplies{}, transform));
        } else {
            // MagnitudeDB, Phase, PhaseDegrees combine additive
            response.emplace_back(std::transform_reduce(collection.cbegin(), collection.cend(), static_cast<T>(0), std::plus{}, transform));
        }
    }
    return response;
}

template<typename Container>
void printFilter(std::string_view name, const Container& filters) {
    if constexpr (gr::filter::iir::HasPoleZeroLocations<Container>) {
        std::print("{}-section:{{ zero({}):{}, pole({}):{} }}\n", name, filters.zeros.size(), filters.zeros, filters.poles.size(), filters.poles);
    } else if constexpr (gr::filter::HasFilterCoefficients<Container>) {
        std::print("{}(1): a({}):{}, b({}):{}\n", name, filters.a.size(), filters.a, filters.b.size(), filters.b);
    } else if constexpr (std::ranges::range<Container> && gr::filter::HasFilterCoefficients<std::ranges::range_value_t<Container>>) {
        std::print("{}({}):", name, std::ranges::size(filters));
        for (const auto& filter : filters) {
            std::print("-section:{{ a({}):{}, b({}):{} }}\n", filter.a.size(), filter.a, filter.b.size(), filter.b);
        }
        std::print("\n");
    } else {
        static_assert(false, "container does not meet requirements for any known filter type.");
    }
}

template<std::size_t width = 51, std::size_t height = 21>
void poleZeroPlot(const gr::filter::iir::PoleZeroLocations& value, double radius = 2.0) {
    constexpr std::size_t samples = 360Z;
    std::vector<double>   xCircle(samples);
    std::vector<double>   yCircle(samples);

    auto angles = std::views::iota(0UZ, samples) | std::views::transform([](auto i) { return 2. * std::numbers::pi * static_cast<double>(i) / static_cast<double>(samples); });
    std::ranges::transform(angles, xCircle.begin(), [](double angle) { return std::cos(angle); });
    std::ranges::transform(angles, yCircle.begin(), [](double angle) { return std::sin(angle); });

    std::vector<double> xPoles(value.poles.size());
    std::vector<double> yPoles(value.poles.size());
    std::ranges::transform(value.poles, xPoles.begin(), [](auto pole) { return pole.real(); });
    std::ranges::transform(value.poles, yPoles.begin(), [](auto pole) { return pole.imag(); });

    std::vector<double> xZeros(value.zeros.size());
    std::vector<double> yZeros(value.zeros.size());
    std::ranges::transform(value.zeros, xZeros.begin(), [](auto pole) { return pole.real(); });
    std::ranges::transform(value.zeros, yZeros.begin(), [](auto pole) { return pole.imag(); });

    radius = std::max(radius, std::max(*std::max_element(xPoles.begin(), xPoles.end()), *std::max_element(yPoles.begin(), yPoles.end())));

    radius            = std::ceil(15 * radius) / 10.0;
    auto chart        = gr::graphs::ImChart<width, height>({{-radius, +radius}, {-radius, +radius}});
    chart.axis_name_x = "Re";
    chart.axis_name_y = "Im";
    chart.drawAxes();

    chart._lastColor = gr::graphs::Color::Type::White;
    chart.draw(xCircle, yCircle);
    chart._lastColor  = chart.kFirstColor;
    chart._n_datasets = 0;
    chart._datasets   = {};

    chart.template draw<gr::graphs::Style::Marker>(xPoles, yPoles, "poles");
    chart.template draw<gr::graphs::Style::Marker>(xZeros, yZeros, "zeros");

    chart.drawLegend();
    chart.printScreen();
}

const boost::ut::suite<"IIR FilterTool"> iirFilterToolTests = [] {
    using namespace boost::ut;
    using namespace gr::filter;
    using enum Frequency;
    using enum ResponseType;
    using enum iir::Design;
    using magic_enum::enum_name;

    "a digital Butterworth low- and high-pass match the bilinear analytic magnitude"_test = [] {
        constexpr double kSampling = 48000.0;
        constexpr double kCutoff   = 1000.0;
        // |H| = 1 / sqrt(1 + r^(2N)), r = tan(pi f / fs) / tan(pi fc / fs); a high-pass has r inverted
        const auto analytic = [](Type type, std::size_t order, double frequency) {
            const double ratio = std::tan(std::numbers::pi * frequency / kSampling) / std::tan(std::numbers::pi * kCutoff / kSampling);
            const double power = std::pow(type == Type::LOWPASS ? ratio : 1.0 / ratio, 2.0 * static_cast<double>(order));
            return 1.0 / std::sqrt(1.0 + power);
        };
        for (const Type type : {Type::LOWPASS, Type::HIGHPASS}) {
            for (const std::size_t order : {2UZ, 3UZ, 4UZ}) {
                const FilterParameters parameters{.order = order, .fLow = kCutoff, .fHigh = kCutoff, .fs = kSampling};
                const auto             whole    = iir::designFilter<double>(type, parameters, BUTTERWORTH);
                const auto             sections = iir::designFilter<double, 2UZ>(type, parameters, BUTTERWORTH);
                expect(whole.has_value() && sections.has_value()) << std::format("{} order {} design is accepted", enum_name(type), order) << fatal;
                for (const double frequency : {200.0, 1000.0, 3000.0, 10000.0, 20000.0}) {
                    const double expected = analytic(type, order, frequency);
                    expect(approx(calculateResponse<Normalised, Magnitude>(frequency / kSampling, *whole), expected, 1e-9)) << std::format("{} order {} at {} Hz", enum_name(type), order, frequency);
                    expect(approx(calculateResponse<Normalised, Magnitude>(frequency / kSampling, *sections), expected, 1e-9)) << std::format("{} biquads order {} at {} Hz", enum_name(type), order, frequency);
                }
            }
        }
    };

    if (std::getenv("DISABLE_SENSITIVE_TESTS") == nullptr) {
        // conditionally enable visual tests outside the CI
        boost::ext::ut::cfg<override> = {.tag = {"visual", "benchmarks"}};
    }

    "IIR filter"_test = [](iir::Design filterDesign) {
        using namespace gr::filter::iir;

        "IIR prototype filter"_test = [&filterDesign] {
            for (std::size_t order = 0UZ; order <= 10UZ; ++order) {
                PoleZeroLocations analogPoleZeros;
                switch (filterDesign) { // only the Elliptic and inverse Chebyshev (Type II) filters have zeros.
                case BUTTERWORTH: analogPoleZeros = calculateFilterButterworth(order); break;
                case CHEBYSHEV1: analogPoleZeros = calculateFilterChebyshevType1(order); break;
                case CHEBYSHEV2: analogPoleZeros = calculateFilterChebyshevType2(order); break;
                case BESSEL: {
                    const auto bessel = calculateFilterBessel(order);
                    expect(bessel.has_value()) << std::format("{} - order {} is unexpectedly refused", enum_name(filterDesign), order) << fatal;
                    analogPoleZeros = *bessel;
                    break;
                }
                default: expect(false) << "unknown filterType" << fatal;
                }

                for (const auto& zero : analogPoleZeros.zeros) {
                    expect(le(zero.real(), 0.)) << std::format("{}::zero{} is not on the left-half plane", enum_name(filterDesign), zero);
                }

                for (const auto& pole : analogPoleZeros.poles) {
                    expect(le(pole.real(), 0.)) << std::format("{}::pole{} is not on the left-half plane", enum_name(filterDesign), pole);
                }

                expect(approx(1.0, iir::calculateResponse<Hertz, Magnitude>(0.0, analogPoleZeros), 0.001)) << std::format("{} - order {} has non-unity gain at DC: {:.4f}", enum_name(filterDesign), order, 1.0 / iir::calculateResponse<Hertz, Magnitude>(0.0, analogPoleZeros));
            }
        };

        "IIR analog filter missing parameters"_test = [&filterDesign] {
            expect(!iir::designAnalogFilter(Type::LOWPASS, {}, filterDesign).has_value()) << "undefined fLow is refused";
            expect(!iir::designAnalogFilter(Type::HIGHPASS, {}, filterDesign).has_value()) << "undefined fHigh is refused";
            expect(!iir::designAnalogFilter(Type::BANDPASS, {}, filterDesign).has_value()) << "undefined fLow is refused";
            expect(!iir::designFilter<double>(Type::LOWPASS, {.fLow = 1.0}, filterDesign).has_value()) << "undefined fs is refused";
        };

        using enum Type;
        "IIR analog filter"_test = [&filterDesign](Type filterType) {
            for (std::size_t order = 2UZ; order <= 10UZ; ++order) {
                constexpr double kDC           = 0.0;
                constexpr double kFreqLow      = 1.0;
                constexpr double kFreqHigh     = 10.0;
                const double     kOmega0       = std::sqrt(kFreqLow * kFreqHigh);
                constexpr double kSampling     = 1000.0;
                constexpr double kNyquist      = kSampling / 2.0;
                const double     kTolerance    = ((filterDesign == CHEBYSHEV2) ? 10 : 1) * 0.01;
                const auto       kFilterParams = FilterParameters{.order = order, .fLow = kFreqLow, .fHigh = kFreqHigh, .attenuationDb = 30, .fs = kSampling};

                // compute analog filter
                const auto analogPoleZeros = iir::designAnalogFilter(filterType, kFilterParams, filterDesign);
                expect(analogPoleZeros.has_value()) << std::format("{}({}) - order {} is unexpectedly refused", enum_name(filterDesign), enum_name(filterType), order) << fatal;

                switch (filterType) {
                case BANDSTOP: expect(le(iir::calculateResponse<Hertz, Magnitude>(kOmega0, *analogPoleZeros), kTolerance)) << std::format("{}({}) - order {} insufficient gain in stop-band: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, iir::calculateResponse<Hertz, Magnitude>(kOmega0, *analogPoleZeros)); [[fallthrough]];
                case LOWPASS: expect(approx(1.0, iir::calculateResponse<Hertz, Magnitude>(kDC, *analogPoleZeros), kTolerance)) << std::format("{}({}) - order {} has non-unity gain at DC: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, iir::calculateResponse<Hertz, Magnitude>(kDC, *analogPoleZeros)); break;
                case HIGHPASS:
                    expect(approx(1.0, iir::calculateResponse<Hertz, Magnitude>(kNyquist, *analogPoleZeros), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at NQ: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, iir::calculateResponse<Hertz, Magnitude>(kNyquist, *analogPoleZeros));
                    expect(le(iir::calculateResponse<Hertz, Magnitude>(kDC, *analogPoleZeros), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, iir::calculateResponse<Hertz, Magnitude>(kOmega0, *analogPoleZeros));
                    break;
                case BANDPASS:
                    expect(approx(1.0, iir::calculateResponse<Hertz, Magnitude>(kOmega0, *analogPoleZeros), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at omega0: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, iir::calculateResponse<Hertz, Magnitude>(kOmega0, *analogPoleZeros));
                    expect(le(iir::calculateResponse<Hertz, Magnitude>(kDC, *analogPoleZeros), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band (DC): {:.4f}", enum_name(filterDesign), enum_name(filterType), order, iir::calculateResponse<Hertz, Magnitude>(kDC, *analogPoleZeros));
                    expect(le(iir::calculateResponse<Hertz, Magnitude>(kNyquist, *analogPoleZeros), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band (NQ): {:.4f}", enum_name(filterDesign), enum_name(filterType), order, iir::calculateResponse<Hertz, Magnitude>(kNyquist, *analogPoleZeros));
                    break;
                }
            }
        } | std::vector{LOWPASS, HIGHPASS, BANDSTOP, BANDPASS};

        "IIR digital filter"_test = [&filterDesign](Type filterType) {
            const std::size_t startingOrder = filterDesign == CHEBYSHEV2 ? 3UZ : 1UZ; // Chebyshev with order <=2 has notorious poor performance for band-pass/stop and <=3 for high-pass at NQ
            for (std::size_t order = startingOrder; order <= 5UZ; ++order) {
                constexpr double kDC           = 0.0;
                constexpr double kFreqLow      = 1.0;
                constexpr double kFreqHigh     = 10.0;
                const double     kOmega0       = std::sqrt(kFreqLow * kFreqHigh);
                constexpr double kSampling     = 1000.0;
                constexpr double kNyquist      = kSampling / 2.0;
                constexpr double kTolerance    = 0.01;
                const auto       kFilterParams = FilterParameters{.order = order, .fLow = kFreqLow, .fHigh = kFreqHigh, .attenuationDb = 50, .fs = kSampling};
                // compute analog and digital filters
                const auto analogPoleZeros = iir::designAnalogFilter(filterType, kFilterParams, filterDesign);
                expect(analogPoleZeros.has_value()) << std::format("({}, {}, {}) creating analog filter is unexpectedly refused", enum_name(filterDesign), order, enum_name(filterType));
                const auto digitalPoleZerosFull = iir::designFilter<double>(filterType, kFilterParams, filterDesign);
                expect(digitalPoleZerosFull.has_value()) << std::format("({}, {}, {}) creating digital unbound filter is unexpectedly refused", enum_name(filterDesign), order, enum_name(filterType)) << fatal;
                const auto digitalPoleZerosBiquads = iir::designFilter<double, 2UZ>(filterType, kFilterParams, filterDesign);
                expect(digitalPoleZerosBiquads.has_value()) << std::format("({}, {}, {}) creating digital biquad filter is unexpectedly refused", enum_name(filterDesign), enum_name(filterType), order) << fatal;

                // coarse response test
                switch (filterType) {
                case BANDSTOP: expect(le(calculateResponse<Normalised, Magnitude>(kOmega0 / kSampling, *digitalPoleZerosBiquads), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, calculateResponse<Normalised, Magnitude>(kOmega0, *digitalPoleZerosBiquads)); [[fallthrough]];
                case LOWPASS: expect(approx(1.0, calculateResponse<Normalised, Magnitude>(kDC, *digitalPoleZerosBiquads), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at DC: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, calculateResponse<Normalised, Magnitude>(kDC, *digitalPoleZerosBiquads)); break;
                case HIGHPASS:
                    expect(approx(1.0, calculateResponse<Normalised, Magnitude>(kNyquist / kSampling, *digitalPoleZerosBiquads), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at NQ: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, calculateResponse<Normalised, Magnitude>(kNyquist / kSampling, *digitalPoleZerosBiquads));
                    expect(le(calculateResponse<Normalised, Magnitude>(kDC, *digitalPoleZerosBiquads), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, calculateResponse<Normalised, Magnitude>(kOmega0 / kSampling, *digitalPoleZerosBiquads));
                    break;
                case BANDPASS:
                    expect(approx(1.0, calculateResponse<Normalised, Magnitude>(kOmega0 / kSampling, *digitalPoleZerosBiquads), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at omega0: {:.4f}", enum_name(filterDesign), enum_name(filterType), order, calculateResponse<Normalised, Magnitude>(kOmega0 / kSampling, *digitalPoleZerosBiquads));
                    expect(le(calculateResponse<Normalised, Magnitude>(kDC, *digitalPoleZerosBiquads), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band (DC): {:.4f}", enum_name(filterDesign), enum_name(filterType), order, calculateResponse<Normalised, Magnitude>(kDC, *digitalPoleZerosBiquads));
                    const double relaxFactor = filterDesign == CHEBYSHEV1 ? 20 : (order <= 2 ? 3.0 : 1.0);
                    expect(le(calculateResponse<Normalised, Magnitude>(kNyquist / kSampling, *digitalPoleZerosBiquads), relaxFactor * kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band (NQ): {:.4f}", enum_name(filterDesign), enum_name(filterType), order, calculateResponse<Normalised, Magnitude>(kNyquist / kSampling, *digitalPoleZerosBiquads));
                    break;
                }

                // generate test frequency range
                auto sequence_range = [](auto start, auto end, auto step) {
                    using namespace std::views; // for iota and transform
                    return iota(1, (end - start) / step + 2) | transform([=](auto i) { return start + step * (i - 1); });
                };
                std::vector<double> frequencies;
                for (auto subrange : {sequence_range(0.1, 0.9, 0.01), sequence_range(1.0, 9.0, 0.1), sequence_range(10.0, 90.0, 1.0), sequence_range(100.0, 490.0, 10.0)}) {
                    std::ranges::move(subrange, std::back_inserter(frequencies));
                }
                // bilinear identity: the digital response at f is the analog one, designed at the pre-warped cut-offs, at fs/pi tan(pi f / fs)
                const auto       warped       = [](double f) { return kSampling / std::numbers::pi * std::tan(std::numbers::pi * f / kSampling); };
                FilterParameters warpedParams = kFilterParams;
                warpedParams.fLow             = warped(kFreqLow);
                warpedParams.fHigh            = warped(kFreqHigh);
                const auto warpedAnalog       = iir::designAnalogFilter(filterType, warpedParams, filterDesign);
                expect(warpedAnalog.has_value()) << std::format("({}, {}, {}) creating pre-warped analog filter is unexpectedly refused", enum_name(filterDesign), enum_name(filterType), order) << fatal;
                std::vector<double> filterResponse   = calculateFrequencyResponse<Magnitude>(frequencies | std::views::transform(warped) | std::ranges::to<std::vector>(), *warpedAnalog);
                std::vector<double> responseDigital1 = calculateFrequencyResponse<Magnitude>(frequencies, kSampling, *digitalPoleZerosFull);
                std::vector<double> responseDigital2 = calculateFrequencyResponse<Magnitude>(frequencies, kSampling, *digitalPoleZerosBiquads);

                //
                for (std::size_t i = 0UZ; i < frequencies.size(); ++i) {
                    const double reference = filterResponse[i]; // N.B in [1]
                    // non-biquad representation is known to be numerically unstable for order > ~4 (N.B. order: 2 -> band-[pass,stop] order: 4
                    if (order <= 2 && reference > 0.01) {
                        expect(le(std::abs(responseDigital1[i] - reference), (filterDesign == BESSEL || filterDesign == CHEBYSHEV2 || order <= 1UZ ? 10 : 1) * kTolerance)) //
                            << std::format("({}, {}, {})@f={}Hz analog-digital mismatch: {:.2f} vs {:.2f}",                                                                 //
                                   enum_name(filterDesign), enum_name(filterType), order, frequencies[i], reference, responseDigital1[i]);
                    }

                    // biquad style filter
                    if (reference > 0.01) { // BESSEL and CHEBYSHEV1 do not preserve the magnitude response perfectly (visually checked OK)
                        const double relaxFactor = (filterDesign == BESSEL || order <= 1UZ || (filterDesign == CHEBYSHEV1 && filterType == HIGHPASS) || (filterDesign == CHEBYSHEV2 && filterType == BANDSTOP)) ? 10 : 1;
                        expect(le(std::abs(responseDigital2[i] - reference), relaxFactor * kTolerance)) << std::format("({}, {}, {})@f={}Hz analog-digital biquad mismatch: {:.2f} vs {:.2f}", //
                            enum_name(filterDesign), enum_name(filterType), order, frequencies[i], reference, responseDigital2[i]);
                    }
                }
            }
        } | std::vector{LOWPASS, HIGHPASS, BANDPASS, BANDSTOP};
    } | std::vector{BUTTERWORTH, BESSEL, CHEBYSHEV1, CHEBYSHEV2};

    "IIR low-pass filter"_test = []<typename FilterType>(FilterType) {
        using namespace gr::filter::iir;
        constexpr double      fs           = 1000.;
        constexpr Design      filterDesign = Design::BUTTERWORTH;
        constexpr std::size_t order        = 4UZ;

        constexpr std::array frequencies{3.0, 3.5, 5., 6.5, 7.0};
        const auto           digitalBandPass = iir::designFilter<double>(Type::BANDPASS, {.order = order, .fLow = 4., .fHigh = 6., .fs = fs}, filterDesign);
        expect(digitalBandPass.has_value()) << fatal;
        for (const auto& frequency : frequencies) {
            auto                          filter       = FilterType(*digitalBandPass);
            [[maybe_unused]] const double expectedGain = calculateResponse<Normalised, Magnitude>(frequency / fs, *digitalBandPass);
            double                        actualGain   = 0.0;
            for (std::size_t i = 0UZ; i < 10'000; ++i) {
                double value = filter.processOne(std::sin(2. * std::numbers::pi * frequency / fs * static_cast<double>(i)));
                if (i > 5'000UZ) { // skip initial transient
                    actualGain = std::max(actualGain, std::abs(value));
                }
            }
#if not defined(__EMSCRIPTEN__) // TODO: check why Emscripten fails to compute using float (old libc++) while gcc/clang do work
            expect(approx(expectedGain, actualGain, 0.01)) << std::format("frequency: {} Hz, expected {} vs. actual gain {} differs", frequency, expectedGain, actualGain);
#endif
        }
    } | std::tuple{Filter<double, 32UZ, Form::DF_I>(), Filter<double, 32UZ, Form::DF_II>(), Filter<double, 32UZ, Form::DF_I_TRANSPOSED>(), Filter<double, 32UZ, Form::DF_II_TRANSPOSED>()};
    ;

    tag("visual") / "basic analog low-/high-/band-pass filter - frequency"_test = []() {
        using namespace gr::graphs;
        using T                = float;
        constexpr double kFMin = 0.1;
        constexpr double kFMax = 1'000.0;

        auto sequence_range = [](auto start, auto end, auto step) {
            using namespace std::views; // for iota and transform
            return iota(1, (end - start) / step + 2) | transform([=](auto i) { return start + step * (i - 1); });
        };

        std::vector<double> frequencies;
        for (auto subrange : {sequence_range(0.1, 0.9, 0.01), sequence_range(1.0, 9.0, 0.1), sequence_range(10.0, 90.0, 1.0), sequence_range(100.0, 1000.0, 10.0)}) {
            std::ranges::move(subrange, std::back_inserter(frequencies));
        }

        constexpr iir::Design kFilterDesign  = BUTTERWORTH;
        constexpr std::size_t kOrder         = 5UZ;
        const auto            filter1        = iir::designAnalogFilter(Type::LOWPASS, {.order = kOrder, .fLow = 1., .attenuationDb = 40}, kFilterDesign);
        const auto            digitalFilter1 = iir::designFilter<T>(Type::LOWPASS, {.order = kOrder, .fLow = 1., .attenuationDb = 40, .fs = kFMax}, kFilterDesign);
        expect(filter1.has_value() && digitalFilter1.has_value()) << "low-pass designs are accepted" << fatal;
        std::vector<double> lowPassResponse = calculateFrequencyResponse<MagnitudeDB>(frequencies, *filter1);
        std::vector<double> lowPassDigital  = calculateFrequencyResponse<MagnitudeDB>(frequencies, static_cast<T>(kFMax), *digitalFilter1);
        const auto          filter2         = iir::designAnalogFilter(Type::HIGHPASS, {.order = kOrder, .fHigh = 10., .attenuationDb = 40}, kFilterDesign);
        const auto          digitalFilter2  = iir::designFilter<T>(Type::HIGHPASS, {.order = kOrder, .fHigh = 10., .attenuationDb = 40, .fs = kFMax}, kFilterDesign);
        expect(filter2.has_value() && digitalFilter2.has_value()) << "high-pass designs are accepted" << fatal;
        std::vector<double> highPassResponse = calculateFrequencyResponse<MagnitudeDB>(frequencies, *filter2);
        std::vector<double> highPassDigital  = calculateFrequencyResponse<MagnitudeDB>(frequencies, static_cast<T>(kFMax), *digitalFilter2);
        const auto          filter3          = iir::designAnalogFilter(Type::BANDPASS, {.order = kOrder, .fLow = 1., .fHigh = 10., .attenuationDb = 40}, kFilterDesign);
        const auto          digitalFilter3   = iir::designFilter<T>(Type::BANDPASS, {.order = kOrder, .fLow = 1., .fHigh = 10., .attenuationDb = 40, .fs = kFMax}, kFilterDesign);
        expect(filter3.has_value() && digitalFilter3.has_value()) << "band-pass designs are accepted" << fatal;
        std::vector<double> bandPassResponse = calculateFrequencyResponse<MagnitudeDB>(frequencies, *filter3);
        std::vector<double> bandPassDigital  = calculateFrequencyResponse<MagnitudeDB>(frequencies, static_cast<T>(kFMax), *digitalFilter3);

        expect(ge(frequencies.size(), 1UZ));
        expect(eq(frequencies.size(), lowPassResponse.size()));
        // pole-zero plots:
        poleZeroPlot(iir::calculateFilterButterworth(kOrder), 1.2);
        poleZeroPlot(iir::calculateFilterChebyshevType2(kOrder), 2.2);
        poleZeroPlot(iir::lowPassProtoToBandPass(iir::calculateFilterChebyshevType2(kOrder, 40.), {.fLow = 10., .fHigh = 20.}), kOrder);

        // plot
        auto chart        = gr::graphs::ImChart<119, 21, LogAxisTransform>({{kFMin, kFMax}, {-45., +5}});
        chart.axis_name_x = "[Hz]";
        chart.axis_name_y = "[dB]";
        chart.draw(frequencies, lowPassResponse, "low");
        chart.draw(frequencies, highPassResponse, "high");
        chart.draw(frequencies, bandPassResponse, "band-pass");

        chart.draw(frequencies, lowPassDigital, std::format("IIR low(N={})", countFilterCoefficients(*digitalFilter1)));
        chart.draw(frequencies, highPassDigital, std::format("high({})", countFilterCoefficients(*digitalFilter2)));
        chart.draw(frequencies, bandPassDigital, std::format("band-pass({})", countFilterCoefficients(*digitalFilter3)));
        chart.draw();
    };

    tag("visual") / "basic IIR band-pass filter frequency"_test = []() {
        using namespace gr::filter::iir;
        using T                       = float;
        constexpr double fs           = 1000.;
        constexpr Design filterDesign = BUTTERWORTH;
        constexpr double xMin         = 0.0;
        constexpr double xMax         = 2.01;

        std::vector<double> xValues(static_cast<std::size_t>((xMax - xMin) * fs));
        for (std::size_t i = 0UZ; i < xValues.size(); ++i) {
            xValues[i] = xMin + static_cast<double>(i) / fs;
        }

        auto chart        = gr::graphs::ImChart<120, 16>({{xMin, xMax}, {-5.0, +5.0}});
        chart.axis_name_x = "time [s]";
        chart.axis_name_y = "IIR filter amplitude [a.u.]";

        const auto digitalBandPass = iir::designFilter<T>(Type::BANDPASS, {.order = 4UZ, .fLow = 4., .fHigh = 6., .fs = fs}, filterDesign);
        expect(digitalBandPass.has_value()) << fatal;

        const auto secondOrderLowPass = FilterCoefficients<T>{{static_cast<T>(1. / 6474.5), static_cast<T>(2. / 6474.5), static_cast<T>(1. / 6474.5)}, {1, static_cast<T>(-1.96454), static_cast<T>(0.96515)}};
        printFilter("secondOrderLowPass", secondOrderLowPass);

        for (const auto& frequency : {3.0, 3.5, 5., 6.5, 7.0}) {
            auto filter = Filter<T, 32UZ>(*digitalBandPass);
            // auto filter = Filter<double>(secondOrderLowPass);
            // auto filter = Filter<double>(simpleLowPass);
            std::vector<double> yValue(xValues.size());
            std::vector<double> yFiltered(xValues.size());
            std::transform(xValues.cbegin(), xValues.cend(), yValue.begin(), [frequency](double t) { return 3.0 * std::sin(2. * std::numbers::pi * frequency * t); });
            std::transform(yValue.cbegin(), yValue.cend(), yFiltered.begin(), [&filter](double y) { return filter.processOne(static_cast<T>(y)); });
            chart.draw(xValues, yFiltered, std::format("filtered@{}Hz", frequency));
        }

        chart.draw();
    };

    tag("visual") / "basic FIR/IIR step-response with UncertainValue Propagation"_test = [](const bool useFIR) {
        using namespace gr::filter::iir;
        using namespace gr::filter::fir;
        using enum gr::algorithm::window::Type;
        const double     noiseFigure   = useFIR ? 2.5 : 5.0;
        constexpr double fs            = 100.;
        constexpr double xMin          = 0.0;
        constexpr double xMax          = 2.01;
        constexpr double stepPosition  = 0.25;
        constexpr double stepAmplitude = 3.0;

        std::vector<double> xValues(static_cast<std::size_t>((xMax - xMin) * fs));
        std::vector<double> yValue(xValues.size());
        for (std::size_t i = 0UZ; i < xValues.size(); ++i) {
            xValues[i] = xMin + static_cast<double>(i) / fs;
        }
        std::transform(xValues.cbegin(), xValues.cend(), yValue.begin(), [](double t) { return t < stepPosition ? 0.0 : stepAmplitude; });

        std::println("");
        using Un = gr::UncertainValue<double>;
        for (const auto& frequency : {1.0, 2.0, 4.0}) {
            const auto digitalLowPass = useFIR ? fir::designFilter<double>(Type::LOWPASS, {.order = 1UZ, .fLow = frequency, .fs = fs}, Hamming).transform([](const FilterCoefficients<double>& coefficients) { return std::vector{coefficients}; }) : iir::designFilter<double>(Type::LOWPASS, {.order = 2UZ, .fLow = frequency, .fs = fs}, BESSEL);
            expect(digitalLowPass.has_value()) << std::format("{} LP@{}Hz design is accepted", useFIR ? "FIR" : "IIR", frequency) << fatal;
            auto filter = ErrorPropagatingFilter<Un>(*digitalLowPass);
            filter.reset({0.0, noiseFigure});

            std::vector<Un>     yFiltered(xValues.size());
            std::vector<double> yMean(xValues.size());
            std::vector<double> yMin(xValues.size());
            std::vector<double> yMax(xValues.size());
            std::transform(yValue.cbegin(), yValue.cend(), yFiltered.begin(), [&filter, &noiseFigure](double y) { return filter.processOne({y, noiseFigure}); });
            std::transform(yFiltered.cbegin(), yFiltered.cend(), yMean.begin(), [](Un val) { return gr::value(val); });
            std::transform(yFiltered.cbegin(), yFiltered.cend(), yMin.begin(), [](Un val) { return gr::value(val) - gr::uncertainty(val); });
            std::transform(yFiltered.cbegin(), yFiltered.cend(), yMax.begin(), [](Un val) { return gr::value(val) + gr::uncertainty(val); });

            auto chart        = gr::graphs::ImChart<120, 18>({{xMin, xMax}, {-1.0, +4.0}});
            chart.axis_name_x = "time [s]";
            chart.axis_name_y = std::string(useFIR ? "FIR" : "IIR") + " filter amplitude [a.u.]";
            chart.draw(xValues, yValue, "reference");

            if (useFIR) {
                chart._lastColor = gr::graphs::Color::next(chart._lastColor);
            }
            const auto colourSave = chart._lastColor;
            chart.draw(xValues, yMin, "");
            chart._lastColor = colourSave;
            chart.draw(xValues, yMax, "");
            chart._lastColor = colourSave;
            chart.draw(xValues, yMean, std::format("LP@{}Hz - input {:.2} vs output {:.2} noise figure", frequency, noiseFigure, gr::uncertainty(yFiltered.back())));
            chart.draw();
            std::println("");
        }
    } | std::vector{true, false};

    "quantitative FIR/IIR step-response-pass with UncertainValue Propagation"_test = [](const bool useFIR) {
        using namespace gr::filter::iir;
        using namespace gr::filter::fir;
        using enum gr::algorithm::window::Type;
        const double     noiseFigure   = 5.0;
        constexpr double fs            = 100.;
        constexpr double flow          = 4.0;
        constexpr double xMin          = 0.0;
        constexpr double xMax          = 2.01;
        constexpr double stepPosition  = 1.0;
        constexpr double stepAmplitude = 3.0;

        std::vector<double> xValues(static_cast<std::size_t>((xMax - xMin) * fs));
        std::vector<double> yValue(xValues.size());
        for (std::size_t i = 0UZ; i < xValues.size(); ++i) {
            xValues[i] = xMin + static_cast<double>(i) / fs;
        }
        std::transform(xValues.cbegin(), xValues.cend(), yValue.begin(), [](double t) { return t < stepPosition ? 0.0 : stepAmplitude; });

        using Un = gr::UncertainValue<double>;

        const auto digitalLowPass = useFIR ? fir::designFilter<double>(Type::LOWPASS, {.order = 1UZ, .fLow = flow, .fs = fs}, Hamming).transform([](const FilterCoefficients<double>& coefficients) { return std::vector{coefficients}; }) : iir::designFilter<double>(Type::LOWPASS, {.order = 2UZ, .fLow = flow, .fs = fs}, BESSEL);
        expect(digitalLowPass.has_value()) << std::format("{} - design is accepted", useFIR ? "FIR" : "IIR") << fatal;
        auto filter = ErrorPropagatingFilter<Un>(*digitalLowPass);
        filter.reset({0.0, noiseFigure});

        std::vector<Un> yFiltered(xValues.size());
        std::transform(yValue.cbegin(), yValue.cend(), yFiltered.begin(), [&filter, &noiseFigure](double y) { return filter.processOne({y, noiseFigure}); });

        auto filterType = useFIR ? "FIR" : "IIR";
        expect(approx(0.0, gr::value(yFiltered.front()), 0.001)) << std::format("{} - initial value", filterType);
        expect(approx(stepAmplitude, gr::value(yFiltered.back()), 0.001)) << std::format("{} - last value", filterType);
        const double_t Neff = fs / flow;
        // FIR has a poorer noise rejection performance than IIR, thus the additional factor 1.5 relaxation.
        const double_t expectedNoiseFigure = noiseFigure / std::sqrt(Neff) * (useFIR ? 1.5 : 1.0);
        expect(le(gr::uncertainty(yFiltered[10]), expectedNoiseFigure)) << std::format("{} - initial value", filterType);
        expect(le(gr::uncertainty(yFiltered.back()), expectedNoiseFigure)) << std::format("{} - last value", filterType);
    } | std::vector{true, false};
};

const boost::ut::suite<"FIR FilterTool"> firFilterToolTests = [] {
    using namespace boost::ut;
    using namespace gr::filter;
    using enum Frequency;
    using enum ResponseType;
    using magic_enum::enum_name;

    if (std::getenv("DISABLE_SENSITIVE_TESTS") == nullptr) {
        // conditionally enable visual tests outside the CI
        boost::ext::ut::cfg<override> = {.tag = {"visual", "benchmarks"}};
    }

    using enum gr::algorithm::window::Type;
    "IIR digital filter"_test = [](gr::algorithm::window::Type filterDesign) {
        using enum gr::filter::Type;

        "IIR digital filter"_test = [&filterDesign](Type filterType) {
            constexpr auto kFilterParams = FilterParameters{.order = 4UZ, .fLow = 1.0, .fHigh = 10.0, .attenuationDb = 60, .fs = 1000.0};

            // compute analog and digital filters

            const auto digitalFilter = fir::designFilter<double>(filterType, kFilterParams, filterDesign);
            expect(digitalFilter.has_value()) << std::format("({}, {}, {}) creating digital unbound filter is unexpectedly refused", enum_name(filterDesign), kFilterParams.order, enum_name(filterType)) << fatal;

            // coarse response test
            constexpr double kTolerance = 0.01;
            constexpr double kDC        = 0.0;
            constexpr double kNyquist   = 0.48;
            const double     kOmega0    = std::sqrt(kFilterParams.fLow * kFilterParams.fHigh) / kFilterParams.fs;
            switch (filterType) {
            case BANDSTOP: expect(le(calculateResponse<Normalised, Magnitude>(kOmega0, *digitalFilter), 5. * kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band: {:.4f}", enum_name(filterDesign), enum_name(filterType), kFilterParams.order, calculateResponse<Normalised, Magnitude>(kOmega0, *digitalFilter)); [[fallthrough]];
            case LOWPASS: expect(approx(1.0, calculateResponse<Normalised, Magnitude>(kDC, *digitalFilter), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at DC: {:.4f}", enum_name(filterDesign), enum_name(filterType), kFilterParams.order, calculateResponse<Normalised, Magnitude>(kDC, *digitalFilter)); break;
            case HIGHPASS:
                expect(approx(1.0, calculateResponse<Normalised, Magnitude>(kNyquist, *digitalFilter), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at NQ: {:.4f}", enum_name(filterDesign), enum_name(filterType), kFilterParams.order, calculateResponse<Normalised, Magnitude>(kNyquist, *digitalFilter));
                expect(le(calculateResponse<Normalised, Magnitude>(kDC, *digitalFilter), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band: {:.4f}", enum_name(filterDesign), enum_name(filterType), kFilterParams.order, calculateResponse<Normalised, Magnitude>(kOmega0, *digitalFilter));
                break;
            case BANDPASS:
                expect(approx(1.0, calculateResponse<Normalised, Magnitude>(kOmega0, *digitalFilter), kTolerance)) << std::format("({}, {}, {}) has non-unity gain at omega0: {:.4f}", enum_name(filterDesign), enum_name(filterType), kFilterParams.order, calculateResponse<Normalised, Magnitude>(kOmega0, *digitalFilter));
                expect(le(calculateResponse<Normalised, Magnitude>(kDC, *digitalFilter), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band (DC): {:.4f}", enum_name(filterDesign), enum_name(filterType), kFilterParams.order, calculateResponse<Normalised, Magnitude>(kDC, *digitalFilter));
                expect(le(calculateResponse<Normalised, Magnitude>(kNyquist, *digitalFilter), kTolerance)) << std::format("({}, {}, {}) insufficient gain in stop-band (NQ): {:.4f}", enum_name(filterDesign), enum_name(filterType), kFilterParams.order, calculateResponse<Normalised, Magnitude>(kNyquist, *digitalFilter));
                break;
            }

            // N.B. cannot test magnitude response shape since there are not analog-vs-digital equivalents to compare
        } | std::vector{LOWPASS, HIGHPASS, BANDPASS, BANDSTOP}; //
    } | std::vector{Kaiser, Hamming, Hann};

    tag("visual") / "basic fir tests"_test = []() {
        using namespace gr::graphs;
        constexpr auto kFilterParams = FilterParameters{.order = 4UZ, .fLow = 1.0, .fHigh = 10.0, .gain = 0.5, .attenuationDb = 50., .fs = 1000.0};

        using enum gr::algorithm::window::Type;
        const auto window = Kaiser;
        using enum gr::filter::Type;

        // generate test frequency range
        auto sequence_range = [](auto start, auto end, auto step) {
            using namespace std::views; // for iota and transform
            return iota(1, (end - start) / step + 2) | transform([=](auto i) { return start + step * (i - 1); });
        };
        std::vector<double> frequencies;
        for (auto subrange : {sequence_range(0.1, 0.9, 0.01), sequence_range(1.0, 9.0, 0.01), sequence_range(10.0, 90.0, 0.1), sequence_range(100.0, 490.0, 10.0)}) {
            std::ranges::move(subrange, std::back_inserter(frequencies));
        }
        const auto lowPassFilter  = fir::designFilter<double>(LOWPASS, kFilterParams, window);
        const auto highPassFilter = fir::designFilter<double>(HIGHPASS, kFilterParams, window);
        const auto bandPassFilter = fir::designFilter<double>(BANDPASS, kFilterParams, window);
        expect(lowPassFilter.has_value() && highPassFilter.has_value() && bandPassFilter.has_value()) << "low-, high- and band-pass designs are accepted" << fatal;
        std::vector<double> lowPassResponse  = calculateFrequencyResponse<MagnitudeDB>(frequencies, kFilterParams.fs, *lowPassFilter);
        std::vector<double> highPassResponse = calculateFrequencyResponse<MagnitudeDB>(frequencies, kFilterParams.fs, *highPassFilter);
        std::vector<double> bandPassResponse = calculateFrequencyResponse<MagnitudeDB>(frequencies, kFilterParams.fs, *bandPassFilter);

        // plots
        auto chart        = gr::graphs::ImChart<119, 21, LogAxisTransform>({{0.1, kFilterParams.fs}, {-45., +5}});
        chart.axis_name_x = "[Hz]";
        chart.axis_name_y = "[dB]";
        chart.draw(frequencies, lowPassResponse, std::format("FIR low(N={})", countFilterCoefficients(*lowPassFilter)));
        chart.draw(frequencies, highPassResponse, std::format("high({})", countFilterCoefficients(*highPassFilter)));
        chart.draw(frequencies, bandPassResponse, std::format("band-pass({})", countFilterCoefficients(*bandPassFilter)));
        chart.draw();

        auto highPassResponses        = gr::graphs::ImChart<119, 21, LogAxisTransform>({{0.1, kFilterParams.fs}, {-45., +5}});
        highPassResponses.axis_name_x = "[Hz]";
        highPassResponses.axis_name_y = "band-stop response [dB]";
        for (auto& windowType : {Kaiser, Hamming, Rectangular, Hann, BlackmanNuttall}) {
            const auto filter = fir::designFilter<double>(BANDSTOP, kFilterParams, windowType);
            expect(filter.has_value()) << std::format("{} band-stop design is accepted", enum_name(windowType)) << fatal;
            std::vector<double> response = calculateFrequencyResponse<MagnitudeDB>(frequencies, kFilterParams.fs, *filter);
            highPassResponses.draw(frequencies, response, std::format("{}({})", enum_name(windowType), filter->b.size()));
        }
        highPassResponses.draw();
    };

    tag("visual") / "basic FIR band-pass filter frequency"_test = []() {
        constexpr auto   kFilterParams = FilterParameters{.order = 2UZ, .fLow = 4., .fHigh = 6., .attenuationDb = 50, .fs = 1000.0};
        constexpr double xMin          = 0.0;
        constexpr double xMax          = 2.01;

        std::vector<double> xValues(static_cast<std::size_t>((xMax - xMin) * kFilterParams.fs));
        for (std::size_t i = 0UZ; i < xValues.size(); ++i) {
            xValues[i] = xMin + static_cast<double>(i) / kFilterParams.fs;
        }

        auto chart        = gr::graphs::ImChart<120, 16>({{xMin, xMax}, {-5.0, +5.0}});
        chart.axis_name_x = "time [s]";
        chart.axis_name_y = "FIR filter amplitude [a.u.]";

        const auto window          = gr::algorithm::window::Type::Kaiser;
        const auto digitalBandPass = fir::designFilter<double>(Type::BANDPASS, kFilterParams, window);
        expect(digitalBandPass.has_value()) << fatal;
        // printFilter("digitalBandPass", digitalBandPass);
        for (const auto& frequency : {3.0, 3.5, 5., 6.5, 7.0}) {
            auto                filter = Filter<double>(*digitalBandPass);
            std::vector<double> yValue(xValues.size());
            std::vector<double> yFiltered(xValues.size());
            std::transform(xValues.cbegin(), xValues.cend(), yValue.begin(), [frequency](double t) { return 3.0 * std::sin(2. * std::numbers::pi * frequency * t); });
            std::transform(yValue.cbegin(), yValue.cend(), yFiltered.begin(), [&filter](double y) { return filter.processOne(y); });
            chart.draw(xValues, yFiltered, std::format("filtered@{}Hz", frequency));
        }

        chart.draw();
    };
};

const boost::ut::suite<"FIR band-pass and band-stop sign"> _firBandSign = [] {
    using namespace boost::ut;
    using namespace gr::filter;

    /** H(f) = sum_n b[n] e^{-j 2 pi f n / fs} with the linear phase of the centre tap removed: real and signed for a symmetric FIR */
    const auto zeroPhaseResponse = [](const FilterCoefficients<double>& filter, double f, double fs) {
        const double         M = 0.5 * static_cast<double>(filter.b.size() - 1UZ);
        std::complex<double> H{};
        for (std::size_t n = 0UZ; n < filter.b.size(); ++n) {
            H += filter.b[n] * std::polar(1.0, -2.0 * std::numbers::pi * f * (static_cast<double>(n) - M) / fs);
        }
        return H.real();
    };

    "a FIR band-pass passes its band with gain +1, not -1, and stops DC and Nyquist"_test = [&] {
        const auto bandPass = fir::designFilter<double>(Type::BANDPASS, {.order = 3UZ, .fLow = 100.0, .fHigh = 200.0, .fs = 1000.0});
        expect(bandPass.has_value()) << fatal;
        expect(approx(zeroPhaseResponse(*bandPass, std::sqrt(100.0 * 200.0), 1000.0), 1.0, 0.02)) << "in phase at the band's geometric centre";
        expect(le(std::abs(zeroPhaseResponse(*bandPass, 0.0, 1000.0)), 0.02) && le(std::abs(zeroPhaseResponse(*bandPass, 450.0, 1000.0)), 0.02));
    };

    "a FIR band-stop removes its band to the design's 40 dB and keeps DC and Nyquist at +1"_test = [&] {
        const auto bandStop = fir::designFilter<double>(Type::BANDSTOP, {.order = 3UZ, .fLow = 100.0, .fHigh = 200.0, .fs = 1000.0});
        expect(bandStop.has_value()) << fatal;
        expect(le(std::abs(zeroPhaseResponse(*bandStop, 150.0, 1000.0)), 0.02)) << "the notch at the band's centre";
        expect(approx(zeroPhaseResponse(*bandStop, 0.0, 1000.0), 1.0, 0.02) && approx(zeroPhaseResponse(*bandStop, 450.0, 1000.0), 1.0, 0.02));
    };
};

const boost::ut::suite<"2nd-order resonator"> _resonsatorTests = [] {
    using namespace boost::ut;
    using namespace gr::filter;
    using enum Frequency;
    using enum ResponseType;
    using enum gr::filter::Type;
    using enum iir::Design;
    using magic_enum::enum_name;

    tag("visual") / "visual frequency-domain"_test = []() {
        using namespace gr::graphs;
        constexpr double fs = 1000.0;

        // generate test frequency range
        auto sequence_range = [](auto start, auto end, auto step) {
            using namespace std::views; // for iota and transform
            return iota(1, (end - start) / step + 2) | transform([=](auto i) { return start + step * (i - 1); });
        };
        std::vector<double> frequencies;
        for (auto subrange : {sequence_range(0.1, 0.9, 0.01), sequence_range(1.0, 9.0, 0.01), sequence_range(10.0, 90.0, 0.1), sequence_range(100.0, 490.0, 10.0)}) {
            std::ranges::move(subrange, std::back_inserter(frequencies));
        }
        const auto resonator1 = iir::designResonatorPhysical(fs, 10., 0.01);
        const auto resonator2 = iir::designResonatorPhysical(fs, 10., 0.10);
        const auto resonator3 = iir::designResonatorPhysical(fs, 10., 0.999);
        expect(resonator1.has_value() && resonator2.has_value() && resonator3.has_value()) << "resonator designs are accepted" << fatal;
        std::vector<double> responseResonator1 = calculateFrequencyResponse<MagnitudeDB>(frequencies, fs, *resonator1);
        std::vector<double> responseResonator2 = calculateFrequencyResponse<MagnitudeDB>(frequencies, fs, *resonator2);
        std::vector<double> responseResonator3 = calculateFrequencyResponse<MagnitudeDB>(frequencies, fs, *resonator3);

        // plots
        auto chart        = gr::graphs::ImChart<119, 21, LogAxisTransform>({{0.1, fs}, {-20., +40}});
        chart.axis_name_x = "[Hz]";
        chart.axis_name_y = "[dB]";
        chart.draw(frequencies, responseResonator1, std::format("Resonator: \\zeta=0.01)", countFilterCoefficients(*resonator1)));
        chart.draw(frequencies, responseResonator2, std::format("\\zeta=0.1)", countFilterCoefficients(*resonator2)));
        chart.draw(frequencies, responseResonator3, std::format("\\zeta=1.00)", countFilterCoefficients(*resonator3)));
        chart.draw();
    };

    tag("visual") / "visual time-domain"_test = []() {
        constexpr double fs   = 1000.0;
        constexpr double xMin = 0.0;
        constexpr double xMax = 1.05;

        std::vector<double> xValues(static_cast<std::size_t>((xMax - xMin) * fs));
        for (std::size_t i = 0UZ; i < xValues.size(); ++i) {
            xValues[i] = xMin + static_cast<double>(i) / fs;
        }

        auto chart        = gr::graphs::ImChart<120, 25>({{xMin, xMax}, {-0.15, +2.05}});
        chart.axis_name_x = "time [s]";
        chart.axis_name_y = "resonator response [a.u.]";

        for (const auto& zeta : {0.01, 0.1, 0.99}) {
            const auto resonator = iir::designResonatorPhysical(fs, 10., zeta);
            expect(resonator.has_value()) << std::format("resonance@zeta={} design is accepted", zeta) << fatal;
            auto                filter = Filter<double>(*resonator);
            std::vector<double> yValue(xValues.size());
            std::vector<double> yFiltered(xValues.size());
            std::transform(xValues.cbegin(), xValues.cend(), yValue.begin(), [](double t) { return t < 0.05 ? 0.0 : 1.0; });
            std::transform(yValue.cbegin(), yValue.cend(), yFiltered.begin(), [&filter](double y) { return filter.processOne(y); });
            chart.draw(xValues, yFiltered, std::format("resonance@zeta={}", zeta));
        }

        chart.draw();
    };

    "frequency response"_test = []() {
        constexpr double fs        = 1000.0;
        constexpr double frequency = 100.0;
        constexpr double zeta      = 0.01;

        const auto resonator = iir::designResonatorPhysical(fs, frequency, zeta);
        expect(resonator.has_value()) << fatal;

        std::vector<double> frequencies = {50.0, 75.0, 100.0, 125.0, 150.0};
        auto                response    = calculateFrequencyResponse<Magnitude>(frequencies, fs, *resonator);

        expect(ge(response[2], 10.0)) << std::format("gain {:.4f} at resonant frequency {:.0f} Hz", response[2], frequencies[2]);

        expect(le(response[0], response[1])) << std::format("gains {:.4f} @ {:.0f} < {:.4f} at {:.0f} should fall off (left side).", response[0], frequencies[0], response[1], frequencies[1]);
        expect(le(response[1], response[2])) << std::format("gains {:.4f} @ {:.0f} < {:.4f} at {:.0f} should fall off (left side).", response[1], frequencies[1], response[2], frequencies[2]);
        expect(le(response[3], response[2])) << std::format("gains {:.4f} @ {:.0f} < {:.4f} at {:.0f} should fall off (right side).", response[3], frequencies[3], response[2], frequencies[2]);
        expect(le(response[4], response[3])) << std::format("gains {:.4f} @ {:.0f} < {:.4f} at {:.0f} should fall off (right side).", response[4], frequencies[4], response[3], frequencies[3]);
    };

    "impulse response"_test = []() {
        constexpr double      fs        = 1000.0;
        constexpr double      frequency = 100.0;
        constexpr double      zeta      = 0.05;
        constexpr std::size_t steps     = 1000;

        const auto resonator = iir::designResonatorPhysical(fs, frequency, zeta);
        expect(resonator.has_value()) << fatal;
        auto filter = Filter<double>(*resonator);

        std::vector<double> impulse(steps, 0.0);
        impulse[0] = 1.0; // impulse at t=0

        std::vector<double> absResponse(steps);
        std::transform(impulse.begin(), impulse.end(), absResponse.begin(), [&filter](double sample) { return std::abs(filter.processOne(sample)); });

        // track peaks in abs response
        std::vector<double> peaks;
        for (std::size_t i = 1; i < steps - 1; ++i) {
            if (absResponse[i] > absResponse[i - 1] && absResponse[i] > absResponse[i + 1]) {
                peaks.push_back(absResponse[i]);
            }
        }
        expect(ge(peaks.size(), 10UZ)) << "no peaks found";

        for (std::size_t i = 1; i < peaks.size(); ++i) {
            expect(le(peaks[i], peaks[i - 1])) << std::format("insufficient peak decay at index {}", i);
        }
    };

    "designResonatorDigital - corner cases"_test = []() {
        constexpr double fs         = 1000.0;
        constexpr double frequency  = 100.0;
        constexpr double poleRadius = 0.95;

        expect(!iir::designResonatorDigital(0.0, frequency, poleRadius).has_value()) << "zero sampling rate is refused.";
        expect(!iir::designResonatorDigital(fs, -frequency, poleRadius).has_value()) << "negative frequency is refused.";
        expect(!iir::designResonatorDigital(fs, fs / 2.0, poleRadius).has_value()) << "frequency equal to Nyquist rate is refused.";
        expect(!iir::designResonatorDigital(fs, frequency, 0.0).has_value()) << "pole radius of 0.0 is refused.";
        expect(!iir::designResonatorDigital(fs, frequency, 1.0).has_value()) << "pole radius of 1.0 is refused.";
        expect(!iir::designResonatorDigital(fs, frequency, 1.01).has_value()) << "Pole radius greater than 1.0 is refused.";
    };

    "designResonatorPhysical - corner cases"_test = []() {
        constexpr double fs          = 1000.0;
        constexpr double frequency   = 100.0;
        constexpr double zetaDamping = 0.1;

        expect(!iir::designResonatorPhysical(0.0, frequency, zetaDamping).has_value()) << "zero sampling rate is refused.";
        expect(!iir::designResonatorPhysical(fs, -frequency, zetaDamping).has_value()) << "negative frequency is refused.";
        expect(!iir::designResonatorPhysical(fs, frequency, -0.01).has_value()) << "negative zeta damping is refused.";
    };

    "designResonatorRF - corner cases"_test = []() {
        constexpr double fs        = 1000.0;
        constexpr double frequency = 100.0;
        constexpr double Q         = 10.0;

        expect(!iir::designResonatorRF(0.0, frequency, Q).has_value()) << "zero sampling rate is refused.";
        expect(!iir::designResonatorRF(fs, -frequency, Q).has_value()) << "negative frequency is refused.";
        expect(!iir::designResonatorRF(fs, frequency, 0.0).has_value()) << "zero Q factor is refused.";
        expect(!iir::designResonatorRF(fs, frequency, -5.0).has_value()) << "negative Q factor is refused.";
    };
};

const boost::ut::suite<"IIR & FIR Benchmarks"> filterBenchmarks = [] {
    using namespace boost::ut;
    using namespace gr::filter;
    using enum Frequency;
    using enum ResponseType;
    using enum gr::filter::Type;
    using enum iir::Design;
    using magic_enum::enum_name;

    "IIR vs. FIR coefficients"_test = [](Type filterType) {
        constexpr FilterParameters kFilterParameter{.order = 4UZ, .fLow = 4., .fHigh = 6., .attenuationDb = 50., .fs = 1000.};
        const auto                 iirFilter = iir::designFilter<double>(filterType, kFilterParameter);
        const auto                 firFilter = fir::designFilter<double>(filterType, kFilterParameter);
        expect(iirFilter.has_value() && firFilter.has_value()) << std::format("{} designs are accepted", enum_name(filterType)) << fatal;
        std::size_t nIIR = countFilterCoefficients(*iirFilter);
        std::size_t nFIR = countFilterCoefficients(*firFilter);
        expect(le(nIIR, nFIR)) << std::format("{} complexity: #IIR {} vs. #FIR {}", enum_name(filterType), nIIR, nFIR);
        tag("visual") / "filter benchmarks"_test = [&] { std::print("{} complexity: #IIR {} vs. #FIR {}\n", enum_name(filterType), nIIR, nFIR); };
    } | std::vector{LOWPASS, HIGHPASS, BANDPASS, BANDSTOP};

    "IIR vs. FIR magnitude and phase"_test = []() {
        using namespace gr::graphs;
        using enum gr::algorithm::window::Type;

        constexpr FilterParameters kFilterParameter{.order = 4UZ, .fLow = 10., .gain = 0.5, .fs = 1000.};
        const auto                 iirFilter1 = iir::designFilter<double>(LOWPASS, kFilterParameter, BUTTERWORTH);
        const auto                 iirFilter2 = iir::designFilter<double>(LOWPASS, kFilterParameter, BESSEL);
        const auto                 firFilter1 = fir::designFilter<double>(LOWPASS, kFilterParameter, Kaiser);
        const auto                 firFilter2 = fir::designFilter<double>(LOWPASS, kFilterParameter, Hamming);
        expect(iirFilter1.has_value() && iirFilter2.has_value() && firFilter1.has_value() && firFilter2.has_value()) << "Butterworth, Bessel, Kaiser and Hamming designs are accepted" << fatal;

        // generate test frequency range
        auto sequence_range = [](auto start, auto end, auto step) {
            using namespace std::views; // for iota and transform
            return iota(1, (end - start) / step + 2) | transform([=](auto i) { return start + step * (i - 1); });
        };
        std::vector<double> frequencies;
        for (auto subrange : {sequence_range(0.1, 0.9, 0.01), sequence_range(1.0, 9.0, 0.01), sequence_range(10.0, 90.0, 0.1), sequence_range(100.0, 490.0, 10.0)}) {
            std::ranges::move(subrange, std::back_inserter(frequencies));
        }

        //
        const auto magResponse = [&frequencies, &kFilterParameter](auto& filter) { return calculateFrequencyResponse<MagnitudeDB>(frequencies, kFilterParameter.fs, filter); };

        auto magnitudeChart        = gr::graphs::ImChart<119, 21, LogAxisTransform>({{0.1, kFilterParameter.fs}, {-45., +5}});
        magnitudeChart.axis_name_x = "[Hz]";
        magnitudeChart.axis_name_y = "IIR vs. FIR response [dB]";
        magnitudeChart.draw(frequencies, magResponse(*iirFilter1), std::format("Butterworth(N={})", countFilterCoefficients(*iirFilter1)));
        magnitudeChart.draw(frequencies, magResponse(*iirFilter2), std::format("Bessel({})", countFilterCoefficients(*iirFilter1)));
        magnitudeChart.draw(frequencies, magResponse(*firFilter1), std::format("Kaiser({})", countFilterCoefficients(*firFilter1)));
        magnitudeChart.draw(frequencies, magResponse(*firFilter2), std::format("Hamming({})", countFilterCoefficients(*firFilter2)));

        magnitudeChart.draw();

        const double filterFs      = kFilterParameter.fs; // g++-16 ICEs on kFilterParameter inside the generic lambda below
        const auto   phaseResponse = [&frequencies, filterFs](auto& filter, double corr, double offset = 0.) {
            const auto groupDelay = (corr + static_cast<double>(countFilterCoefficients(filter)) - 1.0) / 2.0 / filterFs; // just a coarse estimate

            auto normalisedPhase = calculateFrequencyResponse<PhaseDegrees>(frequencies, filterFs, filter);
            std::transform(normalisedPhase.begin(), normalisedPhase.end(), frequencies.begin(), normalisedPhase.begin(),                                        //
                  [groupDelay, offset](auto phase, auto frequency) { return std::fmod(offset + phase + groupDelay * frequency * 360.0 + 180.0, 360.) - 180.0; }); // [-180°, 180°]
            return normalisedPhase;
        };

        auto phaseChart        = gr::graphs::ImChart<130, 33, LogAxisTransform>({{0.1, kFilterParameter.fs}, {-.5, +.5}});
        phaseChart.axis_name_x = "[Hz]";
        phaseChart.axis_name_y = "IIR vs. FIR rel. non-linear phase response [°]";
        phaseChart.draw(frequencies, phaseResponse(*iirFilter1, 72.5), std::format("Butterworth(N={})", countFilterCoefficients(*iirFilter1)));
        phaseChart.draw(frequencies, phaseResponse(*iirFilter2, 55.8), std::format("Bessel({})", countFilterCoefficients(*iirFilter1)));
        phaseChart.draw(frequencies, phaseResponse(*firFilter1, 0., -0.1), std::format("Kaiser({}) -0.1°", countFilterCoefficients(*firFilter1)));
        phaseChart.draw(frequencies, phaseResponse(*firFilter2, 0., -0.05), std::format("Hamming({}) -0.05°", countFilterCoefficients(*firFilter2)));

        phaseChart.draw();
    };

#if __cpp_exceptions // the benchmark harness and libstdc++'s parallel algorithms report by throwing
    tag("benchmarks") / "filter benchmarks"_test = []<typename T>(T) {
        using namespace benchmark;
        using namespace gr::filter::iir;
        constexpr FilterParameters kFilterParameter{.order = 4UZ, .fLow = 4., .fHigh = 6., .attenuationDb = 50., .fs = 1000.};
        constexpr Design           filterDesign = BUTTERWORTH;

        constexpr std::size_t nSamples = 100'000;
        std::vector<T>        yValues(nSamples);
        const T               centreFrequency = std::sqrt(static_cast<T>(kFilterParameter.fLow * kFilterParameter.fHigh));
        for (std::size_t i = 0UZ; i < yValues.size(); ++i) {
            yValues[i] = std::sin(static_cast<T>(2) * std::numbers::pi_v<T> * centreFrequency / static_cast<T>(kFilterParameter.fs) * static_cast<T>(i));
        }

        auto processSignal = [](auto& filter, const std::vector<T>& signalValues) -> T {
            T           actualGain       = 0.0;
            std::size_t processedSamples = 0UZ;
            for (auto& signalValue : signalValues) {
                T filteredValue = filter.processOne(signalValue);
                processedSamples++;
                if (processedSamples > signalValues.size() / 2UZ) { // ignore initial transient
                    actualGain = std::max(actualGain, std::abs(filteredValue));
                }
            }
            return actualGain;
        };

        auto processSignalErrors = [](auto& filter, const std::vector<T>& signalValues) -> T {
            T           actualGain       = 0.0;
            std::size_t processedSamples = 0UZ;
            for (auto& signalValue : signalValues) {
                gr::UncertainValue<T> filteredValue = filter.processOne(signalValue);
                processedSamples++;
                if (processedSamples > signalValues.size() / 2UZ) { // ignore initial transient
                    actualGain = std::max(actualGain, std::abs(gr::value(filteredValue)));
                }
            }
            return actualGain;
        };

        {
            T                       actualGain = 0.0;
            gr::HistoryBuffer<T, 8> buffer;
            ::benchmark::benchmark<10>(std::format("HistoryBuffer<{}>", gr::meta::type_name<T>()), nSamples) = [&actualGain, &buffer, &yValues] {
                for (auto& yValue : yValues) {
                    buffer.push_front(yValue);
                    actualGain = std::max(actualGain, buffer[0]);
                }
            };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1)));
        }
        const auto digitalBandPass = iir::designFilter<T>(Type::BANDPASS, kFilterParameter, filterDesign);
        expect(digitalBandPass.has_value()) << fatal;
        {
            T    actualGain                                       = 0.0;
            auto filter                                           = Filter<T, 32UZ, Form::DF_I, std::execution::unseq>(*digitalBandPass);
            "IIR DF_I exec::unseq"_benchmark.repeat<10>(nSamples) = [&processSignal, &actualGain, &filter, &yValues] { actualGain = processSignal(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("IIR DF_I exec::unseq approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
        {
            T    actualGain                                     = 0.0;
            auto filter                                         = Filter<T, 32UZ, Form::DF_I, std::execution::par>(*digitalBandPass);
            "IIR DF_I exec::par"_benchmark.repeat<10>(nSamples) = [&processSignal, &actualGain, &filter, &yValues] { actualGain = processSignal(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("IIR DF_I exec::par approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
        {
            T    actualGain                                     = 0.0;
            auto filter                                         = Filter<T, 32UZ, Form::DF_I>(*digitalBandPass);
            "IIR DF_I exec::seq"_benchmark.repeat<10>(nSamples) = [&processSignal, &actualGain, &filter, &yValues] { actualGain = processSignal(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("IIR DF_I exec::sec approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
        {
            T    actualGain                                      = 0.0;
            auto filter                                          = Filter<T, 32UZ, Form::DF_II>(*digitalBandPass);
            "IIR DF_II exec::seq"_benchmark.repeat<10>(nSamples) = [&processSignal, &actualGain, &filter, &yValues] { actualGain = processSignal(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("DF_II exec::seq approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
        {
            T    actualGain                                                 = 0.0;
            auto filter                                                     = Filter<T, 32UZ, Form::DF_I_TRANSPOSED>(*digitalBandPass);
            "IIR DF_I_TRANSPOSED exec::seq "_benchmark.repeat<10>(nSamples) = [&processSignal, &actualGain, &filter, &yValues] { actualGain = processSignal(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("DF_I_TRANSPOSED exec::seq approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
#if not defined(__EMSCRIPTEN__)
        {
            T    actualGain                                                 = 0.0;
            auto filter                                                     = Filter<T, 32UZ, Form::DF_II_TRANSPOSED>(*digitalBandPass);
            "IIR DF_II_TRANSPOSED exec::seq"_benchmark.repeat<10>(nSamples) = [&processSignal, &actualGain, &filter, &yValues] { actualGain = processSignal(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("DF_II_TRANSPOSED exec::seq approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
#endif
        const auto digitalBandPassFir = fir::designFilter<T>(Type::BANDPASS, kFilterParameter);
        expect(digitalBandPassFir.has_value()) << fatal;
        {
            T    actualGain                              = 0.0;
            auto filter                                  = Filter<T>(*digitalBandPassFir);
            "FIR default"_benchmark.repeat<10>(nSamples) = [&processSignal, &actualGain, &filter, &yValues] { actualGain = processSignal(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("FIR approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
        ::benchmark::results::add_separator();
        {
            T    actualGain                                     = 0.0;
            auto filter                                         = Filter<gr::UncertainValue<T>>(*digitalBandPassFir);
            "FIR w/ uncertainty"_benchmark.repeat<10>(nSamples) = [&processSignalErrors, &actualGain, &filter, &yValues] { actualGain = processSignalErrors(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("FIR approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
        {
            T    actualGain                                     = 0.0;
            auto filter                                         = Filter<gr::UncertainValue<T>>(*digitalBandPass);
            "IIR w/ uncertainty"_benchmark.repeat<10>(nSamples) = [&processSignalErrors, &actualGain, &filter, &yValues] { actualGain = processSignalErrors(filter, yValues); };
            expect(approx(actualGain, static_cast<T>(1), static_cast<T>(0.1))) << std::format("IIR approx settling gain threshold for {}", gr::meta::type_name<T>());
        }
        ::benchmark::results::add_separator();
    } | std::tuple<double, float>{1.0, 1.0f};
#endif
};

const boost::ut::suite<"denominator normalisation"> _denominatorNormalisation = [] {
    using namespace boost::ut;
    using gr::filter::FilterCoefficients;

    "an unnormalised denominator filters as its normalised equivalent"_test = [] {
        // the same transfer function written twice: once with a[0] == 1, once scaled by 4. The recursion reads
        // a[1...] and never divides, so without normalisation the second filters with the wrong gain and the
        // wrong poles -- and says nothing about it.
        const FilterCoefficients<double> normalised{.b = {0.5, 0.25}, .a = {1.0, -0.5}};
        const FilterCoefficients<double> scaled{.b = {2.0, 1.0}, .a = {4.0, -2.0}};

        gr::filter::Filter<double> reference(normalised);
        gr::filter::Filter<double> asGiven(scaled);

        for (std::size_t n = 0UZ; n < 32UZ; ++n) {
            const double input = (n == 0UZ) ? 1.0 : 0.0; // impulse: shows a gain error on the first sample and a pole error after
            const double want  = reference.processOne(input);
            const double got   = asGiven.processOne(input);
            expect(lt(std::abs(got - want), 1e-12)) << std::format("sample {}: {} != {}", n, got, want);
        }
    };

    "normalise reports the denominator it cannot scale"_test = [] {
        FilterCoefficients<double> noLeadingTerm{.b = {1.0}, .a = {0.0, 1.0}};
        expect(!noLeadingTerm.normalise()) << "a[0] == 0 is not a filter and must be refused, not divided by";

        FilterCoefficients<double> empty{.b = {1.0}, .a = {}};
        expect(!empty.normalise()) << "no denominator at all cannot be normalised";

        FilterCoefficients<double> alreadyUnity{.b = {1.0, 2.0}, .a = {1.0, -0.5}};
        expect(alreadyUnity.normalise());
        expect(eq(alreadyUnity.b[1], 2.0)) << "a denominator already at unity is left exactly alone";
    };
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
