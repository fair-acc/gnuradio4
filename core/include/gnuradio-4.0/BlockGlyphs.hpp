#ifndef GNURADIO_BLOCKGLYPHS_HPP
#define GNURADIO_BLOCKGLYPHS_HPP

#include <gnuradio-4.0/meta/utils.hpp>

/**
 * font-free glyphs for `gr::BlockIcon`: one round-capped 2.4-unit stroke in `currentColor`, drawn in the 48 × 48 frame of the outlines;
 * the viewBox is the stroke's bounding box, so an application centres a glyph unscaled in the symbol box of the block's outline
 */
namespace gr::glyph {

template<gr::meta::fixed_string viewBox, gr::meta::fixed_string path>
inline constexpr auto strokedPath = gr::meta::fixed_string(R"(<svg xmlns="http://www.w3.org/2000/svg" viewBox=")") + viewBox + R"("><path d=")" + path + R"(" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>)";

inline constexpr auto kAbsolute         = strokedPath<"12.8 13.8 22.4 20.4", "M14 15v18M34 15v18M19 21l10 12M29 21L19 33">;                                          // |x| absolute value (ISO 80000-2)
inline constexpr auto kAnd              = strokedPath<"15.5 12.8 17.7 22.4", "M32 34L18 21c-2-2-2-7 3-7s6 5 2 8l-5 5c-2 2-1 7 4 7 4 0 7-4 10-9">;                    // & logic AND (IEC 60617)
inline constexpr auto kAngle            = strokedPath<"13.8 15.8 20.4 17.4", "M33 32H15L30 17M23 32a8 8 0 0 0-2.3-5.7">;                                             // ∠ angle, argument (ISO 80000-2)
inline constexpr auto kAntenna          = strokedPath<"15.8 14.8 16.4 17.4", "M24 31V21M17 16l7 5 7-5">;                                                             // antenna (IEC 60617)
inline constexpr auto kClock            = strokedPath<"12.8 16.8 22.4 14.4", "M14 30h5V18h6v12h5V18h4">;                                                             // square wave, clock (IEC 60617 pulse symbols)
inline constexpr auto kConjugate        = strokedPath<"16.8 13.8 14.4 21.4", "M19 15h10M18 22h12L18 34h12">;                                                         // z̄ complex conjugate (ISO 80000-2)
inline constexpr auto kConjugateProduct = strokedPath<"17.8 15.8 12.4 17.4", "M19 22l10 10M29 22L19 32M19 17h10">;                                                   // × with an overbar: product with the complex conjugate (ISO 80000-2)
inline constexpr auto kConstellation    = strokedPath<"16.8 16.8 14.4 14.4", "M18 18h0M30 18h0M18 30h0M30 30h0">;                                                    // four constellation points (DSP convention, QPSK)
inline constexpr auto kConvolution      = strokedPath<"15.0 13.8 18.0 20.4", "M24 15v18M16.2 19.5l15.6 9M16.2 28.5l15.6 -9">;                                        // ∗ convolution (ISO 80000-2)
inline constexpr auto kCorrelation      = strokedPath<"13.3 13.7 21.4 20.5", "M24 14.9L18.1 33 33.5 21.8H14.5L29.9 33Z">;                                            // ⋆ cross-correlation (ISO 80000-2)
inline constexpr auto kCrossbar         = strokedPath<"15.8 16.8 18.4 14.4", "M17 18h4l8 12h4M17 30h4l8-12h4">;                                                      // crossing routes (IEC 60617 selector)
inline constexpr auto kDelta            = strokedPath<"12.8 13.8 22.4 20.4", "M24 15L34 33H14Z">;                                                                    // Δ difference (ISO 80000-2)
inline constexpr auto kDivide           = strokedPath<"15.8 16.8 16.4 14.4", "M17 24h14M24 18h0M24 30h0">;                                                           // ÷ division (ISO 80000-2)
inline constexpr auto kDownsample       = strokedPath<"11.3 13.8 25.4 20.4", "M16.5 15v17m-4 -4l4 4 4 -4M25.5 33V15l5 9 5 -9v18">;                                   // ↓M decimation (DSP convention)
inline constexpr auto kFir              = strokedPath<"7.8 13.3 32.4 21.4", "M9 33.5h30M12 33.5v-6M18 33.5v-13M24 33.5v-19M30 33.5v-13M36 33.5v-6">;                 // impulse-response taps (DSP convention, FIR)
inline constexpr auto kFourier          = strokedPath<"15.8 13.8 16.4 20.4", "M17 33V19a4 4 0 0 1 4 -4h10M17 25h9">;                                                 // ℱ Fourier transform (ISO 80000-2)
inline constexpr auto kFrequency        = strokedPath<"17.3 14.1 13.4 19.7", "M29.5 16.1c-3 -2 -6 0 -6 3.5v13M18.5 23.6h10">;                                        // f frequency (ISO 80000-3)
inline constexpr auto kFunction         = strokedPath<"13.8 12.5 16.4 22.7", "M29 14c-5-1-9 1-9 6v14M15 24h11">;                                                     // ƒ function (ISO 80000-2)
inline constexpr auto kHilbert          = strokedPath<"15.8 14.8 16.4 18.4", "M17 16v16M31 16v16M17 24h14">;                                                         // H Hilbert transform (ISO 80000-2)
inline constexpr auto kHistogram        = strokedPath<"10.8 14.8 26.4 20.4", "M12 34V26h6V16h6v10h6V21h6v13">;                                                       // histogram bars (DSP convention)
inline constexpr auto kHysteresis       = strokedPath<"11.8 14.8 24.4 18.4", "M13 32h13V20M35 16H22v12">;                                                            // hysteresis loop of a Schmitt trigger (IEC 60617)
inline constexpr auto kIir              = strokedPath<"7.8 13.8 32.4 20.4", "M9 33h30M13 15c2 10 8 15 24 15">;                                                       // decaying impulse response (DSP convention, IIR)
inline constexpr auto kIntegral         = strokedPath<"17.3 13.7 13.4 20.5", "M29.5 15.5c-3 -1.5 -5.5 0 -5.5 3.5v10c0 3.5 -2.5 5 -5.5 3.5">;                         // ∫ integral (ISO 80000-2)
inline constexpr auto kInverseFourier   = strokedPath<"11.3 13.3 25.4 21.4", "M12.5 33.5V19.5a4 4 0 0 1 4 -4h8M12.5 25.5h7M27.5 18.5h4M33.5 16.5l2 -2v8">;           // ℱ⁻¹ inverse Fourier transform (ISO 80000-2)
inline constexpr auto kLimiter          = strokedPath<"9.8 14.8 28.4 18.4", "M11 32h8L29 16h8">;                                                                     // amplitude limiter (IEC 60617)
inline constexpr auto kMatrix           = strokedPath<"10.8 12.8 26.4 22.4", "M17 14h-5v20h5M31 14h5v20h-5M21 20h0M27 20h0M21 28h0M27 28h0">;                        // [ ] matrix brackets (ISO 80000-2)
inline constexpr auto kMaximum          = strokedPath<"15.8 13.8 16.4 20.4", "M24 33V19M18 25l6-6 6 6M17 15h14">;                                                    // arrow up to a ceiling: maximum (DSP convention)
inline constexpr auto kMean             = strokedPath<"15.3 13.8 17.4 20.4", "M16.5 15v18M16.5 24c0 8 12 8 12 0M28.5 15v13c0 3 1 4 3 4">;                            // μ mean (ISO 80000-2)
inline constexpr auto kMerge            = strokedPath<"15.8 16.8 18.4 14.4", "M17 18h4l7 6h5M17 30h4l7-6">;                                                          // inputs joining into one output (IEC 60617 multiplexer)
inline constexpr auto kMicrophone       = strokedPath<"16.8 14.8 14.4 17.4", "M24 16a3 3 0 0 1 3 3v3a3 3 0 0 1-6 0v-3a3 3 0 0 1 3-3ZM18 22a6 6 0 0 0 12 0M24 28v3">; // microphone (IEC 60617)
inline constexpr auto kMinimum          = strokedPath<"15.8 13.8 16.4 20.4", "M24 15v14M18 23l6 6 6-6M17 33h14">;                                                    // arrow down to a floor: minimum (DSP convention)
inline constexpr auto kMinus            = strokedPath<"16.8 22.8 14.4 2.4", "M18 24h12">;                                                                            // − subtraction (ISO 80000-2)
inline constexpr auto kNoise            = strokedPath<"12.8 16.8 22.4 14.4", "M14 25l4-5 4 10 4-12 4 10 4-7">;                                                       // random signal, noise generator (IEC 60617)
inline constexpr auto kNot              = strokedPath<"14.8 18.8 18.4 12.4", "M16 20h16v10">;                                                                        // ¬ logic negation (ISO 80000-2)
inline constexpr auto kOr               = strokedPath<"11.8 14.8 22.4 20.4", "M13 16l9 5-9 5M13 31h9M29 20l4-3v17">;                                                 // ≥1 logic OR (IEC 60617)
inline constexpr auto kPeriod           = strokedPath<"14.8 14.3 18.4 19.4", "M16 15.5h16M24 15.5v17">;                                                              // T period (ISO 80000-3)
inline constexpr auto kPhase            = strokedPath<"16.3 12.8 15.4 22.4", "M24 14v20M24 19a6.5 5.5 0 1 0 0 11 6.5 5.5 0 1 0 0 -11">;                              // φ phase angle (ISO 80000-3)
inline constexpr auto kPlus             = strokedPath<"16.8 16.8 14.4 14.4", "M18 24h12M24 18v12">;                                                                  // + addition (ISO 80000-2)
inline constexpr auto kPower            = strokedPath<"11.8 17.3 25.4 17.9", "M13 22l9 12M22 22l-9 12M29 28V20M29 22a3.5 3.5 0 0 1 7 0v6">;                          // xⁿ power (ISO 80000-2)
inline constexpr auto kProduct          = strokedPath<"15.8 15.8 16.4 16.4", "M17 31V17h14v14">;                                                                     // Π product (ISO 80000-2)
inline constexpr auto kPulse            = strokedPath<"8.8 14.8 30.4 18.4", "M10 32h8V16h12v16h8">;                                                                  // rectangular pulse (IEC 60617 pulse symbols)
inline constexpr auto kRaisedCosine     = strokedPath<"8.8 13.8 30.4 15.1", "M10 26c3 0 4 3 7 1s3-12 7-12 4 10 7 12 4-1 7-1">;                                       // raised-cosine pulse (DSP convention)
inline constexpr auto kResample         = strokedPath<"11.8 13.8 24.4 20.4", "M17 33V15m-4 4l4 -4 4 4M31 15v18m-4 -4l4 4 4 -4">;                                     // ↑↓ rate change (DSP convention)
inline constexpr auto kRisingEdge       = strokedPath<"10.8 14.8 26.4 18.4", "M12 32h12V16h12">;                                                                     // rising edge (IEC 60617 pulse symbols)
inline constexpr auto kSine             = strokedPath<"12.8 16.0 22.4 16.0", "M14 24c3-9 7-9 10 0s7 9 10 0">;                                                        // ~ sinusoid, oscillator (IEC 60617)
inline constexpr auto kSinglePulse      = strokedPath<"14.8 16.8 16.4 14.4", "M16 30h4V18h6v12h4">;                                                                  // single pulse, one per second (IEC 60617 pulse symbols)
inline constexpr auto kSpeaker          = strokedPath<"14.8 14.8 17.8 18.4", "M16 21h4l6-5v16l-6-5h-4ZM30 21a4 4 0 0 1 0 6">;                                        // loudspeaker (IEC 60617)
inline constexpr auto kSplit            = strokedPath<"15.8 16.8 18.4 14.4", "M17 24h5l7-6h4M22 24l7 6h4">;                                                          // one input splitting into outputs (IEC 60617 demultiplexer)
inline constexpr auto kSquare           = strokedPath<"11.8 14.3 23.4 20.9", "M13 22l9 12M22 22l-9 12M27 19a3.5 3.5 0 0 1 7 0c0 3-7 4-7 8h7">;                       // x² square (ISO 80000-2)
inline constexpr auto kSquareRoot       = strokedPath<"11.3 13.8 25.4 20.4", "M12.5 26l3 -2 4 9 8 -18h8">;                                                           // √ root of the mean square (ISO 80000-2)
inline constexpr auto kStdDev           = strokedPath<"13.3 14.8 21.4 18.4", "M22.5 16a8 8 0 1 0 0 16 8 8 0 1 0 0 -16h11">;                                          // σ standard deviation (ISO 80000-2)
inline constexpr auto kSum              = strokedPath<"15.8 15.8 16.4 16.4", "M31 17H17l7 7 -7 7h14">;                                                               // Σ (ISO 80000-2)
inline constexpr auto kSwitch           = strokedPath<"15.8 17.8 19.4 12.4", "M17 19h4M17 29h4l8-5h5">;                                                              // single-pole switch (IEC 60617)
inline constexpr auto kTimeDelay        = strokedPath<"15.8 14.8 16.4 18.4", "M17 16h14M24 16v12a4 4 0 0 0 4 4">;                                                    // τ time delay (ISO 80000-3)
inline constexpr auto kTimes            = strokedPath<"17.8 17.8 12.4 12.4", "M19 19l10 10M29 19L19 29">;                                                            // × multiplication (ISO 80000-2)
inline constexpr auto kUpsample         = strokedPath<"10.8 14.8 24.4 20.4", "M16 34V16M12 21l4-5 4 5M26 16v18h8">;                                                  // ↑L interpolation (DSP convention)
inline constexpr auto kVariable         = strokedPath<"11.8 16.8 17.4 15.4", "M13 31l15-13M28 18h-5M28 18v5">;                                                       // arrow through a symbol: variable gain (IEC 60617)
inline constexpr auto kVariance         = strokedPath<"11.3 14.3 25.4 19.4", "M18.5 20.5a6 6 0 1 0 0 12 6 6 0 1 0 0 -12h7M29.5 15.5h6v4l-6 5h6">;                    // σ² variance (ISO 80000-2)
inline constexpr auto kXor              = strokedPath<"11.8 15.8 22.4 19.4", "M13 21h9M13 29h9M29 20l4-3v17">;                                                       // =1 logic exclusive OR (IEC 60617)

} // namespace gr::glyph

#endif // GNURADIO_BLOCKGLYPHS_HPP
