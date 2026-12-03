#ifndef GNURADIO_TEST_ABORTS_WITH_HPP
#define GNURADIO_TEST_ABORTS_WITH_HPP

#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <tuple>

#include <boost/ut.hpp>

#include <gnuradio-4.0/Logger.hpp>

namespace gr::test {

#if not defined(__EMSCRIPTEN__) && not defined(_WIN32)
/// true when `fn`, run in a forked child, ends in `gr::log::fatal` with `fragment` in its message;
/// a crash, another fatal record, an abort without one, or returning are all false
template<typename TFunction>
[[nodiscard]] bool abortsWith(std::string_view fragment, TFunction&& fn) {
    struct ExitOnExpectedFatal : gr::log::Backend {
        std::string_view expected;
        bool             publish(const gr::log::LogRecord& record) noexcept override {
            if (record.level != gr::log::Level::fatal) {
                return true;
            }
            std::_Exit(std::string_view{record.text, record.textLength}.contains(expected) ? 0 : 1);
        }
    };
    return !boost::ut::aborts([&] {
        std::ignore = std::freopen("/dev/null", "w", stderr);
        ExitOnExpectedFatal backend;
        backend.expected = fragment;
        std::ignore      = gr::log::setBackend(&backend);
        fn();
        std::_Exit(2);
    });
}
#endif

} // namespace gr::test

#endif // GNURADIO_TEST_ABORTS_WITH_HPP
