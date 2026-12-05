#include <boost/ut.hpp>

#include <format>

#include <gnuradio-4.0/thread/thread_affinity.hpp>

const boost::ut::suite ThreadAffinityTests = [] {
    using namespace boost::ut;

    "thread_helper"_test = [] {
#if not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(SCHED_FIFO) == gr::thread_pool::thread::Policy::FIFO);
        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(SCHED_RR) == gr::thread_pool::thread::Policy::ROUND_ROBIN);
        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(SCHED_OTHER) == gr::thread_pool::thread::Policy::OTHER);
#endif
        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(-1) == gr::thread_pool::thread::Policy::UNKNOWN);
        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(-2) == gr::thread_pool::thread::Policy::UNKNOWN);
    };

#if not defined(__EMSCRIPTEN__) && not defined(__APPLE__)
    "basic thread affinity"_test = [] {
        using namespace gr::thread_pool;
        std::atomic<bool> run         = true;
        const auto        dummyAction = [&run]() {
            while (run) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        };
        std::thread testThread(dummyAction);

        constexpr std::array threadMap = {true, false, false, false};
        expect(thread::setThreadAffinity(threadMap, testThread).has_value());
        auto affinity = thread::getThreadAffinity(testThread);
        expect(fatal(affinity.has_value()));
        bool equal = true;
        for (size_t i = 0; i < std::min(threadMap.size(), affinity->size()); i++) {
            if (threadMap[i] != (*affinity)[i]) {
                equal = false;
            }
        }
        expect(equal) << std::format("set {{{}}} affinity map does not match get {{{}}} map", gr::join(threadMap, ", "), gr::join(*affinity, ", "));

        // tests w/o thread argument
        constexpr std::array threadMapOn = {true, true};
        expect(thread::setThreadAffinity(threadMapOn).has_value());
        affinity = thread::getThreadAffinity();
        expect(fatal(affinity.has_value()));
        for (size_t i = 0; i < std::min(threadMapOn.size(), affinity->size()); i++) {
            if (threadMapOn[i] != (*affinity)[i]) {
                equal = false;
            }
        }
        expect(equal) << std::format("set {{{}}} affinity map does not match get {{{}}} map", gr::join(threadMap, ", "), gr::join(*affinity, ", "));

        std::thread bogusThread;
        expect(!thread::getThreadAffinity(bogusThread).has_value());
        expect(!thread::setThreadAffinity(threadMapOn, bogusThread).has_value());

        run = false;
        testThread.join();
    };

    "basic process affinity"_test = [] {
        using namespace gr::thread_pool;
        constexpr std::array threadMap = {true, false, false, false};
        expect(thread::setProcessAffinity(threadMap).has_value());
        auto affinity = thread::getProcessAffinity();
        expect(fatal(affinity.has_value()));
        bool equal = true;
        for (size_t i = 0; i < std::min(threadMap.size(), affinity->size()); i++) {
            if (threadMap[i] != (*affinity)[i]) {
                equal = false;
            }
        }
        expect(equal) << std::format("set {{{}}} affinity map does not match get {{{}}} map", gr::join(threadMap, ", "), gr::join(*affinity, ", "));
        constexpr std::array threadMapOn = {true, true, true, true};
        expect(thread::setProcessAffinity(threadMapOn).has_value());
        expect(!thread::getProcessAffinity(-1).has_value());
        expect(!thread::setProcessAffinity(threadMapOn, -1).has_value());
    };

    "ThreadName"_test = [] {
        using namespace gr::thread_pool;
        expect(!thread::getThreadName().empty()) << "Thread name shouldn't be empty";
        thread::setThreadName("testCoreName");
        expect(thread::getThreadName() == "testCoreName"_b);

        std::atomic<bool> run         = true;
        const auto        dummyAction = [&run]() {
            while (run) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        };
        std::thread testThread(dummyAction);
        expect(!thread::getThreadName(testThread).empty()) << "Thread Name shouldn't be empty";
        thread::setThreadName("testThreadName", testThread);
        thread::setThreadName("testThreadName", testThread);
        expect(thread::getThreadName(testThread) == "testThreadName"_b);

        constexpr std::string_view kLongName = "audio-src:microphone-array-left";
        thread::setThreadName(kLongName, testThread);
        expect(eq(thread::getThreadName(testThread), std::string(kLongName.substr(0UZ, 15UZ))));

        std::thread uninitialisedTestThread;
        expect(eq(thread::getThreadName(uninitialisedTestThread), std::string("uninitialised thread")));
        thread::setThreadName("name", uninitialisedTestThread);
        run = false;
        testThread.join();
    };

    "ProcessName"_test = [] {
        using namespace gr::thread_pool;
        expect(!thread::getProcessName().empty()) << "Process name shouldn't be empty";
        expect(that % thread::getProcessName() == thread::getProcessName(thread::detail::getPid()));

        expect(thread::setProcessName("TestProcessName").has_value());
        expect(thread::getProcessName() == "TestProcessName"_b);
    };

    "ProcessSchedulingParameter"_test = [] {
        using namespace gr::thread_pool::thread;
        auto param = getProcessSchedulingParameter();
        expect(fatal(param.has_value()));
        expect(that % param->policy == OTHER);
        expect(that % param->priority == 0);

        expect(setProcessSchedulingParameter(OTHER, 0).has_value());
        expect(!setProcessSchedulingParameter(OTHER, 0, -1).has_value());
        expect(!setProcessSchedulingParameter(OTHER, 4).has_value());
        expect(!setProcessSchedulingParameter(ROUND_ROBIN, 5).has_value()); // missing rights -- because most users do not have CAP_SYS_NICE rights by default -- hard to unit-test
        param = getProcessSchedulingParameter();
        expect(fatal(param.has_value()));
        expect(that % param->policy == OTHER);
        expect(that % param->priority == 0);

        expect(!getProcessSchedulingParameter(-1).has_value());
        expect(!setProcessSchedulingParameter(ROUND_ROBIN, 5, -1).has_value());

        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(SCHED_FIFO) == gr::thread_pool::thread::FIFO);
        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(SCHED_RR) == gr::thread_pool::thread::ROUND_ROBIN);
        expect(that % gr::thread_pool::thread::detail::getEnumPolicy(SCHED_OTHER) == gr::thread_pool::thread::OTHER);
    };

    "ThreadSchedulingParameter"_test = [] {
        std::atomic<bool> run         = true;
        const auto        dummyAction = [&run]() {
            while (run) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        };
        std::thread testThread(dummyAction);
        std::thread bogusThread;

        using namespace gr::thread_pool::thread;
        auto param = getThreadSchedulingParameter(testThread);
        expect(fatal(param.has_value()));
        expect(that % param->policy == OTHER);
        expect(that % param->priority == 0);

        expect(setThreadSchedulingParameter(OTHER, 0, testThread).has_value());
        expect(setThreadSchedulingParameter(OTHER, 0).has_value());
        expect(!setThreadSchedulingParameter(OTHER, 0, bogusThread).has_value());
        expect(!setThreadSchedulingParameter(OTHER, 4, testThread).has_value());
        expect(!setThreadSchedulingParameter(OTHER, 4).has_value());
        expect(!setThreadSchedulingParameter(ROUND_ROBIN, 5, testThread).has_value()); // missing rights -- because most users do not have CAP_SYS_NICE rights by default -- hard to unit-test
        expect(!setThreadSchedulingParameter(ROUND_ROBIN, 5).has_value());             // missing rights -- because most users do not have CAP_SYS_NICE rights by default -- hard to unit-test
        param = getThreadSchedulingParameter(testThread);
        expect(fatal(param.has_value()));
        expect(that % param->policy == OTHER);

        expect(!getThreadSchedulingParameter(bogusThread).has_value());
        expect(!setThreadSchedulingParameter(ROUND_ROBIN, 5, bogusThread).has_value());

        run = false;
        testThread.join();
    };
#endif
};

int main() { return boost::ut::cfg<>.run({.report_errors = true}) ? 1 : 0; }
