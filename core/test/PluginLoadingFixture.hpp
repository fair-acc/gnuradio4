#ifndef GNURADIO_TEST_PLUGINLOADINGFIXTURE_HPP
#define GNURADIO_TEST_PLUGINLOADINGFIXTURE_HPP

#include <build_configure.hpp>

#include <gnuradio-4.0/PluginLoader.hpp>

#include <atomic>
#include <chrono>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/proxying.h>
#include <emscripten/threading.h>
#endif

namespace gr::testing {

#ifdef __EMSCRIPTEN__
inline std::string pluginPath(std::string_view name) { return std::format("plugins/lib{}.wasm", name); } // node fetches a side module relative to the script directory
#else
inline std::string pluginPath(std::string_view name) { return std::format("{}/plugins/lib{}.so", TESTS_BINARY_PATH, name); }
#endif

struct SequentialLoad {
    gr::BlockRegistry                           registry;
    gr::SchedulerRegistry                       schedulerRegistry;
    gr::PluginLoader                            loader{registry, schedulerRegistry, {}};
    std::vector<std::expected<void, gr::Error>> completions;
    std::atomic<bool>                           finished{false};

    // the dlopen callbacks need an event loop, which the thread polling here does not offer
    void loadSequentially(std::vector<std::string> paths) {
        auto load = [this, paths = std::move(paths)] {
            loader.loadPluginsAsync(
                paths,
                [this](std::expected<void, gr::Error> result) {
                    completions.push_back(std::move(result));
                    finished.store(true, std::memory_order_release);
                },
                true);
        };
#ifdef __EMSCRIPTEN__
        auto* task = new std::function<void()>(std::move(load));
        emscripten_proxy_async(
            emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(),
            [](void* arg) {
                std::unique_ptr<std::function<void()>> owned(static_cast<std::function<void()>*>(arg));
                (*owned)();
            },
            task);
#else
        load();
#endif
    }

    [[nodiscard]] bool waitForCompletion() const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!finished.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return finished.load(std::memory_order_acquire);
    }
};

} // namespace gr::testing

#endif // GNURADIO_TEST_PLUGINLOADINGFIXTURE_HPP
