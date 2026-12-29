#ifndef GNURADIO_TEST_PLUGINLOADINGFIXTURE_HPP
#define GNURADIO_TEST_PLUGINLOADINGFIXTURE_HPP

#include <build_configure.hpp>

#include <gnuradio-4.0/ModuleSources.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <unistd.h>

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

struct TempDirectory {
    std::filesystem::path path;

    explicit TempDirectory(std::string_view name) : path(std::filesystem::temp_directory_path() / std::format("qa_plugins_{}_{}", ::getpid(), name)) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    TempDirectory(const TempDirectory&)            = delete;
    TempDirectory& operator=(const TempDirectory&) = delete;

    [[nodiscard]] std::string string() const { return path.string(); }

    [[nodiscard]] std::filesystem::path write(std::string_view name, std::string_view bytes) const {
        const std::filesystem::path file = path / name;
        std::ofstream(file, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return file;
    }
};

// the dlopen callbacks need an event loop, which a test thread polling for their results does not offer
inline void runOnEventLoop(std::function<void()> task) {
#ifdef __EMSCRIPTEN__
    emscripten_proxy_async(
        emscripten_proxy_get_system_queue(), emscripten_main_runtime_thread_id(),
        [](void* arg) {
            std::unique_ptr<std::function<void()>> owned(static_cast<std::function<void()>*>(arg));
            (*owned)();
        },
        new std::function<void()>(std::move(task)));
#else
    task();
#endif
}

struct SequentialLoad {
    gr::BlockRegistry                           registry;
    std::vector<std::expected<void, gr::Error>> completions;
    std::atomic<bool>                           finished{false};

    void loadSequentially(std::vector<std::string> paths) {
        runOnEventLoop([this, paths = std::move(paths)] {
            gr::module::attachFilesAsync(registry, paths, [this](std::expected<void, gr::Error> result) {
                completions.push_back(std::move(result));
                finished.store(true, std::memory_order_release);
            });
        });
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
