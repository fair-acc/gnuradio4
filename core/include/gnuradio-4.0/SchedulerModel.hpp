#ifndef GNURADIO_SCHEDULER_MODEL_HPP
#define GNURADIO_SCHEDULER_MODEL_HPP

#include <gnuradio-4.0/BlockModel.hpp>
#include <gnuradio-4.0/Graph.hpp>

#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

namespace gr {

class SchedulerModel {
public:
    SchedulerModel() = default;

public:
    SchedulerModel(const SchedulerModel&)             = delete;
    SchedulerModel& operator=(const SchedulerModel&)  = delete;
    SchedulerModel(SchedulerModel&& other)            = delete;
    SchedulerModel& operator=(SchedulerModel&& other) = delete;

    virtual ~SchedulerModel() = default;

    virtual void        setGraph(gr::Graph&&) noexcept = 0;
    virtual BlockModel* asBlockModel() noexcept        = 0;

    static std::shared_ptr<BlockModel> asBlockModelPtr(std::shared_ptr<SchedulerModel> ptr) {
        if (!ptr) {
            return {};
        }

        return std::shared_ptr<BlockModel>(ptr, ptr->asBlockModel());
    }

    virtual void start() noexcept = 0;
    virtual void stop() noexcept  = 0;

    /// Blocks workers from working in the current graph, and then recurses by calling the same
    /// on child schedulers. After this is called, it is guaranteed that this scheduler and all
    /// its descendants are not reading/writing to their graphs.
    virtual void requestWorkQuiescenceAll() noexcept = 0;
    virtual void releaseWorkQuiescenceAll() noexcept = 0;

    /// Wait for a scheduler to have initialized its graph and start()ed all of its subschedulers.
    /// Internally invoked by requestWorkQuiescenceAll.
    virtual void blockUntilWorking() noexcept = 0;

    /// May only be called within work quiescence
    virtual void removeBlocks(std::span<const std::shared_ptr<BlockModel>> blocksToRemove) noexcept = 0;

    [[nodiscard]] virtual bool                          isProcessing() const noexcept { return false; }
    virtual bool                                        waitDone([[maybe_unused]] std::chrono::milliseconds timeout = std::chrono::milliseconds::max(), [[maybe_unused]] std::chrono::milliseconds pollPeriod = std::chrono::milliseconds(1)) noexcept { return true; }
    [[nodiscard]] virtual std::shared_ptr<gr::Sequence> progressHandle() const noexcept { return {}; }
};

template<BlockLike TScheduler>
class SchedulerWrapper : public GraphWrapper<TScheduler, gr::Graph>, public SchedulerModel {
    static_assert(std::is_same_v<TScheduler, std::remove_reference_t<TScheduler>>);

public:
    explicit SchedulerWrapper(const gr::property_map& props = {}) //
        : GraphWrapper<TScheduler, gr::Graph>(props) {}

    SchedulerWrapper(const SchedulerWrapper& other)            = delete;
    SchedulerWrapper(SchedulerWrapper&& other)                 = delete;
    SchedulerWrapper& operator=(const SchedulerWrapper& other) = delete;
    SchedulerWrapper& operator=(SchedulerWrapper&& other)      = delete;

    ~SchedulerWrapper() override { stop(); }

    void setGraph(gr::Graph&& graph) noexcept final { std::ignore = this->blockRef().exchange(std::move(graph)); }

    void removeBlocks(std::span<const std::shared_ptr<BlockModel>> blocksToRemove) noexcept final { this->blockRef().removeBlocks(blocksToRemove); };

    BlockModel* asBlockModel() noexcept final { return static_cast<BlockModel*>(this); }

    SchedulerModel* asSchedulerModel() noexcept override { return this; }

    void start() noexcept override {
        auto& sched = this->blockRef();

        if (sched.state() == gr::lifecycle::State::IDLE) {
            if (std::expected<void, gr::Error> initialised = sched.changeStateTo(gr::lifecycle::State::INITIALISED); !initialised) {
                sched.emitErrorMessage("start()", initialised.error());
            }
        }

        if (sched.state() == gr::lifecycle::State::ERROR) {
            _ranToEnd.store(true, std::memory_order_release);
        }
        if (sched.state() != gr::lifecycle::State::INITIALISED) {
            return;
        }

        if (std::string_view(sched.poolName.value) == gr::thread_pool::kDefaultCpuPoolId) {
            std::ignore = sched.settings().set({{"poolName", std::string(gr::thread_pool::kDefaultIoPoolId)}});
            std::ignore = sched.settings().applyStagedParameters();
        }

        if (_schedulerThread.joinable()) { // a run that ended in ERROR is never stopped, so nothing joined its thread
            _schedulerThread.join();
        }
        _ranToEnd.store(false, std::memory_order_release);
        sched.announceStart();
        _schedulerThread = std::thread([&sched, this] {
            // this will invoke scheduler's start(), which blocks
            if (std::expected<void, gr::Error> started = sched.changeStateTo(gr::lifecycle::State::RUNNING); !started) {
                sched.emitErrorMessage("start()", started.error());
                std::ignore = sched.changeStateTo(gr::lifecycle::State::ERROR);
            }
            std::ignore = sched.waitDone();
            _ranToEnd.store(true, std::memory_order_release);
            sched.notifyProgress(); // the parent's worker that saw this run still going may have parked since
        });
    }

    /// the nested graph runs on its own thread; its parent sees how that run ended: DONE, ERROR, or OK while it runs
    [[nodiscard]] work::Result work(std::size_t requestedWork) noexcept override {
        if (!_ranToEnd.load(std::memory_order_acquire)) { // the run's error message reaches the parent before its ERROR
            return {requestedWork, 0UZ, work::Status::OK};
        }
        return {requestedWork, 0UZ, this->blockRef().state() == gr::lifecycle::State::ERROR ? work::Status::ERROR : work::Status::DONE};
    }

    /// messages wait while the scheduler starts on its own thread: a parent's worker serving them would edit the graph that start() reads
    void processScheduledMessages() noexcept override {
        if (!_schedulerThread.joinable() || !this->blockRef().isStartPending()) {
            GraphWrapper<TScheduler, gr::Graph>::processScheduledMessages();
        }
    }

    void requestWorkQuiescenceAll() noexcept override { this->blockRef().requestQuiescenceForParentEdit(); }
    void releaseWorkQuiescenceAll() noexcept override { this->blockRef().releaseQuiescenceForParentEdit(); }

    [[nodiscard]] bool                          isProcessing() const noexcept override { return this->blockRef().isProcessing(); }
    bool                                        waitDone(std::chrono::milliseconds timeout = std::chrono::milliseconds::max(), std::chrono::milliseconds pollPeriod = std::chrono::milliseconds(1)) noexcept override { return this->blockRef().waitDone(timeout, pollPeriod); }
    [[nodiscard]] std::shared_ptr<gr::Sequence> progressHandle() const noexcept override { return this->blockRef().progressHandle(); }

    void blockUntilWorking() noexcept override {
        if (!_schedulerThread.joinable()) {
            return;
        }
        this->blockRef().blockUntilWorking();
    }

    void stop() noexcept override {
        if (this->blockRef().changeStateTo(gr::lifecycle::State::REQUESTED_STOP)) {
            // transitions to stopped/error do not fail
            std::ignore = this->blockRef().changeStateTo(gr::lifecycle::State::STOPPED);
        } else {
            std::ignore = this->blockRef().changeStateTo(gr::lifecycle::State::ERROR);
        }

        if (_schedulerThread.joinable()) {
            _schedulerThread.join();
        }
    }

    std::thread       _schedulerThread;
    std::atomic<bool> _ranToEnd{false};
};

} // namespace gr

namespace gr::scheduler::detail {

[[nodiscard]] inline SchedulerModel* asSchedulerModel(BlockModel& block) noexcept { return block.asSchedulerModel(); }

[[nodiscard]] inline const SchedulerModel* asSchedulerModel(const BlockModel& block) noexcept { return const_cast<BlockModel&>(block).asSchedulerModel(); }

} // namespace gr::scheduler::detail

#endif // GNURADIO_BLOCK_SCHEDULER_HPP
