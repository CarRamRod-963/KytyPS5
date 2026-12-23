#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/queueSubmitter.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanRecording.h"

#include <algorithm>
#include <chrono>
#include <optional>

namespace Libs::Graphics {

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = m_master.CurrentTick();
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = m_master.CurrentTick();
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

// Commands noted per scheduler: a lost submission of a frame of a busy scene holds a few
// hundred, and the GPU runs at most a few frames behind.
static constexpr uint32_t CommandLogCapacity = 8192;

static uint32_t NextCommandLogId() {
	static std::atomic<uint32_t> next {1};
	return next.fetch_add(1, std::memory_order_relaxed) & 0xffu;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics,
                                   const char* name)
    : m_master(graphics), m_name(name), m_command_log(NextCommandLogId(), CommandLogCapacity),
      m_context(context), m_graphics(graphics), m_command_pool(graphics, m_master),
      m_timestamps(graphics, m_master), m_command(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }) {
	m_graphics.RegisterLostWorkReport(&CommandScheduler::ReportLostSubmission, this);
}

CommandScheduler::~CommandScheduler() {
	m_graphics.UnregisterLostWorkReport(this);
	Shutdown();
}

void CommandScheduler::ReportLostSubmission(const void*                             object,
                                            std::span<const CommandLog::Checkpoint> checkpoints) {
	const auto& scheduler = *static_cast<const CommandScheduler*>(object);
	// The semaphore value the GPU reached. When it cannot be read or is past the submitted ticks
	// (some drivers return UINT64_MAX after a lost device), the last value this process read.
	uint64_t       counter   = 0;
	const bool     read      = scheduler.m_graphics.device.getSemaphoreCounterValue(
	                               scheduler.m_master.Handle(), &counter) == vk::Result::eSuccess;
	const uint64_t known     = scheduler.m_master.KnownGpuTick();
	const uint64_t submitted = scheduler.m_master.CurrentTick() - 1u;
	std::optional<CommandLog::BindlessCounters> bindless_now;
	if (const auto word = scheduler.m_graphics.bindless_counters.load(std::memory_order_relaxed);
	    word != 0) {
		bindless_now = CommandLog::UnpackBindless(word);
	}
	Log::WriteToConsoleAndLog(
	    CommandLog::FormatCounterNote(scheduler.m_name, read, counter, known, submitted) +
	    CommandLog::Format(scheduler.m_command_log, scheduler.m_name,
	                       CommandLog::CompletedTick(read, counter, known, submitted), submitted,
	                       checkpoints, bindless_now));
}

void CommandScheduler::Shutdown() {
	if (g_deferred_callback_scheduler == nullptr) {
		QueueHeldTimestamps();
	}
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::OrderDispatches() {
	if (Active() && !m_command.IsInvalid()) {
		Current().OrderDispatches();
	}
}

void CommandScheduler::OrderDispatchesBeforeImageBarrier() {
	if (Active() && !m_command.IsInvalid()) {
		Current().OrderDispatchesBeforeImageBarrier();
	}
}

void CommandScheduler::Flush() {
	QueueHeldTimestamps();
	if (!m_command.IsInvalid() && !m_command.HasCommands()) {
		std::unique_lock lock(m_operation_mutex);
		if (m_last_queued_tick < CurrentTick()) {
			lock.unlock();
			// Nothing to execute and nobody waits for this tick: keep recording into the
			// buffer. Its barriers keep their meaning for the commands recorded next.
			Common::GpuTiming::Sync().AddSkippedFlush(Common::GpuTiming::CurrentSyncReason());
			return;
		}
	}
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	Submit(submit);
	BeginNext();
}

void CommandScheduler::Finish() {
	CheckActive();
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		WaitTick(tick);
		BeginNext();
	} else {
		WaitTick(tick);
	}
}

void CommandScheduler::WaitTick(uint64_t tick) {
	if (m_master.Wait(tick)) {
		m_timestamps.RecordWake(tick);
	}
}

void CommandScheduler::PopPendingOperations() {
	for (;;) {
		PendingOperation operation;
		{
			std::lock_guard lock(m_operation_mutex);
			if (m_pending_operations.empty() || !IsFree(m_pending_operations.front().tick)) {
				return;
			}
			operation = std::move(m_pending_operations.front());
			m_pending_operations.pop();
		}
		WaitPriorityOperations(operation.tick);
		RunOperation(std::move(operation.callback));
	}
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false);
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
                                              GuestWrites writes, PriorityKind kind) {
	QueueOperation(std::move(operation), true, false, writes, kind);
}

uint64_t
CommandScheduler::DeferPriorityOperationAfterRecorded(Common::UniqueFunction<void>&& operation,
                                                      GuestWrites writes, PriorityKind kind) {
	return QueueOperation(std::move(operation), true, true, writes, kind);
}

void CommandScheduler::DeferTimestamp(Common::UniqueFunction<void, TimestampPlace>&& operation,
                                      GuestWrites                                    writes) {
	CheckActive();
	EXIT_IF(m_command.IsInvalid() || m_command.HasCommands());
	m_held_timestamps.push_back({std::move(operation), writes});
}

void CommandScheduler::QueueHeldTimestamps() {
	if (m_held_timestamps.empty()) {
		return;
	}
	auto       held  = std::exchange(m_held_timestamps, {});
	const auto place = !m_command.IsInvalid() && m_command.HasCommands()
	                       ? TimestampPlace::BeforeWork
	                       : TimestampPlace::AfterWork;
	for (auto& [callback, writes]: held) {
		// With no commands recorded it completes with the last submission.
		QueueOperation([operation = std::move(callback), place] { operation(place); }, true, true,
		               writes, PriorityKind::Signal);
	}
}

uint64_t CommandScheduler::ActivePriorityTick() {
	std::lock_guard lock(m_operation_mutex);
	return m_priority_active_tick;
}

uint64_t CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority,
                                          bool after_recorded, GuestWrites writes,
                                          PriorityKind kind) {
	CheckActive();
	EXIT_IF(!operation);
	if (priority) {
		// The timestamps come before every signal recorded behind them.
		QueueHeldTimestamps();
	}
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		auto tick = CurrentTick();
		if (after_recorded && !m_command.IsInvalid() && !m_command.HasCommands()) {
			// Everything the operation depends on was submitted with an earlier tick. The
			// priority queue runs in order, so it cannot complete before an earlier entry.
			tick = std::max(tick - 1, m_last_priority_tick);
		}
		if (priority) {
			m_last_priority_tick = tick;
			// A signal of this tick may already be queued: a label that rode in the open command
			// buffer comes before the publication of the tick's downloads, which is queued at its
			// submission. Data goes ahead of the tick's signals, so the guest that sees one finds
			// what the work wrote. The signals keep their order, and so does the data.
			auto at = m_priority_operations.end();
			if (kind == PriorityKind::Data) {
				while (at != m_priority_operations.begin() && std::prev(at)->tick == tick &&
				       std::prev(at)->kind == PriorityKind::Signal) {
					--at;
				}
			}
			m_priority_operations.insert(at, {std::move(operation), tick, writes, kind});
		} else {
			m_pending_operations.push({std::move(operation), tick});
		}
		m_last_queued_tick = std::max(m_last_queued_tick, tick);
		lock.unlock();
		if (priority) {
			m_operation_available.notify_one();
		}
		return tick;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
	return 0;
}

bool CommandScheduler::HasPendingPriorityWrites(uint64_t address, uint64_t size) {
	QueueHeldTimestamps();
	std::lock_guard lock(m_operation_mutex);
	if (m_priority_active_tick != 0 && m_priority_active_writes.Overlaps(address, size)) {
		return true;
	}
	return std::ranges::any_of(m_priority_operations, [address, size](const auto& operation) {
		return operation.writes.Overlaps(address, size);
	});
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	const Common::GpuTiming::SyncScope reason(Common::GpuTiming::SyncReason::Completion);
	while (!stop.stop_requested()) {
		uint64_t tick = 0;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			tick = m_priority_operations.front().tick;
		}
		// The operation stays queued while its submission runs: data of that submission queued
		// meanwhile goes ahead of a signal (QueueOperation). Once the tick completed nothing more
		// is queued for it, and the front is an operation of this tick or an earlier one.
		WaitTick(tick);
		PendingOperation operation;
		{
			std::lock_guard lock(m_operation_mutex);
			if (stop.stop_requested()) {
				return;
			}
			EXIT_IF(m_priority_operations.empty() || m_priority_operations.front().tick > tick);
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop_front();
			m_priority_active_tick   = operation.tick;
			m_priority_active_writes = operation.writes;
		}
		RunOperation(std::move(operation.callback));
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick   = 0;
			m_priority_active_writes = GuestWrites::None();
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(lock, [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	});
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	m_command.m_buffer = m_command_pool.Commit();
	m_command.Begin();
	m_timestamps.Begin(m_command.m_buffer, CurrentTick());
	m_dynamic_state.Invalidate();
	return m_command;
}

void CommandScheduler::WaitBeforeNextSubmit(vk::Semaphore semaphore, uint64_t value) {
	EXIT_IF(semaphore == nullptr ||
	        (m_next_wait_semaphore != nullptr && m_next_wait_semaphore != semaphore));
	m_next_wait_semaphore = semaphore;
	m_next_wait_value     = std::max(m_next_wait_value, value);
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	EXIT_IF(m_command.IsInvalid());
	QueueHeldTimestamps();
	if (m_next_wait_semaphore != nullptr) {
		submit.AddWait(m_next_wait_semaphore, m_next_wait_value);
		m_next_wait_semaphore = nullptr;
		m_next_wait_value     = 0;
	}

	m_context.GetBufferCache().RecordAsyncDownloads();
	m_command.EndRendering();
	m_command.OrderDispatches();
	if (m_command.HasCommands()) {
		// Host-readable buffers are read in place once the submission completed
		// (BufferCache::ReadBackInPlace): make its writes visible to the host.
		vk::MemoryBarrier to_host {};
		to_host.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
		to_host.dstAccessMask = vk::AccessFlagBits::eHostRead;
		m_command.BarrierHandle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                                          vk::PipelineStageFlagBits::eHost, {}, 1, &to_host,
		                                          0, nullptr, 0, nullptr);
	}
	m_timestamps.End(m_command.m_buffer, CurrentTick());
	m_command.End();
	const auto buffer   = m_command.m_buffer;
	const auto commands = m_command.CommandCount();
	auto&      graphics = m_graphics;
	EXIT_IF(graphics.queue == nullptr);

	vk::Result result    = vk::Result::eSuccess;
	uint64_t   tick      = 0;
	int64_t    submit_ns = 0;
	if (graphics.submitter != nullptr) {
		submit_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		                std::chrono::steady_clock::now().time_since_epoch())
		                .count();
		if (VulkanRecording::Recording()) {
			// The buffer's commands, and its end, are still on their way to the driver: the
			// recording thread hands it to the submission thread behind them. The tick and the
			// buffer's place among the submissions are taken now.
			struct Handover {
				QueueSubmitter*   submitter;
				vk::Semaphore     semaphore;
				uint64_t          tick;
				vk::CommandBuffer buffer;
			};
			tick = graphics.submitter->Reserve(submit, m_master);
			const Handover handover {graphics.submitter, m_master.Handle(), tick, buffer};
			const auto     push_reserved = [](const void* data) {
				const auto& queued = *static_cast<const Handover*>(data);
				queued.submitter->PushReserved(queued.semaphore, queued.tick, queued.buffer);
			};
			if (!VulkanRecording::EnqueueOrdered(push_reserved, &handover, sizeof(handover))) {
				push_reserved(&handover);
			}
		} else {
			// (Calls a producer queued before it stopped recording come first.)
			VulkanRecording::Drain();
			tick = graphics.submitter->Push(buffer, submit, m_master);
		}
	} else {
		Common::LockGuard lock(graphics.queue_mutex);
		tick = m_master.NextTick();
		submit.AddSignal(m_master.Handle(), tick);

		vk::TimelineSemaphoreSubmitInfo timeline_info {};
		timeline_info.waitSemaphoreValueCount   = submit.num_wait_semaphores;
		timeline_info.pWaitSemaphoreValues      = submit.wait_ticks.data();
		timeline_info.signalSemaphoreValueCount = submit.num_signal_semaphores;
		timeline_info.pSignalSemaphoreValues    = submit.signal_ticks.data();

		vk::SubmitInfo submit_info {};
		submit_info.pNext                = &timeline_info;
		submit_info.waitSemaphoreCount   = submit.num_wait_semaphores;
		submit_info.pWaitSemaphores      = submit.wait_semaphores.data();
		submit_info.pWaitDstStageMask    = submit.wait_stages.data();
		submit_info.commandBufferCount   = 1;
		submit_info.pCommandBuffers      = &buffer;
		submit_info.signalSemaphoreCount = submit.num_signal_semaphores;
		submit_info.pSignalSemaphores    = submit.signal_semaphores.data();

		submit_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		                std::chrono::steady_clock::now().time_since_epoch())
		                .count();
		result    = graphics.queue.submit(1, &submit_info, nullptr);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);
	const auto reason = Common::GpuTiming::CurrentSyncReason();
	Common::GpuTiming::Sync().AddSubmit(reason);

	if (result != vk::Result::eSuccess) {
		graphics.ReportLostDevice(result);
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), tick);
	}

	m_command.m_buffer = nullptr;
	m_timestamps.Submitted(tick, submit_ns, reason, commands);
	return tick;
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

} // namespace Libs::Graphics
