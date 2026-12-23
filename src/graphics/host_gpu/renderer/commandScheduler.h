#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/gpuTimestamps.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace Libs::Graphics {

// The guest memory a priority operation writes: an unmap of other memory need not wait for it.
// The default is any memory.
struct GuestWrites {
	uint64_t address = 0;
	uint64_t size    = UINT64_MAX;

	[[nodiscard]] static constexpr GuestWrites None() noexcept { return {0, 0}; }
	[[nodiscard]] constexpr bool Overlaps(uint64_t other, uint64_t other_size) const noexcept {
		if (size == 0 || other_size == 0) return false;
		if (size == UINT64_MAX) return true;
		return address < other + other_size && other < address + size;
	}
};

// Where an end-of-pipe timestamp stands between the submissions (CommandScheduler::DeferTimestamp):
// behind the commands of a submission, or before the first command of the one it waits for.
enum class TimestampPlace : uint8_t { AfterWork, BeforeWork };

// What a priority operation hands the guest (CommandScheduler::DeferPriorityOperation).
enum class PriorityKind : uint8_t { Data, Signal };

class CommandScheduler {
public:
	// `name` (a string literal) names the scheduler in lost-device reports.
	CommandScheduler(RenderContext& context, GraphicContext& graphics, const char* name = "main");
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders);
	void           EndRendering() { m_command.EndRendering(); }
	// Orders pending guest dispatches before a barrier recorded through a saved handle.
	void OrderDispatches();
	// The same before an image layout transition
	// (CommandBuffer::OrderDispatchesBeforeImageBarrier).
	void OrderDispatchesBeforeImageBarrier();
	// Submits the current command buffer and begins the next one. A buffer that holds no
	// commands (barriers at most) and no operation waits for is kept open instead.
	void           Flush();
	void           Flush(SubmitInfo& submit);
	void           Finish();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {});
	// Deferred callbacks can observe an externally owned drain, but cannot initiate shutdown:
	// the priority runner cannot join itself.
	void                      Shutdown();
	void                      Wait(uint64_t tick);
	void                      PopPendingOperations();
	void                      DrainPriorityOperations();
	void                      WaitPriorityOperations(uint64_t tick);
	// Guest-memory completions use the priority queue; normal callbacks maintain GPU resources.
	// `writes` is the guest memory a priority operation writes. A signal (a label, an interrupt,
	// a flip, a suspend point) tells the guest that work is done: it runs after every data
	// operation (a download publication, a write-back) of its submission, even one queued later.
	void DeferOperation(Common::UniqueFunction<void>&& operation);
	void DeferPriorityOperation(Common::UniqueFunction<void>&& operation, GuestWrites writes = {},
	                            PriorityKind kind = PriorityKind::Data);
	// For an operation that depends only on GPU work recorded before this call, such as an
	// end-of-pipe label: while the current command buffer holds no commands it completes with
	// the previous submission, so it needs no submission of its own. Returns the tick the
	// operation waits for (0 when it ran at once during shutdown).
	uint64_t DeferPriorityOperationAfterRecorded(Common::UniqueFunction<void>&& operation,
	                                             GuestWrites                    writes = {},
	                                             PriorityKind kind = PriorityKind::Data);
	// A signal that stores an end-of-pipe timestamp with nothing recorded since the last
	// submission (behind recorded commands it is the end of theirs, like any label). The GPU
	// reaches it when it starts on the commands recorded next: the operation is held back until
	// there are some, and then waits for their submission. Anything it must come before (a label,
	// an interrupt, a flip, the end of a queue slice) queues it as it stands, behind the last
	// submission.
	void DeferTimestamp(Common::UniqueFunction<void, TimestampPlace>&& operation,
	                    GuestWrites                                    writes = {});
	// The tick the running priority operation waited for; 0 outside one.
	[[nodiscard]] uint64_t ActivePriorityTick();
	// Whether a queued or running priority operation writes guest memory in the range.
	[[nodiscard]] bool        HasPendingPriorityWrites(uint64_t address, uint64_t size);
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	[[nodiscard]] bool Active() const noexcept { return m_command.m_registers != nullptr; }
	void                           CheckActive() const;
	CommandBuffer&                 Current();
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] bool             IsFree(uint64_t tick);
	// The next submission waits until the timeline `semaphore` reaches `value`, which a queue
	// operation submitted before it signals (SparseBuffer binds memory that way).
	void WaitBeforeNextSubmit(vk::Semaphore semaphore, uint64_t value);
	// The value WaitBeforeNextSubmit asked the next submission to wait for, or 0.
	[[nodiscard]] uint64_t NextSubmitWaitValue() const noexcept { return m_next_wait_value; }
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
	[[nodiscard]] GpuTimestamps&   GetTimestamps() noexcept { return m_timestamps; }
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }
	// The draws and dispatches noted into this scheduler's submissions (CommandBuffer::Note).
	[[nodiscard]] CommandLog::Ring& GetCommandLog() noexcept { return m_command_log; }

private:
	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		vk::CommandBuffer Commit();

	private:
		static constexpr size_t GrowStep = 4;

		size_t Grow();

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		vk::CommandPool                m_pool = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
		GuestWrites                  writes;
		PriorityKind                 kind = PriorityKind::Data;
	};

	void BeginNext();
	void PriorityOperationsThread(std::stop_token stop);
	uint64_t QueueOperation(Common::UniqueFunction<void>&& operation, bool priority,
	                        bool after_recorded = false, GuestWrites writes = {},
	                        PriorityKind kind = PriorityKind::Data);
	void RunOperation(Common::UniqueFunction<void>&& operation);
	// Queues the timestamps held back so far.
	void QueueHeldTimestamps();
	void WaitTick(uint64_t tick);
	// GraphicContext::LostWorkReport: the noted commands of the first unfinished submission.
	static void ReportLostSubmission(const void*                             scheduler,
	                                 std::span<const CommandLog::Checkpoint> checkpoints);

	MasterSemaphore              m_master;
	const char*                  m_name;
	CommandLog::Ring             m_command_log;
	vk::Semaphore                m_next_wait_semaphore = nullptr;
	uint64_t                     m_next_wait_value     = 0;
	RenderContext&               m_context;
	GraphicContext&              m_graphics;
	CommandPool                  m_command_pool;
	GpuTimestamps                m_timestamps;
	CommandBuffer                m_command;
	DynamicState                 m_dynamic_state;
	struct HeldTimestamp {
		Common::UniqueFunction<void, TimestampPlace> callback;
		GuestWrites                                  writes;
	};
	// The recording thread's: timestamps no command was recorded behind yet.
	std::vector<HeldTimestamp>   m_held_timestamps;
	std::queue<PendingOperation> m_pending_operations;
	std::deque<PendingOperation> m_priority_operations;
	std::mutex                   m_operation_mutex;
	std::condition_variable      m_operation_available;
	std::jthread                 m_priority_thread;
	uint64_t                     m_priority_active_tick = 0; // 0 while none runs
	GuestWrites                  m_priority_active_writes = GuestWrites::None();
	uint64_t                     m_last_priority_tick   = 0; // Priority ticks never decrease.
	uint64_t                     m_last_queued_tick     = 0; // Highest tick an operation waits for.
	OperationState               m_operation_state      = OperationState::Open;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
