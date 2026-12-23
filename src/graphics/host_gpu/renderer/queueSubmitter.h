#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_QUEUESUBMITTER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_QUEUESUBMITTER_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class MasterSemaphore;

// Passes recorded command buffers to vkQueueSubmit on a thread of its own, so that the threads
// that record them do not wait for the driver. Buffers reach the queue in the order they were
// pushed, from every thread that pushes, so the queue sees the same submission order as with
// direct submission. Anything else that uses the queue (presentation, waiting for the queue to
// idle, external submissions) must Drain first: until then, earlier pushed buffers may not be
// on the queue yet.
//
// A tick pushed but not yet submitted is a valid target of a host wait on its timeline
// semaphore (timeline semaphores allow waits before the signal is submitted).
class QueueSubmitter {
public:
	explicit QueueSubmitter(GraphicContext& graphics);
	~QueueSubmitter();
	KYTY_CLASS_NO_COPY(QueueSubmitter);

	// Allocates the next tick of `master`, adds its signal to `submit` and queues the buffer.
	// Ticks of one semaphore reach the queue in increasing order.
	uint64_t Push(vk::CommandBuffer buffer, SubmitInfo submit, MasterSemaphore& master);
	// Push in two steps, for a buffer whose commands another thread still records (the Vulkan
	// recording thread): Reserve allocates the tick, adds its signal to `submit` and takes the
	// buffer's place in the queue order (it counts as pushed from here on, and buffers pushed
	// later wait behind it); PushReserved names the buffer once it is complete, and passes it and
	// the complete buffers behind it to the queue itself: waking the submission thread for each
	// buffer left the GPU idle meanwhile. It never waits for the queue: when another thread uses
	// it, the submission thread passes them on.
	[[nodiscard]] uint64_t Reserve(SubmitInfo submit, MasterSemaphore& master);
	void PushReserved(vk::Semaphore semaphore, uint64_t tick, vk::CommandBuffer buffer);
	// Returns once every buffer pushed before the call has been passed to vkQueueSubmit.
	void Drain();
	// Buffers pushed and buffers passed to vkQueueSubmit since the start.
	[[nodiscard]] uint64_t Pushed() const noexcept {
		return m_pushed.load(std::memory_order_acquire);
	}
	[[nodiscard]] uint64_t Submitted() const noexcept {
		return m_submitted.load(std::memory_order_acquire);
	}

private:
	struct Batch {
		vk::CommandBuffer buffer = nullptr;
		SubmitInfo        submit;
		uint64_t          tick = 0;
		// Reserved and not yet pushed: the semaphore of its tick.
		vk::Semaphore reserved = nullptr;
	};

	void Run(const std::stop_token& stop);
	// Submits the complete buffers at the front of the queue, if any. The caller holds
	// m_submit_mutex and the queue lock.
	void SubmitReady(std::vector<Batch>& batches);
	void SubmitBatches(const std::vector<Batch>& batches);

	GraphicContext&             m_graphics;
	std::mutex                  m_mutex;
	// Held from taking buffers off the queue until they are submitted, so that the threads that
	// submit keep the queue's order. Taken before the queue lock, and that before m_mutex.
	std::mutex                  m_submit_mutex;
	std::condition_variable_any m_available;
	std::vector<Batch>          m_queued;
	std::atomic<uint64_t>       m_pushed {0};
	std::atomic<uint64_t>       m_submitted {0};
	std::jthread                m_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_QUEUESUBMITTER_H_
