#include "graphics/host_gpu/renderer/queueSubmitter.h"

#include "common/assert.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/vulkanRecording.h"

#include <algorithm>
#include <cinttypes>
#include <iterator>

namespace Libs::Graphics {

void GraphicContext::DrainSubmissions() const {
	if (submitter != nullptr) {
		submitter->Drain();
	}
}

QueueSubmitter::QueueSubmitter(GraphicContext& graphics)
    : m_graphics(graphics), m_thread([this](std::stop_token stop) { Run(stop); }) {}

QueueSubmitter::~QueueSubmitter() {
	Drain();
	m_thread.request_stop();
	if (m_thread.joinable()) {
		m_thread.join();
	}
}

uint64_t QueueSubmitter::Push(vk::CommandBuffer buffer, SubmitInfo submit,
                              MasterSemaphore& master) {
	EXIT_IF(buffer == nullptr);
	// A buffer the calling thread recorded through the Vulkan recording thread is complete only
	// once its queued calls were made.
	VulkanRecording::Drain();
	uint64_t tick = 0;
	{
		std::lock_guard lock(m_mutex);
		tick = master.NextTick();
		submit.AddSignal(master.Handle(), tick);
		m_queued.push_back({buffer, submit, tick});
		m_pushed.fetch_add(1, std::memory_order_release);
	}
	m_available.notify_one();
	return tick;
}

uint64_t QueueSubmitter::Reserve(SubmitInfo submit, MasterSemaphore& master) {
	std::lock_guard lock(m_mutex);
	const auto      tick = master.NextTick();
	submit.AddSignal(master.Handle(), tick);
	m_queued.push_back({nullptr, submit, tick, master.Handle()});
	m_pushed.fetch_add(1, std::memory_order_release);
	return tick;
}

void QueueSubmitter::PushReserved(vk::Semaphore semaphore, uint64_t tick,
                                  vk::CommandBuffer buffer) {
	EXIT_IF(buffer == nullptr || semaphore == nullptr);
	{
		std::lock_guard lock(m_mutex);
		const auto      batch = std::find_if(m_queued.begin(), m_queued.end(), [&](const auto& b) {
			return b.reserved == semaphore && b.tick == tick;
		});
		EXIT_IF(batch == m_queued.end());
		batch->buffer   = buffer;
		batch->reserved = nullptr;
	}
	// Whoever holds one of the two locks may be waiting for this thread (a sparse bind drains the
	// recorded calls under the queue lock): the submission thread takes the work then.
	static thread_local std::vector<Batch> batches;
	std::unique_lock                       submit_lock(m_submit_mutex, std::try_to_lock);
	if (!submit_lock.owns_lock() || !m_graphics.queue_mutex.TryLock()) {
		m_available.notify_one();
		return;
	}
	SubmitReady(batches);
	m_graphics.queue_mutex.Unlock();
}

void QueueSubmitter::Drain() {
	EXIT_IF(std::this_thread::get_id() == m_thread.get_id());
	const auto target = m_pushed.load(std::memory_order_acquire);
	auto       done   = m_submitted.load(std::memory_order_acquire);
	while (done < target) {
		m_submitted.wait(done, std::memory_order_acquire);
		done = m_submitted.load(std::memory_order_acquire);
	}
}

void QueueSubmitter::Run(const std::stop_token& stop) {
	std::vector<Batch> batches;
	for (;;) {
		{
			std::unique_lock lock(m_mutex);
			// A reserved buffer holds back the buffers behind it.
			if (!m_available.wait(lock, stop, [this] {
				    return !m_queued.empty() && m_queued.front().reserved == nullptr;
			    })) {
				return;
			}
		}
		// A thread that completed a reserved buffer may have taken the work meanwhile.
		std::lock_guard   submit_lock(m_submit_mutex);
		Common::LockGuard queue_lock(m_graphics.queue_mutex);
		SubmitReady(batches);
	}
}

void QueueSubmitter::SubmitReady(std::vector<Batch>& batches) {
	{
		std::lock_guard lock(m_mutex);
		if (m_queued.empty() || m_queued.front().reserved != nullptr) {
			return;
		}
		const auto ready = std::find_if(m_queued.begin(), m_queued.end(),
		                                [](const auto& b) { return b.reserved != nullptr; });
		if (ready == m_queued.end()) {
			batches.swap(m_queued);
		} else {
			batches.assign(std::make_move_iterator(m_queued.begin()),
			               std::make_move_iterator(ready));
			m_queued.erase(m_queued.begin(), ready);
		}
	}
	SubmitBatches(batches);
	m_submitted.fetch_add(batches.size(), std::memory_order_release);
	m_submitted.notify_all();
	batches.clear();
}

void QueueSubmitter::SubmitBatches(const std::vector<Batch>& batches) {
	std::vector<vk::TimelineSemaphoreSubmitInfo> timelines(batches.size());
	std::vector<vk::SubmitInfo>                  infos(batches.size());
	for (size_t index = 0; index < batches.size(); index++) {
		const auto& batch                  = batches[index];
		auto&       timeline               = timelines[index];
		timeline.waitSemaphoreValueCount   = batch.submit.num_wait_semaphores;
		timeline.pWaitSemaphoreValues      = batch.submit.wait_ticks.data();
		timeline.signalSemaphoreValueCount = batch.submit.num_signal_semaphores;
		timeline.pSignalSemaphoreValues    = batch.submit.signal_ticks.data();

		auto& info                = infos[index];
		info.pNext                = &timeline;
		info.waitSemaphoreCount   = batch.submit.num_wait_semaphores;
		info.pWaitSemaphores      = batch.submit.wait_semaphores.data();
		info.pWaitDstStageMask    = batch.submit.wait_stages.data();
		info.commandBufferCount   = 1;
		info.pCommandBuffers      = &batch.buffer;
		info.signalSemaphoreCount = batch.submit.num_signal_semaphores;
		info.pSignalSemaphores    = batch.submit.signal_semaphores.data();
	}

	const auto result =
	    m_graphics.queue.submit(static_cast<uint32_t>(infos.size()), infos.data(), nullptr);
	if (result != vk::Result::eSuccess) {
		m_graphics.ReportLostDevice(result);
		EXIT("vkQueueSubmit failed: %s, ticks=%" PRIu64 "..%" PRIu64 "\n",
		     vk::to_string(result).c_str(), batches.front().tick, batches.back().tick);
	}
}

} // namespace Libs::Graphics
