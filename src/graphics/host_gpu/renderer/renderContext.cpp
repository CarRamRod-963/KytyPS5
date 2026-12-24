#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/gpuTiming.h"
#include "common/guestStoreRing.h"
#include "common/logging/log.h"
#include "common/shaderProgress.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/vulkanRecording.h"
#include "graphics/presentation/videoOut.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <thread>

namespace Libs::Graphics {

RenderContext::RenderContext(GraphicContext& graphics)
    : m_graphics(graphics), m_render_executor(*this), m_command_scheduler(*this, graphics),
      m_upload_scatter(graphics, m_command_scheduler),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()), m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache),
      m_resolve_cache(*this), m_texture_cache(graphics, m_command_scheduler, m_page_manager,
	                                          m_buffer_cache, m_resolve_cache),
      m_image_heap(*this, m_page_manager), m_pipeline_cache(graphics, &m_image_heap, &m_command_scheduler),
      m_bindless_table(graphics, m_command_scheduler),
      m_selection_feedback(graphics, m_command_scheduler),
      m_occlusion_queries(graphics, m_command_scheduler) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_command_scheduler.GetTimestamps().SetPrimary(true);
	if (graphics.ray_query_enabled) {
		m_ray_tracing = std::make_unique<RayTracing>(*this);
	}
	// After the bindless table: precompiled layouts reference its set layout. While the session
	// boots, about half the host threads (at low priority) build what earlier sessions or the list
	// recorded, which the game is about to need; then as many as the background pipeline builds
	// use: driver compilers are multithreaded themselves, and the guest needs the CPU.
	const auto host           = std::thread::hardware_concurrency();
	const auto boot_threads   = std::clamp(host / 2u, 2u, 8u);
	const auto steady_threads = std::clamp(host / 8u, 1u, 2u);
	Common::ShaderProgress::Get().ShowBackground(Config::ShaderProgressEnabled());
	m_pipeline_cache.ShowBuildProgress(Common::ShaderProgress::Get());
	if (Config::StalePipelineRebuildEnabled() && !Config::PrecompileOnlyEnabled()) {
		m_pipeline_cache.EnableStaleRebuild(boot_threads, steady_threads);
	}
	if (Config::PrecompilePipelinesEnabled() && !Config::PrecompileOnlyEnabled()) {
		m_pipeline_cache.StartPrecompile(boot_threads, steady_threads);
	}
	// After an emulator or driver update the recorded pipelines are built the same way.
	if (!Config::PrecompileOnlyEnabled()) {
		m_pipeline_cache.StartBootPrecompile(boot_threads, steady_threads);
		// The list shipped next to the emulator, when no run above imported it.
		m_pipeline_cache.StartSharedPipelineList(boot_threads, steady_threads);
	}
	if (!Config::PrecompileOnlyEnabled()) {
		m_pipeline_cache.StartProgramPreparation(std::min(Config::PrepareThreads(), 8u));
	}
}

RenderContext::~RenderContext() {
	ShutdownGpu();
	m_command_scheduler.Shutdown();
	// Before the bindless table destroys the set layout that background builds reference.
	m_pipeline_cache.StopBackgroundCompiles();
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	// The GPU thread records into the schedulers this thread began; it owns the recording from
	// here on.
	m_recording_pause = std::make_unique<VulkanRecording::PauseScope>();
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
	m_notified_gpu.store(m_gpu.get());
}

void RenderContext::ShutdownGpu() {
	if (m_gpu != nullptr) {
		m_gpu->Shutdown();
		// The completion thread may still store labels; wait until none uses the GPU object.
		m_notified_gpu.store(nullptr);
		while (m_gpu_notifiers.load() != 0) {
			std::this_thread::yield();
		}
		m_gpu.reset();
		m_recording_pause.reset();
	}
	if (m_video_out != nullptr) {
		if (m_command_scheduler.Active()) {
			m_command_scheduler.Finish();
		}
		m_command_scheduler.DrainPriorityOperations();
		m_video_out = nullptr;
	}
}

void RenderContext::NotifyGpuMemoryWritten() {
	m_gpu_notifiers.fetch_add(1);
	if (auto* gpu = m_notified_gpu.load(); gpu != nullptr) {
		gpu->NotifyMemoryWritten();
	}
	m_gpu_notifiers.fetch_sub(1);
}

GuestGpu& RenderContext::GetGpu() const {
	EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

void RenderContext::DescribeForFaultReport(uint64_t begin, uint64_t end,
                                           Common::FaultReportLines* lines) {
	m_buffer_cache.DescribeForFaultReport(begin, end, lines);
	m_texture_cache.DescribeForFaultReport(begin, end, lines);
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	// The host reports the faulting byte, not the instruction's access width. Both caches
	// resolve its page; guessing a width can cross the end of a valid guest mapping.
	constexpr uint64_t fault_size = 1;
	if (!IsMapped(fault_vaddr, fault_size)) {
		return false;
	}
	// The access retries once the image write-backs over its page land.
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
		return true;
	}
	if (access == PageFaultAccess::Write) {
		// A store of the emulated command processor (on the GPU thread) is part of the current
		// work; anything else stores for the guest CPU.
		const bool guest_store = !GuestGpu::IsGpuThread();
		m_buffer_cache.InvalidateMemory(fault_vaddr, fault_size, guest_store);
		m_texture_cache.InvalidateMemory(fault_vaddr, fault_size, guest_store);
		m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
	} else {
		// A guest read of GPU-written memory tends to continue through the following pages, so
		// one readback fetches the GPU-modified extent from the faulting page instead of a GPU
		// round trip per page.
		constexpr uint64_t fault_window = uint64_t {1} << 20u;
		m_buffer_cache.ReadMemoryAround(fault_vaddr, fault_window);
	}
	return true;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (tick == 0) {
		return false;
	}
	// The GPU thread can fault inside a draw, so it submits without running deferred operations.
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		GetGpu().SendCommandSync([this, tick] { m_command_scheduler.Wait(tick); });
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

void RenderContext::DeliverLabel(void* dst, uint64_t value, uint32_t size,
                                 Common::UniqueFunction<void>&& notify, uint64_t label_id) {
	EXIT_IF(dst == nullptr || (size != sizeof(uint32_t) && size != sizeof(uint64_t)));
	// The completion thread runs the publications of a submission's downloads before its
	// labels, so whatever the label announces is already in guest memory. The store epoch is read
	// before the store: a wait of a submission of that epoch or earlier saw the store come later.
	const auto epoch = m_buffer_cache.CurrentBdaStoreEpoch();
	const Common::GuestStoreScope store_path(Common::GuestStorePath::Label);
	if (m_gpu_thread_labels.load(std::memory_order_acquire) == 0 &&
	    m_page_manager.TryWriteUnwatched(reinterpret_cast<uint64_t>(dst), &value, size)) {
		m_pending_labels.NoteStoredValue(reinterpret_cast<uint64_t>(dst), size, value, epoch);
		Common::GpuTiming::Sync().AddLabel(true);
		if (label_id != 0) {
			m_pending_labels.Stored(label_id);
		}
		NotifyGpuMemoryWritten();
		if (notify) {
			notify();
		}
		return;
	}
	Common::GpuTiming::Sync().AddLabel(false);
	m_gpu_thread_labels.fetch_add(1, std::memory_order_relaxed);
	// Whether the label's range is guest memory mapped now: the GPU thread stores it later.
	const bool was_mapped = IsMapped(reinterpret_cast<uint64_t>(dst), size);
	GetGpu().SendCommand([this, dst, value, size, label_id, was_mapped,
	                      notify = std::move(notify)]() mutable {
		const auto vaddr = reinterpret_cast<uint64_t>(dst);
		const auto epoch = m_buffer_cache.CurrentBdaStoreEpoch();
		const Common::GuestStoreScope store_path(Common::GuestStorePath::GpuThreadLabel);
		// A settled access may have stored the label, and later ones, already.
		const auto store = [&] { return label_id == 0 || m_pending_labels.ShouldStore(label_id); };
		// As upstream's RELEASE_MEM (2463e3aaf): a label beside GPU-written bytes goes to the
		// backing store, so those bytes stay with the GPU instead of being read back for a CPU
		// write to their page. GPU-written ranges are tracked by byte here, so "beside" means
		// on a page with GPU-written bytes, none of them under the label.
		const auto page   = vaddr & ~(TRACKER_PAGE_SIZE - 1u);
		const bool beside = GuestRange {vaddr, size}.Valid() &&
		                    (m_buffer_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) ||
		                     m_buffer_cache.HasGpuDirtyBytes(page, TRACKER_PAGE_SIZE)) &&
		                    !m_buffer_cache.HasGpuDirtyBytes(vaddr, size) &&
		                    (!store() || LibKernel::Memory::TryWriteBacking(vaddr, &value, size));
		if (!beside) {
			// What a write fault would do, without relying on one: GPU-written bytes under the
			// label are read back first (a later download would overwrite the label), then the
			// caches drop or read back what they hold of the label's pages and stop watching them.
			if (GuestRange {vaddr, size}.Valid() && m_buffer_cache.HasGpuDirtyBytes(vaddr, size)) {
				m_buffer_cache.ReadMemory(vaddr, size, true);
			}
			// A range the guest unmapped before the label landed takes no store: the store would
			// fault, or land in whatever the address space holds there now.
			const bool unmapped = !InvalidateMemory(vaddr, size) && was_mapped;
			if (unmapped) {
				m_labels_skipped_unmapped.fetch_add(1, std::memory_order_relaxed);
			}
			if (!unmapped && store()) {
				if (size == sizeof(uint32_t)) {
					const auto word = static_cast<uint32_t>(value);
					std::memcpy(dst, &word, sizeof(word));
				} else {
					std::memcpy(dst, &value, sizeof(value));
				}
				Common::RecordGuestStore(vaddr, size, &value);
			}
		}
		if (store()) {
			m_pending_labels.NoteStoredValue(vaddr, size, value, epoch);
		}
		if (label_id != 0) {
			m_pending_labels.Stored(label_id);
		}
		NotifyGpuMemoryWritten();
		if (notify) {
			notify();
		}
		m_gpu_thread_labels.fetch_sub(1, std::memory_order_release);
	});
}

void RenderContext::DeliverZPassCounters(std::span<const ZPassCounter> counters) {
	bool handed = false;
	for (const auto& counter: counters) {
		// The words WriteZPassCounters stores: a begin dump one block of counters and cleared
		// ends, an end dump every other word from 8 bytes in.
		std::array<uint64_t, OCCLUSION_QUERY_DBS * 2u> block {};
		WriteZPassCounters(block.data(), counter.samples, true);
		std::array<uint64_t, OCCLUSION_QUERY_DBS> words {};
		for (uint32_t db = 0; db < OCCLUSION_QUERY_DBS; db++) {
			words[db] = block[db * 2u];
		}
		const bool begin = (counter.address & 8u) == 0;
		if (m_gpu_thread_labels.load(std::memory_order_acquire) == 0 &&
		    (begin ? m_page_manager.TryWriteUnwatched(counter.address, block.data(), sizeof(block))
		           : m_page_manager.TryWriteUnwatchedWords(counter.address, words.data(),
		                                                   OCCLUSION_QUERY_DBS,
		                                                   2u * sizeof(uint64_t)))) {
			continue;
		}
		// From here on these counters, and the labels after them, are written in order on the
		// GPU thread.
		m_gpu_thread_labels.fetch_add(1, std::memory_order_relaxed);
		std::lock_guard lock(m_zpass_mutex);
		m_zpass_pending.push_back(counter);
		handed = true;
	}
	if (handed) {
		m_gpu_notifiers.fetch_add(1);
		if (auto* gpu = m_notified_gpu.load(); gpu != nullptr) {
			gpu->SendCommand([this] { WritePendingZPassCounters(); });
		} else {
			// No GPU thread (it has shut down): nobody reads the counters any more.
			std::lock_guard lock(m_zpass_mutex);
			m_gpu_thread_labels.fetch_sub(static_cast<uint32_t>(m_zpass_pending.size()),
			                              std::memory_order_release);
			m_zpass_pending.clear();
		}
		m_gpu_notifiers.fetch_sub(1);
	}
	NotifyGpuMemoryWritten();
}

void RenderContext::WritePendingZPassCounters() {
	std::vector<ZPassCounter> pending;
	{
		std::lock_guard lock(m_zpass_mutex);
		pending.swap(m_zpass_pending);
	}
	const Common::GuestStoreScope store_path(Common::GuestStorePath::OcclusionCounters);
	for (const auto& [address, samples]: pending) {
		// Unlike a label's, the guest memory may have been unmapped since the dump was queued
		// (the unmap waited for the completion thread, which handed the counters here): then
		// nothing is written. Otherwise, as for a label, GPU-written bytes under the counters are
		// read back first and the caches give up the pages before the store.
		const auto size = OCCLUSION_QUERY_DUMP_SIZE - (address & 8u);
		if (IsMapped(address, size)) {
			if (m_buffer_cache.HasGpuDirtyBytes(address, size)) {
				m_buffer_cache.ReadMemory(address, size, true);
			}
			if (InvalidateMemory(address, size)) {
				WriteZPassCounters(reinterpret_cast<volatile uint64_t*>(address), samples,
				                   (address & 8u) == 0);
			}
		}
		m_gpu_thread_labels.fetch_sub(1, std::memory_order_release);
	}
}

void RenderContext::SettleElidedLabels(uint64_t vaddr, uint64_t size) {
	static thread_local bool settling = false;
	if (settling || !GuestGpu::IsGpuThread()) {
		return;
	}
	const auto tick = m_pending_labels.ElidedTick(vaddr, size);
	if (tick == 0) {
		return;
	}
	settling = true;
	{
		const Common::GpuTiming::SyncScope sync_reason(Common::GpuTiming::SyncReason::Label);
		m_command_scheduler.Wait(tick);
		// The completion thread stores the labels of that submission now ...
		m_command_scheduler.WaitPriorityOperations(tick);
	}
	// ... unless it handed them to this thread, behind the current command. Those are stored
	// here, through the backing like the completion thread's own stores, and skipped there.
	m_pending_labels.StoreCompleted(vaddr, size, tick, [](const PendingLabels::Label& label) {
		const Common::GuestStoreScope store_path(Common::GuestStorePath::ElidedLabel);
		(void)LibKernel::Memory::TryWriteBacking(label.address, &label.value, label.size);
	});
	settling = false;
}

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	// Host I/O into the range, even one running past its mapping, would fail on its inaccessible
	// pages, and a later write-back would overwrite it.
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	return true;
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Contains(vaddr, size);
}

void RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard lock(m_mapped_ranges_mutex);
	m_mapped_ranges.Add(vaddr, size);
	m_buffer_cache.QueueBdaSync(vaddr, size);
}

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto unmap = [this, vaddr, size] {
		const Common::GpuTiming::SyncScope sync_reason(Common::GpuTiming::SyncReason::Unmap);
		// Check cache ownership on the GPU thread. Guest-memory callbacks can still
		// write a range with no cached data, so the ones that write it must finish before it is
		// unmapped.
		if (m_command_scheduler.Active() &&
		    (m_buffer_cache.IsRegionRegistered(vaddr, size) ||
		     m_texture_cache.IsRegionRegistered(vaddr, size) ||
		     m_command_scheduler.HasPendingPriorityWrites(vaddr, size))) {
			const auto tick = m_command_scheduler.CurrentTick();
			m_command_scheduler.Finish();
			m_command_scheduler.WaitPriorityOperations(tick);
		}
		m_buffer_cache.InvalidateMemory(vaddr, size);
		m_texture_cache.UnmapMemory(vaddr, size);
		m_image_heap.UnmapMemory(vaddr, size);
		m_pending_labels.ForgetStored(vaddr, size);
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Subtract(vaddr, size);
	};
	// Shutdown still owns the GPU while queued rendering drains, but its command lane no
	// longer accepts external work. Use the guest GPU's state for the teardown route.
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendCommandSync(unmap);
}

uint64_t RenderContext::BeginGuestStoreEpoch() {
	return m_buffer_cache.BeginBdaStoreEpoch();
}

void RenderContext::NoteCommandOrderingPoint(uint64_t epoch) {
	m_buffer_cache.NoteBdaOrderingPoint(epoch);
}

void RenderContext::PrepareBda(bool address_writes) {
	[[maybe_unused]] static const bool logged = [] {
		Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
		return true;
	}();
	std::shared_lock lock(m_mapped_ranges_mutex);
	// The uploads of every written range share their barriers.
	const auto batch = m_command_scheduler.Current().BatchCopies();
	m_buffer_cache.SynchronizeBda(m_mapped_ranges, address_writes);
	m_fault_process_pending = true;
}

void RenderContext::RunGarbageCollector() {
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_buffer_cache.ProcessFaultBuffer();
	}
	m_graphics.MonitorMemoryBudget();
	if (Config::SelectionFeedbackEnabled()) {
		// Candidates bind as null only from the critical mark (where the collectors evict what
		// shaders may still read) or the usage limit, whichever is lower, until usage is back
		// below the pressure mark (SelectionFeedback::UpdateMemory).
		if (const auto heaps = m_graphics.SampleMemoryHeaps(); heaps.device.budget != 0) {
			const auto now_ms =
			    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
			                              std::chrono::steady_clock::now().time_since_epoch())
			                              .count());
			m_selection_feedback.UpdateMemory(
			    heaps.device.usage,
			    std::min(m_texture_cache.CriticalMark(),
			             MemoryBudget::UsageLimit(heaps.device.budget)),
			    m_texture_cache.PressureMark(), now_ms);
		}
	}
	m_selection_feedback.EndFrame();
	m_image_heap.RunGarbageCollector();
	m_texture_cache.ProcessDownloadImages();
	m_texture_cache.RunGarbageCollector();
	m_buffer_cache.RunGarbageCollector();
	if (Config::BlockCompactionEnabled()) {
		m_buffer_cache.CompactBlocks();
	}
	if (m_ray_tracing) {
		m_ray_tracing->RunGarbageCollector();
	}
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	const auto ident = static_cast<uintptr_t>(event_id);
	auto*      data  = reinterpret_cast<void*>((static_cast<uintptr_t>(context_id) << 16u) | ident);
	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, ident, LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS, data);
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

} // namespace Libs::Graphics
