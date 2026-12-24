#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/gpuTiming.h"
#include "common/guestStoreRing.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask              = LaterAccess2;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id         = m_lru_cache.Insert(id, m_gc_tick);
		buffer.bda_watch_tick = 0;
		buffer.registered_tick = m_scheduler.CurrentTick();
		buffer.registered_watched = IsBdaWatched(buffer);
		m_directory.Set(id.index, buffer.CpuAddress(), buffer.Size());
		WriteBdaEntries(buffer);
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		if (m_bda_lazy) {
			// A buffer created over the range later takes all of it first (Buffer::bda_new).
			m_bda_passed.Subtract(buffer.CpuAddress(), buffer.Size());
		}
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer->Fill(table_offset, size_pages * sizeof(vk::DeviceAddress), 0);
		m_directory.Clear(id.index);
		buffer.is_deleted = true;
	}
}

void BufferCache::DescribeForFaultReport(uint64_t begin, uint64_t end,
                                         Common::FaultReportLines* lines) const {
	bool       more = true;
	const auto busy = m_directory.ForEachOverlap(
	    begin, end, [&](uint32_t index, const Common::RangeDirectory::Range& range) {
		    if (more) {
			    more = lines->Format(
			        "    buffer #{} 0x{:016x} size 0x{:x}{}", index, range.base, range.size,
			        (range.flags & DirectoryBdaWatched) != 0 ? ", BDA watched" : "");
		    }
	    });
	if (more && busy != 0) {
		more = lines->Format("    ({} buffer slots were being changed)", busy);
	}
	// Runs of pages in one state other than the default (CPU-dirty, i.e. not synced to a buffer).
	uint64_t run_begin = 0;
	uint64_t run_end   = 0;
	uint8_t  run_state = 0;
	auto     flush     = [&] {
		if (!more || run_end == run_begin || run_state == RegionManager::PageCpuDirty) {
			return;
		}
		if (run_state == MemoryTracker::PageBusy) {
			more = lines->Format("    pages 0x{:016x}-0x{:016x}: busy", run_begin, run_end);
			return;
		}
		more = lines->Format(
		    "    pages 0x{:016x}-0x{:016x}:{}{}{}", run_begin, run_end,
		    (run_state & RegionManager::PageCpuDirty) != 0 ? "" : " write-protected (synced)",
		    (run_state & RegionManager::PageGpuDirty) != 0 ? " GPU-dirty" : "",
		    (run_state & RegionManager::PageStaleReadable) != 0 ? " stale-readable" : "");
	};
	m_memory_tracker.DescribePagesUnlocked(begin, end - begin, [&](uint64_t page, uint8_t state) {
		if (page == run_end && state == run_state) {
			run_end = page + TRACKER_PAGE_SIZE;
			return;
		}
		flush();
		run_begin = page;
		run_end   = page + TRACKER_PAGE_SIZE;
		run_state = state;
	});
	flush();
}

void BufferCache::TouchBuffer(Buffer& buffer) {
	// A deleted buffer waits only for its slot to be freed: its LRU item is free and its page
	// table entries are cleared, and neither may come back.
	if (buffer.is_deleted) {
		return;
	}
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
	if (buffer.bda_watch_tick != 0) {
		buffer.bda_watch_tick = 0;
		m_directory.SetFlags(m_buffers.find(buffer.CpuAddress())->second.index, DirectoryBdaWatched,
		                     false);
		if (!IsBdaWatched(buffer)) {
			WriteBdaEntries(buffer);
		}
	}
}

void BufferCache::WriteBdaEntries(const Buffer& buffer) {
	PageTable::PageRange pages {};
	EXIT_IF(!PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	const auto flags = IsBdaWatched(buffer) ? BdaWatchBit : vk::DeviceAddress {0};
	std::vector<vk::DeviceAddress> addresses;
	addresses.reserve(pages.last_exclusive - pages.first);
	for (uint64_t i = 0; i < pages.last_exclusive - pages.first; ++i) {
		const auto address = buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS);
		EXIT_IF((address & BdaWatchBit) != 0);
		addresses.push_back(address | flags);
	}
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	const auto table_size   = addresses.size() * sizeof(vk::DeviceAddress);
	if (m_bda_pagetable_sparse != nullptr) {
		m_bda_pagetable_sparse->MakeResident(table_offset, table_size);
	}
	WriteDataBuffer(*m_bda_pagetable_buffer, table_offset, addresses.data(), table_size);
}

bool BufferCache::NoteBdaAccess(uint64_t address, uint64_t window_start) {
	const auto* owner = m_page_table.Find(address >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return false;
	}
	// A shader read the buffer through the page table, whether or not the access was made.
	auto& buffer = m_slot_buffers[*owner];
	if (m_bda_lazy) {
		MarkBdaRead(buffer);
	}
	// A resident page reports only through a watched entry (or a cleared one). A buffer that is
	// no longer watched but was registered before the reporting dispatches ran was watched when
	// they accessed it: a report processed earlier unwatched it, and the access was made. So was
	// it when the buffer's entries were watched from its registration on (an unread buffer of
	// lazy synchronization), unless the report came from an access before the registration,
	// which no report tells apart. A buffer registered since then without watched entries was
	// not there when the access was made.
	if (buffer.bda_watch_tick == 0 && !buffer.registered_watched &&
	    buffer.registered_tick >= window_start) {
		return false;
	}
	m_bda_accessed.push_back(address);
	return true;
}

void BufferCache::MarkBdaRead(Buffer& buffer) {
	if (buffer.is_deleted) {
		return;
	}
	const auto previous = std::exchange(buffer.bda_use, BdaUse::Read);
	buffer.bda_use_tick = m_gc_tick;
	if (previous == BdaUse::Read) {
		return;
	}
	if (previous == BdaUse::Unread) {
		// The stores synchronizations passed over (SynchronizeBda) are still CPU-modified pages
		// of the buffer: the next synchronization takes them with the new ones.
		m_bda_passed.Subtract(buffer.CpuAddress(), buffer.Size());
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	}
	if (!IsBdaWatched(buffer)) {
		WriteBdaEntries(buffer);
	}
}

void BufferCache::SetLazyBdaSync(bool lazy) {
	if (lazy == m_bda_lazy) {
		return;
	}
	m_bda_lazy = lazy;
	// The entries of the buffers not known to be read gain or lose their watch; with every
	// buffer synchronized again, the unread ones take the stores passed over so far.
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (buffer.bda_use != BdaUse::Read && buffer.bda_watch_tick == 0) {
			WriteBdaEntries(buffer);
		}
		if (!lazy && buffer.bda_use == BdaUse::Unread) {
			QueueBdaSync(buffer.CpuAddress(), buffer.Size());
		}
	}
	m_bda_passed.Clear();
}

void BufferCache::ProbeBdaReaders() {
	if (!m_bda_lazy || !m_bda_in_use || m_gc_tick % BdaProbeStride != 0) {
		return;
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		auto&      buffer = m_slot_buffers[id];
		const auto age    = m_gc_tick - buffer.bda_use_tick;
		if (buffer.bda_use == BdaUse::Read && age >= BdaProbeInterval) {
			const bool watched  = IsBdaWatched(buffer);
			buffer.bda_use      = BdaUse::Probed;
			buffer.bda_use_tick = m_gc_tick;
			if (!watched) {
				WriteBdaEntries(buffer);
			}
		} else if (buffer.bda_use == BdaUse::Probed && age >= BdaProbationTicks) {
			// Its entries stay watched: the next access through them is reported.
			buffer.bda_use = BdaUse::Unread;
		}
	}
}

void BufferCache::KeepAccessedBdaBuffers() {
	for (const auto address: m_bda_accessed) {
		// The page's buffer, which may have replaced the reported one since.
		if (const auto* owner = m_page_table.Find(address >> PageTable::kPageBits);
		    owner != nullptr && *owner) {
			TouchBuffer(m_slot_buffers[*owner]);
		}
	}
	m_bda_accessed.clear();
	// Touched and deleted buffers leave the list; an ID reused by a new buffer is not watched.
	std::erase_if(m_bda_watched, [&](BufferId id) {
		if (!m_slot_buffers.is_allocated(id)) {
			return true;
		}
		auto& buffer = m_slot_buffers[id];
		if (buffer.is_deleted) {
			return true;
		}
		if (m_bda_reports_lost) {
			TouchBuffer(buffer);
		}
		return buffer.bda_watch_tick == 0;
	});
	m_bda_reports_lost = false;
}

void BufferCache::DeleteBuffer(BufferId id) {
	WaitGuestCopies(id);
	if (m_slot_buffers[id].gpu_write_open) {
		std::erase(m_open_writes, id);
	}
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] { m_slot_buffers.erase(id); });
	} else {
		m_slot_buffers.erase(id);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                       std::vector<Common::UniqueFunction<void>>* batch) {
	std::vector<vk::BufferCopy> copies;
	std::vector<GuestRange>     taken;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    taken.push_back({address, bytes});
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges.Ranges(), address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    m_gpu_modified_ranges.Subtract(address, bytes);
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	if constexpr (!async) {
		// This readback publishes the bytes itself, after the labels of the submission that
		// copies them: until then a guest read of a page kept readable would see its old bytes
		// although the label says the write is done. The pages fault into a wait instead.
		m_memory_tracker.SetGpuModifiedReadable(vaddr, size, false);
		for (const auto& range: taken) {
			m_taken_downloads.Add(range.address, range.size);
		}
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);

	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	uint64_t written_begin = UINT64_MAX;
	uint64_t written_end   = 0;
	for (const auto& copy: copies) {
		written_begin = std::min(written_begin, buffer_address + copy.srcOffset);
		written_end   = std::max(written_end, buffer_address + copy.srcOffset + copy.size);
	}
	// Into the pages that are still GPU-dirty only, under the region lock: a page another
	// publisher cleaned meanwhile may hold a store the guest made since. That holds for the
	// garbage collector's downloads too: a download of the page submitted earlier can land, and
	// the guest store into the page, before the collection's copy completes.
	auto publish = [this, total_size, buffer_address, copies = std::move(copies),
	                download = std::move(download), taken = std::move(taken)] {
		download.buffer->Invalidate(download.offset, total_size);
		const Common::GuestStoreScope store_path(Common::GuestStorePath::BufferReadback,
		                                         buffer_address);
		size_t                        next = 0;
		for (const auto& range: taken) {
			m_memory_tracker.PublishGpuModified(
			    range.address, range.size, [] { return true; },
			    [&](uint64_t address, uint64_t bytes) noexcept {
				    while (next < copies.size() &&
				           buffer_address + copies[next].srcOffset + copies[next].size <= address) {
					    ++next;
				    }
				    for (auto i = next; i < copies.size(); ++i) {
					    const auto start = buffer_address + copies[i].srcOffset;
					    if (start >= address + bytes) {
						    break;
					    }
					    const auto from = std::max(address, start);
					    const auto to   = std::min(address + bytes, start + copies[i].size);
					    Libs::LibKernel::Memory::WriteBacking(
					        from,
					        download.mapped +
					            (copies[i].dstOffset - download.offset + (from - start)),
					        to - from);
				    }
			    });
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(
		    std::move(publish), GuestWrites {written_begin, written_end - written_begin});
	} else {
		if (batch != nullptr) {
			batch->emplace_back(std::move(publish));
		} else {
			const auto tick = m_scheduler.CurrentTick();
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
			publish();
			m_taken_downloads.Clear();
		}
	}
	return true;
}

bool BufferCache::ReadBackInPlace(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	if (!buffer.IsHostReadable()) {
		return false;
	}
	// A write marked by a command still being prepared may not be recorded yet.
	const auto write_tick = buffer.gpu_write_tick;
	if (buffer.gpu_write_open || write_tick >= m_scheduler.CurrentTick()) {
		return false;
	}
	uint64_t dirty = 0;
	m_gpu_modified_ranges.ForEachInRange(
	    vaddr, size, [&](uint64_t begin, uint64_t end) { dirty += end - begin; });
	if (dirty == 0 || dirty > m_in_place_limit) {
		return false;
	}
	if (!m_scheduler.IsFree(write_tick)) {
		m_scheduler.Wait(write_tick);
	}
	// Publications of earlier downloads of these bytes land first, so none overwrites them.
	m_scheduler.WaitPriorityOperations(write_tick);
	const auto buffer_address = buffer.CpuAddress();
	bool       copied         = false;
	uint64_t   read_bytes     = 0;
	int64_t    read_ns        = 0;
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges.Ranges(), address, bytes,
		                                           "in-place readback");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    m_in_place_scratch.resize(static_cast<size_t>(end - start));
			    const auto read_start = std::chrono::steady_clock::now();
			    buffer.ReadMapped(start - buffer_address, end - start, m_in_place_scratch.data());
			    read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
			                   std::chrono::steady_clock::now() - read_start)
			                   .count();
			    read_bytes += end - start;
			    const Common::GuestStoreScope store_path(Common::GuestStorePath::InPlaceReadback,
			                                             buffer_address);
			    Libs::LibKernel::Memory::WriteBacking(start, m_in_place_scratch.data(),
			                                          end - start);
			    copied = true;
		    });
		    m_gpu_modified_ranges.Subtract(address, bytes);
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copied) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, dirty);
		Common::GpuTiming::Sync().AddInPlaceReadback(read_bytes, read_ns);
	}
	return copied;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	if (SparseBuffer::Supported(graphics)) {
		auto table =
		    std::make_unique<SparseBuffer>(graphics, scheduler, AllFlags, BDA_PAGETABLE_SIZE);
		m_bda_pagetable_sparse = table.get();
		m_bda_pagetable_buffer = std::move(table);
	} else {
		m_bda_pagetable_buffer = std::make_unique<Buffer>(
		    graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, BDA_PAGETABLE_SIZE);
	}
	LOGF("BufferCache: BDA page table of %" PRIu64 " MiB, %s\n", BDA_PAGETABLE_SIZE >> 20u,
	     m_bda_pagetable_sparse != nullptr ? "bound in pages as guest buffers need them"
	                                       : "bound whole (no sparse residency)");
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer->Handle(),
	                     "BDA Page Table Buffer");
	m_bda_pagetable_buffer->SetFaultLabel("BDA page table");
	m_fault_manager.GetFaultBuffer()->SetFaultLabel("BDA fault report buffer");
	m_gds_buffer.SetFaultLabel("GDS buffer");
	m_staging_buffer.SetFaultLabel("upload staging ring");
	m_stream_buffer.SetFaultLabel("stream ring");
	m_download_buffer.SetFaultLabel("download ring");
	m_device_buffer.SetFaultLabel("device ring");
	m_scheduler.BeginCommand();
	// Sparse pages are zeroed when they are bound.
	if (m_bda_pagetable_sparse == nullptr) {
		m_bda_pagetable_buffer->Fill(0, m_bda_pagetable_buffer->Size(), 0);
	}
	m_fault_manager.GetFaultBuffer()->Fill(0, m_fault_manager.GetFaultBuffer()->Size(), 0);
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	GetBuffer(null_id).SetFaultLabel("null buffer");
	// Bindings of empty buffers read this one, so it must hold zeros, not leftover memory.
	GetBuffer(null_id).Fill(0, 16, 0);
	UpdateGcMarks();
	m_bda_lazy = Config::LazyBdaSyncEnabled();
	Common::GpuTiming::Sync().SetGuestCopyState(Config::GuestThreadReadbacksEnabled()
	                                                ? Common::GpuTiming::GuestCopyState::On
	                                                : Common::GpuTiming::GuestCopyState::Off);
	LOGF("GPU: lazy BDA synchronization: %s\n", m_bda_lazy ? "on" : "off");
}

namespace {

std::string InPlaceReadbackSamples(std::span<const InPlaceReadbacks::Sample> samples) {
	std::string text;
	for (const auto& sample: samples) {
		const auto mbps = [&](int64_t ns) {
			return ns > 0 ? static_cast<double>(sample.bytes) * 1e3 / static_cast<double>(ns) : 0.0;
		};
		text += fmt::format(" {} KiB {:.0f} MB/s in place, {:.0f} us copy ({:.0f} MB/s);",
		                    sample.bytes >> 10u, mbps(sample.in_place_ns),
		                    static_cast<double>(sample.copy_ns) / 1e3, mbps(sample.copy_ns));
	}
	return text;
}

std::string InPlaceReadbackLimit(uint64_t max_bytes) {
	return max_bytes == 0 ? std::string("off") : fmt::format("on up to {} KiB", max_bytes >> 10u);
}

} // namespace

void BufferCache::ProbeInPlaceReadbacks() {
	const auto                            mode = Config::GetInPlaceReadbacks();
	std::vector<InPlaceReadbacks::Sample> samples;
	if (mode == Config::InPlaceReadbacks::Auto) {
		samples = MeasureReadbacks();
	}
	const auto decision = InPlaceReadbacks::Decide(mode, samples, MaxInPlaceReadback);
	m_in_place_limit    = decision.max_bytes;
	if (mode == Config::InPlaceReadbacks::Auto) {
		m_guest_copy_rule.SetReference(samples);
	}
	m_in_place_probes_left--;
	m_in_place_probe_wait = InPlaceProbeSpacing;
	if (mode != Config::InPlaceReadbacks::Auto || !samples.empty()) {
		m_in_place_probes_left = 0;
	} else if (m_in_place_probes_left + 1 != InPlaceProbeAttempts && m_in_place_probes_left != 0) {
		return; // Logged by the first attempt; the last one logs the final state.
	}
	const bool confirm = !samples.empty();
	if (confirm) {
		m_in_place_first      = samples;
		m_in_place_confirm_at = std::chrono::steady_clock::now() + InPlaceConfirmDelay;
	}
	Log::WriteToConsoleAndLog(fmt::format(
	    "In-place readbacks:{}{} -> {} ({}{})\n", confirm ? " probe 1 of 2:" : "",
	    InPlaceReadbackSamples(samples), InPlaceReadbackLimit(decision.max_bytes), decision.reason,
	    decision.max_bytes == 0 && m_in_place_probes_left != 0 ? "; probing again later" : ""));
}

void BufferCache::ConfirmInPlaceReadbacks() {
	const auto first = std::move(m_in_place_first);
	m_in_place_first.clear();
	const auto second   = MeasureReadbacks();
	const auto combined = InPlaceReadbacks::Combine(first, second);
	const auto decision =
	    InPlaceReadbacks::Decide(Config::InPlaceReadbacks::Auto, combined, MaxInPlaceReadback);
	const auto first_limit = m_in_place_limit;
	const auto second_limit =
	    InPlaceReadbacks::Decide(Config::InPlaceReadbacks::Auto, second, MaxInPlaceReadback)
	        .max_bytes;
	m_in_place_limit = decision.max_bytes;
	m_guest_copy_rule.SetReference(combined);
	Log::WriteToConsoleAndLog(fmt::format(
	    "In-place readbacks: probes 1 and 2, {} s apart, per size the faster of each:{} -> {} ({}; "
	    "probe 1 alone {}, probe 2 alone {})\n",
	    InPlaceConfirmDelay.count(), InPlaceReadbackSamples(combined),
	    InPlaceReadbackLimit(decision.max_bytes), decision.reason,
	    InPlaceReadbackLimit(first_limit), InPlaceReadbackLimit(second_limit)));
}

std::vector<InPlaceReadbacks::Sample> BufferCache::MeasureReadbacks() {
	// A buffer of the kind game buffers are (device-local, host-readable where the device has
	// such memory), written by the GPU, then read both ways at sizes readbacks take.
	Buffer probe(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, MaxInPlaceReadback,
	             true);
	if (!probe.IsHostReadable()) {
		return {};
	}
	probe.Fill(0, MaxInPlaceReadback, 0x5a5a5a5au);
	m_scheduler.Finish();
	std::vector<uint8_t> scratch(static_cast<size_t>(MaxInPlaceReadback));
	// Touch the mapping once: page-table misses are not the cost of a readback.
	probe.ReadMapped(0, MaxInPlaceReadback, scratch.data());
	const auto           now = [] { return std::chrono::steady_clock::now(); };
	const auto           ns  = [](auto duration) {
		return std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count();
	};
	std::vector<InPlaceReadbacks::Sample> samples;
	for (const uint64_t bytes: {uint64_t {4} << 10u, uint64_t {16} << 10u, uint64_t {64} << 10u,
	                            uint64_t {256} << 10u, MaxInPlaceReadback}) {
		auto& sample = samples.emplace_back();
		sample.bytes = bytes;
		// The best of eight: the probe runs while the session boots, and other threads and other
		// bus traffic only ever make a single read or copy slower. A noisy probe errs toward GPU
		// copies, which are correct everywhere.
		sample.in_place_ns = INT64_MAX;
		sample.copy_ns     = INT64_MAX;
		for (int repeat = 0; repeat < 8; repeat++) {
			const auto read_start = now();
			probe.ReadMapped(0, sample.bytes, scratch.data());
			sample.in_place_ns = std::min(sample.in_place_ns, ns(now() - read_start));

			// As DownloadBufferMemory records a readback, then the wait ServeGuestReadbacks makes.
			const auto copy_start = now();
			auto       download   = m_download_buffer.MapDownload(sample.bytes, 64);
			auto&      command    = m_scheduler.Current();
			command.EndRendering();
			const auto              native = command.Handle();
			vk::BufferMemoryBarrier before {};
			before.srcAccessMask       = vk::AccessFlagBits::eMemoryWrite;
			before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
			before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			before.buffer              = probe.Handle();
			before.offset              = 0;
			before.size                = sample.bytes;
			native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
			                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before,
			                       0, nullptr);
			const vk::BufferCopy copy {0, download.offset, sample.bytes};
			native.copyBuffer(probe.Handle(), download.buffer->Handle(), 1, &copy);
			auto after          = before;
			after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
			after.dstAccessMask = vk::AccessFlagBits::eHostRead;
			after.buffer        = download.buffer->Handle();
			after.offset        = download.offset;
			native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
			                       vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1, &after, 0,
			                       nullptr);
			m_scheduler.Wait(m_scheduler.CurrentTick());
			download.buffer->Invalidate(download.offset, sample.bytes);
			std::memcpy(scratch.data(), download.mapped, static_cast<size_t>(sample.bytes));
			sample.copy_ns = std::min(sample.copy_ns, ns(now() - copy_start));
		}
	}
	return samples;
}

void BufferCache::UpdateGcMarks() {
	if (m_gc_marks_pinned || !m_graphics.CanReportMemoryUsage()) {
		return;
	}
	const auto live = m_graphics.UpdateCacheMarks();
	if (live.Generation() == m_gc_marks_generation) {
		return;
	}
	m_gc_marks_generation = live.Generation();
	m_trigger_gc_memory   = live.Buffer().trigger;
	m_critical_gc_memory  = live.Buffer().critical;
}

BufferCache::~BufferCache() {
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size, bool guest_store) {
	const Common::GpuTiming::SyncScope sync_reason(Common::GpuTiming::SyncReason::CpuWrite);
	m_memory_tracker.InvalidateRegion(vaddr, size,
	                                  [this, vaddr, size] { ReadMemory(vaddr, size, true); });
	QueueBdaSync(vaddr, size, guest_store);
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	// The readback runs on the GPU thread; it counts under the requester's reason.
	auto reason = Common::GpuTiming::CurrentSyncReason();
	if (reason == Common::GpuTiming::SyncReason::Other) {
		reason = is_write ? Common::GpuTiming::SyncReason::CpuWrite
		                  : Common::GpuTiming::SyncReason::BufferRead;
	}
	RequestGuestReadback({is_write ? GuestReadback::Kind::Write : GuestReadback::Kind::Read, vaddr,
	                      size, reason, nullptr});
}

void BufferCache::ReadMemoryAround(uint64_t vaddr, uint64_t window) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 "\n",
		     vaddr);
	}
	RequestGuestReadback({GuestReadback::Kind::Around, vaddr, window,
	                      Common::GpuTiming::SyncReason::FaultRead, nullptr});
}

void BufferCache::RequestGuestReadback(const GuestReadback& request) {
	if (GuestGpu::IsGpuThread()) {
		ServeGuestReadbacks({&request, 1});
		return;
	}
	std::shared_ptr<GuestCopy> copy;
	QueueGuestReadback(request, Config::GuestThreadReadbacksEnabled() ? &copy : nullptr);
	if (copy == nullptr) {
		return;
	}
	RunGuestCopy(*copy);
	// What the GPU thread does after a copy of its own, unless a GPU write came between (the
	// bytes are GPU-dirty still): then the request is asked again, to be served whole.
	bool again = false;
	if (request.kind == GuestReadback::Kind::Write) {
		m_memory_tracker.InvalidateRegion(request.vaddr, request.size, [&] { again = true; });
		if (!again) {
			QueueBdaSync(request.vaddr, request.size);
		}
	} else {
		again = m_memory_tracker.IsRegionGpuModified(
		    request.vaddr, request.kind == GuestReadback::Kind::Around ? 1u : request.size);
	}
	if (again) {
		Common::GpuTiming::Sync().AddGuestCopyAgain();
		QueueGuestReadback(request, nullptr);
	}
}

void BufferCache::QueueGuestReadback(const GuestReadback&        request,
                                     std::shared_ptr<GuestCopy>* handoff) {
	// Every request is followed by a command that serves all pending ones, so it is served by
	// its own command at the latest; a later command finds nothing left.
	std::binary_semaphore done {0};
	{
		std::lock_guard lock(m_guest_readbacks_mutex);
		auto&           queued = m_guest_readbacks.emplace_back(request);
		queued.done            = &done;
		queued.handoff         = handoff;
	}
	m_scheduler.Context().GetGpu().SendCommand([this] {
		std::vector<GuestReadback> requests;
		{
			std::lock_guard lock(m_guest_readbacks_mutex);
			requests.swap(m_guest_readbacks);
		}
		if (!requests.empty()) {
			ServeGuestReadbacks(requests);
		}
	});
	done.acquire();
}

void BufferCache::ServeGuestReadbacks(std::span<const GuestReadback> requests) {
	if (m_in_place_probes_left != 0 && m_in_place_probe_wait-- == 0) {
		ProbeInPlaceReadbacks();
	} else if (!m_in_place_first.empty() &&
	           std::chrono::steady_clock::now() >= m_in_place_confirm_at) {
		ConfirmInPlaceReadbacks();
	}
	UpdateGuestCopyRule();
	struct Served {
		uint64_t base   = 0;
		uint64_t size   = 0;
		bool     copied = false;
		bool     skip   = false;
		bool     handed = false;
	};
	std::vector<Served>                          served(requests.size());
	std::vector<Common::UniqueFunction<void>>    publications;
	std::optional<Common::GpuTiming::SyncReason> submit_reason;
	for (size_t i = 0; i < requests.size(); i++) {
		const auto&                        request = requests[i];
		auto&                              result  = served[i];
		const Common::GpuTiming::SyncScope sync_reason(request.reason);
		result.base = request.vaddr;
		result.size = request.size;
		if (request.kind == GuestReadback::Kind::Write &&
		    !IsRegionRegistered(request.vaddr, request.size)) {
			result.skip = true;
			continue;
		}
		if (request.kind == GuestReadback::Kind::Around) {
			// The dirty-range query runs here: the range set is only serialized on the GPU
			// thread, and a guest thread faulting on a read arrives from anywhere.
			const auto vaddr = request.vaddr;
			const auto page  = vaddr & ~(CACHING_PAGESIZE - 1u);
			const auto query = std::min(request.size, UINT64_MAX - page);
			result.size      = 1;
			m_gpu_modified_ranges.ForEachInRange(page, query, [&](uint64_t begin, uint64_t end) {
				if (begin <= vaddr && vaddr < end) {
					result.base = begin;
					result.size = end - begin;
				}
			});
		}
		TouchHotPages(result.base, result.size);
		DrainPublished();
		const auto buffer_id = FindBuffer(result.base, result.size);
		auto&      buffer    = m_slot_buffers[buffer_id];
		if (IsRegionGpuModified(result.base, result.size)) {
			// GPU-modified ranges come as many small scattered islands, so a readback widens to
			// a window of its buffer (a fault read: the window around the faulting byte), which
			// pays for a guest that reads on. A store (a label of the command processor, a guest
			// write) needs its own pages, and a resource walk asks for all its ranges in one
			// batch: with NarrowReadbacks they take only the tracker pages of the request
			// (a 4-byte label must not read back the 512 KiB the GPU wrote around it). Other
			// invalidations keep the window: an unmap of part of a buffer publishes the
			// GPU-written pages beside it.
			const auto wanted_end = request.kind == GuestReadback::Kind::Around
			                            ? request.vaddr + 1u
			                            : request.vaddr + request.size;
			const bool narrow =
			    (request.kind == GuestReadback::Kind::Write &&
			     request.reason == Common::GpuTiming::SyncReason::CpuWrite &&
			     InPlaceReadbacks::NarrowStore(NarrowReadbacks(), Config::NarrowReadbacksChosen(),
			                                   buffer.IsHostReadable())) ||
			    (request.kind == GuestReadback::Kind::Read &&
			     request.reason == Common::GpuTiming::SyncReason::WalkRead && NarrowReadbacks());
			if (narrow) {
				const auto start = std::max(Common::AlignDown(request.vaddr, TRACKER_PAGE_SIZE),
				                            buffer.CpuAddress());
				const auto end   = std::min(Common::AlignUp(wanted_end, TRACKER_PAGE_SIZE),
				                            buffer.CpuAddress() + buffer.Size());
				result.base      = start;
				result.size      = end - start;
			} else {
				const auto start = std::max(Common::AlignDown(request.vaddr, DownloadWindowSize),
				                            buffer.CpuAddress());
				const auto end   = std::min(std::max(start + DownloadWindowSize, wanted_end),
				                            buffer.CpuAddress() + buffer.Size());
				result.base      = start;
				result.size      = end - start;
			}
		}
		if (request.handoff != nullptr &&
		    HandOffGuestCopy(request, buffer, buffer_id, result.base, result.size)) {
			// The requester does the rest, tracker state included, and starts now: the other
			// requests of the batch may wait for the GPU.
			result.skip   = true;
			result.handed = true;
			request.done->release();
			continue;
		}
		AwaitSubmittedDownloads(result.base, result.size);
		if (ReadBackInPlace(buffer, result.base, result.size)) {
			// Published already: only the tracker state below remains.
			result.copied = true;
			continue;
		}
		result.copied =
		    DownloadBufferMemory<false>(buffer, result.base, result.size, &publications);
		if (result.copied) {
			if (submit_reason) {
				// Rides the submission of an earlier request of the batch.
				Common::GpuTiming::Sync().AddJoinedReadback(request.reason);
			} else {
				submit_reason = request.reason;
			}
		}
	}
	if (!publications.empty()) {
		const Common::GpuTiming::SyncScope sync_reason(*submit_reason);
		const auto                         tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		for (auto& publish: publications) {
			publish();
		}
	}
	m_taken_downloads.Clear();
	for (size_t i = 0; i < requests.size(); i++) {
		const auto& result = served[i];
		if (!result.skip) {
			if (result.copied) {
				m_memory_tracker.UnmarkRegionAsGpuModified(result.base, result.size);
			}
			if (requests[i].kind == GuestReadback::Kind::Write) {
				m_memory_tracker.MarkRegionAsCpuModified(requests[i].vaddr, requests[i].size);
				QueueBdaSync(requests[i].vaddr, requests[i].size);
			}
		}
		if (requests[i].done != nullptr && !result.handed) {
			requests[i].done->release();
		}
	}
}

// The hot set: the pages the game reads back every frame (a town of Ghost of Yotei faults about
// 500 distinct pages per frame). When full, the coldest eighth is evicted at once, so an insert
// costs O(1) amortized instead of a scan of the whole set.
static constexpr size_t   MaxHotPages      = 2048;
static constexpr uint64_t MaxHotTouchPages = 16;

void BufferCache::TouchHotPages(uint64_t vaddr, uint64_t size) {
	const auto first = vaddr & ~(CACHING_PAGESIZE - 1u);
	const auto last  = std::min(Common::AlignUp(vaddr + size, CACHING_PAGESIZE),
	                            first + MaxHotTouchPages * CACHING_PAGESIZE);
	const auto touch = ++m_hot_touch_sequence;
	for (auto page = first; page < last; page += CACHING_PAGESIZE) {
		if (auto it = m_hot_pages.find(page); it != m_hot_pages.end()) {
			it->second.touched = touch;
			it->second.faulted = touch;
			continue;
		}
		if (m_hot_pages.size() >= MaxHotPages) {
			EvictColdHotPages(touch);
		}
		m_hot_pages.emplace(page, HotPage {.touched = touch,
		                                   .faulted = touch,
		                                   .epoch   = std::make_shared<std::atomic<uint64_t>>(0)});
	}
}

void BufferCache::EvictColdHotPages(uint64_t keep) {
	auto& touched = m_hot_eviction_scratch;
	touched.clear();
	for (const auto& [page, hot]: m_hot_pages) {
		(void)page;
		touched.push_back(hot.touched);
	}
	const auto coldest = touched.begin() + static_cast<ptrdiff_t>(touched.size() / 8u);
	std::nth_element(touched.begin(), coldest, touched.end());
	// Pages touched by the current request stay.
	const auto threshold = std::min(*coldest, keep - 1u);
	// A download of an evicted page may be on its way. Its epoch advances, so the publication
	// leaves the page dirty: no GPU write recorded from now on moves that epoch, and the
	// publication would otherwise clean a page a newer write left dirty. The page stops being
	// readable: a pending write of it is read back on demand now.
	std::vector<uint64_t> evicted;
	std::erase_if(m_hot_pages, [&](const auto& entry) {
		if (entry.second.touched > threshold) {
			return false;
		}
		entry.second.epoch->fetch_add(1, std::memory_order_acq_rel);
		evicted.push_back(entry.first);
		return true;
	});
	m_memory_tracker.SetGpuModifiedReadable(evicted, CACHING_PAGESIZE, false);
}

void BufferCache::NoteGpuWrite(uint64_t vaddr, uint64_t size) {
	// A copy a guest thread is making of bytes this write may change stops publishing: this
	// comes before the write is marked GPU-dirty (SynchronizeBuffer), which waits for the
	// tracking region's lock, so a page the copy publishes was read before the write existed.
	if (!m_guest_copies.empty()) {
		std::erase_if(m_guest_copies, [&](const std::shared_ptr<GuestCopy>& copy) {
			if (copy->finished.load(std::memory_order_acquire)) {
				return true;
			}
			if (copy->base < vaddr + size && vaddr < copy->base + copy->size) {
				copy->current.store(false, std::memory_order_release);
			}
			return false;
		});
	}
	if (m_hot_pages.empty()) {
		return;
	}
	const auto first = vaddr & ~(CACHING_PAGESIZE - 1u);
	const auto touch = ++m_hot_touch_sequence;
	const auto end   = m_hot_pages.lower_bound(vaddr + size);
	for (auto it = m_hot_pages.lower_bound(first); it != end; ++it) {
		// A page served asynchronously never faults again, so the GPU writes keep it hot; it
		// ages out once the GPU stops writing it.
		it->second.touched = touch;
		m_pending_async.Add(it->first, CACHING_PAGESIZE);
		// A clean page keeps its (current) bytes readable while the recorded write is pending;
		// a page still holding an unpublished write must fault into a readback instead.
		if (m_memory_tracker.IsRegionGpuModified(it->first, CACHING_PAGESIZE)) {
			m_make_unreadable.push_back(it->first);
		} else {
			m_keep_readable.push_back(it->first);
		}
	}
	// A page holding an unpublished write stops being readable before its epoch advances: the
	// new epoch rejects the publication of that write, and the guest must not read the page's
	// older bytes meanwhile.
	m_memory_tracker.SetGpuModifiedReadable(m_make_unreadable, CACHING_PAGESIZE, false);
	m_make_unreadable.clear();
	// The epoch advances before the write is marked GPU-dirty (SynchronizeBuffer): a publish
	// that reads the old epoch under the region lock completes before the mark and a later one
	// sees the new epoch and keeps the page dirty.
	for (auto it = m_hot_pages.lower_bound(first); it != end; ++it) {
		it->second.epoch->fetch_add(1, std::memory_order_acq_rel);
	}
}

void BufferCache::DrainPublished() {
	if (!m_published_pending.load(std::memory_order_acquire)) {
		return;
	}
	std::vector<Published> published;
	{
		std::lock_guard lock(m_published_mutex);
		published.swap(m_published);
		m_published_pending.store(false, std::memory_order_release);
	}
	// A published tracker page that is still clean holds no GPU write recorded since the
	// download (recording one marks the page first), so all its dirty intervals were published.
	// One that is dirty again keeps them: the download that cleans it takes the whole page. The
	// caching page's epoch cannot decide this: a write to another tracker page of the caching
	// page moves it (and the published bytes stayed dirty with a clean tracker page, so no
	// download ever took them), and a hot page evicted and written again starts a new epoch.
	for (const auto& entry: published) {
		for (auto page = entry.address; page < entry.address + entry.size;
		     page += TRACKER_PAGE_SIZE) {
			if (!m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
				m_gpu_modified_ranges.Subtract(page, TRACKER_PAGE_SIZE);
			}
		}
	}
}

bool BufferCache::HandOffGuestCopy(const GuestReadback& request, Buffer& buffer, BufferId id,
                                   uint64_t base, uint64_t size) {
	if (!m_guest_copy_rule.Active()) {
		return false;
	}
	auto copy  = std::make_shared<GuestCopy>();
	copy->base = base;
	copy->size = size;
	// Downloads of every GPU-dirty byte are submitted and still running: the requester waits
	// for them. (Finished ones are published by now: the request is served here, without a wait.)
	if (const auto tick = SubmittedDownloadTick(base, size); tick != 0) {
		if (m_scheduler.IsFree(tick)) {
			return false;
		}
		copy->wait_tick  = tick;
		*request.handoff = std::move(copy);
		return true;
	}
	// The bytes are read from the mapping: whole tracking pages (their GPU-dirty state ends with
	// the copy), a write that is submitted, and not more bytes than reading in place is worth on
	// this host (m_in_place_limit: the requester's wait for a GPU copy would be no shorter).
	const auto write_tick = buffer.gpu_write_tick;
	if (((base | size) & (TRACKER_PAGE_SIZE - 1u)) != 0 || !buffer.IsHostReadable() ||
	    buffer.gpu_write_open || write_tick >= m_scheduler.CurrentTick() ||
	    !buffer.IsInBounds(base, size)) {
		return false;
	}
	uint64_t dirty = 0;
	m_gpu_modified_ranges.ForEachInRange(base, size, [&](uint64_t begin, uint64_t end) {
		copy->intervals.push_back({begin, end - begin});
		dirty += end - begin;
	});
	if (dirty == 0 || dirty > m_in_place_limit) {
		return false;
	}
	copy->buffer         = &buffer;
	copy->buffer_id      = id;
	copy->buffer_address = buffer.CpuAddress();
	copy->wait_tick      = write_tick;
	ForgetColorMetadataChecks(base, size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, dirty);
	std::erase_if(m_guest_copies, [](const std::shared_ptr<GuestCopy>& other) {
		return other->finished.load(std::memory_order_acquire);
	});
	m_guest_copies.push_back(copy);
	*request.handoff = std::move(copy);
	return true;
}

void BufferCache::RunGuestCopy(GuestCopy& copy) {
	// As ReadBackInPlace: the write, then the publications of earlier downloads of these bytes.
	(void)m_scheduler.GetMasterSemaphore().Wait(copy.wait_tick);
	m_scheduler.WaitPriorityOperations(copy.wait_tick);
	if (copy.buffer != nullptr) {
		const auto  copy_start = std::chrono::steady_clock::now();
		const auto& intervals  = copy.intervals;
		uint64_t    largest    = 0;
		uint64_t    copied     = 0;
		for (const auto& interval: intervals) {
			largest = std::max(largest, interval.size);
		}
		thread_local std::vector<uint8_t> scratch;
		scratch.resize(static_cast<size_t>(largest));
		std::vector<Published> published;
		const auto             end  = copy.base + copy.size;
		size_t                 next = 0;
		// A caching page at a time: the region's lock is held for one page's reads.
		for (auto chunk = copy.base; chunk < end && next < intervals.size();
		     chunk += CACHING_PAGESIZE) {
			const auto chunk_end = std::min(chunk + CACHING_PAGESIZE, end);
			while (next < intervals.size() &&
			       intervals[next].address + intervals[next].size <= chunk) {
				++next;
			}
			if (next == intervals.size() || intervals[next].address >= chunk_end) {
				continue;
			}
			m_memory_tracker.PublishGpuModified(
			    chunk, chunk_end - chunk,
			    [&] { return copy.current.load(std::memory_order_acquire); },
			    [&](uint64_t address, uint64_t bytes) noexcept {
				    for (size_t i = next;
				         i < intervals.size() && intervals[i].address < address + bytes; ++i) {
					    const auto from = std::max(address, intervals[i].address);
					    const auto to =
					        std::min(address + bytes, intervals[i].address + intervals[i].size);
					    if (from < to) {
						    copy.buffer->ReadMapped(from - copy.buffer_address, to - from,
						                            scratch.data());
						    const Common::GuestStoreScope store_path(
						        Common::GuestStorePath::GuestThreadReadback, copy.buffer_address);
						    Libs::LibKernel::Memory::WriteBacking(from, scratch.data(), to - from);
						    copied += to - from;
					    }
				    }
				    published.push_back({address, bytes});
			    });
		}
		if (!published.empty()) {
			std::lock_guard lock(m_published_mutex);
			m_published.insert(m_published.end(), published.begin(), published.end());
			m_published_pending.store(true, std::memory_order_release);
		}
		const auto copy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		                         std::chrono::steady_clock::now() - copy_start)
		                         .count();
		Common::GpuTiming::Sync().AddGuestCopy(copied, copy_ns);
		m_guest_copy_count.fetch_add(1, std::memory_order_relaxed);
		m_guest_copy_bytes.fetch_add(copied, std::memory_order_relaxed);
		m_guest_copy_ns.fetch_add(static_cast<uint64_t>(std::max<int64_t>(copy_ns, 0)),
		                          std::memory_order_relaxed);
	}
	copy.finished.store(true, std::memory_order_release);
	copy.finished.notify_all();
}

void BufferCache::UpdateGuestCopyRule() {
	if (!Config::GuestThreadReadbacksEnabled()) {
		return;
	}
	const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                     std::chrono::steady_clock::now().time_since_epoch())
	                     .count();
	const InPlaceReadbacks::GuestCopyRule::Totals totals {
	    m_guest_copy_count.load(std::memory_order_relaxed),
	    m_guest_copy_bytes.load(std::memory_order_relaxed),
	    m_guest_copy_ns.load(std::memory_order_relaxed)};
	const auto change = m_guest_copy_rule.Update(now, totals);
	if (change == InPlaceReadbacks::GuestCopyRule::Change::None) {
		return;
	}
	Common::GpuTiming::Sync().SetGuestCopyState(m_guest_copy_rule.Active()
	                                                ? Common::GpuTiming::GuestCopyState::On
	                                                : Common::GpuTiming::GuestCopyState::Paused);
	if (change == InPlaceReadbacks::GuestCopyRule::Change::Resumed) {
		Log::WriteToConsoleAndLog("Guest-thread readbacks: copies tried again\n");
		return;
	}
	const auto& last = m_guest_copy_rule.Last();
	Log::WriteToConsoleAndLog(fmt::format(
	    "Guest-thread readbacks: copies paused for {} s: {} copies of {:.1f} KiB took {:.0f} us "
	    "each ({:.0f} MB/s), a GPU copy {:.0f} us; the GPU thread serves the readbacks\n",
	    m_guest_copy_rule.PauseNs() / 1'000'000'000, last.copies.copies,
	    static_cast<double>(last.copies.bytes) / 1024.0 / static_cast<double>(last.copies.copies),
	    static_cast<double>(last.mean_ns) / 1e3,
	    last.copies.ns != 0
	        ? static_cast<double>(last.copies.bytes) * 1e3 / static_cast<double>(last.copies.ns)
	        : 0.0,
	    static_cast<double>(last.copy_ns) / 1e3));
}

bool BufferCache::NarrowReadbacks() const {
	if (Config::NarrowReadbacksChosen()) {
		return Config::NarrowReadbacksEnabled();
	}
	return Config::GuestThreadReadbacksEnabled() && m_guest_copy_rule.Active();
}

void BufferCache::WaitGuestCopies(BufferId id) {
	std::erase_if(m_guest_copies, [&](const std::shared_ptr<GuestCopy>& copy) {
		if (copy->buffer_id == id) {
			copy->finished.wait(false, std::memory_order_acquire);
		}
		return copy->finished.load(std::memory_order_acquire);
	});
}

uint64_t BufferCache::SubmittedDownloadTick(uint64_t vaddr, uint64_t size) {
	uint64_t wait_tick = 0;
	bool     covered   = true;
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t end) {
		for (auto page = begin & ~(CACHING_PAGESIZE - 1u); covered && page < end;
		     page += CACHING_PAGESIZE) {
			const auto hot = m_hot_pages.find(page);
			// The epoch moves on every GPU write recorded for the page, so an unchanged one
			// means the download was recorded after the last write and will be published.
			if (hot == m_hot_pages.end() || hot->second.download_tick == 0 ||
			    hot->second.epoch->load(std::memory_order_acquire) != hot->second.download_epoch) {
				covered = false;
			} else {
				wait_tick = std::max(wait_tick, hot->second.download_tick);
			}
		}
	});
	return covered && wait_tick < m_scheduler.CurrentTick() ? wait_tick : 0;
}

void BufferCache::AwaitSubmittedDownloads(uint64_t vaddr, uint64_t size) {
	const auto wait_tick = SubmittedDownloadTick(vaddr, size);
	if (wait_tick == 0) {
		return;
	}
	m_scheduler.Wait(wait_tick);
	m_scheduler.WaitPriorityOperations(wait_tick);
	DrainPublished();
	// Whatever the publications did not clean is read back by the caller as before.
	if (!m_gpu_modified_ranges.Intersects(vaddr, size)) {
		Common::GpuTiming::Sync().AddServedBySubmitted(Common::GpuTiming::CurrentSyncReason());
	}
}

void BufferCache::RecordAsyncDownloads() {
	if (!GuestGpu::IsGpuThread()) {
		return;
	}
	DrainPublished();
	if (m_pending_async.Empty() || m_scheduler.Current().IsInvalid()) {
		return;
	}
	struct Interval {
		uint64_t address;
		uint64_t size;
		uint64_t offset;
		BufferId buffer;
		uint64_t buffer_address;
	};
	struct PageRecord {
		uint64_t                               page;
		uint64_t                               epoch;
		std::shared_ptr<std::atomic<uint64_t>> epoch_ptr;
		uint64_t                               faulted;
		size_t                                 first_interval;
		size_t                                 interval_count;
		uint64_t                               bytes;
	};
	std::vector<Interval>   page_intervals;
	std::vector<PageRecord> pages;
	std::vector<uint64_t>   taken_pages;
	uint64_t                total = 0;
	m_pending_async.ForEach([&](uint64_t start, uint64_t end) {
		for (auto page = start; page < end; page += CACHING_PAGESIZE) {
			if (!m_memory_tracker.IsRegionGpuModified(page, CACHING_PAGESIZE)) {
				continue;
			}
			if (m_taken_downloads.Intersects(page, CACHING_PAGESIZE)) {
				// A GPU-thread readback took part of the page and writes it later: a download
				// of the rest would clean the taken part's tracker pages without their bytes.
				taken_pages.push_back(page);
				continue;
			}
			const auto  hot   = m_hot_pages.find(page);
			const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
			if (hot == m_hot_pages.end() || owner == nullptr || !*owner) {
				// Evicted since its write was recorded: no download will refresh its bytes.
				if (m_memory_tracker.IsGpuModifiedReadable(page, CACHING_PAGESIZE)) {
					m_memory_tracker.SetGpuModifiedReadable(page, CACHING_PAGESIZE, false);
				}
				continue;
			}
			PageRecord record {.page           = page,
			                   .epoch          = hot->second.epoch->load(std::memory_order_acquire),
			                   .epoch_ptr      = hot->second.epoch,
			                   .faulted        = hot->second.faulted,
			                   .first_interval = page_intervals.size(),
			                   .interval_count = 0,
			                   .bytes          = 0};
			m_gpu_modified_ranges.ForEachInRange(
			    page, CACHING_PAGESIZE, [&](uint64_t begin, uint64_t last) {
				    page_intervals.push_back(
				        {begin, last - begin, 0, *owner, m_slot_buffers[*owner].CpuAddress()});
				    record.bytes += Common::AlignUp(last - begin, 64);
			    });
			record.interval_count = page_intervals.size() - record.first_interval;
			if (record.interval_count != 0) {
				total += record.bytes;
				pages.push_back(std::move(record));
			}
		}
	});
	m_pending_async.Clear();
	for (const auto page: taken_pages) {
		m_pending_async.Add(page, CACHING_PAGESIZE);
	}
	m_memory_tracker.SetGpuModifiedReadable(taken_pages, CACHING_PAGESIZE, false);
	if (pages.empty()) {
		return;
	}
	// A page left out keeps its GPU write pending for the next submission's downloads. Until
	// then a guest read must fault into a readback: a page kept readable while its write was
	// pending would otherwise show stale bytes after the write ran.
	const auto defer = [&](const PageRecord& record) {
		m_pending_async.Add(record.page, CACHING_PAGESIZE);
		if (m_memory_tracker.IsGpuModifiedReadable(record.page, CACHING_PAGESIZE)) {
			m_memory_tracker.SetGpuModifiedReadable(record.page, CACHING_PAGESIZE, false);
		}
	};
	const auto cap      = std::min(m_async_download_cap, m_download_buffer.Size() / 4u);
	uint64_t   deferred = 0;
	if (total > cap) {
		// Pages the guest read back most recently first: the likeliest to be read again soon.
		std::ranges::stable_sort(pages, std::greater {}, &PageRecord::faulted);
		total = 0;
		std::erase_if(pages, [&](const PageRecord& record) {
			if (total + record.bytes <= cap) {
				total += record.bytes;
				return false;
			}
			defer(record);
			++deferred;
			return true;
		});
	}
	uint8_t* mapped = nullptr;
	uint64_t offset = 0;
	if (!pages.empty()) {
		std::tie(mapped, offset) = m_download_buffer.Map(total, 64, false);
	}
	if (mapped == nullptr) {
		// The ring is still held by submissions in flight.
		for (const auto& record: pages) {
			defer(record);
		}
		Common::GpuTiming::Sync().AddAsyncDownloads(0, deferred + pages.size());
		return;
	}
	m_download_buffer.Commit();
	Common::GpuTiming::Sync().AddAsyncDownloads(pages.size(), deferred);
	std::vector<Interval> intervals;
	uint64_t              packed = 0;
	for (const auto& record: pages) {
		for (size_t i = 0; i < record.interval_count; ++i) {
			auto interval   = page_intervals[record.first_interval + i];
			interval.offset = packed;
			packed += Common::AlignUp(interval.size, 64);
			intervals.push_back(interval);
		}
	}

	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	std::sort(intervals.begin(), intervals.end(),
	          [](const Interval& a, const Interval& b) { return a.buffer < b.buffer; });
	std::vector<vk::BufferCopy> copies;
	for (size_t i = 0; i < intervals.size();) {
		const auto  id     = intervals[i].buffer;
		const auto& buffer = m_slot_buffers[id];
		copies.clear();
		for (; i < intervals.size() && intervals[i].buffer == id; ++i) {
			const auto& interval = intervals[i];
			copies.emplace_back(interval.address - buffer.CpuAddress(), offset + interval.offset,
			                    interval.size);
		}
		vk::BufferMemoryBarrier before {};
		before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		before.dstAccessMask = vk::AccessFlagBits::eTransferRead;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer              = buffer.Handle();
		before.offset              = 0;
		before.size                = buffer.Size();
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
		                       nullptr);
		native.copyBuffer(buffer.Handle(), m_download_buffer.Handle(),
		                  static_cast<uint32_t>(copies.size()), copies.data());
	}
	vk::BufferMemoryBarrier after {};
	after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = m_download_buffer.Handle();
	after.offset              = offset;
	after.size                = total;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);

	// RecordAsyncDownloads runs right before the submission of the current tick. Only pages whose
	// copies were recorded take the new download; a deferred page keeps its earlier one, which its
	// epoch already rejects once the GPU wrote the page again.
	const auto download_tick = m_scheduler.CurrentTick();
	for (const auto& page: pages) {
		auto& hot          = m_hot_pages.at(page.page);
		hot.download_tick  = download_tick;
		hot.download_epoch = page.epoch;
	}
	uint64_t written_begin = UINT64_MAX;
	uint64_t written_end   = 0;
	for (const auto& interval: intervals) {
		written_begin = std::min(written_begin, interval.address);
		written_end   = std::max(written_end, interval.address + interval.size);
	}
	m_scheduler.DeferPriorityOperation(
	    [this, mapped, offset, total, intervals = std::move(intervals), pages = std::move(pages)] {
		    m_download_buffer.Invalidate(offset, total);
		    std::vector<Published> published;
		    for (const auto& page: pages) {
			    m_memory_tracker.PublishGpuModified(
			        page.page, CACHING_PAGESIZE,
			        [&] { return page.epoch_ptr->load(std::memory_order_acquire) == page.epoch; },
			        [&](uint64_t address, uint64_t bytes) noexcept {
				        for (const auto& interval: intervals) {
					        const auto begin = std::max(address, interval.address);
					        const auto end =
					            std::min(address + bytes, interval.address + interval.size);
					        if (begin < end) {
						        const Common::GuestStoreScope store_path(
						            Common::GuestStorePath::AsyncReadback, interval.buffer_address);
						        LibKernel::Memory::WriteBacking(
						            begin, mapped + interval.offset + (begin - interval.address),
						            end - begin);
					        }
				        }
				        published.push_back({address, bytes});
			        });
		    }
		    if (!published.empty()) {
			    std::lock_guard lock(m_published_mutex);
			    m_published.insert(m_published.end(), published.begin(), published.end());
			    m_published_pending.store(true, std::memory_order_release);
		    }
	    },
	    GuestWrites {written_begin, written_end - written_begin});
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size, bool by_address) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			if (by_address && m_bda_lazy) {
				MarkBdaRead(buffer);
			}
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size, by_address);
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
	                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	DeleteBuffer(overlap_id);
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size, bool by_address) {
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	const auto overlap = ResolveOverlaps(vaddr, size);

	// Without room in device memory the texture cache frees images this frame has not used, and
	// only then the buffer goes to host memory, where the GPU reads it over the bus.
	const GuestRange range {overlap.begin, overlap.end - overlap.begin};
	BufferId         id;
	auto rule = m_texture_cache.BeginReclaim(MemoryReclaim::Request::Buffer)
	                ? MemoryReclaim::Rule::DeviceOrNull
	                : MemoryReclaim::Rule::Any;
	for (;;) {
		id = m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, range.address,
		                           AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
		                           range.size, true, rule);
		const bool placed = m_slot_buffers[id].Handle() != nullptr;
		m_texture_cache.ReportReclaim(placed && rule == MemoryReclaim::Rule::DeviceOrNull);
		if (placed) {
			break;
		}
		m_slot_buffers.erase(id);
		if (!m_texture_cache.ReleaseIdleImages(range, MemoryReclaim::Request::Buffer)) {
			rule = MemoryReclaim::Rule::Any;
		}
	}
	auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	// Shaders read the new buffer through the page table when they read a buffer it replaces.
	bool read = by_address;
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		read              = read || m_slot_buffers[old_id].bda_use != BdaUse::Unread;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	buffer.bda_use      = read ? BdaUse::Read : BdaUse::Unread;
	buffer.bda_use_tick = m_gc_tick;
	if (overlap.first != overlap.last) {
		// The joined contents arrive by GPU copies recorded now.
		NoteOpenWrite(buffer, id);
	}
	UploadConsumedUnbuffered(buffer);
	Register(id);
	return id;
}

BufferId BufferCache::MoveBuffer(BufferId id, bool own_memory) {
	const auto begin = m_slot_buffers[id].CpuAddress();
	const auto size  = m_slot_buffers[id].Size();
	const auto moved = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size,
	    m_slot_buffers[id].IsHostReadable(), MemoryReclaim::Rule::DeviceOrNull,
	    own_memory ? Buffer::Placement::OwnMemory : Buffer::Placement::ExistingBlock);
	auto& buffer = m_slot_buffers[moved];
	auto& source = m_slot_buffers[id];
	if (!buffer.Handle() || buffer.MemoryBlock() == source.MemoryBlock()) {
		m_slot_buffers.erase(moved);
		return {};
	}
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", begin, size);
	buffer.stream_score = source.stream_score;
	buffer.bda_use      = source.bda_use;
	buffer.bda_use_tick = source.bda_use_tick;
	buffer.bda_new      = source.bda_new;
	// The range had a buffer all along: an access reported from before the move was made
	// (NoteBdaAccess).
	const auto registered_tick    = source.registered_tick;
	const auto registered_watched = source.registered_watched;
	JoinOverlap(moved, id, false);
	// The contents arrive by a GPU copy recorded now.
	NoteOpenWrite(buffer, moved);
	Register(moved);
	buffer.registered_tick    = registered_tick;
	buffer.registered_watched = registered_watched;
	return moved;
}

void BufferCache::CompactBlocks() {
	if (m_gc_tick < m_compaction_due) {
		return;
	}
	m_compaction_due = m_gc_tick + BlockCompaction::IdleFrames;
	const auto usage = m_graphics.GameBufferUsage();
	if (usage.Unused() <= BlockCompaction::MinUnused) {
		return;
	}
	std::vector<BlockCompaction::Item> items;
	uint64_t                           pooled = 0;
	items.reserve(m_buffers.size());
	for (const auto& [address, id]: m_buffers) {
		const auto& buffer = m_slot_buffers[id];
		if (buffer.MemoryBlock() != 0) {
			pooled += buffer.Size();
			items.push_back({.block      = buffer.MemoryBlock(),
			                 .block_size = buffer.MemoryBlockSize(),
			                 .bytes      = buffer.Size(),
			                 .index      = id.index,
			                 .type       = buffer.MemoryType()});
		}
	}
	if (!BlockCompaction::Worthwhile(usage, pooled)) {
		return;
	}
	const auto start = std::chrono::steady_clock::now();
	const auto plan  = BlockCompaction::NextStep(items);
	bool       left  = false;
	bool       stuck = false;
	for (const auto index: plan.items) {
		const auto& source = m_slot_buffers[BufferId {index}];
		if (source.bda_watch_tick != 0 && m_gc_tick - source.bda_watch_tick <= BdaWatchTicks) {
			// The collector retires it soon, or its next access ends the watch.
			continue;
		}
		// Memory of its own is new memory. A move into a gap of another block needs none, so it
		// goes on without room in the budget, where a freed block counts most.
		const auto size = source.Size();
		const auto heap = m_graphics.SampleMemoryHeaps().device;
		const bool own =
		    size >= BlockCompaction::OwnMemoryBytes &&
		    (heap.budget == 0 || heap.usage + size + BlockCompaction::BudgetRoom <= heap.budget);
		if (!MoveBuffer(BufferId {index}, own)) {
			stuck = true;
			continue;
		}
		left = true;
		BlockCompaction::g_moved_buffers.fetch_add(1, std::memory_order_relaxed);
		BlockCompaction::g_moved_bytes.fetch_add(size, std::memory_order_relaxed);
	}
	if (left) {
		m_compaction_due = m_gc_tick + BlockCompaction::StepFrames;
	} else if (stuck) {
		// No gap elsewhere takes what is left in the block.
		m_compaction_due = m_gc_tick + BlockCompaction::RetryFrames;
	}
	BlockCompaction::NoteStep(std::chrono::duration_cast<std::chrono::microseconds>(
	                              std::chrono::steady_clock::now() - start)
	                              .count());
}

bool BufferCache::UploadCpuModified(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                    bool is_written) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	vk::Buffer                  source;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept { source = UploadCopies(buffer, copies, total_size); });
	if (source) {
		RecordUpload(buffer, source, copies);
	}
	return !copies.empty();
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	(void)UploadCpuModified(buffer, vaddr, size, is_written);
	if (is_texel_buffer && !is_written) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

void BufferCache::RecordUpload(Buffer& buffer, vk::Buffer source,
                               std::span<const vk::BufferCopy> copies) {
	// The staging ring and game buffers have device addresses: batched uploads from the ring
	// may be scattered by one dispatch.
	if (source == m_staging_buffer.Handle()) {
		m_scheduler.Current().CopyToBuffer(source, buffer.Handle(), copies,
		                                   m_staging_buffer.BufferDeviceAddress(),
		                                   buffer.BufferDeviceAddress(), buffer.CpuAddress());
	} else {
		m_scheduler.Current().CopyToBuffer(source, buffer.Handle(), copies);
	}
}

vk::Buffer BufferCache::UploadCopies(Buffer& buffer, std::span<vk::BufferCopy> copies,
                                     uint64_t total_size) {
	if (copies.empty()) {
		return nullptr;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);

	const auto source = UploadMemory(m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		for (auto& copy: copies) {
			const auto address = buffer.CpuAddress() + copy.dstOffset;
			if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset, copy.size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			copy.srcOffset += base_offset;
		}
	});
	return source.first->Handle();
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));

	if (!is_written && size <= CACHING_PAGESIZE &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		// Within one draw window the guest has no signal to rewrite the range. A copy made in this
		// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
		// fresh copy, even if the draw's preparation submits the tick.
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
		    copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			m_stream_buffer.Commit();
			copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	if (is_written) {
		NoteGpuWrite(vaddr, size);
	}
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	m_memory_tracker.SetGpuModifiedReadable(m_keep_readable, CACHING_PAGESIZE, true);
	m_keep_readable.clear();
	if (is_written) {
		NoteOpenWrite(buffer, id);
		m_gpu_modified_ranges.Add(vaddr, size);
		ForgetColorMetadataChecks(vaddr, size);
		++m_gpu_write_sequence;
		ForEachWatchedRange(vaddr, size, [&](WatchedRange& watched) {
			watched.sequence = ++m_watched_write_sequence;
			m_watched_write_pending |= watched.read_on_host;
		});
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}
	return ReadGuestBytesForImage(vaddr, size);
}

std::pair<Buffer*, uint64_t> BufferCache::ReadGuestBytesForImage(uint64_t vaddr, uint64_t size) {
	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::FillGuestMemory(uint64_t vaddr, uint64_t size, uint32_t value,
                                  Common::GuestStorePath path) {
	if (!IsRegionGpuModified(vaddr, size)) {
		// What the write faults of the guest mapping would do, without taking one per page:
		// cached buffers and images of the range are invalidated and stop watching it.
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		const uint64_t pattern = value | (uint64_t {value} << 32u);
		Common::RecordLastGuestStore(path, vaddr, size, &pattern);
		return;
	}

	m_texture_cache.PrepareGpuBufferWrite(vaddr, size, TextureCache::BufferWriteExtent::Exact);
	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	dst->Fill(dst_offset, size, value);
}

void BufferCache::FillMetadataMemory(uint64_t vaddr, uint64_t size, uint32_t value) {
	if (vaddr == 0 || (vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 ||
	    size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: metadata fill range must be dword aligned\n");
	}
	LibKernel::Memory::SettleLabelAccess(vaddr, size);
	FillGuestMemory(vaddr, size, value, Common::GuestStorePath::HtileExpand);
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (!is_gds) {
		LibKernel::Memory::SettleLabelAccess(vaddr, size);
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	(void)m_texture_cache.ClearMetaByWrite(vaddr, size);
	FillGuestMemory(vaddr, size, value, Common::GuestStorePath::CpHostFill);
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if (dst_memory) {
		LibKernel::Memory::SettleLabelAccess(dst_vaddr, size);
	}
	if (src_memory) {
		LibKernel::Memory::SettleLabelAccess(src_vaddr, size);
	}
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range. It goes to the memory all the same: the image may
	// be left over from an earlier use of the memory, and the reader of the copy is then a guest
	// thread or a buffer binding, which never look at the image.
	const bool in_image = src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	                      m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size);
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		if (in_image) {
			// Only buffers created later take the guest bytes; the image holds the copy.
			InvalidateMemory(dst_vaddr, size, false);
			const Common::GuestStoreScope store_path(Common::GuestStorePath::CpHostCopy, src_vaddr);
			LibKernel::Memory::WriteBacking(dst_vaddr, reinterpret_cast<const void*>(src_vaddr),
			                                size);
			return;
		}
		// As FillBuffer: invalidate the destination instead of faulting on each of its pages.
		(void)m_scheduler.Context().InvalidateMemory(dst_vaddr, size);
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		Common::RecordLastGuestStore(Common::GuestStorePath::CpHostCopy, dst_vaddr, size,
		                             reinterpret_cast<const void*>(dst_vaddr), src_vaddr);
		return;
	}

	if (dst_memory && !in_image) {
		m_texture_cache.PrepareGpuBufferWrite(dst_vaddr, size,
		                                      TextureCache::BufferWriteExtent::Exact);
	}
	auto& command = m_scheduler.Current();
	if (dst_memory && !in_image) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

bool BufferCache::IsRegionInOneBuffer(uint64_t vaddr, uint64_t size) const {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	return owner != nullptr && *owner && m_slot_buffers[*owner].IsInBounds(vaddr, size);
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

uint64_t BufferCache::WatchedWriteSequence(uint64_t vaddr, uint64_t size) {
	uint64_t sequence = 0;
	bool     watched  = false;
	ForEachWatchedRange(vaddr, size, [&](const WatchedRange& range) {
		watched  = watched || (range.address == vaddr && range.size == size);
		sequence = std::max(sequence, range.sequence);
	});
	if (!watched) {
		// Sorted by address, so a write finds its watched ranges by a search.
		const auto position = std::upper_bound(
		    m_watched_ranges.begin(), m_watched_ranges.end(), vaddr,
		    [](uint64_t address, const WatchedRange& range) { return address < range.address; });
		m_watched_ranges.insert(position, {vaddr, size, 0u});
		m_watched_max_size = std::max(m_watched_max_size, size);
	}
	return sequence;
}

void BufferCache::NoteWatchedRead(uint64_t vaddr, uint64_t size, bool on_host) {
	ForEachWatchedRange(vaddr, size, [&](WatchedRange& watched) {
		if (watched.address == vaddr && watched.size == size) {
			watched.read_on_host = on_host;
		}
	});
}

void BufferCache::NoteHostWrite(uint64_t vaddr, uint64_t size) {
	ForEachWatchedRange(
	    vaddr, size, [&](WatchedRange& watched) { watched.sequence = ++m_watched_write_sequence; });
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Intersects(vaddr, size);
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

void BufferCache::ReadGpuDirtyBytes(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	const Common::GpuTiming::SyncScope sync_reason(Common::GpuTiming::SyncReason::WalkRead);
	// The dirty intervals of all ranges, each clipped to its range; overlapping ones (ranges that
	// overlap each other) are merged so no byte is read back twice.
	std::vector<std::pair<uint64_t, uint64_t>> dirty;
	for (const auto& [vaddr, size]: ranges) {
		if (size == 0) continue;
		m_gpu_modified_ranges.ForEachInRange(
		    vaddr, size, [&](uint64_t begin, uint64_t end) { dirty.emplace_back(begin, end); });
	}
	if (dirty.empty()) {
		return;
	}
	std::ranges::sort(dirty);
	size_t merged = 0;
	for (const auto& interval: dirty) {
		if (merged != 0 && interval.first <= dirty[merged - 1].second) {
			dirty[merged - 1].second = std::max(dirty[merged - 1].second, interval.second);
		} else {
			dirty[merged++] = interval;
		}
	}
	dirty.resize(merged);
	if (!GuestGpu::IsGpuThread()) {
		for (const auto& [begin, end]: dirty) {
			ReadMemory(begin, end - begin);
		}
		return;
	}
	// One batch: every interval's copy is recorded, then a single wait covers them all.
	std::vector<GuestReadback> requests;
	requests.reserve(dirty.size());
	for (const auto& [begin, end]: dirty) {
		requests.push_back({GuestReadback::Kind::Read, begin, end - begin,
		                    Common::GpuTiming::SyncReason::WalkRead, nullptr});
	}
	ServeGuestReadbacks(requests);
}

uint64_t BufferCache::RequestGpuDirtyBytes(std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	DrainPublished();
	uint64_t tick = 0;
	for (const auto& [vaddr, size]: ranges) {
		if (size == 0 || !m_gpu_modified_ranges.Intersects(vaddr, size)) {
			continue;
		}
		const auto end = vaddr + size;
		// The downloads take hot pages (TouchHotPages marks a bounded number per call).
		for (auto page = vaddr & ~(CACHING_PAGESIZE - 1u); page < end;
		     page += MaxHotTouchPages * CACHING_PAGESIZE) {
			TouchHotPages(page, std::min(end - page, MaxHotTouchPages * CACHING_PAGESIZE));
		}
		if (const auto submitted = SubmittedDownloadTick(vaddr, size); submitted != 0) {
			tick = std::max(tick, submitted);
			continue;
		}
		m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t last) {
			for (auto page = begin & ~(CACHING_PAGESIZE - 1u); page < last;
			     page += CACHING_PAGESIZE) {
				m_pending_async.Add(page, CACHING_PAGESIZE);
			}
		});
		tick = m_scheduler.CurrentTick();
	}
	return tick;
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::UploadConsumedUnbuffered(Buffer& buffer) {
	const auto begin = buffer.CpuAddress();
	const auto size  = buffer.Size();
	if (!m_consumed_unbuffered.Intersects(begin, size)) {
		return;
	}
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	m_consumed_unbuffered.ForEachInRange(begin, size, [&](uint64_t first, uint64_t last) {
		copies.emplace_back(total_size, buffer.Offset(first), last - first);
		total_size += last - first;
	});
	m_consumed_unbuffered.Subtract(begin, size);
	if (const auto source = UploadCopies(buffer, copies, total_size)) {
		RecordUpload(buffer, source, copies);
	}
}

bool BufferCache::ConsumeCpuModified(uint64_t vaddr, uint64_t size) {
	// Taking the CPU-modified state of the range also takes it from the buffers that hold the
	// range, so every page taken goes to its buffer: the guest's stores reach it instead of being
	// dropped with the state. Pages no buffer holds are remembered: a buffer created over them
	// later takes their guest bytes, which their state no longer reports.
	// The state is taken once. Other threads store meanwhile (the range can lie in memory the
	// guest reuses, named by an old descriptor), and a page taken in a second pass, after the
	// buffers were synchronized, would leave its buffer without the store and nothing to report
	// it.
	std::vector<GuestRange> taken;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, false,
	    [&](uint64_t address, uint64_t bytes) noexcept { taken.push_back({address, bytes}); },
	    []() noexcept {});
	std::vector<vk::BufferCopy> copies;
	for (const auto& range: taken) {
		auto unbuffered = range.address;
		ForEachBufferPart(range.address, range.End(),
		                  [&](BufferId id, uint64_t first, uint64_t last) {
			                  if (unbuffered < first) {
				                  m_consumed_unbuffered.Add(unbuffered, first - unbuffered);
			                  }
			                  unbuffered   = last;
			                  auto& buffer = m_slot_buffers[id];
			                  copies.clear();
			                  copies.emplace_back(0, buffer.Offset(first), last - first);
			                  if (const auto source = UploadCopies(buffer, copies, last - first)) {
				                  RecordUpload(buffer, source, copies);
			                  }
		                  });
		if (unbuffered < range.End()) {
			m_consumed_unbuffered.Add(unbuffered, range.End() - unbuffered);
		}
	}
	return !taken.empty();
}

void BufferCache::RunGarbageCollector() {
	ProbeBdaReaders();
	KeepAccessedBdaBuffers();
	const auto tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		UpdateGcMarks();
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	// Below the memory trigger a cached buffer costs nothing but memory, unless BDA accesses are in
	// use: then every guest store into its pages is synchronized into it at the next command
	// ordering point, and its pages are write-protected again, whether or not anything still reads
	// the buffer. Clean buffers no access has touched for the collection age are retired then too.
	if (m_total_used_memory < m_trigger_gc_memory && !m_bda_in_use) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t plain_age  = aggressive ? 80 : 160;
	const uint64_t age =
	    std::min<uint64_t>(m_bda_in_use ? std::min(plain_age, BdaCollectionAge) : plain_age, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges.Ranges(),
		                                           buffer.CpuAddress(), buffer.Size(),
		                                           "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (m_bda_in_use) {
			// Shaders may still use the buffer through the page table: they report it while it
			// is watched, and only a buffer nobody reported is evicted.
			if (buffer.bda_watch_tick == 0) {
				const bool watched    = IsBdaWatched(buffer);
				buffer.bda_watch_tick = tick + 1;
				m_directory.SetFlags(id.index, DirectoryBdaWatched, true);
				if (!watched) {
					WriteBdaEntries(buffer);
				}
				m_bda_watched.push_back(id);
				return ++retire_count == limit;
			}
			if (tick + 1 - buffer.bda_watch_tick < BdaWatchTicks) {
				return false;
			}
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			// No tracker page of the buffer is GPU-dirty: intervals left here were published
			// (DrainPublished drops them later) and must not outlive the buffer.
			m_gpu_modified_ranges.Subtract(buffer.CpuAddress(), buffer.Size());
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const Common::GpuTiming::SyncScope sync_reason(Common::GpuTiming::SyncReason::GarbageCollect);
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size()) ||
		    m_gpu_modified_ranges.Intersects(buffer.CpuAddress(), buffer.Size())) {
			// GPU-dirty bytes the download did not take (no tracker page claimed them). The
			// buffer stays registered and is collected at a later pass, when its pages are
			// clean, instead of ending the process.
			if (m_gc_deferred++ < 8) {
				LOGF("BufferCache: collection of 0x%016" PRIx64 " (0x%" PRIx64
				     " bytes) deferred: GPU-dirty bytes outside its dirty pages\n",
				     buffer.CpuAddress(), buffer.Size());
			}
			continue;
		}
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::NoteOpenWrite(Buffer& buffer, BufferId id) {
	if (!buffer.gpu_write_open) {
		buffer.gpu_write_open = true;
		m_open_writes.push_back(id);
	}
}

void BufferCache::NoteCommandBoundary() {
	if (m_open_writes.empty()) {
		return;
	}
	const auto tick = m_scheduler.CurrentTick();
	for (const auto id: m_open_writes) {
		// A slot freed and reused since is stamped late, which only makes a reader wait longer.
		auto& buffer          = m_slot_buffers[id];
		buffer.gpu_write_tick = tick;
		buffer.gpu_write_open = false;
	}
	m_open_writes.clear();
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size, bool at_ordering_point) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	std::lock_guard lock(m_bda_sync_mutex);
	m_bda_sync.Queue(begin, end - begin, at_ordering_point);
}

uint64_t BufferCache::BeginBdaStoreEpoch() {
	std::lock_guard lock(m_bda_sync_mutex);
	const auto      epoch = m_bda_sync.BeginStoreEpoch();
	m_bda_store_epoch.store(epoch, std::memory_order_release);
	return epoch;
}

void BufferCache::NoteBdaOrderingPoint(uint64_t epoch) {
	// The ordered epoch belongs to the GPU thread, which also takes (only guest stores queue
	// elsewhere).
	m_bda_sync.NoteOrderingPoint(epoch);
}

void BufferCache::TakeBdaSync(BdaSyncDue& due) {
	std::lock_guard lock(m_bda_sync_mutex);
	m_bda_sync.Take(due);
}

template <typename Func>
void BufferCache::ForEachBufferPart(uint64_t start, uint64_t finish, Func&& func) {
	// Buffers start and end at page boundaries and never overlap (CreateBuffer joins overlaps),
	// so the page table names the one buffer of a page: one lookup per buffer part, and a map
	// lookup only to skip a gap between buffers.
	for (auto address = start; address < finish;) {
		const auto* owner = address < PageTable::kAddressSpaceSize
		                        ? m_page_table.Find(address >> PageTable::kPageBits)
		                        : nullptr;
		if (owner != nullptr && *owner) {
			const auto& buffer = m_slot_buffers[*owner];
			const auto  last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
			func(*owner, address, last);
			address = last;
			continue;
		}
		const auto next = m_buffers.lower_bound(address);
		if (next == m_buffers.end() || next->first >= finish) {
			break;
		}
		address = next->first;
	}
}

void BufferCache::SynchronizeBda(const RangeSet& mapped, bool address_writes) {
	m_bda_in_use = true;
	// Take before walking: writes queued during synchronization remain pending.
	auto& due = m_bda_due;
	TakeBdaSync(due);
	auto& ranges  = m_bda_ranges;
	auto& owners  = m_bda_owners;
	auto& created = m_bda_created;
	ranges.clear();
	owners.clear();
	created.clear();
	// Lazy synchronization passes over the stores into buffers no shader is known to read through
	// the page table: they stay CPU-modified pages, which a binding uploads where it covers them,
	// and the buffer's first reported access queues (MarkBdaRead). A new buffer takes its guest
	// memory first (registration queued all of it), so an access nothing reported reads the
	// guest's bytes of that time at worst, never memory the buffer was allocated with. Work that
	// stores through the page table takes all of them first: a store passed over and uploaded
	// after the work would land over the work's stores, which no tracking records.
	const bool all  = !m_bda_lazy || address_writes;
	const auto part = [&](BufferId id, uint64_t first, uint64_t last) {
		auto& buffer = m_slot_buffers[id];
		if (!all && buffer.bda_use == BdaUse::Unread && !buffer.bda_new) {
			m_bda_passed.Add(first, last - first);
			return;
		}
		if (buffer.bda_new) {
			created.push_back(id);
		}
		ranges.push_back({first, last - first});
		owners.push_back(id);
	};
	// The due ranges come in address order, so a mapping usually holds several in a row.
	RangeSet::Cursor mapping;
	due.ForEach([&](uint64_t begin, uint64_t end) {
		mapped.ForEachInRange(begin, end - begin, mapping, [&](uint64_t start, uint64_t finish) {
			ForEachBufferPart(start, finish, part);
		});
	});
	due.Clear();
	if (address_writes && !m_bda_passed.Empty()) {
		RangeSet::Cursor passed_mapping;
		m_bda_passed.ForEach([&](uint64_t begin, uint64_t end) {
			mapped.ForEachInRange(
			    begin, end - begin, passed_mapping,
			    [&](uint64_t start, uint64_t finish) { ForEachBufferPart(start, finish, part); });
		});
		m_bda_passed.Clear();
	}
	for (const auto id: created) {
		m_slot_buffers[id].bda_new = false;
	}
	if (ranges.empty()) {
		return;
	}
	// One protection change per tracking region for all the written pages (they are typically
	// many small ranges: the guest's writes since the last synchronization), then one upload
	// per buffer. Each upload is recorded before the next one takes staging memory: when the
	// staging ring wraps, it submits the recorded commands and waits for them, and takes every
	// byte they do not read for free. An upload not recorded by then would copy the bytes of a
	// later one into its buffer.
	auto& copies      = m_bda_copies;
	auto& copy_owners = m_bda_copy_owners;
	copies.clear();
	copy_owners.clear();
	m_memory_tracker.ForEachUploadRanges(
	    ranges,
	    [&](size_t index, uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(0, m_slot_buffers[owners[index]].Offset(address), bytes);
		    copy_owners.push_back(index);
	    },
	    [&]() noexcept {
		    for (size_t first = 0; first < copies.size();) {
			    const auto id    = owners[copy_owners[first]];
			    size_t     last  = first;
			    uint64_t   total = 0;
			    for (; last < copies.size() && owners[copy_owners[last]] == id; last++) {
				    copies[last].srcOffset = total;
				    total += copies[last].size;
			    }
			    auto&      buffer = m_slot_buffers[id];
			    const auto upload = std::span {copies}.subspan(first, last - first);
			    if (const auto source = UploadCopies(buffer, upload, total)) {
				    RecordUpload(buffer, source, upload);
			    }
			    first = last;
		    }
	    });
}

} // namespace Libs::Graphics
