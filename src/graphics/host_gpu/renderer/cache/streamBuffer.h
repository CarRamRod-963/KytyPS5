#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/host_gpu/memoryReclaim.h"
#include "graphics/host_gpu/memoryPriority.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

VK_DEFINE_HANDLE(VmaAllocation)

namespace Libs::Graphics {

class CommandBuffer;
class CommandScheduler;
struct StreamBufferTestAccess;
struct GraphicContext;

enum class MemoryUsage : uint8_t {
	DeviceLocal,
	Upload,
	Download,
	Stream,
};

inline constexpr vk::BufferUsageFlags ReadFlags =
    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eUniformBuffer |
    vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
    vk::BufferUsageFlagBits::eIndirectBuffer;

inline constexpr vk::BufferUsageFlags AllFlags =
    ReadFlags | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer;

// How shaders use a cached guest buffer through the BDA page table (addresses, GPU-selected V#s,
// BVH nodes), as far as the buffer cache knows. It matters only with lazy BDA synchronization
// (BufferCache::SetLazyBdaSync):
//   Unread  no such access is known. The buffer's entries are watched (BufferCache::BdaWatchBit)
//           and the guest's stores reach it when a range of it is bound, or at the first
//           command ordering point after a reported access.
//   Read    shaders read it: the guest's stores reach it at every command ordering point.
//   Probed  Read, and watched again for a while to find out whether shaders still read it.
enum class BdaUse : uint8_t { Unread, Read, Probed };

class Buffer {
public:
	// Where a game buffer that replaces another one goes, to empty the memory block that one
	// shares (BufferCache::MoveBuffer).
	enum class Placement : uint8_t { Any, ExistingBlock, OwnMemory };

	// A host-readable device buffer is placed in device-local memory the host can map (resizable
	// BAR) when the device has such memory and budget for it, and stays persistently mapped; it
	// falls back to ordinary device-local memory otherwise (IsHostReadable() tells which).
	// With a `placement` other than Any it goes there, in memory of the asked kind, or the buffer
	// is left without a handle, whatever `rule` says.
	Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
	       uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size,
	       bool host_readable = false, MemoryReclaim::Rule rule = MemoryReclaim::Rule::Any,
	       Placement placement = Placement::Any);
	~Buffer();
	KYTY_CLASS_NO_COPY(Buffer);

	[[nodiscard]] vk::Buffer         Handle() const noexcept { return m_buffer; }
	[[nodiscard]] uint64_t           Size() const noexcept { return m_size; }
	[[nodiscard]] std::span<uint8_t> Mapped() const noexcept { return m_mapped; }
	[[nodiscard]] bool               IsCoherent() const noexcept { return m_coherent; }
	// A device-local buffer the host can read in place (see the constructor).
	[[nodiscard]] bool IsHostReadable() const noexcept {
		return m_usage == MemoryUsage::DeviceLocal && !m_mapped.empty();
	}
	// Copies `size` bytes at `offset` of a host-readable buffer into `destination`. The caller
	// waited for the GPU writes it reads. Device memory read through the mapping is uncached and
	// write-combined: streaming loads read it ~30x faster than ordinary loads.
	void ReadMapped(uint64_t offset, uint64_t size, void* destination) const;
	[[nodiscard]] MemoryUsage        Usage() const noexcept { return m_usage; }
	[[nodiscard]] uint64_t           CpuAddress() const noexcept { return m_cpu_address; }
	// What a lost-device report calls the buffer when a fault address lies in it
	// (GraphicContext::device_addresses); a string with static storage.
	void                             SetFaultLabel(const char* label);
	[[nodiscard]] vk::DeviceAddress  BufferDeviceAddress() const noexcept {
		EXIT_IF(m_device_address == 0);
		return m_device_address;
	}
	// The device-memory block the buffer shares with other game buffers; 0 without one (memory of
	// its own, system memory, or not a game buffer).
	[[nodiscard]] uint64_t           MemoryBlock() const noexcept { return m_memory_block; }
	[[nodiscard]] uint64_t           MemoryBlockSize() const noexcept { return m_memory_block_size; }
	[[nodiscard]] uint32_t           MemoryType() const noexcept { return m_memory_type; }
	[[nodiscard]] uint64_t           Offset(uint64_t address) const noexcept {
		return address - m_cpu_address;
	}
	[[nodiscard]] bool IsInBounds(uint64_t address, uint64_t size) const noexcept {
		return address >= m_cpu_address && size <= Size() &&
		       address - m_cpu_address <= Size() - size;
	}
	void               IncreaseStreamScore(int score) noexcept { stream_score += score; }
	[[nodiscard]] int  StreamScore() const noexcept { return stream_score; }
	void               Flush(uint64_t offset, uint64_t size);
	void               Invalidate(uint64_t offset, uint64_t size);
	void CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
	              uint64_t destination_offset, uint64_t size);
	void Fill(uint64_t offset, uint64_t size, uint32_t value);

	// BufferCache state lives directly on the resource.
	bool   is_deleted   = false;
	int    stream_score = 0;
	size_t lru_id       = 0;
	// The garbage-collector tick (plus one) since which shaders report their accesses to the
	// buffer's pages (BufferCache::BdaWatchBit), or 0.
	uint64_t bda_watch_tick = 0;
	// The scheduler tick whose commands wrote the buffer's page table entries (registration).
	uint64_t registered_tick = 0;
	// Whether the entries written at registration carried BdaWatchBit (BufferCache::NoteBdaAccess).
	bool registered_watched = false;
	// Whether shaders read the buffer through the page table (BdaUse), and the garbage-collector
	// tick of the latest evidence or of the probation's start.
	BdaUse   bda_use      = BdaUse::Unread;
	uint64_t bda_use_tick = 0;
	// The buffer has not taken the guest memory it was created over yet: its first BDA
	// synchronization uploads it whatever bda_use says (BufferCache::SynchronizeBda).
	bool bda_new = true;
	// The scheduler tick that holds the latest GPU write of the buffer, valid while no write is
	// open (marked by a command still being prepared; BufferCache::NoteCommandBoundary).
	uint64_t gpu_write_tick = 0;
	bool     gpu_write_open = false;

private:
	// Copies the `size` bytes of one 16-byte word of the mapping for ReadMapped.
	void ReadMappedEdge(const uint8_t* source, uint64_t size, uint8_t* target) const;

protected:
	// Takes `handle`, a buffer without memory (sparse binding) that the derived class binds.
	Buffer(GraphicContext& graphics, CommandScheduler& scheduler, vk::Buffer handle, uint64_t size);
	// Destroys the handle before the derived class frees memory bound to it.
	void DestroyHandle();

	[[nodiscard]] GraphicContext&   Graphics() const noexcept { return *m_graphics; }
	[[nodiscard]] CommandScheduler& Scheduler() const noexcept { return *m_scheduler; }

private:
	[[nodiscard]] vk::BufferMemoryBarrier Barrier(uint64_t offset, uint64_t size,
	                                              vk::AccessFlags source,
	                                              vk::AccessFlags destination) const;

	GraphicContext*               m_graphics    = nullptr;
	CommandScheduler*             m_scheduler   = nullptr;
	MemoryUsage                   m_usage       = MemoryUsage::DeviceLocal;
	uint64_t                      m_cpu_address = 0;
	vk::DeviceAddress             m_device_address = 0;
	vk::Buffer                    m_buffer     = nullptr;
	VmaAllocation                 m_allocation = nullptr;
	MemoryPriority::Object*       m_memory         = nullptr;
	uint64_t                      m_memory_block      = 0;
	uint64_t                      m_memory_block_size = 0;
	uint32_t                      m_memory_type       = 0;
	uint64_t                      m_size;
	uint32_t                      m_directory_handle = UINT32_MAX;
	bool                          m_coherent = false;
	bool                          m_host_placed = false; // Device memory had no room for it.
	std::span<uint8_t>            m_mapped;
};

// A device buffer whose memory is bound page by page when a range is first used (sparse
// residency): a large table of which only a few pages are ever written costs only those pages.
// Pages without memory read as zeros and drop writes (residencyNonResidentStrict), and a page
// gets memory zeroed before it is bound, so the buffer reads as if it were zero-filled whole.
// Pages stay bound until the buffer is destroyed. Single-threaded, like the rest of the cache.
//
// Nothing waits on the host: a chunk of pages is zeroed by a fill submitted on the queue ahead
// of its use, a bind waits on the queue for that fill, and the scheduler's next submission waits
// for the bind. Fills and binds signal two timelines of their own, each operation after the
// previous one of its kind: queue operations may complete out of order, so on one shared
// timeline a bind of already zeroed pages could satisfy the wait of a later bind for a fill that
// has not run yet. Commands recorded before the bind and submitted after it may see the new
// pages too, which read zero as unbound pages do (in-flight commands of earlier submissions
// read a page while its binding changes, which Vulkan leaves undefined; NVIDIA reads zero).
class SparseBuffer final: public Buffer {
public:
	// Whether the device can create one (GraphicContext::sparse_buffer_residency_enabled).
	[[nodiscard]] static bool Supported(const GraphicContext& graphics) noexcept;

	SparseBuffer(GraphicContext& graphics, CommandScheduler& scheduler, vk::BufferUsageFlags flags,
	             uint64_t size);
	~SparseBuffer();
	KYTY_CLASS_NO_COPY(SparseBuffer);

	// Binds zeroed memory to every page of the range that has none, for the commands of the
	// scheduler's next submission on.
	void                   MakeResident(uint64_t offset, uint64_t size);
	[[nodiscard]] bool     IsResident(uint64_t offset) const;
	[[nodiscard]] uint64_t PageSize() const noexcept { return m_page_size; }
	[[nodiscard]] uint64_t ResidentBytes() const noexcept { return m_resident_pages * m_page_size; }
	// Device memory held: bound pages and the zeroed pages kept ready for the next binds.
	[[nodiscard]] uint64_t AllocatedBytes() const noexcept {
		return m_chunks.size() * ChunkPages * m_page_size;
	}
	// The timeline the binds signal (the scheduler's next submission waits on it) and the value
	// of the latest bind.
	[[nodiscard]] vk::Semaphore BindTimeline() const noexcept { return m_timeline; }
	[[nodiscard]] uint64_t      LastBindValue() const noexcept { return m_timeline_value; }
	// The timeline the fills that zero chunks signal and the value of the latest fill.
	[[nodiscard]] vk::Semaphore FillTimeline() const noexcept { return m_fill_timeline; }
	[[nodiscard]] uint64_t      LastFillValue() const noexcept { return m_fill_value; }
	// The semaphores and values the latest bind waited for.
	using BindWaits = std::array<std::pair<vk::Semaphore, uint64_t>, 2>;
	[[nodiscard]] const BindWaits& LastBindWaits() const noexcept { return m_last_bind_waits; }
	// Zeroed pages not bound yet.
	[[nodiscard]] uint64_t FreePages() const noexcept {
		return m_chunks.size() * ChunkPages - m_resident_pages;
	}

private:
	// Pages are zeroed in chunks, one GPU fill each, ahead of their use.
	static constexpr uint32_t ChunkPages = 32;
	// Free zeroed pages below which the next chunk is zeroed.
	static constexpr uint32_t ReservePages = 8;

	struct Chunk {
		VmaAllocation           allocation    = nullptr;
		MemoryPriority::Object* memory        = nullptr;
		vk::DeviceMemory        device_memory = nullptr;
		uint64_t                memory_offset = 0;
		uint32_t                used_pages    = 0;
		// The fill timeline's value the fill that zeroes the chunk signals.
		uint64_t zeroed_value = 0;
		// The fill's objects, until the fill completed.
		vk::Buffer        fill_buffer  = nullptr;
		vk::CommandBuffer fill_command = nullptr;
		vk::Fence         fill_fence   = nullptr;
	};

	void AllocateChunk();
	// Releases the objects of completed fills (all of them, waiting, with `wait`).
	void ReleaseFills(bool wait);

	uint64_t           m_page_size        = 0;
	uint32_t           m_memory_type_bits = 0;
	uint64_t           m_resident_pages   = 0;
	std::vector<bool>  m_resident;
	std::vector<Chunk> m_chunks;
	vk::CommandPool    m_command_pool   = nullptr;
	// Binds signal m_timeline, each after the previous one (the scheduler waits on it); the
	// fills that zero chunks signal m_fill_timeline, each after the previous one.
	vk::Semaphore      m_timeline       = nullptr;
	uint64_t           m_timeline_value = 0;
	vk::Semaphore      m_fill_timeline  = nullptr;
	uint64_t           m_fill_value     = 0;
	uint64_t           m_binds          = 0;
	BindWaits          m_last_bind_waits {};
};

class StreamBuffer final: public Buffer {
public:
	// A committed download range, in a buffer of its own when the ring cannot hold it. `owner`
	// keeps that buffer alive until the host reads it.
	struct Download {
		Buffer*                 buffer;
		uint8_t*                mapped;
		uint64_t                offset;
		std::unique_ptr<Buffer> owner;
	};

	StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
	             uint64_t size);

	[[nodiscard]] std::pair<uint8_t*, uint64_t> Map(uint64_t size, uint64_t alignment = 0,
	                                                bool allow_wait = true);
	void                                        Commit();
	// Without memory for a download larger than the ring, `mapped` is null unless `rule` is Any.
	[[nodiscard]] Download MapDownload(uint64_t size, uint64_t alignment,
	                                   MemoryReclaim::Rule rule = MemoryReclaim::Rule::Any);
	[[nodiscard]] uint64_t Copy(const void* source, uint64_t size, uint64_t alignment = 0);
	// Bytes the ring has moved past; a wrap skips the rest of the lap.
	[[nodiscard]] uint64_t Position() const noexcept { return m_lap_start + m_offset; }

private:
	friend struct StreamBufferTestAccess;

	struct Watch {
		uint64_t tick        = 0;
		uint64_t upper_bound = 0;
	};

	[[nodiscard]] static bool NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
	                                               uint64_t& alignment);
	[[nodiscard]] bool        WaitPendingOperations(const std::vector<Watch>& watches,
	                                                std::optional<size_t>     invalidation_mark,
	                                                uint64_t requested_upper_bound, bool allow_wait,
	                                                size_t& wait_cursor, uint64_t& wait_bound);

	uint64_t              m_lap_start   = 0;
	uint64_t              m_offset      = 0;
	uint64_t              m_mapped_size = 0;
	std::vector<Watch>    m_current_watches;
	size_t                m_current_watch_cursor = 0;
	std::optional<size_t> m_invalidation_mark;
	std::vector<Watch>    m_previous_watches;
	size_t                m_wait_cursor = 0;
	uint64_t              m_wait_bound  = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_
