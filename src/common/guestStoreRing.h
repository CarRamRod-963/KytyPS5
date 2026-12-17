#ifndef KYTY_COMMON_GUEST_STORE_RING_H_
#define KYTY_COMMON_GUEST_STORE_RING_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace Common {

// Why the emulator stored bytes into guest memory on its own: the guest did not ask for this store
// at this moment (a readback, a write-back, a label landing late, published metadata keys, ...).
enum class GuestStorePath : uint8_t {
	Backing,              // a backing write without a more specific path
	BufferReadback,       // GPU-written buffer bytes read back (fault, walk, CP or store reads)
	InPlaceReadback,      // the same, read from host-visible device memory
	GuestThreadReadback,  // the same, copied by the guest thread that waited for it
	AsyncReadback,        // a hot page's download published when its submission completed
	ImageWriteBack,       // a GPU-written image copied back into its memory
	MetadataClearPublish, // expanded color-metadata keys of an applied fast clear
	DccConstantPublish,   // expanded keys of a decompressed constant DCC slice
	Label,                // an end-of-pipe label or counter stored at completion
	GpuThreadLabel,       // the same, stored by the GPU thread it was handed to
	ElidedLabel,          // a label whose store an earlier read had elided
	OcclusionCounters,    // z-pass counters of an occlusion query dump
	// Outputs of HLE functions the guest asked for (they may land long after the call, on another
	// thread, or in memory the guest has reused meanwhile).
	FileRead,          // bytes a file read copied into the guest buffer
	AjmOutput,         // samples an AJM decode wrote into the guest's output buffers
	AvPlayerFrame,     // a video or audio frame AvPlayer wrote into its guest buffer
	VideoDecoderFrame, // a picture VideoDec2/Vdecsw wrote into the guest's frame buffer
	Ngs2Output,        // a render buffer NGS2 filled
	AmprFileRead,      // bytes an APR/AMPR read command copied from a file
	// Memory the emulator cleared on its own.
	FlexibleZeroFill, // reused flexible memory cleared before it was mapped again
	ThreadStackFill,  // the stack of a new guest thread cleared
	// The paths below are recorded in the last-write table (GuestStoreLastWrites) only: they are
	// too frequent for the ring. Structures HLE functions fill at the guest's request:
	AjmResult,        // an AJM job's result or sideband structure
	AjmBatchJob,      // a job AJM appended to the guest's batch buffer
	Ngs2VoiceState,   // a voice state NGS2 copied out
	VideoDecoderInfo, // picture information VideoDec2/Vdecsw wrote
	AmprWrite,        // a value an APR/AMPR command wrote
	// Stores of command-processor packets and the GPU thread's CPU work for them:
	CpWriteData,      // WRITE_DATA
	CpHostFill,       // a DMA fill done on the CPU (nothing cached the range)
	CpHostCopy,       // a DMA copy done on the CPU (nothing cached either range)
	CpReferenceClock, // COPY_DATA of the reference clock
	CpSemaphore,      // a memory semaphore signal or wait
	CpLodStats,       // a mip statistics report
	CpEventResults,   // event results (always-visible occlusion counters)
	CpGdsRead,        // GDS words a RELEASE_MEM copied
	CpDccRetile,      // DCC keys retiled on the CPU in place of a dispatch
	HtileExpand,      // the HTile of a natively drawn depth target written as expanded
	Count,
};

inline const char* GuestStorePathName(GuestStorePath path) {
	switch (path) {
		case GuestStorePath::Backing: return "backing write";
		case GuestStorePath::BufferReadback: return "buffer readback";
		case GuestStorePath::InPlaceReadback: return "in-place readback";
		case GuestStorePath::GuestThreadReadback: return "guest-thread readback";
		case GuestStorePath::AsyncReadback: return "async readback";
		case GuestStorePath::ImageWriteBack: return "image write-back";
		case GuestStorePath::MetadataClearPublish: return "metadata clear publish";
		case GuestStorePath::DccConstantPublish: return "DCC constant publish";
		case GuestStorePath::Label: return "label";
		case GuestStorePath::GpuThreadLabel: return "GPU-thread label";
		case GuestStorePath::ElidedLabel: return "elided label";
		case GuestStorePath::OcclusionCounters: return "occlusion counters";
		case GuestStorePath::FileRead: return "file read";
		case GuestStorePath::AjmOutput: return "AJM decode output";
		case GuestStorePath::AvPlayerFrame: return "AvPlayer frame";
		case GuestStorePath::VideoDecoderFrame: return "video decoder frame";
		case GuestStorePath::Ngs2Output: return "NGS2 render output";
		case GuestStorePath::AjmResult: return "AJM result";
		case GuestStorePath::AjmBatchJob: return "AJM batch job";
		case GuestStorePath::Ngs2VoiceState: return "NGS2 voice state";
		case GuestStorePath::VideoDecoderInfo: return "video decoder picture info";
		case GuestStorePath::AmprWrite: return "APR/AMPR write";
		case GuestStorePath::AmprFileRead: return "APR/AMPR file read";
		case GuestStorePath::FlexibleZeroFill: return "flexible memory zero fill";
		case GuestStorePath::ThreadStackFill: return "thread stack fill";
		case GuestStorePath::CpWriteData: return "CP write data";
		case GuestStorePath::CpHostFill: return "CP host fill";
		case GuestStorePath::CpHostCopy: return "CP host copy";
		case GuestStorePath::CpReferenceClock: return "CP reference clock";
		case GuestStorePath::CpSemaphore: return "CP memory semaphore";
		case GuestStorePath::CpLodStats: return "CP mip statistics";
		case GuestStorePath::CpEventResults: return "CP event results";
		case GuestStorePath::CpGdsRead: return "CP GDS read";
		case GuestStorePath::CpDccRetile: return "CP DCC retile";
		case GuestStorePath::HtileExpand: return "HTile expand";
		case GuestStorePath::Count: break;
	}
	return "?";
}

// What a store's source address (GuestStore::source) names: the buffer or the image whose bytes
// it copied, or nothing for paths without one.
inline const char* GuestStoreSourceName(GuestStorePath path) {
	switch (path) {
		case GuestStorePath::BufferReadback:
		case GuestStorePath::InPlaceReadback:
		case GuestStorePath::GuestThreadReadback:
		case GuestStorePath::AsyncReadback: return "buffer";
		case GuestStorePath::ImageWriteBack:
		case GuestStorePath::MetadataClearPublish:
		case GuestStorePath::DccConstantPublish: return "image";
		default: break;
	}
	return "source";
}

// One store, as a fault report reads it back.
struct GuestStore {
	uint64_t       sequence = 0; // 1 for the first store recorded
	uint64_t       tsc      = 0; // time stamp counter when it was recorded
	uint64_t       address  = 0;
	uint64_t       size     = 0;
	uint64_t       first    = 0; // the first (up to) 8 bytes stored, little-endian
	uint64_t       source   = 0; // guest address of the buffer or image it came from, or 0
	uint32_t       thread   = 0; // host thread id
	GuestStorePath path     = GuestStorePath::Backing;
};

// The last Capacity stores the emulator made into guest memory without the guest asking for them
// at that moment. A fatal guest fault report prints the ones near the faulting data, so a crash
// over bytes the emulator wrote names the writer. Recording is one relaxed fetch_add and a few
// relaxed stores into the slot it picks: no lock, no allocation. A reader (the fault report)
// takes a slot only when its sequence number is the same before and after the copy.
class GuestStoreRing {
public:
	static constexpr size_t Capacity = 4096;

	// Returns the store's sequence number.
	uint64_t Record(GuestStorePath path, uint64_t address, uint64_t size, const void* data,
	                uint32_t thread, uint64_t tsc, uint64_t source = 0) noexcept {
		const auto sequence = m_next.fetch_add(1, std::memory_order_relaxed) + 1;
		auto&      slot     = m_slots[sequence % Capacity];
		uint64_t   first    = 0;
		if (data != nullptr) {
			std::memcpy(&first, data, size < sizeof(first) ? size : sizeof(first));
		}
		// 0 marks the slot as being written; a reader skips it.
		slot.sequence.store(0, std::memory_order_relaxed);
		std::atomic_signal_fence(std::memory_order_seq_cst);
		slot.tsc.store(tsc, std::memory_order_relaxed);
		slot.address.store(address, std::memory_order_relaxed);
		slot.size.store(size, std::memory_order_relaxed);
		slot.first.store(first, std::memory_order_relaxed);
		slot.source.store(source, std::memory_order_relaxed);
		slot.info.store(uint64_t {thread} | (uint64_t {static_cast<uint8_t>(path)} << 32u),
		                std::memory_order_relaxed);
		slot.sequence.store(sequence, std::memory_order_release);
		return sequence;
	}

	// Stores recorded since the start.
	[[nodiscard]] uint64_t Count() const { return m_next.load(std::memory_order_acquire); }

	// Copies the kept stores, oldest first, into out (at most out_size) and returns how many. A
	// store being written meanwhile, or overwritten by a newer one, is left out.
	size_t Snapshot(GuestStore* out, size_t out_size) const {
		const auto newest = Count();
		const auto kept   = newest < Capacity ? newest : Capacity;
		size_t     count  = 0;
		for (uint64_t sequence = newest - kept + 1; sequence <= newest && count < out_size;
		     sequence++) {
			const auto& slot = m_slots[sequence % Capacity];
			if (slot.sequence.load(std::memory_order_acquire) != sequence) {
				continue;
			}
			GuestStore store;
			store.sequence  = sequence;
			store.tsc       = slot.tsc.load(std::memory_order_relaxed);
			store.address   = slot.address.load(std::memory_order_relaxed);
			store.size      = slot.size.load(std::memory_order_relaxed);
			store.first     = slot.first.load(std::memory_order_relaxed);
			store.source    = slot.source.load(std::memory_order_relaxed);
			const auto info = slot.info.load(std::memory_order_relaxed);
			store.thread    = static_cast<uint32_t>(info);
			const auto path = static_cast<uint8_t>(info >> 32u);
			store.path      = path < static_cast<uint8_t>(GuestStorePath::Count)
			                      ? static_cast<GuestStorePath>(path)
			                      : GuestStorePath::Backing;
			std::atomic_thread_fence(std::memory_order_acquire);
			if (slot.sequence.load(std::memory_order_relaxed) != sequence) {
				continue;
			}
			out[count++] = store;
		}
		return count;
	}

private:
	struct Slot {
		std::atomic<uint64_t> sequence {0};
		std::atomic<uint64_t> tsc {0};
		std::atomic<uint64_t> address {0};
		std::atomic<uint64_t> size {0};
		std::atomic<uint64_t> first {0};
		std::atomic<uint64_t> source {0};
		std::atomic<uint64_t> info {0}; // thread | path << 32
	};
	// Writers on different cores take the counter and then different slots.
	alignas(64) std::atomic<uint64_t> m_next {0};
	alignas(64) std::array<Slot, Capacity> m_slots {};
};

// Whether [address, address + size) and [begin, end) share a byte.
inline bool GuestStoreOverlaps(const GuestStore& store, uint64_t begin, uint64_t end) {
	const auto store_end = store.address + store.size;
	return store.address < end && begin < (store.size == 0 ? store.address + 1 : store_end);
}

// The last store into one granule, as a fault report reads it back.
struct GuestStoreLast {
	uint64_t       granule  = 0; // address >> GuestStoreLastWrites::GranuleBits of the slot's owner
	uint64_t       tsc      = 0; // time stamp counter when it was recorded
	uint64_t       sequence = 0; // its number in the ring, 0 for stores only this table records
	uint64_t       address  = 0; // the whole store, which may span several granules
	uint64_t       size     = 0;
	uint64_t       first    = 0;
	uint64_t       source   = 0;
	uint32_t       thread   = 0;
	GuestStorePath path     = GuestStorePath::Backing;
};

// What the table knows about a granule.
enum class GuestStoreLastState : uint8_t {
	None,  // no store since the start reached the granule's slot
	Store, // the slot holds the granule's last store
	Other, // the slot holds a later store into another granule: none into this one since then
	Busy,  // the slot was being written all the time it was read
};

// The last store the emulator made into each 64 KiB granule of guest memory since the start, kept
// for as long as the process runs, unlike the ring's last Capacity stores. A fatal guest fault
// report reads the granules around the faulting data: a store there names its writer, an empty
// slot proves no emulator store reached that memory.
//
// Slots are direct-mapped. Granules of one 4 GiB window take consecutive slots, and the windows
// are rotated against each other so the same offset in two windows rarely shares a slot. A slot
// keeps its granule, so a store into another granule that shares it is told apart (Other).
// Recording takes each slot of the store's granules with one compare-exchange and a few relaxed
// stores: no lock, no allocation. Two writers of one slot take turns (a short spin); a store that
// cannot take its slot after MaxAttempts tries is counted in Dropped(). A reader takes a slot only
// when its version is the same before and after the copy.
class GuestStoreLastWrites {
public:
	static constexpr uint32_t GranuleBits = 16;
	static constexpr uint64_t GranuleSize = uint64_t {1} << GranuleBits;
	static constexpr size_t   Slots       = 65536;

	static size_t SlotOf(uint64_t granule) {
		return static_cast<size_t>((granule + (granule >> 16u) * 0x9e3779b9ull) & (Slots - 1));
	}

	void Record(GuestStorePath path, uint64_t sequence, uint64_t address, uint64_t size,
	            const void* data, uint32_t thread, uint64_t tsc, uint64_t source = 0) noexcept {
		uint64_t first = 0;
		if (data != nullptr) {
			std::memcpy(&first, data, size < sizeof(first) ? size : sizeof(first));
		}
		const uint64_t last_byte = size == 0                    ? address
		                           : size - 1 > ~0ull - address ? ~0ull
		                                                        : address + (size - 1);
		const uint64_t granule   = address >> GranuleBits;
		const uint64_t granules  = (last_byte >> GranuleBits) - granule + 1;
		const uint64_t count     = granules < Slots ? granules : Slots;
		const uint64_t version   = (tsc & ~Busy) == 0 ? 1 : tsc & ~Busy;
		const uint64_t info = uint64_t {thread} | (uint64_t {static_cast<uint8_t>(path)} << 32u);
		for (uint64_t i = 0; i < count; i++) {
			Write(granule + i, version, sequence, address, size, first, source, info);
		}
	}

	// The slot of the granule holding `address`.
	GuestStoreLastState Read(uint64_t address, GuestStoreLast* out) const {
		const uint64_t granule = address >> GranuleBits;
		const auto&    slot    = m_slots[SlotOf(granule)];
		for (uint32_t attempt = 0; attempt < MaxAttempts; attempt++) {
			const auto version = slot.version.load(std::memory_order_acquire);
			if (version == 0) {
				return GuestStoreLastState::None;
			}
			if ((version & Busy) != 0) {
				continue;
			}
			GuestStoreLast entry;
			entry.granule   = slot.granule.load(std::memory_order_relaxed);
			entry.sequence  = slot.sequence.load(std::memory_order_relaxed);
			entry.address   = slot.address.load(std::memory_order_relaxed);
			entry.size      = slot.size.load(std::memory_order_relaxed);
			entry.first     = slot.first.load(std::memory_order_relaxed);
			entry.source    = slot.source.load(std::memory_order_relaxed);
			const auto info = slot.info.load(std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_acquire);
			if (slot.version.load(std::memory_order_relaxed) != version) {
				continue;
			}
			entry.tsc       = version;
			entry.thread    = static_cast<uint32_t>(info);
			const auto path = static_cast<uint8_t>(info >> 32u);
			entry.path      = path < static_cast<uint8_t>(GuestStorePath::Count)
			                      ? static_cast<GuestStorePath>(path)
			                      : GuestStorePath::Backing;
			*out            = entry;
			return entry.granule == granule ? GuestStoreLastState::Store
			                                : GuestStoreLastState::Other;
		}
		return GuestStoreLastState::Busy;
	}

	// Granule writes given up because their slot stayed busy.
	[[nodiscard]] uint64_t Dropped() const { return m_dropped.load(std::memory_order_relaxed); }

private:
	static constexpr uint64_t Busy        = uint64_t {1} << 63u;
	static constexpr uint32_t MaxAttempts = 1024;

	struct alignas(64) Slot {
		std::atomic<uint64_t> version {0}; // time stamp of the store, Busy while written, 0 empty
		std::atomic<uint64_t> granule {0};
		std::atomic<uint64_t> sequence {0};
		std::atomic<uint64_t> address {0};
		std::atomic<uint64_t> size {0};
		std::atomic<uint64_t> first {0};
		std::atomic<uint64_t> source {0};
		std::atomic<uint64_t> info {0}; // thread | path << 32
	};

	void Write(uint64_t granule, uint64_t version, uint64_t sequence, uint64_t address,
	           uint64_t size, uint64_t first, uint64_t source, uint64_t info) noexcept {
		auto& slot = m_slots[SlotOf(granule)];
		for (uint32_t attempt = 0;; attempt++) {
			auto current = slot.version.load(std::memory_order_relaxed);
			if ((current & Busy) == 0) {
				// A later store into the same granule finished first: it stays.
				if (current > version && slot.granule.load(std::memory_order_relaxed) == granule) {
					return;
				}
				if (slot.version.compare_exchange_weak(current, current | Busy,
				                                       std::memory_order_acquire,
				                                       std::memory_order_relaxed)) {
					break;
				}
			}
			if (attempt + 1 >= MaxAttempts) {
				m_dropped.fetch_add(1, std::memory_order_relaxed);
				return;
			}
		}
		std::atomic_thread_fence(std::memory_order_release);
		slot.granule.store(granule, std::memory_order_relaxed);
		slot.sequence.store(sequence, std::memory_order_relaxed);
		slot.address.store(address, std::memory_order_relaxed);
		slot.size.store(size, std::memory_order_relaxed);
		slot.first.store(first, std::memory_order_relaxed);
		slot.source.store(source, std::memory_order_relaxed);
		slot.info.store(info, std::memory_order_relaxed);
		slot.version.store(version, std::memory_order_release);
	}

	std::array<Slot, Slots> m_slots {};
	std::atomic<uint64_t>   m_dropped {0};
};

// The process's ring and the path the calling thread's backing writes are recorded under.
GuestStoreRing& GuestStores();
GuestStorePath  CurrentGuestStorePath();

GuestStoreLastWrites& LastGuestStores();

// Records a store of the calling thread under the path and source its scope names (or `path`
// and `source` when given), in the ring and in the last-write table.
void RecordGuestStore(uint64_t address, uint64_t size, const void* data);
void RecordGuestStore(GuestStorePath path, uint64_t address, uint64_t size, const void* data,
                      uint64_t source = 0);
// Records a store in the last-write table only (stores too frequent for the ring).
void RecordLastGuestStore(GuestStorePath path, uint64_t address, uint64_t size, const void* data,
                          uint64_t source = 0);

// Names the path of the backing writes the calling thread makes while it is alive, and the guest
// address of the buffer or image whose bytes they copy (0 when there is none).
class GuestStoreScope {
public:
	explicit GuestStoreScope(GuestStorePath path, uint64_t source = 0);
	~GuestStoreScope();
	GuestStoreScope(const GuestStoreScope&)            = delete;
	GuestStoreScope& operator=(const GuestStoreScope&) = delete;

private:
	GuestStorePath m_previous;
	uint64_t       m_previous_source;
};

// The time stamp counter and how many of its ticks pass per microsecond (measured between the
// first use and the call).
uint64_t GuestStoreClock();
uint64_t GuestStoreClockTicksPerUs();

} // namespace Common

#endif /* KYTY_COMMON_GUEST_STORE_RING_H_ */
