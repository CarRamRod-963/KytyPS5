#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_BINDLESSTRANSLATION_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_BINDLESSTRANSLATION_H_

#include "common/common.h"
#include "common/slotVector.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

// The key -> slot translation of the bindless image table (IR::BindlessDescriptorSet): one
// region of entries per heap of guest records a shader reaches through per-lane pointers, one
// slot per host image view. An entry is IR::BindlessPending until the renderer resolves the
// key a shader flagged; the entries live in the storage the GPU reads (a mapped buffer), so a
// translation is visible to the next submission. Regions are append-only: nothing a submitted
// frame may read is given another meaning. Heaps are keyed by guest address, and a game that
// builds its records in per-frame memory creates new heaps every frame, so the owner resets
// the table (Reset) once no submitted work can read it any more.
class BindlessTranslation {
public:
	// Entry 0 is where out-of-range keys land; slot 0 holds the placeholder image.
	static constexpr uint32_t FirstEntry      = 1;
	static constexpr uint32_t PlaceholderSlot = 0;
	static constexpr uint32_t NoHeap          = UINT32_MAX;
	static constexpr uint32_t NoSlot          = UINT32_MAX;

	struct HeapKey {
		uint64_t base           = 0;
		uint32_t record_stride  = 0;
		uint32_t pointer_offset = 0;
		uint32_t table_offset   = 0;
		uint32_t layer_stride   = 0;
		uint32_t layer_count    = 1;

		bool operator==(const HeapKey&) const = default;
	};

	struct Heap {
		HeapKey               key;
		uint32_t              records = 0;
		uint32_t              region  = 0;
		std::vector<uint32_t> slots;

		[[nodiscard]] uint32_t Entries() const { return records * key.layer_count; }
	};

	// A slot names its image by texture cache id and serial: the cache reuses the id of a
	// deleted image, and a slot whose serial no longer matches holds a view of an image that is
	// gone.
	// `ones`: the texel components a load through the view reads as the integer 1
	// (IR::BindlessOnesShift); its entries carry them for the shader.
	struct Slot {
		Common::SlotId        image;
		uint64_t              serial = 0;
		uint64_t              view   = 0;
		uint32_t              ones   = 0;
		std::vector<uint32_t> entries;

		[[nodiscard]] bool InUse() const { return static_cast<bool>(image); }
	};

	struct Request {
		uint32_t heap   = NoHeap;
		uint32_t record = 0;
		uint32_t layer  = 0;
	};

	BindlessTranslation(std::span<uint32_t> entries, uint32_t slot_capacity);

	// The heap of `key` with room for `records` records, or NoHeap when no region fits. A heap
	// that grows moves to a new region and keeps its translations.
	[[nodiscard]] uint32_t    FindOrCreateHeap(const HeapKey& key, uint32_t records);
	[[nodiscard]] const Heap& GetHeap(uint32_t heap) const { return m_heaps[heap]; }
	[[nodiscard]] uint32_t    UsedEntries() const { return m_used_entries; }
	[[nodiscard]] uint32_t    Capacity() const { return static_cast<uint32_t>(m_entries.size()); }

	// The key a flagged entry stands for; false when the entry is pending in no live region.
	[[nodiscard]] bool Decode(uint32_t entry, Request& request) const;

	[[nodiscard]] uint32_t    FindSlot(Common::SlotId image, uint64_t serial, uint64_t view) const;
	[[nodiscard]] uint32_t    AllocateSlot(Common::SlotId image, uint64_t serial, uint64_t view,
	                                       uint32_t ones = 0);
	[[nodiscard]] const Slot& GetSlot(uint32_t slot) const { return m_slots[slot]; }
	[[nodiscard]] uint32_t    SlotCount() const { return static_cast<uint32_t>(m_slots.size()); }
	// The value the GPU reads at `entry`: pending, or its slot with the slot's ones.
	[[nodiscard]] uint32_t    EntryValue(uint32_t entry) const { return m_entries[entry]; }
	void                      Translate(uint32_t entry, uint32_t slot);
	// The entry of record `record`, layer `layer` of `heap` in its current region; NoEntry for a
	// key outside the heap or a heap that is gone.
	static constexpr uint32_t NoEntry = UINT32_MAX;
	[[nodiscard]] uint32_t    EntryOf(uint32_t heap, uint32_t record, uint32_t layer) const;
	// A translated entry takes another slot in one write: work in flight reads the old slot or
	// the new one, never a pending entry. The old slot stops listing the entry.
	void Retranslate(uint32_t entry, uint32_t slot);
	// The slot's entries become pending again (its image is gone). The slot is not handed out
	// again before ReleaseSlots finds `tick` completed: work submitted up to `tick` may have read
	// one of those entries before it went pending and still read the slot's descriptor after it,
	// and must not find another image there.
	void FreeSlot(uint32_t slot, uint64_t tick);
	// Returns the slots freed at ticks `completed(tick)` says the GPU finished to the free list,
	// oldest first; the caller writes no descriptor into a held slot. Returns how many.
	template <typename Completed>
	uint32_t ReleaseSlots(Completed&& completed) {
		uint32_t released = 0;
		while (m_held_first < m_held_slots.size() && completed(m_held_slots[m_held_first].tick)) {
			m_free_slots.push_back(m_held_slots[m_held_first++].slot);
			released++;
		}
		if (m_held_first == m_held_slots.size()) {
			m_held_slots.clear();
			m_held_first = 0;
		}
		return released;
	}
	// Freed slots not handed out again yet.
	[[nodiscard]] uint32_t HeldSlots() const {
		return static_cast<uint32_t>(m_held_slots.size() - m_held_first);
	}
	// Drops every heap and region: all entries become pending and the next heap starts at
	// FirstEntry again. Slots keep their images. Only valid while no GPU work reads the entries.
	void Reset();

private:
	struct Region {
		uint32_t first = 0;
		uint32_t count = 0;
		uint32_t heap  = NoHeap;
	};

	struct HeldSlot {
		uint64_t tick = 0;
		uint32_t slot = 0;
	};

	[[nodiscard]] const Region* FindRegion(uint32_t entry) const;

	std::span<uint32_t>   m_entries;
	uint32_t              m_used_entries = FirstEntry;
	std::vector<Heap>     m_heaps;
	std::vector<Region>   m_regions;
	std::vector<Slot>     m_slots;
	std::vector<uint32_t> m_free_slots;
	// Freed slots in the order they were freed (ticks never decrease), from m_held_first on.
	std::vector<HeldSlot> m_held_slots;
	size_t                m_held_first = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_BINDLESSTRANSLATION_H_
