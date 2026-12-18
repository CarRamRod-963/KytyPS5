#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNUSEDLAYOUTHOLD_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNUSEDLAYOUTHOLD_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>

// GPU-written images of a transient layout the title stopped using for a while. Titles place
// their per-frame targets and volumes in one heap and may alternate between placements of the
// same frame graph (Saros switches between two of them every few frames to a few hundred frames).
// The frame-age rules free an image once it went NumFramesBeforeRemoval frames unused; when the
// title returns to the other placement, its images are created again from older guest or buffer
// bytes, and the frame that does so shows those bytes (one-frame flashes of large screen areas).
// Images that hold or held GPU-written contents are therefore kept up to HoldFrames frames
// unused, at most CapBytes of them and never more than the memory left below the point where
// memory is short (oldest released first), and only while memory is not short; a released image is
// freed by the usual rules. Without Vulkan.
namespace Libs::Graphics::UnusedLayoutHold {

// Frames (texture cache collector ticks) an image may go unused while the hold keeps it. Of the
// returns to a placement after more than 16 unused frames measured in Saros, 120 frames covered
// 85 %, 300 frames 98 %; 120 frames held ~140 MiB on average there.
constexpr uint64_t HoldFrames = 120;
// Bytes of images kept only by the hold. Loads create several GiB of images that go unused at
// once; the cap keeps that from staying in memory.
constexpr uint64_t CapBytes = 512ull << 20u;
// Memory kept free below the point where memory is short (TextureCache::UpdateLayoutHolds): the
// hold may only use what is left above it, so it does not carry a card to that point by itself.
constexpr uint64_t HeadroomBytes = 256ull << 20u;

constexpr uint64_t None = UINT64_MAX;

// Why the hold of an image was released.
enum class ReleaseReason : uint8_t { None, Cap, Short };

// Per image. Frames are the image's last-use frame of the period the state applies to: an image
// used again starts a new period, so neither needs clearing.
struct ImageState {
	// The hold of this period started (the image is in the hold list).
	uint64_t held = None;
	// The hold of this period was released (the cap, or memory ran short): not kept again until
	// the image is used again.
	uint64_t released = None;
	// Why: the cap, or memory ran short. Kept for the report of images that came back (Returns).
	ReleaseReason reason = ReleaseReason::None;
};

// Session counts and the current hold for the periodic GpuTiming line.
struct Counts {
	uint64_t kept           = 0;
	uint64_t held_bytes     = 0;
	uint64_t released_cap   = 0;
	uint64_t released_short = 0;
	uint64_t returned       = 0;
};

enum class Count : uint8_t { Kept, HeldBytes, ReleasedCap, ReleasedShort, Returned, Total };

[[nodiscard]] inline std::array<std::atomic<uint64_t>, static_cast<size_t>(Count::Total)>&
CountSlots() noexcept {
	static std::array<std::atomic<uint64_t>, static_cast<size_t>(Count::Total)> slots {};
	return slots;
}

inline void Add(Count count) noexcept {
	CountSlots()[static_cast<size_t>(count)].fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] inline Counts Totals() noexcept {
	const auto& slots = CountSlots();
	return {slots[static_cast<size_t>(Count::Kept)].load(std::memory_order_relaxed),
	        slots[static_cast<size_t>(Count::HeldBytes)].load(std::memory_order_relaxed),
	        slots[static_cast<size_t>(Count::ReleasedCap)].load(std::memory_order_relaxed),
	        slots[static_cast<size_t>(Count::ReleasedShort)].load(std::memory_order_relaxed),
	        slots[static_cast<size_t>(Count::Returned)].load(std::memory_order_relaxed)};
}

// The hold list of one cache. `Id` names an image; `lookup(id, serial)` returns the image's
// ImageState* and its last-use frame, or a null state when the image is gone (ids are reused,
// serials are not). Holds are kept in the order they started: the collector visits unused images
// oldest first every frame, so that is the order of their last use.
template <typename Id>
class Holds {
public:
	// Once a frame, before any rule asks: `active` while device memory is not short, `room` the
	// bytes the hold may use (the cap applies too). Drops entries of images freed, used again or
	// past HoldFrames, and releases the oldest while the rest exceed the limit. Inactive, every
	// hold is released.
	template <typename Lookup>
	void Update(uint64_t frame, bool active, uint64_t room, Lookup&& lookup) {
		m_active = active;
		m_limit  = std::min(m_cap, room);
		if (!active) {
			while (!m_entries.empty()) {
				ReleaseOldest(frame, lookup, Count::ReleasedShort);
			}
			Publish();
			return;
		}
		size_t kept = 0;
		for (const auto& entry: m_entries) {
			const auto [state, last_use] = lookup(entry.id, entry.serial);
			if (state == nullptr || last_use != entry.last_use || state->held != entry.last_use ||
			    frame - last_use > HoldFrames) {
				m_bytes -= entry.bytes;
				continue;
			}
			m_entries[kept++] = entry;
		}
		m_entries.resize(kept);
		while (m_bytes > m_limit && !m_entries.empty()) {
			ReleaseOldest(frame, lookup, Count::ReleasedCap);
		}
		Publish();
	}

	// Asked where a frame-age rule would free an image that holds or held GPU-written contents
	// and was last used in `last_use`: whether the hold keeps it. A new hold that does not fit
	// under the limit releases the oldest holds first.
	template <typename Lookup>
	[[nodiscard]] bool Keep(ImageState& state, Id id, uint64_t serial, uint64_t last_use,
	                        uint64_t frame, uint64_t bytes, Lookup&& lookup) {
		if (!m_active || frame < last_use || frame - last_use > HoldFrames ||
		    state.released == last_use) {
			return false;
		}
		if (state.held == last_use) {
			return true;
		}
		if (bytes > m_limit) {
			state.released = last_use;
			state.reason   = ReleaseReason::Cap;
			Add(Count::ReleasedCap);
			return false;
		}
		while (m_bytes + bytes > m_limit && !m_entries.empty()) {
			ReleaseOldest(frame, lookup, Count::ReleasedCap);
		}
		state.held = last_use;
		m_entries.push_back({id, serial, last_use, bytes});
		m_bytes += bytes;
		Add(Count::Kept);
		Publish();
		return true;
	}

	[[nodiscard]] uint64_t HeldBytes() const noexcept { return m_bytes; }
	[[nodiscard]] size_t   HeldCount() const noexcept { return m_entries.size(); }
	[[nodiscard]] bool     Active() const noexcept { return m_active; }
	[[nodiscard]] uint64_t Cap() const noexcept { return m_cap; }
	// The cap or the room of the last update, whichever is smaller.
	[[nodiscard]] uint64_t Limit() const noexcept { return m_limit; }
	void                   SetCap(uint64_t cap) noexcept {
		m_cap   = cap;
		m_limit = std::min(m_limit, cap);
	}

private:
	struct Entry {
		Id       id {};
		uint64_t serial   = 0;
		uint64_t last_use = 0;
		uint64_t bytes    = 0;
	};

	template <typename Lookup>
	void ReleaseOldest(uint64_t frame, Lookup& lookup, Count reason) {
		const auto entry = m_entries.front();
		m_entries.pop_front();
		m_bytes -= entry.bytes;
		const auto [state, last_use] = lookup(entry.id, entry.serial);
		if (state != nullptr && last_use == entry.last_use && state->held == entry.last_use &&
		    frame - last_use <= HoldFrames) {
			state->held     = None;
			state->released = entry.last_use;
			state->reason =
			    reason == Count::ReleasedCap ? ReleaseReason::Cap : ReleaseReason::Short;
			Add(reason);
		}
	}

	void Publish() const noexcept {
		CountSlots()[static_cast<size_t>(Count::HeldBytes)].store(m_bytes,
		                                                          std::memory_order_relaxed);
	}

	std::deque<Entry> m_entries;
	uint64_t          m_bytes  = 0;
	uint64_t          m_cap    = CapBytes;
	uint64_t          m_limit  = CapBytes;
	bool              m_active = false;
};

// The layout of an image at its address, as far as Returns compares images.
struct LayoutKey {
	uint64_t address = 0;
	uint64_t size    = 0;
	uint32_t width   = 0;
	uint32_t height  = 0;
	uint32_t depth   = 0;
	uint32_t format  = 0; // the host format
	uint32_t guest   = 0; // the guest format
	uint32_t levels  = 0;
	uint32_t layers  = 0;
	uint32_t type    = 0;
	uint32_t tile    = 0;

	bool operator==(const LayoutKey& other) const = default;
};

// An image freed after the hold released it.
struct Release {
	LayoutKey     key;
	uint64_t      frame  = 0; // when it was freed
	uint64_t      bytes  = 0;
	ReleaseReason reason = ReleaseReason::None;
};

// Images freed after the hold released them, by address: a new image of the same layout at the
// address within ReturnFrames frames is one that came straight back (and starts from whatever its
// memory holds, not from what the freed image held). Fixed size: a later release whose address
// falls into the same slot replaces an earlier one, so the count is a lower bound. O(1) per
// event; not thread-safe (the texture cache notes both under its lock).
class Returns {
public:
	static constexpr size_t   Slots        = 256;
	static constexpr uint64_t ReturnFrames = HoldFrames;

	void NoteFreed(const Release& release) noexcept {
		if (release.reason != ReleaseReason::None) {
			m_slots[Slot(release.key.address)] = release;
		}
	}

	// The release a new image of `key` created in `frame` returns from, taken from the table.
	[[nodiscard]] std::optional<Release> TakeReturn(const LayoutKey& key, uint64_t frame) noexcept {
		auto& slot = m_slots[Slot(key.address)];
		if (slot.reason == ReleaseReason::None || slot.key != key || frame < slot.frame ||
		    frame - slot.frame > ReturnFrames) {
			return std::nullopt;
		}
		const auto release = slot;
		slot               = {};
		return release;
	}

private:
	[[nodiscard]] static size_t Slot(uint64_t address) noexcept {
		return static_cast<size_t>(((address >> 12u) * 0x9E3779B97F4A7C15ull) >> 56u) & (Slots - 1);
	}

	std::array<Release, Slots> m_slots {};
};

// A new image that came back after its hold was released (Image::hold_return): reported once
// its first contents are known (TextureCache::InitializeImage).
struct Return {
	ReleaseReason reason = ReleaseReason::None;
	uint64_t      frames = 0; // frames between the free and the new image
	uint64_t      bytes  = 0;
};

} // namespace Libs::Graphics::UnusedLayoutHold

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNUSEDLAYOUTHOLD_H_
