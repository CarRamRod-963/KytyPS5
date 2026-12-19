#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_METADATAOWNERSHIP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_METADATAOWNERSHIP_H_

#include <atomic>
#include <cstdint>
#include <map>
#include <vector>

namespace Libs::Graphics {

// A color target owns the color metadata (DCC or CMASK) its binding names: a fast clear read from
// those keys may be expanded in guest memory, as a decompress pass would. The guest can free the
// target and reuse its memory for anything, without unmapping it and while descriptors of the old
// target stay in its tables. Once the guest CPU stores into the target's data or its metadata, the
// memory is no longer known to be the target's: the ownership lapses until the next color target
// binding, so a stale descriptor never writes expanded keys over what the guest CPU wrote.
namespace MetadataOwnership {

// What a clear code read from color metadata does.
enum class ClearUse {
	// Not applied: the keys are bytes the guest CPU wrote into memory the image no longer owns.
	Ignore,
	// Applied to the image only; guest memory keeps the keys.
	ImageOnly,
	// Applied to the image and its keys expanded in guest memory.
	Expand,
};

// `target_binding`: the binding is a color target. `owned`: the image owns the metadata (a color
// target binding named it and no guest CPU store has ended that since). `lapsed`: the image owned
// this metadata until a guest CPU store into its memory. `gpu_written`: GPU commands wrote the keys
// since they were last read (a fast clear of the GPU).
[[nodiscard]] constexpr ClearUse Decide(bool target_binding, bool owned, bool lapsed,
                                        bool gpu_written) noexcept {
	if (target_binding || owned) {
		return ClearUse::Expand;
	}
	// The memory left the target and no GPU command cleared the keys since: whatever they hold
	// describes no surface of this image. Applied, the clear would make the image GPU-written and
	// a later write-back would store its texels over what the guest keeps there now.
	if (lapsed && !gpu_written) {
		return ClearUse::Ignore;
	}
	return ClearUse::ImageOnly;
}

struct Totals {
	// Ownerships that ended on a guest CPU store.
	uint64_t lapsed = 0;
	// Metadata slices whose clear was not expanded in guest memory although the image had owned
	// them (the rule before ownership could lapse would have written them).
	uint64_t declined = 0;
	// Clear codes ignored as CPU-written bytes of memory the image no longer owns.
	uint64_t ignored = 0;
};

inline std::atomic<uint64_t>& LapsedCount() noexcept {
	static std::atomic<uint64_t> count {0};
	return count;
}
inline std::atomic<uint64_t>& DeclinedCount() noexcept {
	static std::atomic<uint64_t> count {0};
	return count;
}
inline std::atomic<uint64_t>& IgnoredCount() noexcept {
	static std::atomic<uint64_t> count {0};
	return count;
}
[[nodiscard]] inline Totals Read() noexcept {
	return {LapsedCount().load(std::memory_order_relaxed),
	        DeclinedCount().load(std::memory_order_relaxed),
	        IgnoredCount().load(std::memory_order_relaxed)};
}

} // namespace MetadataOwnership

// The color metadata ranges color targets own, by start address, so that a guest CPU store into
// one finds its owners. Not thread-safe: the texture cache's lock guards it.
template <typename Id>
class TargetMetadataOwners {
public:
	void Note(uint64_t address, uint64_t size, Id id) {
		if (size == 0) {
			return;
		}
		m_owners.emplace(address, Entry {size, id});
		if (size > m_max_size) {
			m_max_size = size;
		}
	}

	void Forget(uint64_t address, Id id) {
		const auto [first, last] = m_owners.equal_range(address);
		for (auto entry = first; entry != last; ++entry) {
			if (entry->second.id == id) {
				m_owners.erase(entry);
				return;
			}
		}
	}

	// The owners of ranges [address, address + size) overlaps.
	[[nodiscard]] std::vector<Id> Overlapping(uint64_t address, uint64_t size) const {
		std::vector<Id> ids;
		if (m_owners.empty() || size == 0) {
			return ids;
		}
		const auto end = address + size;
		for (auto entry = m_owners.lower_bound(address > m_max_size ? address - m_max_size : 0);
		     entry != m_owners.end() && entry->first < end; ++entry) {
			if (entry->first + entry->second.size > address) {
				ids.push_back(entry->second.id);
			}
		}
		return ids;
	}

	[[nodiscard]] size_t Size() const noexcept { return m_owners.size(); }

private:
	struct Entry {
		uint64_t size = 0;
		Id       id {};
	};
	std::multimap<uint64_t, Entry> m_owners;
	// The largest size noted: no range starts further below an address that it overlaps.
	uint64_t m_max_size = 0;
};

} // namespace Libs::Graphics

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_METADATAOWNERSHIP_H_ */
