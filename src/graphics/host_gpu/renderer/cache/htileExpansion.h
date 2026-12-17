#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_HTILEEXPANSION_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_HTILEEXPANSION_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>

namespace Libs::Graphics {

// Native depth rendering keeps its depth and stencil in host images and never updates the
// guest HTile of a depth target, which the guest may read as memory: a shader that sees a tile
// "cleared" (ZMask 0) there skips the depth the pass rendered. Before a native depth pass
// writes a target, its HTile memory is written as "expanded": every tile stored uncompressed,
// with the widest Z range, which is true of any depth this emulator renders.
//
// Depth only (GFX10 HTile):     |31  Max Z  18|17  Min Z  4|3 ZMask 0|
// Depth and stencil:            |31 Z range 12|11  10|9 SMem 8|7 SR1 6|5 SR0 4|3 ZMask 0|
// ZMask 15 is an expanded tile; SMem 3 and SR0/SR1 3 leave stencil uncompressed and unknown.
[[nodiscard]] constexpr uint32_t ExpandedHtileWord(bool stencil_compressed) noexcept {
	return stencil_compressed ? 0xfffff3ffu : 0xfffc000fu;
}

// Guest HTile ranges the emulator wrote as expanded and nothing has written or cleared since.
// A write of their memory, a metadata clear or an unmap forgets the ranges it overlaps, so the
// next native depth pass writes them again. Not thread-safe: the texture cache's lock guards it.
class ExpandedHtiles {
public:
	// Whether [address, address + size) was written as expanded and is still.
	[[nodiscard]] bool Covers(uint64_t address, uint64_t size) const {
		const auto found = m_ranges.find(address);
		return found != m_ranges.end() && found->second >= size;
	}

	void Note(uint64_t address, uint64_t size) {
		auto& noted = m_ranges[address];
		noted       = std::max(noted, size);
		m_max_size  = std::max(m_max_size, size);
	}

	// Forgets every range [address, address + size) overlaps.
	void Forget(uint64_t address, uint64_t size) {
		if (m_ranges.empty() || size == 0) {
			return;
		}
		const auto end   = address + size;
		auto       first = m_ranges.lower_bound(address > m_max_size ? address - m_max_size : 0);
		while (first != m_ranges.end() && first->first < end) {
			if (first->first + first->second > address) {
				first = m_ranges.erase(first);
			} else {
				++first;
			}
		}
	}

	[[nodiscard]] size_t Size() const noexcept { return m_ranges.size(); }

private:
	// Start address -> size.
	std::map<uint64_t, uint64_t> m_ranges;
	// The largest size noted: no range starts further below an address that it overlaps.
	uint64_t m_max_size = 0;
};

struct HtileExpansionTotals {
	uint64_t writes = 0;
	uint64_t bytes  = 0;
};

namespace HtileExpansion {
inline std::atomic<uint64_t>& WriteCount() noexcept {
	static std::atomic<uint64_t> count {0};
	return count;
}
inline std::atomic<uint64_t>& ByteCount() noexcept {
	static std::atomic<uint64_t> count {0};
	return count;
}
inline void Add(uint64_t bytes) noexcept {
	WriteCount().fetch_add(1, std::memory_order_relaxed);
	ByteCount().fetch_add(bytes, std::memory_order_relaxed);
}
// Session counts of HTile ranges written as expanded.
[[nodiscard]] inline HtileExpansionTotals Totals() noexcept {
	return {WriteCount().load(std::memory_order_relaxed),
	        ByteCount().load(std::memory_order_relaxed)};
}
} // namespace HtileExpansion

} // namespace Libs::Graphics

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_HTILEEXPANSION_H_ */
