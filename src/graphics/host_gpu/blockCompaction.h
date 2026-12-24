#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

// Which game buffers to move so that nearly empty blocks of device memory can be given back.
//
// A block is freed only when nothing is left in it. A level load fills the blocks with thousands
// of buffers and most are gone seconds later, but the few that stay are spread over all blocks:
// in Saros about 1 GiB of the 1.6 GiB of game buffer blocks stayed unused for the rest of the
// session. The allocator puts a new buffer into the block with the least free memory it fits, so
// creating the buffers of the block with the most free memory again (a GPU copy each) empties it.
//
// Vulkan-free so the policy can be unit tested: blocks are opaque handles.
namespace Libs::Graphics::BlockCompaction {

inline constexpr uint64_t MiB = 1024ull * 1024;

// Unused memory below which nothing moves: a block's worth of room for new buffers, and one
// block the allocator keeps empty.
inline constexpr uint64_t MinUnused = 128 * MiB;
// No buffer gets memory of its own with less than this left of the memory budget.
inline constexpr uint64_t BudgetRoom = 128 * MiB;
// Collections (frames) between two steps, and what one step moves at most.
inline constexpr uint64_t StepFrames  = 8;
inline constexpr uint64_t StepBytes   = 16 * MiB;
inline constexpr size_t   StepBuffers = 128;
// A moved buffer of this size gets memory of its own: a gap that large is rare in packed blocks,
// and one such buffer would keep its block for good. There are only a few dozen of them.
inline constexpr uint64_t OwnMemoryBytes = 4 * MiB;
// Collections until the next look at the blocks after one that found nothing to move.
inline constexpr uint64_t IdleFrames = 64;
// Collections without a step after one that found no gap for any of its buffers.
inline constexpr uint64_t RetryFrames = 600;

// Buffers moved so far, for the GpuTiming line.
inline std::atomic<uint64_t> g_moved_buffers {0};
inline std::atomic<uint64_t> g_moved_bytes {0};
// The longest step on the GPU thread in microseconds. Only that thread writes it.
inline std::atomic<int64_t> g_longest_step {0};

inline void NoteStep(int64_t microseconds) {
	if (microseconds > g_longest_step.load(std::memory_order_relaxed)) {
		g_longest_step.store(microseconds, std::memory_order_relaxed);
	}
}

// Memory of the game buffer blocks.
struct Usage {
	uint64_t blocks      = 0; // Bytes of the blocks and of the buffers with memory of their own.
	uint64_t allocations = 0; // The part of it buffers occupy.
	uint32_t block_count = 0; // Counts a buffer with memory of its own as a block.

	[[nodiscard]] constexpr uint64_t Unused() const {
		return blocks > allocations ? blocks - allocations : 0;
	}
};

// Whether the blocks hold enough unused memory to move buffers. `pooled` is what the buffers in
// blocks occupy: a quarter of it stays free, as densely packed blocks cannot take every size.
[[nodiscard]] constexpr bool Worthwhile(const Usage& usage, uint64_t pooled) {
	return usage.Unused() > std::max(MinUnused, pooled / 4);
}

// A buffer in a block it shares.
struct Item {
	uint64_t block      = 0;
	uint64_t block_size = 0;
	uint64_t bytes      = 0;
	uint32_t index      = 0; // The caller's.
	uint32_t type       = 0; // The memory type of the block.
};

struct Plan {
	uint64_t              block = 0; // 0: nothing to move.
	std::vector<uint32_t> items;     // Indices of the buffers to move in this step.
	uint64_t              bytes = 0;
};

// The next step: the buffers of the block with the most free memory (blocks differ in size) among
// those of its memory type, unless it is more than half full or the other blocks of the type lack
// room for twice its contents. Of several memory types the one whose block has the most free.
[[nodiscard]] inline Plan NextStep(std::span<const Item> items) {
	struct Block {
		uint64_t size = 0;
		uint64_t used = 0;
		uint32_t type = 0;

		[[nodiscard]] uint64_t Free() const { return size - std::min(size, used); }
	};
	struct Type {
		uint64_t     free           = 0;
		uint64_t     emptiest_block = 0;
		const Block* emptiest       = nullptr;
	};
	std::unordered_map<uint64_t, Block> blocks;
	for (const auto& item: items) {
		auto& block = blocks[item.block];
		block.size  = item.block_size;
		block.type  = item.type;
		block.used += item.bytes;
	}
	std::unordered_map<uint32_t, Type> types;
	for (const auto& [handle, block]: blocks) {
		auto& type = types[block.type];
		type.free += block.Free();
		if (type.emptiest == nullptr || block.Free() > type.emptiest->Free() ||
		    (block.Free() == type.emptiest->Free() && handle < type.emptiest_block)) {
			type.emptiest       = &block;
			type.emptiest_block = handle;
		}
	}
	Plan     plan;
	uint64_t most = 0;
	for (const auto& [index, type]: types) {
		const auto& block = *type.emptiest;
		if (block.used <= block.size / 2 && type.free - block.Free() >= 2 * block.used &&
		    block.Free() > most) {
			plan.block = type.emptiest_block;
			most       = block.Free();
		}
	}
	if (plan.block == 0) {
		return {};
	}
	for (const auto& item: items) {
		if (item.block != plan.block) {
			continue;
		}
		if (plan.items.size() == StepBuffers ||
		    (!plan.items.empty() && plan.bytes + item.bytes > StepBytes)) {
			break;
		}
		plan.items.push_back(item.index);
		plan.bytes += item.bytes;
	}
	return plan;
}

} // namespace Libs::Graphics::BlockCompaction
