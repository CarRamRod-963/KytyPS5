#pragma once

#include "graphics/host_gpu/memoryBudget.h"

#include <algorithm>
#include <atomic>
#include <cstdint>

// Memory given back at the moment an allocation finds no room in device memory
// (--memory-reclaim): the texture cache frees images the current frame has not used and the
// allocation is tried again. Vulkan-free so the policy can be unit tested.
//
// The idea and the release rules follow Nawid3333's upstream pull request 2551 ("release idle
// images when GPU memory cannot be allocated").
namespace Libs::Graphics::MemoryReclaim {

enum class Mode : uint8_t {
	// Images are placed over the budget or in host memory, buffers in host memory.
	Off,
	// Before a game buffer is placed in host memory. Images go there without freeing others:
	// most are small, and each round costs a wait for the GPU and uploads later.
	Buffers,
	// Before an image or a game buffer is placed in host memory.
	Failure,
	// As Failure, and also before an allocation takes usage past the budget, where the OS would
	// page memory over the bus instead of failing it.
	Budget,
};

// What an allocation does when device memory has no room for it.
enum class Rule : uint8_t {
	// Host memory, and the emulator stops when that has no room either.
	Any,
	// As Any, but the object is left without memory instead of stopping.
	AnyOrNull,
	// Device memory or nothing.
	DeviceOrNull,
};

enum class Request : uint8_t { Image, Buffer };

// Most bytes freed by one round beyond the request itself.
inline constexpr uint64_t RoundLimit = 512 * MemoryBudget::MiB;

// Whether new device memory of this size keeps usage within the budget (0: no budget known).
[[nodiscard]] constexpr bool FitsBudget(uint64_t size, uint64_t usage, uint64_t budget) {
	return budget == 0 || (usage <= budget && size <= budget - usage);
}

// Whether idle images are freed for this kind of allocation.
[[nodiscard]] constexpr bool Covers(Mode mode, Request request) {
	return mode == Mode::Buffers ? request == Request::Buffer : mode != Mode::Off;
}

// How much one round frees. Each round waits for the GPU once, so when usage is already over the
// budget it frees the shortage as well as the request: with only the request's size, a small
// request would take a wait per few KiB until usage is back within the budget.
[[nodiscard]] constexpr uint64_t RoundTarget(Mode mode, uint64_t request, uint64_t usage,
                                             uint64_t budget) {
	if (mode != Mode::Budget || budget == 0 || usage <= budget) {
		return request;
	}
	return request + std::min(usage - budget, RoundLimit);
}

// A round that freed nothing ends reclaiming for the frame: what is left is in use, and every
// further request would walk the images again for nothing. O(1).
class Gate {
public:
	[[nodiscard]] bool Open(uint64_t frame) const noexcept { return m_closed_frame != frame; }
	void               Close(uint64_t frame) noexcept { m_closed_frame = frame; }

private:
	uint64_t m_closed_frame = UINT64_MAX;
};

struct Totals {
	std::atomic<uint64_t> rounds {0};        // Rounds that freed images.
	std::atomic<uint64_t> buffer_rounds {0}; // Of these, for a buffer.
	std::atomic<uint64_t> images {0};
	std::atomic<uint64_t> bytes {0};
	std::atomic<uint64_t> written_back {0}; // Bytes copied to guest memory first.
	std::atomic<uint64_t> empty {0};        // Rounds that found nothing to free.
	std::atomic<uint64_t> wait_us {0};      // Time the GPU thread spent in the rounds.
	// Game buffers and images living in host memory instead of device memory.
	std::atomic<uint64_t> host_buffers {0}; // Created so far.
	std::atomic<uint64_t> host_buffer_bytes {0};
	std::atomic<uint64_t> host_images {0}; // Created so far.
	std::atomic<uint64_t> host_image_bytes {0};
	// Bytes uploaded into images from guest memory and buffers, first and repeated uploads.
	std::atomic<uint64_t> upload_bytes {0};
};

[[nodiscard]] inline Totals& Count() noexcept {
	static Totals totals;
	return totals;
}

// The first FirstLines rounds are logged one by one, later ones are only counted.
inline constexpr uint64_t FirstLines = 400;

} // namespace Libs::Graphics::MemoryReclaim
