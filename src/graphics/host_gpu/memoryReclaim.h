#pragma once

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

// Whether idle images are freed for this kind of allocation.
[[nodiscard]] constexpr bool Covers(Mode mode, Request request) {
	return mode == Mode::Buffers ? request == Request::Buffer : mode != Mode::Off;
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
