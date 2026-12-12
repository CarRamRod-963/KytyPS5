#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_UNBOUNDBINDINGREPORT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_UNBOUNDBINDINGREPORT_H_

#include <algorithm>
#include <cstdint>

// What the log line about an image binding left without an image names. Two bindings of one draw
// or dispatch whose T#s describe the same memory in layouts the texture cache cannot hold at once
// replace each other's image every time one of them resolves; RenderExecutor::RebindReplacedImages
// gives up after a few rounds and the loser samples nothing for that draw (Saros bound 16-17 such
// bindings in every frame of its hub after a reload). The line names the request, the image it
// last resolved to and the image that holds its memory now. Each distinct case is reported once
// per episode (ExtentReport::EpisodeCases); without Vulkan.
namespace Libs::Graphics::UnboundBindingReport {

enum class Usage : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

// One image description. Formats and modes are the raw values of their enumerations.
struct Party {
	bool     present      = false;
	Usage    usage        = Usage::Texture;
	uint64_t address      = 0;
	uint64_t size         = 0;
	uint32_t width        = 0;
	uint32_t height       = 0;
	uint32_t depth        = 0;
	uint32_t pitch        = 0;
	uint32_t host_format  = 0;
	uint32_t guest_format = 0;
	uint32_t levels       = 0;
	uint32_t layers       = 0;
	uint32_t type         = 0;
	uint32_t tile         = 0;

	bool operator==(const Party& other) const = default;
};

// One case: what the binding asked for, the image it resolved to before that image went away
// (absent when its slot is gone), and the image over its memory now (absent when there is none).
struct Key {
	Party requested;
	Party resolved;
	Party displacing;

	bool operator==(const Key& other) const = default;
};

// The bytes [address, address + size) shares with an image.
[[nodiscard]] constexpr uint64_t SharedBytes(uint64_t address, uint64_t size,
                                             const Party& image) noexcept {
	const auto first = std::max(address, image.address);
	const auto last  = std::min(address + size, image.address + image.size);
	return last > first ? last - first : 0;
}

// Whether `candidate` rather than `current` is named as the image that displaced a binding of
// [address, address + size): an image at the binding's own address before one that only overlaps
// it, then the one that shares more bytes. The first image found stays on a tie.
[[nodiscard]] constexpr bool Displaces(uint64_t address, uint64_t size, const Party& candidate,
                                       const Party& current) noexcept {
	if (!candidate.present) return false;
	if (!current.present) return true;
	const bool candidate_same = candidate.address == address;
	const bool current_same   = current.address == address;
	if (candidate_same != current_same) return candidate_same;
	return SharedBytes(address, size, candidate) > SharedBytes(address, size, current);
}

} // namespace Libs::Graphics::UnboundBindingReport

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_UNBOUNDBINDINGREPORT_H_ */
