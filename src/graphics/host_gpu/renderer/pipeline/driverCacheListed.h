#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHELISTED_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHELISTED_H_

#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::DriverCacheListed {

// The pipeline list entries (compute program and graphics pipeline record keys) whose builds this
// emulator build finished into the driver cache: a later session of the same build with the same
// cache data skips them, so that a list only costs its new entries. The record
// (_PipelineCache/<title>.v1.listed) is tied to the hash of the cache data it was written with,
// like the coverage record (DriverCacheCoverage). Vulkan-free.

// More keys than any list may hold (PipelineList::Limits); a larger count is damage.
inline constexpr uint64_t MaxKeys = uint64_t {1} << 20u;

[[nodiscard]] inline std::filesystem::path PathFor(const std::filesystem::path& directory,
                                                   const std::string&           title_id) {
	return directory / (title_id + ".v1.listed");
}

[[nodiscard]] inline std::string Signature(std::string_view driver_cache_signature,
                                           uint64_t         cache_payload_hash) {
	char prefix[32];
	std::snprintf(prefix, sizeof(prefix), "KytyListed1:%016" PRIx64 ":", cache_payload_hash);
	return prefix + std::string(driver_cache_signature);
}

// The keys the record holds for `build`; none for a missing, damaged or foreign record, or one of
// another emulator build (zero = unknown build: nothing).
[[nodiscard]] inline std::optional<std::vector<uint64_t>>
Load(const std::filesystem::path& path, std::string_view signature, uint64_t build) {
	if (build == 0) {
		return std::nullopt;
	}
	const auto loaded = DriverCacheFile::Load(path, signature);
	if (loaded.status != DriverCacheFile::LoadStatus::Loaded ||
	    loaded.payload.size() < 2 * sizeof(uint64_t)) {
		return std::nullopt;
	}
	uint64_t stored_build = 0;
	uint64_t count        = 0;
	std::memcpy(&stored_build, loaded.payload.data(), sizeof(stored_build));
	std::memcpy(&count, loaded.payload.data() + sizeof(stored_build), sizeof(count));
	if (stored_build != build || count > MaxKeys ||
	    loaded.payload.size() != (2 + count) * sizeof(uint64_t)) {
		return std::nullopt;
	}
	std::vector<uint64_t> keys(count);
	if (count != 0) {
		std::memcpy(keys.data(), loaded.payload.data() + 2 * sizeof(uint64_t),
		            count * sizeof(uint64_t));
	}
	return keys;
}

[[nodiscard]] inline bool Store(const std::filesystem::path& path, std::string_view signature,
                                uint64_t build, std::vector<uint64_t> keys) {
	if (build == 0) {
		return false;
	}
	std::ranges::sort(keys);
	keys.erase(std::ranges::unique(keys).begin(), keys.end());
	if (keys.size() > MaxKeys) {
		keys.resize(MaxKeys);
	}
	std::vector<uint64_t> payload;
	payload.reserve(keys.size() + 2);
	payload.push_back(build);
	payload.push_back(keys.size());
	payload.insert(payload.end(), keys.begin(), keys.end());
	return DriverCacheFile::Store(path, signature, reinterpret_cast<const uint8_t*>(payload.data()),
	                              payload.size() * sizeof(uint64_t));
}

} // namespace Libs::Graphics::DriverCacheListed

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHELISTED_H_ */
