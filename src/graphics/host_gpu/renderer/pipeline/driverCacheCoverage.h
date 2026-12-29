#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHECOVERAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHECOVERAGE_H_

#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace Libs::Graphics::DriverCacheCoverage {

// Whether a session builds the recorded programs and graphics pipelines (the manifests) in the
// background from its boot. A recorded pipeline the driver cache lacks compiles synchronously at
// its first use; the cache lacks them after an emulator build that generates other SPIR-V, after
// a driver update, and without a cache file. (A stale entry, which the cache keeps but does not
// provide, is the background rebuild's case: DriverCacheRebuildPolicy.) The cache file carries a
// coverage record (_PipelineCache/<title>.v2.covered): the emulator build that last built every
// recorded entry into the cache and how many entries were recorded then, tied to the hash of the
// cache data it was written with. A cache that covers this build's records is left alone. The
// manifests take a new entry at once, the cache file its pipeline minutes later: after a session
// that ended without a last save the manifests hold entries the cache lacks. Vulkan-free.

[[nodiscard]] inline std::filesystem::path PathFor(const std::filesystem::path& directory,
                                                   const std::string&           title_id) {
	return directory / (title_id + ".v2.covered");
}

// The record's signature: the driver cache's signature and the hash of the cache data
// (DriverCacheFile::Loaded::payload_hash), so a replaced, rewritten or restored cache file, or
// another driver, has no coverage.
[[nodiscard]] inline std::string Signature(std::string_view driver_cache_signature,
                                           uint64_t         cache_payload_hash) {
	char prefix[32];
	std::snprintf(prefix, sizeof(prefix), "KytyCover2:%016" PRIx64 ":", cache_payload_hash);
	return prefix + std::string(driver_cache_signature);
}

// What a cache file covers.
struct Record {
	// The emulator build whose pipelines it holds.
	uint64_t build = 0;
	// Recorded compute programs plus graphics pipelines when its data was taken.
	uint64_t entries = 0;

	bool operator==(const Record&) const = default;
};

// None for a missing, damaged or foreign file.
[[nodiscard]] inline std::optional<Record> Load(const std::filesystem::path& path,
                                                std::string_view             signature) {
	const auto loaded = DriverCacheFile::Load(path, signature);
	if (loaded.status != DriverCacheFile::LoadStatus::Loaded ||
	    loaded.payload.size() != sizeof(Record)) {
		return std::nullopt;
	}
	Record record;
	std::memcpy(&record, loaded.payload.data(), sizeof(record));
	return record;
}

[[nodiscard]] inline bool Store(const std::filesystem::path& path, std::string_view signature,
                                const Record& record) {
	return DriverCacheFile::Store(path, signature, reinterpret_cast<const uint8_t*>(&record),
	                              sizeof(record));
}

struct Inputs {
	// --no-boot-precompile turns it off.
	bool enabled = true;
	// Another run builds the recorded entries this session anyway: --precompile-pipelines,
	// --precompile-only or a background rebuild of stale entries.
	bool other_run = false;
	// Recorded compute programs plus graphics pipelines.
	size_t recorded = 0;
	// The driver cache was created from the cache file's data.
	bool cache_loaded = false;
	// The cache file's coverage record.
	std::optional<Record> covered;
	// This emulator build; zero when unknown.
	uint64_t build = 0;
};

enum class Decision : uint8_t {
	// Disabled, another run builds them, or the emulator build is unknown.
	Off,
	NothingRecorded,
	// The loaded cache holds what this build compiles for the records.
	Covered,
	// No cache data was loaded: build every recorded entry.
	StartEmptyCache,
	// The cache was filled by another emulator build (or before coverage was recorded).
	StartOtherBuild,
	// Entries were recorded after the cache data was last written.
	StartNewEntries,
};

[[nodiscard]] inline Decision Decide(const Inputs& in) {
	if (!in.enabled || in.other_run || in.build == 0) {
		return Decision::Off;
	}
	if (in.recorded == 0) {
		return Decision::NothingRecorded;
	}
	if (!in.cache_loaded) {
		return Decision::StartEmptyCache;
	}
	if (!in.covered.has_value() || in.covered->build != in.build) {
		return Decision::StartOtherBuild;
	}
	return in.recorded <= in.covered->entries ? Decision::Covered : Decision::StartNewEntries;
}

[[nodiscard]] inline bool Starts(Decision decision) {
	return decision == Decision::StartEmptyCache || decision == Decision::StartOtherBuild ||
	       decision == Decision::StartNewEntries;
}

} // namespace Libs::Graphics::DriverCacheCoverage

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHECOVERAGE_H_ */
