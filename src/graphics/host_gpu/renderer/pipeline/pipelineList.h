#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELIST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELIST_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/programManifest.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

// A shareable list of the pipelines a title needs: the records of the program and pipeline
// manifests with every shader named by its content (ShaderCodeId) instead of its code, so that it
// holds no game code. A player's emulator resolves the names against the shaders its own game
// created (ShaderCodeStore) or that earlier sessions recorded, and precompiles what resolves (a
// list shipped next to the emulator, or --import-pipeline-list). Entries are checksummed like the
// manifests; a damaged list is read up to its last intact entry. Lists come from other people:
// every field is validated, and a list beyond PipelineList::Limits is refused as a whole.
struct PipelineListContents {
	struct Compute {
		ShaderCodeId         code;
		ComputeProgramRecord record; // code is null
		// A created shader without a recorded program: built for its code-only specialization.
		bool code_only = false;
		// How many independent lists held the entry (PipelineList::Merge); 1 in a recorded list.
		uint32_t sources = 1;
	};
	std::string title_id;
	// The version of the game the entries were recorded with (its param.json appVersion or
	// contentVersion); empty when unknown. Entries are named by shader content, so the entries of
	// another version that the game does not create simply never resolve.
	std::string          game_version;
	std::vector<Compute> compute;
	// Code ids set, code null.
	std::vector<GraphicsStageRecord>    stages;
	std::vector<GraphicsPipelineRecord> pipelines;
	// Per stage and per pipeline: like Compute::sources. Empty, or as long as `stages` and
	// `pipelines`.
	std::vector<uint32_t> stage_sources;
	std::vector<uint32_t> pipeline_sources;

	[[nodiscard]] uint32_t StageSources(size_t index) const {
		return index < stage_sources.size() ? stage_sources[index] : 1u;
	}
	[[nodiscard]] uint32_t PipelineSources(size_t index) const {
		return index < pipeline_sources.size() ? pipeline_sources[index] : 1u;
	}
	[[nodiscard]] size_t Entries() const {
		return compute.size() + stages.size() + pipelines.size();
	}
};

// Bounds on what a list may hold, far above any recorded title (Saros: ~6k compute entries
// with the created shaders, ~1.5k pipelines): a list beyond them is refused, so that a list
// cannot make the emulator read or build without end.
struct PipelineListLimits {
	uint64_t max_file_size = uint64_t {64} << 20u;
	size_t   max_compute   = 65536;
	size_t   max_stages    = 32768;
	size_t   max_pipelines = 32768;
};

class PipelineList {
public:
	// Version 2 added the game version and the per-entry source counts; version 1 lists are
	// still read.
	static constexpr uint32_t FormatVersion = 2;

	using Limits                               = PipelineListLimits;
	static constexpr uint32_t MaxTitleLength   = 64;
	static constexpr uint32_t MaxVersionLength = 32;

	enum class Refusal : uint8_t {
		None,
		Missing,
		TooLarge,      // Larger than Limits::max_file_size; not read.
		NotAList,      // No list magic, or a damaged or invalid header.
		OtherFormat,   // A format version this build does not read.
		OtherTitle,    // The list of another title.
		OtherLayout,   // Records of a layout this build cannot use.
		TooManyEntries // More entries than Limits allow.
	};
	[[nodiscard]] static const char* RefusalText(Refusal refusal);

	struct ReadStats {
		bool        valid         = false; // A list of a format this build reads.
		bool        title_matches = false;
		std::string title_id;
		std::string game_version;
		size_t      dropped_bytes = 0; // Unreadable tail.
		size_t      rejected      = 0; // Intact entries of a layout this build cannot use.
		size_t  foreign = 0; // Entries dropped as foreign (ManifestFormat::HasValidChannelOrders).
		Refusal refusal = Refusal::None;
	};

	// Writes the list; only stages that a pipeline uses are listed, and only pipelines whose
	// stages are listed.
	static bool Write(const std::filesystem::path& path, const PipelineListContents& contents);
	// Reads a list. A refused list returns no entries (ReadStats::refusal says why). An empty
	// `title_id` takes the list's own title. Entries no build of this recompiler could use are
	// left out (ReadStats::foreign), and so are the pipelines of such a stage.
	static PipelineListContents Read(const std::filesystem::path& path, const std::string& title_id,
	                                 ReadStats* stats = nullptr, const Limits& limits = {});
	// The contents of a title's manifests, without foreign entries.
	static PipelineListContents FromManifests(const std::string&      title_id,
	                                          const ProgramManifest*  programs,
	                                          const ProgramManifest*  created,
	                                          const PipelineManifest* pipelines,
	                                          const std::string&      game_version = {});
	// One list of the entries of `inputs` (all of one title): each entry once, its sources
	// summed. The entries most inputs held come first, those of equal counts in the first-seen
	// order of the inputs combined. The game version is the inputs' if they agree, else empty.
	static PipelineListContents Merge(std::span<const PipelineListContents> inputs);
	// Drops the entries fewer than `min_sources` inputs held, then the pipelines whose stages are
	// gone and the stages no pipeline uses.
	static void KeepSeenIn(PipelineListContents& contents, uint32_t min_sources);
	// Identifies a compute entry: its code, kind and record.
	[[nodiscard]] static uint64_t ComputeKey(const PipelineListContents::Compute& entry);
};

// The position of the `index`th of `count` entries, scaled to [0, 2^32): entries of lists of
// different lengths that a session first needed at about the same time get about the same
// position (manifests keep first-seen order; a merged list starts with what most inputs needed).
constexpr uint64_t FirstSeenPosition(size_t index, size_t count) {
	return count == 0 ? 0 : (static_cast<uint64_t>(index) << 32u) / count;
}

// Resolves a list's shader names to code: up front from what the emulator has, then as the
// guest creates shaders. A compute entry is complete when its code is known; a pipeline when the
// code of all of its stages is. Each entry is returned complete exactly once.
//
// Thread-safe.
class PipelineListResolver {
public:
	using Lookup = std::function<ShaderCode(const ShaderCodeId&)>;

	struct Resolved {
		std::vector<std::shared_ptr<const ComputeProgramRecord>> compute;
		std::vector<bool>                                        compute_code_only;
		// FirstSeenPosition among the list's compute entries of the same kind (recorded or
		// code-only).
		std::vector<uint64_t> compute_position;
		struct Pipeline {
			std::shared_ptr<const GraphicsPipelineRecord>           record;
			std::vector<std::shared_ptr<const GraphicsStageRecord>> vertex_stages;
			std::shared_ptr<const GraphicsStageRecord>              pixel_stage;
			// FirstSeenPosition among the list's pipelines.
			uint64_t position = 0;
		};
		std::vector<Pipeline> pipelines;
		[[nodiscard]] bool    Empty() const { return compute.empty() && pipelines.empty(); }
	};

	struct Counts {
		size_t compute            = 0;
		size_t compute_resolved   = 0;
		size_t pipelines          = 0;
		size_t pipelines_resolved = 0;
		// Pipelines that name a stage the list does not hold.
		size_t pipelines_broken = 0;
		// Shader names not resolved yet.
		size_t shaders_pending = 0;
	};

	explicit PipelineListResolver(PipelineListContents contents);
	KYTY_CLASS_NO_COPY(PipelineListResolver);

	// Resolves every pending name `lookup` knows.
	Resolved Resolve(const Lookup& lookup);
	// A shader with this code exists now (the guest created it).
	Resolved             OnCode(std::span<const uint32_t> code);
	[[nodiscard]] Counts GetCounts() const;
	[[nodiscard]] bool   Pending() const;
	// The program hashes of the compute entries and stages that still miss code.
	[[nodiscard]] std::unordered_set<uint64_t> PendingShaderHashes() const;

private:
	struct StageState {
		GraphicsStageRecord                        record;
		ShaderCode                                 front;
		ShaderCode                                 back;
		uint32_t                                   missing = 0;
		std::shared_ptr<const GraphicsStageRecord> done;
		std::vector<size_t>                        pipelines;
	};
	struct PipelineState {
		std::shared_ptr<const GraphicsPipelineRecord> record;
		std::vector<size_t>                           stages; // vertex stages, then pixel
		uint32_t                                      missing  = 0;
		bool                                          done     = false;
		uint64_t                                      position = 0;
	};
	struct ComputeState {
		PipelineListContents::Compute entry;
		bool                          done     = false;
		uint64_t                      position = 0;
	};
	struct Waiters {
		std::vector<size_t> compute;
		std::vector<size_t> stages;
	};

	void Supply(const ShaderCodeId& id, const ShaderCode& code, Resolved& out);

	mutable std::mutex                                          m_mutex;
	std::vector<ComputeState>                                   m_compute;
	std::vector<StageState>                                     m_stages;
	std::vector<PipelineState>                                  m_pipelines;
	std::unordered_map<ShaderCodeId, Waiters, ShaderCodeIdHash> m_waiting;
	size_t                                                      m_broken             = 0;
	size_t                                                      m_compute_resolved   = 0;
	size_t                                                      m_pipelines_resolved = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELIST_H_
