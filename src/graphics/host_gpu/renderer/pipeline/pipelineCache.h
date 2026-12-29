#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/shaderProgress.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/createdShaderBuilds.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheCoverage.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheHistory.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheRebuild.h"
#include "graphics/host_gpu/renderer/pipeline/pendingDrawPolicy.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCacheWriter.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCompileQueue.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineState.h"
#include "graphics/host_gpu/renderer/pipeline/programManifest.h"
#include "graphics/host_gpu/renderer/pipeline/programPrecompileQueue.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvSimplifiedStore.h"
#include "graphics/shader/shader.h"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class CommandBuffer;
class CommandScheduler;
class ResourceLookahead;

namespace ShaderRecompiler::IR {
class ImageHeapSource;
} // namespace ShaderRecompiler::IR

struct ShaderProgram {
	uint64_t         id     = 0;
	vk::ShaderModule module = nullptr;
	// ComputeProgramRecord::Key of a recorded compute program, GraphicsStageRecord::Key of a
	// recorded graphics stage, else 0.
	uint64_t record_key = 0;
	// XXH3-64 of the module's SPIR-V (part of a pipeline's fingerprint, see
	// DriverCacheHistory); 0 when unknown.
	uint64_t spirv_hash = 0;

	explicit operator bool() const { return id != 0 && module != nullptr; }
};

// How CreatePipelineInternal builds a pipeline that the driver cache does not hold.
enum class PipelineBuildMode : uint8_t {
	// Optimized, on the calling thread.
	Optimized,
	// Unoptimized on the calling thread; the returned job builds the optimized pipeline.
	UnoptimizedFirst,
	// Nothing on the calling thread; the returned job builds the optimized pipeline.
	Background,
	// Optimized on the calling thread unless the driver cache holds the pipeline; fills the
	// driver cache ahead of the pipeline's use (see PrecompileComputeProgram).
	Precompile,
	// Unoptimized on the calling thread and never optimized: for a pipeline whose optimized
	// build did not finish within the precompile time budget (PrecompileAttempts::TimedOut).
	// Built the way UnoptimizedFirst builds, so that a precompile of it fills the driver's own
	// disk cache for that build.
	Unoptimized,
	// Like Precompile, but a pipeline the previous driver cache provides is not built (the
	// caller reports PrecompileOutcome::Provided and builds it later): a background rebuild of
	// the driver cache builds what the cache it replaces lacks first.
	RebuildStale,
};

// A driver cache that a background rebuild replaces (PipelineCache::UpdateStaleRebuild), and the
// pipelines it was given. While the rebuild runs, pipeline builds probe it before the cache they
// build into; it is never written.
struct PreviousDriverCache {
	vk::PipelineCache                   cache = nullptr;
	std::shared_ptr<DriverCacheHistory> history;
};

// A draw's topology, shader stages (from PipelineCache::GetGraphicsPrograms) and targets.
struct DrawRenderState {
	RenderDepthInfo                      depth_info;
	RenderColorInfo                      color_info[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	uint32_t                             color_count                              = 0;
	// Color targets the pixel program writes.
	uint32_t                             mrt_mask                                 = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable                 = false;
	bool                                 ps_active                                = false;
	// A stage's resources could not be specialized for this draw's guest data; the draw must be
	// skipped (see ResourceSnapshot::unavailable).
	bool                                 unavailable                              = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	// Input: the user-data slots a GPU-read indirect draw patches.
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

// Receives what a precompile build translates, on the thread that builds: the program once it is
// translated, then its module. Neither is called for a program that cannot be built.
class TranslationSink {
public:
	virtual ~TranslationSink() = default;

	virtual void Translated(const ShaderRecompiler::IR::Program& program)       = 0;
	virtual void Compiled(const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                      const ShaderRecompiler::IR::CompiledShaderInfo&     program,
	                      std::span<const uint32_t> spirv, uint64_t spirv_hash) = 0;
};

// The owning renderer serializes access, including saves while the GPU is running.
class PipelineCache {
public:
	// Without a scheduler to retire replaced pipelines, every pipeline is built optimized on
	// first use.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              CommandScheduler* scheduler = nullptr);
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	// Waits for a running background save, then writes the driver cache if it changed. Returns
	// false when a write failed.
	bool Save();
	// Queues a driver-cache build of every compute program and graphics pipeline the title's
	// manifests recorded in earlier sessions or the imported list names, and of every created
	// compute shader without a recorded program (--precompile-pipelines). Needs the renderer's
	// bindless set layout. Recorded and listed builds come first, in first-seen order; the
	// builds run on `thread_count` low-priority threads while the session boots and on
	// `steady_thread_count` once the game renders or no recorded build is left (see
	// UpdatePrecompileThreads); zero keeps `thread_count`.
	void StartPrecompile(uint32_t thread_count, uint32_t steady_thread_count = 0,
	                     bool with_created = true);
	// Builds the recorded programs and graphics pipelines (not the created shaders) like
	// StartPrecompile when the driver cache lacks what this emulator build compiles for them
	// (DriverCacheCoverage: another emulator build or driver, no cache file) and no other run
	// builds them. Once every build has finished, the cache file is written with a coverage
	// record, so the next session of this build starts nothing. Call after EnableStaleRebuild
	// and StartPrecompile.
	void StartBootPrecompile(uint32_t thread_count, uint32_t steady_thread_count);
	// Builds the entries of the pipeline list shipped next to the emulator
	// (pipeline-lists/<title>.kyplist) like StartPrecompile, when no other run has queued them:
	// those whose shaders the game has (or later creates) and that this emulator build has not
	// built into the loaded driver cache before (DriverCacheListed). --no-shared-pipeline-list
	// turns it off. Call after StartBootPrecompile.
	void StartSharedPipelineList(uint32_t thread_count, uint32_t steady_thread_count);
	// Where the list shipped next to the emulator for a title is looked for: next to the
	// executable, or empty when the executable's path is unknown.
	[[nodiscard]] static std::filesystem::path SharedPipelineListPath(const std::string& title_id);
	// Rebuilds the driver cache in the background once a stale entry is on record (a pipeline the
	// cache was given before and no longer provides, which then compiles in every session): at
	// once when earlier sessions found one, else after this session's first. The recorded
	// programs and pipelines (and, with --precompile-pipelines, the created compute shaders) are
	// built into an empty cache on threads like StartPrecompile's, those the loaded cache does not
	// provide first; the session keeps using the loaded cache meanwhile, and pipelines it lacks are
	// built into the new one. Once every build has finished, the new cache replaces it and is
	// written; a session that ends earlier keeps the old file. Call before StartPrecompile.
	void EnableStaleRebuild(uint32_t thread_count, uint32_t steady_thread_count);
	// Translates the programs the title's manifests recorded in earlier sessions, in the order
	// they were first needed, on `thread_count` low-priority threads; the first use of such a
	// program then takes its translation and module instead of translating it on the GPU thread.
	// Zero, or shader dumps and logs, start nothing.
	void StartProgramPreparation(uint32_t thread_count);
	// Unpacks the shaders a title's pipeline lists name out of the game's own files, so that
	// their builds need not wait for the guest to create them (ShaderUnpacker). Call before the
	// renderer starts. --no-shader-unpacking turns it off.
	static void UnpackListedShaders(const std::filesystem::path& game_folder,
	                                const std::filesystem::path& program);
	// Looks after the background builds: timeouts, thread counts, and what follows a finished
	// run. The GPU thread calls it as it records; while the guest does not run yet, whoever waits
	// for the builds does.
	void UpdateBackgroundBuilds();
	// Whether builds run or are queued that a first use would have to wait for: everything but
	// what a cache being replaced still provides.
	[[nodiscard]] bool NeededBuildsLeft();
	// While something waits for the builds, they keep all their threads.
	void SetBuildsAwaited(bool awaited) { m_builds_awaited = awaited; }
	[[nodiscard]] PrecompileProgress::Counts GetBuildCounts() {
		return m_precompile_progress.Get();
	}
	// Shows the progress of the background builds (every run below and above that queues them) on
	// `sign`. Call before any of them starts.
	void ShowBuildProgress(Common::ShaderProgress& sign);
	struct ProgramPreparationCounts {
		// Programs queued, translated, and whose records no longer translate.
		uint64_t queued   = 0;
		uint64_t prepared = 0;
		uint64_t failed   = 0;
		// First uses that took a translation, waited for a running one, or came before the
		// helpers reached the program (translated on the GPU thread).
		uint64_t adopted = 0;
		uint64_t waited  = 0;
		uint64_t missed  = 0;
	};
	[[nodiscard]] ProgramPreparationCounts GetProgramPreparationCounts() const;
	// What the background builds translated for programs no preparation covers (pipeline lists):
	// once StartProgramPreparation ran, the first use of such a program takes it as well.
	struct KeptTranslationCounts {
		uint64_t kept    = 0; // modules
		uint64_t dropped = 0; // modules nobody had needed when the memory limit was reached
		uint64_t taken   = 0; // modules taken at a first use
		uint64_t plans   = 0; // programs whose resource plan was taken at their first use
	};
	[[nodiscard]] KeptTranslationCounts GetKeptTranslationCounts() const;
	// The process is about to end on purpose: running precompile builds are recorded as
	// interrupted (PrecompileAttempts::Interrupt), not as builds that ended the process, and
	// builds that have not reached their driver call stop there.
	void EndPrecompileForExit();
	enum class PrecompileResult : uint8_t {
		Done,
		// The driver cache could not be written.
		SaveFailed,
		// The window was closed; the builds that were running are retried by the next run.
		Interrupted,
	};
	// --precompile-only: builds every recorded program's and pipeline's pipeline on
	// `thread_count` threads and waits for all of them; a build that runs past the time budget
	// is abandoned (and quarantined). Logs the outcome counts and saves the driver cache.
	// `pump` runs about four times a second on the calling thread (window messages); it returns
	// false to stop. Builds that are still running when this returns may never finish: the
	// caller ends the process without joining them.
	PrecompileResult PrecompileAll(uint32_t thread_count, const std::function<bool()>& pump);
	// --export-pipeline-list: writes the title's manifests as a shareable list (no shader code).
	bool ExportPipelineList(const std::filesystem::path& path);
	// Joins the background compiles. Their pipeline layouts reference the renderer's bindless
	// set layout, so the owner calls this before destroying it.
	void StopBackgroundCompiles();

	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr;
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		// The push constant range's stages, which every update names.
		vk::ShaderStageFlags    push_stages;
		bool                    uses_push_descriptors = false;
		bool                    uses_image_heap       = false;
	};

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state);
	// An empty program skips the dispatch. With `missing`, a dispatch whose resources need bytes
	// recorded GPU work still writes is not evaluated: the ranges are appended there and the
	// program is empty; the caller runs the dispatch again once they are written.
	ShaderProgram GetComputeProgram(const HW::ComputeShaderInfo&                regs,
	                                ShaderComputeInputInfo&                     input_info,
	                                std::vector<std::pair<uint64_t, uint64_t>>* missing = nullptr);

	Pipeline& GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state);
	// With --skip-pending-draws: like GetGraphicsPipeline, but returns null when the draw is to
	// be skipped, which only happens when `blocker` is None. A missing pipeline is then built on
	// the background queue, and the draws using it are skipped until it is ready, for at most
	// PendingDrawSkipWindow; afterwards, and for any blocked draw, the lookup waits for it.
	Pipeline* FindGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                               PendingDrawBlocker blocker);
	[[nodiscard]] bool SkipPendingDrawsEnabled() const { return m_skip_pending_draws; }
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);

	// Resource walks of compute dispatches the GPU thread has not reached (ResourceLookahead).
	// A command stream (one per command processor) plans the dispatches of a run of commands
	// that are all written, then kicks the helpers; the dispatch names its command before it
	// asks for its program.
	[[nodiscard]] bool LookaheadEnabled() const;
	void               BeginLookaheadRun(const void* stream);
	void PlanLookaheadDispatch(const void* stream, const void* command,
	                           const HW::ComputeShaderInfo& regs, uint32_t groups_x,
	                           uint32_t groups_y, uint32_t groups_z, bool thread_dimensions,
	                           uint64_t indirect_args_address);
	void PlanLookaheadDraw(const void* stream, const void* command, const HW::VertexShaderInfo& vs,
	                       const HW::PixelShaderInfo& ps);
	void KickLookahead();
	// The command whose programs are asked for next (null after it).
	void SetLookaheadCommand(const void* stream, const void* command);

private:
	friend struct PipelineCacheTestAccess;
	struct ProgramCache;

	// Waits until the program preparation has no queued or running translation (tests).
	void WaitForProgramPreparation();

	// The SPIR-V words kept for first uses (tests).
	void SetKeptTranslationLimit(size_t words);

	// The helpers' jobs (tests); null when the lookahead is off.
	[[nodiscard]] ResourceLookahead* Lookahead() const;

	// A graphics pipeline whose first build runs on the background queue; its handle is null.
	struct PendingBuild {
		uint64_t                              ticket = 0;
		std::chrono::steady_clock::time_point queued;
		uint64_t                              vs_hash       = 0;
		uint64_t                              ps_hash       = 0;
		uint64_t                              skipped_draws = 0;
		bool                                  wait_logged   = false;
	};

	struct GraphicsPipelineKey {
		PipelineRenderingState   rendering;
		std::array<uint64_t, 3>  vertex_shader_ids {};
		uint64_t                 ps_shader_id = 0;
		PipelineVertexInputState vertex_input;
		PipelineStaticParameters static_params;

		bool operator==(const GraphicsPipelineKey& other) const {
			return rendering == other.rendering && vertex_shader_ids == other.vertex_shader_ids &&
			       ps_shader_id == other.ps_shader_id && vertex_input == other.vertex_input &&
			       static_params == other.static_params;
		}
	};

	struct PipelineKeyHash {
		static void Mix(std::size_t& hash, std::size_t value) {
			hash ^= value + static_cast<std::size_t>(0x9e3779b97f4a7c15ull) + (hash << 6u) +
			        (hash >> 2u);
		}
	};

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

	GraphicContext&               m_graphics;
	CommandScheduler*             m_scheduler;
	// Driver simplifications of SPIR-V kept across sessions; destroyed after the program cache,
	// whose helper threads translate too.
	std::unique_ptr<ShaderRecompiler::Spirv::SimplifiedStore> m_simplified_store;
	std::unique_ptr<ProgramCache>                             m_program_cache;
	vk::PipelineCache             m_driver_cache = nullptr;
	std::filesystem::path         m_driver_cache_path;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	// Set when pipelines were created since the last snapshot; a failed write sets it again.
	std::atomic<bool> m_driver_cache_dirty {false};
	// --precompile-only started from an empty driver cache (the file was too large, or
	// --rebuild-pipeline-cache): the file is written only when the precompile has finished.
	bool m_driver_cache_rebuild = false;
	// The pipelines the driver cache file was given (<title>.v1.built), written with it. Shared
	// with builds that may outlive the cache (abandoned precompile builds).
	std::shared_ptr<DriverCacheHistory> m_driver_history;
	std::filesystem::path               m_driver_history_path;
	// What the history file holds: the pipelines of the cache file on disk (by its payload hash,
	// zero without a file) and the stale misses. Written by the cache writer and the GPU thread.
	std::mutex            m_history_file_mutex;
	std::vector<uint64_t> m_history_file_built;
	uint64_t              m_history_file_cache_hash = 0;
	uint64_t              m_history_file_stale      = 0;
	// The history whose pipelines the history file names: stale misses of another (a replaced
	// cache's) are not written to it.
	const DriverCacheHistory* m_history_file_owner = nullptr;
	// The background rebuild of a stale driver cache (EnableStaleRebuild): the empty cache it
	// fills and the pipelines given to that one. Set and cleared on the GPU thread, while no
	// precompile build is queued or running.
	DriverCacheRebuildPolicy              m_rebuild;
	vk::PipelineCache                     m_rebuild_cache = nullptr;
	std::shared_ptr<DriverCacheHistory>   m_rebuild_history;
	std::chrono::steady_clock::time_point m_rebuild_start {};
	uint32_t                              m_rebuild_threads        = 0;
	uint32_t                              m_rebuild_steady_threads = 0;
	std::chrono::steady_clock::time_point m_next_rebuild_check {};
	// DriverCacheCoverage: this emulator build (zero when unknown), the coverage record next to
	// the cache file as read for the loaded data, and whether data was loaded.
	uint64_t                m_build_key = 0;
	std::filesystem::path   m_coverage_path;
	std::optional<DriverCacheCoverage::Record> m_loaded_coverage;
	bool                    m_cache_loaded = false;
	// The build whose recorded entries the driver cache holds (zero: not known to hold them);
	// a cache file written while it is set gets a coverage record. Read by the cache writer.
	std::atomic<uint64_t> m_covered_build {0};
	// A precompile run of the recorded entries is open: its end sets m_covered_build.
	bool                                  m_coverage_run_open = false;
	std::chrono::steady_clock::time_point m_coverage_run_start {};
	std::chrono::steady_clock::time_point m_next_coverage_check {};
	// Driver caches the rebuild replaced; builds that captured them may still run.
	std::vector<vk::PipelineCache> m_replaced_driver_caches;
	// Writes the driver cache off the GPU thread; joined before the cache is destroyed.
	PipelineCacheWriter m_driver_cache_writer;
	std::unordered_map<GraphicsPipelineKey, std::unique_ptr<Pipeline>, GraphicsPipelineKeyHash>
	                                                        m_graphics_pipelines;
	std::unordered_map<uint64_t, std::unique_ptr<Pipeline>> m_compute_pipelines;
	// Optimized builds of pipelines that are in use unoptimized, by compile ticket. Pipelines are
	// never evicted, so the pointers stay valid.
	// First builds that draws are left out for run before optimized builds of pipelines that
	// already draw: drivers whose optimized builds take as long keep the queue full of those.
	static constexpr uint64_t                     PendingBuildOrder = 0;
	static constexpr uint64_t                     OptimizationOrder = 1;
	std::unique_ptr<PipelineCompileQueue>         m_compile_queue;
	std::unordered_map<uint64_t, Pipeline*>       m_pending_optimized;
	std::vector<PipelineCompileQueue::Completion> m_completed;
	// Missing pipelines are built unoptimized first (--async-pipelines).
	bool m_defer_optimization = false;
	// Draws that only change the picture skip pipelines that are still building
	// (--skip-pending-draws).
	bool                                              m_skip_pending_draws = false;
	std::chrono::steady_clock::duration               m_skip_window        = PendingDrawSkipWindow;
	std::unordered_map<const Pipeline*, PendingBuild> m_pending_builds;
	// Compute programs of this title (_PipelineCache/<title>.programs); null without a driver
	// cache file.
	std::unique_ptr<ProgramManifest>        m_manifest;
	// Compute shaders the guest created (_PipelineCache/<title>.v4.created): code and static
	// input without a specialization. Precompile builds those the manifest has no program for
	// with their code-only specialization. Null without a driver cache file.
	std::unique_ptr<ProgramManifest> m_created;
	// Precompile builds that never finished; null without a driver cache file.
	std::unique_ptr<PrecompileAttempts>     m_precompile_attempts;
	// Graphics pipelines of this title and their stages (_PipelineCache/<title>.v9.pipelines),
	// and the code of every shader the guest created (<title>.v5.created); null without a driver
	// cache file.
	std::unique_ptr<PipelineManifest> m_pipeline_manifest;
	std::unique_ptr<ShaderCodeStore>  m_created_code;
	std::string                       m_title_id;
	// The imported pipeline list's entries whose shaders the guest has not created yet
	// (--import-pipeline-list); guarded by m_list_mutex, which also guards queueing from guest
	// threads against the queue's shutdown.
	std::mutex                            m_list_mutex;
	std::unique_ptr<PipelineListResolver> m_list_resolver;
	bool                                  m_list_open = false;
	// The queued recorded and listed builds by the shaders they need (also under m_list_mutex):
	// once the guest has created those, a build goes before the others.
	CreatedShaderBuilds m_created_builds;
	std::atomic<size_t> m_created_moved {0};
	// Keys the imported list predicts (compute program and graphics pipeline records).
	std::unordered_set<uint64_t> m_list_keys;
	// Of those, the ones whose builds finished into the driver cache: by this session or, for the
	// loaded cache data, by earlier sessions of this emulator build (<title>.v1.listed). A
	// background rebuild starts it again for its new cache.
	std::unordered_set<uint64_t> m_list_done;
	std::filesystem::path        m_listed_path;
	// The game's version (param.json), for the pipeline lists.
	std::string m_game_version;
	// The run that builds the list's entries: where the list came from, how many it holds, when
	// it started, and what its builds did. Counters are bumped by precompile workers.
	std::string                           m_list_label;
	std::string                           m_list_game_version;
	size_t                                m_list_entries  = 0;
	bool                                  m_list_run_open = false;
	std::chrono::steady_clock::time_point m_list_run_start {};
	std::chrono::steady_clock::time_point m_next_list_check {};
	std::atomic<uint64_t>                 m_list_compiled {0};
	std::atomic<uint64_t>                 m_list_cached {0};
	std::atomic<uint64_t>                 m_list_skipped {0};
	uint64_t                              m_list_already_built = 0;
	// The shareable list kept next to the cache (<title>.share.kyplist) and the manifest sizes it
	// was last written for.
	std::filesystem::path                   m_share_path;
	std::mutex                              m_share_mutex;
	std::array<size_t, 3>                   m_share_written {};
	std::unique_ptr<ProgramPrecompileQueue> m_precompile_queue;
	PrecompileProgress                      m_precompile_progress;
	// Where the player sees m_precompile_progress (ShowBuildProgress); may be null.
	Common::ShaderProgress* m_build_sign = nullptr;
	// Set by precompile builds that added to the driver cache; the GPU thread checkpoints it.
	std::atomic<bool> m_precompile_dirty {false};
	// A precompile build that runs: when it started, and whether it has finished or timed out
	// (whichever comes first settles it). A build stops before its next driver call once
	// `cancel` is set (it timed out, or the cache stops); a driver call itself cannot be
	// interrupted.
	using PrecompileBuild =
	    std::function<PrecompileOutcome(PipelineBuildMode, const std::atomic<bool>& cancel)>;
	struct RunningPrecompile {
		std::chrono::steady_clock::time_point start;
		std::shared_ptr<std::atomic<bool>>    settled;
		std::shared_ptr<std::atomic<bool>>    cancel;
		std::string                           label;
		PrecompileBuild                       build;
		PipelineBuildMode                     mode  = PipelineBuildMode::Precompile;
		uint64_t                              order = 0;
	};
	// Shared with the precompile jobs: an abandoned job may return after the cache is gone.
	struct PrecompileRuns {
		std::mutex                                      mutex;
		std::unordered_map<uint64_t, RunningPrecompile> running;
		// Abandoned builds still in their driver call.
		std::atomic<uint64_t> abandoned {0};
	};
	std::shared_ptr<PrecompileRuns>       m_precompile_runs = std::make_shared<PrecompileRuns>();
	std::chrono::steady_clock::time_point m_next_timeout_check {};
	// Precompile threads after the boot (StartPrecompile); 0 without a precompile.
	uint32_t m_precompile_steady_threads = 0;
	bool     m_builds_awaited            = false;
	// When a recorded or listed build was last queued (steady clock ticks; queued from guest
	// threads too).
	std::atomic<int64_t> m_last_recorded_enqueue {0};
	// Guest flips seen by UpdatePrecompileThreads: the window it counts, and how many windows
	// in a row had the game rendering.
	uint64_t                                        m_flip_window_start_count = 0;
	std::chrono::steady_clock::time_point           m_flip_window_start {};
	uint32_t                                        m_rendering_windows = 0;
	bool                                            m_game_rendering    = false;
	std::chrono::steady_clock::time_point           m_next_coverage_report {};
	// --precompile-only logs its outcome itself.
	bool m_precompile_only = false;
	// Translated stages of graphics pipelines being precompiled, shared by the pipelines that
	// use them; released when the precompile stops.
	struct PrecompiledStage;
	std::mutex                                                      m_stage_memo_mutex;
	std::unordered_map<uint64_t, std::shared_ptr<PrecompiledStage>> m_stage_memo;
	// Graphics pipelines created this session: from the driver cache or compiled, and whether a
	// record (local or imported) predicted them.
	uint64_t m_graphics_from_cache = 0;
	// Of those, provided by the cache a background rebuild replaces (EnableStaleRebuild).
	uint64_t m_graphics_from_previous = 0;
	uint64_t m_graphics_compiled   = 0;
	uint64_t m_graphics_predicted  = 0;
	uint64_t m_graphics_recorded   = 0;
	// Live compute pipelines the driver cache provided or compiled.
	uint64_t m_compute_from_cache = 0;
	uint64_t m_compute_from_previous = 0;
	uint64_t m_compute_compiled   = 0;
	// Queued precompile builds the renderer stopped for at a program's first use, since their
	// pipeline was needed: run on its own thread, or waited for while a worker ran them.
	struct Stops {
		uint64_t                 count = 0;
		std::chrono::nanoseconds time {0};
	};
	Stops m_expedited_ran;
	Stops m_expedited_waited;
	// Graphics builds the renderer stopped for, by what kept the draw from being left out
	// (PendingDrawBlocker; None: it had been left out for the whole skip window), and the
	// pipelines whose draws were left out until they were there.
	std::array<Stops, PendingDrawBlockerCount> m_draw_stops;
	uint64_t                                   m_late_pipelines = 0;
	uint64_t                                   m_late_draws     = 0;
	double                                     m_late_longest   = 0;
	void CountDrawStop(PendingDrawBlocker blocker, std::chrono::steady_clock::time_point start);

	void InitializeDriverCache();
	// Where pipeline builds go: the driver cache and its history, or while a background rebuild
	// runs, the new cache with the loaded one as the cache to probe first.
	struct BuildTarget {
		vk::PipelineCache                   cache = nullptr;
		std::shared_ptr<DriverCacheHistory> history;
		PreviousDriverCache                 previous;
	};
	[[nodiscard]] BuildTarget CurrentBuildTarget() const;
	// Starts a background rebuild when one is due, and replaces the driver cache with the
	// rebuilt one once it is complete (GPU thread, a few times a minute).
	void UpdateStaleRebuild();
	bool StartStaleRebuild();
	void ReplaceRebuiltDriverCache();
	// Ends the open coverage run once every build has finished (no rebuild running): the cache
	// holds the recorded entries.
	void UpdateCoverageRun();
	void FinishCoverageRun();
	// Recorded compute programs plus graphics pipelines.
	[[nodiscard]] size_t RecordedEntries() const;
	// Counts the windows of guest flips that tell whether the game renders steadily.
	void TrackGameRendering(std::chrono::steady_clock::time_point now);
	void CheckpointDriverCache();
	void LogStaleDriverCache() const;
	// Writes the history file for the cache file whose payload hash is `cache_hash`.
	void WriteDriverHistory(const DriverCacheHistory& history, std::vector<uint64_t> built,
	                        uint64_t cache_hash, uint64_t stale);
	// Stale misses are kept even when the session ends without a save: the next
	// --precompile-only must see them. Writes the history file when they changed.
	void PersistStaleMisses();
	// --precompile-only found stale entries: replaces the driver cache with an empty one for a
	// second precompile pass (written when it finishes, as a rebuild). Needs every precompile
	// build joined.
	bool StartEmptyDriverCache();
	// Snapshots the driver cache and writes it to m_driver_cache_path through a temporary file.
	// Safe on any thread while the cache lives: the driver synchronizes the cache object.
	bool WriteDriverCache();
	void DeferOptimization(Pipeline& pipeline, PipelineCompileQueue::Job job);
	void InstallOptimizedPipelines();
	void SetManifest(std::unique_ptr<ProgramManifest> manifest);
	// Records every graphics stage permutation and pipeline from now on in `manifest`.
	void SetPipelineManifest(std::unique_ptr<PipelineManifest> manifest);
	// Records every compute shader the guest creates from now on in `created`.
	void SetCreatedShaders(std::unique_ptr<ProgramManifest> created);
	// Queues the manifest's programs (unless not `with_recorded`), the list's entries and,
	// `with_created`, the created shaders without one, on a new queue unless one exists.
	void QueuePrecompile(uint32_t thread_count, bool with_created = true,
	                     bool with_recorded = true);
	// `position` is the record's FirstSeenPosition: recorded and listed builds run in that order,
	// those whose shaders the guest has created first, and all of them before the created shaders
	// without a record (code_only). Called with m_list_mutex held.
	void EnqueuePrecompile(std::shared_ptr<const ComputeProgramRecord> record, bool code_only,
	                       uint64_t position);
	void EnqueuePrecompile(std::shared_ptr<const GraphicsPipelineRecord>           record,
	                       std::vector<std::shared_ptr<const GraphicsStageRecord>> stages,
	                       uint64_t                                                position);
	// Queues a build under the attempts rules: quarantined keys are skipped, and a key whose
	// optimized build timed out is built unoptimized instead. Returns whether it was queued.
	bool EnqueuePrecompileJob(uint64_t key, std::string label, PrecompileBuild build,
	                          uint64_t order);
	// `requeue`: the key's job runs again (PrecompileOutcome::Provided).
	void EnqueuePrecompileJob(uint64_t key, std::string label, PrecompileBuild build,
	                          PipelineBuildMode mode, uint64_t order, bool requeue = false);
	// Finishes a program's precompile build before the program's first use, if one is queued (run
	// here) or running (waited for), and counts and logs the stop.
	void ExpeditePrecompile(uint64_t key, uint64_t shader_hash);
	// Abandons the precompile builds that ran past the time budget.
	void CheckPrecompileTimeouts();
	// Boot threads while recorded or listed builds are left (or were queued less than a while
	// ago) and the game is not rendering steadily, else the steady thread count.
	void        UpdatePrecompileThreads();
	void        QueueResolved(PipelineListResolver::Resolved resolved);
	// The order of a recorded or listed build at `position` that needs `shaders`.
	uint64_t RecordedOrder(uint64_t key, uint64_t position, std::span<const ShaderCodeId> shaders);
	void        ImportPipelineList();
	// Moves the precompile queue out (null when none), so that created shaders stop queueing
	// into it.
	std::unique_ptr<ProgramPrecompileQueue> TakePrecompileQueue();
	// Logs the list run's outcome once its queued builds have finished.
	void UpdateListRun();
	// A list build finished (worker thread).
	void NoteListBuild(uint64_t key, PrecompileOutcome outcome);
	// Writes <title>.share.kyplist when the manifests grew since it was written (cache writer
	// thread, or at the end of the session).
	void        WriteShareList();
	void        SetCreatedCode(std::unique_ptr<ShaderCodeStore> store);
	void        ReleasePrecompiledStages();
	static bool TranslateRecordedStage(GraphicContext& graphics, const GraphicsStageRecord& record,
	                                   PrecompiledStage& out, TranslationSink* sink = nullptr);
	PrecompileOutcome
	PrecompileGraphicsPipeline(const GraphicsPipelineRecord&                               record,
	                           std::span<const std::shared_ptr<const GraphicsStageRecord>> stages,
	                           PipelineBuildMode mode, const BuildTarget& target,
	                           const std::atomic<bool>* cancel = nullptr);
	void LogCoverage();
	// Adds a pipeline the cache is about to create to the pipeline manifest.
	void RecordGraphicsPipeline(const GraphicsPipelineKey& key, const DrawRenderState& state);

	void LogPrecompileStats(const char* when);
	// Returns the pipeline of a pending first build, or null when the draw may skip it.
	Pipeline* ResolvePendingBuild(Pipeline& pipeline, PendingDrawBlocker blocker);
};

inline uint64_t PipelineCompileHandle(vk::Pipeline pipeline) {
	return std::bit_cast<uint64_t>(static_cast<VkPipeline>(pipeline));
}

inline vk::Pipeline PipelineFromCompileHandle(uint64_t handle) {
	return std::bit_cast<VkPipeline>(handle);
}

void LogPipelineTrace(const char* phase, uint64_t vertex_program_id, uint64_t pixel_program_id);
// Creates the pipeline layout and the pipeline as `mode` says. Unless the build is Optimized,
// the pipeline may be unoptimized or (Background) still null; the returned job then builds the
// optimized one (see PipelineCache::DeferOptimization). `history` (optional) learns which
// pipelines went through `driver_cache` and counts probes that missed one of them. Every mode but
// Precompile and Unoptimized first probes `previous.cache` (if any), whose history counts its
// stale misses; a pipeline it provides is not built into `driver_cache`, and `from_previous`
// (optional) tells so.
PipelineCompileQueue::Job CreatePipelineInternal(
    GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
    const PipelineRenderingState& rendering, const PipelineVertexInputState& vertex_input,
    const DrawRenderState& state, const PipelineStaticParameters& static_params,
    vk::PipelineCache driver_cache, PipelineBuildMode mode, bool* from_driver_cache = nullptr,
    const std::atomic<bool>* cancel = nullptr, std::shared_ptr<DriverCacheHistory> history = {},
    const PreviousDriverCache& previous = {}, bool* from_previous = nullptr);
PipelineCompileQueue::Job
CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                       const ShaderComputeInputInfo& input_info, vk::ShaderModule compute_module,
                       vk::PipelineCache driver_cache, PipelineBuildMode mode,
                       bool* from_driver_cache = nullptr, const std::atomic<bool>* cancel = nullptr,
                       std::shared_ptr<DriverCacheHistory> history = {},
                       const PreviousDriverCache& previous = {}, bool* from_previous = nullptr);

// Translates a recorded compute program as PipelineCache::GetComputeProgram would and builds
// its pipeline through `driver_cache`, so that the pipeline cache finds it there on first use.
// Thread-safe; touches no guest state. `spirv_hash` receives the hash of the module.
// With `code_only`, the record's specialization is ignored and the module is built for
// ShaderRecompiler::IR::CodeOnlySpecialization of the translated program (a created shader that
// no dispatch has specialized yet).
// `sink` (optional) receives the translation before the pipeline is built.
// `mode` is Precompile, Unoptimized for a program whose optimized build timed out, or
// RebuildStale (reports Provided when `previous` provides the pipeline). Once `cancel` is set,
// the build stops before its next driver call (and reports TimedOut).
PrecompileOutcome PrecompileComputeProgram(GraphicContext& graphics, vk::PipelineCache driver_cache,
                                           const ComputeProgramRecord& record,
                                           uint64_t* spirv_hash = nullptr, bool code_only = false,
                                           PipelineBuildMode mode = PipelineBuildMode::Precompile,
                                           const std::atomic<bool>*            cancel   = nullptr,
                                           std::shared_ptr<DriverCacheHistory> history  = {},
                                           const PreviousDriverCache&          previous = {},
                                           TranslationSink*                    sink     = nullptr);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
