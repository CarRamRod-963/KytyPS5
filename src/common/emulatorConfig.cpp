#include "common/emulatorConfig.h"

#include "common/assert.h"
#include "common/debugCounters.h"

#include <algorithm>
#include <memory>

namespace Config {

static std::unique_ptr<ConfigOptions> g_config;

void Initialize() {
	EXIT_IF(g_config != nullptr);

	g_config = std::make_unique<ConfigOptions>();
}

void Shutdown() {
	Common::DebugCounters::SetEnabled(false);
	g_config.reset();
}

void Load(const ConfigOptions& cfg) {
	EXIT_IF(g_config == nullptr);
	EXIT_IF(cfg.user_name.empty() || cfg.user_name.size() > MAX_USER_NAME_LENGTH);
	EXIT_IF(!IsConfiguredUserIdValid(cfg.user_id));
	EXIT_IF(cfg.controller_speaker_volume > 100 || cfg.controller_vibration_intensity > 100);
	EXIT_IF(cfg.keyboard_player > static_cast<uint32_t>(MAX_PLAYERS));

	*g_config = cfg;
	Common::DebugCounters::SetEnabled(cfg.perf_overlay_enabled);
}

uint32_t GetScreenWidth() {
	return g_config->screen_width;
}

uint32_t GetScreenHeight() {
	return g_config->screen_height;
}

const std::string& GetUserName() {
	return g_config->user_name;
}

int32_t GetUserId() {
	return g_config->user_id;
}

const std::string& GetAudioInputDevice() {
	return g_config->audio_input_device;
}

AudioOutput GetAudioOutput() {
	return g_config->audio_output;
}

bool Audio3dEnabled() {
	return g_config->audio_3d_enabled;
}

const std::optional<ControllerColor>& GetControllerColor() {
	return g_config->controller_color;
}

uint32_t GetControllerSpeakerVolume() {
	return g_config->controller_speaker_volume;
}

uint32_t GetControllerVibrationIntensity() {
	return g_config->controller_vibration_intensity;
}

uint32_t GetKeyboardPlayer() {
	return g_config->keyboard_player;
}

int32_t GetPlayerUserId(int player) {
	return g_config->user_id + player * PLAYER_USER_ID_STEP;
}

int GetPlayerFromUserId(int32_t user_id) {
	for (int player = 0; player < MAX_PLAYERS; player++) {
		if (user_id == GetPlayerUserId(player)) {
			return player;
		}
	}
	return -1;
}

bool IsGuestUserId(int32_t user_id) {
	return GetPlayerFromUserId(user_id) > 0;
}

PresentMode GetPresentMode() {
	return g_config->present_mode;
}

int32_t GetGpuIndex() {
	return g_config->gpu_index;
}

bool FullscreenEnabled() {
	return g_config->fullscreen_enabled;
}

bool HdrEnabled() {
	return g_config->hdr_enabled;
}

bool HideCursorEnabled() {
	return g_config->hide_cursor_enabled;
}

bool StretchEnabled() {
	return g_config->stretch_enabled;
}

bool VrEnabled() {
	return g_config->vr_enabled;
}

bool Ps5ProEnabled() {
	return g_config->pro_enabled;
}

PssrUpscaler GetPssrUpscaler() {
	return g_config->pssr_upscaler;
}

const std::filesystem::path& GetDlssFolder() {
	return g_config->dlss_folder;
}

uint32_t GetDlssPreset() {
	return g_config->dlss_preset;
}

const std::filesystem::path& GetFsrFolder() {
	return g_config->fsr_folder;
}

bool AmdCpuEnabled() {
	return g_config->amd_cpu_enabled;
}

bool GuestTscEnabled() {
	return g_config->guest_tsc_enabled;
}

uint32_t GetVblankFrequency() {
	return std::clamp(g_config->vblank_frequency, 30u, 360u);
}

uint32_t GetConsoleLanguage() {
	return g_config->console_language;
}

bool VulkanValidationEnabled() {
	return g_config->vulkan_validation_enabled;
}

bool IsNetworkConnected() {
	return g_config->network_connected;
}

bool PsnEmulationEnabled() {
	return g_config->psn_emulation_enabled;
}

bool ShaderValidationEnabled() {
	return g_config->shader_validation_enabled;
}

LogDirection GetShaderLogDirection() {
	return g_config->shader_log_direction;
}

std::filesystem::path GetShaderLogFolder() {
	return g_config->shader_log_folder;
}

bool CommandBufferDumpEnabled() {
	return g_config->command_buffer_dump_enabled;
}

std::filesystem::path GetCommandBufferDumpFolder() {
	return g_config->command_buffer_dump_folder;
}

bool GraphicsDebugDumpEnabled() {
	return g_config->graphics_debug_dump_enabled;
}

LogDirection GetPrintfDirection() {
	return g_config->printf_direction;
}

std::filesystem::path GetPrintfOutputFile() {
	return g_config->printf_output_file;
}

bool ProfilerEnabled() {
	return g_config->profiler_enabled;
}

bool SpirvDebugPrintfEnabled() {
	return g_config->spirv_debug_printf_enabled;
}

bool GpuAssistedValidationEnabled() {
	return g_config->gpu_assisted_validation_enabled && g_config->vulkan_validation_enabled;
}

bool RenderDocEnabled() {
	return g_config->renderdoc_enabled;
}

bool ReadbackLinearImagesEnabled() {
	return g_config->readback_linear_images;
}

bool ReadbackTiledImagesEnabled() {
	return g_config->readback_tiled_images;
}

bool ReadbackStorageImagesEnabled() {
	return g_config->readback_storage_images;
}

bool SyncRawImageBuffersEnabled() {
	return g_config->sync_raw_image_buffers;
}

uint32_t GetFlushDraws() {
	return g_config->flush_draws;
}

bool AsyncPipelinesEnabled() {
	return g_config->async_pipelines_enabled;
}

bool SkipPendingDrawsEnabled() {
	return g_config->skip_pending_draws;
}

uint32_t LookaheadThreads() {
	return g_config->lookahead_threads;
}

uint32_t PrepareThreads() {
	return g_config->prepare_threads;
}

bool SerializeDispatchesEnabled() {
	return g_config->serialize_dispatches;
}

bool PrecompilePipelinesEnabled() {
	return g_config->precompile_pipelines;
}

bool PrecompileOnlyEnabled() {
	return g_config->precompile_only;
}

bool RebuildPipelineCacheEnabled() {
	return g_config->rebuild_pipeline_cache;
}

bool StalePipelineRebuildEnabled() {
	return g_config->stale_pipeline_rebuild;
}

bool BootPrecompileEnabled() {
	return g_config->boot_precompile;
}

bool SharedPipelineListEnabled() {
	return g_config->shared_pipeline_list;
}

bool ShaderUnpackingEnabled() {
	return g_config->shader_unpacking;
}

bool ShaderBuildWaitEnabled() {
	return g_config->shader_build_wait;
}

bool ShaderProgressEnabled() {
	return g_config->shader_progress;
}

bool GpuCoreReservationEnabled() {
	return g_config->gpu_core_reservation;
}

bool GpuThreadPriorityEnabled() {
	return g_config->gpu_thread_priority;
}

bool PowerThrottlingOptOutEnabled() {
	return g_config->power_throttling_opt_out;
}

bool SelectionFeedbackEnabled() {
	return g_config->selection_feedback;
}

bool BlockCompactionEnabled() {
	return g_config->block_compaction;
}

bool GpuCheckpointsEnabled() {
	return g_config->gpu_checkpoints;
}

bool LazyBdaSyncEnabled() {
	return g_config->lazy_bda_sync;
}

bool GpuIdleSubmitEnabled() {
	return g_config->gpu_idle_submit;
}

bool DeferredReadbacksEnabled() {
	return g_config->deferred_readbacks;
}

bool PositionedTimestampsEnabled() {
	return g_config->positioned_timestamps;
}

bool NarrowReadbacksChosen() {
	return g_config->narrow_readbacks.has_value();
}

bool NarrowReadbacksEnabled() {
	return NarrowReadbacks(*g_config);
}

bool GuestThreadReadbacksEnabled() {
	return g_config->guest_thread_readbacks;
}

bool VulkanRecordingThreadEnabled() {
	return g_config->vulkan_recording_thread;
}

std::filesystem::path ExportPipelineListPath() {
	return g_config->export_pipeline_list;
}

std::filesystem::path ImportPipelineListPath() {
	return g_config->import_pipeline_list;
}

bool TessellationEnabled() {
	return g_config->tessellation_enabled;
}

bool OcclusionQueriesEnabled() {
	return g_config->occlusion_queries_enabled;
}

bool RelaxedShaderFloatEnabled() {
	return g_config->relaxed_shader_float;
}

bool EmulateWave64Enabled() {
	return g_config->emulate_wave64;
}

MaximalReconvergence GetMaximalReconvergence() {
	return g_config->maximal_reconvergence;
}

InPlaceReadbacks GetInPlaceReadbacks() {
	return g_config->in_place_readbacks;
}

MemoryReclaim GetMemoryReclaim() {
	return g_config->memory_reclaim;
}

bool PageableMemoryEnabled() {
	return g_config->pageable_memory;
}

bool OverLimitCollectionEnabled() {
	return g_config->over_limit_collection;
}

bool SkipOverwrittenTexturesEnabled() {
	return g_config->skip_overwritten_textures;
}

bool ShaderSimplificationDisabled() {
	return g_config->no_shader_simplification ||
	       g_config->shader_simplification == ShaderSimplification::Off;
}

ShaderSimplification GetShaderSimplification() {
	return ShaderSimplificationDisabled() ? ShaderSimplification::Off
	                                      : g_config->shader_simplification;
}

bool SubgroupScopeFencesEnabled() {
	return g_config->subgroup_scope_fences;
}

bool LaneLocalWave64Enabled() {
	return g_config->lane_local_wave64;
}

bool Wave32LaneGroupsEnabled() {
	return g_config->wave32_lane_groups;
}

bool MeshLayerInBlockEnabled() {
	return g_config->mesh_layer_in_block;
}

bool MeshOutputsAtEntryEnabled() {
	return g_config->mesh_outputs_at_entry;
}

bool NativeHalfRteEnabled() {
	return g_config->native_half_rte;
}

MeshLayerWindows GetMeshLayerWindows() {
	return g_config->mesh_layer_windows;
}

bool LogPipelineExecutables() {
	return g_config->log_pipeline_executables;
}

bool RequiredLaneWidthsEnabled() {
	return g_config->required_lane_widths;
}

bool QuadHelperReadsEnabled() {
	return g_config->quad_helper_reads;
}

bool BcStorageShadowEnabled() {
	return g_config->bc_storage_shadow || g_config->force_bc_storage_shadow;
}

bool BcStorageShadowForced() {
	return g_config->force_bc_storage_shadow;
}

bool NativeRtEnabled() {
	return g_config->native_rt;
}

bool LodStatsEnabled() {
	return g_config->lod_stats_enabled;
}

bool TrophyEnabled() {
	return g_config->trophy_enabled;
}

uint32_t GetTrophyDurationSeconds() {
	return std::clamp(g_config->trophy_duration_seconds, 5u, 10u);
}

bool PlayGoHackEnabled() {
	return g_config->playgo_hack_enabled;
}

bool SkipNoticeScreen() {
	return g_config->skip_notice_screen;
}

const std::string& GetLaunchActivity() {
	return g_config->launch_activity;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool RedZoneProtectionEnabled() {
	return g_config->red_zone_protection_enabled;
}
#endif

const Keymap& GetKeymap() {
	return g_config->keymap;
}

const std::vector<std::string>& GetGuestArguments() {
	return g_config->guest_arguments;
}

} // namespace Config
