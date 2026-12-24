#ifndef KYTY_COMMON_EMULATOR_CONFIG_H_
#define KYTY_COMMON_EMULATOR_CONFIG_H_

#include "common/common.h"

#include <cstddef>
#include <array>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace Config {

void Initialize();
void Shutdown();

struct Lifecycle {
	static constexpr const char* name       = "Config";
	static constexpr auto        initialize = Config::Initialize;
	static constexpr auto        shutdown   = Config::Shutdown;
};

enum class LogDirection { Silent, Console, File };

enum class PresentMode { Fifo, Mailbox, Immediate };

enum class PssrUpscaler { Linear, DLSS, FSR };

// Values are the speaker types games read.
enum class AudioOutput { TV, AVReceiver, SoundBar, Headphones };

// --maximal-reconvergence: Auto requests it except on drivers whose compiler mishandles it.
enum class MaximalReconvergence { Auto, On, Off };
// --shader-simplification (GPU test): which steps of the driver simplification of emitted shaders
// run. Full = every step; NoLoads keeps guarded (bounds-checked) loads guarded; NoPeephole, NoCse
// and NoSink leave out that step; Off = no simplification (--no-shader-simplification).
enum class ShaderSimplification { Full, NoLoads, NoPeephole, NoCse, NoSink, Off };

// --in-place-readbacks: Auto reads GPU-written bytes through host-readable device memory only up
// to the size where that is faster than a GPU copy on this host (measured at startup).
enum class InPlaceReadbacks { Auto, On, Off };

// --mesh-layer-windows: draw layered mesh draws in windows of 8 layers. Auto does so where a
// startup probe finds that the driver keeps only the low 3 bits of a mesh shader's Layer.
enum class MeshLayerWindows { Auto, On, Off };
// --memory-reclaim: free images the frame has not used when device memory has no room for a game
// buffer (Buffers) or for any image or game buffer (Failure), before it would go to host memory.
// Nothing happens while the driver finds memory.
enum class MemoryReclaim { Off, Buffers, Failure };

using Keymap = std::vector<std::string>;
using ControllerColor = std::array<uint8_t, 3>;

constexpr uint32_t DEFAULT_CONSOLE_LANGUAGE = 1;
constexpr uint32_t MAX_CONSOLE_LANGUAGE     = 30;
constexpr std::size_t MAX_USER_NAME_LENGTH = 16;
constexpr int32_t DEFAULT_USER_ID           = 1000;

constexpr int     MAX_PLAYERS         = 4;
constexpr int32_t PLAYER_USER_ID_STEP = 0x100;
constexpr int32_t MAX_USER_ID =
    std::numeric_limits<int32_t>::max() - (MAX_PLAYERS - 1) * PLAYER_USER_ID_STEP;

constexpr bool IsConfiguredUserIdValid(int32_t user_id) {
	constexpr int32_t USER_ID_EVERYONE = 0xfe;
	constexpr int32_t USER_ID_SYSTEM   = 0xff;
	return user_id >= 0 && user_id <= MAX_USER_ID && user_id != USER_ID_EVERYONE &&
	       user_id != USER_ID_SYSTEM;
}

struct ConfigOptions {
	uint32_t               screen_width                = 1280;
	uint32_t               screen_height               = 720;
	std::string            user_name                   = "Kyty";
	int32_t                user_id                     = DEFAULT_USER_ID;
	std::string            audio_input_device;
	AudioOutput            audio_output                = AudioOutput::TV;
	bool                   audio_3d_enabled            = false;
	std::optional<ControllerColor> controller_color;
	uint32_t               controller_speaker_volume      = 50;
	uint32_t               controller_vibration_intensity = 100;
	// 0 shares player 1 with the first gamepad; 1..MAX_PLAYERS dedicates that player to the keyboard.
	uint32_t               keyboard_player                = 0;
	PresentMode            present_mode                = PresentMode::Mailbox;
	int32_t                gpu_index                   = -1;
	bool                   fullscreen_enabled          = false;
	bool                   hdr_enabled                 = false;
	bool                   hide_cursor_enabled         = false;
	bool                   stretch_enabled             = false;
	bool                   splash_enabled              = true;
	bool                   vr_enabled                  = false;
	bool                   pro_enabled                 = false;
	PssrUpscaler           pssr_upscaler               = PssrUpscaler::Linear;
	std::filesystem::path  dlss_folder;
	uint32_t               dlss_preset                 = 0; // 0 is the model default
	std::filesystem::path  fsr_folder;
	bool                   amd_cpu_enabled             = false;
	bool                   guest_tsc_enabled           = false;
	bool                   network_connected           = false;
	bool                   psn_emulation_enabled       = false;
	uint32_t               vblank_frequency            = 60;
	uint32_t               console_language            = DEFAULT_CONSOLE_LANGUAGE;
	bool                   vulkan_validation_enabled   = false;
	bool                   shader_validation_enabled   = false;
	LogDirection           shader_log_direction        = LogDirection::Silent;
	std::filesystem::path  shader_log_folder           = "_Shaders";
	bool                   command_buffer_dump_enabled = false;
	std::filesystem::path  command_buffer_dump_folder  = "_Buffers";
	bool                   graphics_debug_dump_enabled = false;
	LogDirection           printf_direction            = LogDirection::Silent;
	std::filesystem::path  printf_output_file          = "_kyty.txt";
	bool                   profiler_enabled            = false;
	bool                   spirv_debug_printf_enabled  = false;
	bool                   gpu_assisted_validation_enabled = false;
	bool                   renderdoc_enabled           = false;
	bool                   readback_linear_images      = false;
	bool                   readback_tiled_images       = false;
	bool                   readback_storage_images     = false;
	bool                   sync_raw_image_buffers      = false;
	uint32_t               flush_draws                 = 0; // 0 is off
	bool                   async_pipelines_enabled     = true;
	// Draws that only change the picture are left out while their pipelines are built.
	bool                   skip_pending_draws              = true;
	bool                   serialize_dispatches            = false;
	bool                   precompile_pipelines            = false;
	bool                   precompile_only                 = false;
	bool                   rebuild_pipeline_cache          = false;
	// A session rebuilds a driver cache with stale entries in the background.
	bool                   stale_pipeline_rebuild          = true;
	// A session whose driver cache lacks what the recorded manifests need (another emulator
	// build or driver, no cache file) builds them in the background from the boot.
	bool                   boot_precompile                 = true;
	// A session builds the entries of the pipeline list shipped next to the emulator
	// (pipeline-lists/<title>.kyplist) in the background.
	bool shared_pipeline_list = true;
	// The shaders the pipeline lists name are unpacked from the game's own files before the
	// renderer starts, so that their pipelines can be built before the game creates them.
	bool shader_unpacking = true;
	// The game starts once the pipelines that are known to be missing are built; the player can
	// start it at once.
	bool shader_build_wait = true;
	// The overlay and the window title show the progress of the background pipeline builds.
	bool shader_progress = true;
	// The GPU command processor thread reserves a CPU core (Common::Thread::ReserveCore...).
	bool                   gpu_core_reservation            = true;
	// The GPU command processor thread runs above normal priority (--gpu-thread-priority).
	bool gpu_thread_priority = false;
	// The process asks Windows not to throttle it in the background (--allow-power-throttling:
	// the system's default).
	bool power_throttling_opt_out = true;
	// GPU-selected texture tables bind long unselected candidates as null descriptors.
	bool                   selection_feedback              = true;
	// Game buffers move out of nearly empty blocks of device memory, so that those can be freed.
	bool                   block_compaction                = true;
	// VK_NV_device_diagnostic_checkpoints markers before each draw and dispatch, so that a lost
	// device names the last commands the GPU reached.
	bool                   gpu_checkpoints                 = false;
	// BDA synchronizations upload guest stores only into buffers shaders read by address
	// (--no-lazy-bda-sync: into every buffer, as before).
	bool                   lazy_bda_sync                   = true;
	// Submits recorded work before the next label when the GPU has finished everything submitted.
	bool gpu_idle_submit = true;
	// A packet that needs bytes the GPU still writes is put off while another guest queue can
	// run, instead of waiting for the GPU.
	bool deferred_readbacks = true;
	// A GPU timestamp that opens a segment of work is taken when the GPU starts on that work.
	bool positioned_timestamps = true;
	// Readbacks for stores and resource walks take only the tracker pages they ask for
	// (--no-narrow-readbacks: the 512 KiB window guest read faults take). The many small
	// readbacks pay off only when guest threads copy them, so without a choice of its own
	// (--narrow-readbacks, --no-narrow-readbacks) this follows guest_thread_readbacks.
	std::optional<bool> narrow_readbacks;
	// A guest thread waiting for a readback copies the bytes from the buffer's mapping itself
	// when the GPU thread has nothing to record for it (--no-guest-thread-readbacks: the GPU
	// thread serves every request).
	bool guest_thread_readbacks = true;
	// The GPU thread's Vulkan recording calls are made by a thread of their own
	// (graphics/host_gpu/vulkanRecording.h; --no-vulkan-recording-thread: by the GPU thread).
	bool vulkan_recording_thread = true;
	// --export-pipeline-list / --import-pipeline-list (empty = off).
	std::filesystem::path  export_pipeline_list;
	std::filesystem::path  import_pipeline_list;
	uint32_t               lookahead_threads               = 2;
	uint32_t               prepare_threads                 = 2;
	bool                   tessellation_enabled        = false;
	// Guest occlusion queries count samples on the GPU (--no-occlusion-queries: always visible).
	bool                   occlusion_queries_enabled       = true;
	bool                   relaxed_shader_float        = false;
	bool                   emulate_wave64                  = false;
	MaximalReconvergence   maximal_reconvergence           = MaximalReconvergence::Auto;
	InPlaceReadbacks       in_place_readbacks              = InPlaceReadbacks::Auto;
	MemoryReclaim          memory_reclaim                  = MemoryReclaim::Failure;
	// VK_EXT_memory_priority and VK_EXT_pageable_device_local_memory where available.
	bool                   pageable_memory                 = true;
	// The texture cache frees images at once while usage is above the device memory limit.
	bool                   over_limit_collection           = true;
	// Textures of GPU-selected descriptor tables whose memory the game has written other images
	// over since bind as null instead of keeping an image each (MemoryWriters). Needs the selection
	// feedback, which shows whether the shaders select such textures.
	bool                   skip_overwritten_textures       = false;
	bool                   no_shader_simplification        = false;
	ShaderSimplification   shader_simplification           = ShaderSimplification::Full;
	// Log the lane width the GPU driver runs each guest shader stage with.
	bool                   log_pipeline_executables        = false;
	// Graphics stages translated for a fixed lane width require it where the GPU could pick
	// another (--no-required-lane-widths: the driver picks).
	bool                   required_lane_widths            = true;
	// On AMD GPUs, workgroups of more than one subgroup get only relaxed atomics and
	// subgroup-scope memory barriers from the emulator (--no-subgroup-scope-fences: as on other
	// GPUs, for an A/B test).
	bool                   subgroup_scope_fences           = true;
	// On AMD GPUs, mesh shaders write Layer as a block member and allocate their outputs before
	// the guest program (--no-mesh-layer-block, --no-mesh-outputs-at-entry: as on other GPUs).
	bool                   mesh_layer_in_block             = true;
	// Wave32 shaders of stages whose host subgroup may hold more than 32 lanes treat each group
	// of 32 lanes as a guest wave (--no-wave32-lane-groups: one wave per subgroup, diagnostic).
	bool                   wave32_lane_groups              = true;
	bool                   mesh_outputs_at_entry           = true;
	// On GPUs with 32-lane subgroups, wave64 compute shaders whose lanes do not depend on the other
	// half of their wave run one lane per invocation (--no-lane-local-wave64: two, as the others).
	bool lane_local_wave64 = true;
	// On AMD GPUs with 16-bit float controls, floats convert to halves natively, rounding to
	// nearest even (--no-native-half-rte: integer arithmetic, for an A/B test).
	bool                   native_half_rte                 = true;
	MeshLayerWindows       mesh_layer_windows              = MeshLayerWindows::Auto;
	// Quad DPP permutes of pixel shaders read through quad operations, which include helper
	// invocations (--no-quad-helper-reads: subgroup shuffles as before).
	bool                   quad_helper_reads               = true;
	// --bc-storage-shadow: BC images serve storage views the device refuses for their format from
	// an uncompressed shadow image. Off by default (such views are created anyway): the shadow
	// copies a whole level back after each write, and no defect was traced to the refusals.
	bool                   bc_storage_shadow               = false;
	// Diagnostic: serve every storage view of a BC image from the shadow, also where the device
	// supports storage for the format.
	bool                   force_bc_storage_shadow         = false;
	bool                   native_rt                   = false;
	bool                   lod_stats_enabled           = false;
	bool                   trophy_enabled              = true;
	uint32_t               trophy_duration_seconds     = 6;
	bool                   perf_overlay_enabled            = false;
	bool                   playgo_hack_enabled         = false;
	bool                   skip_notice_screen          = false;
	std::string            launch_activity;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	bool red_zone_protection_enabled = false;
#endif
	Keymap keymap;
	// Ordinary boots need a non-null argv[0]; --guest-exec supplies the caller's arguments.
	std::vector<std::string> guest_arguments {""};
};

void Load(const ConfigOptions& cfg);

uint32_t GetScreenWidth();
uint32_t GetScreenHeight();
const std::string& GetUserName();
int32_t  GetUserId();
const std::string& GetAudioInputDevice();
AudioOutput GetAudioOutput();
bool Audio3dEnabled();
const std::optional<ControllerColor>& GetControllerColor();
uint32_t GetControllerSpeakerVolume();
uint32_t GetControllerVibrationIntensity();
uint32_t GetKeyboardPlayer();
// Player 0 is the configured user; later players derive their IDs from it.
int32_t  GetPlayerUserId(int player);
// Returns -1 when the user ID does not belong to any player.
int      GetPlayerFromUserId(int32_t user_id);
// Players after the first are guests: they have no profile, trophies or NP account.
bool     IsGuestUserId(int32_t user_id);
PresentMode GetPresentMode();
int32_t GetGpuIndex();
bool     FullscreenEnabled();
bool     HdrEnabled();
bool     HideCursorEnabled();
bool     StretchEnabled();
bool     VrEnabled();
bool     Ps5ProEnabled();
PssrUpscaler GetPssrUpscaler();
const std::filesystem::path& GetDlssFolder();
uint32_t GetDlssPreset();
const std::filesystem::path& GetFsrFolder();
bool     AmdCpuEnabled();
bool     GuestTscEnabled();
bool     IsNetworkConnected();
bool     PsnEmulationEnabled();
uint32_t GetVblankFrequency();
uint32_t GetConsoleLanguage();
bool     VulkanValidationEnabled();

bool                   ShaderValidationEnabled();
LogDirection           GetShaderLogDirection();
std::filesystem::path  GetShaderLogFolder();

bool                  CommandBufferDumpEnabled();
std::filesystem::path GetCommandBufferDumpFolder();

bool GraphicsDebugDumpEnabled();

LogDirection          GetPrintfDirection();
std::filesystem::path GetPrintfOutputFile();

bool ProfilerEnabled();

bool SpirvDebugPrintfEnabled();

bool GpuAssistedValidationEnabled();

bool RenderDocEnabled();
bool ReadbackLinearImagesEnabled();
bool ReadbackTiledImagesEnabled();
bool ReadbackStorageImagesEnabled();
bool SyncRawImageBuffersEnabled();
uint32_t GetFlushDraws();
bool AsyncPipelinesEnabled();
bool     SkipPendingDrawsEnabled();
bool     SerializeDispatchesEnabled();
bool     PrecompilePipelinesEnabled();
bool     PrecompileOnlyEnabled();
bool     RebuildPipelineCacheEnabled();
bool     StalePipelineRebuildEnabled();
bool     BootPrecompileEnabled();
bool                  SharedPipelineListEnabled();
bool                  ShaderUnpackingEnabled();
bool                  ShaderBuildWaitEnabled();
bool                  ShaderProgressEnabled();
bool     GpuCoreReservationEnabled();
bool                  GpuThreadPriorityEnabled();
bool                  PowerThrottlingOptOutEnabled();
bool     SelectionFeedbackEnabled();
bool     BlockCompactionEnabled();
bool     GpuCheckpointsEnabled();
bool     LazyBdaSyncEnabled();
bool                  GpuIdleSubmitEnabled();
bool                  DeferredReadbacksEnabled();
bool                  PositionedTimestampsEnabled();
// The narrow readbacks these options give: the choice made for them, otherwise as the
// guest-thread copies.
inline bool NarrowReadbacks(const ConfigOptions& options) {
	return options.narrow_readbacks.value_or(options.guest_thread_readbacks);
}
// Whether narrow readbacks were chosen on their own.
bool                  NarrowReadbacksChosen();
bool                  NarrowReadbacksEnabled();
bool                  GuestThreadReadbacksEnabled();
bool                  VulkanRecordingThreadEnabled();
std::filesystem::path ExportPipelineListPath();
std::filesystem::path ImportPipelineListPath();
uint32_t LookaheadThreads();
uint32_t PrepareThreads();
bool TessellationEnabled();
bool OcclusionQueriesEnabled();
bool RelaxedShaderFloatEnabled();
bool                  EmulateWave64Enabled();
MaximalReconvergence  GetMaximalReconvergence();
InPlaceReadbacks      GetInPlaceReadbacks();
MemoryReclaim         GetMemoryReclaim();
bool                  PageableMemoryEnabled();
bool                  OverLimitCollectionEnabled();
bool                  SkipOverwrittenTexturesEnabled();
bool                  ShaderSimplificationDisabled();
ShaderSimplification  GetShaderSimplification();
bool                  LogPipelineExecutables();
bool                  RequiredLaneWidthsEnabled();
bool                  SubgroupScopeFencesEnabled();
bool                  MeshLayerInBlockEnabled();
bool                  Wave32LaneGroupsEnabled();
bool                  LaneLocalWave64Enabled();
bool                  MeshOutputsAtEntryEnabled();
bool                  NativeHalfRteEnabled();
MeshLayerWindows      GetMeshLayerWindows();
bool                  QuadHelperReadsEnabled();
bool                  BcStorageShadowEnabled();
bool                  BcStorageShadowForced();
bool NativeRtEnabled();
bool LodStatsEnabled();
bool TrophyEnabled();
uint32_t GetTrophyDurationSeconds();
bool PlayGoHackEnabled();
bool SkipNoticeScreen();
// Activity ID of the one-shot launchActivity game intent; empty sends none.
const std::string& GetLaunchActivity();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool RedZoneProtectionEnabled();
#endif

const Keymap& GetKeymap();
const std::vector<std::string>& GetGuestArguments();

} // namespace Config

#endif /* KYTY_COMMON_EMULATOR_CONFIG_H_ */
