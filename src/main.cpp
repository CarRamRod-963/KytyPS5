#include "common/archive.h"
#include "common/common.h"
#include "common/file.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "emulator.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineListTool.h"
#include "graphics/host_gpu/renderer/pipeline/shaderUnpacker.h"
#include "kytyGitVersion.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <magic_enum.hpp>
#include <string_view>
#include <vector>

#if defined(KYTY_PGO_GENERATE)
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>

// compiler-rt profile runtime, linked into instrumented builds (CMake KYTY_PGO_GENERATE).
extern "C" void __llvm_profile_set_filename(const char*);
extern "C" int  __llvm_profile_write_file(void);
#endif

using namespace Common;
using namespace Emulator;

#if defined(KYTY_PGO_GENERATE)
// The profile runtime writes its counters from an atexit handler, which the emulator skips (it
// leaves with quick_exit, a fatal error, or a killed process). Instead a thread writes them every
// KYTY_PGO_DUMP_SECONDS (default 60) to KYTY_PGO_FILE (default kyty_emulator.profraw in the
// working directory), and quick_exit writes them once more. Each dump goes to <file>.tmp first and
// is renamed over <file>, so a stopped training run leaves its last complete profile behind.
static std::mutex  g_pgo_mutex;
static std::string g_pgo_file;

static void WritePgoProfile() {
	std::scoped_lock lock {g_pgo_mutex};
	const auto       temp = g_pgo_file + ".tmp";
	__llvm_profile_set_filename(temp.c_str());
	if (__llvm_profile_write_file() != 0) {
		::fprintf(stderr, "PGO: failed to write %s\n", temp.c_str());
		return;
	}
	std::error_code error;
	std::filesystem::rename(temp, g_pgo_file, error);
	if (error) {
		::fprintf(stderr, "PGO: failed to rename %s: %s\n", temp.c_str(), error.message().c_str());
	}
}

static void StartPgoDumps() {
	const char* file    = std::getenv("KYTY_PGO_FILE");
	g_pgo_file          = (file != nullptr && *file != '\0') ? file : "kyty_emulator.profraw";
	const char* text    = std::getenv("KYTY_PGO_DUMP_SECONDS");
	const int   seconds = (text != nullptr && std::atoi(text) > 0) ? std::atoi(text) : 60;
	::fprintf(stderr, "PGO: writing the profile to %s every %d s and at exit\n", g_pgo_file.c_str(),
	          seconds);
	at_quick_exit(WritePgoProfile);
	std::thread([seconds] {
		for (;;) {
			std::this_thread::sleep_for(std::chrono::seconds(seconds));
			WritePgoProfile();
		}
	}).detach();
}
#endif

static void PrintUsage() {
	::printf("%s, %s, ver = %s, git = %s, date = %s\n",
	         KYTY_BUILD == KYTY_BUILD_DEBUG ? "Debug" : "Release", KYTY_TOOLCHAIN, KYTY_VERSION,
	         KYTY_GIT_VERSION, __DATE__);
	::printf("kyty_emulator --game <dir|elf|zar> [options]\n\n");
	::printf("Options:\n");
	::printf("  --game <dir|elf|zar>                 Game directory, ELF, or ZArchive to load.\n");
	::printf("  --game-patch <json>                  ETAHen cheat file.\n");
	::printf("  --addcont-dir <dir>                  Add-ons (DLC) folder (default: none).\n");
	::printf(
	    "  --addcont <label>[=<dir>]            Add-on (DLC) by entitlement label with its data in\n"
	    "                                       <dir>, or license only without <dir>. Repeatable.\n");
	::printf("  --screen-width <num>                 Window width. Default: 1280.\n");
	::printf("  --screen-height <num>                Window height. Default: 720.\n");
	::printf(
	    "  --user-name <name>                   Local user name (1-16 bytes). Default: Kyty.\n");
	::printf("  --user-id <num>                      Local user ID. Default: %d.\n",
	         Config::DEFAULT_USER_ID);
	::printf("  --mic <name>                        Capture from this microphone; omit for silence.\n");
	::printf("  --audio-3d                          Enable 3D audio support for games.\n");
	::printf("  --audio-output <value>              Report TV, AVReceiver (7.1), SoundBar (5.1),\n"
	         "                                      or Headphones to games. Default: TV.\n");
	::printf("  --controller-color <#RRGGBB>        Override the controller lightbar color.\n");
	::printf("  --controller-volume <0-100>         DualSense speaker volume. Default: 50.\n");
	::printf("  --controller-vibration <0-100>      DualSense vibration intensity. Default: 100.\n");
	::printf("  --keyboard-player <0-4>             Keyboard player; 0 shares player 1 with the gamepad. Default: 0.\n");
	::printf(
	    "  --present-mode <value>               Fifo, Mailbox, or Immediate. Default: Mailbox.\n");
	::printf(
	    "  --gpu <index>                        Vulkan physical device index. Default: auto.\n");
	::printf("  --fullscreen                         Run in borderless desktop fullscreen.\n");
	::printf("  --hdr                                Enable HDR10 output when supported.\n");
	::printf(
	    "  --hide-cursor                        Hide the cursor after 2 s idle. Default: off.\n");
	::printf(
	    "  --stretch                            Stretch the image to the window. Default: off.\n");
	::printf("  --no-splash                          Disable the startup splash screen.\n");
	::printf("  --vr                                 Enable the virtual VR headset.\n");
	::printf("  --trinity                            Enable experimental PS5 Pro mode for\n"
	         "                                       supported titles. Default: off.\n");
	::printf("  --pssr-upscaler <value>              With --trinity, upscale PSSR with Linear,\n"
	         "                                       DLSS, or FSR. Default: Linear.\n");
	::printf("  --dlss-folder <folder>               DLSS model folder.\n");
	::printf("  --dlss-preset <A-O>                  DLSS preset. Default: the model's own.\n");
	::printf("  --fsr-folder <folder>                FidelityFX DLL folder (Windows).\n");
	::printf("  --amd-cpu                            Apply AMD CPU instruction patches.\n");
	::printf("  --guest-tsc                          Run the guest TSC at the PS5's 1.6 GHz.\n");
	::printf("  --vblank-frequency <num>             Virtual vblank frequency. Default: 60.\n");
	::printf("  --console-language <0-%u>            Console language. Default: 1 (English US).\n",
	         Config::MAX_CONSOLE_LANGUAGE);
	::printf("  --vulkan-validation                  Enable Vulkan validation.\n");
	::printf("  --network-connected                  Use the host local network.\n");
	::printf("  --emulate-psn                        Simulate PSN sign-in for compatibility.\n");
	::printf("  --gpu-assisted-validation            Bounds-check shader accesses on the GPU.\n"
	         "                                       Implies --vulkan-validation; very slow.\n");
	::printf("  --shader-validation                  Enable shader validation.\n");
	::printf("  --tessellation                      Draw tessellation patches; skipped by default.\n");
	::printf(
	    "  --no-occlusion-queries               Treat guest occlusion queries as always visible\n"
	    "                                       instead of counting their samples on the GPU.\n"
	    "                                       Default: counted (--occlusion-queries).\n");
	::printf("  --relaxed-shader-float               Native GPU float ops in shaders; faster, can be inaccurate.\n");
	::printf(
	    "  --emulate-wave64                     Run wave64 compute and mesh shaders 32 lanes\n"
	    "                                       wide, two guest lanes per invocation, also on\n"
	    "                                       GPUs with 64-lane subgroups. Default: off.\n");
	::printf(
	    "  --maximal-reconvergence <value>      Auto, On, or Off: request maximal reconvergence\n"
	    "                                       in shaders where the GPU supports it. Auto asks\n"
	    "                                       for it except on AMD's LLPC drivers. Default: "
	    "Auto.\n"
	    "  --no-maximal-reconvergence           Same as --maximal-reconvergence Off.\n");
	::printf(
	    "  --in-place-readbacks <value>         Auto, On, or Off: read GPU-written bytes back\n"
	    "                                       through the GPU's host-visible memory instead of\n"
	    "                                       a GPU copy. Auto measures both at startup and\n"
	    "                                       reads in place up to the size where that is\n"
	    "                                       faster. Default: Auto.\n"
	    "  --no-in-place-readbacks              Same as --in-place-readbacks Off.\n");
	::printf("  --no-shader-simplification           Give the GPU driver shaders without the\n"
	         "                                       driver simplification pass. Default: off.\n");
	::printf("  --no-subgroup-scope-fences           On AMD GPUs, emit the memory barriers and\n"
	         "                                       ordered atomics of other GPUs, which AMD's\n"
	         "                                       compiler turns into workgroup barriers\n"
	         "                                       (diagnostic). Default: off.\n");
	::printf(
	    "  --no-wave32-lane-groups              Run a wave32 shader as one guest wave per host\n"
	    "                                       subgroup also where the subgroup holds more\n"
	    "                                       than 32 lanes (AMD vertex and pixel shaders;\n"
	    "                                       diagnostic). Default: off.\n");
	::printf(
	    "  --no-lane-local-wave64               On GPUs with 32-lane subgroups, run two lanes of\n"
	    "                                       every wave64 compute shader per invocation, also\n"
	    "                                       where its lanes are independent (diagnostic).\n"
	    "                                       Default: off.\n");
	::printf("  --no-mesh-layer-block                On AMD GPUs, declare a mesh shader's Layer\n"
	         "                                       output as its own array, which AMD's\n"
	         "                                       compiler crashes on (diagnostic).\n"
	         "                                       Default: off.\n");
	::printf(
	    "  --mesh-layer-windows <value>         Auto, On, or Off: draw layered mesh draws once "
	    "per\n"
	    "                                       window of 8 layers. Auto does so where a startup\n"
	    "                                       probe finds the driver keeps only 3 bits of a\n"
	    "                                       mesh shader's Layer. Default: Auto.\n");
	::printf("  --no-mesh-outputs-at-entry           On AMD GPUs, allocate mesh shader outputs\n"
	         "                                       after the guest program, as on other GPUs\n"
	         "                                       (diagnostic). Default: off.\n");
	::printf("  --no-native-half-rte                 On AMD GPUs, convert floats to 16-bit floats\n"
	         "                                       with integer arithmetic instead of the GPU's\n"
	         "                                       conversion (slower; diagnostic).\n"
	         "                                       Default: off.\n");
	::printf("  --shader-simplification <value>      Full, NoLoads, NoPeephole, NoCse, NoSink, or\n"
	         "                                       Off (GPU test): the steps of the driver\n"
	         "                                       simplification that run. NoLoads keeps\n"
	         "                                       bounds-checked loads behind their checks.\n"
	         "                                       Default: Full.\n");
	::printf("  --log-pipeline-executables           Log the lane width the GPU driver runs each\n"
	         "                                       shader stage with. Default: off.\n");
	::printf(
	    "  --no-required-lane-widths            Let the GPU driver pick the lane width of mesh\n"
	    "                                       shaders, which are translated for one width.\n"
	    "                                       Default: the translated width is required\n"
	    "                                       where the GPU could pick another\n"
	    "                                       (--required-lane-widths).\n");
	::printf(
	    "  --no-quad-helper-reads               Read quad neighbours of pixel shaders through\n"
	    "                                       subgroup shuffles, which leave helper pixels\n"
	    "                                       out on some GPUs. Default: quad operations.\n");
	::printf(
	    "  --bc-storage-shadow                  Serve shader-writable views of BC images the GPU\n"
	    "                                       refuses for their format from an uncompressed\n"
	    "                                       copy. Default: off (--no-bc-storage-shadow).\n"
	    "  --force-bc-storage-shadow            Use that copy for every shader-writable view\n"
	    "                                       of a BC image (diagnostic). Default: off.\n");
	::printf("  --native-rt                         Use native RT on the GPU.\n");
	::printf("  --lod-stats                          Report bound textures in mip statistics.\n");
	::printf("  --shader-log-direction <value>       Silent, Console, or File.\n");
	::printf("  --shader-log-folder <path>           Shader log output folder.\n");
	::printf("  --command-buffer-dump                Enable command buffer dumps.\n");
	::printf("  --command-buffer-dump-folder <path>  Command buffer dump folder.\n");
	::printf("  --graphics-debug-dump                Enable graphics debug dumps.\n");
	::printf("  --printf-direction <value>           Silent, Console, or File.\n");
	::printf("  --printf-output-file <path>          Guest printf output file.\n");
	::printf("  --profile                            Enable the Tracy profiler.\n");
	::printf("  --spirv-debug-printf                 Enable SPIR-V debug printf.\n");
	::printf("  --readback-linear-images             Read back writable linear images on submit.\n");
	::printf("  --readback-tiled-images              Read back small writable tiled images on submit.\n");
	::printf("  --readback-storage-images            Read back storage images on GL2 writeback.\n");
	::printf("  --sync-raw-image-buffers             Synchronize raw reads of GPU images.\n");
	::printf(
	    "  --flush-draws <num>                  Submit GPU work every <num> draws; 0 is off.\n"
	    "  --no-async-pipelines                 Build missing pipelines optimized at once,\n"
	    "                                       not unoptimized first with an optimized build\n"
	    "                                       in the background.\n");
	::printf(
	    "  --no-skip-pending-draws              Wait for the pipeline of every draw. By default a\n"
	    "                                       draw into a scene (with a depth target) that\n"
	    "                                       only changes the picture is left out while its\n"
	    "                                       pipeline builds in the background (at most 2 s\n"
	    "                                       per pipeline).\n");
	::printf(
	    "  --precompile-pipelines               Build the compute and graphics pipelines recorded\n"
	    "                                       in earlier sessions, and those of compute shaders\n"
	    "                                       the game created but never dispatched, into the\n"
	    "                                       driver cache in the background while it runs.\n");
	::printf(
	    "  --lookahead-threads <n>              Threads that evaluate the resources of upcoming\n"
	    "                                       draws and dispatches ahead of the GPU thread\n"
	    "                                       (0 = off, at most 8). Default: 2.\n");
	::printf(
	    "  --prepare-threads <n>                Threads that translate the shaders that earlier\n"
	    "                                       sessions recorded, at low priority from the boot,\n"
	    "                                       so that their first use needs no translation\n"
	    "                                       (0 = off, at most 8). Default: 2.\n");
	::printf(
	    "  --precompile-only                    Build the recorded compute and graphics pipelines\n"
	    "                                       and the created compute shaders into the driver\n"
	    "                                       cache, save it and exit (code 0 when done).\n");
	::printf(
	    "  --rebuild-pipeline-cache             With --precompile-only: replace the driver cache\n"
	    "                                       with only the pipelines this run builds (also\n"
	    "                                       done for a cache file larger than 3 GiB).\n");
	::printf(
	    "  --no-stale-pipeline-rebuild          Do not rebuild a driver cache with stale entries\n"
	    "                                       (pipelines it was given and no longer provides)\n"
	    "                                       in the background while the game runs.\n");
	::printf("  --no-boot-precompile                 Do not build the recorded pipelines in the\n"
	         "                                       background when the driver cache lacks them\n"
	         "                                       (after an emulator or driver update).\n");
	::printf(
	    "  --no-shared-pipeline-list            Do not build the pipelines of the list shipped\n"
	    "                                       next to the emulator\n"
	    "                                       (pipeline-lists/<title id>.kyplist).\n");
	::printf(
	    "  --no-shader-unpacking                Do not take the shaders a pipeline list names out\n"
	    "                                       of the game's own files (Unreal Engine 5 titles).\n"
	    "                                       Their pipelines are then built once the game\n"
	    "                                       creates them.\n");
	::printf(
	    "  --no-shader-build-wait               Start the game at once when shaders have to be\n"
	    "                                       built (first start, emulator or driver update);\n"
	    "                                       they are built while it runs. Default: the game\n"
	    "                                       starts when they are ready, or with Enter or the\n"
	    "                                       controller's Options button.\n");
	::printf("  --no-shader-progress                 Do not show the progress of shaders built in\n"
	         "                                       the background on the screen and in the\n"
	         "                                       window title.\n");
	::printf(
	    "  --no-gpu-core-reservation            Do not reserve a CPU core for the GPU command\n"
	    "                                       processor thread.\n");
	::printf("  --gpu-thread-priority                Run the GPU command processor thread above\n"
	         "                                       normal priority. Default: off.\n"
	         "  --allow-power-throttling             Let Windows throttle the emulator while its\n"
	         "                                       window is in the background (the system's\n"
	         "                                       default). Default: the emulator opts out.\n");
	::printf(
	    "  --memory-reclaim <value>             Off, Buffers, or Failure: when the driver has no\n"
	    "                                       device memory left, free images the frame has\n"
	    "                                       not used before a game buffer (Buffers) or any\n"
	    "                                       allocation (Failure) goes to system memory.\n"
	    "                                       Default: Failure.\n"
	    "  --no-pageable-memory                 Do not use Vulkan's memory priorities and\n"
	    "                                       pageable device memory.\n"
	    "  --no-over-limit-collection           Do not free textures at once while device memory\n"
	    "                                       is above its limit.\n"
	    "  --skip-overwritten-textures          Create no image for table textures whose memory\n"
	    "                                       the game has rendered over (less video memory).\n");
	::printf(
	    "  --no-selection-feedback             Bind every candidate texture of GPU-selected\n"
	    "                                       descriptor tables, also the ones the shaders\n"
	    "                                       have not selected for a while.\n"
	    "  --no-block-compaction               Leave game buffers in the block of device\n"
	    "                                       memory they were created in, also when it is\n"
	    "                                       nearly empty otherwise.\n");
	::printf(
	    "  --gpu-checkpoints                    Record a GPU checkpoint before each draw and\n"
	    "                                       dispatch: a lost device names the last commands\n"
	    "                                       the GPU reached (NVIDIA). --no-gpu-checkpoints\n"
	    "                                       turns it off.\n");
	::printf("  --no-gpu-idle-submit                 Submit recorded work only where the game's "
	         "command\n"
	         "                                       stream asks for it. Default: also when the "
	         "GPU has\n"
	         "                                       finished everything submitted so far.\n");
	::printf("  --no-deferred-readbacks              Wait for the GPU at every packet that needs "
	         "bytes it\n"
	         "                                       still writes. Default: let other guest queues "
	         "run\n"
	         "                                       until they are written.\n");
	::printf(
	    "  --no-positioned-timestamps           Take a GPU timestamp that opens a segment of work\n"
	    "                                       when the work before it ended. Default: when the\n"
	    "                                       GPU starts on the segment.\n");
	::printf(
	    "  --no-lazy-bda-sync                   Upload the guest's stores at command ordering\n"
	    "                                       points into every buffer, not only into the\n"
	    "                                       buffers shaders read by address (the others\n"
	    "                                       take them when they are bound). Default: only\n"
	    "                                       those (--lazy-bda-sync).\n");
	::printf(
	    "  --no-guest-thread-readbacks          Let the GPU thread serve every readback of\n"
	    "                                       GPU-written memory. Default: a game thread that\n"
	    "                                       waits for one copies the bytes itself when the\n"
	    "                                       GPU thread has nothing to record for it\n"
	    "                                       (--guest-thread-readbacks).\n"
	    "  --no-narrow-readbacks                Read back the 512 KiB window around a store or\n"
	    "                                       a resource walk. Default: only the pages asked\n"
	    "                                       for (--narrow-readbacks) while game threads\n"
	    "                                       copy readbacks, the window otherwise.\n");
	::printf(
	    "  --no-vulkan-recording-thread         Make the GPU thread's Vulkan command recording\n"
	    "                                       calls on the GPU thread itself. Default: on a\n"
	    "                                       thread of their own (--vulkan-recording-thread).\n");
	::printf(
	    "  --export-pipeline-list <file>        Write the pipelines recorded for the game as a\n"
	    "                                       shareable list without shader code, and exit.\n");
	::printf(
	    "  --import-pipeline-list <file>        Precompile the pipelines of a shared list whose\n"
	    "                                       shaders this game has (with --precompile-only or\n"
	    "                                       --precompile-pipelines).\n");
	::printf(
	    "  --merge-pipeline-lists <out> [--title <id>] [--game-version <version>]\n"
	    "      [--min-sources <n>] <list or pipeline cache folder>...\n"
	    "                                       Without a game: merge pipeline lists and the\n"
	    "                                       manifests of pipeline cache folders into one\n"
	    "                                       list, keeping each entry once with the number of\n"
	    "                                       inputs that held it, the most held first;\n"
	    "                                       --min-sources drops the entries fewer inputs\n"
	    "                                       held. Must come first.\n");
	::printf("  --serialize-dispatches               Order every guest compute dispatch after the\n"
	         "                                       previous one, also where the guest sends no\n"
	         "                                       flush between them.\n");
	::printf("  --no-trophy-notifications            Disable trophy unlock toasts and their sound.\n");
	::printf(
	    "  --trophy-duration <seconds>          Trophy toast duration, 5-10. Default: 6.\n");
	::printf("  --perf-overlay                       Show the performance panel (F2 or Cmd+P).\n");
	::printf("  --playgo-hack                        Report 1000 PlayGo chunks without chunk metadata.\n");
	::printf("  --skip-notice-screen                 Skip startup logos and notices in supported games.\n");
	::printf("  --launch-activity <id>               Launch into this activity (1-32 printable ASCII chars).\n");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	::printf("  --redzone                            Protect the guest SysV red zone.\n");
#endif
	::printf("  --keymap <Control=Input>             DualSense mapping; may be repeated.\n");
	::printf("  --rd                                 Enable RenderDoc capture.\n");
}

static bool NextArg(int argc, char* argv[], int& index, std::string& out) {
	if (index + 1 >= argc) {
		return false;
	}

	index++;
	out = argv[index];
	return true;
}

template <typename E>
static bool ParseEnum(const std::string& value, E& out) {
	auto enum_value = magic_enum::enum_cast<E>(value, magic_enum::case_insensitive);
	if (!enum_value.has_value()) {
		return false;
	}

	out = enum_value.value();
	return true;
}

static bool ParseConsoleLanguage(const std::string& value, uint32_t& out) {
	uint32_t language = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), language);
	if (error != std::errc {} || end != value.data() + value.size() ||
	    language > Config::MAX_CONSOLE_LANGUAGE) {
		return false;
	}
	out = language;
	return true;
}

static bool ParseUint32(const std::string& value, uint32_t& out) {
	uint32_t number   = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
	if (error != std::errc {} || end != value.data() + value.size()) {
		return false;
	}
	out = number;
	return true;
}

static bool ParseControllerColor(const std::string& value, Config::ControllerColor& out) {
	if (value.size() != 7 || value[0] != '#') {
		return false;
	}
	uint32_t rgb = 0;
	auto [end, error] = std::from_chars(value.data() + 1, value.data() + value.size(), rgb, 16);
	if (error != std::errc {} || end != value.data() + value.size()) {
		return false;
	}
	out = {static_cast<uint8_t>(rgb >> 16), static_cast<uint8_t>(rgb >> 8),
	       static_cast<uint8_t>(rgb)};
	return true;
}

static bool ParseInt32(const std::string& value, int32_t& out) {
	int32_t number    = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
	if (error != std::errc {} || end != value.data() + value.size()) {
		return false;
	}
	out = number;
	return true;
}

static bool ParseUserId(const std::string& value, int32_t& out) {
	int32_t user_id   = 0;
	auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), user_id);
	if (error != std::errc {} || end != value.data() + value.size() ||
	    !Config::IsConfiguredUserIdValid(user_id)) {
		return false;
	}
	out = user_id;
	return true;
}

using Config::ConfigOptions;

struct Flag {
	std::string_view name;
	bool ConfigOptions::* field;
	bool                  value = true;
};

static constexpr Flag FLAGS[] = {
    {"--rd", &ConfigOptions::renderdoc_enabled},
    {"--fullscreen", &ConfigOptions::fullscreen_enabled},
    {"--audio-3d", &ConfigOptions::audio_3d_enabled},
    {"--hdr", &ConfigOptions::hdr_enabled},
    {"--hide-cursor", &ConfigOptions::hide_cursor_enabled},
    {"--stretch", &ConfigOptions::stretch_enabled},
    {"--no-splash", &ConfigOptions::splash_enabled, false},
    {"--vr", &ConfigOptions::vr_enabled},
    {"--trinity", &ConfigOptions::pro_enabled},
    {"--amd-cpu", &ConfigOptions::amd_cpu_enabled},
    {"--guest-tsc", &ConfigOptions::guest_tsc_enabled},
    {"--network-connected", &ConfigOptions::network_connected},
    {"--emulate-psn", &ConfigOptions::psn_emulation_enabled},
    {"--vulkan-validation", &ConfigOptions::vulkan_validation_enabled},
    {"--gpu-assisted-validation", &ConfigOptions::gpu_assisted_validation_enabled},
    {"--shader-validation", &ConfigOptions::shader_validation_enabled},
    {"--tessellation", &ConfigOptions::tessellation_enabled},
    {"--occlusion-queries", &ConfigOptions::occlusion_queries_enabled},
    {"--no-occlusion-queries", &ConfigOptions::occlusion_queries_enabled, false},
    {"--relaxed-shader-float", &ConfigOptions::relaxed_shader_float},
    {"--emulate-wave64", &ConfigOptions::emulate_wave64},
    {"--no-shader-simplification", &ConfigOptions::no_shader_simplification},
    {"--log-pipeline-executables", &ConfigOptions::log_pipeline_executables},
    {"--required-lane-widths", &ConfigOptions::required_lane_widths},
    {"--no-required-lane-widths", &ConfigOptions::required_lane_widths, false},
    {"--no-subgroup-scope-fences", &ConfigOptions::subgroup_scope_fences, false},
    {"--no-mesh-layer-block", &ConfigOptions::mesh_layer_in_block, false},
    {"--no-wave32-lane-groups", &ConfigOptions::wave32_lane_groups, false},
    {"--no-lane-local-wave64", &ConfigOptions::lane_local_wave64, false},
    {"--no-mesh-outputs-at-entry", &ConfigOptions::mesh_outputs_at_entry, false},
    {"--no-native-half-rte", &ConfigOptions::native_half_rte, false},
    {"--quad-helper-reads", &ConfigOptions::quad_helper_reads},
    {"--no-quad-helper-reads", &ConfigOptions::quad_helper_reads, false},
    {"--bc-storage-shadow", &ConfigOptions::bc_storage_shadow},
    {"--no-bc-storage-shadow", &ConfigOptions::bc_storage_shadow, false},
    {"--force-bc-storage-shadow", &ConfigOptions::force_bc_storage_shadow},
    {"--native-rt", &ConfigOptions::native_rt},
    {"--lod-stats", &ConfigOptions::lod_stats_enabled},
    {"--command-buffer-dump", &ConfigOptions::command_buffer_dump_enabled},
    {"--graphics-debug-dump", &ConfigOptions::graphics_debug_dump_enabled},
    {"--profile", &ConfigOptions::profiler_enabled},
    {"--spirv-debug-printf", &ConfigOptions::spirv_debug_printf_enabled},
    {"--readback-linear-images", &ConfigOptions::readback_linear_images},
    {"--readback-tiled-images", &ConfigOptions::readback_tiled_images},
    {"--readback-storage-images", &ConfigOptions::readback_storage_images},
    {"--sync-raw-image-buffers", &ConfigOptions::sync_raw_image_buffers},
    {"--no-async-pipelines", &ConfigOptions::async_pipelines_enabled, false},
    {"--skip-pending-draws", &ConfigOptions::skip_pending_draws},
    {"--no-skip-pending-draws", &ConfigOptions::skip_pending_draws, false},
    {"--precompile-pipelines", &ConfigOptions::precompile_pipelines},
    {"--precompile-only", &ConfigOptions::precompile_only},
    {"--rebuild-pipeline-cache", &ConfigOptions::rebuild_pipeline_cache},
    {"--no-stale-pipeline-rebuild", &ConfigOptions::stale_pipeline_rebuild, false},
    {"--no-boot-precompile", &ConfigOptions::boot_precompile, false},
    {"--no-shared-pipeline-list", &ConfigOptions::shared_pipeline_list, false},
    {"--no-shader-unpacking", &ConfigOptions::shader_unpacking, false},
    {"--no-shader-build-wait", &ConfigOptions::shader_build_wait, false},
    {"--no-shader-progress", &ConfigOptions::shader_progress, false},
    {"--no-gpu-core-reservation", &ConfigOptions::gpu_core_reservation, false},
    {"--gpu-thread-priority", &ConfigOptions::gpu_thread_priority},
    {"--no-gpu-thread-priority", &ConfigOptions::gpu_thread_priority, false},
    {"--allow-power-throttling", &ConfigOptions::power_throttling_opt_out, false},
    {"--no-selection-feedback", &ConfigOptions::selection_feedback, false},
    {"--no-pageable-memory", &ConfigOptions::pageable_memory, false},
    {"--no-over-limit-collection", &ConfigOptions::over_limit_collection, false},
    {"--skip-overwritten-textures", &ConfigOptions::skip_overwritten_textures},
    {"--no-skip-overwritten-textures", &ConfigOptions::skip_overwritten_textures, false},
    {"--no-block-compaction", &ConfigOptions::block_compaction, false},
    {"--gpu-checkpoints", &ConfigOptions::gpu_checkpoints},
    {"--no-gpu-checkpoints", &ConfigOptions::gpu_checkpoints, false},
    {"--lazy-bda-sync", &ConfigOptions::lazy_bda_sync},
    {"--no-lazy-bda-sync", &ConfigOptions::lazy_bda_sync, false},
    {"--positioned-timestamps", &ConfigOptions::positioned_timestamps},
    {"--no-positioned-timestamps", &ConfigOptions::positioned_timestamps, false},
    {"--gpu-idle-submit", &ConfigOptions::gpu_idle_submit},
    {"--no-gpu-idle-submit", &ConfigOptions::gpu_idle_submit, false},
    {"--deferred-readbacks", &ConfigOptions::deferred_readbacks},
    {"--no-deferred-readbacks", &ConfigOptions::deferred_readbacks, false},
    {"--guest-thread-readbacks", &ConfigOptions::guest_thread_readbacks},
    {"--no-guest-thread-readbacks", &ConfigOptions::guest_thread_readbacks, false},
    {"--vulkan-recording-thread", &ConfigOptions::vulkan_recording_thread},
    {"--no-vulkan-recording-thread", &ConfigOptions::vulkan_recording_thread, false},
    {"--serialize-dispatches", &ConfigOptions::serialize_dispatches},
    {"--no-trophy-notifications", &ConfigOptions::trophy_enabled, false},
    {"--perf-overlay", &ConfigOptions::perf_overlay_enabled},
    {"--playgo-hack", &ConfigOptions::playgo_hack_enabled},
    {"--skip-notice-screen", &ConfigOptions::skip_notice_screen},
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
    {"--redzone", &ConfigOptions::red_zone_protection_enabled},
#endif
};

static bool ParseArgs(int argc, char* argv[], RunOptions& options, bool& show_help) {
	show_help = false;

	for (int i = 1; i < argc; i++) {
		std::string arg = std::string(argv[i]);
		std::string value;

		if (arg == "--help" || arg == "-h") {
			show_help = true;
			continue;
		}

		if (const auto* flag = std::ranges::find(FLAGS, arg, &Flag::name); flag != std::end(FLAGS)) {
			options.config.*flag->field = flag->value;
			continue;
		}

		if (arg == "--no-maximal-reconvergence") {
			options.config.maximal_reconvergence = Config::MaximalReconvergence::Off;
			continue;
		}

		if (arg == "--no-in-place-readbacks") {
			options.config.in_place_readbacks = Config::InPlaceReadbacks::Off;
			continue;
		}

		if (arg == "--narrow-readbacks" || arg == "--no-narrow-readbacks") {
			options.config.narrow_readbacks = arg == "--narrow-readbacks";
			continue;
		}

		if (!arg.starts_with("--")) {
			::printf("game input must be provided with --game\n");
			return false;
		}

		if (!NextArg(argc, argv, i, value)) {
			::printf("missing value for %s\n", arg.c_str());
			return false;
		}

		if (arg == "--game") {
			if (!options.app0_dir.empty()) {
				::printf("--game can only be specified once\n");
				return false;
			}

			value           = Common::FixFilenameSlash(value);
			const auto path = Common::PathFromUtf8(value);

			if (Common::File::IsDirectoryExisting(path)) {
				options.app0_dir = path;
				options.elf      = "/app0/eboot.bin";
			} else if (Common::IsSupportedArchive(path) && Common::File::IsFileExisting(path)) {
				const auto root = Common::MakeArchivePath(path);
				if (!Common::File::IsFileExisting(root / "eboot.bin")) {
					::printf("Archive does not contain eboot.bin: %s\n", value.c_str());
					return false;
				}
				options.app0_dir = root;
				options.elf      = "/app0/eboot.bin";
			} else if (Common::File::IsFileExisting(path)) {
				options.app0_dir = path.parent_path();

				if (options.app0_dir.empty()) {
					options.app0_dir = ".";
				}

				options.elf = std::filesystem::path("/app0") / path.filename();
			} else {
				::printf("--game must point to an existing directory, ELF, or archive: %s\n",
				         value.c_str());
				return false;
			}
		} else if (arg == "--guest-exec") {
			options.elf = Common::PathFromUtf8(Common::FixFilenameSlash(value));
			options.config.guest_arguments.assign(argv + i + 1, argv + argc);
			break;
		} else if (arg == "--game-patch") {
			if (!options.game_patch.empty()) {
				::printf("--game-patch can only be specified once\n");
				return false;
			}
			value = Common::FixFilenameSlash(value);
			const auto path = Common::PathFromUtf8(value);

			if (!Common::File::IsFileExisting(path)) {
				::printf("--game-patch must point to an existing file: %s\n", value.c_str());
				return false;
			}
			options.game_patch = path;
		} else if (arg == "--addcont-dir") {
			if (!options.addcont_dir.empty()) {
				::printf("--addcont-dir can only be specified once\n");
				return false;
			}
			options.addcont_dir = Common::PathFromUtf8(Common::FixFilenameSlash(value));
		} else if (arg == "--addcont") {
			auto entry = Common::ParseAddContent(value);
			if (!entry) {
				::printf("--addcont needs <16-character A-Z/0-9 label>[=<existing folder>]: %s\n",
				         value.c_str());
				return false;
			}
			options.addcont.push_back(std::move(*entry));
		} else if (arg == "--screen-width") {
			if (!ParseUint32(value, options.config.screen_width) ||
			    options.config.screen_width == 0) {
				::printf("invalid screen width: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--screen-height") {
			if (!ParseUint32(value, options.config.screen_height) ||
			    options.config.screen_height == 0) {
				::printf("invalid screen height: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--user-name") {
			if (value.empty() || value.size() > Config::MAX_USER_NAME_LENGTH) {
				::printf("invalid user name: must contain 1-%zu bytes\n",
				         Config::MAX_USER_NAME_LENGTH);
				return false;
			}
			options.config.user_name = value;
		} else if (arg == "--launch-activity") {
			if (value.empty() || value.size() > 32 ||
			    !std::ranges::all_of(value, [](char c) { return c >= ' ' && c <= '~'; })) {
				::printf("invalid activity ID: must contain 1-32 printable ASCII characters\n");
				return false;
			}
			options.config.launch_activity = value;
		} else if (arg == "--user-id") {
			if (!ParseUserId(value, options.config.user_id)) {
				::printf("invalid user ID: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--mic") {
			options.config.audio_input_device = value;
		} else if (arg == "--audio-output") {
			if (!ParseEnum(value, options.config.audio_output)) {
				::printf("invalid audio output: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--controller-color") {
			Config::ControllerColor color {};
			if (!ParseControllerColor(value, color)) {
				::printf("invalid controller color (expected #RRGGBB): %s\n", value.c_str());
				return false;
			}
			options.config.controller_color = color;
		} else if (arg == "--controller-volume") {
			if (!ParseUint32(value, options.config.controller_speaker_volume) ||
			    options.config.controller_speaker_volume > 100) {
				::printf("invalid controller volume: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--controller-vibration") {
			if (!ParseUint32(value, options.config.controller_vibration_intensity) ||
			    options.config.controller_vibration_intensity > 100) {
				::printf("invalid controller vibration intensity: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--keyboard-player") {
			if (!ParseUint32(value, options.config.keyboard_player) ||
			    options.config.keyboard_player > static_cast<uint32_t>(Config::MAX_PLAYERS)) {
				::printf("invalid keyboard player: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--present-mode") {
			if (!ParseEnum(value, options.config.present_mode)) {
				::printf("invalid present mode: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--shader-simplification") {
			if (!ParseEnum(value, options.config.shader_simplification)) {
				::printf("invalid shader simplification: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--maximal-reconvergence") {
			if (!ParseEnum(value, options.config.maximal_reconvergence)) {
				::printf("invalid maximal reconvergence: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--mesh-layer-windows") {
			if (!ParseEnum(value, options.config.mesh_layer_windows)) {
				::printf("invalid mesh layer windows: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--memory-reclaim") {
			if (!ParseEnum(value, options.config.memory_reclaim)) {
				::printf("invalid memory reclaim: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--in-place-readbacks") {
			if (!ParseEnum(value, options.config.in_place_readbacks)) {
				::printf("invalid in-place readbacks: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--pssr-upscaler") {
			if (!ParseEnum(value, options.config.pssr_upscaler)) {
				::printf("invalid PSSR upscaler: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--dlss-folder") {
			options.config.dlss_folder = Common::PathFromUtf8(value);
		} else if (arg == "--dlss-preset") {
			if (value.size() != 1 || value[0] < 'A' || value[0] > 'O') {
				::printf("invalid DLSS preset: %s\n", value.c_str());
				return false;
			}
			options.config.dlss_preset = static_cast<uint32_t>(value[0] - 'A' + 1);
		} else if (arg == "--fsr-folder") {
			options.config.fsr_folder = Common::PathFromUtf8(value);
		} else if (arg == "--gpu") {
			if (!ParseInt32(value, options.config.gpu_index)) {
				::printf("invalid gpu index: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--vblank-frequency") {
			if (!ParseUint32(value, options.config.vblank_frequency)) {
				::printf("invalid vblank frequency: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--flush-draws") {
			if (!ParseUint32(value, options.config.flush_draws)) {
				::printf("invalid draw count: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--lookahead-threads") {
			if (!ParseUint32(value, options.config.lookahead_threads) ||
			    options.config.lookahead_threads > 8u) {
				::printf("invalid lookahead thread count: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--prepare-threads") {
			if (!ParseUint32(value, options.config.prepare_threads) ||
			    options.config.prepare_threads > 8u) {
				::printf("invalid preparation thread count: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--trophy-duration") {
			if (!ParseUint32(value, options.config.trophy_duration_seconds)) {
				::printf("invalid trophy duration: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--console-language") {
			if (!ParseConsoleLanguage(value, options.config.console_language)) {
				::printf("invalid console language: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--shader-log-direction") {
			if (!ParseEnum(value, options.config.shader_log_direction)) {
				::printf("invalid shader log direction: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--shader-log-folder") {
			options.config.shader_log_folder = Common::PathFromUtf8(value);
		} else if (arg == "--export-pipeline-list") {
			options.config.export_pipeline_list = Common::PathFromUtf8(value);
		} else if (arg == "--import-pipeline-list") {
			options.config.import_pipeline_list = Common::PathFromUtf8(value);
		} else if (arg == "--command-buffer-dump-folder") {
			options.config.command_buffer_dump_folder = Common::PathFromUtf8(value);
		} else if (arg == "--printf-direction") {
			if (!ParseEnum(value, options.config.printf_direction)) {
				::printf("invalid printf direction: %s\n", value.c_str());
				return false;
			}
		} else if (arg == "--printf-output-file") {
			options.config.printf_output_file = Common::PathFromUtf8(value);
		} else if (arg == "--keymap") {
			const auto split = value.find('=');
			if (split == std::string::npos || split == 0 || split + 1 == value.size()) {
				::printf("invalid keymap: %s\n", value.c_str());
				return false;
			}
			options.config.keymap.push_back(value);
		} else {
			::printf("unknown option: %s\n", arg.c_str());
			return false;
		}
	}

	if (options.config.gpu_assisted_validation_enabled) {
		options.config.vulkan_validation_enabled = true;
	}

	return show_help || (!options.app0_dir.empty() && !options.elf.empty());
}

static int Main(int argc, char* argv[]) {
	InitializeThreads();
#if defined(KYTY_PGO_GENERATE)
	// After the address-space reservations: its stack must not land in the guest range.
	StartPgoDumps();
#endif

	RunOptions options;
	bool       show_help = false;

	if (argc < 2) {
		PrintUsage();
		return 0;
	}

	if (std::string_view(argv[1]) == "--merge-pipeline-lists") {
		const std::vector<std::string> args(argv + 2, argv + argc);
		return Libs::Graphics::MergePipelineLists(args);
	}

	// The process ShaderUnpacker starts.
	if (std::string_view(argv[1]) == "--unpack-shaders") {
		const std::vector<std::string> args(argv + 2, argv + argc);
		return Libs::Graphics::ShaderUnpacker::ToolMain(args);
	}

	if (!ParseArgs(argc, argv, options, show_help)) {
		PrintUsage();
		return 1;
	}

	if (show_help) {
		PrintUsage();
		return 0;
	}

	Run(options);

	return 0;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

int wmain(int argc, wchar_t* argv[]) {
    std::vector<std::string> utf8_args;
    utf8_args.reserve(static_cast<size_t>(argc));

    for (int index = 0; index < argc; index++) {
        const std::wstring_view wide(argv[index]);
        const std::u16string utf16(wide.begin(), wide.end());

        utf8_args.push_back(Common::Utf16ToUtf8(utf16));
    }

    std::vector<char*> utf8_argv;
    utf8_argv.reserve(utf8_args.size());

    for (auto& argument: utf8_args) {
        utf8_argv.push_back(argument.data());
    }

    return Main(argc, utf8_argv.data());
}

#else

int main(int argc, char* argv[]) {
    return Main(argc, argv);
}

#endif
