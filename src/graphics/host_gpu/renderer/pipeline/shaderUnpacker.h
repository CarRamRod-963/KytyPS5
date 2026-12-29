#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERUNPACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERUNPACKER_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

// A pipeline list names shaders without their code, so its entries can only be built once the
// game has created them, moments before it uses them. Unreal Engine 5 titles ship all their
// shaders in their own containers: this unpacks those a list names, before the game starts, into
// the store the list is resolved against (ShaderCodeStore, <title>.v5.created). The containers
// are packed with Oodle, which the game's own program decompresses (OodleDecoder). That runs
// foreign code on untrusted files, so it happens in a process of its own: this emulator started
// with --unpack-shaders. If that ends badly, the session goes on without the shaders.
//
// Only the shaders a list names are kept: the others could not be built right from their code
// alone, and the store stays in memory for the session (Saros: 31 MB instead of 223 MB).
namespace Libs::Graphics::ShaderUnpacker {

enum class Outcome : uint32_t {
	Unpacked = 0,
	// Definite answers for these files: not tried again until something changes.
	NoList,
	NoContainers,
	BadProgram,
	NoDecoder,
	BadContainer,
	DoesNotUnpack,
	// Worth another try in a later session.
	WriteFailed,
	Crashed,
	TimedOut,
};
[[nodiscard]] const char*    OutcomeText(Outcome outcome);
[[nodiscard]] constexpr bool IsDefinite(Outcome outcome) {
	return outcome < Outcome::WriteFailed;
}

struct Counts {
	uint64_t libraries = 0;
	uint64_t groups    = 0; // unpacked
	uint64_t damaged   = 0; // groups that do not unpack
	uint64_t shaders   = 0; // binaries looked at
	uint64_t wanted    = 0; // names on the lists
	uint64_t found     = 0; // of those, shaders kept

	bool operator==(const Counts&) const = default;
};

struct Report {
	Outcome outcome = Outcome::Crashed;
	Counts  counts;

	bool operator==(const Report&) const = default;
};

using Names = std::unordered_set<ShaderCodeId, ShaderCodeIdHash>;
// Receives each wanted shader once: its Prospero::ShaderBinaryType and its code.
using Sink = std::function<void(uint8_t type, std::span<const uint32_t> code)>;

// The shaders the given pipeline lists name, by whole binary or by program words.
[[nodiscard]] Names NamesIn(std::span<const std::filesystem::path> lists);
// The containers of an Unreal title: <any folder>/content/paks/*.utoc, in name order.
[[nodiscard]] std::vector<std::filesystem::path>
FindContainers(const std::filesystem::path& game_folder);

// Unpacks the wanted shaders: those that lie in the program itself and those of its containers.
// Runs the game's decoder in this process.
Report Unpack(const std::filesystem::path& game_folder, const std::filesystem::path& program,
              const Names& wanted, const Sink& sink);

// The process --unpack-shaders <game folder> <program> <output> <list>...: writes the shaders as
// a ShaderCodeStore to <output> and the report to <output>.report.
int  ToolMain(std::span<const std::string> args);
bool WriteReport(const std::filesystem::path& path, const Report& report);
[[nodiscard]] std::optional<Report> ReadReport(const std::filesystem::path& path);

// What an earlier session did, kept next to the store (<title>.v1.unpacked) and tied to
// everything the result depends on: program, containers, game version and lists.
struct Stamp {
	Outcome  outcome = Outcome::Crashed;
	uint32_t tries   = 0;
	// Size of the store afterwards; it only grows, so a smaller one was replaced.
	uint64_t store_size = 0;
};
constexpr uint32_t                  MaxTries = 3;
[[nodiscard]] std::filesystem::path StampPath(const std::filesystem::path& cache_folder,
                                              const std::string&           title_id);
[[nodiscard]] std::optional<Stamp>  ReadStamp(const std::filesystem::path& path,
                                              std::string_view             signature);
bool WriteStamp(const std::filesystem::path& path, std::string_view signature, const Stamp& stamp);
// Whether to unpack now, given the stamp of the same files (if any) and the store's size.
[[nodiscard]] bool ShouldRun(const std::optional<Stamp>& stamp, uint64_t store_size);

struct Request {
	std::filesystem::path              game_folder;
	std::filesystem::path              program;
	std::filesystem::path              cache_folder;
	std::string                        title_id;
	std::string                        game_version;
	std::vector<std::filesystem::path> lists;
	// This emulator's program file.
	std::filesystem::path emulator;
};
// Starts the process and waits for its end; false when it had to be killed. Tests replace it.
using RunTool = std::function<bool(const std::vector<std::string>& args)>;
[[nodiscard]] bool RunProcess(const std::vector<std::string>& args);

// Unpacks what the request's lists name into the title's store unless a stamp says that it was
// done. Call before the store is opened. Logs one line when there is something to say.
void Prepare(const Request& request, const RunTool& run = RunProcess);

} // namespace Libs::Graphics::ShaderUnpacker

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SHADERUNPACKER_H_
