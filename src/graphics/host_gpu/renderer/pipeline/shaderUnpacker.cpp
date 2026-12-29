#include "graphics/host_gpu/renderer/pipeline/shaderUnpacker.h"

#include "common/file.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"
#include "graphics/host_gpu/renderer/pipeline/manifestFormat.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/shader/oodleDecoder.h"
#include "graphics/shader/shaderProgramSize.h"
#include "graphics/shader/unrealShaderLibrary.h"
#include "loader/guestImageCopy.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fmt/format.h>
#include <map>
#include <memory>
#include <system_error>
#include <thread>
#include <utility>
#include <xxhash.h>

namespace Libs::Graphics::ShaderUnpacker {

namespace {

using UnrealShaders::Container;
using UnrealShaders::ShaderLibrary;

// Unpacking takes well under a second on an SSD; a slow disk gets this long.
constexpr auto ProcessTimeout = std::chrono::seconds {60};
// A container's table of contents; Saros' largest is 10 MB.
constexpr uint64_t MaxTocSize = uint64_t {1} << 30u;
// A decoder that fails on this many groups before it ever succeeded is the wrong function.
constexpr uint64_t MaxFirstFailures = 8;

template <typename... Args>
void Print(fmt::format_string<Args...> format, Args&&... args) {
	Log::WriteToConsoleAndLog(
	    "Shader unpacking: " + fmt::format(format, std::forward<Args>(args)...) + "\n");
}

// An entry of a folder whatever the case of its name, which differs between dumps.
std::optional<std::filesystem::path> FindEntry(const std::filesystem::path& folder,
                                               std::string_view name, bool is_file) {
	for (const auto& entry: Common::File::GetDirEntries(folder)) {
		if (entry.is_file == is_file && Common::EqualNoCase(entry.name, name)) {
			return folder / Common::PathFromUtf8(entry.name);
		}
	}
	return std::nullopt;
}

bool ReadFile(const std::filesystem::path& path, uint64_t max_size, std::vector<uint8_t>& data) {
	Common::File file;
	if (!file.Open(path, Common::File::Mode::Read) || file.IsInvalid() || file.Size() > max_size) {
		return false;
	}
	data.resize(static_cast<size_t>(file.Size()));
	uint32_t read = 0;
	file.Read(data.data(), static_cast<uint32_t>(data.size()), &read);
	return read == data.size();
}

// The data partitions of a container, opened on demand.
class Partitions {
public:
	explicit Partitions(const std::filesystem::path& toc): m_folder(toc.parent_path()) {
		m_name = Common::PathToString(toc.stem());
	}
	bool Read(uint32_t partition, uint64_t offset, std::span<uint8_t> out) {
		auto& file = m_files[partition];
		if (file == nullptr) {
			const auto name =
			    partition == 0 ? m_name + ".ucas" : fmt::format("{}_s{}.ucas", m_name, partition);
			const auto path = FindEntry(m_folder, name, true);
			file            = std::make_unique<Common::File>();
			if (path.has_value()) {
				(void)file->Open(*path, Common::File::Mode::Read);
			}
		}
		if (file->IsInvalid() || offset > file->Size() || out.size() > file->Size() - offset ||
		    !file->Seek(offset)) {
			return false;
		}
		uint32_t read = 0;
		file->Read(out.data(), static_cast<uint32_t>(out.size()), &read);
		return read == out.size();
	}

private:
	std::filesystem::path                             m_folder;
	std::string                                       m_name;
	std::map<uint32_t, std::unique_ptr<Common::File>> m_files;
};

// Everything the result depends on, hashed: the version of this code, the game version, the
// program's and the lists' contents, the containers' names and sizes.
std::optional<std::string> SignatureOf(const Request&                         request,
                                       std::span<const std::filesystem::path> containers) {
	std::unique_ptr<XXH3_state_t, decltype(&XXH3_freeState)> state(XXH3_createState(),
	                                                               XXH3_freeState);
	if (state == nullptr || XXH3_64bits_reset(state.get()) != XXH_OK) {
		return std::nullopt;
	}
	const auto add_text = [&](const std::string& text) {
		(void)XXH3_64bits_update(state.get(), text.c_str(), text.size() + 1);
	};
	const auto add_file = [&](const std::filesystem::path& path) {
		Common::File file;
		if (!file.Open(path, Common::File::Mode::Read) || file.IsInvalid()) {
			return false;
		}
		std::vector<uint8_t> piece(size_t {4} << 20u);
		for (uint32_t read = 0;;) {
			file.Read(piece.data(), static_cast<uint32_t>(piece.size()), &read);
			(void)XXH3_64bits_update(state.get(), piece.data(), read);
			if (read != piece.size()) break;
		}
		return true;
	};
	add_text(request.game_version);
	if (!add_file(request.program)) {
		return std::nullopt;
	}
	for (const auto& list: request.lists) {
		if (!add_file(list)) return std::nullopt;
	}
	for (const auto& path: containers) {
		add_text(
		    fmt::format("{} {}", Common::PathToString(path.filename()), Common::File::Size(path)));
	}
	return fmt::format("KytyUnpacked1:{:016x}", XXH3_64bits_digest(state.get()));
}

} // namespace

const char* OutcomeText(Outcome outcome) {
	switch (outcome) {
		case Outcome::Unpacked: return "unpacked";
		case Outcome::NoList: return "the pipeline list names no shaders";
		case Outcome::NoContainers: return "the game has no Unreal Engine containers";
		case Outcome::BadProgram: return "the game's program cannot be read";
		case Outcome::NoDecoder: return "the game's program has no Oodle decoder";
		case Outcome::BadContainer: return "the game's containers cannot be read";
		case Outcome::DoesNotUnpack: return "the game's decoder does not unpack its shaders";
		case Outcome::WriteFailed: return "the unpacked shaders could not be written";
		case Outcome::Crashed: return "the unpacking process ended early";
		case Outcome::TimedOut: return "the unpacking process did not end in time";
	}
	return "failed";
}

Names NamesIn(std::span<const std::filesystem::path> lists) {
	Names names;
	for (const auto& path: lists) {
		const auto contents = PipelineList::Read(path, {});
		for (const auto& entry: contents.compute)
			names.insert(entry.code);
		for (const auto& stage: contents.stages) {
			names.insert(stage.code_id);
			if (stage.back_code_id) names.insert(stage.back_code_id);
		}
	}
	return names;
}

std::vector<std::filesystem::path> FindContainers(const std::filesystem::path& game_folder) {
	std::vector<std::filesystem::path> containers;
	for (const auto& project: Common::File::GetDirEntries(game_folder)) {
		if (project.is_file || project.name == "." || project.name == "..") continue;
		const auto content =
		    FindEntry(game_folder / Common::PathFromUtf8(project.name), "content", false);
		const auto paks = content.has_value() ? FindEntry(*content, "paks", false) : std::nullopt;
		if (!paks.has_value()) continue;
		for (const auto& file: Common::File::GetDirEntries(*paks)) {
			const auto path = *paks / Common::PathFromUtf8(file.name);
			if (file.is_file &&
			    Common::EqualNoCase(Common::PathToString(path.extension()), ".utoc")) {
				containers.push_back(path);
			}
		}
	}
	std::ranges::sort(containers);
	return containers;
}

Report Unpack(const std::filesystem::path& game_folder, const std::filesystem::path& program,
              const Names& wanted, const Sink& sink) {
	Report report;
	auto&  counts  = report.counts;
	counts.wanted  = wanted.size();
	const auto end = [&](Outcome outcome, const std::string& detail = {}) {
		report.outcome = outcome;
		if (!detail.empty()) Print("{}", detail);
		return report;
	};
	if (wanted.empty()) {
		return end(Outcome::NoList);
	}
	const auto containers = FindContainers(game_folder);
	if (containers.empty()) {
		return end(Outcome::NoContainers);
	}
	std::string error;
	const auto  image = Loader::GuestImageCopy::Load(program, error);
	if (image == nullptr) {
		return end(Outcome::BadProgram, error);
	}

	Names                 done;
	std::vector<uint32_t> code;
	const auto            take = [&](uint8_t type, std::span<const uint8_t> bytes) {
		counts.shaders++;
		code.resize(bytes.size() / sizeof(uint32_t));
		std::memcpy(code.data(), bytes.data(), bytes.size());
		const auto id = ShaderCodeId::Of(code);
		if (!wanted.contains(id) && !wanted.contains(ShaderCodeId::Of(ShaderProgramWords(code)))) {
			return;
		}
		if (done.insert(id).second) {
			sink(type, code);
			counts.found++;
		}
	};
	// The shaders of the engine and of linked libraries lie in the program as they are.
	std::vector<std::span<const uint8_t>> segments;
	for (const auto& segment: image->Segments()) {
		if (!segment.executable) {
			segments.push_back(image->Bytes().subspan(segment.address, segment.size));
		}
	}
	UnrealShaders::ForEachProgramShader(segments, take);
	const auto decoder = OodleDecoder::Create(*image, error);
	if (decoder == nullptr) {
		return end(Outcome::NoDecoder, error);
	}
	const auto decompress = [&](std::span<const uint8_t> packed, std::span<uint8_t> out) {
		return decoder->Decompress(packed, out);
	};
	uint64_t             unreadable = 0;
	std::vector<uint8_t> toc;
	std::vector<uint8_t> chunk;
	std::vector<uint8_t> data;
	for (const auto& path: containers) {
		Container container;
		if (!ReadFile(path, MaxTocSize, toc) || !Container::Parse(toc, container, error)) {
			Print("{}: {}", Common::PathToString(path.filename()),
			      error.empty() ? "cannot be read" : error);
			unreadable++;
			continue;
		}
		Partitions partitions(path);
		const auto read = [&](uint32_t partition, uint64_t offset, std::span<uint8_t> out) {
			return partitions.Read(partition, offset, out);
		};
		for (const auto& id: container.Chunks()) {
			if (UnrealShaders::TypeOf(id) != UnrealShaders::ChunkType::ShaderCodeLibrary) continue;
			ShaderLibrary library;
			if (!container.ReadChunk(id, read, decompress, chunk, error) ||
			    !ShaderLibrary::Parse(chunk, library, error)) {
				Print("{}: {}", Common::PathToString(path.filename()), error);
				unreadable++;
				continue;
			}
			counts.libraries++;
			for (const auto& group: library.groups) {
				// Groups may lie in another container of the title; those are not looked for.
				const bool ok =
				    container.ReadChunk(group.chunk, read, decompress, chunk, error) &&
				    ShaderLibrary::Unpack(group, chunk, decompress, data) &&
				    library.ForEachShader(
				        group, data,
				        [&](const ShaderLibrary::Shader&, std::span<const uint8_t> bytes) {
					        UnrealShaders::ForEachAgcBinary(
					            bytes, [&](const UnrealShaders::AgcBinary& binary) {
						            take(binary.type, binary.code);
					            });
				        });
				(ok ? counts.groups : counts.damaged)++;
				if (counts.groups == 0 && counts.damaged >= MaxFirstFailures) {
					return end(Outcome::DoesNotUnpack, error);
				}
			}
		}
	}
	return end(counts.libraries != 0 ? Outcome::Unpacked
	           : unreadable != 0     ? Outcome::BadContainer
	                                 : Outcome::NoContainers);
}

bool WriteReport(const std::filesystem::path& path, const Report& report) {
	std::vector<uint8_t>   payload;
	ManifestFormat::Writer w(payload);
	w.PutEnum(report.outcome);
	for (const auto value: {report.counts.libraries, report.counts.groups, report.counts.damaged,
	                        report.counts.shaders, report.counts.wanted, report.counts.found}) {
		w.Put(value);
	}
	return DriverCacheFile::Store(path, "KytyUnpackReport1", payload.data(), payload.size());
}

std::optional<Report> ReadReport(const std::filesystem::path& path) {
	const auto loaded = DriverCacheFile::Load(path, "KytyUnpackReport1");
	if (loaded.status != DriverCacheFile::LoadStatus::Loaded) {
		return std::nullopt;
	}
	Report                 report;
	ManifestFormat::Reader r(loaded.payload);
	if (!r.GetEnum(report.outcome, static_cast<uint32_t>(Outcome::WriteFailed)) ||
	    !r.Get(report.counts.libraries) || !r.Get(report.counts.groups) ||
	    !r.Get(report.counts.damaged) || !r.Get(report.counts.shaders) ||
	    !r.Get(report.counts.wanted) || !r.Get(report.counts.found) || !r.AtEnd()) {
		return std::nullopt;
	}
	return report;
}

int ToolMain(std::span<const std::string> args) {
	if (args.size() < 4) {
		std::fputs("--unpack-shaders <game folder> <program> <output> <pipeline list>...\n",
		           stdout);
		return 1;
	}
	const auto                         output = Common::PathFromUtf8(args[2]);
	std::vector<std::filesystem::path> lists;
	for (const auto& list: args.subspan(3))
		lists.push_back(Common::PathFromUtf8(list));
	Report report;
	{
		ShaderCodeStore store(output);
		report = Unpack(
		    Common::PathFromUtf8(args[0]), Common::PathFromUtf8(args[1]), NamesIn(lists),
		    [&](uint8_t type, std::span<const uint32_t> code) { (void)store.Add(type, code); });
		if (report.outcome == Outcome::Unpacked && report.counts.found != store.Size()) {
			report.outcome = Outcome::WriteFailed;
		}
	}
	auto path = output;
	path += ".report";
	return WriteReport(path, report) ? 0 : 1;
}

std::filesystem::path StampPath(const std::filesystem::path& cache_folder,
                                const std::string&           title_id) {
	return cache_folder / (title_id + ".v1.unpacked");
}

std::optional<Stamp> ReadStamp(const std::filesystem::path& path, std::string_view signature) {
	const auto loaded = DriverCacheFile::Load(path, signature);
	if (loaded.status != DriverCacheFile::LoadStatus::Loaded) {
		return std::nullopt;
	}
	Stamp                  stamp;
	ManifestFormat::Reader r(loaded.payload);
	if (!r.GetEnum(stamp.outcome, static_cast<uint32_t>(Outcome::TimedOut)) ||
	    !r.Get(stamp.tries) || !r.Get(stamp.store_size) || !r.AtEnd()) {
		return std::nullopt;
	}
	return stamp;
}

bool WriteStamp(const std::filesystem::path& path, std::string_view signature, const Stamp& stamp) {
	std::vector<uint8_t>   payload;
	ManifestFormat::Writer w(payload);
	w.PutEnum(stamp.outcome);
	w.Put(stamp.tries);
	w.Put(stamp.store_size);
	return DriverCacheFile::Store(path, signature, payload.data(), payload.size());
}

bool ShouldRun(const std::optional<Stamp>& stamp, uint64_t store_size) {
	if (!stamp.has_value()) {
		return true;
	}
	if (stamp->outcome == Outcome::Unpacked) {
		return store_size < stamp->store_size;
	}
	return !IsDefinite(stamp->outcome) && stamp->tries < MaxTries;
}

bool RunProcess(const std::vector<std::string>& args) {
	std::vector<const char*> arguments;
	for (const auto& arg: args)
		arguments.push_back(arg.c_str());
	arguments.push_back(nullptr);
	const auto properties = SDL_CreateProperties();
	SDL_SetPointerProperty(properties, SDL_PROP_PROCESS_CREATE_ARGS_POINTER,
	                       static_cast<void*>(arguments.data()));
	// No console window of its own; its exit code is then not reported, the report file is.
	SDL_SetBooleanProperty(properties, SDL_PROP_PROCESS_CREATE_BACKGROUND_BOOLEAN, true);
	auto* process = SDL_CreateProcessWithProperties(properties);
	SDL_DestroyProperties(properties);
	if (process == nullptr) {
		Print("the process cannot be started: {}", SDL_GetError());
		return true;
	}
	const auto deadline = std::chrono::steady_clock::now() + ProcessTimeout;
	bool       ended    = SDL_WaitProcess(process, false, nullptr);
	while (!ended && std::chrono::steady_clock::now() < deadline) {
		std::this_thread::sleep_for(std::chrono::milliseconds {10});
		ended = SDL_WaitProcess(process, false, nullptr);
	}
	if (!ended) {
		SDL_KillProcess(process, true);
	}
	SDL_DestroyProcess(process);
	return ended;
}

void Prepare(const Request& request, const RunTool& run) {
	if (request.lists.empty() || request.title_id.empty()) {
		return;
	}
	const auto containers = FindContainers(request.game_folder);
	if (containers.empty() || request.emulator.empty()) {
		Print("off: {}", containers.empty() ? OutcomeText(Outcome::NoContainers)
		                                    : "this emulator's program file is unknown");
		return;
	}
	const auto start     = std::chrono::steady_clock::now();
	const auto signature = SignatureOf(request, containers);
	if (!signature.has_value()) {
		Print("off: {}", OutcomeText(Outcome::BadProgram));
		return;
	}
	const auto store_path = ShaderCodeStore::PathFor(request.cache_folder, request.title_id);
	const auto stamp_path = StampPath(request.cache_folder, request.title_id);
	const auto size_of    = [](const std::filesystem::path& path) -> uint64_t {
		std::error_code error;
		const auto      size = std::filesystem::file_size(path, error);
		return error ? 0 : size;
	};
	const auto stamp = ReadStamp(stamp_path, *signature);
	if (!ShouldRun(stamp, size_of(store_path))) {
		if (stamp->outcome != Outcome::Unpacked) {
			Print("off: {} (found by an earlier session)", OutcomeText(stamp->outcome));
		}
		return;
	}

	auto output = store_path;
	output += ".unpacking";
	auto report_path = output;
	report_path += ".report";
	std::error_code error;
	std::filesystem::create_directories(request.cache_folder, error);
	const auto remove = [&] {
		std::filesystem::remove(output, error);
		std::filesystem::remove(report_path, error);
	};
	remove();
	std::vector<std::string> args = {Common::PathToString(request.emulator), "--unpack-shaders",
	                                 Common::PathToString(request.game_folder),
	                                 Common::PathToString(request.program),
	                                 Common::PathToString(output)};
	for (const auto& list: request.lists)
		args.push_back(Common::PathToString(list));
	const bool ended = run(args);
	auto       report =
	    ended ? ReadReport(report_path).value_or(Report {}) : Report {.outcome = Outcome::TimedOut};
	size_t added = 0;
	if (report.outcome == Outcome::Unpacked) {
		const ShaderCodeStore unpacked(output);
		ShaderCodeStore       store(store_path);
		added = store.AddAll(unpacked);
		if (!store.Persistent()) {
			report.outcome = Outcome::WriteFailed;
		}
	}
	remove();
	const uint32_t tries = stamp.has_value() ? stamp->tries + 1 : 1;
	(void)WriteStamp(
	    stamp_path, *signature,
	    {.outcome = report.outcome, .tries = tries, .store_size = size_of(store_path)});
	if (report.outcome != Outcome::Unpacked) {
		Print("off: {}{}", OutcomeText(report.outcome),
		      IsDefinite(report.outcome) ? "" : fmt::format(" (try {} of {})", tries, MaxTries));
		return;
	}
	const auto& counts = report.counts;
	Print("{} of the {} shaders the pipeline list names were taken from the game's files ({} new "
	      "to {}; {} looked at in {} libraries{}) in {:.1f} s",
	      counts.found, counts.wanted, added, Common::PathToString(store_path), counts.shaders,
	      counts.libraries,
	      counts.damaged != 0 ? fmt::format(", {} damaged groups left out", counts.damaged)
	                          : std::string {},
	      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

} // namespace Libs::Graphics::ShaderUnpacker
