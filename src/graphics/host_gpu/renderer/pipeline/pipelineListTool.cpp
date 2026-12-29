#include "graphics/host_gpu/renderer/pipeline/pipelineListTool.h"

#include "common/stringUtils.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"

#include <array>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fmt/format.h>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace Libs::Graphics {

namespace {

template <typename... Args>
void Print(fmt::format_string<Args...> format, Args&&... args) {
	std::fputs(fmt::format(format, std::forward<Args>(args)...).c_str(), stdout);
	std::fputc('\n', stdout);
}

// The titles whose manifests a pipeline cache folder holds.
std::set<std::string> TitlesIn(const std::filesystem::path& folder) {
	std::set<std::string> titles;
	std::error_code       error;
	for (const auto& file: std::filesystem::directory_iterator(folder, error)) {
		const auto name = file.path().filename().string();
		for (const std::string suffix: {".v5.programs", ".v10.pipelines"}) {
			if (name.size() > suffix.size() && name.ends_with(suffix)) {
				titles.insert(name.substr(0, name.size() - suffix.size()));
			}
		}
	}
	return titles;
}

// The list of a pipeline cache folder's manifests. The manifests are read from copies: a manifest
// rewrites a damaged file it loads, and the folder may belong to a running emulator.
std::optional<PipelineListContents> FromFolder(const std::filesystem::path& folder,
                                               std::string& title_id, std::string& problem) {
	auto cache = folder;
	if (TitlesIn(cache).empty() && !TitlesIn(folder / "_PipelineCache").empty()) {
		cache = folder / "_PipelineCache";
	}
	const auto titles = TitlesIn(cache);
	if (title_id.empty()) {
		if (titles.size() != 1) {
			problem = titles.empty() ? "no manifests" : "the manifests of several titles (--title)";
			return std::nullopt;
		}
		title_id = *titles.begin();
	} else if (!titles.contains(title_id)) {
		problem = "no manifests of " + title_id;
		return std::nullopt;
	}
	std::error_code error;
	const auto      copy = std::filesystem::temp_directory_path(error) /
	                       fmt::format("kyty_merge_pipeline_lists_{:016x}",
	                                   std::hash<std::string> {}(cache.string() + title_id));
	std::filesystem::remove_all(copy, error);
	std::filesystem::create_directories(copy, error);
	if (error) {
		problem = "no temporary folder";
		return std::nullopt;
	}
	for (const auto& path: {ProgramManifest::PathFor(cache, title_id),
	                        ProgramManifest::CreatedPathFor(cache, title_id),
	                        PipelineManifest::PathFor(cache, title_id)}) {
		std::filesystem::copy_file(path, copy / path.filename(), error);
		error.clear();
	}
	std::optional<PipelineListContents> contents;
	{
		const ProgramManifest  programs(ProgramManifest::PathFor(copy, title_id));
		const ProgramManifest  created(ProgramManifest::CreatedPathFor(copy, title_id));
		const PipelineManifest pipelines(PipelineManifest::PathFor(copy, title_id));
		contents = PipelineList::FromManifests(title_id, &programs, &created, &pipelines);
	}
	std::filesystem::remove_all(copy, error);
	return contents;
}

bool ParseCount(const std::string& text, uint32_t& value) {
	const auto* end = text.data() + text.size();
	return !text.empty() && std::from_chars(text.data(), end, value).ptr == end;
}

std::string Describe(const PipelineListContents& contents) {
	size_t code_only = 0;
	for (const auto& entry: contents.compute)
		code_only += entry.code_only ? 1u : 0u;
	return fmt::format(
	    "{} compute programs ({} created code-only), {} graphics pipelines, {} stages",
	    contents.compute.size(), code_only, contents.pipelines.size(), contents.stages.size());
}

} // namespace

int MergePipelineLists(std::span<const std::string> args) {
	if (args.empty()) {
		Print("--merge-pipeline-lists <out> [--title <id>] [--game-version <v>] [--min-sources "
		      "<n>] <list or pipeline cache folder>...");
		return 1;
	}
	const std::filesystem::path out = Common::PathFromUtf8(args.front());
	std::string                 title_id;
	std::optional<std::string>  game_version;
	uint32_t                    min_sources = 1;
	std::vector<std::string>    inputs;
	for (size_t i = 1; i < args.size(); i++) {
		const auto& arg = args[i];
		if ((arg == "--title" || arg == "--game-version" || arg == "--min-sources") &&
		    i + 1 < args.size()) {
			const auto& value = args[++i];
			if (arg == "--title") {
				title_id = value;
			} else if (arg == "--game-version") {
				game_version = value;
			} else if (!ParseCount(value, min_sources) || min_sources == 0) {
				Print("Pipeline lists: invalid source count {}", value);
				return 1;
			}
		} else {
			inputs.push_back(arg);
		}
	}
	if (game_version.has_value() && game_version->size() > PipelineList::MaxVersionLength) {
		Print("Pipeline lists: invalid game version");
		return 1;
	}
	std::vector<PipelineListContents> lists;
	for (const auto& input: inputs) {
		const auto      path = Common::PathFromUtf8(input);
		std::error_code error;
		if (std::filesystem::is_directory(path, error)) {
			std::string problem;
			auto        contents = FromFolder(path, title_id, problem);
			if (!contents.has_value()) {
				Print("Pipeline lists: {}: left out ({})", input, problem);
				continue;
			}
			const PipelineList::Limits limits;
			if (contents->compute.size() > limits.max_compute ||
			    contents->stages.size() > limits.max_stages ||
			    contents->pipelines.size() > limits.max_pipelines) {
				Print("Pipeline lists: {}: left out ({})", input,
				      PipelineList::RefusalText(PipelineList::Refusal::TooManyEntries));
				continue;
			}
			Print("Pipeline lists: {}: {} from the manifests of {}", input, Describe(*contents),
			      title_id);
			lists.push_back(std::move(*contents));
			continue;
		}
		PipelineList::ReadStats stats;
		auto                    contents = PipelineList::Read(path, title_id, &stats);
		if (stats.refusal != PipelineList::Refusal::None) {
			Print("Pipeline lists: {}: left out ({}{})", input,
			      PipelineList::RefusalText(stats.refusal),
			      stats.refusal == PipelineList::Refusal::OtherTitle ? ": " + stats.title_id
			                                                         : std::string {});
			continue;
		}
		if (title_id.empty()) {
			title_id = contents.title_id;
		}
		Print("Pipeline lists: {}: {} (game {}){}{}", input, Describe(contents),
		      contents.game_version.empty() ? "version unknown" : contents.game_version,
		      stats.foreign != 0
		          ? fmt::format(", {} entries of another recompiler left out", stats.foreign)
		          : std::string {},
		      stats.dropped_bytes != 0
		          ? fmt::format(", {} damaged bytes at its end dropped", stats.dropped_bytes)
		          : std::string {});
		lists.push_back(std::move(contents));
	}
	if (lists.empty()) {
		Print("Pipeline lists: nothing to merge");
		return 1;
	}
	auto merged = PipelineList::Merge(lists);
	if (game_version.has_value()) {
		merged.game_version = *game_version;
	}
	const auto before = merged.Entries();
	PipelineList::KeepSeenIn(merged, min_sources);
	std::array<size_t, 4> by_sources {};
	for (const auto& entry: merged.compute)
		by_sources[std::min<uint32_t>(entry.sources, 3u)]++;
	for (size_t i = 0; i < merged.stages.size(); i++)
		by_sources[std::min<uint32_t>(merged.StageSources(i), 3u)]++;
	for (size_t i = 0; i < merged.pipelines.size(); i++)
		by_sources[std::min<uint32_t>(merged.PipelineSources(i), 3u)]++;
	if (!PipelineList::Write(out, merged)) {
		Print("Pipeline lists: failed to write {}", args.front());
		return 1;
	}
	std::error_code error;
	Print("Pipeline lists: wrote {} to {} ({} KiB, title {}, game {}): {} of {} entries kept "
	      "(--min-sources {}); entries held by 1 input {}, 2 inputs {}, 3 or more {}",
	      Describe(merged), args.front(), std::filesystem::file_size(out, error) / 1024u,
	      merged.title_id, merged.game_version.empty() ? "version unknown" : merged.game_version,
	      merged.Entries(), before, min_sources, by_sources[1], by_sources[2], by_sources[3]);
	return 0;
}

} // namespace Libs::Graphics
