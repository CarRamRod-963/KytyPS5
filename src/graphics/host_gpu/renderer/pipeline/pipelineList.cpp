#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"

#include "graphics/shader/shaderProgramSize.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <unordered_set>
#include <utility>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

using ManifestFormat::Reader;
using ManifestFormat::Writer;

constexpr ManifestFormat::Magic ListMagic    = {'K', 'y', 'P', 'l', 'L', 'i', 's', 't'};
constexpr uint8_t               KindHeader   = 1;
constexpr uint8_t               KindCompute  = 2;
constexpr uint8_t               KindStage    = 3;
constexpr uint8_t               KindPipeline = 4;
// Kind and (from version 2) the source count.
constexpr size_t EntryPrefix(uint32_t version) {
	return 1 + (version >= 2 ? sizeof(uint32_t) : 0);
}
// Code id and code-only flag.
constexpr size_t ComputeFields = sizeof(uint64_t) + sizeof(uint32_t) + 1;

bool ValidTitle(const std::string& title) {
	return !title.empty() && title.size() <= PipelineList::MaxTitleLength &&
	       std::ranges::all_of(
	           title, [](unsigned char c) { return std::isalnum(c) != 0 || c == '-' || c == '_'; });
}

bool ValidVersion(const std::string& version) {
	return version.size() <= PipelineList::MaxVersionLength &&
	       std::ranges::all_of(version, [](unsigned char c) { return c >= 0x20u && c < 0x7fu; });
}

bool GetString(Reader& r, std::string& out, uint32_t max) {
	uint32_t size = 0;
	if (!r.Get(size) || size > max) {
		return false;
	}
	out.assign(size, '?');
	for (auto& c: out) {
		if (!r.Get(c)) return false;
	}
	return true;
}

void PutString(Writer& w, const std::string& value) {
	w.Put(static_cast<uint32_t>(value.size()));
	for (const char c: value)
		w.Put(c);
}

bool UsesAny(const GraphicsPipelineRecord& pipeline, const std::unordered_set<uint64_t>& stages) {
	return std::ranges::any_of(pipeline.VertexStages(),
	                           [&](uint64_t key) { return stages.contains(key); }) ||
	       stages.contains(pipeline.pixel_stage);
}

// The serialized compute body with the code's length (the code itself is not listed).
std::vector<uint8_t> ComputeBody(const PipelineListContents::Compute& entry) {
	auto record = entry.record;
	record.code = std::make_shared<const std::vector<uint32_t>>(entry.code.words);
	return ProgramManifest::EncodeComputeBody(record);
}

} // namespace

const char* PipelineList::RefusalText(Refusal refusal) {
	switch (refusal) {
		case Refusal::None: return "accepted";
		case Refusal::Missing: return "missing";
		case Refusal::TooLarge: return "larger than a list may be";
		case Refusal::NotAList: return "not a pipeline list";
		case Refusal::OtherFormat: return "of a list format this build does not read";
		case Refusal::OtherTitle: return "the list of another title";
		case Refusal::OtherLayout: return "of a record layout this build cannot use";
		case Refusal::TooManyEntries: return "longer than a list may be";
	}
	return "refused";
}

uint64_t PipelineList::ComputeKey(const PipelineListContents::Compute& entry) {
	auto   body = ComputeBody(entry);
	Writer w(body);
	w.Put(entry.code.hash);
	w.PutBool(entry.code_only);
	return XXH3_64bits(body.data(), body.size());
}

PipelineListContents PipelineList::FromManifests(const std::string&      title_id,
                                                 const ProgramManifest*  programs,
                                                 const ProgramManifest*  created,
                                                 const PipelineManifest* pipelines,
                                                 const std::string&      game_version) {
	PipelineListContents contents;
	contents.title_id     = title_id;
	contents.game_version = game_version;
	std::unordered_set<uint64_t> recorded_shaders;
	const auto add_compute = [&](const ComputeProgramRecord& record, bool code_only) {
		if (!ManifestFormat::HasValidChannelOrders(record.specialization)) return;
		PipelineListContents::Compute entry {
		    .code = ShaderCodeId::Of(*record.code), .record = record, .code_only = code_only};
		entry.record.code = nullptr;
		contents.compute.push_back(std::move(entry));
	};
	if (programs != nullptr) {
		for (const auto& record: programs->Records()) {
			add_compute(*record, false);
			recorded_shaders.insert(record->shader_hash);
		}
	}
	// The created shaders the precompile builds code-only: those without a recorded program.
	if (created != nullptr) {
		for (const auto& record: created->Records()) {
			if (!recorded_shaders.contains(record->shader_hash)) {
				add_compute(*record, true);
			}
		}
	}
	if (pipelines != nullptr) {
		std::unordered_set<uint64_t> foreign;
		for (const auto& stage: pipelines->Stages()) {
			if (!ManifestFormat::HasValidChannelOrders(stage->specialization)) {
				foreign.insert(stage->Key());
			}
		}
		std::unordered_set<uint64_t> used;
		for (const auto& pipeline: pipelines->Pipelines()) {
			if (UsesAny(*pipeline, foreign)) continue;
			contents.pipelines.push_back(*pipeline);
			used.insert(pipeline->VertexStages().begin(), pipeline->VertexStages().end());
			if (pipeline->pixel_stage != 0) {
				used.insert(pipeline->pixel_stage);
			}
		}
		for (const auto& stage: pipelines->Stages()) {
			if (used.contains(stage->Key())) {
				auto entry      = *stage;
				entry.code      = nullptr;
				entry.back_code = nullptr;
				contents.stages.push_back(std::move(entry));
			}
		}
	}
	return contents;
}

bool PipelineList::Write(const std::filesystem::path& path, const PipelineListContents& contents) {
	std::vector<std::vector<uint8_t>> payloads;
	const auto                        begin = [&](uint8_t kind, uint32_t sources) {
		std::vector<uint8_t> payload;
		Writer               w(payload);
		w.Put(kind);
		w.Put(std::max(sources, 1u));
		return payload;
	};
	{
		auto   header = begin(KindHeader, 1);
		Writer w(header);
		PutString(w, contents.title_id);
		PutString(w, contents.game_version);
		w.Put(ProgramManifest::FormatVersion);
		w.Put(PipelineRecordFormat::LayoutVersion);
		payloads.push_back(std::move(header));
	}
	for (const auto& entry: contents.compute) {
		auto   payload = begin(KindCompute, entry.sources);
		Writer w(payload);
		w.Put(entry.code.hash);
		w.Put(entry.code.words);
		w.PutBool(entry.code_only);
		const auto body = ComputeBody(entry);
		payload.insert(payload.end(), body.begin(), body.end());
		payloads.push_back(std::move(payload));
	}
	for (size_t i = 0; i < contents.stages.size(); i++) {
		auto   payload = begin(KindStage, contents.StageSources(i));
		Writer w(payload);
		PipelineRecordFormat::PutStage(w, contents.stages[i]);
		w.Put(contents.stages[i].spirv_hash);
		payloads.push_back(std::move(payload));
	}
	for (size_t i = 0; i < contents.pipelines.size(); i++) {
		auto   payload = begin(KindPipeline, contents.PipelineSources(i));
		Writer w(payload);
		PipelineRecordFormat::PutPipeline(w, contents.pipelines[i]);
		payloads.push_back(std::move(payload));
	}
	return ManifestFormat::WriteEntryFile(path, ListMagic, FormatVersion, payloads);
}

PipelineListContents PipelineList::Read(const std::filesystem::path& path,
                                        const std::string& title_id, ReadStats* stats,
                                        const Limits& limits) {
	PipelineListContents contents;
	ReadStats            local;
	auto&                s = stats != nullptr ? *stats : local;
	s                      = {};
	std::error_code error;
	const auto      size = std::filesystem::file_size(path, error);
	if (error) {
		s.refusal = Refusal::Missing;
		return contents;
	}
	if (size > limits.max_file_size) {
		s.refusal = Refusal::TooLarge;
		return contents;
	}
	bool                         have_header = false;
	bool                         usable      = false;
	bool                         too_many    = false;
	std::unordered_set<uint64_t> foreign_stages;
	const auto                   parse = [&](std::span<const uint8_t> payload, uint32_t version) {
		if (version != 1 && version != FormatVersion) {
			return false;
		}
		Reader   r(payload);
		uint8_t  kind    = 0;
		uint32_t sources = 1;
		if (!r.Get(kind) || (version >= 2 && (!r.Get(sources) || sources == 0))) {
			return false;
		}
		if (!have_header) {
			// The first entry names the title, the game version and the record layouts.
			std::string title;
			std::string game_version;
			if (kind != KindHeader || !GetString(r, title, MaxTitleLength) || !ValidTitle(title) ||
			    (version >= 2 &&
			     (!GetString(r, game_version, MaxVersionLength) || !ValidVersion(game_version)))) {
				return false;
			}
			uint32_t compute_layout = 0;
			uint32_t record_layout  = 0;
			if (!r.Get(compute_layout) || !r.Get(record_layout) || !r.AtEnd()) {
				return false;
			}
			have_header           = true;
			contents.title_id     = title;
			contents.game_version = game_version;
			s.title_id            = title;
			s.game_version        = game_version;
			s.title_matches       = title_id.empty() || title == title_id;
			const bool layout     = compute_layout == ProgramManifest::FormatVersion &&
			                        record_layout == PipelineRecordFormat::LayoutVersion;
			s.refusal             = !s.title_matches ? Refusal::OtherTitle
			                        : !layout        ? Refusal::OtherLayout
			                                         : Refusal::None;
			usable                = s.refusal == Refusal::None;
			return true;
		}
		if (!usable) {
			s.rejected++;
			return true;
		}
		switch (kind) {
			case KindCompute: {
				if (contents.compute.size() >= limits.max_compute) {
					too_many = true;
					return false;
				}
				PipelineListContents::Compute entry;
				uint32_t                      words = 0;
				entry.sources                       = sources;
				if (!r.Get(entry.code.hash) || !r.Get(entry.code.words) || !entry.code ||
				    !r.GetBool(entry.code_only) ||
				    !ProgramManifest::DecodeComputeBody(
				        payload.subspan(EntryPrefix(version) + ComputeFields), entry.record,
				        words) ||
				    words != entry.code.words) {
					return false;
				}
				if (!ManifestFormat::HasValidChannelOrders(entry.record.specialization)) {
					s.foreign++;
					return true;
				}
				contents.compute.push_back(std::move(entry));
				return true;
			}
			case KindStage: {
				if (contents.stages.size() >= limits.max_stages) {
					too_many = true;
					return false;
				}
				GraphicsStageRecord stage;
				if (!PipelineRecordFormat::GetStage(r, stage) || !r.Get(stage.spirv_hash) ||
				    !r.AtEnd()) {
					return false;
				}
				if (!ManifestFormat::HasValidChannelOrders(stage.specialization)) {
					foreign_stages.insert(stage.Key());
					s.foreign++;
					return true;
				}
				contents.stages.push_back(std::move(stage));
				contents.stage_sources.push_back(sources);
				return true;
			}
			case KindPipeline: {
				if (contents.pipelines.size() >= limits.max_pipelines) {
					too_many = true;
					return false;
				}
				GraphicsPipelineRecord record;
				if (!PipelineRecordFormat::GetPipeline(r, record) || !r.AtEnd()) {
					return false;
				}
				if (UsesAny(record, foreign_stages)) {
					s.foreign++;
					return true;
				}
				contents.pipelines.push_back(record);
				contents.pipeline_sources.push_back(sources);
				return true;
			}
			default: return false;
		}
	};
	const auto read = ManifestFormat::ReadEntryFile(path, ListMagic, parse);
	if (read.valid && read.version != 1 && read.version != FormatVersion) {
		s.refusal = Refusal::OtherFormat;
	} else if (!read.valid || !have_header) {
		s.refusal = Refusal::NotAList;
	} else if (too_many) {
		s.refusal = Refusal::TooManyEntries;
	}
	s.valid         = read.valid && have_header && s.refusal != Refusal::OtherFormat;
	s.dropped_bytes = read.valid ? read.size - read.intact : read.size;
	if (s.refusal != Refusal::None) {
		contents.compute.clear();
		contents.stages.clear();
		contents.pipelines.clear();
		contents.stage_sources.clear();
		contents.pipeline_sources.clear();
	}
	return contents;
}

PipelineListContents PipelineList::Merge(std::span<const PipelineListContents> inputs) {
	PipelineListContents out;
	if (inputs.empty()) {
		return out;
	}
	out.title_id     = inputs.front().title_id;
	out.game_version = inputs.front().game_version;
	for (const auto& input: inputs) {
		if (input.game_version != out.game_version) out.game_version.clear();
	}
	// Each entry at its earliest first-seen position among the inputs; an input counts an entry
	// once.
	struct Slot {
		size_t   index    = 0;
		uint64_t position = UINT64_MAX;
		uint32_t sources  = 0;
	};
	const auto merge = [&]<typename Entry, typename KeyOf, typename SourcesOf>(
	                       std::vector<Entry>& entries, std::vector<Slot>& slots,
	                       const std::vector<Entry>& input, KeyOf key_of, SourcesOf sources_of,
	                       std::unordered_map<uint64_t, size_t>& index) {
		std::unordered_set<uint64_t> seen;
		for (size_t i = 0; i < input.size(); i++) {
			const auto key = key_of(input[i]);
			if (!seen.insert(key).second) continue;
			auto [found, added] = index.try_emplace(key, slots.size());
			if (added) {
				slots.push_back({.index = entries.size()});
				entries.push_back(input[i]);
			}
			auto& slot    = slots[found->second];
			slot.position = std::min(slot.position, FirstSeenPosition(i, input.size()));
			slot.sources  = static_cast<uint32_t>(
			    std::min<uint64_t>(uint64_t {slot.sources} + sources_of(i), UINT32_MAX));
		}
	};
	std::vector<PipelineListContents::Compute> compute;
	std::vector<GraphicsStageRecord>           stages;
	std::vector<GraphicsPipelineRecord>        pipelines;
	std::vector<Slot>                          compute_slots;
	std::vector<Slot>                          stage_slots;
	std::vector<Slot>                          pipeline_slots;
	std::unordered_map<uint64_t, size_t>       compute_index;
	std::unordered_map<uint64_t, size_t>       stage_index;
	std::unordered_map<uint64_t, size_t>       pipeline_index;
	for (const auto& input: inputs) {
		merge(
		    compute, compute_slots, input.compute, [](const auto& e) { return ComputeKey(e); },
		    [&](size_t i) { return input.compute[i].sources; }, compute_index);
		merge(
		    stages, stage_slots, input.stages, [](const auto& e) { return e.Key(); },
		    [&](size_t i) { return input.StageSources(i); }, stage_index);
		merge(
		    pipelines, pipeline_slots, input.pipelines, [](const auto& e) { return e.Key(); },
		    [&](size_t i) { return input.PipelineSources(i); }, pipeline_index);
	}
	// The build order: a list is built from its front while the game already runs, so what most
	// inputs needed goes first and what a single input held goes last.
	const auto order = [](std::vector<Slot>& slots) {
		std::ranges::stable_sort(slots, [](const Slot& a, const Slot& b) {
			return a.sources != b.sources ? a.sources > b.sources : a.position < b.position;
		});
	};
	order(compute_slots);
	order(stage_slots);
	order(pipeline_slots);
	for (const auto& slot: compute_slots) {
		out.compute.push_back(std::move(compute[slot.index]));
		out.compute.back().sources = slot.sources;
	}
	for (const auto& slot: stage_slots) {
		out.stages.push_back(std::move(stages[slot.index]));
		out.stage_sources.push_back(slot.sources);
	}
	for (const auto& slot: pipeline_slots) {
		out.pipelines.push_back(pipelines[slot.index]);
		out.pipeline_sources.push_back(slot.sources);
	}
	return out;
}

void PipelineList::KeepSeenIn(PipelineListContents& contents, uint32_t min_sources) {
	std::erase_if(contents.compute, [&](const auto& entry) { return entry.sources < min_sources; });
	std::unordered_set<uint64_t>        stages;
	std::vector<GraphicsStageRecord>    kept_stages;
	std::vector<uint32_t>               kept_stage_sources;
	std::vector<GraphicsPipelineRecord> kept_pipelines;
	std::vector<uint32_t>               kept_pipeline_sources;
	for (size_t i = 0; i < contents.stages.size(); i++) {
		if (contents.StageSources(i) >= min_sources) {
			stages.insert(contents.stages[i].Key());
		}
	}
	std::unordered_set<uint64_t> used;
	for (size_t i = 0; i < contents.pipelines.size(); i++) {
		const auto& pipeline = contents.pipelines[i];
		bool        complete = contents.PipelineSources(i) >= min_sources;
		for (const auto key: pipeline.VertexStages())
			complete = complete && stages.contains(key);
		complete = complete && (pipeline.pixel_stage == 0 || stages.contains(pipeline.pixel_stage));
		if (!complete) continue;
		used.insert(pipeline.VertexStages().begin(), pipeline.VertexStages().end());
		if (pipeline.pixel_stage != 0) used.insert(pipeline.pixel_stage);
		kept_pipelines.push_back(pipeline);
		kept_pipeline_sources.push_back(contents.PipelineSources(i));
	}
	for (size_t i = 0; i < contents.stages.size(); i++) {
		const auto key = contents.stages[i].Key();
		if (stages.contains(key) && used.contains(key)) {
			kept_stages.push_back(std::move(contents.stages[i]));
			kept_stage_sources.push_back(contents.StageSources(i));
		}
	}
	contents.stages           = std::move(kept_stages);
	contents.stage_sources    = std::move(kept_stage_sources);
	contents.pipelines        = std::move(kept_pipelines);
	contents.pipeline_sources = std::move(kept_pipeline_sources);
}

PipelineListResolver::PipelineListResolver(PipelineListContents contents) {
	m_compute.reserve(contents.compute.size());
	const auto code_only = static_cast<size_t>(
	    std::ranges::count_if(contents.compute, [](const auto& entry) { return entry.code_only; }));
	const std::array<size_t, 2> kind_counts {contents.compute.size() - code_only, code_only};
	std::array<size_t, 2>       kind_ranks {};
	for (auto& entry: contents.compute) {
		const auto kind     = entry.code_only ? 1u : 0u;
		const auto position = FirstSeenPosition(kind_ranks[kind]++, kind_counts[kind]);
		m_waiting[entry.code].compute.push_back(m_compute.size());
		m_compute.push_back({.entry = std::move(entry), .position = position});
	}
	std::unordered_map<uint64_t, size_t> stage_index;
	m_stages.reserve(contents.stages.size());
	for (auto& record: contents.stages) {
		const auto key = record.Key();
		if (!stage_index.try_emplace(key, m_stages.size()).second) {
			continue;
		}
		StageState state {.record = std::move(record)};
		state.missing    = 1u + (state.record.back_code_id ? 1u : 0u);
		const auto index = m_stages.size();
		m_waiting[state.record.code_id].stages.push_back(index);
		if (state.record.back_code_id) {
			m_waiting[state.record.back_code_id].stages.push_back(index);
		}
		m_stages.push_back(std::move(state));
	}
	m_pipelines.reserve(contents.pipelines.size());
	for (auto& record: contents.pipelines) {
		PipelineState state;
		bool          complete = true;
		const auto    add      = [&](uint64_t key) {
			const auto found = stage_index.find(key);
			if (found == stage_index.end()) {
				complete = false;
				return;
			}
			state.stages.push_back(found->second);
		};
		for (const auto key: record.VertexStages())
			add(key);
		if (record.pixel_stage != 0) {
			add(record.pixel_stage);
		}
		if (!complete) {
			m_broken++;
			continue;
		}
		const auto index = m_pipelines.size();
		for (const auto stage: state.stages) {
			m_stages[stage].pipelines.push_back(index);
		}
		state.missing = static_cast<uint32_t>(state.stages.size());
		state.record  = std::make_shared<const GraphicsPipelineRecord>(record);
		m_pipelines.push_back(std::move(state));
	}
	for (size_t i = 0; i < m_pipelines.size(); i++) {
		m_pipelines[i].position = FirstSeenPosition(i, m_pipelines.size());
	}
}

void PipelineListResolver::Supply(const ShaderCodeId& id, const ShaderCode& code, Resolved& out) {
	const auto waiting = m_waiting.find(id);
	if (waiting == m_waiting.end() || code == nullptr || ShaderCodeId::Of(*code) != id) {
		return;
	}
	const auto waiters = std::move(waiting->second);
	m_waiting.erase(waiting);
	for (const auto index: waiters.compute) {
		auto& state = m_compute[index];
		if (state.done) continue;
		state.done   = true;
		auto record  = std::make_shared<ComputeProgramRecord>(state.entry.record);
		record->code = code;
		out.compute.push_back(std::move(record));
		out.compute_code_only.push_back(state.entry.code_only);
		out.compute_position.push_back(state.position);
		m_compute_resolved++;
	}
	for (const auto index: waiters.stages) {
		auto& stage = m_stages[index];
		if (stage.record.code_id == id) stage.front = code;
		if (stage.record.back_code_id == id) stage.back = code;
		if (stage.missing == 0 || --stage.missing != 0) {
			continue;
		}
		auto done       = std::make_shared<GraphicsStageRecord>(stage.record);
		done->code      = stage.front;
		done->back_code = stage.back;
		stage.done      = std::move(done);
		for (const auto pipeline_index: stage.pipelines) {
			auto& pipeline = m_pipelines[pipeline_index];
			if (pipeline.done || --pipeline.missing != 0) {
				continue;
			}
			pipeline.done = true;
			Resolved::Pipeline resolved {.record = pipeline.record, .position = pipeline.position};
			const auto         vertex_count = pipeline.record->vertex_stage_count;
			for (uint32_t i = 0; i < pipeline.stages.size(); i++) {
				const auto& stage_record = m_stages[pipeline.stages[i]].done;
				if (i < vertex_count) {
					resolved.vertex_stages.push_back(stage_record);
				} else {
					resolved.pixel_stage = stage_record;
				}
			}
			out.pipelines.push_back(std::move(resolved));
			m_pipelines_resolved++;
		}
	}
}

PipelineListResolver::Resolved PipelineListResolver::Resolve(const Lookup& lookup) {
	std::lock_guard           lock(m_mutex);
	Resolved                  out;
	std::vector<ShaderCodeId> ids;
	ids.reserve(m_waiting.size());
	for (const auto& [id, waiters]: m_waiting) {
		(void)waiters;
		ids.push_back(id);
	}
	for (const auto& id: ids) {
		if (auto code = lookup(id); code != nullptr) {
			Supply(id, code, out);
		}
	}
	return out;
}

PipelineListResolver::Resolved PipelineListResolver::OnCode(std::span<const uint32_t> code) {
	const auto      id      = ShaderCodeId::Of(code);
	const auto      program = ShaderProgramWords(code);
	std::lock_guard lock(m_mutex);
	Resolved        out;
	if (m_waiting.contains(id)) {
		Supply(id, std::make_shared<const std::vector<uint32_t>>(code.begin(), code.end()), out);
	}
	// Graphics stages name the program words of a binary, compute programs the whole binary.
	if (program.size() != code.size()) {
		if (const auto program_id = ShaderCodeId::Of(program); m_waiting.contains(program_id)) {
			Supply(program_id,
			       std::make_shared<const std::vector<uint32_t>>(program.begin(), program.end()),
			       out);
		}
	}
	return out;
}

PipelineListResolver::Counts PipelineListResolver::GetCounts() const {
	std::lock_guard lock(m_mutex);
	return {.compute            = m_compute.size(),
	        .compute_resolved   = m_compute_resolved,
	        .pipelines          = m_pipelines.size(),
	        .pipelines_resolved = m_pipelines_resolved,
	        .pipelines_broken   = m_broken,
	        .shaders_pending    = m_waiting.size()};
}

bool PipelineListResolver::Pending() const {
	std::lock_guard lock(m_mutex);
	return !m_waiting.empty();
}

std::unordered_set<uint64_t> PipelineListResolver::PendingShaderHashes() const {
	std::lock_guard              lock(m_mutex);
	std::unordered_set<uint64_t> hashes;
	for (const auto& state: m_compute) {
		if (!state.done) hashes.insert(state.entry.record.shader_hash);
	}
	for (const auto& stage: m_stages) {
		if (stage.missing != 0) hashes.insert(stage.record.shader_hash);
	}
	return hashes;
}

} // namespace Libs::Graphics
