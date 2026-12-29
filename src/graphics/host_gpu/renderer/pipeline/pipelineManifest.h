#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINEMANIFEST_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINEMANIFEST_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/pipeline/manifestFormat.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineState.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

// Guest code by content: the XXH3-64 of its bytes and its length in words. Names a shader without
// its code, so that records can be shared without the game's code.
struct ShaderCodeId {
	uint64_t hash  = 0;
	uint32_t words = 0;

	[[nodiscard]] static ShaderCodeId Of(std::span<const uint32_t> code);
	[[nodiscard]] explicit            operator bool() const { return words != 0; }
	bool                              operator==(const ShaderCodeId&) const = default;
};

struct ShaderCodeIdHash {
	size_t operator()(const ShaderCodeId& id) const {
		return static_cast<size_t>(id.hash ^ (uint64_t {id.words} << 32u));
	}
};

using ShaderCode = std::shared_ptr<const std::vector<uint32_t>>;

// A graphics shader stage program as the pipeline cache translated it (ProgramCache::Get): the
// guest code, the static input the translation reads and the resource specialization the module
// was compiled for. Like ComputeProgramRecord, it re-translates with any later recompiler.
struct GraphicsStageRecord {
	// The logical stage: Vertex, Mesh, Local, TessellationControl, TessellationEvaluation or
	// Pixel.
	ShaderType stage = ShaderType::Unknown;
	// The program hash the pipeline cache keys the program by.
	uint64_t shader_hash = 0;
	// The code by content (part of the key), and the code itself when it is known (SetCode).
	ShaderCodeId code_id;
	ShaderCodeId back_code_id;
	ShaderCode   code;
	// The second half of a merged program (ShaderParams::back_code), else null.
	ShaderCode back_code;
	uint32_t   user_data_count = 0;
	// The push constants the stage may take (ProgramCache::Get): the pixel stage takes the end of
	// the window, the others its beginning.
	ShaderRecompiler::IR::PushData::Window push_data;
	// The input of the stage (vertex for every stage but Pixel), with the runtime fields
	// (addresses, record counts, stage handles) cleared (StaticInput).
	ShaderVertexInputInfo                        vertex;
	ShaderPixelInputInfo                         pixel;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	// Hash of the SPIR-V the recording build emitted; not part of the key.
	uint64_t spirv_hash = 0;

	// Sets the code and the ids that name it.
	void                                       SetCode(ShaderCode front, ShaderCode back);
	[[nodiscard]] uint64_t                     Key() const;
	[[nodiscard]] static ShaderVertexInputInfo StaticInput(const ShaderVertexInputInfo& input);
	[[nodiscard]] static ShaderPixelInputInfo  StaticInput(const ShaderPixelInputInfo& input);
	[[nodiscard]] static bool                  IsGraphicsStage(ShaderType stage);
};

// A graphics pipeline as PipelineCache::FindGraphicsPipeline keys it, with its stages named by
// GraphicsStageRecord::Key.
struct GraphicsPipelineRecord {
	// One vertex-side stage, or three for tessellation (local, control, evaluation).
	std::array<uint64_t, 3> vertex_stages {};
	uint32_t                vertex_stage_count = 0;
	// Zero without a pixel stage.
	uint64_t                 pixel_stage = 0;
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	[[nodiscard]] uint64_t                  Key() const;
	[[nodiscard]] std::span<const uint64_t> VertexStages() const {
		return std::span(vertex_stages).first(vertex_stage_count);
	}
};

// The serialized records, shared by PipelineManifest and PipelineList. Decoding validates every
// field against the values the pipeline cache can produce, so that a damaged or foreign record
// is rejected instead of reaching the recompiler or the driver.
namespace PipelineRecordFormat {
// Changes with the stored fields of any record. Layout 2: the vertex stage's indirect-draw
// offsets as upstream's ShaderIndirectOffsets, the pixel stage's integer target masks, no cull
// mode or front face (dynamic state). Layout 3: the sRGB fields of image specializations.
// Layout 4: the mesh stage's output primitive size. Layout 5: a stage's push-data window (the
// pixel stage takes the end of the push constants) instead of the cursor the stages advanced in
// turn. Layouts 1 to 4 are still read (and written, for tests); their stages carry the cursor in
// push_data.begin and an end of PushData::DwordCount. Layout 6: the stages' float mode (MODE),
// which selects FP16 input denormal flushing (ShaderFlushF16Inputs); older stages read the
// default of ShaderVertexInputInfo/ShaderPixelInputInfo. Layout 6 also stores the mesh stage's
// primitive ID input and output; the windows of older pipelines with an object ID are moved to
// where the object ID is now (the last push-constant dword).
constexpr uint32_t LayoutVersion = 6;
// The layout of the previous manifest file, which a manifest without its own file imports.
constexpr uint32_t PreviousLayoutVersion = 5;
// The layout of the file before that, imported when the previous file does not exist either.
constexpr uint32_t OlderLayoutVersion = 4;
void               PutStage(ManifestFormat::Writer& w, const GraphicsStageRecord& record,
                            uint32_t layout = LayoutVersion);
// The record's code stays null; its code ids are read.
bool GetStage(ManifestFormat::Reader& r, GraphicsStageRecord& record,
              uint32_t layout = LayoutVersion);
void PutPipeline(ManifestFormat::Writer& w, const GraphicsPipelineRecord& record,
                 uint32_t layout = LayoutVersion);
bool GetPipeline(ManifestFormat::Reader& r, GraphicsPipelineRecord& record,
                 uint32_t layout = LayoutVersion);
} // namespace PipelineRecordFormat

// The graphics pipelines a title has needed and their stage programs, persisted next to its
// driver pipeline cache (_PipelineCache/<title>.v10.pipelines), so that the pipelines can be
// built ahead of their first use (--precompile-pipelines, --precompile-only). Append-only like
// ProgramManifest: checksummed entries, guest code once per shader, a torn or corrupt tail or
// another format version rewrites the file with the readable entries. A pipeline is kept only
// when its stages are. Records keep the order they were first added in.
//
// Thread-safe.
class PipelineManifest {
public:
	static constexpr uint32_t FormatVersion = 1;

	// An empty path keeps the manifest in memory only. Without a file at `path`, the records of
	// `previous` (record layout 5, <title>.v9.pipelines), or without that file the records of
	// `older` (record layout 4, <title>.v8.pipelines), are read and written to `path`; the old
	// file stays as it is for builds that read it. Layout 5 stages keep their windows and get the
	// default float mode; every one of them is imported. Layout 4 stages hold the push-data
	// cursor the stages of a draw advanced in turn, starting after the draw's own dwords with the
	// pixel stage; a pipeline gives each of its stages that cursor's window
	// (ConvertLegacyPipeline). A pixel stage converts on its own; a vertex-side stage no imported
	// pipeline names cannot be converted (the pixel stage's size is unknown) and is dropped.
	explicit PipelineManifest(std::filesystem::path path = {}, std::filesystem::path previous = {},
	                          std::filesystem::path older = {});
	~PipelineManifest();
	KYTY_CLASS_NO_COPY(PipelineManifest);

	static std::filesystem::path PathFor(const std::filesystem::path& directory,
	                                     const std::string&           title_id);
	static std::filesystem::path PreviousPathFor(const std::filesystem::path& directory,
	                                             const std::string&           title_id);
	static std::filesystem::path OlderPathFor(const std::filesystem::path& directory,
	                                          const std::string&           title_id);

	struct LoadStats {
		size_t stages        = 0;
		size_t pipelines     = 0;
		size_t code_entries  = 0;
		size_t dropped_bytes = 0;
		bool   rewritten     = false;
		// The records came from the previous (or older) file, of this record layout.
		bool     imported        = false;
		uint32_t imported_layout = 0;
		// Imported vertex-side stages no imported pipeline names, which could not be converted.
		size_t unconverted_stages = 0;
	};
	[[nodiscard]] LoadStats Loaded() const { return m_loaded; }

	// Adds a stage (with its code) unless its key is known. Returns whether it was new.
	bool AddStage(const GraphicsStageRecord& record);
	// Adds a pipeline whose stages were added. Returns whether it was new.
	bool AddPipeline(const GraphicsPipelineRecord& record);
	[[nodiscard]] std::shared_ptr<const GraphicsStageRecord> FindStage(uint64_t key) const;
	[[nodiscard]] bool                                       HasPipeline(uint64_t key) const;
	[[nodiscard]] std::vector<std::shared_ptr<const GraphicsStageRecord>>    Stages() const;
	[[nodiscard]] std::vector<std::shared_ptr<const GraphicsPipelineRecord>> Pipelines() const;
	// Code of a stored stage, by content.
	[[nodiscard]] ShaderCode                   FindCode(const ShaderCodeId& id) const;
	[[nodiscard]] const std::filesystem::path& Path() const { return m_path; }

private:
	bool       Parse(std::span<const uint8_t> payload, uint32_t layout);
	// Adds a stage read from the current layout or converted from another one.
	void AddLoadedStage(std::shared_ptr<GraphicsStageRecord> record);
	// Gives the stages of a pipeline of another layout their windows and the pipeline their
	// current keys; false when the stages are missing or inconsistent.
	bool ConvertLegacyPipeline(GraphicsPipelineRecord& record, uint32_t layout);
	// The window of a stage of a draw with an object ID as layout 6 places it (the object ID in
	// the last push-constant dword); a mesh stage then outputs the primitive ID.
	static void MoveObjectIdWindow(GraphicsStageRecord& stage, uint32_t begin_shift);
	// Reads the records of a file of another record layout and converts them.
	void       Import(const std::filesystem::path& path, uint32_t layout);
	ShaderCode StoreCode(const ShaderCode& code, std::vector<std::vector<uint8_t>>* out);
	bool       Rewrite();

	std::filesystem::path                                                    m_path;
	mutable std::mutex                                                       m_mutex;
	ManifestFormat::EntryAppender                                            m_file;
	LoadStats                                                                m_loaded;
	std::unordered_map<ShaderCodeId, ShaderCode, ShaderCodeIdHash>           m_code;
	std::unordered_map<uint64_t, std::shared_ptr<const GraphicsStageRecord>> m_stages;
	std::vector<std::shared_ptr<const GraphicsStageRecord>>                  m_stage_order;
	std::unordered_set<uint64_t>                                             m_pipeline_keys;
	std::vector<std::shared_ptr<const GraphicsPipelineRecord>>               m_pipelines;
	// While reading another record layout: its stages by the key of that layout, and the keys
	// of those a pipeline converted.
	std::unordered_map<uint64_t, std::shared_ptr<const GraphicsStageRecord>> m_legacy_stages;
	std::unordered_set<uint64_t>                                             m_legacy_converted;
};

// The code of every shader the guest created (sceAgcCreateShader), of every stage, by content
// (_PipelineCache/<title>.v5.created). The shareable pipeline list names shaders by content
// only; their code comes from here, so a list resolves against what this player's game created.
// Append-only, checksummed, code once per content.
//
// Thread-safe.
class ShaderCodeStore {
public:
	static constexpr uint32_t FormatVersion = 1;

	explicit ShaderCodeStore(std::filesystem::path path = {});
	~ShaderCodeStore();
	KYTY_CLASS_NO_COPY(ShaderCodeStore);

	static std::filesystem::path PathFor(const std::filesystem::path& directory,
	                                     const std::string&           title_id);

	// Adds the code of a created shader of the given ShaderBinaryType unless its content is
	// known. Returns whether it was new.
	bool Add(uint8_t binary_type, std::span<const uint32_t> code);
	// Adds every shader of another store. Returns how many were new.
	size_t AddAll(const ShaderCodeStore& other);
	// Whether what is added also reaches a file.
	[[nodiscard]] bool Persistent() const { return m_file.IsOpen(); }
	// Finds code by the id of its whole binary or, for a binary whose footer sizes a shorter
	// program, by the id of the program words that pipeline records name.
	[[nodiscard]] ShaderCode Find(const ShaderCodeId& id) const;
	[[nodiscard]] size_t     Size() const;
	// Entries per ShaderBinaryType (0..15).
	[[nodiscard]] std::array<size_t, 16> CountByType() const;
	[[nodiscard]] size_t                 LoadedDroppedBytes() const { return m_dropped; }

private:
	struct Shader {
		uint8_t    type = 0;
		ShaderCode code;
	};

	void AddProgram(const ShaderCode& code);

	std::filesystem::path                                          m_path;
	mutable std::mutex                                             m_mutex;
	ManifestFormat::EntryAppender                                  m_file;
	std::unordered_map<ShaderCodeId, Shader, ShaderCodeIdHash>     m_code;
	std::unordered_map<ShaderCodeId, ShaderCode, ShaderCodeIdHash> m_program;
	std::array<size_t, 16>                                         m_by_type {};
	size_t                                                         m_dropped = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINEMANIFEST_H_
