#include "graphics/host_gpu/renderer/pipeline/createdShaderBuilds.h"
#include "graphics/host_gpu/renderer/pipeline/manifestFormat.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineListTool.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/programManifest.h"
#include "graphics/shader/shaderProgramSize.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace {

using Libs::Graphics::ComputeProgramRecord;
using Libs::Graphics::GraphicsPipelineRecord;
using Libs::Graphics::GraphicsStageRecord;
using Libs::Graphics::PipelineList;
using Libs::Graphics::PipelineListContents;
using Libs::Graphics::PipelineListResolver;
using Libs::Graphics::PipelineManifest;
using Libs::Graphics::ShaderIndirectOffsets;
using Libs::Graphics::PrecompileAttempts;
using Libs::Graphics::ProgramManifest;
using Libs::Graphics::ShaderCode;
using Libs::Graphics::ShaderCodeId;
using Libs::Graphics::ShaderCodeStore;
using Libs::Graphics::ShaderType;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "PipelineListTests: failed: %s\n", text);
    std::abort();
  }
}

std::filesystem::path TempPath(const char *name) {
  auto dir = std::filesystem::temp_directory_path() / "kyty_pipeline_list_tests";
  std::filesystem::create_directories(dir);
  auto path = dir / name;
  std::filesystem::remove(path);
  return path;
}

ShaderCode Code(uint32_t seed, uint32_t words) {
  auto code = std::make_shared<std::vector<uint32_t>>(words);
  for (uint32_t i = 0; i < words; i++) {
    (*code)[i] = seed * 0x9e3779b9u + i;
  }
  return code;
}

GraphicsStageRecord VertexStage(uint32_t seed, ShaderCode code) {
  GraphicsStageRecord record{};
  record.stage = ShaderType::Vertex;
  record.shader_hash = 0x5000u + seed;
  record.user_data_count = 16;
  record.push_data.begin = 4;
  auto &vertex = record.vertex;
  vertex.logical_stage = ShaderType::Vertex;
  vertex.resources_num = 2;
  vertex.buffers_num = 1;
  vertex.resources[0].fields[3] = 0x12345u;
  vertex.resources[1].fields[3] = 0x54321u;
  vertex.resources_dst[0].registers_num = 3;
  vertex.resources_dst[1].registers_num = 4;
  vertex.resources_dst[1].attr_id = 1;
  vertex.buffers[0].stride = 32;
  vertex.pa_cl_vs_out_cntl = seed;
  record.vertex = GraphicsStageRecord::StaticInput(vertex);
  record.specialization.buffers.resize(2);
  record.specialization.buffers[1].packed_stride = 16;
  record.spirv_hash = 0xabcdu + seed;
  record.SetCode(std::move(code), nullptr);
  return record;
}

GraphicsStageRecord PixelStage(uint32_t seed, ShaderCode code) {
  GraphicsStageRecord record{};
  record.stage = ShaderType::Pixel;
  record.shader_hash = 0x6000u + seed;
  record.user_data_count = 8;
  record.pixel.input_num = 3;
  record.pixel.interpolator_settings[2] = seed;
  record.pixel.target_output_mode[0] = 4;
  record.pixel.ps_pos_z = true;
  record.specialization.images.resize(1);
  record.specialization.images[0].mip_count = 7;
  record.SetCode(std::move(code), nullptr);
  return record;
}

GraphicsPipelineRecord Pipeline(const GraphicsStageRecord &vs,
                                const GraphicsStageRecord *ps,
                                uint32_t seed) {
  GraphicsPipelineRecord record;
  record.vertex_stage_count = 1;
  record.vertex_stages[0] = vs.Key();
  record.pixel_stage = ps != nullptr ? ps->Key() : 0;
  record.rendering.color_count = 1;
  record.rendering.color_formats[0] = vk::Format::eR8G8B8A8Unorm;
  record.rendering.depth_format = vk::Format::eD32Sfloat;
  record.vertex_input.binding_count = 1;
  record.vertex_input.attribute_count = 2;
  record.vertex_input.bindings[0].stride = 32;
  record.vertex_input.attributes[1].offset = 12;
  record.static_params.topology = vk::PrimitiveTopology::eTriangleList;
  record.static_params.samples = 1;
  record.static_params.color_mask[0] = 0xf;
  record.static_params.blend_enable[0] = (seed & 1u) != 0;
  record.static_params.color_srcblend[0] = static_cast<uint8_t>(seed);
  return record;
}

void Append(const std::filesystem::path &path, const std::string &bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::app);
  file << bytes;
}

void TestStageKeys() {
  auto code = Code(1, 64);
  auto a = VertexStage(1, code);
  // Runtime fields are not part of a stage: the vertex buffer address and
  // record count change from draw to draw.
  auto with_address = a.vertex;
  with_address.resources[0].fields[0] = 0x12340000u;
  with_address.resources[0].fields[1] |= 0x9u;
  with_address.resources[0].fields[2] = 77;
  with_address.buffers[0].addr = 0x900000000ull;
  auto b = a;
  b.vertex = GraphicsStageRecord::StaticInput(with_address);
  Check(a.Key() == b.Key(), "runtime vertex fields do not change the key");
  auto c = a;
  c.vertex.resources_dst[1].registers_num = 2;
  Check(a.Key() != c.Key(), "a static input field changes the key");
  auto d = a;
  d.specialization.buffers[1].packed_stride = 8;
  Check(a.Key() != d.Key(), "the specialization changes the key");
  auto e = a;
  e.spirv_hash = 1;
  Check(a.Key() == e.Key(), "the SPIR-V hash is not part of the key");
  auto f = a;
  f.SetCode(Code(2, 64), nullptr);
  Check(a.Key() != f.Key(), "the code changes the key");
}

void TestManifestRoundTrip() {
  const auto path = TempPath("round.v5.pipelines");
  const auto vs_code = Code(1, 100);
  const auto vs = VertexStage(1, vs_code);
  const auto vs2 = VertexStage(2, vs_code);
  const auto ps = PixelStage(3, Code(3, 50));
  {
    PipelineManifest manifest(path);
    Check(manifest.Loaded().stages == 0, "a new manifest is empty");
    Check(manifest.AddStage(vs) && manifest.AddStage(vs2) &&
              manifest.AddStage(ps),
          "stages are added");
    Check(!manifest.AddStage(vs), "a known stage is not added again");
    Check(manifest.AddPipeline(Pipeline(vs, &ps, 1)) &&
              manifest.AddPipeline(Pipeline(vs2, nullptr, 2)),
          "pipelines are added");
    Check(!manifest.AddPipeline(Pipeline(vs, &ps, 1)),
          "a known pipeline is not added again");
    auto unknown = Pipeline(vs, &ps, 3);
    unknown.pixel_stage = 0x1234u;
    Check(!manifest.AddPipeline(unknown),
          "a pipeline of unknown stages is refused");
  }
  PipelineManifest manifest(path);
  const auto loaded = manifest.Loaded();
  Check(loaded.stages == 3 && loaded.pipelines == 2 && !loaded.rewritten,
        "the manifest reads back");
  Check(loaded.code_entries == 2, "code is stored once per content");
  const auto stages = manifest.Stages();
  Check(stages[0]->Key() == vs.Key() && stages[1]->Key() == vs2.Key() &&
            stages[2]->Key() == ps.Key(),
        "stages keep their order and keys");
  Check(stages[0]->code == stages[1]->code, "stages share their code");
  Check(*stages[2]->code == *ps.code && stages[2]->spirv_hash == ps.spirv_hash,
        "the stage code and SPIR-V hash read back");
  const auto pipelines = manifest.Pipelines();
  Check(pipelines[0]->Key() == Pipeline(vs, &ps, 1).Key() &&
            pipelines[1]->Key() == Pipeline(vs2, nullptr, 2).Key(),
        "pipelines keep their order and keys");
  Check(manifest.FindStage(ps.Key()) != nullptr &&
            manifest.HasPipeline(pipelines[1]->Key()),
        "lookups find the records");
  Check(manifest.FindCode(ShaderCodeId::Of(*vs_code)) != nullptr,
        "code is found by content");
}

void TestManifestDamage() {
  const auto path = TempPath("damage.v5.pipelines");
  const auto vs = VertexStage(1, Code(1, 100));
  const auto ps = PixelStage(2, Code(2, 40));
  {
    PipelineManifest manifest(path);
    manifest.AddStage(vs);
    manifest.AddStage(ps);
    manifest.AddPipeline(Pipeline(vs, &ps, 1));
  }
  const auto intact = std::filesystem::file_size(path);
  // A torn entry after the intact ones.
  Append(path, std::string("\x40\x00\x00\x00garbage", 11));
  {
    PipelineManifest manifest(path);
    Check(manifest.Loaded().pipelines == 1 && manifest.Loaded().rewritten &&
              manifest.Loaded().dropped_bytes == 11,
          "a torn tail is dropped");
  }
  Check(std::filesystem::file_size(path) == intact,
        "the rewrite keeps the intact entries");
  // A flipped byte in the last entry (the pipeline) drops it.
  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(static_cast<std::streamoff>(intact - 5));
    file.put('\x7f');
  }
  {
    PipelineManifest manifest(path);
    Check(manifest.Loaded().stages == 2 && manifest.Loaded().pipelines == 0,
          "a corrupt entry is dropped");
  }
  // Garbage of another format.
  std::filesystem::remove(path);
  Append(path, "not a manifest at all");
  {
    PipelineManifest manifest(path);
    Check(manifest.Loaded().stages == 0 && manifest.Loaded().rewritten,
          "a foreign file is replaced");
    manifest.AddStage(vs);
  }
  PipelineManifest manifest(path);
  Check(manifest.Loaded().stages == 1, "the replaced file is appended to");
}

// Without a layout-5 file, a layout-4 file (<title>.v8.pipelines) is imported
// once into the current file: its stages keep their fields, each pipeline gives
// its stages the push-data windows of their cursors, the pipelines name the
// stages by their new keys, and the old file stays. Layout 4 records the cursor
// the stages of a draw advanced in turn, from the draw's own dwords, pixel
// stage first; the window gives the pixel stage the end of the push constants
// instead.
void TestManifestImport() {
  namespace RecordFormat = Libs::Graphics::PipelineRecordFormat;
  using Libs::Graphics::ManifestFormat::Writer;
  using Window = Libs::Graphics::ShaderRecompiler::IR::PushData::Window;
  constexpr uint32_t dwords =
      Libs::Graphics::ShaderRecompiler::IR::PushData::DwordCount;
  const auto previous = TempPath("import.v8.pipelines");
  const auto missing = TempPath("import.v9.pipelines");
  const auto path = TempPath("import.v10.pipelines");
  // A draw with the object ID (1 dword) and a pixel stage taking 6 dwords:
  // the pixel stage's cursor is 1, the vertex stage's 7.
  auto vs = VertexStage(4, Code(4, 80));
  vs.vertex.has_dynamic_vertex_fetch = true;
  vs.vertex.indirect_draw = true;
  vs.vertex.indirect_offsets = {3, ShaderIndirectOffsets::None};
  vs.vertex.mesh.output_primitive_size = 2;
  vs.push_data = {.begin = 7};
  auto ps = PixelStage(5, Code(5, 30));
  ps.push_data = {.begin = 1};
  // A pixel stage and a vertex stage no pipeline names.
  auto lone_ps = PixelStage(8, Code(8, 24));
  lone_ps.push_data = {.begin = 5};
  auto lone_vs = VertexStage(9, Code(9, 24));
  // A pipeline without a pixel stage: its vertex stage keeps its cursor.
  auto bare_vs = VertexStage(10, Code(10, 24));
  bare_vs.push_data = {.begin = 0};
  const auto code_entry = [](const ShaderCode &code) {
    std::vector<uint8_t> out;
    Writer w(out);
    w.Put(uint8_t{1});
    const auto id = ShaderCodeId::Of(*code);
    w.Put(id.hash);
    w.Put(id.words);
    w.PutWords(*code);
    return out;
  };
  std::vector<std::vector<uint8_t>> payloads;
  std::vector<uint64_t> old_keys;
  for (const GraphicsStageRecord *stage :
       {&vs, &ps, &lone_ps, &lone_vs, &bare_vs}) {
    payloads.push_back(code_entry(stage->code));
    std::vector<uint8_t> body;
    Writer w(body);
    w.Put(uint8_t{2});
    RecordFormat::PutStage(w, *stage, RecordFormat::OlderLayoutVersion);
    old_keys.push_back(XXH3_64bits(body.data(), body.size()));
    w.Put(stage->spirv_hash);
    payloads.push_back(std::move(body));
  }
  auto pipeline = Pipeline(vs, &ps, 1);
  pipeline.vertex_stages[0] = old_keys[0];
  pipeline.pixel_stage = old_keys[1];
  auto bare = Pipeline(bare_vs, nullptr, 2);
  bare.vertex_stages[0] = old_keys[4];
  for (const auto *record : {&pipeline, &bare}) {
    std::vector<uint8_t> body;
    Writer w(body);
    w.Put(uint8_t{3});
    RecordFormat::PutPipeline(w, *record, RecordFormat::OlderLayoutVersion);
    payloads.push_back(std::move(body));
  }
  Check(old_keys[0] != vs.Key(), "the layouts encode a stage differently");
  Check(Libs::Graphics::ManifestFormat::WriteEntryFile(
            previous, {'K', 'y', 'G', 'f', 'x', 'P', 'l', 'n'},
            PipelineManifest::FormatVersion, payloads),
        "the layout-4 file is written");
  const auto previous_size = std::filesystem::file_size(previous);
  auto new_vs = vs;
  new_vs.push_data = Window{.begin = 1, .end = dwords - 6};
  auto new_ps = ps;
  new_ps.push_data = Window{.begin = 1, .end = dwords};
  auto new_lone_ps = lone_ps;
  new_lone_ps.push_data = Window{.begin = 5, .end = dwords};
  auto new_bare_vs = bare_vs;
  new_bare_vs.push_data = Window{.begin = 0, .end = dwords};
  const auto ps2 = [] {
    auto stage = PixelStage(6, Code(6, 20));
    stage.pixel.target_uint_mask = 2;
    stage.pixel.target_sint_mask = 4;
    return stage;
  }();
  {
    PipelineManifest manifest(path, missing, previous);
    const auto loaded = manifest.Loaded();
    Check(loaded.imported && loaded.imported_layout == 4 &&
              loaded.stages == 4 && loaded.pipelines == 2 &&
              loaded.unconverted_stages == 1,
          "the layout-4 records are imported, but for the lone vertex stage");
    const auto imported = manifest.FindStage(new_vs.Key());
    Check(
        imported != nullptr && imported->vertex.indirect_draw &&
            imported->vertex.indirect_offsets == vs.vertex.indirect_offsets &&
            imported->vertex.has_dynamic_vertex_fetch &&
            imported->vertex.mesh.output_primitive_size == 2u &&
            imported->push_data == new_vs.push_data,
        "a layout-4 vertex stage keeps its fields and starts after the draw's "
        "dwords");
    const auto pixel = manifest.FindStage(new_ps.Key());
    Check(pixel != nullptr && pixel->push_data == new_ps.push_data,
          "a layout-4 pixel stage takes the end of the push constants");
    Check(manifest.FindStage(new_lone_ps.Key()) != nullptr,
          "a pixel stage no pipeline names converts on its own");
    const auto pipelines = manifest.Pipelines();
    Check(pipelines[0]->vertex_stages[0] == new_vs.Key() &&
              pipelines[0]->pixel_stage == new_ps.Key() &&
              pipelines[0]->Key() == Pipeline(new_vs, &new_ps, 1).Key() &&
              pipelines[1]->vertex_stages[0] == new_bare_vs.Key(),
          "an imported pipeline names its stages by their current keys");
    Check(manifest.AddStage(ps2), "the imported manifest is appended to");
  }
  Check(std::filesystem::file_size(previous) == previous_size,
        "the layout-4 file is left as it is");
  PipelineManifest manifest(path, missing, previous);
  const auto loaded = manifest.Loaded();
  Check(!loaded.imported && !loaded.rewritten && loaded.stages == 5 &&
            loaded.pipelines == 2,
        "the current file is read without importing again");
  const auto vertex = manifest.FindStage(new_vs.Key());
  Check(vertex != nullptr && vertex->push_data == new_vs.push_data,
        "a stage's window reads back");
  const auto masks = manifest.FindStage(ps2.Key());
  Check(masks != nullptr && masks->pixel.target_uint_mask == 2 &&
            masks->pixel.target_sint_mask == 4,
        "the integer target masks read back");
}

// A layout-5 file (<title>.v9.pipelines) is imported once into the current
// file in place of the layout-4 one: its stages keep their windows and fields
// and get the default float mode, every stage is kept (also one no pipeline
// names), and the pipelines name the stages by their new keys.
void TestManifestImportLayout5() {
  namespace RecordFormat = Libs::Graphics::PipelineRecordFormat;
  using Libs::Graphics::ManifestFormat::Writer;
  using Window = Libs::Graphics::ShaderRecompiler::IR::PushData::Window;
  const auto previous = TempPath("import5.v9.pipelines");
  const auto older = TempPath("import5.v8.pipelines");
  const auto path = TempPath("import5.v10.pipelines");
  auto vs = VertexStage(21, Code(21, 40));
  vs.push_data = Window{.begin = 2, .end = 26};
  auto ps = PixelStage(22, Code(22, 30));
  ps.push_data = Window{.begin = 2, .end = 32};
  auto lone_vs = VertexStage(23, Code(23, 24));
  lone_vs.push_data = Window{.begin = 0, .end = 32};
  std::vector<std::vector<uint8_t>> payloads;
  std::vector<uint64_t> old_keys;
  for (const GraphicsStageRecord *stage : {&vs, &ps, &lone_vs}) {
    std::vector<uint8_t> code;
    Writer c(code);
    c.Put(uint8_t{1});
    const auto id = ShaderCodeId::Of(*stage->code);
    c.Put(id.hash);
    c.Put(id.words);
    c.PutWords(*stage->code);
    payloads.push_back(std::move(code));
    std::vector<uint8_t> body;
    Writer w(body);
    w.Put(uint8_t{2});
    RecordFormat::PutStage(w, *stage, RecordFormat::PreviousLayoutVersion);
    old_keys.push_back(XXH3_64bits(body.data(), body.size()));
    w.Put(stage->spirv_hash);
    payloads.push_back(std::move(body));
  }
  auto pipeline = Pipeline(vs, &ps, 3);
  pipeline.vertex_stages[0] = old_keys[0];
  pipeline.pixel_stage = old_keys[1];
  {
    std::vector<uint8_t> body;
    Writer w(body);
    w.Put(uint8_t{3});
    RecordFormat::PutPipeline(w, pipeline, RecordFormat::PreviousLayoutVersion);
    payloads.push_back(std::move(body));
  }
  Check(old_keys[0] != vs.Key(), "layouts 5 and 6 encode a stage differently");
  Check(Libs::Graphics::ManifestFormat::WriteEntryFile(
            previous, {'K', 'y', 'G', 'f', 'x', 'P', 'l', 'n'},
            PipelineManifest::FormatVersion, payloads),
        "the layout-5 file is written");
  // An older file next to it is not read.
  Check(Libs::Graphics::ManifestFormat::WriteEntryFile(
            older, {'K', 'y', 'G', 'f', 'x', 'P', 'l', 'n'},
            PipelineManifest::FormatVersion, {}),
        "the layout-4 file is written");
  const auto previous_size = std::filesystem::file_size(previous);
  {
    PipelineManifest manifest(path, previous, older);
    const auto loaded = manifest.Loaded();
    Check(loaded.imported && loaded.imported_layout == 5 &&
              loaded.stages == 3 && loaded.pipelines == 1 &&
              loaded.unconverted_stages == 0,
          "every layout-5 record is imported");
    const auto vertex = manifest.FindStage(vs.Key());
    Check(vertex != nullptr && vertex->push_data == vs.push_data &&
              vertex->vertex.float_mode ==
                  Libs::Graphics::ShaderVertexInputInfo{}.float_mode,
          "a layout-5 stage keeps its window and gets the default float mode");
    Check(manifest.FindStage(lone_vs.Key()) != nullptr,
          "a layout-5 vertex stage no pipeline names is kept");
    const auto pipelines = manifest.Pipelines();
    Check(pipelines.size() == 1 && pipelines[0]->vertex_stages[0] == vs.Key() &&
              pipelines[0]->pixel_stage == ps.Key(),
          "an imported pipeline names its stages by their current keys");
  }
  Check(std::filesystem::file_size(previous) == previous_size,
        "the layout-5 file is left as it is");
  PipelineManifest manifest(path, previous, older);
  Check(!manifest.Loaded().imported && manifest.Loaded().stages == 3,
        "the current file is read without importing again");
}

// Before layout 6 a draw's object ID was the first push-constant dword; it is
// the last one now. An imported pipeline with an object ID moves its stages'
// windows there (one dword earlier at both ends without mesh parameters or
// clip planes), and so does a pixel stage no pipeline names.
void TestManifestImportObjectId() {
  namespace RecordFormat = Libs::Graphics::PipelineRecordFormat;
  using Libs::Graphics::ManifestFormat::Writer;
  using Window = Libs::Graphics::ShaderRecompiler::IR::PushData::Window;
  const auto previous = TempPath("importid.v9.pipelines");
  const auto path = TempPath("importid.v10.pipelines");
  auto vs = VertexStage(31, Code(31, 40));
  vs.push_data = Window{.begin = 1, .end = 32};
  auto ps = PixelStage(32, Code(32, 30));
  ps.pixel.object_primitive_id = true;
  ps.push_data = Window{.begin = 1, .end = 32};
  auto lone_ps = PixelStage(33, Code(33, 24));
  lone_ps.pixel.object_primitive_id = true;
  lone_ps.push_data = Window{.begin = 1, .end = 32};
  auto plain_vs = VertexStage(34, Code(34, 20));
  plain_vs.push_data = Window{.begin = 0, .end = 32};
  auto plain_ps = PixelStage(35, Code(35, 20));
  plain_ps.push_data = Window{.begin = 0, .end = 32};
  std::vector<std::vector<uint8_t>> payloads;
  std::vector<uint64_t> old_keys;
  for (const GraphicsStageRecord *stage :
       {&vs, &ps, &lone_ps, &plain_vs, &plain_ps}) {
    std::vector<uint8_t> code;
    Writer c(code);
    c.Put(uint8_t{1});
    const auto id = ShaderCodeId::Of(*stage->code);
    c.Put(id.hash);
    c.Put(id.words);
    c.PutWords(*stage->code);
    payloads.push_back(std::move(code));
    std::vector<uint8_t> body;
    Writer w(body);
    w.Put(uint8_t{2});
    RecordFormat::PutStage(w, *stage, RecordFormat::PreviousLayoutVersion);
    old_keys.push_back(XXH3_64bits(body.data(), body.size()));
    w.Put(stage->spirv_hash);
    payloads.push_back(std::move(body));
  }
  for (const auto [v, p] : {std::pair{0, 1}, std::pair{3, 4}}) {
    auto pipeline = Pipeline(vs, &ps, 7 + v);
    pipeline.vertex_stages[0] = old_keys[v];
    pipeline.pixel_stage = old_keys[p];
    std::vector<uint8_t> body;
    Writer w(body);
    w.Put(uint8_t{3});
    RecordFormat::PutPipeline(w, pipeline, RecordFormat::PreviousLayoutVersion);
    payloads.push_back(std::move(body));
  }
  Check(Libs::Graphics::ManifestFormat::WriteEntryFile(
            previous, {'K', 'y', 'G', 'f', 'x', 'P', 'l', 'n'},
            PipelineManifest::FormatVersion, payloads),
        "the layout-5 file with an object ID is written");
  PipelineManifest manifest(path, previous, {});
  Check(manifest.Loaded().imported && manifest.Loaded().stages == 5 &&
            manifest.Loaded().pipelines == 2,
        "every record with an object ID is imported");
  const auto moved = Window{.begin = 0, .end = 31};
  for (auto *stage : {&vs, &ps, &lone_ps}) {
    stage->push_data = moved;
  }
  Check(manifest.FindStage(vs.Key()) != nullptr &&
            manifest.FindStage(ps.Key()) != nullptr,
        "the stages of a pipeline with an object ID get the current window");
  Check(manifest.FindStage(lone_ps.Key()) != nullptr,
        "a pixel stage with an object ID no pipeline names gets the window");
  Check(manifest.FindStage(plain_vs.Key()) != nullptr &&
            manifest.FindStage(plain_ps.Key()) != nullptr,
        "stages without an object ID keep their window");
}

void TestFieldValidation() {
  using Libs::Graphics::ManifestFormat::Reader;
  using Libs::Graphics::ManifestFormat::Writer;
  namespace Format = Libs::Graphics::PipelineRecordFormat;
  const auto vs = VertexStage(1, Code(1, 10));
  const auto good = Pipeline(vs, nullptr, 1);
  const auto decode = [](const GraphicsPipelineRecord &record) {
    std::vector<uint8_t> bytes;
    Writer w(bytes);
    Format::PutPipeline(w, record);
    Reader r(bytes);
    GraphicsPipelineRecord out;
    return Format::GetPipeline(r, out) && r.AtEnd() && out.Key() == record.Key();
  };
  Check(decode(good), "a valid pipeline decodes to itself");
  auto bad = good;
  bad.static_params.topology = static_cast<vk::PrimitiveTopology>(99);
  Check(!decode(bad), "an invalid topology is rejected");
  bad = good;
  bad.static_params.samples = 3;
  Check(!decode(bad), "an invalid sample count is rejected");
  bad = good;
  bad.rendering.color_count = 9;
  Check(!decode(bad), "too many color targets are rejected");
  bad = good;
  bad.vertex_input.attributes[1].binding = 1;
  Check(!decode(bad), "an attribute of a missing binding is rejected");
  bad = good;
  bad.rendering.depth_format = static_cast<vk::Format>(0x7fffffff);
  Check(!decode(bad), "an unknown format is rejected");

  const auto decode_stage = [](const GraphicsStageRecord &record) {
    std::vector<uint8_t> bytes;
    Writer w(bytes);
    Format::PutStage(w, record);
    Reader r(bytes);
    GraphicsStageRecord out;
    return Format::GetStage(r, out) && r.AtEnd() && out.Key() == record.Key();
  };
  Check(decode_stage(vs), "a valid stage decodes to itself");
  auto denormals = vs;
  denormals.vertex.float_mode = 0x80;
  Check(decode_stage(denormals) && denormals.Key() != vs.Key(),
        "a stage's float mode is stored and keys it");
  auto mesh_ids = vs;
  mesh_ids.vertex.mesh.input_primitive_id = true;
  auto mesh_out = vs;
  mesh_out.vertex.mesh.output_primitive_id = true;
  Check(decode_stage(mesh_ids) && decode_stage(mesh_out) &&
            mesh_ids.Key() != vs.Key() && mesh_out.Key() != vs.Key() &&
            mesh_ids.Key() != mesh_out.Key(),
        "a mesh stage's primitive ID input and output are stored and key it");
  auto bad_stage = vs;
  bad_stage.vertex.wave_size = 48;
  Check(!decode_stage(bad_stage), "an invalid wave size is rejected");
  bad_stage = vs;
  bad_stage.vertex.resources_dst[0].registers_num = 5;
  Check(!decode_stage(bad_stage), "an invalid register count is rejected");
  bad_stage = vs;
  bad_stage.stage = ShaderType::Compute;
  Check(!decode_stage(bad_stage), "a compute stage is rejected");
  auto bad_pixel = PixelStage(2, Code(2, 10));
  bad_pixel.pixel.parameter_mode =
      static_cast<Libs::Graphics::ShaderPixelParameterMode>(7);
  Check(!decode_stage(bad_pixel), "an invalid parameter mode is rejected");
}

void TestCodeStore() {
  const auto path = TempPath("store.v5.created");
  const auto a = Code(1, 30);
  const auto b = Code(2, 31);
  {
    ShaderCodeStore store(path);
    Check(store.Add(1, *a) && store.Add(0, *b), "codes are added");
    Check(!store.Add(1, *a), "known code is not added again");
  }
  Append(path, "torn");
  ShaderCodeStore store(path);
  Check(store.Size() == 2 && store.LoadedDroppedBytes() == 4,
        "the store reads back without its torn tail");
  Check(store.CountByType()[1] == 1 && store.CountByType()[0] == 1,
        "codes are counted by type");
  const auto found = store.Find(ShaderCodeId::Of(*a));
  Check(found != nullptr && *found == *a, "code is found by content");
  Check(store.Find({.hash = 1, .words = 30}) == nullptr,
        "unknown content is not found");
}

ComputeProgramRecord Compute(uint32_t seed, ShaderCode code) {
  ComputeProgramRecord record;
  record.shader_hash = ShaderCodeId::Of(*code).hash;
  record.code = std::move(code);
  record.user_data_count = 4;
  record.input.threads_num[0] = 64;
  record.input.threads_num[1] = 1;
  record.input.threads_num[2] = 1;
  record.push_data.begin = seed;
  return record;
}

struct ListFixture {
  ShaderCode cs_code = Code(10, 80);
  ShaderCode created_code = Code(11, 90);
  ShaderCode vs_code = Code(12, 70);
  ShaderCode ps_code = Code(13, 60);
  ShaderCode ps2_code = Code(14, 60);
  GraphicsStageRecord vs = VertexStage(1, vs_code);
  GraphicsStageRecord ps = PixelStage(2, ps_code);
  GraphicsStageRecord ps2 = PixelStage(3, ps2_code);

  PipelineListContents Contents() {
    ProgramManifest programs;
    programs.Add(Compute(1, cs_code));
    ProgramManifest created;
    created.Add(Compute(0, cs_code));
    created.Add(Compute(0, created_code));
    PipelineManifest pipelines;
    pipelines.AddStage(vs);
    pipelines.AddStage(ps);
    pipelines.AddStage(ps2);
    pipelines.AddPipeline(Pipeline(vs, &ps, 1));
    pipelines.AddPipeline(Pipeline(vs, &ps2, 2));
    pipelines.AddPipeline(Pipeline(vs, nullptr, 3));
    return PipelineList::FromManifests("PPSA00001", &programs, &created,
                                       &pipelines);
  }
};

void TestListRoundTrip() {
  ListFixture fixture;
  const auto contents = fixture.Contents();
  Check(contents.compute.size() == 2 && contents.compute[1].code_only,
        "recorded programs and created shaders without one are listed");
  Check(contents.stages.size() == 3 && contents.pipelines.size() == 3,
        "stages and pipelines are listed");
  const auto path = TempPath("round.plist");
  Check(PipelineList::Write(path, contents), "the list is written");
  // No code: no 16-byte window of any shader appears in the file.
  {
    std::ifstream file(path, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(file)), {});
    for (const auto &code : {fixture.cs_code, fixture.created_code,
                             fixture.vs_code, fixture.ps_code}) {
      const std::string window(reinterpret_cast<const char *>(code->data()) + 8,
                               16);
      Check(bytes.find(window) == std::string::npos,
            "the list holds no shader code");
    }
  }
  PipelineList::ReadStats stats;
  const auto read = PipelineList::Read(path, "PPSA00001", &stats);
  Check(stats.valid && stats.title_matches && stats.dropped_bytes == 0 &&
            stats.rejected == 0,
        "the list reads back cleanly");
  Check(read.compute.size() == 2 && read.stages.size() == 3 &&
            read.pipelines.size() == 3,
        "every entry reads back");
  Check(read.compute[0].code == ShaderCodeId::Of(*fixture.cs_code) &&
            read.compute[0].record.push_data.begin == 1 &&
            !read.compute[0].code_only && read.compute[1].code_only,
        "compute entries read back");
  Check(read.stages[0].Key() == fixture.vs.Key() &&
            read.stages[2].Key() == fixture.ps2.Key(),
        "stage keys survive without code");
  Check(read.pipelines[1].Key() == Pipeline(fixture.vs, &fixture.ps2, 2).Key(),
        "pipelines read back");

  const auto other = PipelineList::Read(path, "PPSA00002", &stats);
  Check(stats.valid && !stats.title_matches && other.compute.empty() &&
            other.pipelines.empty(),
        "a list of another title gives nothing");

  // Damage in the last entry keeps the intact prefix.
  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(-3, std::ios::end);
    file.put('\x55');
  }
  const auto damaged = PipelineList::Read(path, "PPSA00001", &stats);
  Check(stats.dropped_bytes != 0 && damaged.pipelines.size() == 2 &&
            damaged.stages.size() == 3,
        "a damaged list is read up to its last intact entry");
  std::filesystem::remove(path);
  Append(path, "garbage");
  const auto garbage = PipelineList::Read(path, "PPSA00001", &stats);
  Check(!stats.valid && garbage.compute.empty(), "garbage is not a list");
}

// A list file of hand-made payloads in the list's framing.
void WriteRawList(const std::filesystem::path &path, uint32_t version,
                  const std::vector<std::vector<uint8_t>> &payloads) {
  const Libs::Graphics::ManifestFormat::Magic magic = {'K', 'y', 'P', 'l',
                                                       'L', 'i', 's', 't'};
  Check(Libs::Graphics::ManifestFormat::WriteEntryFile(path, magic, version,
                                                       payloads),
        "a raw list is written");
}

std::vector<uint8_t> RawHeader(uint32_t version, const std::string &title,
                               const std::string &game_version,
                               uint32_t record_layout) {
  std::vector<uint8_t> payload;
  Libs::Graphics::ManifestFormat::Writer w(payload);
  w.Put<uint8_t>(1);
  if (version >= 2) {
    w.Put<uint32_t>(1);
  }
  w.Put(static_cast<uint32_t>(title.size()));
  for (const char c : title)
    w.Put(c);
  if (version >= 2) {
    w.Put(static_cast<uint32_t>(game_version.size()));
    for (const char c : game_version)
      w.Put(c);
  }
  w.Put(ProgramManifest::FormatVersion);
  w.Put(record_layout);
  return payload;
}

void TestListVersionAndSources() {
  ListFixture fixture;
  auto contents = fixture.Contents();
  contents.game_version = "01.005.002";
  contents.compute[0].sources = 3;
  contents.stage_sources = {2, 1, 1};
  contents.pipeline_sources = {1, 4, 1};
  const auto path = TempPath("version.plist");
  Check(PipelineList::Write(path, contents), "the list is written");
  PipelineList::ReadStats stats;
  const auto read = PipelineList::Read(path, "", &stats);
  Check(stats.valid && stats.title_matches &&
            stats.refusal == PipelineList::Refusal::None &&
            stats.title_id == "PPSA00001" &&
            stats.game_version == "01.005.002" &&
            read.game_version == "01.005.002",
        "the game version reads back; an empty title takes the list's");
  Check(read.compute[0].sources == 3 && read.compute[1].sources == 1 &&
            read.StageSources(0) == 2 && read.PipelineSources(1) == 4 &&
            read.PipelineSources(2) == 1,
        "source counts read back");

  // A version 1 list (no game version, no source counts) is still read.
  const auto v1 = TempPath("v1.plist");
  WriteRawList(
      v1, 1,
      {RawHeader(1, "PPSA00001", "",
                 Libs::Graphics::PipelineRecordFormat::LayoutVersion)});
  const auto old = PipelineList::Read(v1, "PPSA00001", &stats);
  Check(stats.valid && stats.refusal == PipelineList::Refusal::None &&
            old.game_version.empty() && old.Entries() == 0,
        "a version 1 list is read");
}

void TestListRefusals() {
  ListFixture fixture;
  const auto path = TempPath("refusals.plist");
  Check(PipelineList::Write(path, fixture.Contents()), "the list is written");
  PipelineList::ReadStats stats;

  auto read =
      PipelineList::Read(TempPath("missing.plist"), "PPSA00001", &stats);
  Check(stats.refusal == PipelineList::Refusal::Missing && read.Entries() == 0,
        "a missing list is refused");

  PipelineList::Limits small;
  small.max_file_size = 64;
  read = PipelineList::Read(path, "PPSA00001", &stats, small);
  Check(stats.refusal == PipelineList::Refusal::TooLarge && read.Entries() == 0,
        "a list larger than the limit is refused unread");

  PipelineList::Limits few;
  few.max_pipelines = 2;
  read = PipelineList::Read(path, "PPSA00001", &stats, few);
  Check(stats.refusal == PipelineList::Refusal::TooManyEntries &&
            read.Entries() == 0 && read.stage_sources.empty(),
        "a list with more entries than the limit is refused as a whole");
  few = {};
  few.max_compute = 1;
  read = PipelineList::Read(path, "PPSA00001", &stats, few);
  Check(stats.refusal == PipelineList::Refusal::TooManyEntries &&
            read.Entries() == 0,
        "the compute limit holds too");

  read = PipelineList::Read(path, "PPSA00002", &stats);
  Check(stats.valid && stats.refusal == PipelineList::Refusal::OtherTitle &&
            stats.title_id == "PPSA00001" && read.Entries() == 0,
        "the list of another title is refused");

  const auto raw = TempPath("raw.plist");
  WriteRawList(
      raw, 99,
      {RawHeader(2, "PPSA00001", "",
                 Libs::Graphics::PipelineRecordFormat::LayoutVersion)});
  read = PipelineList::Read(raw, "PPSA00001", &stats);
  Check(!stats.valid && stats.refusal == PipelineList::Refusal::OtherFormat,
        "an unknown format version is refused");

  WriteRawList(
      raw, 2,
      {RawHeader(2, "PPSA00001", "",
                 Libs::Graphics::PipelineRecordFormat::LayoutVersion + 1)});
  read = PipelineList::Read(raw, "PPSA00001", &stats);
  Check(stats.refusal == PipelineList::Refusal::OtherLayout &&
            read.Entries() == 0,
        "records of another layout are refused");

  for (const auto &[title, version] :
       {std::pair<std::string, std::string>{"../../x", ""},
        {"PPSA 00001", ""},
        {"", ""},
        {std::string(65, 'A'), ""},
        {"PPSA00001", "01.005.002\n"},
        {"PPSA00001", std::string(33, '1')}}) {
    WriteRawList(
        raw, 2,
        {RawHeader(2, title, version,
                   Libs::Graphics::PipelineRecordFormat::LayoutVersion)});
    read = PipelineList::Read(raw, "", &stats);
    Check(!stats.valid && stats.refusal == PipelineList::Refusal::NotAList &&
              read.Entries() == 0,
          "a header with an invalid title or game version is refused");
  }

  // An entry with zero sources, or of an unknown kind, ends the readable part.
  auto header = RawHeader(2, "PPSA00001", "",
                          Libs::Graphics::PipelineRecordFormat::LayoutVersion);
  const auto pipeline_entry = [&](uint32_t sources) {
    std::vector<uint8_t> payload;
    Libs::Graphics::ManifestFormat::Writer w(payload);
    w.Put<uint8_t>(4);
    w.Put(sources);
    Libs::Graphics::PipelineRecordFormat::PutPipeline(
        w, Pipeline(fixture.vs, &fixture.ps, 1));
    return payload;
  };
  WriteRawList(raw, 2, {header, pipeline_entry(1)});
  read = PipelineList::Read(raw, "PPSA00001", &stats);
  Check(stats.refusal == PipelineList::Refusal::None &&
            stats.dropped_bytes == 0 && read.pipelines.size() == 1,
        "a hand-made pipeline entry reads");
  std::vector<uint8_t> unknown_kind = {9, 1, 0, 0, 0};
  for (const auto &bad : {pipeline_entry(0), unknown_kind}) {
    WriteRawList(raw, 2, {header, bad});
    read = PipelineList::Read(raw, "PPSA00001", &stats);
    Check(stats.valid && stats.refusal == PipelineList::Refusal::None &&
              stats.dropped_bytes != 0 && read.Entries() == 0,
          "a malformed entry is dropped with what follows it");
  }

  // A truncated list keeps its intact entries.
  const auto size = std::filesystem::file_size(path);
  std::filesystem::resize_file(path, size - 5);
  read = PipelineList::Read(path, "PPSA00001", &stats);
  Check(stats.refusal == PipelineList::Refusal::None &&
            stats.dropped_bytes != 0 && read.pipelines.size() == 2 &&
            read.compute.size() == 2,
        "a truncated list keeps its intact entries");
  // So does a list cut inside its header: nothing.
  std::filesystem::resize_file(path, 20);
  read = PipelineList::Read(path, "PPSA00001", &stats);
  Check(stats.refusal == PipelineList::Refusal::NotAList && read.Entries() == 0,
        "a list cut inside its header is refused");
}

void TestListMerge() {
  ListFixture fixture;
  auto a = fixture.Contents();
  a.game_version = "01.005.002";
  // The second input lacks the second pipeline and has a compute entry of its
  // own.
  auto b = fixture.Contents();
  b.game_version = "01.005.002";
  b.pipelines.erase(b.pipelines.begin() + 1);
  PipelineListContents::Compute extra = b.compute[0];
  extra.record.push_data.begin = 9;
  b.compute.insert(b.compute.begin(), extra);
  // A third list, merged before: its entries count for what it says.
  auto c = fixture.Contents();
  c.game_version = "01.000.000";
  for (auto &entry : c.compute)
    entry.sources = 2;
  c.stage_sources = {2, 2, 2};
  c.pipeline_sources = {2, 2, 2};

  std::vector<PipelineListContents> inputs = {a, b};
  auto merged = PipelineList::Merge(inputs);
  Check(merged.title_id == "PPSA00001" && merged.game_version == "01.005.002",
        "inputs of one game version keep it");
  Check(merged.compute.size() == 3 && merged.stages.size() == 3 &&
            merged.pipelines.size() == 3,
        "every entry is kept once");
  Check(merged.compute[0].sources == 2 && merged.compute[1].sources == 2 &&
            merged.compute[2].sources == 1 &&
            merged.compute[2].record.push_data.begin == 9,
        "compute entries count their inputs, the most seen first");
  Check(merged.PipelineSources(0) == 2 && merged.PipelineSources(1) == 2 &&
            merged.PipelineSources(2) == 1 && merged.StageSources(2) == 2,
        "pipelines and stages count their inputs, the most seen first");
  Check(PipelineList::ComputeKey(merged.compute[0]) ==
                PipelineList::ComputeKey(a.compute[0]) &&
            PipelineList::ComputeKey(merged.compute[1]) ==
                PipelineList::ComputeKey(a.compute[1]),
        "entries of equal counts keep their first-seen order");

  // Equal counts: an entry first seen early in its input sorts early.
  PipelineListContents early;
  early.title_id = "PPSA00001";
  early.compute = {extra};
  inputs = {a, early};
  merged = PipelineList::Merge(inputs);
  Check(merged.compute.size() == 3 &&
            merged.compute[1].record.push_data.begin == 9,
        "entries of equal counts sort by their earliest first-seen position");
  // The order is in the file: merging a merged list alone keeps it, and an old
  // list in first-seen order gets it.
  inputs = {a};
  inputs[0].compute[1].sources = 7;
  inputs[0].pipeline_sources = {1, 5, 1};
  merged = PipelineList::Merge(inputs);
  Check(merged.compute[0].sources == 7 && merged.PipelineSources(0) == 5 &&
            merged.pipelines[0].Key() == a.pipelines[1].Key(),
        "a single list is put into the order of its counts");
  inputs = {merged};
  Check(PipelineList::Merge(inputs).compute[0].sources == 7,
        "a sorted list keeps its order");

  // A list counts an entry once however often it repeats it.
  inputs = {a, a};
  inputs[1].compute.push_back(inputs[1].compute[0]);
  merged = PipelineList::Merge(inputs);
  Check(merged.compute.size() == 2 && merged.compute[0].sources == 2,
        "a repeated entry counts once per input");

  inputs = {a, b, c};
  merged = PipelineList::Merge(inputs);
  Check(merged.game_version.empty() && merged.compute[0].sources == 4,
        "merged lists add their counts; mixed versions give none");

  inputs = {a, b};
  merged = PipelineList::Merge(inputs);
  PipelineList::KeepSeenIn(merged, 2);
  Check(merged.compute.size() == 2 && merged.pipelines.size() == 2 &&
            merged.stages.size() == 2 && merged.pipeline_sources.size() == 2 &&
            merged.stage_sources.size() == 2,
        "entries one input held go, with the stages no pipeline uses");
  for (const auto &pipeline : merged.pipelines) {
    Check(pipeline.pixel_stage != fixture.ps2.Key(),
          "the pipeline only one input held is gone");
  }

  // A merged list survives the file with its counts.
  const auto path = TempPath("merged.plist");
  Check(PipelineList::Write(path, merged), "the merged list is written");
  PipelineList::ReadStats stats;
  const auto read = PipelineList::Read(path, "PPSA00001", &stats);
  Check(read.compute.size() == 2 && read.compute[0].sources == 2 &&
            read.PipelineSources(0) == 2,
        "the merged list reads back with its counts");
  Check(PipelineList::ComputeKey(read.compute[0]) ==
                PipelineList::ComputeKey(merged.compute[0]) &&
            PipelineList::ComputeKey(read.compute[0]) !=
                PipelineList::ComputeKey(read.compute[1]),
        "compute keys identify entries without their code");
}

void TestMergeTool() {
  ListFixture fixture;
  const auto a = TempPath("tool-a.plist");
  const auto b = TempPath("tool-b.plist");
  const auto out = TempPath("tool-out.plist");
  auto contents = fixture.Contents();
  Check(PipelineList::Write(a, contents), "list a is written");
  contents.pipelines.pop_back();
  Check(PipelineList::Write(b, contents), "list b is written");
  const auto garbage = TempPath("tool-garbage.plist");
  Append(garbage, "not a list");
  // A pipeline cache folder of the same title.
  const auto folder = std::filesystem::temp_directory_path() /
                      "kyty_pipeline_list_tests" / "tool-folder";
  std::filesystem::remove_all(folder);
  std::filesystem::create_directories(folder / "_PipelineCache");
  const auto cache = folder / "_PipelineCache";
  {
    ProgramManifest programs(ProgramManifest::PathFor(cache, "PPSA00001"));
    programs.Add(Compute(1, fixture.cs_code));
    PipelineManifest pipelines(PipelineManifest::PathFor(cache, "PPSA00001"));
    pipelines.AddStage(fixture.vs);
    pipelines.AddStage(fixture.ps);
    pipelines.AddPipeline(Pipeline(fixture.vs, &fixture.ps, 1));
  }
  const auto pipelines_before =
      std::filesystem::file_size(PipelineManifest::PathFor(cache, "PPSA00001"));

  const std::vector<std::string> args = {
      out.string(),     "--min-sources", "2", a.string(), b.string(),
      garbage.string(), folder.string()};
  Check(Libs::Graphics::MergePipelineLists(args) == 0, "the lists merge");
  PipelineList::ReadStats stats;
  auto read = PipelineList::Read(out, "PPSA00001", &stats);
  // The first pipeline is in all three inputs, the second in a and b, the
  // third only in a; the recorded program in all three.
  Check(stats.refusal == PipelineList::Refusal::None &&
            read.pipelines.size() == 2 && read.PipelineSources(0) == 3 &&
            read.PipelineSources(1) == 2 && read.compute.size() == 2 &&
            read.compute[0].sources == 3,
        "the tool merges lists and folders, keeping entries 2 inputs held");
  Check(std::filesystem::file_size(
            PipelineManifest::PathFor(cache, "PPSA00001")) == pipelines_before,
        "the folder's manifests are left as they were");

  const std::vector<std::string> versioned = {out.string(), "--game-version",
                                              "01.005.002", a.string()};
  Check(Libs::Graphics::MergePipelineLists(versioned) == 0 &&
            PipelineList::Read(out, "", &stats).game_version == "01.005.002",
        "the tool sets the game version");
  const std::vector<std::string> nothing = {out.string(), garbage.string()};
  Check(Libs::Graphics::MergePipelineLists(nothing) != 0,
        "nothing to merge is an error");
  const std::vector<std::string> bad = {out.string(), "--min-sources", "0",
                                        a.string()};
  Check(Libs::Graphics::MergePipelineLists(bad) != 0,
        "an invalid source count is an error");
  const std::vector<std::string> other = {out.string(), "--title", "PPSA00002",
                                          a.string()};
  Check(Libs::Graphics::MergePipelineLists(other) != 0,
        "lists of another title are left out");
  std::filesystem::remove_all(folder);
}

void TestResolver() {
  ListFixture fixture;
  PipelineListResolver resolver(fixture.Contents());
  auto counts = resolver.GetCounts();
  Check(counts.compute == 2 && counts.pipelines == 3 &&
            counts.pipelines_broken == 0 && counts.shaders_pending == 5,
        "the resolver starts with every name pending");
  const auto created_hash = ShaderCodeId::Of(*fixture.created_code).hash;
  auto hashes = resolver.PendingShaderHashes();
  Check(hashes.size() == 5 && hashes.contains(fixture.vs.shader_hash) &&
            hashes.contains(fixture.ps2.shader_hash) &&
            hashes.contains(created_hash),
        "every pending entry names its program hash");
  // The local shaders: everything but the second pixel shader and the created
  // compute shader.
  const auto lookup = [&](const ShaderCodeId &id) -> ShaderCode {
    for (const auto &code :
         {fixture.cs_code, fixture.vs_code, fixture.ps_code}) {
      if (ShaderCodeId::Of(*code) == id)
        return code;
    }
    return nullptr;
  };
  auto resolved = resolver.Resolve(lookup);
  Check(resolved.compute.size() == 1 &&
            *resolved.compute[0]->code == *fixture.cs_code &&
            !resolved.compute_code_only[0],
        "a compute entry resolves with its code");
  Check(resolved.pipelines.size() == 2, "pipelines of known shaders resolve");
  // Positions keep first-seen order, recorded and code-only compute entries
  // each among their own kind.
  Check(resolved.compute_position.size() == 1 &&
            resolved.compute_position[0] == 0 &&
            std::min(resolved.pipelines[0].position,
                     resolved.pipelines[1].position) == 0 &&
            std::max(resolved.pipelines[0].position,
                     resolved.pipelines[1].position) ==
                Libs::Graphics::FirstSeenPosition(2, 3),
        "resolved entries carry their first-seen positions");
  Check(Libs::Graphics::FirstSeenPosition(1, 2) == (uint64_t{1} << 31u) &&
            Libs::Graphics::FirstSeenPosition(5, 10) ==
                Libs::Graphics::FirstSeenPosition(1, 2) &&
            Libs::Graphics::FirstSeenPosition(0, 0) == 0,
        "positions of different list lengths compare by fraction");
  for (const auto &pipeline : resolved.pipelines) {
    Check(pipeline.vertex_stages.size() == 1 &&
              pipeline.vertex_stages[0]->code != nullptr &&
              pipeline.vertex_stages[0]->Key() == fixture.vs.Key(),
          "a resolved pipeline carries its stages with code");
  }
  Check(resolver.Resolve(lookup).Empty(), "entries resolve only once");
  counts = resolver.GetCounts();
  Check(counts.shaders_pending == 2 && counts.pipelines_resolved == 2 &&
            resolver.Pending(),
        "missing shaders stay pending");
  // A shader the list does not name changes nothing.
  Check(resolver.OnCode(*Code(99, 10)).Empty(), "unknown code is ignored");
  // The guest creates the missing shaders.
  hashes = resolver.PendingShaderHashes();
  Check(hashes.size() == 2 && hashes.contains(fixture.ps2.shader_hash) &&
            hashes.contains(created_hash),
        "resolved entries leave the pending hashes");
  resolved = resolver.OnCode(*fixture.ps2_code);
  Check(resolved.pipelines.size() == 1 &&
            resolved.pipelines[0].pixel_stage->Key() == fixture.ps2.Key() &&
            resolved.pipelines[0].position ==
                Libs::Graphics::FirstSeenPosition(1, 3),
        "a pipeline resolves when its last shader is created");
  resolved = resolver.OnCode(*fixture.created_code);
  Check(resolved.compute.size() == 1 && resolved.compute_code_only[0] &&
            resolved.compute_position[0] == 0,
        "a created compute entry resolves when the shader is created");
  Check(!resolver.Pending() && resolver.GetCounts().compute_resolved == 2 &&
            resolver.PendingShaderHashes().empty(),
        "everything resolved");

  // A pipeline whose stage entry is missing from the list.
  auto contents = fixture.Contents();
  contents.stages.pop_back();
  PipelineListResolver broken(std::move(contents));
  Check(broken.GetCounts().pipelines_broken == 1 &&
            broken.GetCounts().pipelines == 2,
        "a pipeline without its stage is dropped");
}

void TestAttempts() {
  const auto previous = TempPath("title.v4.attempts");
  const auto path = TempPath("title.v5.attempts");
  {
    std::ofstream file(previous);
    file << "B 11\nB 22\nE 22\nB 33\n";
  }
  {
    PrecompileAttempts attempts(path, previous);
    Check(attempts.Retried(0x11u) && attempts.Retried(0x33u) &&
              !attempts.Failed(0x11u) && !attempts.Retried(0x22u),
          "a build that ended one process is retried, not quarantined");
    Check(attempts.RetriedCount() == 2 && attempts.FailedCount() == 0,
          "the previous format's attempts are read");
    // The retry of 0x11 ends this process too; 0x33 finishes; 0x44 times out.
    attempts.Begin(0x11u);
    attempts.Begin(0x33u);
    attempts.End(0x33u);
    attempts.Begin(0x44u);
    attempts.TimeOut(0x44u);
  }
  {
    PrecompileAttempts attempts(path, previous);
    Check(attempts.Failed(0x11u) && !attempts.Retried(0x11u),
          "a build that ended two processes is quarantined");
    Check(!attempts.Failed(0x33u) && !attempts.Retried(0x33u),
          "a finished retry is cleared");
    Check(attempts.Failed(0x44u) && attempts.TimedOut(0x44u),
          "a timed-out build is quarantined");
    Check(attempts.FailedCount() == 2, "two builds are quarantined");
  }
  PrecompileAttempts attempts(path, previous);
  Check(attempts.Failed(0x11u) && attempts.TimedOut(0x44u) &&
            attempts.FailedCount() == 2,
        "quarantines survive the rewrite");
}

} // namespace

// A created binary ends with a footer that sizes its program; pipeline records
// name the program words, compute records the whole binary.
void TestProgramWords() {
  // 4 code words, a 16-byte literal buffer, 2 words of metadata, the footer.
  std::vector<uint32_t> binary(22, 0);
  for (uint32_t i = 0; i < 8; i++)
    binary[i] = 0x1000u + i;
  binary[8] = 0xabcdu;
  std::memcpy(&binary[10], "barefoot", 8);
  binary[14] = 1;
  binary[15] = 16;
  binary[16] = 16;
  const auto program = std::make_shared<const std::vector<uint32_t>>(
      binary.begin(), binary.begin() + 8);
  Check(Libs::Graphics::ShaderProgramWords(binary).size() == 8,
        "the footer sizes the program");
  auto damaged = binary;
  damaged[14] = 2;
  Check(Libs::Graphics::ShaderProgramWords(damaged).size() == damaged.size(),
        "an unknown footer leaves the whole binary");

  const auto vs = VertexStage(7, Code(70, 40));
  const auto ps = PixelStage(8, program);
  PipelineManifest pipelines;
  pipelines.AddStage(vs);
  pipelines.AddStage(ps);
  pipelines.AddPipeline(Pipeline(vs, &ps, 1));
  PipelineListResolver resolver(
      PipelineList::FromManifests("PPSA00001", nullptr, nullptr, &pipelines));
  Check(resolver.OnCode(*vs.code).Empty(), "one stage of two is not enough");
  const auto resolved = resolver.OnCode(binary);
  Check(resolved.pipelines.size() == 1 &&
            *resolved.pipelines[0].pixel_stage->code == *program,
        "a created binary resolves the stage that names its program words");

  Libs::Graphics::CreatedShaderBuilds builds;
  const std::array<ShaderCodeId, 2> both{vs.code_id, ps.code_id};
  Check(!builds.Add({.key = 5, .position = 50}, both),
        "a build waits for shaders the guest has not created");
  Check(builds.OnCreated(*vs.code).empty(), "one shader of two is not enough");
  Check(builds.OnCreated(binary) ==
            std::vector<Libs::Graphics::CreatedShaderBuilds::Build>{{5, 50}},
        "the last shader, named by its program words, makes the build ready");
  Check(builds.OnCreated(binary).empty(), "a build is ready once");
  Check(builds.Add({.key = 6, .position = 1}, both),
        "a build whose shaders exist is ready at once");
  const std::array<ShaderCodeId, 3> twice{ShaderCodeId::Of(*Code(71, 9)),
                                          ShaderCodeId::Of(*Code(71, 9)),
                                          vs.code_id};
  Check(!builds.Add({.key = 7, .position = 2}, twice) &&
            !builds.Add({.key = 8, .position = 3}, std::span(twice).first(1)) &&
            builds.OnCreated(*Code(71, 9)).size() == 2,
        "one shader readies every build that waits for it alone");

  const auto path = TempPath("program.v5.created");
  ShaderCodeStore store(path);
  Check(store.Add(1, binary), "the binary is added");
  const auto found = store.Find(ShaderCodeId::Of(*program));
  Check(found != nullptr && *found == *program &&
            *store.Find(ShaderCodeId::Of(binary)) == binary &&
            store.Size() == 1,
        "the store finds a binary by its program words too");
  ShaderCodeStore again(path);
  Check(again.Find(ShaderCodeId::Of(*program)) != nullptr,
        "a loaded store finds the program words");

  ShaderCodeStore other;
  Check(!other.Persistent() && again.Persistent(),
        "a store without a file is not persistent");
  other.Add(3, *vs.code);
  other.Add(1, binary);
  Check(again.AddAll(other) == 1 && again.Size() == 2 &&
            again.CountByType()[3] == 1 && again.CountByType()[1] == 1,
        "another store's new shaders are added with their types");
}

// Records of a fork that reads channel orders at run time: they have the same
// format, but nothing here ever asks for what they describe.
void TestForeignRecords() {
  ListFixture fixture;
  auto contents = fixture.Contents();
  Check(contents.compute.size() == 2 && contents.pipelines.size() == 3,
        "the fixture's list");
  auto foreign = contents.compute[0];
  foreign.record.specialization.buffers.resize(2);
  auto valid = foreign;
  valid.record.specialization.buffers[1].descriptor_swizzle = 0xfffu;
  foreign.record.specialization.buffers[1].descriptor_swizzle = UINT32_MAX;
  auto image = contents.compute[0];
  image.record.specialization.images.resize(1);
  image.record.specialization.images[0].shader_swizzle = UINT32_MAX;
  contents.compute.insert(contents.compute.begin(), {foreign, image, valid});
  // The pixel stage of the first pipeline.
  auto &stage = contents.stages[1];
  Check(stage.Key() == contents.pipelines[0].pixel_stage,
        "the fixture's stage");
  stage.specialization.images[0].shader_swizzle = 0x1000u;
  contents.pipelines[0].pixel_stage = stage.Key();
  const auto path = TempPath("foreign.plist");
  Check(PipelineList::Write(path, contents), "the list is written");
  PipelineList::ReadStats stats;
  const auto read = PipelineList::Read(path, "PPSA00001", &stats);
  Check(stats.refusal == PipelineList::Refusal::None &&
            stats.dropped_bytes == 0 && stats.foreign == 4,
        "foreign entries are left out one by one");
  Check(
      read.compute.size() == 3 && read.stages.size() == 2 &&
          read.pipelines.size() == 2 &&
          read.compute[0].record.specialization.buffers[1].descriptor_swizzle ==
              0xfffu,
      "everything else is read");

  ProgramManifest programs;
  auto program = Compute(1, fixture.cs_code);
  programs.Add(program);
  program.specialization.buffers.resize(1);
  program.specialization.buffers[0].descriptor_swizzle = UINT32_MAX;
  programs.Add(program);
  PipelineManifest pipelines;
  auto ps = fixture.ps;
  ps.specialization.images[0].shader_swizzle = UINT32_MAX;
  pipelines.AddStage(fixture.vs);
  pipelines.AddStage(ps);
  pipelines.AddPipeline(Pipeline(fixture.vs, &ps, 1));
  pipelines.AddPipeline(Pipeline(fixture.vs, nullptr, 2));
  const auto own =
      PipelineList::FromManifests("PPSA00001", &programs, nullptr, &pipelines);
  Check(own.compute.size() == 1 && own.pipelines.size() == 1 &&
            own.stages.size() == 1,
        "a list made of shared manifests has no foreign entries");
}

int main() {
  TestStageKeys();
  TestManifestRoundTrip();
  TestManifestDamage();
  TestManifestImport();
  TestManifestImportLayout5();
  TestManifestImportObjectId();
  TestFieldValidation();
  TestCodeStore();
  TestListRoundTrip();
  TestListVersionAndSources();
  TestListRefusals();
  TestListMerge();
  TestMergeTool();
  TestResolver();
  TestProgramWords();
  TestForeignRecords();
  TestAttempts();
  std::printf("PipelineListTests: all tests passed\n");
  return 0;
}
