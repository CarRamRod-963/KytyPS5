#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

std::atomic<bool> g_maximal_reconvergence {false};

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

} // namespace

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data, const Profile& profile,
                                  bool emit_debug_info) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {};
	EmitterState state(program, input_info, profile);
	state.push_data = push_data;
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	// A lane-local wave64 program: one GCN lane per invocation, each 32-wide subgroup a half wave.
	state.lane_count  = workgroup != nullptr && program.wave_size == 64u &&
	                            workgroup->host_subgroup_size == 32u && !program.lane_local
	                        ? 2u
	                        : 1u;
	state.lane_groups = UsesLaneGroups(program, profile, state.lane_count);
	state.subgroup_scope_fences =
	    profile.subgroup_scope_fences && workgroup != nullptr &&
	    WorkgroupSpansSubgroups(program.stage, *workgroup, program.wave_size, state.lane_count);
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	return state.builder.Build();
}

bool UsesLaneGroups(const IR::Program& program, const Profile& profile, uint32_t lane_count) {
	if (program.wave_size != 32u || lane_count != 1u) {
		return false;
	}
	switch (program.stage) {
		case ShaderType::Vertex:
		case ShaderType::Pixel:
		case ShaderType::Local:
		case ShaderType::TessellationEvaluation: return profile.wave32_lane_groups;
		case ShaderType::Mesh: return profile.wave32_lane_groups_mesh;
		case ShaderType::Compute: return profile.wave32_lane_groups_compute;
		default: return false;
	}
}

void SetMaximalReconvergence(bool enabled) {
	g_maximal_reconvergence.store(enabled, std::memory_order_relaxed);
}

namespace Emitter {

bool MaximalReconvergenceEnabled() {
	return g_maximal_reconvergence.load(std::memory_order_relaxed);
}

} // namespace Emitter

} // namespace Libs::Graphics::ShaderRecompiler::Spirv
