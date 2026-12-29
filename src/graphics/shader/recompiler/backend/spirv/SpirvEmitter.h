#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// NMin/NMax order -0 below +0 and return the other operand of a single NaN; a NaN pair gives a
	// canonical NaN instead of the guest's first source, and FP32 denormals may be flushed.
	bool ordered_float_min_max = false;
	// GLSL.std.450 PackHalf2x16 rounds toward zero (AMD's Windows driver packs 1.0039 as 0x3c03);
	// float-to-half conversions are then emitted as integer arithmetic that rounds to nearest even,
	// as the guest's conversions do.
	bool pack_half_rounds_to_zero = false;
	// With pack_half_rounds_to_zero: the device has shaderFloat16 and the 16-bit RoundingModeRTE,
	// DenormPreserve and SignedZeroInfNanPreserve modes, so the conversions are an OpFConvert to a
	// half pair in those modes instead, with the halves' signs set from the floats. Modules with
	// 64-bit floats keep the integer arithmetic: devices may require equal modes for 16-bit and
	// 64-bit floats.
	bool native_half_rte = false;
	// A Volatile load of a Coherent buffer does not read memory again in a poll loop on AMD's
	// driver (a workgroup polling its predecessor's published value never saw it on RDNA2), so
	// coherent (GLC) DWORD loads are emitted as relaxed device-scope atomic loads, which do.
	bool atomic_coherent_loads = false;
	// AMD's compiler turns every memory barrier of workgroup or wider scope, every subgroup
	// control barrier and every atomic that orders buffer or image memory into an S_BARRIER.
	// A wave that runs one where the other waves of its workgroup do not pairs each later
	// workgroup barrier with the wrong one. In workgroups of more than one subgroup, the
	// orderings the emitter adds (after atomics, for S_WAITCNT_VSCNT and BUFFER_GL*_INV outside
	// a block with a guest barrier) are then subgroup-scope memory barriers, and guest barriers
	// order device memory.
	bool subgroup_scope_fences = false;
	// AMD's compiler crashes on a mesh shader that writes a per-primitive Layer declared as its
	// own array variable (it takes it as a block member), and AMD GPUs lost the device on indirect
	// mesh draws that allocated their outputs after the guest program. Mesh Layer outputs are then
	// a block member, and mesh shaders allocate their declared maxima before the guest program
	// and cull the primitives the guest did not allocate.
	bool mesh_layer_in_block   = false;
	bool mesh_outputs_at_entry = false;
	// The driver keeps only the low 3 bits of a mesh shader's Layer for the attachment (the pixel
	// stage reads the whole value). A mesh shader that writes Layer reads its window from
	// PushData::MeshLayerWindowDword: UINT32_MAX draws every primitive, window k culls the
	// primitives whose Layer / 8 is not k, for attachments viewed from layer 8k (RenderExecutor
	// draws once per window). Only correct on such a driver.
	bool mesh_layer_windows = false;
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// Native float ops: NaN, signed-zero and denormal results may differ from the guest.
	bool relaxed_float = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
	// Emitted modules go through SimplifyForDriver (see SimplifiesForDriver).
	bool driver_simplify = true;
	// The host subgroup of a stage may hold more lanes than a wave32 guest wave (AMD runs vertex
	// and pixel shaders 64 lanes wide; their width cannot be required). A wave32 program of such a
	// stage then treats each group of 32 host lanes as a guest wave: the guest lane is the host
	// lane % 32, and EXEC words, ballots, votes, lane reads and reductions stay inside the
	// caller's group. The emitted code works for any host width. wave32_lane_groups covers the
	// vertex, export, local, domain and pixel stages; the other two compute and mesh stages
	// whose width is not required.
	bool wave32_lane_groups         = false;
	bool wave32_lane_groups_mesh    = false;
	bool wave32_lane_groups_compute = false;
	// Quad DPP permutes of pixel shaders read through quad operations, which include helper
	// invocations on every vendor; AMD leaves helpers out of the shuffle and ballot otherwise used.
	bool quad_helper_reads = true;
	// shaderStorageImageReadWithoutFormat: loads that can follow a store to the same image read
	// through its storage view (ResourceSpecialization::Image::storage_alias).
	bool storage_image_reads = false;
};

inline constexpr Profile DefaultProfile {};

// Whether a program's host subgroup is split into groups of 32 lanes, one guest wave each
// (Profile::wave32_lane_groups). Hull shaders read their lane from the invocation ID and are not
// covered.
bool UsesLaneGroups(const IR::Program& program, const Profile& profile, uint32_t lane_count);

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data       = {},
                                  const Profile&       profile         = DefaultProfile,
                                  bool                 emit_debug_info = false);

// Set once, before any emission, when the device enables VK_KHR_shader_maximal_reconvergence.
// Guest waves iterate scalar loops whose exits need every lane of the host subgroup to take
// part in each ballot and broadcast; only maximal reconvergence guarantees that.
void SetMaximalReconvergence(bool enabled);

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
