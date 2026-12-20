#ifndef KYTY_GRAPHICS_HOST_GPU_SUBGROUP_PLAN_H_
#define KYTY_GRAPHICS_HOST_GPU_SUBGROUP_PLAN_H_

#include <cstdint>

namespace Libs::Graphics {

// The subgroup properties of the device that decide how compute shaders run.
struct SubgroupDevice {
	uint32_t default_size = 0;
	uint32_t min_size     = 0;
	uint32_t max_size     = 0;
	// subgroupSizeControl, and compute in requiredSubgroupSizeStages.
	bool compute_size_control = false;
};

// How guest compute waves map onto host subgroups.
struct SubgroupPlan {
	// The pipelines of compute shaders require a subgroup size (VK_EXT_subgroup_size_control).
	bool compute_size_control = false;
	// The host subgroup a wave64 compute shader runs in: 64 = one guest lane per invocation, 32 =
	// two guest lanes per invocation, as on a 32-lane device.
	uint32_t compute_host_subgroup_size = 32;
	// Wave64 emulation was asked for but the device cannot require 32-lane compute subgroups.
	bool emulation_unavailable = false;
};

// emulate_wave64 runs wave64 compute shaders 32 lanes wide also where the device has native 64-lane
// subgroups.
constexpr SubgroupPlan PlanSubgroups(const SubgroupDevice& device, bool emulate_wave64) {
	SubgroupPlan plan;
	plan.compute_size_control =
	    device.compute_size_control && device.min_size <= 64 && device.max_size >= 64;
	const bool native = device.default_size == 64u || plan.compute_size_control;
	if (!native) {
		plan.compute_host_subgroup_size = 32;
		return plan;
	}
	const bool can_require_32 =
	    plan.compute_size_control && device.min_size <= 32 && device.max_size >= 32;
	if (emulate_wave64 && can_require_32) {
		plan.compute_host_subgroup_size = 32;
		return plan;
	}
	plan.compute_host_subgroup_size = 64;
	plan.emulation_unavailable      = emulate_wave64;
	return plan;
}

// The subgroup size a compute pipeline requires for a shader of wave_size lanes translated for
// host_subgroup_size, or 0 for none (the driver's choice).
constexpr uint32_t RequiredComputeSubgroupSize(const SubgroupPlan&   plan,
                                               const SubgroupDevice& device, uint32_t wave_size,
                                               uint32_t host_subgroup_size) {
	if (!plan.compute_size_control) {
		return 0;
	}
	const uint32_t size = wave_size < host_subgroup_size ? wave_size : host_subgroup_size;
	return size >= device.min_size && size <= device.max_size ? size : 0u;
}

// Shader stage bits with the values of VkShaderStageFlagBits.
inline constexpr uint32_t SubgroupStageMesh = 0x80;

// How guest waves of graphics stages map onto host subgroups. Of the graphics stages only mesh
// shaders are translated for a fixed host subgroup (a guest wave runs in min(wave, host)
// invocations of one subgroup, like compute); vertex, hull, domain, geometry and pixel shaders
// treat the host subgroup they land in as their wave.
struct GraphicsSubgroupPlan {
	// The host subgroup size mesh shaders are translated for.
	uint32_t mesh_host_subgroup_size = 32;
	// Stages whose pipelines require the subgroup size they were translated for
	// (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo).
	uint32_t required_stages = 0;
	// Wave64 mesh shaders run 32 lanes wide (--emulate-wave64).
	bool mesh_emulated = false;
	// --emulate-wave64 was asked for but the device cannot require 32-lane mesh subgroups.
	bool mesh_emulation_unavailable = false;
};

// size_stages: the stages a pipeline can require a subgroup size for (requiredSubgroupSizeStages,
// 0 without subgroupSizeControl). require_sizes: require the translated size where the device
// would otherwise pick one of several widths (--no-required-lane-widths turns it off).
// emulate_wave64 translates wave64 mesh shaders for 32-lane subgroups, which then must be
// required. A device with one subgroup size (min == max) needs no requirement, so its pipelines
// stay as they are.
constexpr GraphicsSubgroupPlan PlanGraphicsSubgroups(const SubgroupDevice& device,
                                                     uint32_t size_stages, bool require_sizes,
                                                     bool emulate_wave64) {
	GraphicsSubgroupPlan plan;
	plan.mesh_host_subgroup_size = device.default_size != 0u ? device.default_size : 32u;
	const bool choice            = device.min_size < device.max_size;
	const bool mesh_control      = choice && (size_stages & SubgroupStageMesh) != 0u;
	if (emulate_wave64 && plan.mesh_host_subgroup_size > 32u) {
		if (mesh_control && device.min_size <= 32u && device.max_size >= 32u) {
			plan.mesh_host_subgroup_size = 32;
			plan.mesh_emulated           = true;
			plan.required_stages |= SubgroupStageMesh;
			return plan;
		}
		plan.mesh_emulation_unavailable = true;
	}
	if (require_sizes && mesh_control && plan.mesh_host_subgroup_size >= device.min_size &&
	    plan.mesh_host_subgroup_size <= device.max_size) {
		plan.required_stages |= SubgroupStageMesh;
	}
	return plan;
}

// The subgroup size a graphics pipeline requires for a stage (stage bit) of wave_size lanes
// translated for host_subgroup_size, or 0 for none (the driver's choice).
constexpr uint32_t RequiredGraphicsSubgroupSize(const GraphicsSubgroupPlan& plan,
                                                const SubgroupDevice& device, uint32_t stage,
                                                uint32_t wave_size, uint32_t host_subgroup_size) {
	if ((plan.required_stages & stage) == 0u || wave_size == 0u || host_subgroup_size == 0u) {
		return 0;
	}
	const uint32_t size = wave_size < host_subgroup_size ? wave_size : host_subgroup_size;
	return size >= device.min_size && size <= device.max_size ? size : 0u;
}

// Which wave32 programs treat each group of 32 host lanes as a guest wave
// (Spirv::Profile::wave32_lane_groups): those of stages that may run in subgroups of more than 32
// lanes. Vertex, domain and pixel stages cannot require a width, so they may whenever the device
// has wider subgroups (AMD runs them 64 lanes wide); mesh and compute stages only where their
// width is not required. The emitted code works for any width, so a stage the driver runs 32 lanes
// wide after all is still correct.
struct Wave32LaneGroupPlan {
	bool graphics = false;
	bool mesh     = false;
	bool compute  = false;
	// The widest subgroup any stage may run in.
	uint32_t widest = 0;
};

constexpr Wave32LaneGroupPlan PlanWave32LaneGroups(const SubgroupDevice& device,
                                                   uint32_t              required_graphics_stages,
                                                   bool compute_size_control, bool enabled) {
	Wave32LaneGroupPlan plan;
	plan.widest = device.default_size > device.max_size ? device.default_size : device.max_size;
	if (!enabled || plan.widest <= 32u) {
		return plan;
	}
	plan.graphics = true;
	plan.mesh     = (required_graphics_stages & SubgroupStageMesh) == 0u;
	plan.compute  = !compute_size_control;
	return plan;
}

// The user's choice for the maximal reconvergence request (--maximal-reconvergence).
enum class MaximalReconvergenceRequest { Auto, On, Off };

// VkDriverId values of the drivers that compile shaders with AMD's LLPC.
inline constexpr uint32_t DriverIdAmdProprietary = 1; // VK_DRIVER_ID_AMD_PROPRIETARY
inline constexpr uint32_t DriverIdAmdOpenSource  = 2; // VK_DRIVER_ID_AMD_OPEN_SOURCE

struct MaximalReconvergenceDecision {
	bool        enabled = false;
	const char* reason  = "";
};

// Shaders request maximal reconvergence (SPV_KHR_maximal_reconvergence) only where the device
// supports it. AMD's LLPC compiler (AMD's proprietary driver and AMDVLK) crashed building our
// compute modules whenever they requested it (RX 9070 XT and RX 9060 XT, driver 26.11.1) and
// built them without the request, so Auto leaves reconvergence to LLPC drivers; every other
// driver gets the request. On and Off override Auto.
constexpr MaximalReconvergenceDecision
DecideMaximalReconvergence(bool uniform_control_flow, bool maximal_reconvergence,
                           uint32_t driver_id, MaximalReconvergenceRequest request) {
	if (!uniform_control_flow || !maximal_reconvergence) {
		return {false, "not supported by the device"};
	}
	switch (request) {
		case MaximalReconvergenceRequest::On: return {true, "on"};
		case MaximalReconvergenceRequest::Off: return {false, "off"};
		case MaximalReconvergenceRequest::Auto: break;
	}
	if (driver_id == DriverIdAmdProprietary || driver_id == DriverIdAmdOpenSource) {
		return {false, "auto: AMD LLPC driver"};
	}
	return {true, "auto"};
}

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_HOST_GPU_SUBGROUP_PLAN_H_ */
