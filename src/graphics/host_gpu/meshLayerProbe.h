#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_MESHLAYERPROBE_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_MESHLAYERPROBE_H_

#include "common/emulatorConfig.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

namespace Libs::Graphics {

// Where a mesh shader's Layer lands: a triangle written to layer 9 of a 16-layer target.
enum class MeshLayerProbeResult { FullRange, Wraps, Failed };

// Draws the probe on the queue (idle, nothing else submitted) and waits for it. The device must
// have mesh shaders, dynamic rendering and synchronization2 enabled.
[[nodiscard]] MeshLayerProbeResult ProbeMeshLayer(vk::PhysicalDevice physical_device,
                                                  vk::Device device, vk::Queue queue,
                                                  uint32_t queue_family);

struct MeshLayerWindowsDecision {
	bool        enabled = false;
	const char* reason  = "";
};

// --mesh-layer-windows: Auto probes AMD's drivers (vendor 0x1002) only; probe() runs at most once.
template <typename Probe>
[[nodiscard]] MeshLayerWindowsDecision DecideMeshLayerWindows(Config::MeshLayerWindows mode,
                                                              bool mesh_shaders, uint32_t vendor,
                                                              Probe&& probe) {
	if (!mesh_shaders) return {false, "no mesh shaders"};
	switch (mode) {
		case Config::MeshLayerWindows::On: return {true, "--mesh-layer-windows on"};
		case Config::MeshLayerWindows::Off: return {false, "--mesh-layer-windows off"};
		case Config::MeshLayerWindows::Auto: break;
	}
	if (vendor != 0x1002u) return {false, "not an AMD driver"};
	switch (probe()) {
		case MeshLayerProbeResult::Wraps: return {true, "probe: Layer 9 reached layer 1"};
		case MeshLayerProbeResult::FullRange: return {false, "probe: Layer 9 reached layer 9"};
		case MeshLayerProbeResult::Failed: break;
	}
	return {false, "probe failed"};
}

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_MESHLAYERPROBE_H_ */
