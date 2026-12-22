#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_VULKANCOMMON_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_VULKANCOMMON_H_

#define VK_NO_PROTOTYPES
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC    1
#define VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL 1
#define VULKAN_HPP_NO_CONSTRUCTORS
#define VULKAN_HPP_NO_EXCEPTIONS

#define VMA_STATIC_VULKAN_FUNCTIONS  0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1

#include "common/emulatorConfig.h"
#include "graphics/guest_gpu/gpu_defs.h"

#include <cstdint>
#include <fmt/format.h>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include <vulkan/vulkan.hpp>
#include <vulkan/vulkan_hash.hpp>

namespace Libs::Graphics {

vk::Format  VulkanFormat(Prospero::BufferFormat guest_format);
void        RequireVulkanSuccess(vk::Result result, const char* operation);
vk::ShaderModule CompileSPV(std::span<const uint32_t> code, vk::Device device);
vk::Pipeline     CreateComputePipeline(vk::Device device, std::span<const uint32_t> code,
                                       vk::PipelineLayout layout, const char* operation);

[[nodiscard]] constexpr bool IsHdrSwapchainFormat(vk::Format format) {
	switch (format) {
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32: return true;
		default: return false;
	}
}

// What a barrier to all later commands makes earlier writes visible to: every write and every
// device read except INDIRECT_COMMAND_READ. MEMORY_READ includes indirect-argument fetches, and
// waiting for those makes NVIDIA drivers drain much more: on an RTX 5080 a barrier between two
// dispatches costs 4.1 us with MEMORY_READ and 1.2 us with these reads. The only command that
// reads indirect arguments on the GPU, an indirect dispatch, records its own barrier for them.
inline constexpr vk::AccessFlags LaterAccess =
    vk::AccessFlagBits::eIndexRead | vk::AccessFlagBits::eVertexAttributeRead |
    vk::AccessFlagBits::eUniformRead | vk::AccessFlagBits::eInputAttachmentRead |
    vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eColorAttachmentRead |
    vk::AccessFlagBits::eDepthStencilAttachmentRead | vk::AccessFlagBits::eTransferRead |
    vk::AccessFlagBits::eMemoryWrite;
inline constexpr vk::AccessFlags2 LaterAccess2 =
    vk::AccessFlagBits2::eIndexRead | vk::AccessFlagBits2::eVertexAttributeRead |
    vk::AccessFlagBits2::eUniformRead | vk::AccessFlagBits2::eInputAttachmentRead |
    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eColorAttachmentRead |
    vk::AccessFlagBits2::eDepthStencilAttachmentRead | vk::AccessFlagBits2::eTransferRead |
    vk::AccessFlagBits2::eMemoryWrite;

template <typename Handle, typename... Args>
void SetVulkanObjectNameF(vk::Device device, Handle handle, fmt::format_string<Args...> format,
                          Args&&... args) {
	if (!Config::GraphicsDebugDumpEnabled() || device == nullptr || handle == nullptr ||
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkSetDebugUtilsObjectNameEXT == nullptr) {
		return;
	}

	const auto                      name = fmt::format(format, std::forward<Args>(args)...);
	vk::DebugUtilsObjectNameInfoEXT info {};
	info.objectType   = Handle::objectType;
	info.objectHandle = static_cast<uint64_t>(
	    reinterpret_cast<uintptr_t>(static_cast<typename Handle::CType>(handle)));
	info.pObjectName = name.c_str();
	(void)device.setDebugUtilsObjectNameEXT(&info);
}

template <typename T, typename Enumerator>
[[nodiscard]] std::vector<T> EnumerateVulkan(const char* operation, Enumerator&& enumerate) {
	for (;;) {
		uint32_t count = 0;
		RequireVulkanSuccess(enumerate(&count, nullptr), operation);
		if (count == 0) {
			return {};
		}

		std::vector<T> values(count);
		const auto     result = enumerate(&count, values.data());
		if (result == vk::Result::eSuccess) {
			values.resize(count);
			return values;
		}
		if (result != vk::Result::eIncomplete) {
			RequireVulkanSuccess(result, operation);
		}
	}
}

// Whether shaders can convert floats to halves in the 16-bit nearest-even rounding mode, with
// subnormal halves, infinities and NaNs kept (Spirv::Profile::native_half_rte). A device whose
// 16-bit modes are not independent of the 32-bit ones is left out: modules keep the default modes
// for 32-bit floats.
inline bool SupportsHalfRte(bool                                             shader_float16,
                            const vk::PhysicalDeviceFloatControlsProperties& controls) {
	return shader_float16 && controls.shaderRoundingModeRTEFloat16 == VK_TRUE &&
	       controls.shaderDenormPreserveFloat16 == VK_TRUE &&
	       controls.shaderSignedZeroInfNanPreserveFloat16 == VK_TRUE &&
	       controls.roundingModeIndependence != vk::ShaderFloatControlsIndependence::eNone &&
	       controls.denormBehaviorIndependence != vk::ShaderFloatControlsIndependence::eNone;
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_VULKANCOMMON_H_
