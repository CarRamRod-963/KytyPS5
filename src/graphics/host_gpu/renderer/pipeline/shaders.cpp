#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "gpu_blit_shaders/gpu_mesh_indirect_spv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/deviceDiagnostics.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/subgroupPlan.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

// IDK: maybe we can remove it?
constexpr uint8_t kTemporaryVertexAttribFormat113 =
    static_cast<uint8_t>(Prospero::VertexAttribFormat::k16_16SInt);
constexpr uint32_t kTemporaryPs5BufferFormat121 = 121u;

static bool NarrowInputFormat(vk::Format& format, uint32_t& size, uint32_t used_components) {
	if (used_components == 0 || used_components >= size) {
		return false;
	}

	switch (format) {
		case vk::Format::eR32G32B32A32Sfloat:
			switch (used_components) {
				case 1: format = vk::Format::eR32Sfloat; break;
				case 2: format = vk::Format::eR32G32Sfloat; break;
				case 3: format = vk::Format::eR32G32B32Sfloat; break;
				default: return false;
			}
			size = used_components;
			return true;
		case vk::Format::eR32G32B32Sfloat:
			switch (used_components) {
				case 1: format = vk::Format::eR32Sfloat; break;
				case 2: format = vk::Format::eR32G32Sfloat; break;
				default: return false;
			}
			size = used_components;
			return true;
		case vk::Format::eR16G16B16A16Sfloat:
			switch (used_components) {
				case 1: format = vk::Format::eR16Sfloat; break;
				case 2: format = vk::Format::eR16G16Sfloat; break;
				default: return false;
			}
			size = used_components;
			return true;
		case vk::Format::eR8G8B8A8Unorm:
			switch (used_components) {
				case 1: format = vk::Format::eR8Unorm; break;
				case 2: format = vk::Format::eR8G8Unorm; break;
				default: return false;
			}
			size = used_components;
			return true;
		case vk::Format::eR8G8B8A8Snorm:
			if (used_components != 2) {
				return false;
			}
			format = vk::Format::eR8G8Snorm;
			size   = 2;
			return true;
		case vk::Format::eR8G8B8A8Uint:
			switch (used_components) {
				case 1: format = vk::Format::eR8Uint; break;
				case 2: format = vk::Format::eR8G8Uint; break;
				default: return false;
			}
			size = used_components;
			return true;
		default: break;
	}

	return false;
}

static void GetInputFormat(const ShaderBufferResource& res, vk::Format& format, uint32_t& size,
                           uint32_t used_components) {
	const auto fmt        = res.Format();
	const auto raw_format = res.RawFormat();
	if (raw_format == kTemporaryVertexAttribFormat113) {
		static bool logged_113 = false;
		if (!logged_113) {
			LOGF("InputFormat: temporary: accepting invalid PS5 buffer format 113 as "
			     "vk::Format::eR32G32B32A32Sfloat\n");
			logged_113 = true;
		}
		format = vk::Format::eR32G32B32A32Sfloat;
		size   = 4;
		if (NarrowInputFormat(format, size, used_components)) {
			LOGF("InputFormat: narrowing fmt=%u to %s for used_components=%u\n", raw_format,
			     vk::to_string(format).c_str(), used_components);
		}
		return;
	}
	if (raw_format == kTemporaryPs5BufferFormat121) {
		static bool logged_121 = false;
		if (!logged_121) {
			LOGF("InputFormat: accepting PS5 buffer format 121 as vk::Format::eR16G16Sfloat\n");
			logged_121 = true;
		}
		format = vk::Format::eR16G16Sfloat;
		size   = 2;
		return;
	}

	format = VulkanFormat(fmt);
	size   = ShaderRecompiler::Format::GetFormatInfo(fmt).component_count;
	if (format == vk::Format::eUndefined || size == 0) {
		EXIT("unknown vertex format: fmt = %u\n", raw_format);
	}

	if (NarrowInputFormat(format, size, used_components)) {
		static std::atomic<uint64_t> log_count = 0;
		auto                         log_id    = log_count.fetch_add(1);
		if (log_id < 32) {
			LOGF("VertexInput: narrowed vertex format to %" PRIu32
			     " component(s) for shader fetch\n",
			     used_components);
		}
	}
}

static vk::BlendFactor GetBlendFactor(uint32_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return vk::BlendFactor::eZero;
		case Prospero::BlendFactor::kOne: return vk::BlendFactor::eOne;
		case Prospero::BlendFactor::kSrcColor: return vk::BlendFactor::eSrcColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
		case Prospero::BlendFactor::kSrcAlpha: return vk::BlendFactor::eSrcAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
		case Prospero::BlendFactor::kDstAlpha: return vk::BlendFactor::eDstAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return vk::BlendFactor::eOneMinusDstAlpha;
		case Prospero::BlendFactor::kDstColor: return vk::BlendFactor::eDstColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return vk::BlendFactor::eOneMinusDstColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return vk::BlendFactor::eSrcAlphaSaturate;
		case Prospero::BlendFactor::kConstantColor: return vk::BlendFactor::eConstantColor;
		case Prospero::BlendFactor::kOneMinusConstantColor:
			return vk::BlendFactor::eOneMinusConstantColor;
		case Prospero::BlendFactor::kSrc1Color: return vk::BlendFactor::eSrc1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return vk::BlendFactor::eOneMinusSrc1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return vk::BlendFactor::eSrc1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return vk::BlendFactor::eOneMinusSrc1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return vk::BlendFactor::eConstantAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha:
			return vk::BlendFactor::eOneMinusConstantAlpha;
		default: EXIT("unknown factor: %u\n", factor);
	}
	return vk::BlendFactor::eZero;
}

static vk::BlendOp GetBlendOp(uint32_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return vk::BlendOp::eAdd;
		case Prospero::BlendOp::kSubtract: return vk::BlendOp::eSubtract;
		case Prospero::BlendOp::kMin: return vk::BlendOp::eMin;
		case Prospero::BlendOp::kMax: return vk::BlendOp::eMax;
		case Prospero::BlendOp::kReverseSubtract: return vk::BlendOp::eReverseSubtract;
		default: EXIT("unknown op: %u\n", op);
	}
	return vk::BlendOp::eAdd;
}

static void AddLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                              const ShaderRecompiler::IR::CompiledShaderInfo& program,
                              vk::ShaderStageFlagBits              stage) {
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind = static_cast<ShaderRecompiler::IR::DescriptorBindingKind>(index);
		descriptor_bindings.push_back(
		    {ShaderRecompiler::IR::NativeBinding(program.stage, kind), NativeDescriptorType(kind),
		     program.bindings.descriptor_counts[index], stage, nullptr});
	}
}

static bool UsesBindlessImages(const ShaderRecompiler::IR::CompiledShaderInfo& program) {
	return std::ranges::any_of(program.info.images, &ShaderRecompiler::IR::ImageResource::bindless);
}

// The set layouts of a pipeline layout: the program's own set, the resident image heap
// (IR::ImageHeapSet) if a stage uses it and, for bindless images, the renderer's table
// (IR::BindlessDescriptorSet, after the heap set, which a bindless layout always declares).
static uint32_t SetLayouts(const GraphicContext& graphics, const PipelineCache::Pipeline& pipeline,
                           bool bindless, std::array<vk::DescriptorSetLayout, 3>& layouts) {
	layouts = {pipeline.descriptor_set_layout, graphics.image_heap_layout,
	           graphics.bindless_set_layout};
	if (bindless &&
	    (graphics.bindless_set_layout == nullptr || graphics.image_heap_layout == nullptr)) {
		EXIT("bindless images need descriptor indexing with update-after-bind sampled images\n");
	}
	return bindless ? 3u : pipeline.uses_image_heap ? 2u : 1u;
}

static void CreateDescriptorLayout(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                                   std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	uint64_t descriptor_count = 0;
	uint64_t storage_buffers = 0;
	uint64_t samplers = 0;
	std::array<uint64_t, 32> stage_buffers {}, stage_resources {}, stage_samplers {};
	for (const auto& binding: bindings) {
		descriptor_count += binding.descriptorCount;
		const bool storage = binding.descriptorType == vk::DescriptorType::eStorageBuffer;
		const bool sampler = binding.descriptorType == vk::DescriptorType::eSampler;
		if (storage) storage_buffers += binding.descriptorCount;
		if (sampler) samplers += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u) {
			const auto stage = std::countr_zero(stages);
			if (storage) stage_buffers[stage] += binding.descriptorCount;
			if (sampler) stage_samplers[stage] += binding.descriptorCount;
			else
				stage_resources[stage] += binding.descriptorCount;
			if (stage_buffers[stage] > limits.maxPerStageDescriptorStorageBuffers ||
			    stage_resources[stage] > limits.maxPerStageResources ||
			    stage_samplers[stage] > limits.maxPerStageDescriptorSamplers) {
				EXIT("native descriptor stage %u exceeds device limits: buffers=%" PRIu64
				     "/%u resources=%" PRIu64 "/%u samplers=%" PRIu64 "/%u\n", stage, stage_buffers[stage],
				     limits.maxPerStageDescriptorStorageBuffers, stage_resources[stage], limits.maxPerStageResources,
				     stage_samplers[stage], limits.maxPerStageDescriptorSamplers);
			}
		}
	}
	if (storage_buffers > limits.maxDescriptorSetStorageBuffers) {
		EXIT("native storage-buffer descriptors exceed device limit: %" PRIu64 "/%u\n",
		     storage_buffers, limits.maxDescriptorSetStorageBuffers);
	}
	if (samplers > limits.maxDescriptorSetSamplers) {
		EXIT("native sampler descriptors exceed device limit: %" PRIu64 "/%u\n",
		     samplers, limits.maxDescriptorSetSamplers);
	}
	pipeline.uses_push_descriptors = descriptor_count <= graphics.max_push_descriptors;

	vk::DescriptorSetLayoutCreateInfo create {};
	create.flags        = pipeline.uses_push_descriptors
	                          ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                          : vk::DescriptorSetLayoutCreateFlags {};
	create.bindingCount = static_cast<uint32_t>(bindings.size());
	create.pBindings    = bindings.data();
	EXIT_IF(graphics.device.createDescriptorSetLayout(
	            &create, nullptr, &pipeline.descriptor_set_layout) != vk::Result::eSuccess);
}

// Everything a graphics pipeline's create info points at, so that the info stays valid for a
// background build after CreatePipelineInternal returns. Heap-allocated and never moved.
struct GraphicsPipelineInputs {
	explicit GraphicsPipelineInputs(vk::Device device): device(device) {}
	~GraphicsPipelineInputs() {
		if (tess_control_shader_module != nullptr) {
			device.destroyShaderModule(tess_control_shader_module, nullptr);
		}
		if (tess_eval_shader_module != nullptr) {
			device.destroyShaderModule(tess_eval_shader_module, nullptr);
		}
		if (task_shader_module != nullptr) {
			device.destroyShaderModule(task_shader_module, nullptr);
		}
	}
	KYTY_CLASS_NO_COPY(GraphicsPipelineInputs);

	vk::Device                                        device;
	vk::ShaderModule                                  tess_control_shader_module = nullptr;
	vk::ShaderModule                                  tess_eval_shader_module    = nullptr;
	// Indirect mesh draw: reads the records and launches the groups (gpu_mesh_indirect.task).
	vk::ShaderModule                                  task_shader_module = nullptr;
	vk::PipelineShaderStageCreateInfo                 shader_stages[4] {};
	// The subgroup size a stage requires (GraphicsSubgroupPlan), chained into its stage info.
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo stage_subgroup_sizes[4] {};
	vk::VertexInputAttributeDescription               input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription                 input_desc[ShaderVertexInputInfo::RES_MAX] {};
	vk::PipelineVertexInputStateCreateInfo            vertex_input_info {};
	vk::PipelineInputAssemblyStateCreateInfo          input_assembly {};
	vk::PipelineViewportDepthClipControlCreateInfoEXT depth_clip_control {};
	vk::PipelineViewportStateCreateInfo               viewport_state {};
	vk::PipelineRasterizationDepthClipStateCreateInfoEXT       clip_ext {};
	vk::PipelineRasterizationStateCreateInfo                   rasterizer {};
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	vk::PipelineMultisampleStateCreateInfo                     multisampling {};
	vk::PipelineColorBlendAttachmentState   color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] {};
	vk::Bool32                              color_write_enable[RENDER_COLOR_ATTACHMENTS_MAX] {};
	vk::PipelineColorWriteCreateInfoEXT     color_write {};
	vk::PipelineColorBlendStateCreateInfo   color_blending {};
	vk::PipelineDepthStencilStateCreateInfo depth_stencil_info {};
	std::vector<vk::DynamicState>           dynamic_states;
	vk::PipelineDynamicStateCreateInfo      dynamic_state {};
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::PipelineRenderingCreateInfo                      rendering_info {};
	vk::PipelineTessellationStateCreateInfo              tessellation_state {};
	vk::GraphicsPipelineCreateInfo                       info {};
	// The guest stages whose lane widths a built pipeline reports (--log-pipeline-executables).
	std::vector<DeviceDiagnostics::StageLanes> lanes;
};

struct ComputePipelineInputs {
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_size {};
	vk::ComputePipelineCreateInfo                         info {};
	std::vector<DeviceDiagnostics::StageLanes>            lanes;
};

static vk::Result CreateVulkanPipeline(vk::Device device, vk::PipelineCache cache,
                                       const vk::GraphicsPipelineCreateInfo& info,
                                       vk::Pipeline&                         pipeline) {
	return device.createGraphicsPipelines(cache, 1, &info, nullptr, &pipeline);
}

static vk::Result CreateVulkanPipeline(vk::Device device, vk::PipelineCache cache,
                                       const vk::ComputePipelineCreateInfo& info,
                                       vk::Pipeline&                        pipeline) {
	return device.createComputePipelines(cache, 1, &info, nullptr, &pipeline);
}

// Logs the lane width (subgroup size) the driver gave each guest stage of `pipeline`, once per
// distinct case (DeviceDiagnostics::LaneReport). Needs VK_KHR_pipeline_executable_properties.
static void ReportPipelineLanes(vk::Device device, vk::Pipeline pipeline,
                                std::span<const DeviceDiagnostics::StageLanes> lanes,
                                const char*                                    build) {
	const vk::PipelineInfoKHR info {.pipeline = pipeline};
	uint32_t                  count = 0;
	auto result = device.getPipelineExecutablePropertiesKHR(&info, &count, nullptr);
	if (result != vk::Result::eSuccess || count == 0) {
		return;
	}
	std::vector<vk::PipelineExecutablePropertiesKHR> executables(count);
	result = device.getPipelineExecutablePropertiesKHR(&info, &count, executables.data());
	if (result != vk::Result::eSuccess && result != vk::Result::eIncomplete) {
		return;
	}
	executables.resize(count);
	for (auto stage: lanes) {
		for (const auto& executable: executables) {
			if ((static_cast<uint32_t>(executable.stages) & stage.stage) == 0u) {
				continue;
			}
			stage.host_lanes = executable.subgroupSize;
			if (auto line = DeviceDiagnostics::Lanes().Record(stage, build)) {
				LOGF("%s\n", line->c_str());
			}
			break;
		}
	}
}

// Creates the pipeline described by `inputs` with `flags` added and logs how long it took.
template <typename Inputs>
static vk::Result BuildPipeline(vk::Device device, vk::PipelineCache cache, Inputs& inputs,
                                vk::PipelineCreateFlags flags, const char* mode,
                                vk::Pipeline& pipeline) {
	constexpr bool graphics = std::is_same_v<Inputs, GraphicsPipelineInputs>;
	const auto     base     = inputs.info.flags;
	inputs.info.flags |= flags;
	const auto start  = std::chrono::steady_clock::now();
	const auto result = CreateVulkanPipeline(device, cache, inputs.info, pipeline);
	const auto ms =
	    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	inputs.info.flags = base;
	// A cache probe that misses is not a build.
	if (result != vk::Result::ePipelineCompileRequired) {
		LOGF("PipelineTrace: vkCreate%sPipelines done result=%s pipeline=%p mode=%s ms=%.1f\n",
		     graphics ? "Graphics" : "Compute", vk::to_string(result).c_str(),
		     static_cast<void*>(pipeline), mode, ms);
	}
	if (result == vk::Result::eSuccess && pipeline != nullptr && !inputs.lanes.empty()) {
		ReportPipelineLanes(device, pipeline, inputs.lanes, mode);
	}
	return result;
}

// A pipeline build the driver refused ends the run naming the driver's result, so a log from
// another GPU says why.
template <typename Inputs>
static void RequireBuiltPipeline(vk::Result result, const PipelineCache::Pipeline& pipeline,
                                 const char* mode) {
	constexpr bool graphics = std::is_same_v<Inputs, GraphicsPipelineInputs>;
	if (result != vk::Result::eSuccess || pipeline.pipeline == nullptr) {
		EXIT("vkCreate%sPipelines (%s) failed: %s\n", graphics ? "Graphics" : "Compute", mode,
		     vk::to_string(result).c_str());
	}
}

// Creates pipeline.pipeline from `inputs` (see PipelineBuildMode). Unless the build is
// Optimized or Precompile, a pipeline the driver cache cannot provide is not optimized on the
// calling thread: UnoptimizedFirst creates it without optimization, which some drivers do orders
// of magnitude faster, Background leaves pipeline.pipeline null, and the returned job builds the
// optimized pipeline through the driver cache. Unoptimized pipelines stay out of the driver
// cache: it is persisted, and the optimized build supersedes them. `from_driver_cache` tells
// whether the driver cache provided the pipeline. A Precompile build stops after a cache probe
// that missed once `cancel` is set and leaves pipeline.pipeline null: a driver call cannot be
// interrupted, but the build behind the probe is the long one.
template <typename Inputs>
static PipelineCompileQueue::Job CreatePipelineHandle(
    GraphicContext& graphics, PipelineCache::Pipeline& pipeline, std::unique_ptr<Inputs> inputs,
    vk::PipelineCache driver_cache, PipelineBuildMode mode, bool* from_driver_cache,
    const std::atomic<bool>* cancel, std::shared_ptr<DriverCacheHistory> history,
    uint64_t fingerprint, const PreviousDriverCache& previous, bool* from_previous) {
	EXIT_IF(pipeline.pipeline != nullptr);
	const auto device = graphics.device;
	vk::Result result = vk::Result::eSuccess;
	if (from_driver_cache != nullptr) {
		*from_driver_cache = false;
	}
	if (from_previous != nullptr) {
		*from_previous = false;
	}
	const bool precompile =
	    mode == PipelineBuildMode::Precompile || mode == PipelineBuildMode::RebuildStale;
	if (mode == PipelineBuildMode::Unoptimized) {
		result = BuildPipeline(device, nullptr, *inputs,
		                       vk::PipelineCreateFlagBits::eDisableOptimization, "unoptimized-only",
		                       pipeline.pipeline);
		RequireBuiltPipeline<Inputs>(result, pipeline, "unoptimized-only");
		return {};
	}
	if (driver_cache == nullptr) {
		history = nullptr;
	}
	// A cache being replaced serves what it still provides; a Precompile build fills the new one.
	if (previous.cache != nullptr && mode != PipelineBuildMode::Precompile &&
	    graphics.pipeline_creation_cache_control_enabled) {
		result = BuildPipeline(device, previous.cache, *inputs,
		                       vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
		                       "previous-cached", pipeline.pipeline);
		if (result == vk::Result::eSuccess) {
			EXIT_NOT_IMPLEMENTED(pipeline.pipeline == nullptr);
			if (from_driver_cache != nullptr) {
				*from_driver_cache = true;
			}
			if (from_previous != nullptr) {
				*from_previous = true;
			}
			return {};
		}
		EXIT_NOT_IMPLEMENTED(result != vk::Result::ePipelineCompileRequired);
		pipeline.pipeline = nullptr;
		if (previous.history != nullptr && previous.history->Missed(fingerprint)) {
			LOGF("PipelineCache: the driver cache was given %s pipeline %016" PRIx64
			     " before and no longer provides it (a stale entry)\n",
			     std::is_same_v<Inputs, GraphicsPipelineInputs> ? "graphics" : "compute",
			     fingerprint);
		}
	}
	// Probed in every other mode: a hit is the whole build, and the outcome is reported.
	if (driver_cache != nullptr && graphics.pipeline_creation_cache_control_enabled) {
		result =
		    BuildPipeline(device, driver_cache, *inputs,
		                  vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired,
		                  precompile ? "precompile-cached" : "optimized-cached", pipeline.pipeline);
		if (result == vk::Result::eSuccess) {
			EXIT_NOT_IMPLEMENTED(pipeline.pipeline == nullptr);
			if (from_driver_cache != nullptr) {
				*from_driver_cache = true;
			}
			if (history != nullptr) {
				history->Built(fingerprint);
			}
			return {};
		}
		EXIT_NOT_IMPLEMENTED(result != vk::Result::ePipelineCompileRequired);
		pipeline.pipeline = nullptr;
		if (history != nullptr && history->Missed(fingerprint)) {
			LOGF("PipelineCache: the driver cache was given %s pipeline %016" PRIx64
			     " before and no longer provides it (a stale entry)\n",
			     std::is_same_v<Inputs, GraphicsPipelineInputs> ? "graphics" : "compute",
			     fingerprint);
		}
	}
	if (precompile && cancel != nullptr && cancel->load()) {
		return {};
	}
	if (mode == PipelineBuildMode::Optimized || precompile) {
		result = BuildPipeline(device, driver_cache, *inputs, {},
		                       precompile ? "precompile" : "optimized", pipeline.pipeline);
		RequireBuiltPipeline<Inputs>(result, pipeline, precompile ? "precompile" : "optimized");
		if (history != nullptr) {
			history->Built(fingerprint);
		}
		return {};
	}
	if (mode == PipelineBuildMode::UnoptimizedFirst) {
		result = BuildPipeline(device, nullptr, *inputs,
		                       vk::PipelineCreateFlagBits::eDisableOptimization, "unoptimized",
		                       pipeline.pipeline);
		RequireBuiltPipeline<Inputs>(result, pipeline, "unoptimized");
	}
	return [device, driver_cache, inputs = std::move(inputs), history = std::move(history),
	        fingerprint]() -> uint64_t {
		vk::Pipeline optimized = nullptr;
		const auto   result =
		    BuildPipeline(device, driver_cache, *inputs, {}, "optimized-background", optimized);
		if (result != vk::Result::eSuccess) {
			if (optimized != nullptr) {
				device.destroyPipeline(optimized, nullptr);
			}
			return 0;
		}
		if (history != nullptr) {
			history->Built(fingerprint);
		}
		return PipelineCompileHandle(optimized);
	};
}

// A pipeline layout as a fingerprint sees it: the bindings of descriptor set 0, the number of
// set layouts (the bindless and heap sets are fixed) and the push constant stages.
static uint64_t LayoutFingerprint(std::span<const vk::DescriptorSetLayoutBinding> bindings,
                                  uint32_t set_layout_count, vk::ShaderStageFlags push_stages) {
	std::vector<uint64_t> words;
	words.reserve(bindings.size() * 2 + 2);
	for (const auto& binding: bindings) {
		words.push_back(uint64_t {binding.binding} |
		                uint64_t {static_cast<uint32_t>(binding.descriptorType)} << 32u);
		words.push_back(uint64_t {binding.descriptorCount} |
		                uint64_t {static_cast<uint32_t>(binding.stageFlags)} << 32u |
		                uint64_t {binding.pImmutableSamplers != nullptr} << 63u);
	}
	words.push_back(set_layout_count);
	words.push_back(static_cast<uint32_t>(push_stages));
	return XXH3_64bits(words.data(), words.size() * sizeof(uint64_t));
}

// Identifies a graphics pipeline's create info across sessions (DriverCacheHistory): the
// record of its fixed-function state with the stages' SPIR-V in place of their records, the
// vertex attribute formats, the generated rect-list stages and the layout. Zero when a stage's
// SPIR-V is unknown.
static uint64_t GraphicsFingerprint(const GraphicsPipelineInputs&   inputs,
                                    const PipelineRenderingState&   rendering,
                                    const PipelineVertexInputState& vertex_input,
                                    const DrawRenderState&          state,
                                    const PipelineStaticParameters& static_params,
                                    uint64_t rect_list_spirv, uint64_t layout) {
	GraphicsPipelineRecord record;
	const auto             stages = state.VertexStages();
	record.vertex_stage_count     = static_cast<uint32_t>(stages.size());
	for (size_t i = 0; i < stages.size(); i++) {
		record.vertex_stages[i] = stages[i].stage.handle->spirv_hash;
		if (record.vertex_stages[i] == 0) {
			return 0;
		}
	}
	if (state.ps_active) {
		record.pixel_stage = state.ps_input_info.stage.handle->spirv_hash;
		if (record.pixel_stage == 0) {
			return 0;
		}
	}
	record.rendering     = rendering;
	record.vertex_input  = vertex_input;
	record.static_params = static_params;
	std::vector<uint64_t> words {record.Key(), rect_list_spirv, layout,
	                             inputs.tessellation_state.patchControlPoints};
	for (uint32_t i = 0; i < inputs.vertex_input_info.vertexAttributeDescriptionCount; i++) {
		words.push_back(static_cast<uint32_t>(inputs.input_attr[i].format));
	}
	// Required subgroup sizes are part of the create info; pipelines without one keep their
	// fingerprint.
	for (uint32_t i = 0; i < std::size(inputs.stage_subgroup_sizes); i++) {
		if (const auto size = inputs.stage_subgroup_sizes[i].requiredSubgroupSize; size != 0u) {
			words.push_back((uint64_t {i} << 32u) | size);
		}
	}
	return XXH3_64bits(words.data(), words.size() * sizeof(uint64_t));
}

// The stage tag of `stage` in PipelineTrace lines.
static const char* TraceStageName(ShaderType stage) {
	switch (stage) {
		case ShaderType::Compute: return "CS";
		case ShaderType::Vertex: return "VS";
		case ShaderType::Local: return "LS";
		case ShaderType::TessellationControl: return "HS";
		case ShaderType::TessellationEvaluation: return "TES";
		case ShaderType::Mesh: return "MS";
		case ShaderType::Pixel: return "PS";
		default: return "unknown";
	}
}

// Appends " <stage>=<guest shader hash>" to `out` (size `size`, kept terminated); a driver that
// crashes inside a pipeline build is identified by the begin line's hashes.
static void AppendTraceStage(char* out, size_t size, const ShaderStageRuntime& stage) {
	if (stage.program == nullptr) {
		return;
	}
	const size_t used = std::strlen(out);
	if (used + 1 >= size) {
		return;
	}
	std::snprintf(out + used, size - used, " %s=%016" PRIx64, TraceStageName(stage.program->stage),
	              stage.program->shader_hash);
}

// Identifies a compute pipeline's create info across sessions (see GraphicsFingerprint).
static uint64_t ComputeFingerprint(const ComputePipelineInputs& inputs, uint64_t spirv_hash,
                                   uint64_t layout) {
	if (spirv_hash == 0) {
		return 0;
	}
	const std::array<uint64_t, 4> words {
	    spirv_hash, layout, static_cast<uint32_t>(inputs.info.flags),
	    inputs.info.stage.pNext != nullptr ? inputs.subgroup_size.requiredSubgroupSize : 0u};
	return XXH3_64bits(words.data(), sizeof(words));
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
PipelineCompileQueue::Job CreatePipelineInternal(
    GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
    const PipelineRenderingState& rendering, const PipelineVertexInputState& vertex_input,
    const DrawRenderState& state, const PipelineStaticParameters& static_params,
    vk::PipelineCache driver_cache, PipelineBuildMode mode, bool* from_driver_cache,
    const std::atomic<bool>* cancel, std::shared_ptr<DriverCacheHistory> history,
    const PreviousDriverCache& previous, bool* from_previous) {
	const auto  vertex_info    = state.VertexStages();
	const auto& vs_input_info  = vertex_info.front();
	const auto* ps_input_info  = state.ps_active ? &state.ps_input_info : nullptr;
	const auto& vertex_program = *vs_input_info.stage.handle;
	const auto* pixel_program  = state.ps_input_info.stage.handle;
	const bool  tessellation   = vertex_info.size() == 3;
	const bool ps_active = state.ps_active;
	const bool with_depth = rendering.depth_format != vk::Format::eUndefined ||
	                        rendering.stencil_format != vk::Format::eUndefined;
	const bool mesh = vs_input_info.stage.program->stage == ShaderType::Mesh;
	EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
	const bool rect_list =
	    !mesh && !tessellation && static_params.topology == vk::PrimitiveTopology::ePatchList;

	auto  inputs                     = std::make_unique<GraphicsPipelineInputs>(graphics.device);
	auto& tess_control_shader_module = inputs->tess_control_shader_module;
	auto& tess_eval_shader_module    = inputs->tess_eval_shader_module;

	uint64_t rect_list_spirv = 0;
	if (rect_list) {
		const auto shaders = BuildRectListShaders(vs_input_info, ps_input_info);
		rect_list_spirv =
		    XXH3_64bits(shaders.control.data(), shaders.control.size() * sizeof(uint32_t)) ^
		    (XXH3_64bits(shaders.evaluation.data(), shaders.evaluation.size() * sizeof(uint32_t)) *
		     3u);
		tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
		if (graphics_debug_dump_enabled()) {
			LOGF("PipelineTrace: vkCreateShaderModule RectList TCS done module=%p\n",
			     static_cast<void*>(tess_control_shader_module));
		}

		tess_eval_shader_module = CompileSPV(shaders.evaluation, graphics.device);
		if (graphics_debug_dump_enabled()) {
			LOGF("PipelineTrace: vkCreateShaderModule RectList TES done module=%p\n",
			     static_cast<void*>(tess_eval_shader_module));
		}
	}

	EXIT_NOT_IMPLEMENTED(
	    rect_list && (tess_control_shader_module == nullptr || tess_eval_shader_module == nullptr));
	if (mesh && vs_input_info.indirect_draw) {
		inputs->task_shader_module = CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device);
	}

	auto&    shader_stages      = inputs->shader_stages;
	uint32_t shader_stage_count = 0;
	// A mesh stage runs each guest wave in min(wave, host subgroup) invocations of one host
	// subgroup and requires that size where the device could pick another; the other stages
	// assume no width.
	std::array<uint32_t, 3> required_sizes {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		const auto& stage   = vertex_info[i];
		const auto  native  = NativeShaderStage(stage.logical_stage);
		const bool  is_mesh = stage.logical_stage == ShaderType::Mesh;
		required_sizes[i] =
		    is_mesh ? RequiredGraphicsSubgroupSize(
		                  {.required_stages = graphics.graphics_required_subgroup_stages},
		                  {.min_size = graphics.min_subgroup_size,
		                   .max_size = graphics.max_subgroup_size},
		                  static_cast<uint32_t>(native), stage.stage.program->wave_size,
		                  stage.mesh.host_subgroup_size)
		            : 0u;
		const void* next = nullptr;
		if (required_sizes[i] != 0u) {
			inputs->stage_subgroup_sizes[shader_stage_count].requiredSubgroupSize =
			    required_sizes[i];
			next = &inputs->stage_subgroup_sizes[shader_stage_count];
		}
		shader_stages[shader_stage_count++] = {
		    .pNext = next, .stage = native, .module = stage.stage.handle->module, .pName = "main"};
	}
	if (graphics.pipeline_executable_info_enabled) {
		for (uint32_t i = 0; i < vertex_info.size(); i++) {
			const auto& stage   = vertex_info[i];
			const auto& program = *stage.stage.program;
			const bool  is_mesh = stage.logical_stage == ShaderType::Mesh;
			inputs->lanes.push_back(
			    {.stage       = static_cast<uint32_t>(NativeShaderStage(stage.logical_stage)),
			     .shader_hash = program.shader_hash,
			     .guest_wave  = program.wave_size,
			     .translated_for =
			         is_mesh ? std::min(stage.mesh.host_subgroup_size, program.wave_size) : 0u,
			     .required   = required_sizes[i],
			     .device_min = graphics.min_subgroup_size,
			     .device_max = graphics.max_subgroup_size});
		}
		if (ps_active) {
			const auto& program = *ps_input_info->stage.program;
			inputs->lanes.push_back({.stage       = DeviceDiagnostics::StageFragment,
			                         .shader_hash = program.shader_hash,
			                         .guest_wave  = program.wave_size,
			                         .device_min  = graphics.min_subgroup_size,
			                         .device_max  = graphics.max_subgroup_size});
		}
	}
	if (inputs->task_shader_module) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
		                                       .module = inputs->task_shader_module,
		                                       .pName  = "main"};
	}
	if (rect_list) {
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationControl,
		                                       .module = tess_control_shader_module,
		                                       .pName  = "main"};
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
		                                       .module = tess_eval_shader_module,
		                                       .pName  = "main"};
	}
	if (ps_active) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eFragment,
		                                       .module = pixel_program->module,
		                                       .pName  = "main"};
	}

	auto& input_attr = inputs->input_attr;
	auto& input_desc = inputs->input_desc;

	for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
		input_desc[binding].binding   = binding;
		input_desc[binding].stride    = vertex_input.bindings[binding].stride;
		input_desc[binding].inputRate = vertex_input.bindings[binding].instance
		                                    ? vk::VertexInputRate::eInstance
		                                    : vk::VertexInputRate::eVertex;
	}
	for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
		input_attr[index].binding  = vertex_input.attributes[index].binding;
		input_attr[index].location = index;
		input_attr[index].offset   = vertex_input.attributes[index].offset;

		uint32_t   attr_size     = 4;
		const auto registers_num = vs_input_info.resources_dst[index].registers_num;
		const auto compiled_components =
		    vs_input_info.stage.program->info.vertex_fetch_components[index];
		const auto used_components =
		    compiled_components > 0 ? static_cast<int>(compiled_components) : registers_num;
		GetInputFormat(vs_input_info.resources[index], input_attr[index].format, attr_size,
		               static_cast<uint32_t>(used_components));

		if (graphics_debug_dump_enabled()) {
			static std::atomic_uint log_count = 0;
			const auto              log_id    = log_count.fetch_add(1, std::memory_order_relaxed);
			if (log_id < 128) {
				LOGF("VertexInputState[%u]: attr=%u binding=%u offset=%u stride=%u fmt=%d "
				     "src_fmt=%u dst=v%u regs=%u"
				     " fetched_components=%u attr_size=%u swizzle=%u,%u,%u,%u\n",
				     log_id, index, input_attr[index].binding, input_attr[index].offset,
				     input_desc[input_attr[index].binding].stride,
				     static_cast<int>(input_attr[index].format),
				     static_cast<uint32_t>(vs_input_info.resources[index].Format()),
				     static_cast<uint32_t>(vs_input_info.resources_dst[index].register_start),
				     static_cast<uint32_t>(registers_num), static_cast<uint32_t>(used_components),
				     attr_size, static_cast<uint32_t>(vs_input_info.resources[index].DstSelX()),
				     static_cast<uint32_t>(vs_input_info.resources[index].DstSelY()),
				     static_cast<uint32_t>(vs_input_info.resources[index].DstSelZ()),
				     static_cast<uint32_t>(vs_input_info.resources[index].DstSelW()));
			}
		}

		if (vs_input_info.resources[index].OutOfBounds() != 0) {
			static bool logged = false;
			if (!logged) {
				LOGF("VertexInput: temporary: accepting PS5 out-of-bounds behavior %" PRIu8 "\n",
				     vs_input_info.resources[index].OutOfBounds());
				logged = true;
			}
		}

		EXIT_IF(registers_num < 1 || registers_num > 4);
	}

	auto& vertex_input_info                           = inputs->vertex_input_info;
	vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
	vertex_input_info.pVertexBindingDescriptions      = input_desc;
	vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
	vertex_input_info.pVertexAttributeDescriptions    = input_attr;

	auto& input_assembly    = inputs->input_assembly;
	input_assembly.topology = static_params.topology;
	input_assembly.primitiveRestartEnable =
	    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

	auto& depth_clip_control            = inputs->depth_clip_control;
	depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);

	auto& viewport_state = inputs->viewport_state;
	viewport_state.pNext = &depth_clip_control;

	auto& clip_ext           = inputs->clip_ext;
	clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;

	auto& rasterizer = inputs->rasterizer;
	// MoltenVK lacks VK_EXT_depth_clip_enable; omit the depth-clip struct on macOS and accept
	// Vulkan's default depth clipping (enabled) instead of the PS5's clamp behavior.
#if !defined(__APPLE__)
	// The DB clamps depth to the viewport range after polygon offset is applied.
	rasterizer.depthClampEnable = VK_TRUE;
	rasterizer.pNext = &clip_ext;
#endif
	auto& provoking_vertex = inputs->provoking_vertex;
	EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
	                     !graphics.provoking_vertex_last_enabled);
	if (graphics.provoking_vertex_last_enabled) {
		provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
		    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking_vertex.pNext = rasterizer.pNext;
		rasterizer.pNext = &provoking_vertex;
	}
	rasterizer.polygonMode = static_params.polygon_mode;
	rasterizer.lineWidth = 1.0f;

	auto& multisampling                 = inputs->multisampling;
	multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
	multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
	multisampling.minSampleShading     = 1.0f;
	multisampling.alphaToCoverageEnable =
	    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

	auto& color_blend_attachment = inputs->color_blend_attachment;
	for (uint32_t i = 0; i < rendering.color_count; i++) {
		EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
		color_blend_attachment[i].colorWriteMask =
		    vk::ColorComponentFlags {static_params.color_mask[i]};
		color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
		color_blend_attachment[i].srcColorBlendFactor =
		    GetBlendFactor(static_params.color_srcblend[i]);
		color_blend_attachment[i].dstColorBlendFactor =
		    GetBlendFactor(static_params.color_destblend[i]);
		color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
		color_blend_attachment[i].srcAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_srcblend[i])
		         : color_blend_attachment[i].srcColorBlendFactor);
		color_blend_attachment[i].dstAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_destblend[i])
		         : color_blend_attachment[i].dstColorBlendFactor);
		color_blend_attachment[i].alphaBlendOp =
		    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
		                                           : color_blend_attachment[i].colorBlendOp);
	}

	auto& color_write_enable = inputs->color_write_enable;
	for (uint32_t i = 0; i < rendering.color_count; i++) {
		color_write_enable[i] = VK_TRUE;
	}

	auto& color_write              = inputs->color_write;
	color_write.attachmentCount    = rendering.color_count;
	color_write.pColorWriteEnables = color_write_enable;

	auto& color_blending = inputs->color_blending;
	// MoltenVK lacks VK_EXT_color_write_enable; drop the dynamic color-write struct on macOS
	// and rely on each attachment's static colorWriteMask (all channels enabled by default).
#if !defined(__APPLE__)
	color_blending.pNext = &color_write;
#endif
	color_blending.logicOp         = vk::LogicOp::eCopy;
	color_blending.attachmentCount = rendering.color_count;
	color_blending.pAttachments    = color_blend_attachment;

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	vk::ShaderStageFlags graphics_stages = vk::ShaderStageFlagBits::eFragment;
	if (inputs->task_shader_module) {
		graphics_stages |= vk::ShaderStageFlagBits::eTaskEXT;
	}
	bool bindless = false;
	for (const auto& stage: vertex_info) {
		const auto native_stage = NativeShaderStage(stage.logical_stage);
		AddLayoutBindings(descriptor_bindings, *stage.stage.program, native_stage);
		pipeline.uses_image_heap |= stage.stage.program->info.uses_image_heap;
		graphics_stages |= native_stage;
		bindless |= UsesBindlessImages(*stage.stage.program);
	}
	if (ps_active) {
		AddLayoutBindings(descriptor_bindings, *ps_input_info->stage.program,
		                  vk::ShaderStageFlagBits::eFragment);
		pipeline.uses_image_heap |= ps_input_info->stage.program->info.uses_image_heap;
		bindless |= UsesBindlessImages(*ps_input_info->stage.program);
	}
	CreateDescriptorLayout(graphics, pipeline, descriptor_bindings);
	pipeline.push_stages = graphics_stages;
	const vk::PushConstantRange push_constants {graphics_stages, 0,
	                                            ShaderRecompiler::IR::NativePushConstantSize};

	std::array<vk::DescriptorSetLayout, 3> set_layouts {};
	vk::PipelineLayoutCreateInfo           pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount = SetLayouts(graphics, pipeline, bindless, set_layouts);
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_constants;
	const auto layout_fingerprint               = LayoutFingerprint(
	    descriptor_bindings, pipeline_layout_info.setLayoutCount, graphics_stages);

	EXIT_IF(pipeline.pipeline_layout != nullptr);

	if (graphics_debug_dump_enabled()) {
		LOGF("PipelineTrace: vkCreatePipelineLayout begin VS=%" PRIu64 " PS=%" PRIu64
		     " set_layouts=%" PRIu32 " push_constants=%" PRIu32 "\n",
		     vertex_program.id, ps_active ? pixel_program->id : 0,
		     pipeline_layout_info.setLayoutCount, 1u);
	}
	auto result = graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                                   &pipeline.pipeline_layout);
	if (graphics_debug_dump_enabled()) {
		LOGF("PipelineTrace: vkCreatePipelineLayout done result=%s layout=%p\n",
		     vk::to_string(result).c_str(), static_cast<void*>(pipeline.pipeline_layout));
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	EXIT_NOT_IMPLEMENTED(pipeline.pipeline_layout == nullptr);

	auto& depth_stencil_info = inputs->depth_stencil_info;

	auto& dynamic_states = inputs->dynamic_states;
	dynamic_states       = {
	    vk::DynamicState::eViewportWithCount,
	    vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,
	    vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,
	    vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,
	    vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,
	    vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable,
	    vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask,
	    vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,
	    vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (graphics.attachment_feedback_loop_enabled) {
		dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}

	auto& dynamic_state             = inputs->dynamic_state;
	dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic_state.pDynamicStates    = dynamic_states.data();

	auto& pipeline_info                    = inputs->info;
	auto& rendering_info                   = inputs->rendering_info;
	inputs->color_formats                  = rendering.color_formats;
	rendering_info.colorAttachmentCount    = rendering.color_count;
	rendering_info.pColorAttachmentFormats = inputs->color_formats.data();
	rendering_info.depthAttachmentFormat   = rendering.depth_format;
	rendering_info.stencilAttachmentFormat = rendering.stencil_format;
	pipeline_info.pNext                    = &rendering_info;
	pipeline_info.stageCount               = shader_stage_count;
	pipeline_info.pStages                  = shader_stages;
	pipeline_info.pVertexInputState        = mesh ? nullptr : &vertex_input_info;
	pipeline_info.pInputAssemblyState      = mesh ? nullptr : &input_assembly;
	auto& tessellation_state               = inputs->tessellation_state;
	tessellation_state.patchControlPoints =
	    tessellation ? vs_input_info.tess.input_control_points : 3u;
	pipeline_info.pTessellationState = (rect_list || tessellation) ? &tessellation_state : nullptr;
	pipeline_info.pViewportState          = &viewport_state;
	pipeline_info.pRasterizationState     = &rasterizer;
	pipeline_info.pMultisampleState       = &multisampling;
	pipeline_info.pDepthStencilState      = (with_depth ? &depth_stencil_info : nullptr);
	pipeline_info.pColorBlendState        = &color_blending;
	pipeline_info.pDynamicState           = &dynamic_state;
	pipeline_info.layout                  = pipeline.pipeline_layout;
	pipeline_info.basePipelineIndex       = -1;

	// Precompile builds run on worker threads; only their outcome is traced.
	if (mode != PipelineBuildMode::Precompile && mode != PipelineBuildMode::RebuildStale &&
	    mode != PipelineBuildMode::Unoptimized) {
		std::array<char, 160> stages {};
		for (uint32_t i = 0; i < vertex_info.size(); i++) {
			AppendTraceStage(stages.data(), stages.size(), vertex_info[i].stage);
			if (required_sizes[i] != 0u) {
				const size_t used = std::strlen(stages.data());
				std::snprintf(stages.data() + used, stages.size() - used, ":subgroup=%u",
				              required_sizes[i]);
			}
		}
		if (ps_active) {
			AppendTraceStage(stages.data(), stages.size(), ps_input_info->stage);
		}
		LOGF("PipelineTrace: vkCreateGraphicsPipelines begin%s programs=%" PRIu64 ",%" PRIu64
		     " topology=%" PRIu32 " color_mask=0x%08" PRIx32
		     " depth=%s blend=%s dyn_states=%" PRIu32 "\n",
		     stages.data(), vertex_program.id, ps_active ? pixel_program->id : 0,
		     static_cast<uint32_t>(static_params.topology), static_params.color_mask[0],
		     (with_depth ? "true" : "false"), (static_params.blend_enable[0] ? "true" : "false"),
		     dynamic_state.dynamicStateCount);
	}
	const auto fingerprint =
	    GraphicsFingerprint(*inputs, rendering, vertex_input, state, static_params, rect_list_spirv,
	                        layout_fingerprint);
	return CreatePipelineHandle(graphics, pipeline, std::move(inputs), driver_cache, mode,
	                            from_driver_cache, cancel, std::move(history), fingerprint,
	                            previous, from_previous);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
PipelineCompileQueue::Job
CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                       const ShaderComputeInputInfo& input_info, vk::ShaderModule compute_module,
                       vk::PipelineCache driver_cache, PipelineBuildMode mode,
                       bool* from_driver_cache, const std::atomic<bool>* cancel,
                       std::shared_ptr<DriverCacheHistory> history,
                       const PreviousDriverCache& previous, bool* from_previous) {
	EXIT_IF(compute_module == nullptr);

	auto  inputs                  = std::make_unique<ComputePipelineInputs>();
	auto& comp_shader_stage_info  = inputs->info.stage;
	auto& comp_subgroup_size      = inputs->subgroup_size;
	comp_shader_stage_info.stage  = vk::ShaderStageFlagBits::eCompute;
	comp_shader_stage_info.module = compute_module;
	comp_shader_stage_info.pName  = "main";
	EXIT_IF(!input_info.stage);
	// A wave64 shader translated for 32-lane subgroups (two guest lanes per invocation) requires
	// 32 lanes on a device that could run it 64 wide.
	const auto required_size = RequiredComputeSubgroupSize(
	    {.compute_size_control = graphics.compute_subgroup_size_control_enabled},
	    {.min_size = graphics.min_subgroup_size, .max_size = graphics.max_subgroup_size},
	    input_info.stage.program->wave_size, input_info.host_subgroup_size);
	if (required_size != 0u) {
		comp_subgroup_size.requiredSubgroupSize = required_size;
		comp_shader_stage_info.pNext            = &comp_subgroup_size;
	}
	if (graphics.pipeline_executable_info_enabled) {
		const auto& program = *input_info.stage.program;
		inputs->lanes.push_back(
		    {.stage          = DeviceDiagnostics::StageCompute,
		     .shader_hash    = program.shader_hash,
		     .guest_wave     = program.wave_size,
		     .translated_for = std::min(program.wave_size, input_info.host_subgroup_size),
		     .required       = required_size,
		     .device_min     = graphics.min_subgroup_size,
		     .device_max     = graphics.max_subgroup_size});
	}

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	AddLayoutBindings(descriptor_bindings, *input_info.stage.program,
	                  vk::ShaderStageFlagBits::eCompute);
	pipeline.uses_image_heap = input_info.stage.program->info.uses_image_heap;
	CreateDescriptorLayout(graphics, pipeline, descriptor_bindings);
	pipeline.push_stages = vk::ShaderStageFlagBits::eCompute;
	const vk::PushConstantRange push_constants {vk::ShaderStageFlagBits::eCompute, 0,
	                                            ShaderRecompiler::IR::NativePushConstantSize};

	std::array<vk::DescriptorSetLayout, 3> set_layouts {};
	vk::PipelineLayoutCreateInfo           pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount =
	    SetLayouts(graphics, pipeline, UsesBindlessImages(*input_info.stage.program), set_layouts);
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_constants;
	const auto layout_fingerprint =
	    LayoutFingerprint(descriptor_bindings, pipeline_layout_info.setLayoutCount,
	                      vk::ShaderStageFlagBits::eCompute);

	EXIT_IF(pipeline.pipeline_layout != nullptr);

	// Precompile builds run on worker threads; only their outcome is traced.
	const bool trace = mode != PipelineBuildMode::Precompile &&
	                   mode != PipelineBuildMode::RebuildStale &&
	                   mode != PipelineBuildMode::Unoptimized;
	if (trace) {
		LOGF("PipelineTrace: vkCreatePipelineLayout CS begin set_layouts=%u push_constants=%u\n",
		     pipeline_layout_info.setLayoutCount, 1u);
	}
	auto result = graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                                  &pipeline.pipeline_layout);
	if (trace) {
		LOGF("PipelineTrace: vkCreatePipelineLayout CS done result=%s layout=%p\n",
		     vk::to_string(result).c_str(), static_cast<void*>(pipeline.pipeline_layout));
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	EXIT_NOT_IMPLEMENTED(pipeline.pipeline_layout == nullptr);

	if (input_info.stage.program->info.uses_gds) {
		inputs->info.flags = vk::PipelineCreateFlagBits::eDispatchBase;
	}
	inputs->info.layout            = pipeline.pipeline_layout;
	inputs->info.basePipelineIndex = -1;

	if (trace) {
		LOGF("PipelineTrace: vkCreateComputePipelines begin CS=%016" PRIx64
		     " wave=%u subgroup=%u layout=%p\n",
		     input_info.stage.program->shader_hash, input_info.stage.program->wave_size,
		     required_size, static_cast<void*>(pipeline.pipeline_layout));
	}
	const auto fingerprint = ComputeFingerprint(
	    *inputs, input_info.stage.handle != nullptr ? input_info.stage.handle->spirv_hash : 0,
	    layout_fingerprint);
	return CreatePipelineHandle(graphics, pipeline, std::move(inputs), driver_cache, mode,
	                            from_driver_cache, cancel, std::move(history), fingerprint,
	                            previous, from_previous);
}

} // namespace Libs::Graphics
