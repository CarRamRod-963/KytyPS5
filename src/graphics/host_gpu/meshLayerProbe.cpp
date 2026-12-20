#include "graphics/host_gpu/meshLayerProbe.h"

#include "gpu_blit_shaders/gpu_mesh_layer_probe_frag_spv.h"
#include "gpu_blit_shaders/gpu_mesh_layer_probe_mesh_spv.h"

#include <array>
#include <cstring>

namespace Libs::Graphics {

namespace {

constexpr uint32_t ProbeLayers = 16;
constexpr uint32_t ProbeLayer  = 9;

// Destroys what was created, in reverse order, however the probe ends.
struct ProbeObjects {
	vk::Device         device;
	vk::Image          image;
	vk::DeviceMemory   image_memory;
	vk::ImageView      view;
	vk::Buffer         buffer;
	vk::DeviceMemory   buffer_memory;
	vk::ShaderModule   mesh;
	vk::ShaderModule   fragment;
	vk::PipelineLayout layout;
	vk::Pipeline       pipeline;
	vk::CommandPool    pool;
	vk::Fence          fence;

	~ProbeObjects() {
		if (!device) return;
		device.destroyFence(fence);
		device.destroyCommandPool(pool);
		device.destroyPipeline(pipeline);
		device.destroyPipelineLayout(layout);
		device.destroyShaderModule(fragment);
		device.destroyShaderModule(mesh);
		device.destroyBuffer(buffer);
		device.freeMemory(buffer_memory);
		device.destroyImageView(view);
		device.destroyImage(image);
		device.freeMemory(image_memory);
	}
};

bool Allocate(vk::PhysicalDevice physical_device, vk::Device device,
              const vk::MemoryRequirements& requirements, vk::MemoryPropertyFlags flags,
              vk::DeviceMemory& memory) {
	const auto properties = physical_device.getMemoryProperties();
	for (uint32_t type = 0; type < properties.memoryTypeCount; type++) {
		if ((requirements.memoryTypeBits & (1u << type)) != 0 &&
		    (properties.memoryTypes[type].propertyFlags & flags) == flags) {
			vk::MemoryAllocateInfo info {};
			info.allocationSize  = requirements.size;
			info.memoryTypeIndex = type;
			return device.allocateMemory(&info, nullptr, &memory) == vk::Result::eSuccess;
		}
	}
	return false;
}

} // namespace

MeshLayerProbeResult ProbeMeshLayer(vk::PhysicalDevice physical_device, vk::Device device,
                                    vk::Queue queue, uint32_t queue_family) {
	constexpr auto failed = MeshLayerProbeResult::Failed;
	ProbeObjects   objects {.device = device};
	constexpr auto format = vk::Format::eR32Uint;

	vk::ImageCreateInfo image_info {};
	image_info.imageType   = vk::ImageType::e2D;
	image_info.format      = format;
	image_info.extent      = vk::Extent3D {1, 1, 1};
	image_info.mipLevels   = 1;
	image_info.arrayLayers = ProbeLayers;
	image_info.samples     = vk::SampleCountFlagBits::e1;
	image_info.tiling      = vk::ImageTiling::eOptimal;
	image_info.usage =
	    vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eTransferSrc;
	if (device.createImage(&image_info, nullptr, &objects.image) != vk::Result::eSuccess ||
	    !Allocate(physical_device, device, device.getImageMemoryRequirements(objects.image),
	              vk::MemoryPropertyFlagBits::eDeviceLocal, objects.image_memory)) {
		return failed;
	}
	device.bindImageMemory(objects.image, objects.image_memory, 0);
	const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, 0, ProbeLayers};
	vk::ImageViewCreateInfo         view_info {};
	view_info.image            = objects.image;
	view_info.viewType         = vk::ImageViewType::e2DArray;
	view_info.format           = format;
	view_info.subresourceRange = range;
	if (device.createImageView(&view_info, nullptr, &objects.view) != vk::Result::eSuccess) {
		return failed;
	}

	vk::BufferCreateInfo buffer_info {};
	buffer_info.size  = ProbeLayers * sizeof(uint32_t);
	buffer_info.usage = vk::BufferUsageFlagBits::eTransferDst;
	if (device.createBuffer(&buffer_info, nullptr, &objects.buffer) != vk::Result::eSuccess ||
	    !Allocate(physical_device, device, device.getBufferMemoryRequirements(objects.buffer),
	              vk::MemoryPropertyFlagBits::eHostVisible |
	                  vk::MemoryPropertyFlagBits::eHostCoherent,
	              objects.buffer_memory)) {
		return failed;
	}
	device.bindBufferMemory(objects.buffer, objects.buffer_memory, 0);

	vk::ShaderModuleCreateInfo mesh_info {};
	mesh_info.codeSize = sizeof(GPU_MESH_LAYER_PROBE_MESH_SPV);
	mesh_info.pCode    = GPU_MESH_LAYER_PROBE_MESH_SPV;
	vk::ShaderModuleCreateInfo fragment_info {};
	fragment_info.codeSize = sizeof(GPU_MESH_LAYER_PROBE_FRAG_SPV);
	fragment_info.pCode    = GPU_MESH_LAYER_PROBE_FRAG_SPV;
	vk::PipelineLayoutCreateInfo layout_info {};
	if (device.createShaderModule(&mesh_info, nullptr, &objects.mesh) != vk::Result::eSuccess ||
	    device.createShaderModule(&fragment_info, nullptr, &objects.fragment) !=
	        vk::Result::eSuccess ||
	    device.createPipelineLayout(&layout_info, nullptr, &objects.layout) !=
	        vk::Result::eSuccess) {
		return failed;
	}
	std::array<vk::PipelineShaderStageCreateInfo, 2> stages {};
	stages[0].stage  = vk::ShaderStageFlagBits::eMeshEXT;
	stages[0].module = objects.mesh;
	stages[0].pName  = "main";
	stages[1].stage  = vk::ShaderStageFlagBits::eFragment;
	stages[1].module = objects.fragment;
	stages[1].pName  = "main";
	const vk::Viewport                  viewport {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
	const vk::Rect2D                    scissor {{0, 0}, {1, 1}};
	vk::PipelineViewportStateCreateInfo viewport_state {};
	viewport_state.viewportCount = 1;
	viewport_state.pViewports    = &viewport;
	viewport_state.scissorCount  = 1;
	viewport_state.pScissors     = &scissor;
	vk::PipelineRasterizationStateCreateInfo raster {};
	raster.cullMode  = vk::CullModeFlagBits::eNone;
	raster.lineWidth = 1.0f;
	vk::PipelineMultisampleStateCreateInfo multisample {};
	multisample.rasterizationSamples = vk::SampleCountFlagBits::e1;
	vk::PipelineColorBlendAttachmentState blend {};
	blend.colorWriteMask = vk::ColorComponentFlagBits::eR;
	vk::PipelineColorBlendStateCreateInfo color_blend {};
	color_blend.attachmentCount = 1;
	color_blend.pAttachments    = &blend;
	vk::PipelineRenderingCreateInfo rendering_info {};
	rendering_info.colorAttachmentCount    = 1;
	rendering_info.pColorAttachmentFormats = &format;
	vk::GraphicsPipelineCreateInfo pipeline_info {};
	pipeline_info.pNext               = &rendering_info;
	pipeline_info.stageCount          = static_cast<uint32_t>(stages.size());
	pipeline_info.pStages             = stages.data();
	pipeline_info.pViewportState      = &viewport_state;
	pipeline_info.pRasterizationState = &raster;
	pipeline_info.pMultisampleState   = &multisample;
	pipeline_info.pColorBlendState    = &color_blend;
	pipeline_info.layout              = objects.layout;
	if (device.createGraphicsPipelines(nullptr, 1, &pipeline_info, nullptr, &objects.pipeline) !=
	    vk::Result::eSuccess) {
		return failed;
	}

	vk::CommandPoolCreateInfo pool_info {};
	pool_info.queueFamilyIndex = queue_family;
	vk::FenceCreateInfo fence_info {};
	if (device.createCommandPool(&pool_info, nullptr, &objects.pool) != vk::Result::eSuccess ||
	    device.createFence(&fence_info, nullptr, &objects.fence) != vk::Result::eSuccess) {
		return failed;
	}
	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = objects.pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = 1;
	vk::CommandBuffer cmd;
	if (device.allocateCommandBuffers(&allocate, &cmd) != vk::Result::eSuccess) {
		return failed;
	}
	vk::CommandBufferBeginInfo begin {};
	begin.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	if (cmd.begin(&begin) != vk::Result::eSuccess) {
		return failed;
	}
	vk::ImageMemoryBarrier to_attachment {};
	to_attachment.dstAccessMask       = vk::AccessFlagBits::eColorAttachmentWrite;
	to_attachment.oldLayout           = vk::ImageLayout::eUndefined;
	to_attachment.newLayout           = vk::ImageLayout::eColorAttachmentOptimal;
	to_attachment.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_attachment.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_attachment.image               = objects.image;
	to_attachment.subresourceRange    = range;
	cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
	                    vk::PipelineStageFlagBits::eColorAttachmentOutput, {}, 0, nullptr, 0,
	                    nullptr, 1, &to_attachment);
	vk::RenderingAttachmentInfo color {};
	color.imageView   = objects.view;
	color.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	color.loadOp      = vk::AttachmentLoadOp::eClear;
	color.storeOp     = vk::AttachmentStoreOp::eStore;
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = vk::Extent2D {1, 1};
	rendering.layerCount           = ProbeLayers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &color;
	cmd.beginRendering(rendering);
	cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, objects.pipeline);
	cmd.drawMeshTasksEXT(1, 1, 1);
	cmd.endRendering();
	vk::ImageMemoryBarrier to_transfer = to_attachment;
	to_transfer.srcAccessMask          = vk::AccessFlagBits::eColorAttachmentWrite;
	to_transfer.dstAccessMask          = vk::AccessFlagBits::eTransferRead;
	to_transfer.oldLayout              = vk::ImageLayout::eColorAttachmentOptimal;
	to_transfer.newLayout              = vk::ImageLayout::eTransferSrcOptimal;
	cmd.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput,
	                    vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 0, nullptr, 1,
	                    &to_transfer);
	vk::BufferImageCopy copy {};
	copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, ProbeLayers};
	copy.imageExtent      = vk::Extent3D {1, 1, 1};
	cmd.copyImageToBuffer(objects.image, vk::ImageLayout::eTransferSrcOptimal, objects.buffer, 1,
	                      &copy);
	vk::BufferMemoryBarrier to_host {};
	to_host.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	to_host.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_host.buffer              = objects.buffer;
	to_host.size                = VK_WHOLE_SIZE;
	cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {},
	                    0, nullptr, 1, &to_host, 0, nullptr);
	cmd.end();
	vk::SubmitInfo submit {};
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &cmd;
	if (queue.submit(1, &submit, objects.fence) != vk::Result::eSuccess ||
	    device.waitForFences(1, &objects.fence, VK_TRUE, 5'000'000'000ull) !=
	        vk::Result::eSuccess) {
		return failed;
	}
	std::array<uint32_t, ProbeLayers> layers {};
	void*                             mapped = nullptr;
	if (device.mapMemory(objects.buffer_memory, 0, VK_WHOLE_SIZE, {}, &mapped) !=
	    vk::Result::eSuccess) {
		return failed;
	}
	std::memcpy(layers.data(), mapped, sizeof(layers));
	device.unmapMemory(objects.buffer_memory);
	uint32_t marked = 0;
	for (const auto layer: layers) {
		marked += layer != 0 ? 1u : 0u;
	}
	if (marked != 1) {
		return failed;
	}
	if (layers[ProbeLayer] != 0) {
		return MeshLayerProbeResult::FullRange;
	}
	return layers[ProbeLayer & 7u] != 0 ? MeshLayerProbeResult::Wraps : failed;
}

} // namespace Libs::Graphics
