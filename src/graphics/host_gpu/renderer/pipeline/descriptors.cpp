#include "graphics/host_gpu/renderer/pipeline/descriptors.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/diagnosticMarker.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/bindlessTable.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipeline/unboundBindingReport.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <fmt/format.h>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace Libs::Graphics {

namespace {

using BindingKind = ShaderRecompiler::IR::DescriptorBindingKind;

} // namespace

vk::DescriptorType NativeDescriptorType(BindingKind kind) {
	const auto image_class = ShaderRecompiler::IR::ImageBindingResourceClass(kind);
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Sampled) {
		return vk::DescriptorType::eSampledImage;
	}
	if (image_class == ShaderRecompiler::IR::ImageResourceClass::Storage) {
		return vk::DescriptorType::eStorageImage;
	}
	switch (kind) {
		case BindingKind::Samplers: return vk::DescriptorType::eSampler;
		case BindingKind::Buffers:
		case BindingKind::Gds:
		case BindingKind::BdaPagetable:
		case BindingKind::FaultBuffer:
		case BindingKind::FlattenedSrt:
		case BindingKind::ShaderData:
		case BindingKind::SharedMemory: return vk::DescriptorType::eStorageBuffer;
		case BindingKind::Count: EXIT("invalid native descriptor binding kind");
	}
	EXIT("invalid native descriptor binding kind");
}

vk::DescriptorImageInfo MakeImageInfo(const TextureBinding& texture, uint32_t element) {
	if (!texture.image_id) {
		EXIT_IF(texture.image_view != nullptr || !texture.mip_views.empty());
		return {nullptr, nullptr, vk::ImageLayout::eGeneral};
	}
	vk::ImageView view = nullptr;
	if (texture.mip_views.empty()) {
		if (element == 0u) {
			view = texture.image_view;
		}
	} else if (element < texture.mip_views.size()) {
		view = texture.mip_views[element];
	}
	EXIT_IF(view == nullptr || texture.layout == vk::ImageLayout::eUndefined);
	return {nullptr, view, texture.layout};
}

static Prospero::ImageType TextureType(const ShaderTextureResource& descriptor) {
	const auto type = descriptor.Type();
	return type == Prospero::ImageType::kCube ? Prospero::ImageType::kColor2DArray : type;
}

// 1D textures are 2D images one texel high, so they share 2D surfaces at their address.
static Prospero::ImageType TextureBaseType(Prospero::ImageType type) {
	switch (type) {
		case Prospero::ImageType::kColor1D:
		case Prospero::ImageType::kColor1DArray:
		case Prospero::ImageType::kColor2DArray:
		case Prospero::ImageType::kColor2DMsaa:
		case Prospero::ImageType::kColor2DMsaaArray: return Prospero::ImageType::kColor2D;
		default: return type;
	}
}

static bool IsMultisampledTexture(Prospero::ImageType type) {
	return type == Prospero::ImageType::kColor2DMsaa ||
	       type == Prospero::ImageType::kColor2DMsaaArray;
}

static vk::DescriptorBufferInfo
NativeStorageBuffer(RenderContext& context, const PreparedBindings::BufferSource& source,
                    const ShaderRecompiler::IR::BufferResource& resource, uint32_t& buffer_offset,
                    uint64_t& device_address) {
	buffer_offset  = 0;
	device_address = 0;

	const auto& [address, size, id] = source;
	if (address == 0 || size == 0) {
		// Null descriptors read zero and drop writes, with or without shader bounds checks.
		return {nullptr, 0, vk::WholeSize};
	}
	const auto& graphics  = context.GetGraphics();
	const auto  alignment = graphics.StorageMinAlignment();
	if (size > graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange) {
		EXIT("storage buffer range is unsupported\n");
	}
	auto [buffer, offset] = context.GetBufferCache().ObtainBuffer(
	    address, size, resource.written,
	    resource.formatted || (resource.read && Config::SyncRawImageBuffersEnabled()), id);
	const auto aligned_offset = Common::AlignDown(offset, alignment);
	const auto adjustment     = offset - aligned_offset;
	const auto max_range      = graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange;
	if (adjustment >= 256 || size > max_range - adjustment) {
		EXIT("storage buffer offset adjustment is unsupported\n");
	}
	buffer_offset  = static_cast<uint32_t>(adjustment);
	device_address = buffer->BufferDeviceAddress() + offset;
	const vk::DescriptorBufferInfo result {buffer->Handle(), aligned_offset, size + adjustment};
	if (resource.written) {
		context.GetTextureCache().InvalidateMemoryFromGPU(address, size);
	}
	return result;
}

CommandLog::CommandRanges BoundBufferRanges(const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                            const PreparedBindings& bindings) {
	CommandLog::CommandRanges ranges;
	for (const auto& resource: program.info.buffers) {
		const auto index = resource.descriptor_index;
		if (index >= bindings.buffer_sources.size() || index >= bindings.buffer_devices.size()) {
			continue;
		}
		const auto& source = bindings.buffer_sources[index];
		if (source.address == 0 || source.size == 0) {
			continue;
		}
		ranges.Add({.guest   = source.address,
		            .device  = bindings.buffer_devices[index],
		            .size    = source.size,
		            .written = resource.written || resource.atomic});
	}
	return ranges;
}

// Reserved and unsupported T# fields must be zero; perf_mod only scales sampler state and the
// mip-stats counter only counts sampling.
static bool IsCanonicalTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	constexpr uint32_t field1_reserved_mask = 1u << 29u;
	constexpr uint32_t field2_reserved_mask = 0xf0003000u;
	const uint32_t     field3_expected = descriptor.DstSelXYZW() |
	                                     (static_cast<uint32_t>(descriptor.BaseLevel()) << 12u) |
	                                     (static_cast<uint32_t>(descriptor.LastLevel()) << 16u) |
	                                     (static_cast<uint32_t>(descriptor.TileMode()) << 20u) |
	                                     (static_cast<uint32_t>(descriptor.Type()) << 28u);
	const uint32_t     field4_expected = descriptor.Depth() | (descriptor.BaseArray5() << 16u);
	const uint32_t     field5_expected = (static_cast<uint32_t>(descriptor.PerfMod5()) << 20u) |
	                                     (uint32_t {descriptor.MipStatsCntEn()} << 25u) |
	                                     (static_cast<uint32_t>(descriptor.MaxMip()) << 4u);
	if ((descriptor.fields[1] & field1_reserved_mask) != 0 ||
	    (descriptor.fields[2] & field2_reserved_mask) != 0 || descriptor.fields[3] != field3_expected) {
		return false;
	}
	if (r128) {
		return descriptor.fields[4] == 0 && descriptor.fields[5] == 0 && descriptor.fields[6] == 0 &&
		       descriptor.fields[7] == 0;
	}
	return descriptor.fields[4] == field4_expected && descriptor.fields[5] == field5_expected;
}

bool IsSupportedDepthTextureEncoding(const ShaderTextureResource& descriptor, bool r128) {
	if (!IsCanonicalTextureEncoding(descriptor, r128)) {
		return false;
	}
	if (r128) {
		return true;
	}
	if (descriptor.MsaaDepth() && !IsMultisampledTexture(descriptor.Type())) {
		return false;
	}
	// Bits 0-7 name the mip-stats counter. A clear COMPRESSION_EN disables the metadata and its
	// settings.
	const auto         metadata_control = descriptor.fields[6] & 0x00ffff00u;
	constexpr uint32_t pipe_aligned     = 1u << 19u;
	if (!descriptor.MetaCompress()) {
		return true;
	}
	constexpr uint32_t htile_control = pipe_aligned | 1u << 21u;
	const uint32_t expected_control  = htile_control | (descriptor.MsaaDepth() ? (1u << 10u) : 0u);
	const auto     metadata_addr     = descriptor.MetaAddr() << 8u;
	return metadata_control == expected_control && GuestRange {metadata_addr, 1}.Valid() &&
	       (metadata_addr & 0x7fffu) == 0 &&
	       descriptor.TileMode() == Prospero::TileMode::kDepth;
}

static void ValidateSampledDepthBinding(const ShaderRecompiler::IR::ImageResource& resource,
                                        const ShaderTextureResource& descriptor, const Image& image,
                                        vk::Format view_format, uint64_t size) {
	const bool resource_ok = IsSupportedSampledDepthResource(resource);
	// Comparison sampling changes the host format, not the guest metadata encoding.
	const bool encoding_ok = descriptor.TileMode() != Prospero::TileMode::kDepth ||
	                         IsSupportedDepthTextureEncoding(descriptor, resource.r128);
	const bool view_ok =
	    IsSupportedSampledDepthView(image.info.pixel_format, view_format, descriptor.DstSelXYZW());
	if (resource_ok && encoding_ok && view_ok) {
		return;
	}
	const auto descriptor_pitch =
	    TileGetTexturePitch(descriptor.Format(), static_cast<uint32_t>(descriptor.Width5()) + 1u,
	                        descriptor.TileMode());
	EXIT("unsupported sampled depth image: resource=%d encoding=%d view=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d atomic=%d compare=%d "
	     "guest_format=%u swizzle=0x%03x image_format=%d view_format=%d image_layers=%u "
	     "descriptor_type=%u base_array=%u depth=%u descriptor_pitch=%u target_pitch=%u "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, encoding_ok, view_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.read, resource.written, resource.atomic,
	     resource.depth_compare, static_cast<uint32_t>(descriptor.Format()),
	     descriptor.DstSelXYZW(), static_cast<int>(image.info.pixel_format),
	     static_cast<int>(view_format), image.info.resources.layers,
	     static_cast<uint32_t>(descriptor.Type()), descriptor.BaseArray5(), descriptor.Depth(),
	     descriptor_pitch, image.info.pitch, descriptor.Base40(), size, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

static bool IsSupportedStorageTextureDescriptor(const ShaderRecompiler::IR::ImageResource& resource,
                                                const ShaderTextureResource& descriptor) {
	const auto tile              = descriptor.TileMode();
	const bool is_color_1d       = descriptor.Type() == Prospero::ImageType::kColor1D;
	const bool is_color_1d_array = descriptor.Type() == Prospero::ImageType::kColor1DArray;
	const bool valid_1d_slice =
	    (is_color_1d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_1d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_1d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D &&
	                   descriptor.Height5() == 0 && valid_1d_slice;
	const bool is_1d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray &&
	    is_color_1d_array && descriptor.Height5() == 0 &&
	    descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_color_2d       = descriptor.Type() == Prospero::ImageType::kColor2D;
	const bool is_color_2d_array = descriptor.Type() == Prospero::ImageType::kColor2DArray;
	const bool valid_2d_slice =
	    (is_color_2d && descriptor.Depth() == 0 && descriptor.BaseArray5() == 0) ||
	    (is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth());
	const bool is_2d =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2D && valid_2d_slice;
	// Storage cube coordinates address individual faces, including partial cube views.
	const bool is_cube = resource.cube && descriptor.Type() == Prospero::ImageType::kCube &&
	                     descriptor.Width5() == descriptor.Height5() &&
	                     descriptor.BaseArray5() <= descriptor.Depth();
	const bool is_2d_array =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DArray &&
	    ((!resource.cube && is_color_2d_array && descriptor.BaseArray5() <= descriptor.Depth()) ||
	     is_cube);
	const bool is_3d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	                   descriptor.Type() == Prospero::ImageType::kColor3D &&
	                   descriptor.BaseArray5() == 0;
	const bool is_2d_msaa =
	    resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa &&
	    descriptor.Type() == Prospero::ImageType::kColor2DMsaa && descriptor.Depth() == 0 &&
	    descriptor.BaseArray5() == 0;
	TileTextureBlockLayout tile_layout {};
	bool                   supported_tile = false;
	switch (tile) {
		case Prospero::TileMode::kLinear: supported_tile = true; break;
		case Prospero::TileMode::kDepth:
			supported_tile =
			    !resource.read && !Prospero::IsFmaskTextureFormat(descriptor.Format()) &&
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard256B:
			supported_tile =
			    (is_2d || is_2d_array) &&
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		case Prospero::TileMode::kStandard4KB:
		case Prospero::TileMode::kStandard64KB:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, is_3d, tile_layout);
			break;
		case Prospero::TileMode::kRenderTarget:
			supported_tile =
			    TileGetTextureBlockLayout(descriptor.Format(), tile, false, tile_layout);
			break;
		default: break;
	}
	const auto swizzle = descriptor.DstSelXYZW();
	const bool supported_swizzle =
	    IsValidImageSwizzle(swizzle) &&
	    (swizzle == DstSel(4, 5, 6, 7) || !resource.read || resource.atomic);
	// A 4.8 fixed-point MIN_LOD at or below BASE_LEVEL clamps no level of the view.
	return (is_1d || is_1d_array || is_2d || is_2d_array || is_3d || is_2d_msaa) &&
	       supported_tile && descriptor.BaseLevel() <= descriptor.LastLevel() &&
	       descriptor.MinLod() <= descriptor.BaseLevel() * 256u && supported_swizzle &&
	       descriptor.BCSwizzle() == 0 && !descriptor.MsaaDepth();
}

void ValidateStorageTexture(const ShaderRecompiler::IR::ImageResource& resource,
                            const ShaderTextureResource& descriptor, uint64_t size) {
	const auto format        = descriptor.Format();
	const bool resource_ok   = IsSupportedStorageImageResource(resource);
	const bool descriptor_ok = IsSupportedStorageTextureDescriptor(resource, descriptor);
	const bool encoding_ok   = IsCanonicalTextureEncoding(descriptor, resource.r128);
	const bool uint_resource    = resource.numeric_class == Prospero::TextureNumericClass::Uint;
	const bool raw_sint_storage = uint_resource &&
	    ShaderRecompiler::IR::RawSignedStorageFormat(resource, format) != Prospero::BufferFormat::kInvalid;
	const auto numeric_class =
	    Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	const bool format_ok = resource.atomic
	    ? ShaderRecompiler::IR::IsSupportedAtomicImageFormat(format, resource.atomic64)
	    : raw_sint_storage || (numeric_class != Prospero::TextureNumericClass::Unsupported &&
	                           numeric_class != Prospero::TextureNumericClass::Sint &&
	                           uint_resource == (numeric_class == Prospero::TextureNumericClass::Uint));
	if (resource_ok && descriptor_ok && encoding_ok && format_ok && size != 0) {
		return;
	}
	EXIT("unsupported storage texture: resource=%d descriptor=%d encoding=%d format=%d "
	     "class=%u numeric=%u dimension=%u mip_mode=%u atomic=%d compare=%d "
	     "base_level=%u last_level=%u max_mip=%u min_lod=%u base_array=%u bc=%u msaa=%d "
	     "depth_tile_bpe=%u swizzle_ok=%d "
	     "addr=0x%016" PRIx64 " size=0x%016" PRIx64
	     " extent=%ux%ux%u type=%u format=%u tile=%u swizzle=0x%03x read=%d written=%d "
	     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
	     resource_ok, descriptor_ok, encoding_ok, format_ok,
	     static_cast<uint32_t>(resource.resource_class),
	     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(resource.dimension),
	     static_cast<uint32_t>(resource.mip_mode), resource.atomic, resource.depth_compare,
	     descriptor.BaseLevel(), descriptor.LastLevel(), descriptor.MaxMip(), descriptor.MinLod(),
	     descriptor.BaseArray5(), descriptor.BCSwizzle(), descriptor.MsaaDepth(),
	     Prospero::RenderTargetBytesPerElement(format),
	     IsValidImageSwizzle(descriptor.DstSelXYZW()), descriptor.Base40(), size,
	     static_cast<uint32_t>(descriptor.Width5()) + 1u,
	     static_cast<uint32_t>(descriptor.Height5()) + 1u,
	     static_cast<uint32_t>(descriptor.Depth()) + 1u, static_cast<uint32_t>(descriptor.Type()),
	     static_cast<uint32_t>(format), static_cast<uint32_t>(descriptor.TileMode()),
	     descriptor.DstSelXYZW(), resource.read, resource.written, descriptor.fields[0],
	     descriptor.fields[1], descriptor.fields[2], descriptor.fields[3], descriptor.fields[4],
	     descriptor.fields[5], descriptor.fields[6], descriptor.fields[7]);
}

// sRGB views decode before filtering; a sampler that skips degamma reads through a UNorm view.
static vk::Format SampledViewFormat(const GraphicContext& graphics, Prospero::BufferFormat format,
                                    vk::Format pixel_format, bool skip_degamma) {
	if (skip_degamma) return SrgbUnormViewFormat(pixel_format);
	switch (format) {
		case Prospero::BufferFormat::k8Srgb:
			return graphics.r8_srgb_views ? vk::Format::eR8Srgb : pixel_format;
		case Prospero::BufferFormat::k8_8Srgb:
			return graphics.r8g8_srgb_views ? vk::Format::eR8G8Srgb : pixel_format;
		default: return pixel_format;
	}
}

// The float view through which a bindless image reads a T# of a 32-bit integer format; undefined
// for every other T# and resource. A program declares its bindless image array once, as float
// images, before any key is read (the numeric class comes from the instruction, not from a T#),
// so an integer T# has no view of its own class there. A texel load through the float view of
// the same layout returns the integer's bits, which the shader keeps as register bits; nothing
// converts a 32-bit float on a load. Narrower integers have no float view that keeps their bits.
static vk::Format BindlessBitsViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                         Prospero::BufferFormat                     format) {
	if (!resource.bindless ||
	    resource.resource_class != ShaderRecompiler::IR::ImageResourceClass::Sampled ||
	    resource.numeric_class != Prospero::TextureNumericClass::Float || resource.written ||
	    resource.depth_compare || resource.conversion_format != Prospero::BufferFormat::kInvalid) {
		return vk::Format::eUndefined;
	}
	switch (format) {
		case Prospero::BufferFormat::k32UInt:
		case Prospero::BufferFormat::k32SInt: return vk::Format::eR32Sfloat;
		case Prospero::BufferFormat::k32_32UInt:
		case Prospero::BufferFormat::k32_32SInt: return vk::Format::eR32G32Sfloat;
		case Prospero::BufferFormat::k32_32_32_32UInt:
		case Prospero::BufferFormat::k32_32_32_32SInt: return vk::Format::eR32G32B32A32Sfloat;
		default: return vk::Format::eUndefined;
	}
}

// The texel components a load through a bits view (BindlessBitsViewFormat) reads as one: a
// component its swizzle sets to one, or the alpha of a format without it. A float view gives
// them as 1.0f; the shader replaces them with the integer 1 the guest's load returns
// (IR::BindlessOnesShift). Missing red to blue components read as zero, whose bits are equal.
static uint32_t BindlessBitsViewOnes(vk::Format view_format, const vk::ComponentMapping& mapping) {
	const uint32_t channels = view_format == vk::Format::eR32Sfloat      ? 1u
	                          : view_format == vk::Format::eR32G32Sfloat ? 2u
	                                                                     : 4u;
	const std::array<vk::ComponentSwizzle, 4> swizzles {mapping.r, mapping.g, mapping.b, mapping.a};
	uint32_t                                  ones = 0;
	for (uint32_t component = 0; component < 4u; ++component) {
		auto swizzle = swizzles[component];
		if (swizzle == vk::ComponentSwizzle::eIdentity) {
			swizzle = static_cast<vk::ComponentSwizzle>(
			    static_cast<uint32_t>(vk::ComponentSwizzle::eR) + component);
		}
		if (swizzle == vk::ComponentSwizzle::eOne ||
		    (swizzle == vk::ComponentSwizzle::eA && channels < 4u)) {
			ones |= 1u << component;
		}
	}
	return ones;
}

// Atomics and raw signed stores use unsigned integer views; sRGB images store through UNorm.
static vk::Format StorageViewFormat(const ShaderRecompiler::IR::ImageResource& resource,
                                    Prospero::BufferFormat format, vk::Format pixel_format) {
	if (resource.atomic64) return vk::Format::eR64Uint;
	if (resource.atomic) return vk::Format::eR32Uint;
	const auto raw_sint_format = ShaderRecompiler::IR::RawSignedStorageFormat(resource, format);
	if (raw_sint_format != Prospero::BufferFormat::kInvalid) return VulkanFormat(raw_sint_format);
	return SrgbUnormViewFormat(pixel_format);
}

// Whether a T# of `type` can be viewed with the dimension a shader declares: the image is
// created with the T#'s type and the view with the shader's.
static bool TextureTypeFitsDimension(Prospero::ImageType                       type,
                                     ShaderRecompiler::Decoder::ImageDimension dimension) {
	using Dimension = ShaderRecompiler::Decoder::ImageDimension;
	using Type      = Prospero::ImageType;
	switch (dimension) {
		case Dimension::Dim1D:
		case Dimension::Dim1DArray: return type == Type::kColor1D || type == Type::kColor1DArray;
		case Dimension::Dim2D:
		case Dimension::Dim2DArray:
			return type == Type::kColor2D || type == Type::kColor2DArray || type == Type::kCube;
		case Dimension::Dim3D: return type == Type::kColor3D;
		case Dimension::Dim2DMsaa:
		case Dimension::Dim2DMsaaArray:
			return type == Type::kColor2DMsaa || type == Type::kColor2DMsaaArray;
		default: return false;
	}
}

// The view a T# selects; nullopt for a T# the view cannot express when `optional`, which exits
// otherwise.
static std::optional<ImageViewInfo>
TextureViewInfo(const ShaderRecompiler::IR::ImageResource& resource,
                const ShaderTextureResource& descriptor, vk::Format format,
                const SurfaceFormatInfo& surface_format, bool storage, uint32_t view_levels,
                uint32_t image_layers, bool optional) {
	ImageViewInfo view {};
	view.format      = format;
	view.aspect      = vk::ImageAspectFlagBits::eColor;
	view.base_level  = descriptor.BaseLevel();
	view.level_count = view_levels;
	if (descriptor.MinLod() > descriptor.LastLevel() * 256u) {
		if (optional) {
			return std::nullopt;
		}
		EXIT("texture minimum LOD exceeds last mip level: min_lod=%u last_level=%u\n",
		     descriptor.MinLod(), descriptor.LastLevel());
	}
	const auto base_lod = view.base_level * 256u;
	if (descriptor.MinLod() > base_lod) {
		view.min_lod = descriptor.MinLod() - base_lod;
	}
	view.usage = storage ? vk::ImageUsageFlagBits::eStorage : vk::ImageUsageFlagBits::eSampled;
	const bool mapped = !storage && resource.conversion_format == Prospero::BufferFormat::kInvalid;
	if (mapped && optional && !IsValidImageSwizzle(descriptor.DstSelXYZW())) {
		return std::nullopt;
	}
	view.mapping =
	    mapped ? TextureGetComponentMapping(descriptor.DstSelXYZW(), surface_format.host_to_storage)
	           : vk::ComponentMapping {};
	switch (resource.dimension) {
		case ShaderRecompiler::Decoder::ImageDimension::Dim3D:
			view.type        = vk::ImageViewType::e3D;
			view.base_layer  = 0;
			view.layer_count = 1;
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DArray:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaaArray:
			view.type        = vk::ImageViewType::e2DArray;
			view.base_layer  = descriptor.BaseArray5();
			view.layer_count = image_layers - std::min(view.base_layer, image_layers);
			break;
		case ShaderRecompiler::Decoder::ImageDimension::Dim1D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2D:
		case ShaderRecompiler::Decoder::ImageDimension::Dim2DMsaa:
			view.type = vk::ImageViewType::e2D;
			// A T# without array slices has nothing for BASE_ARRAY to select.
			view.base_layer  = image_layers > 1u ? descriptor.BaseArray5() : 0u;
			view.layer_count = 1;
			break;
		default: EXIT("unsupported texture view dimension\n");
	}
	if (resource.dimension != ShaderRecompiler::Decoder::ImageDimension::Dim3D &&
	    view.base_layer >= image_layers) {
		if (optional) {
			return std::nullopt;
		}
		EXIT("texture base layer is out of bounds: base=%u layers=%u dimension=%u "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     view.base_layer, image_layers, static_cast<uint32_t>(resource.dimension),
		     descriptor.fields[0], descriptor.fields[1], descriptor.fields[2], descriptor.fields[3],
		     descriptor.fields[4], descriptor.fields[5], descriptor.fields[6],
		     descriptor.fields[7]);
	}
	return view;
}

// The short name of a shader stage in log lines.
static const char* ReportStageName(ShaderType stage) {
	switch (stage) {
		case ShaderType::Vertex: return "VS";
		case ShaderType::Pixel: return "PS";
		case ShaderType::Compute: return "CS";
		case ShaderType::Mesh: return "MS";
		default: return "shader";
	}
}

static bool ResolveTextureMipView(ImageInfo& info, uint32_t physical_levels, bool metadata,
                                  uint32_t view_levels, uint32_t& base_level) {
	if (!info.IsTiled()) {
		return false;
	}
	ImageInfo physical = info;
	// A view entirely past MAX_MIP addresses its own chain starting at its base mip (PPSA02110
	// compresses mip 1 through a T# that declares one level).
	if (base_level >= physical_levels) {
		const auto mip  = info.MipExtent(base_level);
		physical.extent = {mip.width, mip.height, info.IsVolume() ? mip.depth : 1u};
		physical_levels = view_levels;
	}
	physical.resources.levels = physical_levels;
	physical.UpdateSize();
	info.UpdateSize();
	const auto same_mip = [&](uint32_t target, uint32_t source) {
		return physical.mip_layout[target] == info.mip_layout[source] &&
		       physical.MipExtent(target) == info.MipExtent(source);
	};
	if (physical.first_tail_level == info.first_tail_level &&
	    physical.tiled_slice_stride == info.tiled_slice_stride &&
	    physical.data.size == info.data.size) {
		bool matches = true;
		for (uint32_t level = 0; level < physical_levels; ++level) {
			matches &= same_mip(level, level);
		}
		if (matches) {
			return true;
		}
	}
	if (metadata ||
	    (info.TransferLayers() > 1 && physical.tiled_slice_stride != info.tiled_slice_stride)) {
		return false;
	}
	// T# addresses the last mip. A view can select the same stored subresources
	// with different mip indices; inaccessible mips need no host representation.
	for (uint32_t base = 0; base + view_levels <= physical_levels; ++base) {
		bool matches = true;
		for (uint32_t i = 0; i < view_levels; ++i) {
			const auto source = base_level + i;
			const auto target = base + i;
			if (!same_mip(target, source) ||
			    (target >= physical.first_tail_level) != (source >= info.first_tail_level)) {
				matches = false;
				break;
			}
		}
		if (matches) {
			info       = std::move(physical);
			base_level = base;
			return true;
		}
	}
	return false;
}

// The checks a texture binding makes on the shader's use of the image, whatever its T#.
void RenderExecutor::ValidateTextureUse(const ShaderRecompiler::IR::ImageResource& resource) {
	if (resource.atomic64 && !m_context.GetGraphics().shader_image_int64_atomics_enabled) {
		EXIT("64-bit image atomics require shaderImageInt64Atomics\n");
	}
	if (resource.written) {
		ValidateStorageImageResource(resource);
	}
}

TextureBinding RenderExecutor::ResolveTexture(const ShaderRecompiler::IR::ImageResource&   resource,
                                              const ShaderRecompiler::IR::DescriptorValue& value,
                                              TextureSource                                source) {
	ValidateTextureUse(resource);
	auto       descriptor = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const bool storage    = resource.written;

	auto& texture_cache = m_context.GetTextureCache();
	if (descriptor.IsNull() || ShaderRecompiler::IR::DropsAtomicUpdates(resource, descriptor.Format())) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	// Image heap resolves do not follow the draws that sample them and storage access is not
	// sampling: neither reports samples.
	if (m_lod_stats && descriptor.MipStatsCntEn() && !resource.heap && !storage) {
		auto&         counter = m_mip_stats[descriptor.MipStatsCntId()];
		const uint8_t base    = descriptor.BaseLevel();
		counter.finest_level  = std::min(counter.finest_level, base);
		if (descriptor.MinLod() > base << 8u) {
			counter.clamped = true;
		} else {
			counter.unclamped = true;
		}
	}
	// Every check below that a T# can fail returns an imageless binding for an optional source.
	const bool optional = source == TextureSource::Optional;
	EXIT_IF(optional && storage);
	if (optional && static_cast<uint32_t>(descriptor.Type()) <
	                    static_cast<uint32_t>(Prospero::ImageType::kColor1D)) {
		return {};
	}
	// The view type comes from the shader's dimension and the image type from the T#; an
	// optional source (a bindless key read from guest records) may name a T# of another type,
	// whose view Vulkan does not allow.
	if (optional && !TextureTypeFitsDimension(descriptor.Type(), resource.dimension)) {
		return {};
	}

	const auto address         = descriptor.Base40();
	const auto width           = static_cast<uint32_t>(descriptor.Width5()) + 1u;
	const auto height          = static_cast<uint32_t>(descriptor.Height5()) + 1u;
	const auto base_level      = descriptor.BaseLevel();
	const auto last_level      = descriptor.LastLevel();
	const auto type            = TextureType(descriptor);
	const bool multisampled    = IsMultisampledTexture(type);
	const auto max_mip         = resource.r128 ? last_level : descriptor.MaxMip();
	const auto physical_levels = multisampled ? 1u : static_cast<uint32_t>(max_mip) + 1u;
	// IMAGE_STORE addresses BASE_LEVEL; only IMAGE_STORE_MIP selects other view mips.
	const bool single_storage_mip =
	    storage && resource.mip_mode != ShaderRecompiler::IR::ImageMipMode::Dynamic;
	auto view_levels = multisampled || single_storage_mip
	                       ? 1u
	                       : static_cast<uint32_t>(last_level - base_level) + 1u;
	auto levels =
	    multisampled ? 1u : std::max(physical_levels, base_level + view_levels);
	const auto tile       = descriptor.TileMode();
	const bool depth_tile = tile == Prospero::TileMode::kDepth;
	const bool msaa_tile  = depth_tile || tile == Prospero::TileMode::kRenderTarget;
	const bool msaa_array = type == Prospero::ImageType::kColor2DMsaaArray;
	if ((!multisampled && base_level > last_level) ||
	    (multisampled &&
	     (base_level != 0 || last_level == 0 || last_level > 3 || max_mip != last_level ||
	      !msaa_tile || (descriptor.MsaaDepth() && !depth_tile) ||
	      (!msaa_array && (descriptor.Depth() != 0 || descriptor.BaseArray5() != 0))))) {
		if (optional) {
			return {};
		}
		EXIT("unsupported texture mip view: base=%u last=%u levels=%u max=%u type=%u tile=%u "
		     "class=%u numeric=%u dimension=%u mip_mode=%u read=%d written=%d "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     base_level, last_level, levels, descriptor.MaxMip(),
		     static_cast<uint32_t>(descriptor.Type()), static_cast<uint32_t>(tile),
		     static_cast<uint32_t>(resource.resource_class),
		     static_cast<uint32_t>(resource.numeric_class),
		     static_cast<uint32_t>(resource.dimension), static_cast<uint32_t>(resource.mip_mode),
		     resource.read, resource.written, descriptor.fields[0], descriptor.fields[1],
		     descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		     descriptor.fields[6], descriptor.fields[7]);
	}
	const auto samples = multisampled ? 1u << last_level : 1u;
	const auto depth          = static_cast<uint32_t>(descriptor.Depth()) + 1u;
	const auto format         = ShaderRecompiler::IR::ReadsDepthBits(resource)
	                                ? Prospero::BufferFormat::k16UNorm
	                                : descriptor.Format();
	const auto found_format   = TextureFindSurfaceFormatInfo(format);
	if (!found_format) {
		if (optional) {
			return {};
		}
		EXIT("unknown texture format: fmt=%u dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     static_cast<uint32_t>(format), descriptor.fields[0], descriptor.fields[1],
		     descriptor.fields[2], descriptor.fields[3], descriptor.fields[4], descriptor.fields[5],
		     descriptor.fields[6], descriptor.fields[7]);
	}
	const auto& surface_format = *found_format;
	const bool sampled_numeric_class =
	    storage || resource.numeric_class ==
	                   Prospero::SampledTextureNumericClass(Prospero::RemapTextureFormat(format));
	const auto bits_view_format =
	    sampled_numeric_class ? vk::Format::eUndefined : BindlessBitsViewFormat(resource, format);
	if (!storage && resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled &&
	    !sampled_numeric_class && bits_view_format == vk::Format::eUndefined) {
		if (optional) {
			return {};
		}
		EXIT("sampled image numeric class mismatch: numeric=%u format=%u addr=0x%016" PRIx64 "\n",
		     static_cast<uint32_t>(resource.numeric_class), static_cast<uint32_t>(format), address);
	}

	const bool    volume       = type == Prospero::ImageType::kColor3D;
	const bool    layered      = type == Prospero::ImageType::kColor1DArray ||
	                             type == Prospero::ImageType::kColor2DArray ||
	                             type == Prospero::ImageType::kColor2DMsaaArray;
	auto          image_layers = layered ? depth : 1u;
	// A cube holds six faces even when DEPTH, its last face slice, ends before them (Teardown's
	// sky cube has DEPTH 0).
	if (descriptor.Type() == Prospero::ImageType::kCube) {
		image_layers = std::max(image_layers, 6u);
	}
	auto          view_base    = static_cast<uint32_t>(base_level);
	const auto pixel_format = SampledDepthCompareFormat(format, resource.depth_compare).value_or(surface_format.vk_format);
	const auto view_format =
	    storage ? StorageViewFormat(resource, format, pixel_format) : pixel_format;
	const auto              block_bytes = Prospero::BlockCompressedBytesPerBlock(format);
	TextureCache::ImageDesc desc {};
	desc.info.data         = {address, 0};
	desc.info.pixel_format = pixel_format;
	desc.info.guest_format = format;
	desc.info.type         = TextureBaseType(type);
	desc.info.extent       = {width, height, volume ? depth : 1u};
	desc.info.resources    = {levels, image_layers};
	desc.info.bytes_per_block =
	    block_bytes != 0 ? block_bytes : Prospero::NumBytesPerElement(format);
	desc.info.samples   = samples;
	desc.info.tile_mode = tile;
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		desc.info.metadata.kind = ImageMetadataKind::Dcc;
	}
	if (optional) {
		// The layouts the mip view below computes, and the shape the image must have.
		auto probe = desc.info;
		if ((desc.info.type == Prospero::ImageType::kColor1D && height != 1u) ||
		    probe.TryUpdateSize() != nullptr) {
			return {};
		}
		probe                  = desc.info;
		probe.resources.levels = physical_levels;
		if (levels > physical_levels && probe.TryUpdateSize() != nullptr) {
			return {};
		}
	}
	if (levels > physical_levels) {
		if (!ResolveTextureMipView(desc.info, physical_levels,
		                           !resource.r128 && descriptor.MetaCompress(), view_levels,
		                           view_base)) {
			// The layout stores no mip past MAX_MIP here, so a view starting in the chain ends at
			// MAX_MIP. A view whose BASE_LEVEL lies past the stored chain (a streamed texture whose
			// T# describes the full chain) samples the last stored level, and dynamic-mip views see
			// the stored levels only, instead of failing the draw.
			view_base                  = std::min<uint32_t>(base_level, max_mip);
			view_levels                = physical_levels - view_base;
			levels                     = physical_levels;
			desc.info.resources.levels = physical_levels;
			desc.info.data.size        = 0;
			desc.info.UpdateSize();
		}
	} else {
		desc.info.UpdateSize();
	}
	// A chain longer than the host image holds (a block-compressed texture whose T# names its
	// blocks keeps the level count of its texel chain, so levels past the 1x1 block remain)
	// stores the host levels only; views of the missing levels address the last stored one. A
	// host image created with them would be written past its memory by uploads of those levels.
	// The data range stays the guest chain's, so writes to the missing levels still reach it.
	if (const auto host_levels = desc.info.HostLevels(); desc.info.resources.levels > host_levels) {
		view_base                  = std::min(view_base, host_levels - 1u);
		view_levels                = std::min(view_levels, host_levels - view_base);
		desc.info.resources.levels = host_levels;
	}
	// Image heaps keep the descriptors of unmapped textures, which PS5 never samples, whatever
	// their layout.
	if (resource.heap && !m_context.IsMapped(address, desc.info.data.size)) {
		return {.layout = vk::ImageLayout::eGeneral};
	}
	if (optional && !m_context.IsMapped(address, desc.info.data.size)) {
		return {};
	}
	if (!desc.info.DataPlaced()) {
		if (optional) {
			return {};
		}
		EXIT("texture data cannot be placed: addr=0x%016" PRIx64 " size=0x%" PRIx64
		     " alignment=0x%x format=%u tile=%u extent=%ux%ux%u levels=%u "
		     "dwords=%08x,%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
		     address, desc.info.data.size, desc.info.DataAlignment(), static_cast<uint32_t>(format),
		     static_cast<uint32_t>(tile), width, height, desc.info.extent.depth, levels,
		     descriptor.fields[0], descriptor.fields[1], descriptor.fields[2], descriptor.fields[3],
		     descriptor.fields[4], descriptor.fields[5], descriptor.fields[6],
		     descriptor.fields[7]);
	}
	if (storage) {
		ValidateStorageTexture(resource, descriptor, desc.info.data.size);
	}
	if (!resource.r128 && descriptor.MetaCompress() && tile != Prospero::TileMode::kDepth) {
		TileSizeAlign metadata_size {};
		(void)TileGetDccSize(width, height, volume ? depth : image_layers,
		                     desc.info.bytes_per_block, physical_levels, tile, metadata_size,
		                     std::countr_zero(samples));
		desc.info.metadata.range         = {descriptor.MetaAddr() << 8u, metadata_size.size};
		desc.info.metadata.dcc_alpha_msb = descriptor.DccAlphaPos();
		const auto& metadata             = desc.info.metadata.range;
		if (optional &&
		    !m_context.IsMapped(metadata.address, std::max<uint64_t>(metadata.size, 1))) {
			return {};
		}
	}
	const auto view_info =
	    TextureViewInfo(resource, descriptor, view_format, surface_format, storage, view_levels,
	                    desc.info.resources.layers, optional);
	if (!view_info) {
		return {};
	}
	desc.view_info            = *view_info;
	desc.view_info.base_level = view_base;
	desc.type = storage ? TextureCache::BindingType::Storage : TextureCache::BindingType::Texture;
	desc.heap = resource.heap;

	auto id = texture_cache.FindImage(desc);
	if (!id) {
		// Another extent at the address holds it; the heap retries once an image is created.
		return {.desc = std::move(desc), .layout = vk::ImageLayout::eGeneral};
	}
	auto*      image               = &texture_cache.GetImage(id);
	const bool stencil_association = static_cast<bool>(image->depth_id);
	if (stencil_association) {
		if (storage) {
			// Shaders write the plane through an R8_UINT color copy (Image::StencilPlane).
			ValidateStorageColorView(vk::Format::eR8Uint, view_format, descriptor.DstSelXYZW());
		}
		id    = image->depth_id;
		image = &texture_cache.GetImage(id);
	} else if (image->info.IsDepth()) {
		if (optional) {
			// Optional sources sample color textures.
			return {};
		}
		if (storage) {
			EXIT("depth target cannot be bound as a storage image\n");
		}
		ValidateSampledDepthBinding(resource, descriptor, *image, pixel_format,
		                            desc.info.data.size);
	} else if (storage) {
		ValidateStorageColorView(image->info.pixel_format, view_format, descriptor.DstSelXYZW());
	} else if (optional && !IsSupportedSampledColorView(image->info.pixel_format, pixel_format,
	                                                    descriptor.DstSelXYZW())) {
		return {};
	} else {
		// Set after FindImage, whose metadata clears need the attachment-capable format.
		desc.view_info.format = bits_view_format != vk::Format::eUndefined
		                            ? bits_view_format
		                            : SampledViewFormat(m_context.GetGraphics(), format,
		                                                pixel_format, resource.skip_degamma);
		(void)SelectSampledColorView(image->info.pixel_format, desc.view_info.format,
		                             descriptor.DstSelXYZW());
	}
	return {id, nullptr, std::move(desc)};
}

bool RenderExecutor::TextureMemoEntryValid(const TextureMemoEntry& entry) {
	auto& texture_cache = m_context.GetTextureCache();
	if (texture_cache.LayoutChangedSince(entry.stamp, entry.desc.info.data.address,
	                                     entry.desc.info.data.size)) {
		return false;
	}
	const auto* image = texture_cache.m_slot_images.try_get(entry.image_id);
	return image != nullptr && image->registered && !image->binding.needs_rebind &&
	       !image->depth_id;
}

static TextureMemoKey MakeTextureMemoKey(const ShaderRecompiler::IR::ImageResource&   resource,
                                         const ShaderRecompiler::IR::DescriptorValue& value) {
	TextureMemoKey key {};
	std::copy_n(value.dwords.begin(), key.words.size(), key.words.begin());
	key.traits = uint64_t {resource.written} | uint64_t {resource.read} << 1u |
	             uint64_t {resource.atomic} << 2u | uint64_t {resource.atomic64} << 3u |
	             uint64_t {resource.r128} << 4u | uint64_t {resource.depth_compare} << 5u |
	             uint64_t {static_cast<uint8_t>(resource.resource_class)} << 8u |
	             uint64_t {static_cast<uint8_t>(resource.mip_mode)} << 16u |
	             uint64_t {static_cast<uint8_t>(resource.dimension)} << 24u |
	             uint64_t {static_cast<uint8_t>(resource.numeric_class)} << 32u |
	             uint64_t {value.dword_count} << 40u;
	return key;
}

void RenderExecutor::ResolveTextureMemo(const ShaderRecompiler::IR::ImageResource&   resource,
                                        const ShaderRecompiler::IR::DescriptorValue& value,
                                        TextureBinding&                              binding) {
	ResolveTextureMemo(resource, value, MakeTextureMemoKey(resource, value), binding);
}

void RenderExecutor::ResolveTextureMemo(const ShaderRecompiler::IR::ImageResource&   resource,
                                        const ShaderRecompiler::IR::DescriptorValue& value,
                                        const TextureMemoKey& key, TextureBinding& binding) {
	auto& texture_cache = m_context.GetTextureCache();
	// The binding is written in place: its description is about a kilobyte, and the callers keep
	// the mip-view vector's capacity.
	binding.image_view = nullptr;
	binding.layout     = vk::ImageLayout::eUndefined;
	binding.mip_views.clear();
	// A null T# binds no image (ResolveTexture's answer), so it needs neither the memo nor a
	// description: nothing reads the description of an imageless binding. GPU-selected image
	// tables pad their candidates with null descriptors, many per draw.
	if (DecodeNativeDescriptor<ShaderTextureResource>(value).IsNull()) {
		ValidateTextureUse(resource);
		binding.image_id    = {};
		binding.layout      = vk::ImageLayout::eGeneral;
		binding.memo_serial = 0;
		return;
	}
	auto* entry = binding.memo_entry != nullptr && binding.memo_epoch == m_texture_memo_epoch &&
	                      binding.memo_key == key
	                  ? static_cast<TextureMemoEntry*>(const_cast<void*>(binding.memo_entry))
	                  : nullptr;
	auto  found = m_texture_memo.end();
	auto* front = entry == nullptr
	                  ? &m_texture_memo_front[TextureMemoKeyHash {}(key) % TextureMemoFrontSize]
	                  : nullptr;
	if (front != nullptr) {
		if (front->epoch == m_texture_memo_epoch && front->key == key) {
			entry = front->entry;
		} else {
			found = m_texture_memo.find(key);
			entry = found != m_texture_memo.end() ? &found->second : nullptr;
			if (entry != nullptr) {
				*front = {key, entry, m_texture_memo_epoch};
			}
		}
	}
	if (entry != nullptr) {
		const auto now = texture_cache.LayoutNow();
		if (entry->validated == now.sequence || TextureMemoEntryValid(*entry)) {
			auto& image              = texture_cache.GetImage(entry->image_id);
			entry->stamp             = now;
			entry->validated         = now.sequence;
			image.tick_accessed_last  = texture_cache.m_gc_tick;
			image.tick_submitted_last = m_context.GetCommandScheduler().CurrentTick();
			texture_cache.TouchImage(image);
			texture_cache.MaterializeColorClear(entry->image_id, entry->desc,
			                                    entry->desc.metadata_base_layer);
			binding.image_id = entry->image_id;
			// A binding refilled with the same entry (the same stage's slot draw after draw)
			// already holds its description.
			if (binding.memo_serial != entry->serial) {
				binding.desc        = entry->desc;
				binding.memo_serial = entry->serial;
			}
			binding.memo_entry = entry;
			binding.memo_key   = key;
			binding.memo_epoch = m_texture_memo_epoch;
			return;
		}
		if (found == m_texture_memo.end()) found = m_texture_memo.find(key);
		m_texture_memo.erase(found);
		++m_texture_memo_epoch;
	}
	auto resolved      = ResolveTexture(resource, value);
	binding.image_id   = resolved.image_id;
	binding.image_view = resolved.image_view;
	binding.desc       = resolved.desc;
	binding.layout     = resolved.layout;
	// Entries whose image went away or whose memory changed layout never hit again; dropping
	// only those keeps the memo as large as the scene's live textures instead of emptying it
	// (a town binds more distinct T#s than a fixed cap held, so every lookup missed).
	if (m_texture_memo.size() >= m_texture_memo_sweep_at) {
		std::erase_if(m_texture_memo,
		              [&](const auto& item) { return !TextureMemoEntryValid(item.second); });
		++m_texture_memo_epoch;
		m_texture_memo_sweep_at = std::max(TextureMemoFirstSweep, m_texture_memo.size() * 2u);
	}
	binding.memo_serial = ++m_texture_memo_serial;
	const auto inserted = m_texture_memo.insert_or_assign(
	    key, TextureMemoEntry {binding.image_id, binding.desc, texture_cache.LayoutNow(),
	                           binding.memo_serial});
	binding.memo_entry = &inserted.first->second;
	binding.memo_key   = key;
	binding.memo_epoch = m_texture_memo_epoch;
	if (front != nullptr) {
		*front = {key, &inserted.first->second, m_texture_memo_epoch};
	}
}

static vk::Sampler NativeSampler(RenderContext&                       context,
                                 const ShaderRecompiler::IR::CompiledShaderInfo& program,
                                 uint32_t index,
                                 const ShaderRecompiler::IR::DescriptorValue& value) {
	auto        descriptor = DecodeNativeDescriptor<ShaderSamplerResource>(value);
	const auto& sampler = program.info.samplers[index];
	if (!sampler.depth_compare) {
		descriptor.fields[0] &= ~(0x7u << 12u);
	}
	if (sampler.force_point_filtering) {
		descriptor.SetPointFiltering();
	}
	return context.GetSamplerCache().GetSampler(descriptor, sampler.integer_border);
}

static vk::DescriptorBufferInfo NativeUpload(RenderContext&            context,
                                             std::span<const uint32_t> data) {
	EXIT_IF(data.empty());
	auto&      buffer = context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset = buffer.Copy(data.data(), data.size_bytes(), 256);
	return {buffer.Handle(), offset, data.size_bytes()};
}

void RenderExecutor::BindImage(ImageId id, bool storage) {
	if (!id) {
		return;
	}
	auto& image = m_context.GetTextureCache().GetImage(id);
	if (image.binding.is_bound) {
		image.binding.force_general |= image.binding.shader_write != storage;
	}
	image.binding.is_bound = true;
	image.binding.shader_write |= storage;
	m_bound_images.push_back(id);
}

void RenderExecutor::BindRenderTarget(ImageId id) {
	auto& image             = m_context.GetTextureCache().GetImage(id);
	image.binding.is_target = true;
	m_bound_images.push_back(id);
}

void RenderExecutor::ResetBindings() {
	for (const auto id: m_bound_images) {
		m_context.GetTextureCache().m_slot_images[id].binding = {};
	}
	m_bound_images.clear();
}

void RenderExecutor::PrepareBindings(const ShaderStageRuntime& runtime,
                                     PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(!runtime);
	const auto& program  = *runtime.program;
	const auto& snapshot = *runtime.resources;
	prepared.runtime = &runtime;
	prepared.gds = {nullptr, 0, VK_WHOLE_SIZE};
	prepared.flattened_srt = {};
	prepared.shader_data_buffer = {};
	prepared.shared_memory = {};
	prepared.images.resize(program.info.images.size());
	prepared.samplers.clear();
	prepared.shader_data.clear();
	// A stage often binds one T# several times (a GPU-selected table lists a texture once per
	// key that selects it): a repeated T# with the same resource traits copies the first one's
	// resolution, and RebindImages and CommitBindings copy its view and layout.
	const auto image_count = program.info.images.size();
	size_t     seen_mask   = 0;
	if (image_count > 1) {
		const auto capacity = std::bit_ceil(image_count * 2);
		if (m_seen_textures.size() < capacity) {
			m_seen_textures.resize(capacity);
		}
		seen_mask = capacity - 1;
		++m_seen_stamp;
	}
	// Candidates of GPU-selected tables the shader has long stopped selecting bind as null
	// descriptors; such a binding takes no part in the repeated-T# sharing below.
	m_context.GetSelectionFeedback().PrepareStage(program, snapshot, m_selection_words,
	                                              m_demoted_images);
	for (uint32_t i = 0; i < image_count; i++) {
		// Texture cache lines about this resolution name the binding.
		const ExtentReport::SourceScope source_scope({ReportStageName(program.stage),
		                                              program.shader_hash, i,
		                                              static_cast<uint32_t>(image_count)});
		auto&       binding  = prepared.images[i];
		const auto& resource = program.info.images[i];
		const auto& value    = snapshot.images[i];
		if (resource.heap) {
			binding = {};
			continue;
		}
		if (!m_demoted_images.empty() && m_demoted_images[i] != 0) {
			// Keeps the memo fields: the binding resolves through them once it binds again.
			binding.image_id   = {};
			binding.image_view = nullptr;
			binding.mip_views.clear();
			binding.same_as = UINT32_MAX;
			continue;
		}
		binding.same_as = UINT32_MAX;
		const auto key  = MakeTextureMemoKey(resource, value);
		if (seen_mask != 0 && !DecodeNativeDescriptor<ShaderTextureResource>(value).IsNull()) {
			const auto hash = TextureMemoKeyHash {}(key);
			for (auto probe = hash;; probe++) {
				auto& seen = m_seen_textures[probe & seen_mask];
				if (seen.stamp != m_seen_stamp) {
					seen = {m_seen_stamp, hash, i};
					break;
				}
				if (seen.hash == hash && prepared.images[seen.index].memo_key == key) {
					const auto& first  = prepared.images[seen.index];
					binding.image_id   = first.image_id;
					binding.image_view = nullptr;
					binding.layout     = vk::ImageLayout::eUndefined;
					binding.mip_views.clear();
					if (binding.memo_serial != first.memo_serial) {
						binding.desc        = first.desc;
						binding.memo_serial = first.memo_serial;
					}
					binding.memo_entry = first.memo_entry;
					binding.memo_key   = first.memo_key;
					binding.memo_epoch = first.memo_epoch;
					binding.same_as    = seen.index;
					break;
				}
			}
		}
		if (binding.same_as == UINT32_MAX) {
			ResolveTextureMemo(resource, value, key, binding);
		}
		BindImage(binding.image_id, binding.desc.type == TextureCache::BindingType::Storage);
	}
	prepared.bindless_heaps.clear();
	prepared.bindless_srt.clear();
	if (!snapshot.bindless_uses.empty()) {
		PrepareBindlessHeaps(prepared);
	}
	prepared.samplers.reserve(program.info.samplers.size());
	for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
		prepared.samplers.push_back(NativeSampler(
		    m_context, program, i, snapshot.samplers[program.info.samplers[i].snapshot_index]));
	}
	prepared.shader_data.reserve(program.bindings.ShaderDataDwords());
	for (const auto reg: program.info.user_data_registers) {
		prepared.shader_data.push_back(snapshot.user_data[reg - program.user_data_base]);
	}
	prepared.shader_data.resize(program.bindings.ShaderDataDwords());
	if (!m_selection_words.empty()) {
		std::ranges::copy(m_selection_words,
		                  prepared.shader_data.begin() + program.bindings.selection_dword);
	}
	if (program.bindings.descriptor_counts[static_cast<size_t>(BindingKind::Gds)] != 0) {
		prepared.gds.buffer = m_context.GetBufferCache().GetGdsBuffer()->Handle();
	}
}

void RenderExecutor::FindBuffers(std::span<PreparedBindings* const> stages) {
	KYTY_PROFILER_FUNCTION();
	auto& cache = m_context.GetBufferCache();
	for (auto* stage: stages) {
		auto&       prepared = *stage;
		const auto& program  = *prepared.runtime->program;
		const auto& snapshot = *prepared.runtime->resources;
		const auto& layout   = program.bindings;
		prepared.buffer_sources.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
		if (layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)] == 0) {
			continue;
		}
		for (uint32_t resource = 0; resource < program.info.buffers.size(); ++resource) {
			const auto& metadata = program.info.buffers[resource];
			if (metadata.descriptor_index == UINT32_MAX) continue;
			auto& source = prepared.buffer_sources[metadata.descriptor_index];
			const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(snapshot.buffers[resource]);
			const auto address = descriptor.Base48();
			auto size = BufferBindingSize(metadata, descriptor);
			if (address == 0 || size == 0) {
				source = {};
				continue;
			}
			if (descriptor.NumRecords() == UINT32_MAX) {
				if (program.info.buffers[resource].written) {
					// Sentinel write ranges end before tables captured by any bound stage.
					for (const auto* reader: stages) {
						for (const auto [read_address, read_size]: reader->runtime->resources->specialization_reads) {
							if (read_size == 0) continue;
							if (read_address > address) {
								size = std::min(size, read_address - address);
							} else if (address - read_address < read_size) {
								EXIT("scalar resource reads overlap a shader buffer write\n");
							}
						}
					}
				}
				//  PPSA15246
				const auto& graphics = m_context.GetGraphics();
				const auto  limit =
				    uint64_t {graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange} -
				    (graphics.StorageMinAlignment() - 1);
				size = Libs::LibKernel::Memory::ClampRangeSize(
				    address, std::min({size, uint64_t {256} * 1024 * 1024, limit}));
			} else if (size >= (uint64_t {1} << 30u)) {
				//  PPSA18026
				// Finite descriptors can span sparse PRT holes; oversized pool windows are mapped
				// in pieces, so they end at their last committed range.
				size = Libs::LibKernel::Memory::ClampRangeSize(address, size, true);
			}
			source = {address, size, {}};
			if (metadata.written) {
				m_context.GetTextureCache().PrepareGpuBufferWrite(address, size);
			}
		}
	}
	// Preparing a write can reserve buffers for image contents, so the buffers are found last.
	for (auto* stage: stages) {
		for (auto& source: stage->buffer_sources) {
			if (source.address != 0 && source.size != 0) {
				source.id = cache.FindBuffer(source.address, source.size);
			}
		}
	}
}

void RenderExecutor::RebindBuffers(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program  = *prepared.runtime->program;
	const auto& snapshot = *prepared.runtime->resources;
	const auto& layout   = program.bindings;

	prepared.buffers.resize(layout.descriptor_counts[static_cast<size_t>(BindingKind::Buffers)]);
	prepared.buffer_devices.resize(prepared.buffers.size());
	// The uploads of the stage's buffers share their barriers.
	const auto batch = m_context.GetCommandScheduler().Current().BatchCopies();
	std::fill(prepared.shader_data.begin() + layout.memory_offset_dword,
	          prepared.shader_data.end(), 0);
	auto pack_memory_offset = [&](uint32_t index, uint32_t offset) {
		const auto dword = layout.memory_offset_dword + index / 4u;
		const auto shift = (index % 4u) * 8u;
		prepared.shader_data[dword] |= offset << shift;
	};
	for (const auto& resource: program.info.buffers) {
		const auto index = resource.descriptor_index;
		if (index == UINT32_MAX) continue;
		uint32_t buffer_offset = 0;
		prepared.buffers[index] =
		    NativeStorageBuffer(m_context, prepared.buffer_sources[index], resource, buffer_offset,
		                        prepared.buffer_devices[index]);
		pack_memory_offset(index, buffer_offset);
		// Null bindings allow 0 bytes, not the shared null buffer's 16, so no store reaches it.
		prepared.shader_data[layout.MemorySizeDword() + index] =
		    static_cast<uint32_t>(prepared.buffer_sources[index].size + buffer_offset);
	}
	ShaderRecompiler::IR::FillBufferStrides(program.info, layout, snapshot, prepared.shader_data);
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::FlattenedSrt)] != 0) {
		prepared.flattened_srt = NativeUpload(m_context, prepared.bindless_srt.empty()
		                                                     ? snapshot.flattened_srt
		                                                     : prepared.bindless_srt);
	}
	if (layout.descriptor_counts[static_cast<size_t>(BindingKind::ShaderData)] != 0) {
		prepared.shader_data_buffer = NativeUpload(m_context, prepared.shader_data);
	}
}

void RenderExecutor::RebindImages(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program       = *prepared.runtime->program;
	const auto& snapshot      = *prepared.runtime->resources;
	auto&       images        = prepared.images;
	auto&       texture_cache = m_context.GetTextureCache();
	// Acquire each view before a later overlapping descriptor can replace its image.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!images[i].image_id) continue;
		const ExtentReport::SourceScope source_scope(
		    {ReportStageName(program.stage), program.shader_hash, i,
		     static_cast<uint32_t>(program.info.images.size())});
		auto& old_image = texture_cache.m_slot_images[images[i].image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			ResolveTextureMemo(program.info.images[i], snapshot.images[i], images[i]);
			BindImage(images[i].image_id,
			          images[i].desc.type == TextureCache::BindingType::Storage);
		}
		auto& binding = images[i];
		if (binding.same_as < i) {
			// The first binding of the T# already acquired the view (and resolved again
			// above if its image needed it).
			const auto& first = images[binding.same_as];
			if (first.image_id == binding.image_id && first.memo_serial == binding.memo_serial) {
				binding.image_view = first.image_view;
				binding.mip_views  = first.mip_views;
				continue;
			}
			binding.same_as = UINT32_MAX;
		}
		binding.mip_views.clear();
		const auto& resource = program.info.images[i];
		if (resource.mip_mode == ShaderRecompiler::IR::ImageMipMode::Dynamic) {
			EXIT_IF(resource.mip_count == 0u ||
			        resource.mip_count != binding.desc.view_info.level_count);
			binding.mip_views.reserve(resource.mip_count);
			for (uint32_t mip = 0; mip < resource.mip_count; mip++) {
				auto desc = binding.desc;
				desc.view_info.base_level += mip;
				desc.view_info.level_count = 1;
				// The shader selects the mip after applying the guest minimum LOD.
				desc.view_info.min_lod = 0;
				binding.mip_views.push_back(texture_cache.FindTexture(binding.image_id, desc));
			}
			binding.image_view = binding.mip_views.front();
		} else {
			binding.image_view = texture_cache.FindTexture(binding.image_id, binding.desc);
		}
	}
}

// A heap is the records of one V# a stage reaches T#s through (ResourceSnapshot::BindlessUse);
// its region and entry count go into the stage's copy of the flattened SRT.
void RenderExecutor::PrepareBindlessHeaps(PreparedBindings& prepared) {
	KYTY_PROFILER_FUNCTION();
	const auto& program  = *prepared.runtime->program;
	const auto& snapshot = *prepared.runtime->resources;
	auto&       table    = m_context.GetBindlessTable();
	if (!table.Enabled()) {
		EXIT("bindless images need descriptor indexing with update-after-bind sampled images\n");
	}
	auto& translation = table.Translation();
	EnsureBindlessPlaceholder();
	prepared.bindless_srt.assign(snapshot.flattened_srt.begin(), snapshot.flattened_srt.end());
	for (const auto& use: snapshot.bindless_uses) {
		EXIT_IF(use.layer_count == 0 || use.mapping_offset + 1u >= prepared.bindless_srt.size());
		auto* words = prepared.bindless_srt.data() + use.mapping_offset;
		// Keys past the heap's entries sample the placeholder (EmitBindlessSlot).
		constexpr uint64_t max_entries = BindlessTable::Entries / 4u;
		const auto records = static_cast<uint32_t>(std::min<uint64_t>(
		    use.record_stride == 0 ? 1u : use.size / use.record_stride,
		    max_entries / use.layer_count));
		const BindlessTranslation::HeapKey key {use.base,         use.record_stride,
		                                        use.pointer_offset, use.table_offset,
		                                        use.layer_stride, use.layer_count};
		const auto heap = translation.FindOrCreateHeap(key, records);
		if (heap == BindlessTranslation::NoHeap) {
			m_bindless_heap_refused = true;
			static bool reported = false;
			if (!std::exchange(reported, true)) {
				LOGF("bindless translation table is full; keys of heap 0x%016" PRIx64
				     " sample the placeholder\n",
				     use.base);
			}
			words[0] = 0;
			words[1] = 0;
			continue;
		}
		if (heap >= m_bindless_resources.size()) {
			m_bindless_resources.resize(heap + 1u);
			m_bindless_resources[heap] = program.info.images[use.resource];
			FillBindlessHeap(heap);
		}
		const auto& found = translation.GetHeap(heap);
		words[0]          = found.region;
		words[1]          = found.Entries();
		if (std::ranges::find(prepared.bindless_heaps, heap) == prepared.bindless_heaps.end()) {
			prepared.bindless_heaps.push_back(heap);
		}
	}
}

void RenderExecutor::EnsureBindlessPlaceholder() {
	// Unresolved keys sample a native null descriptor, as unbound textures do.
	if (m_bindless_placeholder_ready) return;
	m_context.GetBindlessTable().WriteSlot(BindlessTranslation::PlaceholderSlot, nullptr,
	                                       vk::ImageLayout::eGeneral);
	m_bindless_placeholder_ready = true;
}

// Every image a key of the draw's heaps resolved to is sampled in read-only layout; an image
// the draw also renders to keeps its attachment layout, as an enumerated binding would.
void RenderExecutor::CommitBindlessImages(const PreparedBindings& prepared,
                                          vk::CommandBuffer       vk_buffer) {
	KYTY_PROFILER_FUNCTION();
	auto& cache       = m_context.GetTextureCache();
	auto& translation = m_context.GetBindlessTable().Translation();
	if (cache.DeletionEpoch() != m_bindless_deletion_epoch) {
		ValidateBindlessSlots();
	}
	for (const auto heap: prepared.bindless_heaps) {
		for (const auto slot: translation.GetHeap(heap).slots) {
			auto& image = cache.GetImage(translation.GetSlot(slot).image);
			if (image.binding.is_target) continue;
			image.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead,
			              {}, vk_buffer);
		}
	}
}

// Slots of images the texture cache deleted go back to the placeholder; their keys resolve
// again when a shader next flags them. The cache reuses a deleted image's id for the next image
// it inserts, so a slot is still valid only while that id holds the image of the slot's serial:
// a slot kept for another image would leave the view of the deleted one in the table, and its
// memory is freed once the cache's recycled backings are trimmed.
void RenderExecutor::ValidateBindlessSlots() {
	auto& cache       = m_context.GetTextureCache();
	auto& table       = m_context.GetBindlessTable();
	auto& translation = table.Translation();
	m_bindless_deletion_epoch = cache.DeletionEpoch();
	for (uint32_t slot = BindlessTranslation::PlaceholderSlot + 1u; slot < translation.SlotCount();
	     ++slot) {
		const auto& entry = translation.GetSlot(slot);
		if (!entry.InUse()) continue;
		const auto* image = cache.m_slot_images.try_get(entry.image);
		if (image != nullptr && image->serial == entry.serial &&
		    (image->registered || image->info.data.Empty())) {
			continue;
		}
		table.WriteSlot(slot, nullptr, vk::ImageLayout::eGeneral);
		// Commands recorded so far may still read the slot (see FreeSlot).
		translation.FreeSlot(slot, m_context.GetCommandScheduler().CurrentTick());
	}
	table.FlushTranslation();
}

// Freed slots whose freeing tick the GPU finished can take other images.
void RenderExecutor::ReleaseBindlessSlots() {
	auto& scheduler = m_context.GetCommandScheduler();
	m_context.GetBindlessTable().Translation().ReleaseSlots(
	    [&scheduler](uint64_t tick) { return scheduler.IsFree(tick); });
}

// The slot of the T# a key names: the record's pointer, then the layer's T# behind it, read
// from guest memory as the shader would. Anything unreadable or unsupported is the placeholder.
uint32_t RenderExecutor::ResolveBindlessKey(uint32_t                            heap,
                                            const BindlessTranslation::Request& request) {
	auto&       table       = m_context.GetBindlessTable();
	auto&       translation = table.Translation();
	const auto& key         = translation.GetHeap(heap).key;
	uint64_t    pointer     = 0;
	const auto  record = key.base + uint64_t {request.record} * key.record_stride;
	if (key.pointer_offset == ShaderRecompiler::IR::BindlessUse::NoPointer) {
		// The record holds the T# block itself.
		pointer = record;
	} else {
		const bool readable = LibKernel::Memory::TryReadBacking(record + key.pointer_offset, &pointer,
		                                                        sizeof(pointer));
		// The shader sign-extends bit 47; the bits above it carry what the game stores there.
		pointer = static_cast<uint64_t>(static_cast<int64_t>(pointer << 16u) >> 16u);
		if (!readable || pointer == 0) {
			return BindlessPlaceholder(BindlessPlaceholderReason::NoPointer);
		}
	}
	ShaderRecompiler::IR::DescriptorValue value;
	value.dword_count = static_cast<uint32_t>(value.dwords.size());
	const auto descriptor = pointer + uint64_t {request.layer} * key.layer_stride + key.table_offset;
	if (!LibKernel::Memory::TryReadBacking(descriptor, value.dwords.data(), sizeof(value.dwords))) {
		return BindlessPlaceholder(BindlessPlaceholderReason::UnreadableTsharp);
	}
	// Whatever the record names now, a later change of it resolves the key again; a record of a
	// pointer heap is reached through another, and those heaps are rebuilt by the games that
	// use them (Ghost of Yotei).
	if (key.pointer_offset == ShaderRecompiler::IR::BindlessUse::NoPointer) {
		WatchBindlessRecord(heap, request, descriptor, value.dwords);
	}
	if (DecodeNativeDescriptor<ShaderTextureResource>(value).IsNull()) {
		return BindlessPlaceholder(BindlessPlaceholderReason::NullTsharp);
	}
	EXIT_IF(heap >= m_bindless_resources.size());
	// A T# a plain binding would refuse keeps the placeholder: the key may name a record the
	// game never meant to sample.
	const auto tsharp  = DecodeNativeDescriptor<ShaderTextureResource>(value);
	const auto type    = tsharp.Type();
	const bool layered = type == Prospero::ImageType::kColor1DArray ||
	                     type == Prospero::ImageType::kColor2DArray ||
	                     type == Prospero::ImageType::kColor2DMsaaArray ||
	                     type == Prospero::ImageType::kCube;
	const auto layers  = layered ? static_cast<uint32_t>(tsharp.Depth()) + 1u : 1u;
	if (tsharp.BaseArray5() >= layers || tsharp.MinLod() > tsharp.LastLevel() * 256u ||
	    tsharp.BaseLevel() > tsharp.LastLevel()) {
		static uint32_t reported = 0;
		if (reported++ < 8u) {
			LOGF("bindless key names an unsupported T#: %08x %08x %08x %08x %08x %08x %08x %08x\n",
			     value.dwords[0], value.dwords[1], value.dwords[2], value.dwords[3],
			     value.dwords[4], value.dwords[5], value.dwords[6], value.dwords[7]);
		}
		return BindlessPlaceholder(BindlessPlaceholderReason::UnsupportedTsharp);
	}
	auto&                           cache = m_context.GetTextureCache();
	const ExtentReport::SourceScope source_scope(
	    {nullptr, 0, static_cast<uint32_t>(heap), 0, true});
	auto binding = ResolveTexture(m_bindless_resources[heap], value, TextureSource::Optional);
	if (!binding.image_id) {
		static uint32_t reported = 0;
		if (reported++ < 8u) {
			LOGF("bindless key names a T# that cannot be bound: %08x %08x %08x %08x %08x %08x "
			     "%08x %08x\n",
			     value.dwords[0], value.dwords[1], value.dwords[2], value.dwords[3],
			     value.dwords[4], value.dwords[5], value.dwords[6], value.dwords[7]);
		}
		return BindlessPlaceholder(BindlessPlaceholderReason::NotBindable);
	}
	auto& image = cache.GetImage(binding.image_id);
	if (image.info.IsDepth() || image.info.data.Empty()) {
		return BindlessPlaceholder(BindlessPlaceholderReason::DepthOrEmptyImage);
	}
	const auto bits_view_format =
	    BindlessBitsViewFormat(m_bindless_resources[heap], binding.desc.info.guest_format);
	const bool bits_view = bits_view_format != vk::Format::eUndefined &&
	                       binding.desc.view_info.format == bits_view_format;
	m_bindless_report.bits_views += bits_view ? 1u : 0u;
	const auto view = cache.FindTexture(binding.image_id, binding.desc);
	const auto handle = reinterpret_cast<uint64_t>(static_cast<VkImageView>(view));
	auto       slot   = translation.FindSlot(binding.image_id, image.serial, handle);
	if (slot == BindlessTranslation::NoSlot) {
		const auto ones =
		    bits_view ? BindlessBitsViewOnes(bits_view_format, binding.desc.view_info.mapping) : 0u;
		slot = translation.AllocateSlot(binding.image_id, image.serial, handle, ones);
		if (slot == BindlessTranslation::NoSlot && translation.HeldSlots() != 0) {
			ReleaseBindlessSlots();
			slot = translation.AllocateSlot(binding.image_id, image.serial, handle, ones);
		}
		if (slot == BindlessTranslation::NoSlot) {
			static bool reported = false;
			if (!std::exchange(reported, true)) {
				LOGF("bindless image slots are exhausted; later keys sample the placeholder\n");
			}
			return BindlessPlaceholder(BindlessPlaceholderReason::NoFreeSlot);
		}
		table.WriteSlot(slot, view, vk::ImageLayout::eShaderReadOnlyOptimal);
	}
	auto&      resolved = m_bindless_resolved[pointer + key.table_offset];
	const auto layer    = std::ranges::find(resolved, request.layer, &BindlessResolved::layer);
	if (layer == resolved.end()) {
		resolved.push_back({request.layer, slot, binding.image_id, image.serial});
	} else {
		// The key resolved before to an image that has gone since.
		*layer = {request.layer, slot, binding.image_id, image.serial};
	}
	return slot;
}

// A new heap's records point at material blocks whose keys may have resolved through an
// earlier heap: those translations are written right away.
void RenderExecutor::FillBindlessHeap(uint32_t heap) {
	auto&       table       = m_context.GetBindlessTable();
	auto&       translation = table.Translation();
	const auto& found       = translation.GetHeap(heap);
	const auto  key         = found.key;
	bool        filled      = false;
	for (uint32_t record = 0; record < found.records; ++record) {
		uint64_t   pointer = key.base + uint64_t {record} * key.record_stride;
		if (key.pointer_offset != ShaderRecompiler::IR::BindlessUse::NoPointer) {
			if (!LibKernel::Memory::TryReadBacking(pointer + key.pointer_offset, &pointer,
			                                       sizeof(pointer))) continue;
			pointer = static_cast<uint64_t>(static_cast<int64_t>(pointer << 16u) >> 16u);
		}
		const auto resolved = m_bindless_resolved.find(pointer + key.table_offset);
		if (pointer == 0 || resolved == m_bindless_resolved.end()) continue;
		for (const auto& entry: resolved->second) {
			const auto& slot = translation.GetSlot(entry.slot);
			if (entry.layer >= key.layer_count || !slot.InUse() || slot.image != entry.image ||
			    slot.serial != entry.serial) {
				continue;
			}
			translation.Translate(found.region + record * key.layer_count + entry.layer, entry.slot);
			filled = true;
		}
	}
	if (filled) {
		table.FlushTranslation();
	}
}

// Translation regions are append-only, and heaps are keyed by guest address: a game that
// writes its material records to per-frame memory (Ghost of Yotei) adds heaps every frame, and
// after about fifteen minutes no new heap fits. Its keys then sample the placeholder, and
// shaders that compute memory addresses from the texels they read fault on the GPU. Once the
// table is half full, or a heap did not fit, the heaps are dropped at the next flip after every
// submission that may read them has completed; they are recreated (and refilled from the
// resolved keys) by the draws that use them next.
void RenderExecutor::ResetFullBindlessTable() {
	auto& table       = m_context.GetBindlessTable();
	auto& translation = table.Translation();
	if (!m_bindless_heap_refused && translation.UsedEntries() <= translation.Capacity() / 2u) {
		return;
	}
	LOGF("bindless translation table: %u of %u entries used%s; dropping its heaps\n",
	     translation.UsedEntries(), translation.Capacity(),
	     m_bindless_heap_refused ? " and a heap did not fit" : "");
	m_context.GetCommandScheduler().Finish();
	table.Reset();
	m_bindless_resources.clear();
	m_bindless_watches.clear();
	m_bindless_heap_refused = false;
}

void RenderExecutor::ResolveBindlessImages(CommandBuffer& buffer) {
	auto& table = m_context.GetBindlessTable();
	if (!table.Created()) {
		return;
	}
	KYTY_PROFILER_FUNCTION();
	constexpr uint32_t budget = 512;
	buffer.EndRendering();
	ResetFullBindlessTable();
	ReleaseBindlessSlots();
	table.MakeFeedbackVisible(buffer.Handle());
	m_bindless_feedback.clear();
	table.TakeFeedback(m_bindless_feedback, budget);
	auto& translation = table.Translation();
	auto& cache       = m_context.GetTextureCache();
	if (cache.DeletionEpoch() != m_bindless_deletion_epoch) {
		ValidateBindlessSlots();
	}
	// A resolved image is sampled through its slot without a lookup, so guest writes to it
	// (streamed-in texture data) are picked up here, once per frame.
	for (uint32_t slot = BindlessTranslation::PlaceholderSlot + 1u; slot < translation.SlotCount();
	     ++slot) {
		if (translation.GetSlot(slot).InUse()) {
			cache.UpdateImage(translation.GetSlot(slot).image);
		}
	}
	for (const auto entry: m_bindless_feedback) {
		BindlessTranslation::Request request;
		if (!translation.Decode(entry, request)) continue;
		const auto slot = ResolveBindlessKey(request.heap, request);
		++m_bindless_report.resolved;
		m_bindless_report.placeholder += slot == BindlessTranslation::PlaceholderSlot ? 1u : 0u;
		translation.Translate(entry, slot);
	}
	RecheckBindlessRecords();
	if (m_context.GetGraphics().memory_reclaim != MemoryReclaim::Mode::Off) {
		// Shaders of the next frame sample these images before anything touches them.
		for (uint32_t slot = BindlessTranslation::PlaceholderSlot + 1u;
		     slot < translation.SlotCount(); ++slot) {
			if (translation.GetSlot(slot).InUse()) {
				if (auto* image = cache.m_slot_images.try_get(translation.GetSlot(slot).image)) {
					image->bindless_tick = cache.m_gc_tick;
				}
			}
		}
	}
	table.FlushTranslation();
	ReportBindlessImages(Common::DiagnosticMarker::TakePending());
}

void RenderExecutor::WatchBindlessRecord(uint32_t heap, const BindlessTranslation::Request& request,
                                         uint64_t address, const std::array<uint32_t, 8>& dwords) {
	auto&      watches = m_bindless_watches;
	const auto found   = std::ranges::lower_bound(
	    watches, std::pair {address, heap}, {},
	    [](const BindlessWatch& watch) { return std::pair {watch.address, watch.heap}; });
	if (found != watches.end() && found->address == address && found->heap == heap) {
		found->record  = request.record;
		found->layer   = request.layer;
		found->dwords  = dwords;
		found->dropped = false;
		return;
	}
	if (watches.size() >= BindlessWatchLimit) {
		++m_bindless_report.watch_overflow;
		return;
	}
	watches.insert(found, {address, heap, request.record, request.layer, dwords});
}

// Once a frame the T# blocks of watched keys are read (consecutive records in pieces of up to
// 64 KiB) and compared with what their keys were resolved from. A changed record resolves its
// key again, up to BindlessRecheckPerFrame a frame; the others wait for the next frame. A key
// whose entry went pending (its slot's image is gone) or whose heap is gone stops being watched:
// a flag from the GPU resolves and watches it again.
void RenderExecutor::RecheckBindlessRecords() {
	auto& watches = m_bindless_watches;
	if (watches.empty()) {
		return;
	}
	auto&          translation  = m_context.GetBindlessTable().Translation();
	constexpr auto record_bytes = sizeof(BindlessWatch::dwords);
	constexpr auto piece_limit  = uint64_t {0x10000};
	auto&          bytes        = m_bindless_record_bytes;
	uint32_t       budget       = BindlessRecheckPerFrame;
	bool           dropped      = false;
	for (size_t first = 0; first < watches.size();) {
		const auto start = watches[first].address;
		auto       end   = first + 1u;
		while (end < watches.size() && watches[end].address + record_bytes - start <= piece_limit) {
			++end;
		}
		const auto size = watches[end - 1u].address + record_bytes - start;
		bytes.resize(size);
		if (!LibKernel::Memory::TryReadBacking(start, bytes.data(), size)) {
			first = end;
			continue;
		}
		for (auto index = first; index < end; ++index) {
			auto& watch = watches[index];
			if (std::memcmp(bytes.data() + (watch.address - start), watch.dwords.data(),
			                record_bytes) == 0) {
				continue;
			}
			const auto entry = translation.EntryOf(watch.heap, watch.record, watch.layer);
			if (entry == BindlessTranslation::NoEntry ||
			    translation.EntryValue(entry) == ShaderRecompiler::IR::BindlessPending) {
				watch.dropped = true;
				dropped       = true;
				continue;
			}
			++m_bindless_report.changed;
			if (budget == 0) {
				continue;
			}
			--budget;
			++m_bindless_report.retranslated;
			// The new resolution refreshes the watched block.
			std::memcpy(watch.dwords.data(), bytes.data() + (watch.address - start), record_bytes);
			const BindlessTranslation::Request request {watch.heap, watch.record, watch.layer};
			const auto                         slot = ResolveBindlessKey(watch.heap, request);
			m_bindless_report.to_placeholder +=
			    slot == BindlessTranslation::PlaceholderSlot ? 1u : 0u;
			translation.Retranslate(entry, slot);
		}
		first = end;
	}
	if (dropped) {
		std::erase_if(watches, [](const BindlessWatch& watch) { return watch.dropped; });
	}
}

// A line when BindlessReportSchedule says so while keys resolve or image bindings were left
// unbound (RebindReplacedImages), and after every marker: what the keys resolved to since the
// last line, and how many watched keys sample the placeholder now
// (a key whose image went missing stays there until its record changes or the GPU flags it).
// The occlusion query line beside it counts the guest queries that ended with no samples: the
// guest may cull what they cover.
void RenderExecutor::ReportBindlessImages(uint32_t marker) {
	auto& report = m_bindless_report;
	++report.frames;
	if (!m_bindless_report_schedule.Due(std::chrono::steady_clock::now(), marker != 0)) return;
	const auto at_marker = marker != 0 ? fmt::format(" at marker {}", marker) : std::string();
	if (report.resolved != 0 || report.changed != 0 || report.unbound != 0 || marker != 0) {
		const auto& translation         = m_context.GetBindlessTable().Translation();
		size_t      watched_placeholder = 0;
		for (const auto& watch: m_bindless_watches) {
			const auto entry = translation.EntryOf(watch.heap, watch.record, watch.layer);
			if (entry != BindlessTranslation::NoEntry &&
			    translation.EntryValue(entry) == BindlessTranslation::PlaceholderSlot) {
				++watched_placeholder;
			}
		}
		std::string reasons;
		for (size_t reason = 0; reason < report.reasons.size(); reason++) {
			if (report.reasons[reason] != 0) {
				reasons +=
				    fmt::format("{}{} {}", reasons.empty() ? "" : ", ", report.reasons[reason],
				                BindlessPlaceholderReasonNames[reason]);
			}
		}
		LOGF("Bindless images%s: %" PRIu64 " keys resolved in %" PRIu64 " frames, %" PRIu64
		     " to the placeholder, %" PRIu64 " through the float view of integer texels; %" PRIu64
		     " watched records changed, %" PRIu64 " keys resolved again (%" PRIu64
		     " to the placeholder), %zu records watched%s, %zu of them on the placeholder; %" PRIu64
		     " image bindings left unbound; placeholder results by reason, also of keys resolved "
		     "again: %s\n",
		     at_marker.c_str(), report.resolved, report.frames, report.placeholder,
		     report.bits_views, report.changed, report.retranslated, report.to_placeholder,
		     m_bindless_watches.size(), report.watch_overflow != 0 ? " (watch list full)" : "",
		     watched_placeholder, report.unbound, reasons.empty() ? "none" : reasons.c_str());
	}
	auto& queries = m_context.GetOcclusionQueries();
	if (queries.Enabled()) {
		const auto counts = queries.TakeQueryCounts();
		if (counts.ended != 0 || marker != 0) {
			LOGF("Occlusion queries%s: %" PRIu64 " guest queries ended, %" PRIu64
			     " of them with no samples\n",
			     at_marker.c_str(), counts.ended, counts.empty);
		}
	}
	// Texture copies beside GPU-written images (TextureCache::CopyTextureBeside) since the last
	// line: each took the image's texels when the copy's texture was looked up.
	const auto copies = m_context.GetTextureCache().TakeCopyWindow();
	if (copies.copies != 0 || marker != 0) {
		std::string named;
		for (size_t i = 0; i < copies.named_count; i++) {
			const auto& copy = copies.named[i];
			char        source[96];
			ExtentReport::FormatSource(copy.request, source, sizeof(source));
			named += fmt::format(
			    "{}0x{:016x} {}x{}x{} copy of {}x{}x{} {} (guest {}) {}", i == 0 ? "; " : ", ",
			    copy.address, copy.copy.width, copy.copy.height, copy.copy.depth, copy.source.width,
			    copy.source.height, copy.source.depth,
			    vk::to_string(static_cast<vk::Format>(copy.format)), copy.guest, source);
		}
		LOGF("Texture copies beside GPU-written images%s: %" PRIu64 " copies (%" PRIu64
		     " of them again after a newer write) of %zu%s distinct images since the previous "
		     "line%s\n",
		     at_marker.c_str(), copies.copies, copies.again, copies.distinct,
		     copies.full ? "+" : "", named.c_str());
	}
	report = {};
}

void RenderExecutor::PrepareGraphicsBindings(std::span<PreparedBindings* const> stages,
                                             std::span<RenderColorInfo>         colors,
                                             RenderDepthInfo&                   depth) {
	bool uses_dma        = false;
	bool address_writes  = false;
	bool uses_image_heap = false;
	FindBuffers(stages);
	for (auto* stage: stages) {
		uses_dma |= stage->runtime->program->info.ReadsMemoryByAddress();
		address_writes |= stage->runtime->program->has_address_writes;
		uses_image_heap |= stage->runtime->program->info.uses_image_heap;
	}
	if (uses_dma) {
		m_context.PrepareBda(address_writes);
	}
	if (uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	for (auto* stage: stages) {
		RebindImages(*stage);
	}
	auto& cache = m_context.GetTextureCache();
	for (auto& target: colors) {
		EXIT_IF(!target.image_id);
		auto& old_image = cache.m_slot_images[target.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			target.desc.view_info.base_level = target.guest_mip_level;
			target.desc.view_info.base_layer = target.guest_array_layer;
			target.image_id = cache.FindImage(target.desc);
			BindRenderTarget(target.image_id);
		}
	}
	// A sampled view can grow the depth image into a larger one at the same address.
	if (depth.image_id) {
		auto& old_image = cache.m_slot_images[depth.image_id];
		if (!old_image.registered || old_image.binding.needs_rebind) {
			old_image.binding = {};
			depth.image_id    = cache.FindImage(depth.desc);
			BindRenderTarget(depth.image_id);
			// Depth found again from a color copy frees the image a binding of this draw holds.
			for (auto* stage: stages) {
				for (const auto& binding: stage->images) {
					const auto* bound = cache.m_slot_images.try_get(binding.image_id);
					if (binding.image_id &&
					    (bound == nullptr || !bound->registered || bound->binding.needs_rebind)) {
						EXIT("TextureCache: depth target rediscovery replaced a bound image\n");
					}
				}
			}
		}
	}
	// Discovery can read back PS5 metadata and submit the scheduler. Reserve draw buffers only
	// after image identities are final; attachment layout transitions follow buffer alias copies.
	const auto batch = m_context.GetCommandScheduler().Current().BatchCopies();
	for (auto* stage: stages) {
		RebindBuffers(*stage);
	}
}

// Resolving a binding can create an image that replaces the image an earlier binding of the same
// draw or dispatch resolved (an equal-address volume, a merged mip chain), and it can submit the
// commands recorded so far: the replaced image is released when that submission completes, which
// may be before the commands this draw records run. Bindings whose image went away resolve again
// until no bound image is a replaced one; a binding still unsettled after that binds no image.
void RenderExecutor::RebindReplacedImages(std::span<PreparedBindings* const> prepared_bindings) {
	auto&      texture_cache = m_context.GetTextureCache();
	const auto replaced      = [&](const TextureBinding& binding) {
		if (!binding.image_id) return false;
		const auto& image = texture_cache.m_slot_images[binding.image_id];
		return !image.registered || image.binding.needs_rebind;
	};
	constexpr uint32_t MaxPasses = 4;
	for (uint32_t pass = 0; pass < MaxPasses; pass++) {
		bool rebound = false;
		for (auto* prepared: prepared_bindings) {
			if (std::ranges::any_of(prepared->images, replaced)) {
				RebindImages(*prepared);
				rebound = true;
			}
		}
		if (!rebound) return;
	}
	for (auto* prepared: prepared_bindings) {
		for (auto& binding: prepared->images) {
			if (!replaced(binding)) continue;
			static std::atomic_bool reported = false;
			if (!reported.exchange(true)) {
				LOGF("image bindings kept replacing each other's images; one binds no image\n");
			}
			++m_bindless_report.unbound;
			if (m_unbound_cases.Event(std::chrono::steady_clock::now())) {
				ReportUnboundBinding(*prepared, binding);
			}
			binding.image_id   = {};
			binding.image_view = nullptr;
			binding.mip_views.clear();
			binding.layout  = vk::ImageLayout::eGeneral;
			binding.same_as = UINT32_MAX;
		}
	}
}

namespace {

UnboundBindingReport::Party DescribeImage(const ImageInfo&            info,
                                          UnboundBindingReport::Usage usage) {
	return {true,
	        usage,
	        info.data.address,
	        info.data.size,
	        info.extent.width,
	        info.extent.height,
	        info.extent.depth,
	        info.pitch,
	        static_cast<uint32_t>(info.pixel_format),
	        static_cast<uint32_t>(info.guest_format),
	        info.resources.levels,
	        info.resources.layers,
	        static_cast<uint32_t>(info.type),
	        static_cast<uint32_t>(info.tile_mode)};
}

UnboundBindingReport::Usage UsageOf(const Image& image) {
	using UnboundBindingReport::Usage;
	if (image.info.IsDepth()) return Usage::DepthTarget;
	if (image.usage.video_out) return Usage::VideoOut;
	if (image.usage.render_target || image.binding.is_target) return Usage::RenderTarget;
	return image.binding.shader_write ? Usage::Storage : Usage::Texture;
}

std::string PartyText(const UnboundBindingReport::Party& party) {
	using UnboundBindingReport::Usage;
	if (!party.present) return "none";
	const char* usage = "texture";
	switch (party.usage) {
		case Usage::Texture: break;
		case Usage::Storage: usage = "storage"; break;
		case Usage::RenderTarget: usage = "render target"; break;
		case Usage::DepthTarget: usage = "depth target"; break;
		case Usage::VideoOut: usage = "video out"; break;
	}
	return fmt::format("{} {}x{}x{} at 0x{:016x} size 0x{:x} pitch {} format {} (guest {}) "
	                   "levels {} layers {} type {} tile {}",
	                   usage, party.width, party.height, party.depth, party.address, party.size,
	                   party.pitch, vk::to_string(static_cast<vk::Format>(party.host_format)),
	                   party.guest_format, party.levels, party.layers, party.type, party.tile);
}

} // namespace

// One line per case (UnboundBindingReport::Key) and episode (ExtentReport::EpisodeCases), a
// closing line after an episode's last: the binding's request, the image it resolved to before
// that image went away, and the image over its memory now. An episode after the first opens with
// a line of its own. Not called once the current episode's closing line was written.
void RenderExecutor::ReportUnboundBinding(const PreparedBindings& prepared,
                                          const TextureBinding&   binding) {
	using UnboundBindingReport::Usage;
	auto&                     texture_cache = m_context.GetTextureCache();
	const auto&               requested     = binding.desc.info;
	UnboundBindingReport::Key key;
	Usage                     usage = Usage::Texture;
	switch (binding.desc.type) {
		case TextureCache::BindingType::Texture: break;
		case TextureCache::BindingType::Storage: usage = Usage::Storage; break;
		case TextureCache::BindingType::RenderTarget: usage = Usage::RenderTarget; break;
		case TextureCache::BindingType::DepthTarget: usage = Usage::DepthTarget; break;
		case TextureCache::BindingType::VideoOut: usage = Usage::VideoOut; break;
	}
	key.requested = DescribeImage(requested, usage);
	size_t live   = 0;
	{
		std::scoped_lock lock {texture_cache.m_lock};
		if (const auto* resolved = texture_cache.m_slot_images.try_get(binding.image_id)) {
			key.resolved = DescribeImage(resolved->info, UsageOf(*resolved));
		}
		texture_cache.ForEachImageInRegion(
		    requested.data.address, requested.data.size, [&](ImageId id, Image& image) {
			    if (id == binding.image_id || !image.registered || image.binding.needs_rebind) {
				    return;
			    }
			    ++live;
			    const auto party = DescribeImage(image.info, UsageOf(image));
			    if (UnboundBindingReport::Displaces(requested.data.address, requested.data.size,
			                                        party, key.displacing)) {
				    key.displacing = party;
			    }
		    });
	}
	if (m_unbound_cases.Started()) {
		LOGF("image bindings left unbound again after %" PRIu64
		     " s without one: episode %u (%" PRIu64 " in episode %u)\n",
		     static_cast<uint64_t>(
		         std::chrono::duration_cast<std::chrono::seconds>(m_unbound_cases.Quiet()).count()),
		     m_unbound_cases.Episode(), m_unbound_cases.PreviousEvents(),
		     m_unbound_cases.Episode() - 1);
	}
	const auto decision = m_unbound_cases.Note(key);
	if (decision == ExtentReport::Decision::Closing) {
		LOGF("further image bindings left unbound are not reported in episode %u (%zu shown; the "
		     "bindless images line counts them%s)\n",
		     m_unbound_cases.Episode(), m_unbound_cases.Limit,
		     m_unbound_cases.LastEpisode() ? "; no later episode is reported" : "");
	}
	if (decision != ExtentReport::Decision::Report) {
		return;
	}
	const auto& program = *prepared.runtime->program;
	const auto  index   = static_cast<size_t>(&binding - &prepared.images[0]);
	const char* stage   = "shader";
	switch (program.stage) {
		case ShaderType::Vertex: stage = "VS"; break;
		case ShaderType::Pixel: stage = "PS"; break;
		case ShaderType::Compute: stage = "CS"; break;
		case ShaderType::Mesh: stage = "MS"; break;
		default: break;
	}
	LOGF("image binding left unbound: %s %016" PRIx64 " image %zu of %zu, requested %s; resolved "
	     "to %s; its memory is now held by %s (%zu current image(s) over it; episode %u)\n",
	     stage, program.shader_hash, index, prepared.images.size(),
	     PartyText(key.requested).c_str(), PartyText(key.resolved).c_str(),
	     PartyText(key.displacing).c_str(), live, m_unbound_cases.Episode());
}

void RenderExecutor::CommitBindings(CommandBuffer&                     buffer,
                                    vk::PipelineBindPoint              pipeline_bind_point,
                                    const PipelineCache::Pipeline&     pipeline,
                                    std::span<PreparedBindings* const> prepared_bindings) {
	KYTY_PROFILER_FUNCTION();
	RebindReplacedImages(prepared_bindings);
	// Binding commands access no memory. Image transitions order pending dispatches first.
	auto                           vk_buffer              = buffer.StateHandle();
	size_t                         image_descriptor_count = 0;
	ShaderRecompiler::IR::PushData push_data;
	bool                           has_push_data = false;
	for (const auto* prepared: prepared_bindings) {
		const auto& program = *prepared->runtime->program;
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto count = program.bindings.descriptor_counts[index];
			if (index >= ShaderRecompiler::IR::FirstImageBinding &&
			    index <= static_cast<size_t>(BindingKind::Samplers)) {
				image_descriptor_count += count;
			}
		}
		EXIT_IF(!(pipeline.push_stages & NativeShaderStage(program.stage)));
	}
	if (pipeline.uses_image_heap) {
		m_context.GetImageHeap().Commit(buffer, pipeline_bind_point, pipeline.pipeline_layout);
	}
	m_descriptor_images.resize(image_descriptor_count);
	m_descriptor_writes.clear();
	size_t image_cursor = 0;
	std::array<vk::DescriptorBufferInfo, 2> address_buffers;
	bool                                    bindless = false;
	bool                                    stencil_plane_writes = false;
	bool                                    block_layer_writes   = false;
	// Compute bindings belong to guest dispatches, whose shader accesses the guest orders itself.
	const bool guest_dispatch = pipeline_bind_point == vk::PipelineBindPoint::eCompute;

	for (auto* prepared: prepared_bindings) {
		const auto& program     = *prepared->runtime->program;
		auto&       descriptors = *prepared;
		if (descriptors.gds.buffer != nullptr) {
			buffer.EndRendering();
			const auto barrier       = MakeGdsDependency(descriptors.gds.buffer);
			const auto shader_stages = ShaderPipelineStages(NativeShaderStage(program.stage));
			buffer.BarrierHandle().pipelineBarrier(
			    vk::PipelineStageFlagBits::eHost | vk::PipelineStageFlagBits::eTransfer |
			        vk::PipelineStageFlagBits::eAllGraphics |
			        vk::PipelineStageFlagBits::eComputeShader,
			    shader_stages, vk::DependencyFlags {}, 0, nullptr, 1, &barrier, 0, nullptr);
		}

		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			auto& binding = descriptors.images[i];
			if (!binding.image_id) continue;
			if (binding.same_as < i) {
				// The same image and view as an earlier binding (RebindImages kept the copy):
				// the transition is done.
				binding.layout = descriptors.images[binding.same_as].layout;
				continue;
			}
			auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
			const auto&                 view = binding.desc.view_info;
			const ImageSubresourceRange range {view.base_level, view.level_count, view.base_layer,
			                                   view.layer_count};
			const bool storage = binding.desc.type == TextureCache::BindingType::Storage;
			// An uncompressed view of several layers of a block-compressed image is a view of a
			// copy of those layers (Image::NeedsBlockLayerCopy): the copy is accessed instead.
			if (auto* copy = image.BlockLayerCopyOf(binding.image_view); copy != nullptr) {
				const auto layout =
				    storage ? vk::ImageLayout::eGeneral : vk::ImageLayout::eShaderReadOnlyOptimal;
				const auto access =
				    storage ? vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite
				            : vk::AccessFlagBits2::eShaderRead;
				for (const auto mip_view: binding.mip_views) {
					if (auto* mip_copy = image.BlockLayerCopyOf(mip_view); mip_copy != nullptr) {
						mip_copy->Transit(layout, access, {}, vk_buffer);
					}
				}
				copy->Transit(layout, access, {}, vk_buffer);
				binding.layout = layout;
				block_layer_writes |= storage;
				continue;
			}
			if (!storage && image.info.IsDepth()) {
				// A stencil plane the depth image is not bound with is read from its saved copy.
				if (auto* plane = image.StencilPlaneCopyOf(binding.image_view); plane != nullptr) {
					plane->Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
					               vk::AccessFlagBits2::eShaderRead, range, vk_buffer);
					binding.layout = plane->backing.state.layout;
					continue;
				}
			}
			if (image.binding.is_target) {
				const auto layout = image.binding.attachment_layout;
				EXIT_IF(layout == vk::ImageLayout::eUndefined);
				if (image.info.IsDepth()) {
					const auto host_view =
					    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
					EXIT_IF(storage || host_view == image.views.end());
					const auto aspect = host_view->info.aspect;
					if (aspect & ~DepthReadableAspects(layout)) {
						EXIT("sampling a writable depth/stencil attachment aspect\n");
					}
				}
				image.Transit(layout,
				              image.binding.attachment_access | vk::AccessFlagBits2::eShaderRead |
				                  (image.binding.shader_write ? vk::AccessFlagBits2::eShaderWrite
				                                              : vk::AccessFlags2 {}),
				              {}, vk_buffer);
			} else if (image.binding.force_general && !image.info.IsDepth()) {
				const vk::AccessFlags2 storage_access = image.binding.shader_write
				                                            ? vk::AccessFlagBits2::eShaderWrite
				                                            : vk::AccessFlags2 {};
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | storage_access, {}, vk_buffer);
			} else if (storage && image.info.IsDepth()) {
				// A stencil plane's color copy: transitioned after every access to its depth
				// image below, since any of them copies the plane back into the depth image.
				binding.layout       = vk::ImageLayout::eGeneral;
				stencil_plane_writes = true;
				continue;
			} else if (storage && guest_dispatch) {
				image.TransitForGuestDispatch(vk::ImageLayout::eGeneral,
				                              vk::AccessFlagBits2::eShaderRead |
				                                  vk::AccessFlagBits2::eShaderWrite,
				                              range, vk_buffer);
			} else if (storage) {
				image.Transit(vk::ImageLayout::eGeneral,
				              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
				              range, vk_buffer);
			} else if (guest_dispatch) {
				image.TransitForGuestDispatch(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead,
				                              range, vk_buffer);
			} else {
				image.Transit(image.ReadLayout(), vk::AccessFlagBits2::eShaderRead, range, vk_buffer);
			}
			binding.layout = image.backing.state.layout;
		}
		if (!descriptors.bindless_heaps.empty()) {
			CommitBindlessImages(descriptors, vk_buffer);
			bindless = true;
		}

		std::array<size_t, ShaderRecompiler::IR::ImageBindingCount> image_starts {};
		for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
			const auto index = std::countr_zero(mask);
			const auto kind = static_cast<BindingKind>(index);
			vk::WriteDescriptorSet write {};
			write.dstBinding = ShaderRecompiler::IR::NativeBinding(program.stage, kind);
			write.descriptorType = NativeDescriptorType(kind);
			write.descriptorCount = program.bindings.descriptor_counts[index];
			const auto image_start = image_cursor;
			if (ShaderRecompiler::IR::ImageBindingResourceClass(kind) !=
			    ShaderRecompiler::IR::ImageResourceClass::None) {
				image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] = image_start;
				image_cursor += write.descriptorCount;
			} else {
				switch (kind) {
					case BindingKind::Buffers:
						write.pBufferInfo = descriptors.buffers.data();
						break;
					case BindingKind::BdaPagetable:
					case BindingKind::FaultBuffer: {
						auto& cache = m_context.GetBufferCache();
						const auto* bda_buffer = kind == BindingKind::BdaPagetable
						                             ? cache.GetBdaPageTableBuffer()
						                             : cache.GetFaultBuffer();
						auto& view = address_buffers[kind == BindingKind::FaultBuffer];
						view = {bda_buffer->Handle(), 0, bda_buffer->Size()};
						write.pBufferInfo = &view;
						break;
					}
					case BindingKind::FlattenedSrt:
					case BindingKind::ShaderData:
					case BindingKind::SharedMemory:
					case BindingKind::Gds: {
						const vk::DescriptorBufferInfo* view = &descriptors.gds;
						if (kind == BindingKind::FlattenedSrt) {
							view = &descriptors.flattened_srt;
						} else if (kind == BindingKind::ShaderData) {
							view = &descriptors.shader_data_buffer;
						} else if (kind == BindingKind::SharedMemory) {
							view = &descriptors.shared_memory;
						}
						EXIT_IF(view->buffer == nullptr);
						write.pBufferInfo = view;
						break;
					}
					case BindingKind::Samplers:
						for (const auto sampler: descriptors.samplers) {
							m_descriptor_images[image_cursor++] = {sampler, nullptr, vk::ImageLayout::eUndefined};
						}
						break;
					case BindingKind::Count: EXIT("invalid descriptor binding kind");
				}
			}
			if (image_cursor != image_start) {
				write.pImageInfo = m_descriptor_images.data() + image_start;
			}
			m_descriptor_writes.push_back(write);
		}
		for (uint32_t i = 0; i < program.info.images.size(); ++i) {
			const auto& resource = program.info.images[i];
			const auto& texture = descriptors.images[i];
			if (resource.heap) continue;
			const auto kind = *ShaderRecompiler::IR::DescriptorBindingForImage(resource);
			const auto start = image_starts[ShaderRecompiler::IR::ImageBindingIndex(kind)] +
			                   resource.descriptor_index;
			for (uint32_t mip = 0; mip < resource.mip_count; ++mip) {
				m_descriptor_images[start + mip] = MakeImageInfo(texture, mip);
			}
		}

		if (program.bindings.UsesPushData()) {
			std::ranges::copy(prepared->shader_data,
			                  push_data.dwords.begin() + program.bindings.push_data_start_dword);
			has_push_data = true;
		}
	}

	if (block_layer_writes) {
		for (const auto* prepared: prepared_bindings) {
			for (const auto& binding: prepared->images) {
				if (!binding.image_id || binding.desc.type != TextureCache::BindingType::Storage) {
					continue;
				}
				auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
				if (image.BlockLayerCopyOf(binding.image_view) != nullptr) {
					image.WriteBlockLayerCopy(binding.image_view);
				}
				// A storage binding with a view per mip writes the copy of each viewed level.
				for (const auto mip_view: binding.mip_views) {
					if (mip_view != binding.image_view &&
					    image.BlockLayerCopyOf(mip_view) != nullptr) {
						image.WriteBlockLayerCopy(mip_view);
					}
				}
			}
		}
	}

	if (stencil_plane_writes) {
		for (const auto* prepared: prepared_bindings) {
			for (const auto& binding: prepared->images) {
				if (!binding.image_id || binding.desc.type != TextureCache::BindingType::Storage) {
					continue;
				}
				auto& image = m_context.GetTextureCache().GetImage(binding.image_id);
				if (image.info.IsDepth()) {
					const auto& view = binding.desc.view_info;
					image.WriteStencilPlane(
					    binding.desc.info.data,
					    ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
					                           view.layer_count},
					    vk_buffer);
				}
			}
		}
	}

	if (has_push_data) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(push_data), push_data.dwords.data());
	}

	if (!m_descriptor_writes.empty()) {
		if (pipeline.uses_push_descriptors) {
			vk_buffer.pushDescriptorSetKHR(pipeline_bind_point, pipeline.pipeline_layout, 0,
			                               static_cast<uint32_t>(m_descriptor_writes.size()),
			                               m_descriptor_writes.data());
		} else {
			const auto set = m_context.GetDescriptorHeap().Commit(pipeline.descriptor_set_layout);
			for (auto& write: m_descriptor_writes) {
				write.dstSet = set;
			}
			m_context.GetGraphics().device.updateDescriptorSets(
			    static_cast<uint32_t>(m_descriptor_writes.size()), m_descriptor_writes.data(), 0,
			    nullptr);
			vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout, 0, 1, &set,
			                             0, nullptr);
		}
	}
	if (bindless) {
		const auto set = m_context.GetBindlessTable().Set();
		vk_buffer.bindDescriptorSets(pipeline_bind_point, pipeline.pipeline_layout,
		                             ShaderRecompiler::IR::BindlessDescriptorSet, 1, &set, 0,
		                             nullptr);
	}
	m_committed_bindless = bindless;
}

void RenderExecutor::NoteBindless(CommandLog::Command& command) {
	if (m_committed_bindless) {
		command.flags |= CommandLog::FlagBindless;
		const auto counters      = m_context.GetBindlessTable().SlotCounters();
		command.bindless_writes  = counters.writes;
		command.bindless_highest = counters.highest;
		command.bindless_reuses  = counters.reuses;
	}
}

} // namespace Libs::Graphics
