#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERIR_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERIR_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/Block.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.h"
#include "graphics/shader/shader.h"

#include <array>
#include <bit>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Xbyak {
class CodeGenerator;
}

namespace Libs::Graphics::ShaderRecompiler::IR {

struct MaterializationScratch;

// Finite descriptor domains also bound the arithmetic used to prove their indices.
constexpr uint32_t MaxIndirectDescriptorProbes = 65536u;
// The layouts (format, swizzle, stride class) a GPU-selected buffer root's candidates are grouped
// into when a switch arm per candidate would be too large: the module switches over the layouts
// and indexes the candidates of each (MaterializeResources, EmitBufferAccess).
constexpr uint32_t MaxIndirectBufferLayouts = 8u;

enum class ResourceKind {
	None,
	ScalarBuffer,
	ScalarAddress,
	Buffer,
	IndirectBuffer,
	Flat,
	FlatLocal,
	Global,
	Scratch,
	Lds,
	Gds,
	Image,
	Sampler
};

[[nodiscard]] constexpr bool IsAddressResourceKind(ResourceKind kind) {
	return kind == ResourceKind::ScalarAddress || kind == ResourceKind::Flat ||
	       kind == ResourceKind::FlatLocal || kind == ResourceKind::Global ||
	       kind == ResourceKind::Scratch;
}

struct MemoryInfo {
	ResourceKind            kind                     = ResourceKind::None;
	uint32_t                resource                 = 0;
	uint32_t                sampler                  = 0;
	uint32_t                offset                   = 0;
	uint32_t                secondary_offset         = 0;
	uint32_t                dmask                    = 0;
	uint32_t                data_dwords              = 1;
	uint32_t                data_bits                = 32;
	uint32_t                component_index          = 0;
	uint32_t                component_count          = 1;
	uint32_t                data_format              = 0;
	uint32_t                number_format            = 0;
	uint32_t                image_sample_flags       = 0;
	Decoder::ImageDimension image_dimension          = Decoder::ImageDimension::Unknown;
	uint32_t                image_address_components = 0;
	bool                    address_is_full                                       = false;
	bool                    data_signed                                           = false;
	bool                    typed                                                 = false;
	bool                    formatted                                             = false;
	bool                    image_has_mip                                         = false;
	bool                    image_r128                                            = false;
	bool                    image_cube                                            = false;
	bool                    idxen                                                 = false;
	bool                    offen                                                 = false;
	bool                    coherent                                              = false;
	bool                    planning_only                                         = false;

	[[nodiscard]] bool IsCoherentBufferPairLoad(ValueOpcode opcode) const {
		return kind == ResourceKind::Buffer && opcode == ValueOpcode::LoadBufferU32x2 && coherent &&
		       !typed && !formatted && data_bits == 32u;
	}

	[[nodiscard]] bool SupportsIndirectBufferLoad(ValueOpcode opcode) const {
		if (data_bits == 8u) return !formatted && !typed && opcode == ValueOpcode::LoadBufferU8;
		// A D16 formatted X load converts its component to the 16-bit VGPR form.
		if (data_bits == 16u)
			return !typed && (formatted ? opcode == ValueOpcode::LoadBufferU32
			                            : opcode == ValueOpcode::LoadBufferU16);
		// Formatted and typed loads of one to four DWORD components decode each component.
		return data_bits == 32u &&
		       ((!formatted && !typed && opcode == ValueOpcode::ReadConstBuffer) ||
		        opcode == ValueOpcode::LoadBufferU32 || opcode == ValueOpcode::LoadBufferU32x2 ||
		        opcode == ValueOpcode::LoadBufferU32x3 || opcode == ValueOpcode::LoadBufferU32x4);
	}

	// A raw byte/short/DWORD store through a GPU-selected V# is written through its device address.
	[[nodiscard]] bool SupportsIndirectBufferStore(ValueOpcode opcode) const {
		return !typed && !formatted &&
		       ((opcode == ValueOpcode::StoreBufferU32 && data_bits == 32u) ||
		        (opcode == ValueOpcode::StoreBufferU16 && data_bits == 16u) ||
		        (opcode == ValueOpcode::StoreBufferU8 && data_bits == 8u));
	}

	bool operator==(const MemoryInfo& other) const = default;
};

enum class ExportTargetKind { Unknown, Null, Position, Primitive, Parameter, Mrt, MrtZ };

struct ExportInfo {
	ExportTargetKind kind  = ExportTargetKind::Unknown;
	uint32_t         index = 0;
	uint32_t         en    = 0;
	bool             compr = false;
	bool             vm    = false;

	bool operator==(const ExportInfo& other) const = default;
};

struct BufferResource {
	static constexpr uint32_t NoIndirectBuffer = UINT32_MAX;

	uint32_t               source             = 0;
	uint32_t               descriptor_index   = UINT32_MAX;
	uint32_t               first_use_pc       = 0;
	uint32_t               max_byte_extent    = 0;
	uint32_t               packed_stride      = 0;
	Prospero::BufferFormat descriptor_format  = Prospero::BufferFormat::kInvalid;
	uint32_t               descriptor_swizzle = DstSel(4, 5, 6, 7);
	bool                   read               = false;
	bool                   written            = false;
	bool                   atomic             = false;
	bool                   formatted          = false;
	bool                   scalar             = false;
	bool                   live               = false;
	uint32_t               indirect_root              = NoIndirectBuffer;
	uint32_t               indirect_mapping_offset    = 0;
	uint32_t               indirect_search_iterations = 0;
	// indirect_mapping_offset names a flattened-SRT word that holds the key map's offset.
	bool                   indirect_mapping_header = false;
	std::vector<uint32_t>  indirect_resources;
	// The stride field of packed_stride only says whether the V# stride is nonzero; indexed
	// accesses read the stride from the binding's shader-data stride word.
	bool runtime_stride = false;

	bool operator==(const BufferResource& other) const = default;
};

enum class ImageMipMode { None, Dynamic };

constexpr uint32_t ShaderImageIdentitySwizzle = 0x00000facu;

struct ImageResource {
	static constexpr uint32_t NoIndirectImage = UINT32_MAX;
	static constexpr uint32_t NoStorageAlias  = UINT32_MAX;

	uint32_t                      source            = 0;
	uint32_t                      descriptor_index  = UINT32_MAX;
	uint32_t                      first_use_pc      = 0;
	ImageResourceClass            resource_class    = ImageResourceClass::None;
	Prospero::TextureNumericClass numeric_class     = Prospero::TextureNumericClass::Unsupported;
	Decoder::ImageDimension       dimension         = Decoder::ImageDimension::Unknown;
	ImageMipMode                  mip_mode          = ImageMipMode::None;
	uint32_t                      mip_count         = 1;
	Prospero::BufferFormat        conversion_format = Prospero::BufferFormat::kInvalid;
	uint32_t                      shader_swizzle    = ShaderImageIdentitySwizzle;
	Prospero::BufferFormat        srgb_decode       = Prospero::BufferFormat::kInvalid;
	bool                          read              = false;
	bool                          written           = false;
	bool                          atomic            = false;
	bool                          atomic64          = false;
	bool                          unread_or_only    = false; // Every use is a 32-bit atomic OR with an unused result.
	bool                          unfiltered_access_only = true;
	bool                          sample_access_only     = true; // Every use is a sample.
	bool                          depth_compare     = false;
	bool                          skip_degamma      = false; // A sampler reads sRGB as stored.
	bool                          cube              = false;
	bool                          r128              = false;
	bool                          heap              = false; // Resident image heap root or kind.
	uint32_t                      indirect_root     = NoIndirectImage;
	uint32_t                      indirect_mapping_offset   = 0;
	uint32_t                      indirect_search_iterations = 0;
	// indirect_mapping_offset names a flattened-SRT word that holds the key map's offset.
	bool                          indirect_mapping_header = false;
	std::vector<uint32_t>         indirect_resources;
	// The key selects a slot of the bindless image array through the translation table
	// (ResourceSnapshot::BindlessUse); there are no enumerated candidates.
	bool                          bindless          = false;
	// The key is a byte offset into the heap's DWORD records (ResourceSpecialization::Image).
	bool bindless_byte_keys = false;
	// An unfiltered load of this image can run after a store to an image in the same program.
	bool read_after_write = false;
	// The written storage image that names the same texels (ResourceSpecialization::Image).
	uint32_t storage_alias = NoStorageAlias;

	bool operator==(const ImageResource& other) const = default;
};

[[nodiscard]] constexpr bool IsSupportedAtomicImageFormat(Prospero::BufferFormat format, bool wide) {
	using F = Prospero::BufferFormat;
	// An atomic treats one or two 32-bit channels as a single word regardless of their numeric type.
	return wide ? format >= F::k32_32UInt && format <= F::k32_32Float
	            : format >= F::k32UInt && format <= F::k32Float;
}

// A k8UInt T# has no 32-bit texels for an atomic to update. The host binds the null descriptor,
// which drops the update, and allows this only for ORs whose result is unused.
[[nodiscard]] constexpr bool DropsAtomicUpdates(const ImageResource& image,
                                                Prospero::BufferFormat format) {
	return image.unread_or_only && format == Prospero::BufferFormat::k8UInt;
}

[[nodiscard]] constexpr Prospero::BufferFormat
RawSignedStorageFormat(const ImageResource& image, Prospero::BufferFormat format) {
	if (image.resource_class != ImageResourceClass::Storage || !image.written || image.read || image.atomic)
		return Prospero::BufferFormat::kInvalid;
	if (format == Prospero::BufferFormat::k32SInt)
		return Prospero::BufferFormat::k32UInt;
	if (format == Prospero::BufferFormat::k16SInt)
		return Prospero::BufferFormat::k16UInt;
	return Prospero::BufferFormat::kInvalid;
}

// A raw load of a kDepth k16UInt T# reads a D16 surface's codes. Vulkan cannot view D16 as
// R16Uint, so the host binds it as UNorm and the shader converts back.
[[nodiscard]] constexpr bool ReadsDepthBits(const ImageResource& image) {
	return image.conversion_format == Prospero::BufferFormat::k16UInt;
}

struct SamplerResource {
	static constexpr uint32_t NoIndirectSampler = UINT32_MAX;

	uint32_t source                = 0;
	uint32_t first_use_pc          = 0;
	// Native filtering/border variants share the original sampler's runtime descriptor.
	uint32_t snapshot_index        = 0;
	uint32_t indirect_root = NoIndirectSampler;
	uint32_t indirect_mapping_offset = 0;
	uint32_t indirect_search_iterations = 0;
	// indirect_mapping_offset names a flattened-SRT word that holds the key map's offset.
	bool                  indirect_mapping_header = false;
	std::vector<uint32_t> indirect_resources;
	bool     force_point_filtering = false;
	bool     depth_compare         = false;
	bool     integer_border        = false;
	bool     gather_lod            = false;

	bool operator==(const SamplerResource& other) const = default;
};

struct SampledResourcePair {
	uint32_t image        = 0;
	uint32_t sampler      = 0;
	uint32_t first_use_pc = 0;

	bool operator==(const SampledResourcePair& other) const = default;
};

enum class TessellationAttribute {
	LocalOutput,
	ControlInput,
	ControlOutput,
	EvaluationInput,
	PatchOutput,
	PatchInput,
	Factor
};
constexpr uint32_t NumTessellationAttributes =
    static_cast<uint32_t>(TessellationAttribute::Factor) + 1u;

enum class StageInputKind {
	VertexIndex,
	InvocationId,
	PrimitiveId,
	TessCoord,
	InstanceIndex,
	FragCoord,
	FrontFacing,
	PackedAncillary,
	Layer,
	SampleId,
	BaryCoordSmooth,
	BaryCoordSmoothSample,
	BaryCoordSmoothCentroid,
	BaryCoordNoPerspective,
	WorkgroupId,
	NumWorkgroups,
	LocalInvocationId,
	LocalInvocationIndex,
	GlobalInvocationId,
	BaseVertex,
	BaseInstance,
	Parameter,
};

enum class StageOutputKind {
	Position,
	Parameter,
	Mrt,
	ObjectPrimitiveId,
	Depth,
	SampleMask,
	PointSize,
	ClipDistance,
	CullDistance,
	Layer,
	ViewportIndex
};

struct PositionExportComponent {
	uint32_t clip_distance = UINT32_MAX;
	uint32_t cull_distance = UINT32_MAX;
	bool     point_size     = false;
	bool     layer          = false;
	bool     viewport       = false;
};

inline PositionExportComponent DecodePositionExportComponent(uint32_t control,
	                                                           uint32_t pos_index,
	                                                           uint32_t component) {
	PositionExportComponent result;
	if (pos_index == 0 || component >= 4) {
		return result;
	}

	uint32_t slot   = pos_index - 1;
	uint32_t vector = 3;
	for (uint32_t i = 0; i < 3; i++) {
		if ((control & (1u << (21u + i))) != 0) {
			if (slot == 0) {
				vector = i;
				break;
			}
			slot--;
		}
	}
	if (vector == 3) {
		return result;
	}

	if (vector == 0) {
		result.point_size = component == 0 && (control & (1u << 16u)) != 0;
		result.layer      = component == 2 && (control & (1u << 18u)) != 0;
		result.viewport   = component == 2 && (control & (1u << 19u)) != 0;
		return result;
	}

	const auto scalar = (vector - 1) * 4 + component;
	const auto lower  = (1u << scalar) - 1u;
	const auto clip   = control & 0xffu;
	const auto cull   = (control >> 8u) & 0xffu;
	if ((clip & (1u << scalar)) != 0) {
		result.clip_distance = std::popcount(clip & lower);
	}
	if ((cull & (1u << scalar)) != 0) {
		result.cull_distance = std::popcount(cull & lower);
	}
	return result;
}

struct StageInput {
	StageInputKind kind            = StageInputKind::VertexIndex;
	uint32_t       location        = 0;
	uint32_t       component_count = 1;
	std::string    debug_name;
	bool           per_vertex = false;

	bool operator==(const StageInput& other) const = default;
};

struct StageOutput {
	StageOutputKind kind     = StageOutputKind::Parameter;
	uint32_t        index    = 0;
	uint32_t        location = 0;
	std::string     debug_name;

	bool operator==(const StageOutput& other) const = default;
};

inline constexpr uint32_t FirstImageBinding           = 1u;
inline constexpr uint32_t FirstComparisonImageBinding = 22u;
inline constexpr uint32_t FirstStorageImageBinding    = 29u;
inline constexpr uint32_t ImageBindingCount           = 50u;
// Resident image heaps share one sampled-image array at binding 0 of this set. A heap slot
// word is kind << ImageHeapKindShift | element; element 0 is the null descriptor.
inline constexpr uint32_t ImageHeapSet                = 1u;
inline constexpr uint32_t ImageHeapCapacity           = 65536u;
inline constexpr uint32_t ImageHeapKindShift          = 20u;

enum class DescriptorBindingKind : uint32_t {
	Buffers  = 0u,
	Samplers = FirstImageBinding + ImageBindingCount,
	Gds,
	BdaPagetable,
	FaultBuffer,
	FlattenedSrt,
	ShaderData,
	SharedMemory,
	Count,
};

static_assert(static_cast<uint32_t>(DescriptorBindingKind::Samplers) == 51u);
static_assert(static_cast<uint32_t>(DescriptorBindingKind::Count) == 58u);

struct PushData {
	static constexpr uint32_t DwordCount = 32;
	static constexpr uint32_t MeshDrawDwordCount = 5;
	// Indirect mesh draws read the draw parameters, then the record's first instance, from the
	// task payload (gpu_mesh_indirect.task).
	static constexpr uint32_t MeshTaskRowGroupsDword      = MeshDrawDwordCount + 1;
	static constexpr uint32_t MeshTaskInstanceGroupsDword = MeshDrawDwordCount + 2;
	static constexpr uint32_t MeshTaskGroupCountDword     = MeshDrawDwordCount + 3;
	static constexpr uint32_t MeshTaskPayloadDwordCount   = MeshDrawDwordCount + 4;
	static constexpr uint32_t MeshTaskGroupIndexDword     = MeshTaskPayloadDwordCount;
	static constexpr uint32_t NoStart    = UINT32_MAX;
	std::array<uint32_t, DwordCount> dwords {};

	// User clip planes follow the mesh parameters. The object's register value occupies the
	// opposite end so both stages can use their draw data in the same pipeline.
	static constexpr uint32_t UserClipPlaneDword = MeshDrawDwordCount;
	static constexpr uint32_t ObjectIdDword      = DwordCount - 1;
	// The layer window of a mesh draw with Profile::mesh_layer_windows; no stage takes it then.
	static constexpr uint32_t MeshLayerWindowDword = DwordCount - 2;

	// The dwords [begin, end) no stage has taken. The pixel stage takes the end, so where the
	// other stages start does not depend on its size.
	struct Window {
		uint32_t begin = 0;
		uint32_t end   = DwordCount;

		[[nodiscard]] constexpr uint32_t StartFor(uint32_t size, ShaderType stage) const {
			if (size == 0 || size > end - begin) return NoStart;
			return stage == ShaderType::Pixel ? end - size : begin;
		}

		constexpr bool operator==(const Window&) const = default;
	};

	[[nodiscard]] static constexpr Window GraphicsWindow(bool mesh, bool object_id,
	                                                     uint32_t user_clip_planes = 0,
	                                                     bool     layer_windows    = false) {
		Window window {.begin = mesh ? MeshDrawDwordCount : 0u,
		               .end   = layer_windows ? MeshLayerWindowDword
		                        : object_id   ? ObjectIdDword
		                                      : DwordCount};
		if (user_clip_planes != 0) {
			window.begin = UserClipPlaneDword + 4u * std::bit_width(user_clip_planes);
		}
		return window;
	}
};

static_assert(sizeof(PushData) == 128);
constexpr uint32_t NativePushConstantSize = sizeof(PushData);

[[nodiscard]] constexpr uint32_t NativeBinding(ShaderType stage, DescriptorBindingKind kind) {
	const uint32_t group = stage == ShaderType::Pixel                    ? 1u
	                       : stage == ShaderType::TessellationControl    ? 2u
	                       : stage == ShaderType::TessellationEvaluation ? 3u
	                                                                     : 0u;
	return static_cast<uint32_t>(kind) +
	       group * static_cast<uint32_t>(DescriptorBindingKind::Count);
}

[[nodiscard]] constexpr ImageResourceClass ImageBindingResourceClass(DescriptorBindingKind kind) {
	const auto value = static_cast<uint32_t>(kind);
	if (value >= FirstImageBinding && value < FirstStorageImageBinding) {
		return ImageResourceClass::Sampled;
	}
	if (value >= FirstStorageImageBinding &&
	    value < static_cast<uint32_t>(DescriptorBindingKind::Samplers)) {
		return ImageResourceClass::Storage;
	}
	return ImageResourceClass::None;
}

[[nodiscard]] constexpr uint32_t ImageBindingIndex(DescriptorBindingKind kind) {
	return static_cast<uint32_t>(kind) - FirstImageBinding;
}

[[nodiscard]] constexpr std::optional<DescriptorBindingKind>
DescriptorBindingForImage(const ImageResource& image) {
	constexpr uint32_t SampledFloatBinding = 1u;
	constexpr uint32_t SampledUintBinding  = 8u;
	constexpr uint32_t SampledSintBinding  = 15u;
	constexpr uint32_t StorageFloatBinding = FirstStorageImageBinding;
	constexpr uint32_t StorageUintBinding  = StorageFloatBinding + 6u;
	constexpr uint32_t AtomicUintBinding   = StorageUintBinding + 6u;

	uint32_t base    = 0;
	bool     sampled = false;
	if (image.resource_class == ImageResourceClass::Sampled) {
		if (image.atomic) {
			return std::nullopt;
		}
		sampled = true;
		switch (image.numeric_class) {
			case Prospero::TextureNumericClass::Float:
				base = image.depth_compare ? FirstComparisonImageBinding : SampledFloatBinding;
				break;
			case Prospero::TextureNumericClass::Uint: base = SampledUintBinding; break;
			case Prospero::TextureNumericClass::Sint: base = SampledSintBinding; break;
			case Prospero::TextureNumericClass::Unsupported: return std::nullopt;
			default: return std::nullopt;
		}
		if (image.depth_compare && image.numeric_class != Prospero::TextureNumericClass::Float) {
			return std::nullopt;
		}
	} else if (image.resource_class == ImageResourceClass::Storage) {
		if (image.atomic) {
			if (image.numeric_class != Prospero::TextureNumericClass::Uint) {
				return std::nullopt;
			}
			base = AtomicUintBinding + (image.atomic64 ? 5u : 0u);
		} else {
			switch (image.numeric_class) {
				case Prospero::TextureNumericClass::Float: base = StorageFloatBinding; break;
				case Prospero::TextureNumericClass::Uint: base = StorageUintBinding; break;
				case Prospero::TextureNumericClass::Sint:
				case Prospero::TextureNumericClass::Unsupported: return std::nullopt;
				default: return std::nullopt;
			}
		}
	} else {
		return std::nullopt;
	}

	uint32_t dimension = 0;
	switch (image.dimension) {
		case Decoder::ImageDimension::Dim1D: break;
		case Decoder::ImageDimension::Dim1DArray: dimension = 1u; break;
		case Decoder::ImageDimension::Dim2D: dimension = 2u; break;
		case Decoder::ImageDimension::Dim2DArray: dimension = 3u; break;
		case Decoder::ImageDimension::Dim2DMsaa:
			if (image.atomic) {
				return std::nullopt;
			}
			dimension = sampled ? 4u : 5u;
			break;
		case Decoder::ImageDimension::Dim2DMsaaArray:
			if (!sampled) {
				return std::nullopt;
			}
			dimension = 5u;
			break;
		case Decoder::ImageDimension::Dim3D: dimension = sampled ? 6u : 4u; break;
		case Decoder::ImageDimension::Unknown: return std::nullopt;
		default: return std::nullopt;
	}
	return static_cast<DescriptorBindingKind>(base + dimension);
}

// A GPU-selected image root whose candidates the program enumerates in its own descriptor array
// (not a resident image heap, not a bindless key); candidate 0 is the root itself.
[[nodiscard]] inline bool IsSelectionFeedbackRoot(const ImageResource& image, uint32_t index) {
	return image.indirect_root == index && !image.heap && !image.bindless &&
	       image.indirect_resources.size() >= 2u;
}

inline constexpr uint32_t SelectionFeedbackHeaderDwords = 3;
inline constexpr uint32_t NoSelectionRegion             = UINT32_MAX;

struct Bindings {
	std::array<uint32_t, static_cast<size_t>(DescriptorBindingKind::Count)> descriptor_counts {};
	uint64_t descriptor_mask = 0;
	uint32_t push_data_start_dword = PushData::NoStart;
	uint32_t dispatch_thread_dword = PushData::NoStart;
	uint32_t ray_query_dword       = PushData::NoStart; // Device address of the context.
	// Selection feedback of the program's enumerated image tables (IsSelectionFeedbackRoot): the
	// feedback buffer's device address (two dwords), the frame's stamp, then one region base per
	// root in image order. A selecting lane stores the stamp at feedback[base + ordinal]; an
	// address of 0 or a base of NoSelectionRegion stores nothing.
	uint32_t selection_dword     = PushData::NoStart;
	uint32_t selection_roots     = 0;
	uint32_t memory_offset_dword = 0;
	// Shader data ends with one 16-bit stride word per buffer binding (two per dword) when a
	// buffer takes its stride at run time.
	bool memory_strides = false;

	[[nodiscard]] uint32_t BufferBindingCount() const {
		return descriptor_counts[static_cast<size_t>(DescriptorBindingKind::Buffers)];
	}
	// Packed 8-bit binding offsets, then each binding's bound range in bytes: OpArrayLength
	// reads 0 for ranges of 2 GiB or more on NVIDIA.
	[[nodiscard]] uint32_t MemorySizeDword() const {
		return memory_offset_dword + (BufferBindingCount() + 3u) / 4u;
	}
	// Then the 16-bit stride words, two per dword.
	[[nodiscard]] uint32_t MemoryStrideDword() const {
		return MemorySizeDword() + BufferBindingCount();
	}
	[[nodiscard]] uint32_t ShaderDataDwords() const {
		return MemoryStrideDword() + (memory_strides ? (BufferBindingCount() + 1u) / 2u : 0u);
	}
	void PackMemoryStride(std::span<uint32_t> shader_data, uint32_t binding,
	                      uint32_t stride) const {
		const auto shift = (binding % 2u) * 16u;
		shader_data[MemoryStrideDword() + binding / 2u] |= (stride & 0xffffu) << shift;
	}
	[[nodiscard]] bool UsesPushData() const {
		return push_data_start_dword != PushData::NoStart;
	}
	void AdvancePushData(PushData::Window& window, ShaderType stage) const {
		if (!UsesPushData()) return;
		if (stage == ShaderType::Pixel) {
			window.end = push_data_start_dword;
		} else {
			window.begin = push_data_start_dword + ShaderDataDwords();
		}
	}

	bool operator==(const Bindings& other) const = default;
};

struct ShaderInfo {
	static constexpr uint32_t MaxBufferRoots  = 64;
	static constexpr uint32_t MaxImages       = 64;
	static constexpr uint32_t MaxSamplers     = 32;

	std::vector<BufferResource>      buffers;
	std::vector<ImageResource>       images;
	std::vector<SamplerResource>     samplers;
	std::vector<SampledResourcePair> sampled_pairs;
	std::vector<std::array<uint32_t, 2>> address_bases; // Flattened SRT slots of global bases.
	std::vector<std::array<uint32_t, 2>> user_address_bases; // User data dwords of global bases.
	std::array<uint32_t, 2>          ray_query_tlas {}; // Flattened SRT slots of the TLAS header.
	std::vector<StageInput>          inputs;
	std::vector<StageOutput>         outputs;
	std::vector<uint32_t>            user_data_registers;
	std::array<uint8_t, 32>          vertex_fetch_components {};
	int32_t                          vertex_offset_sgpr = -1;
	int32_t                          instance_offset_sgpr = -1;
	bool                            has_bitwise_xor               = false;
	bool                            uses_dma                      = false;
	bool                            uses_swizzle                  = false;
	bool                            uses_lds                      = false;
	bool                            uses_gds                      = false;
	bool                            uses_flattened_srt            = false;
	bool                            uses_image_heap               = false;
	bool                            uses_device_address           = false;
	bool                            uses_dispatch_threads         = false;
	bool                            bvh                           = false;
	bool                            bvh8                          = false;
	bool                            bvh_stack                     = false;
	bool                            ray_query                     = false;
	bool                            subgroup_ballot               = false;
	bool                            subgroup_vote                 = false;
	bool                            subgroup_barrier              = false;
	bool                            subgroup_shuffle              = false;
	bool                            subgroup_arithmetic           = false;
	bool                            subgroup_local_invocation_id  = false;
	bool                            helper_invocation             = false;
	bool                            compute_derivatives           = false;
	bool                            image_gather_extended         = false;
	bool                            function_lds                  = false;
	// Dwords of the per-invocation LDS array of non-compute stages.
	uint32_t                        function_lds_dwords           = 0;
	bool                            function_scratch              = false;
	bool                            pixel_valid_mask              = false;
	bool                            buffer_int64_atomics          = false;
	bool                            buffer_u8                     = false;
	bool                            buffer_u16                    = false;
	bool                            shared_int64_atomics          = false;
	bool                            coherent_buffers              = false;
	bool                            float64                       = false;
	bool                            reads_queue_id                = false; // HW_ID2 QUEUE or ME.

	bool operator==(const ShaderInfo& other) const = default;

	// Whether the shader reads guest memory by address: through the BDA page table or through a
	// cached buffer's device address (mesh index fetches). Its draws and dispatches are ordering
	// points that upload the guest stores queued for BDA buffers (BufferCache::SynchronizeBda).
	[[nodiscard]] bool ReadsMemoryByAddress() const { return uses_dma || uses_device_address; }
};

struct DescriptorSource {
	struct IndirectDescriptor {
		struct SelectorRead {
			struct CountedRows {
				uint32_t source = UINT32_MAX;
				uint32_t stride = 0; // Byte spacing between selector rows, not their length.

				bool operator==(const CountedRows& other) const = default;
			};
			struct MaskRanks {
				uint32_t source = UINT32_MAX;
				uint32_t stride = 0; // Byte spacing of the mask words its load can address.
				uint32_t offset = 0;

				bool operator==(const MaskRanks& other) const = default;
			};
			uint32_t source = UINT32_MAX;
			uint32_t stride = 0;
			uint32_t offset = 0;
			// V#-strided reads select records first_record + k * record_step.
			uint32_t first_record = 0;
			uint32_t record_step = 1;
			uint32_t maximum = UINT32_MAX;
			uint32_t zero_above = UINT32_MAX; // Larger fields select row zero before the maximum.
			uint32_t bit_offset = 0;
			uint32_t bit_mask = UINT32_MAX;
			bool global = false;
			// Four or eight DWORD bitmap words per record; set ranks subtract from the last key.
			bool bitset = false;
			std::optional<CountedRows> rows;
			std::vector<std::pair<uint32_t, uint32_t>> byte_ranges;
			std::optional<uint32_t> excluded; // A guard keeps this key from the read.
			std::optional<MaskRanks> ranks;   // Records are the bits some mask word sets.

			bool operator==(const SelectorRead& other) const = default;
		};
		struct PointerTable {
			uint32_t offset = 0;
			uint32_t stride = 0;
			uint32_t count = 1;
			bool indexed = false; // Parent pointers use raw MUBUF record addressing.

			bool operator==(const PointerTable& other) const = default;
		};
		std::optional<SelectorRead> selector;
		std::optional<uint32_t> table_maximum;
		std::optional<PointerTable> pointer_table;
		uint32_t table_source    = 0;
		uint32_t table_offset    = 0;
		uint32_t table_immediate = 0;
		uint32_t table_stride    = 0;
		uint32_t table_record_bytes = 0;
		bool     table_scalar = false;
		bool     indexed = false;
		bool     signed_count = false;
		// The table record holds a 64-bit address; the descriptor is at that address plus this
		// offset (UINT32_MAX: the descriptor is in the record itself).
		uint32_t pointer_offset = UINT32_MAX;
		// No enumeration: a vector load fetches the record pointer per lane, so which records a
		// draw reaches depends on GPU data. The shader looks its key (record index * layer_count +
		// layer) up in the bindless translation table; the host resolves flagged keys between
		// frames. The T# lies at pointer + table_offset + layer * table_stride.
		bool     bindless    = false;
		uint32_t layer_count = 0;
		uint32_t workgroup_axis  = UINT32_MAX;
		// Nonzero shift: workgroup keys are (selector_first + ID) * multiplier >> shift.
		uint32_t workgroup_multiplier = 0;
		uint32_t workgroup_shift      = 0;
		Value    key_count;
		// First selector index, workgroup key base, or first descriptor key for a direct or bitmap
		// range.
		Value                 selector_first;
		Value    selector_mask;
		std::vector<uint32_t> sources;

		bool operator==(const IndirectDescriptor& other) const = default;
	};

	std::array<Value, 8>         dwords {};
	uint32_t                     dword_count = 0;
	std::optional<IndirectDescriptor> indirect_descriptor;

	bool operator==(const DescriptorSource& other) const = default;
};

// Layers a bindless key reserves per record (the per-wave material index of Ghost of Yotei's
// material records is below 255).
inline constexpr uint32_t BindlessLayerCount = 256;
// Descriptor set 2 (after ImageHeapSet) of a program with bindless images: the image array a
// key's slot indexes (slot 0 is the placeholder), the key -> slot translation the renderer fills
// per heap, and the feedback words a shader sets for keys whose translation is still pending.
inline constexpr uint32_t BindlessDescriptorSet      = ImageHeapSet + 1u;
inline constexpr uint32_t BindlessImagesBinding      = 0;
inline constexpr uint32_t BindlessTranslationBinding = 1;
inline constexpr uint32_t BindlessFeedbackBinding    = 2;
inline constexpr uint32_t BindlessImageSlots         = 4096;
inline constexpr uint32_t BindlessPending            = 0xffffffffu;
// A translation entry holds the key's slot in its low bits and, above them, the texel components
// a load through the slot must read as the integer 1: an integer T# bound through the float view
// of its bits (the image array is float) reads a component its swizzle sets to one as 1.0f.
inline constexpr uint32_t BindlessSlotMask  = BindlessImageSlots - 1u;
inline constexpr uint32_t BindlessOnesShift = 12;
static_assert((BindlessImageSlots & BindlessSlotMask) == 0u &&
              BindlessSlotMask < (1u << BindlessOnesShift) &&
              (0xfu << BindlessOnesShift | BindlessSlotMask) != BindlessPending);

struct SrtRead {
	Value    value;
	uint32_t flat_offset = 0;

	bool operator==(const SrtRead& other) const = default;
};

struct ResourceBlock {
	// Conditional successors are ordered true, false; an empty condition follows every edge.
	Value                 condition;
	std::vector<uint32_t> successors;
	std::vector<uint32_t> sources;
	std::vector<uint32_t> images;
	std::vector<uint32_t> srt_reads;
};

// Stable shader metadata consumed by the renderer after native IR has been discarded.
struct CompiledShaderInfo {
	ShaderType stage              = ShaderType::Unknown;
	uint64_t   shader_hash        = 0;
	uint32_t   wave_size          = 64;
	uint32_t   user_data_base     = 0;
	uint32_t   param_export_mask  = 0;
	bool       has_address_writes = false;
	ShaderInfo info;
	Bindings   bindings;
};

struct UniformFillPlan {
	UniformFill          fill;
	std::array<Value, 4> values;
	Value                pattern_size;
	Value                element_count;
};

struct PatternCopyPlan {
	PatternCopy copy;
	Value       pitch;
};

// Resource analysis retained by the shader cache. It owns immutable descriptor/SRT,
// condition and fill values without translated blocks, plus reusable evaluation scratch.
struct ResourcePlan {
	struct SelectorKeys {
		std::vector<uint32_t> values;
		bool                  resolved = false;
	};

	ResourcePlan();
	~ResourcePlan();

	ResourcePlan(const ResourcePlan&)            = delete;
	ResourcePlan& operator=(const ResourcePlan&) = delete;
	ResourcePlan(ResourcePlan&&) noexcept;
	ResourcePlan& operator=(ResourcePlan&& other) noexcept;

	ShaderType                    stage           = ShaderType::Unknown;
	uint64_t                      shader_hash     = 0;
	uint32_t                      user_data_base  = 0;
	uint32_t                      user_data_count = 64;
	std::list<Inst>                     value_storage;
	std::vector<MemoryInfo>             memory_info;
	std::vector<DescriptorSource>       descriptor_sources;
	std::vector<uint32_t>               selector_groups;
	std::vector<ResourceBlock>          control_flow;
	std::unordered_map<const Inst*, std::vector<uint32_t>> control_phi_predecessors;
	std::vector<SrtRead>                srt_reads;
	std::vector<std::pair<uint64_t, uint64_t>> source_reads;
	// Per base buffer: the output components (bit mask) formatted untyped accesses may read.
	std::vector<uint8_t>                  formatted_components;
	bool                                capture_specialization_reads = false;
	bool                                srt_plan_complete          = false;
	bool                                resource_tracking_complete = false;
	ShaderInfo                          info;
	UniformFillPlan                     uniform_fill;
	PatternCopyPlan                       pattern_copy;
	// x86 walker over the retained SRT, descriptor and condition values.
	std::unique_ptr<Xbyak::CodeGenerator> srt_code;
	uint32_t                              srt_user_data = 0; // User-data DWORDs the walker reads.
	uint32_t                              srt_captures  = 0; // Scratch offset of loaded addresses.
	// User-data slots (SGPR minus user_data_base, below 64) the plan's values read.
	uint64_t user_data_reads = 0;
	// GPU-thread scratch for walker results and material keys.
	mutable std::vector<uint64_t>           srt_scratch;
	mutable std::vector<uint32_t>           material_keys;
	mutable std::vector<SelectorKeys>       selector_keys;
	// GPU-thread scratch of MaterializeResources (ResourceMaterialization.cpp), kept across
	// refreshes so a warm refresh allocates nothing.
	mutable std::shared_ptr<MaterializationScratch> materialization_scratch;
};

struct Program: ResourcePlan {
	Program() = default;
	~Program();

	Program(const Program&)            = delete;
	Program& operator=(const Program&) = delete;
	Program(Program&&) noexcept         = default;
	Program& operator=(Program&& other) noexcept;
	CompiledShaderInfo TakeCompiledInfo() &&;

	std::vector<std::unique_ptr<Block>> block_storage;
	BlockList                           blocks;
	uint32_t                      wave_size      = 64;
	// A wave64 compute program whose lanes' results depend on no lane outside their 32-lane half
	// (Frontend::IsWaveLaneLocal): a host with 32-wide subgroups runs it one GCN lane per
	// invocation.
	bool                          lane_local           = false;
	uint32_t                      scratch_dwords = 0;
	bool                          dispatcher_fallback = false;
	bool                          whole_wave_workgroup = false;
	// The first identity removal keeps only the folded U32 constant of the SetScalarRegister.
	struct ScalarWrite {
		uint32_t    pc;
		ScalarReg   reg;
		const Inst* set;
		Value       value;
	};
	std::vector<ScalarWrite>      scalar_writes;
	// Typed memory and export instructions reference shader-local metadata by dense index.
	// Decoder-only details (such as NSA register numbers) have already become IR operands.
	std::vector<ExportInfo>       export_info;
	bool                          has_address_writes = false;
	bool                          shader_info_complete = false;
	Bindings                      bindings;

};

uint32_t StorageBufferElementBits(const Program& program, const MemoryInfo& memory);

std::string ProgramToString(const Program& program);

void  ValidateProgram(const Program& program);
bool  EquivalentValue(const ResourcePlan& program, Value left, Value right);
bool  EquivalentSelectorDomain(const ResourcePlan& program,
                               const DescriptorSource::IndirectDescriptor& left,
                               const DescriptorSource::IndirectDescriptor& right);
Value ResolveInvariantPhi(const ResourcePlan& program, Value value);
Value ResolveActiveU32(Value value, Value active);

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERIR_H_ */
