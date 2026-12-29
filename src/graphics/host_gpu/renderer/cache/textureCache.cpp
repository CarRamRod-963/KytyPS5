#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/gpuTiming.h"
#include "common/guestStoreRing.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/dccConstant.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "graphics/host_gpu/vulkanRecording.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
// Under memory pressure an image an overlap displaces is deleted once a whole frame went without
// it. An image the last frame used belongs to the frame's working set: the next frame binds it
// again, so deleting it frees nothing and only creates it anew (after a level change Saros stays
// above the pressure mark, and its transient targets were deleted and created ~1,300 times a
// second).
constexpr uint64_t NumFramesBeforePressureRemoval = 1;
// Above the device memory usage limit (MemoryBudget::UsageLimit) the OS pages device memory over
// the bus around each submission once the budget is passed, which costs far more than creating
// images again: images unused for this many frames are deleted, oldest first, until usage is
// back under the limit (the age-based passes above wait 80 to 160 frames for an image).
constexpr uint64_t NumFramesBeforeOverLimitRemoval = 16;
// Submissions an image an overlapping image displaces must go unused before it is marked as
// displaced (ResolveOverlap); titles submit hundreds of times per frame.
constexpr uint64_t NumSubmissionsBeforeDisplacement = 32;
// Largest GPU-written tiled image (in texels) that is written back to guest memory on submit.
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;

// Hashes at most one tracker page of guest backing.
[[nodiscard]] uint64_t HashBackingMemory(uint64_t address, uint64_t size) {
	std::array<uint8_t, TRACKER_PAGE_SIZE> bytes;
	if (!LibKernel::Memory::TryReadBacking(address, bytes.data(), size)) {
		EXIT("TextureCache: failed to hash guest backing\n");
	}
	return XXH3_64bits(bytes.data(), size);
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                  vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : code == 0x20) {
		// Register clears belong to the color buffer; the texture pipe cannot decode them.
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32:
		case vk::Format::eR8Uint:
		case vk::Format::eR8G8Uint:
		case vk::Format::eR8G8B8A8Uint:
		case vk::Format::eR16Uint:
		case vk::Format::eR16G16Uint:
		case vk::Format::eR16G16B16A16Uint:
		case vk::Format::eR32Uint:
		case vk::Format::eR32G32Uint:
		case vk::Format::eR32G32B32A32Uint:
		case vk::Format::eA2B10G10R10UintPack32:
		case vk::Format::eR8Sint:
		case vk::Format::eR8G8Sint:
		case vk::Format::eR8G8B8A8Sint:
		case vk::Format::eR16Sint:
		case vk::Format::eR16G16Sint:
		case vk::Format::eR16G16B16A16Sint:
		case vk::Format::eR32Sint:
		case vk::Format::eR32G32Sint:
		case vk::Format::eR32G32B32A32Sint: break;
		default: return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	// DCC clear decoding clamps missing lanes before applying the format swizzle.
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	// A DCC "1" clears an integer channel to its maximum value (radv's fast-clear rule), e.g.
	// Ghost of Yotei clears its R32_UINT material-id target to all ones.
	const std::string_view numeric = vk::componentNumericFormat(format, 0);
	if (numeric == "UINT" || numeric == "SINT") {
		for (uint8_t component = 0; component < components; component++) {
			const auto bits = vk::componentBits(format, component);
			const bool one  = channels[component] != 0.0f;
			if (numeric == "SINT") {
				clear.int32[component] =
				    one ? static_cast<int32_t>((uint64_t {1} << (bits - 1u)) - 1u) : 0;
			} else {
				clear.uint32[component] =
				    one ? static_cast<uint32_t>((uint64_t {1} << bits) - 1u) : 0u;
			}
		}
		return true;
	}
	clear.float32 = channels;
	return true;
}

} // namespace

static void NoteTextureUpload(uint64_t bytes) noexcept {
	MemoryReclaim::Count().upload_bytes.fetch_add(bytes, std::memory_order_relaxed);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, bytes);
}

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache,
                           ResolveCache& resolve_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache), m_resolve_cache(resolve_cache),
      m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
      m_readback_storage_images(Config::ReadbackStorageImagesEnabled()) {
	m_over_limit_collection = Config::OverLimitCollectionEnabled();
	m_skip_overwritten      = Config::SkipOverwrittenTexturesEnabled();
	UpdateGcMarks();
}

void TextureCache::UpdateGcMarks() {
	if (m_gc_marks_pinned || !m_graphics.CanReportMemoryUsage()) {
		return;
	}
	const auto live = m_graphics.UpdateCacheMarks();
	if (live.Generation() == m_gc_marks_generation) {
		return;
	}
	m_gc_marks_generation = live.Generation();
	const auto marks      = live.Texture();
	m_trigger_gc_memory  = marks.trigger;
	m_pressure_gc_memory = marks.pressure;
	m_critical_gc_memory = marks.critical;
	using MemoryBudget::MiB;
	LOGF("TextureCache: device memory budget %" PRIu64 " MiB, collection marks %" PRIu64 "/%" PRIu64
	     "/%" PRIu64 " MiB (trigger/pressure/critical)\n",
	     live.Budget() / MiB, marks.trigger / MiB, marks.pressure / MiB, marks.critical / MiB);
}

TextureCache::~TextureCache() {
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (!cached.resources.Covers(requested.resources)) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

ImageId TextureCache::InsertImage(const ImageInfo& info, MemoryPriority::Class memory_class) {
	NoteLayoutChange(info.data.address, info.data.size);
	auto rule = info.pixel_format != vk::Format::eUndefined &&
	                    BeginReclaim(MemoryReclaim::Request::Image)
	                ? MemoryReclaim::Rule::DeviceOrNull
	                : MemoryReclaim::Rule::Any;
	auto id   = m_slot_images.insert(m_graphics, m_scheduler, info, memory_class, rule);
	while (rule == MemoryReclaim::Rule::DeviceOrNull) {
		const bool placed = m_slot_images[id].backing.image != nullptr;
		ReportReclaim(placed);
		if (placed) {
			break;
		}
		m_slot_images.erase(id);
		if (!ReleaseIdleImages(info.data, MemoryReclaim::Request::Image)) {
			rule = MemoryReclaim::Rule::Any;
		}
		id = m_slot_images.insert(m_graphics, m_scheduler, info, memory_class, rule);
	}
	RegisterImage(id);
	NoteHoldReturn(m_slot_images[id]);
	return id;
}

void TextureCache::RegisterImage(ImageId id) {
	NoteLayoutChange(m_slot_images[id].info.data.address, m_slot_images[id].info.data.size);
	auto& image = m_slot_images[id];
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
	});
	image.registered = true;
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	m_resolve_cache.Invalidate();
	m_total_used_memory += image.AccountedSize();
	m_image_bytes += image.AccountedSize();
	m_image_count++;
}

void TextureCache::UnregisterImage(ImageId id) {
	NoteLayoutChange(m_slot_images[id].info.data.address, m_slot_images[id].info.data.size);
	auto& image = m_slot_images[id];
	image.HeapChanged();
	UntrackImage(id);
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
	});
	m_lru_cache.Free(image.lru_id);
	const auto accounted = image.AccountedSize();
	m_total_used_memory -= accounted;
	m_image_bytes -= accounted;
	m_image_count--;
	image.registered = false;
	m_resolve_cache.Invalidate();
}

void TextureCache::DeleteImage(ImageId id) {
	NoteLayoutChange(m_slot_images[id].info.data.address, m_slot_images[id].info.data.size);
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		// Detach first: deleting each association also unlinks it from its depth owner.
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			FreeImage(association);
		}
	}
	m_download_images.erase(id);
	m_target_metadata_owners.Forget(image.target_metadata.address, id);
	++m_deletion_epoch;
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		// Only the last image to acquire an HTile range releases its clear state.
		const auto metadata = m_surface_metas.find(image.info.metadata.range.address);
		if (metadata != m_surface_metas.end() && metadata->second.owner == id) {
			m_surface_metas.erase(metadata);
		}
	}
	NoteHoldRelease(image);
	const auto released = image.AccountedSize();
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		// The backing is released by the erase, once the commands that use it completed.
		image.release_pending = released;
		m_release_pending.fetch_add(released, std::memory_order_relaxed);
		m_scheduler.DeferOperation([this, id] {
			m_release_pending.fetch_sub(m_slot_images[id].release_pending,
			                            std::memory_order_relaxed);
			m_slot_images.erase(id);
		});
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::FreeImage(ImageId id) {
	m_slot_images[id].ClearGpuModified();
	DeleteImage(id);
}

void TextureCache::TouchImage(Image& image) {
	image.displaced = false;
	// The LRU and the residency tracker keep the tick and frame of the last use only; a bind in
	// the same tick (hundreds of thousands a second) changes neither. Registration inserts the
	// image into the LRU at the current tick.
	if (image.touched_tick == m_gc_tick && image.touched_memory == image.backing.memory) {
		return;
	}
	image.touched_tick   = m_gc_tick;
	image.touched_memory = image.backing.memory;
	m_graphics.UseMemory(image.backing.memory);
	if (image.registered) {
		m_lru_cache.Touch(image.lru_id, m_gc_tick);
	}
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size,
		                                        PageWatcher::TextureImage);
	} else {
		if (image_begin < image.track_addr) {
			m_page_manager.UpdatePageWatchers<true>(image_begin, image.track_addr - image_begin,
			                                        PageWatcher::TextureImage);
		}
		if (image.track_addr_end < image_end) {
			m_page_manager.UpdatePageWatchers<true>(image.track_addr_end,
			                                        image_end - image.track_addr_end,
			                                        PageWatcher::TextureImage);
		}
	}
	image.track_addr     = image_begin;
	image.track_addr_end = image_end;
	MarkDirtyIfEdgesModified(image);
	image.head_hash = 0;
	image.tail_hash = 0;
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size, PageWatcher::TextureImage);
	}
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.head_hash    = HashBackingMemory(begin, size);
	image.track_addr   = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	} else {
		// Stores into the image's own bytes on the unwatched page no longer fault. Hash the edges
		// while the page is still watched and compare them at the next refresh.
		image.MarkMaybeCpuDirty();
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size, PageWatcher::TextureImage);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.tail_hash      = HashBackingMemory(address, size);
	image.track_addr_end = address;
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	} else {
		image.MarkMaybeCpuDirty();
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size, PageWatcher::TextureImage);
	}
}

void TextureCache::MarkDirtyIfEdgesModified(Image& image) {
	// PS5: readback writes a GPU-written image's own bytes over its edge pages without a fault.
	if (image.IsGpuModified() &&
	    (m_readback_linear_images || m_readback_tiled_images || m_readback_storage_images)) {
		return;
	}
	const auto begin = image.info.data.address;
	const auto end   = image.info.data.End();
	if (image.head_hash != 0) {
		const auto head_end = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(begin, head_end - begin) != image.head_hash) {
			image.MarkCpuDirty();
		}
	}
	if (image.tail_hash != 0) {
		const auto tail_begin = Common::AlignDown(end, TRACKER_PAGE_SIZE);
		if (HashBackingMemory(tail_begin, end - tail_begin) != image.tail_hash) {
			image.MarkCpuDirty();
		}
	}
}

void TextureCache::TrackImageDownload(ImageId id, Image& image) {
	// Small tiled targets are written back too: games read GPU results such as reductions and
	// simulation state from them on the CPU (PPSA04263 keeps the origin of its ocean wave grid
	// in a 1x1 R32G32 target, and its water physics read it to sample the wave heights).
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                     info.extent.depth * info.resources.layers;
	if (info.IsTiled() ? m_readback_tiled_images && texels <= SmallTiledReadbackTexels
	                   : m_readback_linear_images) {
		m_download_images.insert(id);
	}
}

void TextureCache::InheritImageDownload(ImageId destination_id, ImageId source_id) {
	// A copy that carries GPU writes into a replacement image (a format swap, an expansion or
	// a merge) also carries their pending publication: the source is freed next, and with it
	// its download, so the guest would keep reading what was there before those writes.
	if (m_download_images.contains(source_id)) {
		TrackImageDownload(destination_id, m_slot_images[destination_id]);
	}
}

void TextureCache::ValidateImageDesc(const ImageDesc& desc) const {
	ImageOps::Validate(desc.info);
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	// Converts guest D16 between a four-byte host depth aspect and two-byte color or D16 depth.
	const bool source_wide = DepthStencilTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide ==
	    (DepthStencilTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {
	    vk::BufferImageCopy {0,
	                         narrow.info.pitch,
	                         narrow.info.extent.height,
	                         {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
	                                                : vk::ImageAspectFlagBits::eColor,
	                          0, 0, layers},
	                         {},
	                         narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

// maintenance8 allows bitwise copies between these color formats and a depth or stencil aspect.
static bool CanCopyAspectToColor(vk::Format depth, vk::Format color) {
	switch (DepthStencilTransferBytes(depth)) {
		case 1:
			return color == vk::Format::eR8Uint || color == vk::Format::eR8Sint ||
			       color == vk::Format::eR8Unorm || color == vk::Format::eR8Snorm;
		case 2:
			return color == vk::Format::eR16Uint || color == vk::Format::eR16Sint ||
			       color == vk::Format::eR16Unorm || color == vk::Format::eR16Snorm ||
			       color == vk::Format::eR16Sfloat;
		case 4:
			return color == vk::Format::eR32Uint || color == vk::Format::eR32Sint ||
			       color == vk::Format::eR32Sfloat;
		default: return false;
	}
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	destination.RefreshComplete();
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)) ||
	     (m_graphics.maintenance8_enabled && source_depth != dest_depth &&
	      source.backing.image_type == destination.backing.image_type &&
	      CanCopyAspectToColor(source_depth ? source.backing.format : destination.backing.format,
	                           source_depth ? destination.backing.format : source.backing.format)));
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
	}
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
		InheritImageDownload(destination_id, source_id);
	}
	destination.ClearBufferModified();
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
		InheritImageDownload(destination_id, source_id);
	}
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	// PPSA04264, PPSA04288
	// A depth or storage view can cover a prefix of the same array. HTile describes the
	// depth view separately from the texel layout preserved in either direction.
	const bool retain_cached_layout =
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 &&
	    cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() &&
	    (requested.metadata.kind == ImageMetadataKind::None ||
	     requested.metadata.kind == ImageMetadataKind::Htile) &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	// Depth bytes sampled through a color format no depth view provides (16_UINT, 8_8_UNORM)
	// need a color copy of the whole single-sample depth layout.
	const bool raw_depth_texture =
	    cached.info.IsDepth() && !requested.IsDepth() && !cached.info.HasSeparateStencil() &&
	    !requested.HasMetadata() && cached.backing.samples == 1 && requested.samples == 1 &&
	    requested.pitch == cached.info.pitch &&
	    (requested.resources == cached.info.resources || retain_cached_layout) &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	// PPSA18026
	// An image heap samples a whole depth array while a draw renders one of its slices. A view the
	// depth format can be sampled as, with more layers or levels, grows the depth image instead
	// of moving it to a color copy.
	const bool grow_depth =
	    binding == BindingType::Texture && cached.info.IsDepth() && !cached.info.HasStencil() &&
	    !requested.IsVolume() && requested.samples == cached.info.samples &&
	    IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	bool recreate = !cached.info.resources.Covers(requested.resources) ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_depth_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match);
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	if (!recreate) {
		return cached_id;
	}
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data               = cached.info.data;
		info.resources          = cached.info.resources;
		info.mip_layout         = cached.info.mip_layout;
		info.tiling             = cached.info.tiling;
		info.tiled_slice_stride = cached.info.tiled_slice_stride;
		info.first_tail_level   = cached.info.first_tail_level;
	}
	if (grow_depth) {
		info.pixel_format = cached.info.pixel_format;
		info.guest_format = cached.info.guest_format;
		info.metadata     = cached.info.metadata;
	}
	// PPSA07631
	// The depth target keeps the contents of the image it replaces. A color view that nothing was
	// written through has none of its own, only what the memory held before: an image heap can
	// create one of new depth memory before its first depth bind, and the target still starts
	// from its HTile clear.
	info.htile_initial_clear = requested.htile_initial_clear && requested.IsDepth() &&
	                           !cached.info.IsDepth() && cached.native_write_sequence == 0 &&
	                           !cached.IsGpuModified();
	const auto replacement_id =
	    InsertImage(info, binding == BindingType::Texture ? cached.backing.memory_class
	                                                      : MemoryPriority::Class::Target);
	auto&      replacement    = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	// The copy below carries the native content, and with it the metadata's staleness.
	replacement.native_write_sequence  = cached.native_write_sequence;
	replacement.metadata_read_sequence = cached.metadata_read_sequence;
	replacement.metadata_write_sequence = cached.metadata_write_sequence;
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
	}
	// The last depth image to acquire an HTile range holds its pending clears. A texel alias has no
	// HTile and may write only some tiles before the next depth bind, so a single-subresource owner
	// first applies the clear that bind would load. Array clears may be stale or outside the HTile.
	const auto metadata  = m_surface_metas.find(cached.info.metadata.range.address);
	const bool owns_meta = metadata != m_surface_metas.end() && metadata->second.owner == cached_id;
	if (owns_meta && metadata->second.clear_mask.test(0) && !info.IsDepth() &&
	    cached.info.resources == ImageSubresources {} &&
	    (ImageAspectMask(cached.backing.format) & vk::ImageAspectFlagBits::eDepth)) {
		vk::ClearValue clear {};
		clear.depthStencil.depth =
		    std::bit_cast<float>(static_cast<uint32_t>(cached.info.metadata.clear_word));
		ClearImage(m_scheduler.Current(), cached_id, cached.backing.format,
		           {vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1}, clear);
	}
	// The copy below covers only the cached layers and levels; the rest start from guest memory.
	if (info.resources.levels > cached.info.resources.levels ||
	    info.resources.layers > cached.info.resources.layers) {
		InitializeImage(replacement_id);
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			CopyImage(replacement_id, cached_id);
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	if (grow_depth && owns_meta) {
		// The grown image keeps the pending HTile clears of every slice.
		metadata->second.owner = replacement_id;
	}
	FreeImage(cached_id);
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	if (requested.tile_mode != cached.tile_mode || requested.samples != 1 || cached.samples != 1 ||
	    TextureCache::SameBacking(cached, requested, false)) {
		return false;
	}
	const bool block_alias =
	    requested.guest_format != cached.guest_format &&
	    requested.IsBlock() != cached.IsBlock() &&
	    requested.bytes_per_block == cached.bytes_per_block &&
	    (requested.data != cached.data || requested.resources != cached.resources ||
	     requested.BlockExtent() != cached.BlockExtent());
	// The same bytes seen through texels of another width: a shader fills a 2048x2048 RG16F map
	// through a 512x512 view of 16-byte texels (Ghost of Yotei's cloud maps). Rows and height
	// agree, so the guest bytes carry the content from one view to the other.
	const bool wide_texel_alias =
	    !requested.IsBlock() && !cached.IsBlock() &&
	    requested.bytes_per_block != cached.bytes_per_block && requested.data == cached.data &&
	    requested.resources == cached.resources && requested.resources.levels == 1 &&
	    requested.extent.height == cached.extent.height &&
	    requested.extent.depth == cached.extent.depth &&
	    uint64_t {requested.extent.width} * requested.bytes_per_block ==
	        uint64_t {cached.extent.width} * cached.bytes_per_block;
	return block_alias || wide_texel_alias;
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	// ObtainBuffer preserves padding and records ownership before the GPU-only transfer.
	auto [buffer, offset] =
	    cache.m_buffer_cache.ObtainBuffer(image.info.data.address, image.info.data.size, true);
	// Bytes buffer writes produced since the image's last native write stay in the buffer.
	cache.m_buffer_cache.KeepBufferWrittenBytes(
	    *buffer, image.BufferWrittenRange(), image.info.data, [&] {
		    cache.DownloadImage(image, *buffer, offset, image.info.data.size,
		                        image.info.resources.levels);
	    });
	image.ClearGpuModified();
	image.MarkBufferModified();
	// The buffer holds newer bytes than any write-back stored there.
	cache.ForgetWrittenBack(image.info.data.address, image.info.data.size, false);
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	// PS5 raw block images can span several packed BC mips. Transfer their complete
	// guest bytes, including tail padding, before retiring the incompatible backing.
	if (cached.HoldsCurrentContents()) {
		if (merged && merged->HoldsCurrentContents() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cache.FreeImage(cached_id);
}

} // namespace BcAlias

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool exact_format) {
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	// PS5: image heaps keep BC images and raw block views of their layers resident together, so a
	// raw read of a layer subset with the same levels views the BC image instead of evicting it.
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	if (!raw_view && BcAlias::Matches(requested, cached.info) && !cached.IsCpuDirty()) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	// Overlapping images age in frames (texture cache GC ticks). Below that age an image an
	// overlapping image displaces is kept for reuse; once it has also gone
	// NumSubmissionsBeforeDisplacement submissions unused it is marked as displaced (its contents
	// are superseded) and, at or above the pressure mark, deleted.
	const auto current_tick = m_scheduler.CurrentTick();
	const bool unreferenced = cached.heap_refs.load(std::memory_order_relaxed) == 0u;
	const bool displaceable =
	    current_tick - std::min(current_tick, cached.tick_submitted_last) >
	        NumSubmissionsBeforeDisplacement &&
	    unreferenced;
	const auto frames_unused = FramesUnused(cached);
	const bool aged          = frames_unused > NumFramesBeforeRemoval;
	// Memory pressure alone does not delete an image the GPU wrote: on the console those bytes stay
	// in memory, and the title may bind the image again after a surface over part of its memory
	// (Saros' 64x64x64 translucency lighting volumes alias a 2304x1296 target bound over their
	// tail; recreated from guest memory every frame, they lit dust particles with NaN). It stays
	// displaced, as below the pressure mark, until it ages out; the collector keeps or downloads
	// GPU-written images as before. An image that holds or held GPU-written contents is kept a
	// while longer (KeepsUnusedGpuContents): the title may return to its layout.
	const bool deletable =
	    (aged && unreferenced) ||
	    (displaceable && m_total_used_memory >= m_pressure_gc_memory &&
	     frames_unused > NumFramesBeforePressureRemoval && !HoldsGpuContents(cached));
	const auto safe_to_delete = [&] {
		return deletable && !KeepsUnusedGpuContents(cached_id, m_slot_images[cached_id]);
	};

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	// A request with the layout of an image the GPU wrote (the same address, format, pitch, tile
	// mode, data size and mip placement) at another extent is a view of the same memory: on the
	// console both extents address the texels of one surface at the same places. Taking the image
	// over, or displacing it for a request of another height, re-created it whenever two extents
	// alternated and lost the GPU contents the other extent wrote (Saros writes a water tile mask
	// 11 and 9 texels wide each frame: the water went missing in rectangles; its dynamic resolution
	// also binds 8x5 and 5x7 tiles, and 334x223, 324x223, 334x200 and 267x200 intermediates of one
	// layout).
	// - A storage request inside the image's extent binds the image, whatever buffer writes
	//   overlapped it since: an exact request binds it then too. One the image does not contain
	//   grows the image to the extent that contains both, so each later one is inside it.
	// - A texture request inside the image's extent reads a copy of its texels kept beside it
	//   (CopyTextureBeside), whatever its shape or view format: the texels a storage request of
	//   that extent wrote are only in the larger image. Without the copy the request would fall
	//   through to an image read from guest memory, which never got them (Saros accumulates its
	//   fog shadow volume from frame to frame; while the dynamic resolution stepped, every new
	//   extent read old bytes and the picture faded to black). A view of the larger image is no
	//   substitute: normalized coordinates, size queries and filtering at the edge would see the
	//   larger extent (the bloom chain below). The image stays for the other bindings, and the
	//   copy takes the texels again after each newer native write (RefreshTextureCopy).
	// - A texture request of an integer format the image does not contain grows the image as a
	//   storage request does, and reads a copy if the image is larger than the request then.
	const bool texture_view = binding == BindingType::Texture && cached.info.samples == 1 &&
	                          !cached.depth_id && !cached.info.IsDepth();
	const bool same_texels =
	    requested.pixel_format == cached.info.pixel_format ||
	    (!exact_format && requested.IsBlock() == cached.info.IsBlock() &&
	     requested.GetColorTransform() == cached.info.GetColorTransform() &&
	     ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format));
	// GPU contents a partial buffer write published into the buffer cache (the image is refreshed
	// from there at its next use) count as well: replacing the image through guest memory there
	// re-created it every frame.
	const bool gpu_contents = cached.IsGpuModified() || cached.IsBufferModified();
	if (!merged_id && (binding == BindingType::Storage || texture_view) && gpu_contents &&
	    same_texels && requested.data.address == cached.info.data.address &&
	    requested_block == cached_block && requested.type == cached.info.type &&
	    requested.resources == cached.info.resources &&
	    requested.data.size == cached.info.data.size && requested.pitch == cached.info.pitch &&
	    requested.tile_mode == cached.info.tile_mode && requested.extent != cached.info.extent &&
	    std::equal(requested.mip_layout.begin(),
	               requested.mip_layout.begin() + requested.resources.levels,
	               cached.info.mip_layout.begin())) {
		const bool inside = requested.extent.width <= cached.info.extent.width &&
		                    requested.extent.height <= cached.info.extent.height &&
		                    requested.extent.depth <= cached.info.extent.depth;
		auto larger_id = inside ? cached_id : ImageId {};
		if (!inside &&
		    (binding == BindingType::Storage || IsIntegerFormat(requested.pixel_format))) {
			if (const auto grown = UnionExtent(cached.info, requested)) {
				ExtentReport::Add(ExtentReport::Count::UnionGrown);
				larger_id = ExpandImage(*grown, cached_id);
			}
		}
		if (larger_id) {
			if (texture_view && m_slot_images[larger_id].info.extent != requested.extent) {
				ExtentReport::Add(ExtentReport::Count::TextureCopied);
				return {CopyTextureBeside(requested, larger_id)};
			}
			if (inside) {
				ExtentReport::Add(ExtentReport::Count::NarrowerBound);
				return {larger_id, -1, -1, OverlapResult::Served::Reuse};
			}
			return {larger_id};
		}
	}
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id, -1, -1, OverlapResult::Served::Depth};
		}
		// Compare the levels both layouts store. A new texture at a recycled address can
		// have the same extent and pitch but place mip zero after a different mip tail.
		const auto shared_levels =
		    std::min(requested.resources.levels, cached.info.resources.levels);
		const bool guest_texture = binding == BindingType::Texture &&
		                           (!cached.IsGpuModified() || cached.IsDefinitelyCpuDirty() ||
		                            cached.IsBufferModified());
		const bool compare_mips =
		    requested.resources == cached.info.resources ||
		    (guest_texture && requested.resources.levels != cached.info.resources.levels);
		if (requested.tile_mode != cached.info.tile_mode ||
		    (compare_mips && !std::equal(requested.mip_layout.begin(),
		                                 requested.mip_layout.begin() + shared_levels,
		                                 cached.info.mip_layout.begin()))) {
			if (safe_to_delete()) {
				FreeImage(cached_id);
			} else if (displaceable) {
				MarkDisplaced(cached_id);
			}
			return {merged_id};
		}
		// Two descriptors can name the same guest bytes in two layouts the cache cannot hold in one
		// image: Saros lists a slot of its volume pool in a table as BC7 and BC6H volumes of
		// several depths with one padded size. On the console each reads the bytes in its own
		// layout. A request that took the other's image over was taken over in turn when the
		// other bound again, so two such bindings of one dispatch re-created the image until one
		// was left without any. While the cached texture holds nothing but guest bytes the
		// request reads them into an image of its own instead, and the cached one stays for the
		// descriptor that names it, as any image an overlapping one may displace.
		const auto beside_guest_texture = [&]() -> OverlapResult {
			ExtentReport::Add(ExtentReport::Count::BesideGuestTexture);
			if (safe_to_delete()) {
				FreeImage(cached_id);
			} else if (displaceable) {
				MarkDisplaced(cached_id);
			}
			return {merged_id};
		};
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		// Requests that alternate between a smaller and a larger extent of one layout re-create the
		// image each time (a smaller request takes it over below, a larger one takes it back). Once
		// that went on for a chain of re-creations, the smaller image serves the larger request: it
		// holds no texels the larger request did not write, while serving a smaller request from
		// the larger image would show it texels past its edge (Saros' bloom chain alternates
		// between 808 and 800 texels wide for a while; read at 808 it held Inf). Never for a
		// storage request: its writes past the smaller image's edge would be lost.
		if (!merged_id && binding != BindingType::Storage && requested.type == cached.info.type &&
		    requested.pixel_format == cached.info.pixel_format &&
		    requested.resources == cached.info.resources &&
		    requested.extent != cached.info.extent &&
		    requested.extent.width >= cached.info.extent.width &&
		    requested.extent.height >= cached.info.extent.height &&
		    requested.extent.depth >= cached.info.extent.depth && ResizesHeldBack(cached)) {
			ExtentReport::Add(ExtentReport::Count::ResizeHeldBack);
			return {cached_id, -1, -1, OverlapResult::Served::Reuse};
		}
		// Volume depth is not an array-layer count. A larger depth can retain the
		// same block-slice layout while requiring a larger native image. Equal resources mean an
		// equal per-slice layout here, so a request at least as wide and deep contains every texel
		// of the cached volume at the same address (widths may differ within the padded pitch).
		// Bytes buffer writes produced since the cached image's last native write are not in it.
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.width >= cached.info.extent.width &&
		      requested.extent.height == cached.info.extent.height &&
		      requested.extent.depth >= cached.info.extent.depth &&
		      cached.BufferWrittenRange().size == 0))) {
			if (requested.type == cached.info.type && SharesGuestBytes(binding, cached)) {
				return beside_guest_texture();
			}
			return {ExpandImage(requested, cached_id)};
		}
		// PPSA08394
		// A view cannot change the native image type or grow its extent.
		const bool compatible_format =
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format);
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources && compatible_format &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		// Raw face writes can precede the first view of the full floating-point cube.
		const bool compatible_array = !exact_format && compatible_format && !cached.info.IsBlock() &&
		                              requested.extent == cached.info.extent &&
		                              requested.resources.levels == cached.info.resources.levels;
		// PS5 mip tails can expose more levels without increasing the guest allocation.
		if ((requested.pixel_format == cached.info.pixel_format || compatible_array) &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent &&
		      cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		// A smaller texture or storage request with the cached image's layout (its width or height
		// lies inside the padded pitch): a view of the larger image would give the shader the
		// larger extent for size queries, normalized coordinates and edge clamping, so texels past
		// the request's edge, which the title does not write for it, leak in. Saros' first
		// gameplay frame can bind its bloom chain at 808x456 where every later frame binds it at
		// 800x456; read through the 808-wide image the bloom held Inf and the picture turned green
		// and red for the whole session. The request takes the image over. (A render target only
		// renders into an area of its backing, so a smaller one keeps reusing the larger image.)
		// A shallower volume of the same layout is the deeper volume's first slices, and its data
		// their bytes: a view of the deeper volume would stretch normalized depth coordinates over
		// slices the request does not have (Saros binds a BC7 volume slot at depths 36, 44 and 52).
		const bool shallower_volume =
		    requested.IsVolume() && requested.data.size < cached.info.data.size;
		if (!merged_id && (binding == BindingType::Texture || binding == BindingType::Storage) &&
		    requested.type == cached.info.type &&
		    requested.pixel_format == cached.info.pixel_format &&
		    (requested.data.size == cached.info.data.size || shallower_volume) &&
		    requested.resources == cached.info.resources &&
		    requested.extent != cached.info.extent &&
		    requested.extent.width <= cached.info.extent.width &&
		    requested.extent.height <= cached.info.extent.height &&
		    requested.extent.depth <= cached.info.extent.depth) {
			if (SharesGuestBytes(binding, cached)) {
				return beside_guest_texture();
			}
			// Bytes buffer writes produced since the cached image's last native write are newer
			// than the image there: they reach the request through guest memory.
			if (shallower_volume) {
				ExtentReport::Add(ExtentReport::Count::OwnImageShallower);
			}
			if (cached.BufferWrittenRange().size != 0) {
				ExtentReport::Add(ExtentReport::Count::OwnImageReplaced);
				return {ReplaceOverlappedImage(cached_id, merged_id)};
			}
			ExtentReport::Add(ExtentReport::Count::OwnImageCopied);
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		// A texture or storage request in another format whose data reaches past the cached
		// image's: a view of the cached image misses the rest of the request (Saros binds a
		// 40x64x64 A2B10G10R10 volume over a 64x64x44 R16G16 one of its volume pool; the view
		// lacked 20 slices). As for a larger volume of the same format below, the request gets an
		// image of its own, which takes the cached image's GPU contents through guest memory.
		if ((binding == BindingType::Texture || binding == BindingType::Storage) &&
		    requested.pixel_format != cached.info.pixel_format &&
		    requested.data.size > cached.info.data.size) {
			ExtentReport::Add(ExtentReport::Count::LargerOtherFormat);
			return {ReplaceOverlappedImage(cached_id, merged_id)};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {},
			        -1, -1, OverlapResult::Served::Reuse};
		}
		// A larger volume over a smaller one it does not contain: Saros reuses the slots of its
		// volume pool for volumes of another width and a larger depth without unmapping them.
		if (requested.IsVolume()) {
			return {ReplaceOverlappedImage(cached_id, merged_id)};
		}
		EXIT("TextureCache: unresolvable equal-address image overlap, address=0x%016" PRIx64
		     " requested=%ux%u "
		     "cached=%ux%u requested_size=0x%016" PRIx64 " cached_size=0x%016" PRIx64
		     " type=%u/%u tile=%u/%u\n",
		     requested.data.address, requested.resources.levels, requested.resources.layers,
		     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
		     cached.info.data.size, static_cast<uint32_t>(requested.type),
		     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
		     static_cast<uint32_t>(cached.info.tile_mode));
	}

	if (const auto view = requested.SubresourceOf(cached.info); view.mip >= 0) {
		return {cached_id, view.mip, view.layer, OverlapResult::Served::MipView};
	}

	if (const auto view = cached.info.SubresourceOf(requested); view.mip >= 0) {
		if (!merged_id) {
			return {ExpandImage(requested, cached_id)};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
		FreeImage(cached_id);
		return {merged_id};
	}
	if (requested.data.address >= cached.info.data.address) {
		if (safe_to_delete()) {
			FreeImage(cached_id);
		} else if (displaceable) {
			MarkDisplaced(cached_id);
		}
	}
	return {merged_id};
}

bool TextureCache::IsIntegerFormat(vk::Format format) {
	const std::string_view numeric = vk::componentNumericFormat(format, 0);
	return numeric == "UINT" || numeric == "SINT";
}

bool TextureCache::SharesGuestBytes(BindingType binding, const Image& cached) {
	return binding == BindingType::Texture && !cached.IsGpuModified() &&
	       !cached.usage.render_target && !cached.usage.video_out && !cached.binding.is_target &&
	       !cached.binding.shader_write && !cached.depth_id && !cached.info.IsDepth();
}

bool TextureCache::HoldsGpuContents(const Image& image) {
	return image.IsGpuModified() && image.SafeToDownload();
}

bool TextureCache::ResizesHeldBack(const Image& image) const noexcept {
	return image.resize_chain >= ExtentReport::ResizeChainLimit &&
	       image.resize_gc_tick != UINT64_MAX &&
	       m_gc_tick - std::min(m_gc_tick, image.resize_gc_tick) <= ExtentReport::ResizeHoldFrames;
}

uint64_t TextureCache::LastUsedFrame(const Image& image) const noexcept {
	// A lookup (tick_accessed_last) or any bind, render targets included (TouchImage).
	return image.touched_tick == UINT64_MAX
	           ? image.tick_accessed_last
	           : std::max(image.tick_accessed_last, image.touched_tick);
}

uint64_t TextureCache::FramesUnused(const Image& image) const noexcept {
	return m_gc_tick - std::min(m_gc_tick, LastUsedFrame(image));
}

bool TextureCache::KeepsUnusedGpuContents(ImageId id, Image& image) {
	// Holds or held: a CPU store into part of a GPU-written image marks all of it dirty, and a
	// buffer write over it marks it buffer-modified, while the rest of it still holds what the GPU
	// wrote and the title reads next time.
	if (!image.IsGpuModified() && !image.IsBufferModified()) {
		return false;
	}
	return m_layout_holds.Keep(
	    image.layout_hold, id, image.serial, LastUsedFrame(image), m_gc_tick, image.AccountedSize(),
	    [this](ImageId held, uint64_t serial) { return LayoutHoldState(held, serial); });
}

std::pair<UnusedLayoutHold::ImageState*, uint64_t> TextureCache::LayoutHoldState(ImageId  id,
                                                                                 uint64_t serial) {
	auto* owner = m_slot_images.try_get(id);
	if (owner == nullptr || !owner->registered || owner->serial != serial) {
		return {nullptr, 0};
	}
	return {&owner->layout_hold, LastUsedFrame(*owner)};
}

UnusedLayoutHold::LayoutKey TextureCache::HoldLayoutKey(const ImageInfo& info) noexcept {
	return {info.data.address,
	        info.data.size,
	        info.extent.width,
	        info.extent.height,
	        info.extent.depth,
	        static_cast<uint32_t>(info.pixel_format),
	        static_cast<uint32_t>(info.guest_format),
	        info.resources.levels,
	        info.resources.layers,
	        static_cast<uint32_t>(info.type),
	        static_cast<uint32_t>(info.tile_mode)};
}

void TextureCache::NoteHoldRelease(const Image& image) {
	const auto& state = image.layout_hold;
	if (!image.registered || state.reason == UnusedLayoutHold::ReleaseReason::None ||
	    state.released == UnusedLayoutHold::None || state.released != LastUsedFrame(image)) {
		return;
	}
	m_hold_returns.NoteFreed(
	    {HoldLayoutKey(image.info), m_gc_tick, image.AccountedSize(), state.reason});
}

void TextureCache::NoteHoldReturn(Image& image) {
	const auto release = m_hold_returns.TakeReturn(HoldLayoutKey(image.info), m_gc_tick);
	if (!release) {
		return;
	}
	UnusedLayoutHold::Add(UnusedLayoutHold::Count::Returned);
	image.hold_return        = {release->reason, m_gc_tick - release->frame, release->bytes};
	image.hold_return_source = ExtentReport::t_request_source;
}

void TextureCache::ReportHoldReturn(Image& image, const char* contents) {
	const auto hold_return = std::exchange(image.hold_return, {});
	if (hold_return.reason == UnusedLayoutHold::ReleaseReason::None ||
	    !m_hold_return_reporter.Event(std::chrono::steady_clock::now())) {
		return;
	}
	const auto& info = image.info;
	if (m_hold_return_reporter.Started()) {
		LOGF("TextureCache: images the layout hold released came back again after %.0f s without "
		     "one: episode %u (%" PRIu64 " in episode %u)\n",
		     std::chrono::duration<double>(m_hold_return_reporter.Quiet()).count(),
		     m_hold_return_reporter.Episode(), m_hold_return_reporter.PreviousEvents(),
		     m_hold_return_reporter.Episode() - 1);
	}
	const auto decision = m_hold_return_reporter.Note(HoldLayoutKey(info));
	if (decision == ExtentReport::Decision::Closing) {
		LOGF("TextureCache: further images the layout hold released that came back are not "
		     "reported in episode %u (%zu shown; the GpuTiming line counts them)\n",
		     m_hold_return_reporter.Episode(),
		     ExtentReport::EpisodeCases<UnusedLayoutHold::LayoutKey>::Limit);
		return;
	}
	if (decision != ExtentReport::Decision::Report) {
		return;
	}
	char source[96];
	ExtentReport::FormatSource(image.hold_return_source, source, sizeof(source));
	const char* usage = info.IsDepth()              ? "depth"
	                    : image.usage.render_target ? "render target"
	                    : image.usage.video_out     ? "video out"
	                                                : "texture or storage";
	LOGF_COLOR(Log::Color::BrightYellow,
	           "TextureCache: image the layout hold released came back after %" PRIu64
	           " frames: 0x%016" PRIx64 " %ux%ux%u %s (guest %u), levels %u, layers %u, type %u, "
	           "tile %u, size 0x%" PRIx64 ", %s, released %s, first contents from %s, request %s; "
	           "episode %u\n",
	           hold_return.frames, info.data.address, info.extent.width, info.extent.height,
	           info.extent.depth, vk::to_string(info.pixel_format).c_str(),
	           static_cast<uint32_t>(info.guest_format), info.resources.levels,
	           info.resources.layers, static_cast<uint32_t>(info.type),
	           static_cast<uint32_t>(info.tile_mode), info.data.size, usage,
	           hold_return.reason == UnusedLayoutHold::ReleaseReason::Cap ? "by the cap"
	                                                                      : "when memory was short",
	           contents, source, m_hold_return_reporter.Episode());
}

void TextureCache::UpdateLayoutHolds(uint64_t usage_limit) {
	// Memory is short at the critical mark, where the collector starts deleting in earnest, or at
	// the usage limit, where the over-limit pass gives memory back at once: the marks selection
	// feedback starts binding null at. There the hold yields, and below it the hold uses only what
	// is left above HeadroomBytes under that point, so cards with little memory keep what they
	// keep today.
	const auto short_at =
	    usage_limit == 0 ? m_critical_gc_memory : std::min(m_critical_gc_memory, usage_limit);
	const bool active = m_total_used_memory < short_at;
	const auto rest =
	    m_total_used_memory - std::min(m_total_used_memory, m_layout_holds.HeldBytes());
	const auto room = short_at > rest + UnusedLayoutHold::HeadroomBytes
	                      ? short_at - rest - UnusedLayoutHold::HeadroomBytes
	                      : 0;
	m_layout_holds.Update(m_gc_tick, active, room, [this](ImageId held, uint64_t serial) {
		return LayoutHoldState(held, serial);
	});
}

void TextureCache::NoteServedExtent(const ImageDesc& desc, const Image& image, int32_t view_mip,
                                    OverlapResult::Served served, size_t candidates) {
	ExtentReport::Add(ExtentReport::Count::OtherExtent);
	const auto& requested = desc.info;
	const auto& cached    = image.info;
	const auto  decision  = m_extent_reporter.Note(
	    {requested.data.address,
	     {requested.extent.width, requested.extent.height, requested.extent.depth},
	     {cached.extent.width, cached.extent.height, cached.extent.depth}});
	if (decision == ExtentReport::Decision::Closing) {
		LOGF("TextureCache: further requests served by an image of another extent are not "
		     "reported (%zu shown; the GpuTiming line counts them)\n",
		     ExtentReport::Reporter::Limit);
	}
	if (decision != ExtentReport::Decision::Report) {
		return;
	}
	char source[96];
	ExtentReport::FormatSource(ExtentReport::t_request_source, source, sizeof(source));
	const char* binding = "texture";
	switch (desc.type) {
		case BindingType::Texture: binding = "texture"; break;
		case BindingType::Storage: binding = "storage"; break;
		case BindingType::RenderTarget: binding = "render target"; break;
		case BindingType::DepthTarget: binding = "depth target"; break;
		case BindingType::VideoOut: binding = "video out"; break;
	}
	const char* via = "an earlier overlap";
	switch (served) {
		case OverlapResult::Served::None: break;
		case OverlapResult::Served::Reuse:
			via = "overlap reuse (other format or not larger)";
			break;
		case OverlapResult::Served::MipView: via = "mip view"; break;
		case OverlapResult::Served::Depth: via = "depth overlap"; break;
	}
	LOGF("TextureCache: %s request at 0x%016" PRIx64
	     " served by an image of another extent: requested %ux%ux%u, image %ux%ux%u (view mip %d), "
	     "pitch %u/%u, format %s/%s (guest %u/%u), levels %u/%u, layers %u/%u, size 0x%" PRIx64
	     "/0x%" PRIx64 ", type %u/%u, tile %u/%u, via %s, %zu overlapping image(s), %s\n",
	     binding, requested.data.address, requested.extent.width, requested.extent.height,
	     requested.extent.depth, cached.extent.width, cached.extent.height, cached.extent.depth,
	     view_mip, requested.pitch, cached.pitch, vk::to_string(requested.pixel_format).c_str(),
	     vk::to_string(cached.pixel_format).c_str(), static_cast<uint32_t>(requested.guest_format),
	     static_cast<uint32_t>(cached.guest_format), requested.resources.levels,
	     cached.resources.levels, requested.resources.layers, cached.resources.layers,
	     requested.data.size, cached.data.size, static_cast<uint32_t>(requested.type),
	     static_cast<uint32_t>(cached.type), static_cast<uint32_t>(requested.tile_mode),
	     static_cast<uint32_t>(cached.tile_mode), via, candidates, source);
}

void TextureCache::MarkDisplaced(ImageId id) {
	auto& image     = m_slot_images[id];
	image.displaced = true;
	if (!image.displaced_listed) {
		image.displaced_listed = true;
		m_displaced_images.emplace_back(id, image.serial);
	}
}

void TextureCache::ReleaseDisplaced(bool pressured) {
	// Entries of images used again, deleted or replaced under a reused id are dropped. Under
	// pressure the rest are freed oldest first, except those holding GPU-written contents (see
	// ResolveOverlap): an overlapping image superseded their contents, so they are not downloaded.
	size_t kept = 0;
	for (const auto& [id, serial]: m_displaced_images) {
		auto* image = m_slot_images.try_get(id);
		if (image == nullptr || image->serial != serial) {
			continue;
		}
		if (!image->registered || !image->displaced) {
			image->displaced_listed = false;
			continue;
		}
		if (pressured && m_total_used_memory >= m_pressure_gc_memory && !image->depth_id &&
		    FramesUnused(*image) > NumFramesBeforePressureRemoval && !HoldsGpuContents(*image) &&
		    image->heap_refs.load(std::memory_order_relaxed) == 0u &&
		    !KeepsUnusedGpuContents(id, *image)) {
			FreeImage(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			continue;
		}
		m_displaced_images[kept++] = {id, serial};
	}
	m_displaced_images.resize(kept);
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	NoteLayoutChange(info.data.address, info.data.size);
	RefreshCopySource(source_id);
	const auto expanded_id = InsertImage(info, m_slot_images[source_id].backing.memory_class);
	auto&      source      = m_slot_images[source_id];
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
	}
	// Re-creations of the memory within ExtentReport::ResizeChainFrames of the last one continue
	// its chain.
	auto&      expanded = m_slot_images[expanded_id];
	const bool chained =
	    source.resize_gc_tick != UINT64_MAX &&
	    m_gc_tick - std::min(m_gc_tick, source.resize_gc_tick) <= ExtentReport::ResizeChainFrames;
	expanded.resize_chain   = chained ? source.resize_chain + 1 : 1;
	expanded.resize_gc_tick = m_gc_tick;
	if (chained) {
		ExtentReport::Add(ExtentReport::Count::RecreatedAgain);
	}
	InitializeImage(expanded_id);
	if (const auto view = source.info.SubresourceOf(info); view.mip >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
	} else {
		CopyImage(expanded_id, source_id);
		InheritColorMetadata(m_slot_images[expanded_id], m_slot_images[source_id]);
	}
	FreeImage(source_id);
	return expanded_id;
}

std::optional<ImageInfo> TextureCache::UnionExtent(const ImageInfo& cached,
                                                   const ImageInfo& requested) {
	auto grown        = cached;
	grown.extent      = {std::max(cached.extent.width, requested.extent.width),
	                     std::max(cached.extent.height, requested.extent.height),
	                     std::max(cached.extent.depth, requested.extent.depth)};
	grown.pitch       = 0;
	grown.data.size   = 0;
	const auto levels = cached.resources.levels;
	if (grown.TryUpdateSize() != nullptr || grown.data.size != cached.data.size ||
	    grown.pitch != cached.pitch || levels > grown.mip_layout.size() ||
	    !std::equal(cached.mip_layout.begin(), cached.mip_layout.begin() + levels,
	                grown.mip_layout.begin())) {
		return std::nullopt;
	}
	return grown;
}

ImageId TextureCache::CopyTextureBeside(const ImageInfo& info, ImageId source_id) {
	NoteLayoutChange(info.data.address, info.data.size);
	const auto copy_id = InsertImage(info, MemoryPriority::Class::Cache);
	auto&      copy    = m_slot_images[copy_id];
	copy.texture_copy  = true;
	// Not yet copied: RefreshTextureCopy copies whatever the source last wrote.
	copy.copied_write_sequence = ~m_slot_images[source_id].native_write_sequence;
	RefreshTextureCopy(copy_id);
	return copy_id;
}

ImageId TextureCache::TextureCopySource(ImageId copy_id) {
	const auto& copy = m_slot_images[copy_id];
	ImageId     source {};
	uint64_t    newest = 0;
	// The walk only reads images, as ForEachImageInRegion requires.
	ForEachImageInRegion(
	    copy.info.data.address, copy.info.data.size, [&](ImageId id, const Image& image) {
		    if (id == copy_id || !image.registered || image.texture_copy || image.depth_id ||
		        image.info.IsDepth() || image.info.data != copy.info.data ||
		        image.info.type != copy.info.type || image.info.IsBlock() != copy.info.IsBlock() ||
		        !ImageViewOps::FormatsCompatible(image.info.pixel_format, copy.info.pixel_format) ||
		        image.info.resources != copy.info.resources ||
		        image.info.tile_mode != copy.info.tile_mode ||
		        image.info.pitch != copy.info.pitch ||
		        image.info.extent.width < copy.info.extent.width ||
		        image.info.extent.height < copy.info.extent.height ||
		        image.info.extent.depth < copy.info.extent.depth) {
			    return;
		    }
		    if (!source || image.native_write_sequence >= newest) {
			    source = id;
			    newest = image.native_write_sequence;
		    }
	    });
	return source;
}

void TextureCache::RefreshTextureCopy(ImageId copy_id) {
	const auto source_id = TextureCopySource(copy_id);
	if (!source_id) {
		// The source went away: the copy is an ordinary image now and reads guest memory, where
		// the source's write-back went (InitializeImage waits for it).
		m_slot_images[copy_id].texture_copy = false;
		m_slot_images[copy_id].MarkCpuDirty();
		return;
	}
	auto& copy    = m_slot_images[copy_id];
	auto& current = m_slot_images[source_id];
	// A binding of the copy is a use of the image it copies, as a binding of the image is: only
	// that image holds the texels, so it must not age out or stay displaced while it is read.
	TouchImage(current);
	if (copy.copied_write_sequence == current.native_write_sequence && !copy.IsCpuDirty() &&
	    !copy.IsBufferModified() && !current.IsCpuDirty() && !current.IsBufferModified()) {
		return;
	}
	const bool again =
	    copy.copied_write_sequence != ~m_slot_images[source_id].native_write_sequence;
	RefreshCopySource(source_id);
	auto& source = m_slot_images[source_id];
	auto& target = m_slot_images[copy_id];
	TrackImage(copy_id);
	target.RefreshComplete();
	target.ClearBufferModified();
	target.CopyImage(source);
	// The texels are the source's: the copy is never downloaded nor counted as holding them.
	target.ClearGpuModified();
	target.copied_write_sequence = source.native_write_sequence;
	InheritColorMetadata(target, source);
	if (again) {
		ExtentReport::Add(ExtentReport::Count::TextureCopyRefreshed);
	}
	const ExtentReport::CopyCase copied {
	    target.info.data.address,
	    {target.info.extent.width, target.info.extent.height, target.info.extent.depth},
	    {source.info.extent.width, source.info.extent.height, source.info.extent.depth},
	    static_cast<uint32_t>(target.info.pixel_format),
	    static_cast<uint32_t>(target.info.guest_format),
	    ExtentReport::t_request_source};
	std::scoped_lock lock {m_copy_window_lock};
	m_copy_window.Note(copied, again);
}

ExtentReport::CopyWindow::Taken TextureCache::TakeCopyWindow() {
	std::scoped_lock lock {m_copy_window_lock};
	return m_copy_window.Take();
}

ImageId TextureCache::ReplaceOverlappedImage(ImageId cached_id, ImageId merged_id) {
	// The memory holds the cached image's GPU-written contents unless they are superseded (a
	// displaced image) or another image over the same memory may hold newer bytes there.
	auto&      cached    = m_slot_images[cached_id];
	const bool shared    = MemorySharedWithOtherContents(cached_id, merged_id);
	const bool contents  = HoldsGpuContents(cached) && !cached.displaced;
	const bool published = contents && !shared && BcAlias::Publish(*this, cached);
	if (contents && !published) {
		ExtentReport::Add(ExtentReport::Count::ReplacedWithoutContents);
		const auto decision = m_replace_reporter.Note(
		    {cached.info.data.address,
		     {cached.info.extent.width, cached.info.extent.height, cached.info.extent.depth},
		     shared});
		if (decision == ExtentReport::Decision::Closing) {
			LOGF("TextureCache: further images replaced without their GPU contents are not "
			     "reported (%zu shown; the GpuTiming line counts them)\n",
			     ExtentReport::Cases<ExtentReport::LostKey>::Limit);
		} else if (decision == ExtentReport::Decision::Report) {
			char source[96];
			ExtentReport::FormatSource(ExtentReport::t_request_source, source, sizeof(source));
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: replaced image 0x%016" PRIx64 " (%ux%ux%u) without its GPU "
			           "contents (%s), request %s\n",
			           cached.info.data.address, cached.info.extent.width,
			           cached.info.extent.height, cached.info.extent.depth,
			           shared ? "memory shared" : "not downloadable", source);
		}
	}
	if (merged_id) {
		// The request already resolved to an image: it keeps its own contents where both
		// overlap and takes the published ones elsewhere.
		auto& merged = m_slot_images[merged_id];
		if (HoldsGpuContents(merged)) {
			(void)BcAlias::Publish(*this, merged);
		} else if (published) {
			merged.MarkBufferModified();
		}
	}
	auto& retired = m_slot_images[cached_id];
	retired.binding.needs_rebind |= retired.binding.is_bound || retired.binding.is_target;
	FreeImage(cached_id);
	return merged_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset) {
	auto& destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	if (binding != BindingType::DepthTarget) {
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		// A tiled image the tiler can write directly needs no linear copy and no buffer-to-image
		// copy of it.
		if (m_tiler.DetileIntoImage(source.Handle(), source_offset, destination)) {
			NoteTextureUpload(info.data.size);
			return;
		}
		const auto linear = m_tiler.Detile(source.Handle(), source_offset, info);
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		NoteTextureUpload(linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.LinearLayout().slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = DepthStencilTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	NoteTextureUpload(linear.size);
}

void TextureCache::InitializeImage(ImageId id) {
	auto& image = m_slot_images[id];
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		ReportHoldReturn(image, "nothing (a compressed video out image)");
		image.RefreshComplete();
		return;
	}
	if (image.info.samples > 1) {
		ReportHoldReturn(image, "nothing (a multisampled image)");
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (!upload) {
		ReportHoldReturn(image, "nothing (no upload)");
	}
	if (upload) {
		// An image created again over memory its write-back stored starts from the stored bytes
		// (once they landed), as it does when no buffer holds the range: a buffer that does keeps
		// the bytes it had before the written-back image was rendered. Another image over that
		// memory (Saros streams flipbook arrays into memory a transient target was written back
		// from) takes what a buffer holds, the bytes later GPU writes put there.
		const auto written_back = TakeWrittenBack(image);
		if (written_back) {
			m_scheduler.Wait(*written_back);
			m_scheduler.WaitPriorityOperations(*written_back);
		}
		if (image.hold_return.reason != UnusedLayoutHold::ReleaseReason::None) {
			ReportHoldReturn(image, written_back ? "guest bytes of its write-back record"
			                        : m_buffer_cache.IsRegionGpuModified(image.info.data.address,
			                                                             image.info.data.size)
			                            ? "the buffer cache, GPU-written bytes there"
			                            : "the buffer cache, guest bytes");
		}
		const auto [source, source_offset] =
		    written_back ? m_buffer_cache.ReadGuestBytesForImage(image.info.data.address,
		                                                         image.info.data.size)
		                 : m_buffer_cache.ObtainBufferForImage(image.info.data.address,
		                                                       image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		UploadImage(image, *source, source_offset);
		image.ClearBufferModified();
	}
	image.RefreshComplete();
}

TextureCache::WrittenBackMetadata
TextureCache::WrittenBackMetadata::Of(const Image& image) noexcept {
	return {image.native_write_sequence, image.metadata_read_sequence,
	        image.metadata_write_sequence, image.unexpanded_clear};
}

void TextureCache::InheritColorMetadata(Image& image, const Image& source) {
	const auto& metadata = image.info.metadata;
	if ((metadata.kind != ImageMetadataKind::Dcc && metadata.kind != ImageMetadataKind::Cmask) ||
	    metadata.kind != source.info.metadata.kind ||
	    metadata.range.address != source.info.metadata.range.address) {
		return;
	}
	image.native_write_sequence =
	    std::max(image.native_write_sequence, source.native_write_sequence);
	image.metadata_read_sequence  = source.metadata_read_sequence;
	image.metadata_write_sequence = source.metadata_write_sequence;
	image.unexpanded_clear        = source.unexpanded_clear;
}

void TextureCache::NoteWrittenBack(const GuestRange& range, uint64_t tick,
                                   const WrittenBackLayout&   layout,
                                   const WrittenBackMetadata& metadata) {
	ForgetWrittenBack(range.address, range.size, false);
	m_written_back.insert_or_assign(range.address, WrittenBack {range, tick, layout, metadata});
}

void TextureCache::ForgetWrittenBack(uint64_t address, uint64_t size, bool covered_ok) {
	if (m_written_back.empty()) {
		return;
	}
	// A write range that covers a record whole may be conservative (the extent of a written V#):
	// as for images (PrepareGpuBufferWrite), it says nothing about the bytes it changed.
	const auto end   = address + size;
	auto       first = m_written_back.lower_bound(address);
	const auto last  = m_written_back.lower_bound(end);
	// The records do not overlap: of those that start before the range, only the last one can
	// reach into it, and of those that start inside, only the last one can reach past its end.
	if (first != m_written_back.begin()) {
		if (const auto before = std::prev(first); before->second.range.End() > address) {
			m_written_back.erase(before);
		}
	}
	if (covered_ok && first != last) {
		first = std::prev(last);
		if (first->second.range.End() <= end) {
			return;
		}
	}
	m_written_back.erase(first, last);
}

std::map<uint64_t, TextureCache::WrittenBack>::iterator
TextureCache::FindWrittenBack(const GuestRange& range) {
	const auto next = m_written_back.upper_bound(range.address);
	if (next == m_written_back.begin()) {
		return m_written_back.end();
	}
	const auto record = std::prev(next);
	return range.End() <= record->second.range.End() ? record : m_written_back.end();
}

std::optional<uint64_t> TextureCache::TakeWrittenBack(Image& image) {
	const auto record = FindWrittenBack(image.info.data);
	if (record == m_written_back.end()) {
		return std::nullopt;
	}
	const auto tick = record->second.tick;
	if (record->second.layout != WrittenBackLayout::Of(image.info)) {
		m_written_back.erase(record);
		return std::nullopt;
	}
	// The record stays: until a buffer write or an unmap touches the memory, or another write-back
	// replaces it, guest memory holds the image's latest bytes, also for the next image of this
	// layout should this one be freed without being written back (it is not rendered meanwhile).
	AdoptWrittenBackMetadata(image);
	return tick;
}

void TextureCache::AdoptWrittenBackMetadata(Image& image) {
	if (image.metadata_read_sequence != 0) {
		return;
	}
	const auto record = FindWrittenBack(image.info.data);
	if (record == m_written_back.end() ||
	    record->second.layout != WrittenBackLayout::Of(image.info)) {
		return;
	}
	// The image starts from the written-back native contents, so it continues that image's
	// metadata history: a clear code read before them stays stale.
	const auto& metadata = record->second.metadata;
	image.native_write_sequence =
	    std::max(image.native_write_sequence, metadata.native_write_sequence);
	image.metadata_read_sequence  = metadata.metadata_read_sequence;
	image.metadata_write_sequence = metadata.metadata_write_sequence;
	image.unexpanded_clear        = metadata.unexpanded_clear;
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                       uint32_t metadata_base_layer) {
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	{
		std::scoped_lock lock {m_lock};
		auto& image         = m_slot_images[id];
		image.info.metadata = desc.info.metadata;
		// Native color metadata must not retain a reused HTile clear flag.
		m_surface_metas.erase(range.address);
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	// Color metadata slices consist of complete 4 KiB blocks.
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		EXIT("TextureCache: color metadata slices must contain aligned 4 KiB blocks\n");
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	const auto slice_size = range.size / layers;
	// Each slice holds the viewed mip's metadata in one run; DCC mips past the first tail mip
	// have none. FindImage moves base_level only for one-mip descriptors, which keep the slice.
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	const auto run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	// A descriptor can still name metadata in memory the guest has unmapped (a T# left in a table
	// after its heap was released, with the texture data elsewhere). Such metadata holds no
	// fast-clear state: the texture unit would fault on it, so nothing on PS5 samples it. The
	// image keeps its contents.
	if (!LibKernel::Memory::IsBacked(viewed.address, viewed.size)) {
		return;
	}
	// Another reader may already have downloaded the metadata and consumed its GPU-modified
	// state, so the watched write sequence is what tells a re-applied clear from a stale one.
	const auto write_sequence   = m_buffer_cache.WatchedWriteSequence(range.address, range.size);
	bool       metadata_written = false;
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 5u),
			                     clears[key].clearValue.color)) {
				keys |= 1u << key;
			}
		}
		// No selected key to clear, or none left since the last check. Runs that fill their slices
		// are one contiguous range, and a checked set holds maximal ranges: it contains every run
		// exactly when it contains `viewed` (one lookup per key instead of one per key and slice).
		bool checked = true;
		if (mip.size == slice_size) {
			checked = m_buffer_cache.IsColorMetadataChecked(viewed.address, viewed.size, keys);
		} else {
			for (uint32_t slice = 0; slice < count && checked; slice++) {
				checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip.size, keys);
			}
		}
		if (checked) {
			return;
		}
		{
			std::scoped_lock lock {m_lock};
			auto&            image = m_slot_images[id];
			// Compressed images cannot upload, so they must already hold native contents.
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			// 2D-array attachment views select 2D layers or, of a volume, depth slices.
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(view.format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				// The GPU selects each slice's clear, so the CPU never waits for the metadata.
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				InitializeImage(id);
				const bool expand = desc.type != BindingType::VideoOut;
				const auto [buffer, offset] =
				    m_buffer_cache.ObtainBuffer(viewed.address, viewed.size, expand);
				const auto predicates = m_tiler.CheckColorClear(
				    {buffer->Handle(), offset, viewed.size}, slice_size, count, keys, expand);
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip.size, keys);
				}
				const auto command = m_scheduler.Current().Handle();
				const auto area    = BeginColorRendering(image, view.format, view.base_level,
				                                         image_first, count, nullptr, command);
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				command.endRendering();
				CommitGpuWrite(image);
				// The next writer of the metadata need not submit early for this reader.
				m_buffer_cache.NoteWatchedRead(range.address, range.size, false);
				return;
			}
		}
		// Finish native metadata writes before reading backing bytes. This can submit the
		// scheduler, so discovery runs before final draw uploads and never holds the texture
		// lock across it.
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		const Common::GpuTiming::SyncScope sync_reason(
		    Common::GpuTiming::SyncReason::MetadataCheck);
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false);
		m_buffer_cache.NoteWatchedRead(range.address, range.size, true);
		metadata_written = true;
	}
	bool gpu_written = metadata_written;
	if (m_buffer_cache.ConsumeCpuModified(range.address, range.size)) {
		metadata_written = true;
	}
	const auto covers = [&viewed](const GuestRange& outer) {
		return outer.size != 0 && outer.address <= viewed.address && viewed.End() <= outer.End();
	};
	// Whether an applied clear may expand its keys in guest memory, as a decompress pass would:
	// only for the image's own metadata, the keys a color target binding names. A texture
	// descriptor can name memory the guest has reused for other data since (a descriptor left in a
	// table): that memory is never written, and the clear its bytes describe only goes to the
	// image. A target's own metadata stops being its own once the guest CPU stores into the
	// target's memory (MetadataOwnership): keys the CPU wrote there since are no clear at all.
	auto clear_use = MetadataOwnership::ClearUse::ImageOnly;
	// The rule before ownership could lapse would have expanded the keys.
	bool lapsed_owner = false;
	{
		std::scoped_lock lock {m_lock};
		auto&            image = m_slot_images[id];
		AdoptWrittenBackMetadata(image);
		// Rendering natively leaves the guest's metadata as it was, so a clear code already read
		// before a later native write is stale: honouring it again would wipe what was rendered.
		// Metadata the GPU wrote since (a new clear) is read afresh.
		if (write_sequence != image.metadata_write_sequence) {
			metadata_written              = true;
			gpu_written                   = true;
			image.metadata_write_sequence = write_sequence;
		}
		lapsed_owner = image.usage.render_target && covers(image.lapsed_target_metadata);
		clear_use    = MetadataOwnership::Decide(
		    desc.type == BindingType::RenderTarget,
		    image.usage.render_target && covers(image.target_metadata), lapsed_owner, gpu_written);
		// A clear applied without expanding its keys stays applied until the metadata changes.
		if (!metadata_written && image.metadata_read_sequence != 0 &&
		    (image.native_write_sequence > image.metadata_read_sequence ||
		     covers(image.unexpanded_clear))) {
			return;
		}
		image.metadata_read_sequence = ++m_event_sequence;
		image.unexpanded_clear       = {};
	}
	bool unexpanded = false;
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = run(slice);
		uint8_t code = 0;
		if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		if (code == DccConstant::Key && !volume_texture &&
		    desc.info.metadata.kind == ImageMetadataKind::Dcc) {
			// Decompressing writes the slice's data and keys in guest memory.
			if (clear_use == MetadataOwnership::ClearUse::Expand) {
				ExpandDccConstantSlice(id, desc, address, slice_size, first + slice);
			} else if (lapsed_owner) {
				MetadataOwnership::DeclinedCount().fetch_add(1, std::memory_order_relaxed);
			}
			continue;
		}
		vk::ClearValue clear {};
		if (!DecodeColorClear(desc, code, clear.color)) {
			continue;
		}
		std::array<uint8_t, MetadataBlockSize> block;
		std::array<uint8_t, MetadataBlockSize> codes;
		codes.fill(code);
		bool uniform = true;
		for (uint64_t offset = 0; uniform && offset < mip.size; offset += block.size()) {
			const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
			if (!LibKernel::Memory::TryReadBacking(address + offset, block.data(), size)) {
				EXIT("TextureCache: failed to read color metadata slice\n");
			}
			uniform = std::memcmp(block.data(), codes.data(), size) == 0;
		}
		if (!uniform) {
			continue;
		}
		if (clear_use != MetadataOwnership::ClearUse::Expand && lapsed_owner) {
			MetadataOwnership::DeclinedCount().fetch_add(1, std::memory_order_relaxed);
		}
		if (clear_use == MetadataOwnership::ClearUse::Ignore) {
			// Read again only after a write to the metadata.
			MetadataOwnership::IgnoredCount().fetch_add(1, std::memory_order_relaxed);
			unexpanded = true;
			continue;
		}
		{
			std::scoped_lock lock {m_lock};
			const auto& image = m_slot_images[id];
			const bool depth = image.info.IsDepth();
			if (depth) {
				const auto value = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
			            view.base_level, view.level_count,
			            image_first + slice, 1}, clear);
		}
		// Publish the conversion's expanded keys without treating them as guest writes
		// to overlapping image data. Invalidate the buffer before updating its backing.
		if (clear_use != MetadataOwnership::ClearUse::Expand) {
			unexpanded = true;
		} else if (desc.type != BindingType::VideoOut) {
			block.fill(0xff);
			m_buffer_cache.InvalidateMemory(address, mip.size);
			const Common::GuestStoreScope store_path(Common::GuestStorePath::MetadataClearPublish,
			                                         desc.info.data.address);
			for (uint64_t offset = 0; offset < mip.size; offset += block.size()) {
				const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
				LibKernel::Memory::WriteBacking(address + offset, block.data(), size);
			}
		}
	}
	if (unexpanded) {
		std::scoped_lock lock {m_lock};
		m_slot_images[id].unexpanded_clear = viewed;
	}
}

void TextureCache::ExpandDccConstantSlice(ImageId id, const ImageDesc& desc,
                                          uint64_t metadata_address, uint64_t metadata_size,
                                          uint32_t layer) {
	const auto& info   = desc.info;
	const auto  layers = info.TransferLayers();
	if (desc.type == BindingType::VideoOut || info.IsDepth() || info.IsVolume() ||
	    info.samples != 1 || !info.IsTiled() || info.IsBlock() ||
	    !DccConstant::SupportsElementBytes(info.bytes_per_block) || layers == 0 ||
	    info.data.size % layers != 0 || (info.data.size / layers) % DccConstant::BlockBytes != 0) {
		return;
	}
	{
		std::scoped_lock lock {m_lock};
		const auto&      image = m_slot_images[id];
		// Only guest bytes the pending upload will read are decoded. Without one, the native image
		// is newer than guest memory (or already holds this decode) and stays as it is.
		if (image.info.data != info.data || image.info.samples != 1 ||
		    !(image.IsBufferModified() || image.IsCpuDirty())) {
			return;
		}
	}
	std::vector<uint8_t> keys(metadata_size);
	if (!LibKernel::Memory::TryReadBacking(metadata_address, keys.data(), keys.size())) {
		EXIT("TextureCache: failed to read color metadata slice\n");
	}
	// Key bytes are swizzled relative to the blocks they describe, so only a slice made of
	// single-value blocks is decoded; mixed slices keep their raw bytes.
	if (!DccConstant::IsConstantSlice(keys)) {
		return;
	}
	// Decompress the slice in guest memory, as a DCC decompress pass would: the value of each
	// 256-byte block is its first pixel, and every byte of the block must hold it before upload.
	const auto data_size    = info.data.size / layers;
	const auto data_address = info.data.address + data_size * layer;
	InvalidateMemoryFromGPU(data_address, data_size);
	const auto [buffer, offset] = m_buffer_cache.ObtainBuffer(data_address, data_size, true);
	m_tiler.ExpandDccConstantBlocks({buffer->Handle(), offset, data_size}, info.bytes_per_block);
	{
		std::scoped_lock lock {m_lock};
		auto&            image = m_slot_images[id];
		if (image.IsGpuModified()) {
			image.ClearGpuModified();
		}
		image.MarkBufferModified();
	}
	// The blocks are uncompressed now; publish that like the keys of an expanded clear.
	std::fill(keys.begin(), keys.end(), uint8_t {0xff});
	m_buffer_cache.InvalidateMemory(metadata_address, metadata_size);
	const Common::GuestStoreScope store_path(Common::GuestStorePath::DccConstantPublish,
	                                         data_address);
	LibKernel::Memory::WriteBacking(metadata_address, keys.data(), keys.size());
}

void TextureCache::RefreshImage(ImageId id) {
	if (m_slot_images[id].texture_copy) {
		RefreshTextureCopy(id);
	}
	auto& image = m_slot_images[id];
	if (image.depth_id &&
	    (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	     m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	ResolveMaybeCpuDirty(id);
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id);
}

void TextureCache::ResolveMaybeCpuDirty(ImageId id) {
	auto& image = m_slot_images[id];
	// An image tracked in part is maybe-dirty for stores into its bytes on the unwatched edge
	// pages. With readback on, a GPU-written image's own bytes land there without a fault (as for
	// MarkDirtyIfEdgesModified): changed edges prove no guest store then.
	const bool own_readback =
	    image.IsGpuModified() && image.IsTracked() && image.track_addr < image.track_addr_end &&
	    (image.track_addr != image.info.data.address ||
	     image.track_addr_end != image.info.data.End()) &&
	    (m_readback_linear_images || m_readback_tiled_images || m_readback_storage_images);
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		if (own_readback) {
			image.ClearMaybeCpuDirty();
		} else {
			image.ResolveMaybeCpuHash(image.HashGuestEdges());
		}
	}
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
			}
		});
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info, MemoryPriority::Class::Target);
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		m_resolve_cache.Invalidate();
		// A standalone stencil target can become the stencil plane of this combined target.
		// Preserve its last GPU writes before the record begins referring to its new owner.
		if (!record.depth_id && record.backing.format == vk::Format::eS8Uint &&
		    record.IsGpuModified()) {
			RefreshImage(association);
			EXIT_NOT_IMPLEMENTED(record.backing.samples != 1 || depth.backing.samples != 1);
			const auto linear = m_tiler.GetScratchBuffer(record.info.LinearSize());
			auto       copies = record.info.BufferCopies(linear.offset);
			record.Download(copies, linear.buffer, linear.offset, linear.size);
			for (auto& copy: copies) {
				copy.imageSubresource.baseArrayLayer += depth.stencil_subresources.base_layer;
			}
			depth.Upload(copies, linear.buffer, linear.offset, linear.size);
		}
		// Associating changes how both ranges resolve; associating them again as they are (every
		// draw that targets the depth image does) changes nothing.
		NoteLayoutChange(stencil.address, stencil.size);
		NoteLayoutChange(depth.info.data.address, depth.info.data.size);
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
	}

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	return LookupImage(desc, exact_format, nullptr);
}

ImageId TextureCache::LookupImage(ImageDesc& desc, bool exact_format, bool* sole_owner) {
	ValidateImageDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;
	desc.metadata_base_layer       = metadata_base_layer;

	ImageId result {};
	{
		std::scoped_lock lock {m_lock};
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		// A texture copy serves texture bindings only; others reach the image it copies. One whose
		// source went away is an ordinary image.
		const auto candidate_count = candidates.size();
		if (desc.type != BindingType::Texture) {
			for (auto it = candidates.begin(); it != candidates.end();) {
				auto& image = m_slot_images[*it];
				if (image.texture_copy && TextureCopySource(*it)) {
					candidates.erase(it);
					continue;
				}
				if (image.texture_copy) {
					image.texture_copy = false;
					image.MarkCpuDirty();
				}
				++it;
			}
		}
		bool block_alias = false;

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			// Stencil descriptors name the associated plane; its depth owner supplies
			// the native image and the canonical guest tiling.
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.Covers(desc.info.resources) &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				result = id;
				break;
			}
			// Even equal-sized allocations can place different mip chains within one tail tile.
			if (image.info.resources.levels == desc.info.resources.levels &&
			    SameBacking(image.info, desc.info, exact_format)) {
				result = id;
			} else if (image.SafeToDownload() &&
			           BcAlias::Matches(desc.info, image.info)) {
				block_alias = true;
			}
		}
		desc.stamp = m_resolve_cache.Stamp(desc.info, candidates.size(), result);
		const ImageId matched = block_alias || candidate_count != 1 ? ImageId {} : result;

		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		bool    inserted   = false;
		auto    served     = OverlapResult::Served::None;
		if (!result) {
			// Later candidates resolve against a view's container and keep its layout, so
			// only a new view replaces the view's mip and layer.
			for (const auto candidate: candidates) {
				// A texture copy of another extent holds nothing its source does not: the request
				// resolves against the source.
				if (const auto& image = m_slot_images[candidate];
				    image.registered && image.texture_copy && image.info.data == desc.info.data &&
				    TextureCopySource(candidate)) {
					continue;
				}
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto overlap = ResolveOverlap(merged_info, desc.type, candidate, result, exact_format);
				if (overlap.image) {
					result = overlap.image;
					if (overlap.served != OverlapResult::Served::None) {
						served = overlap.served;
					}
				}
				if (overlap.mip >= 0) {
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			// PS5: image heaps hold a descriptor per dynamic-resolution extent of a render target,
			// and only one extent at an address holds data, so heap lookups create no second one.
			if (!result && desc.heap &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    return image != nullptr && image->registered &&
					       image->heap_refs.load(std::memory_order_relaxed) != 0u &&
					       image->info.data.address == desc.info.data.address &&
					       image->info.type == desc.info.type &&
					       image->info.extent != desc.info.extent;
			    })) {
				return {};
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				if (candidate != result && owner.registered && !owner.IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner.info)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			// Shader-converted color views need their raw texels even when the guest
			// address also has a depth image whose sampling view would return depth.
			const bool needs_color = resolved.info.IsDepth() &&
			                         Prospero::RemapTextureFormat(desc.info.guest_format) !=
			                             desc.info.guest_format;
			if (needs_color || (exact_format && resolved.info.pixel_format != desc.info.pixel_format)) {
				result = {};
			} else if (!resolved.info.resources.Covers(desc.info.resources)) {
				FreeImage(result);
				result = {};
			}
		}
		if (!result) {
			// Images the GPU writes are targets; the rest are cached textures.
			result         = InsertImage(desc.info, desc.type == BindingType::Texture
			                                            ? MemoryPriority::Class::Cache
			                                            : MemoryPriority::Class::Target);
			auto& inserted_image = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted_image.info.data.address,
			                                    inserted_image.info.data.size)) {
				inserted_image.MarkBufferModified();
			}
			inserted = true;
		}
		auto& image = m_slot_images[result];
		if (!inserted) {
			// A few compares per lookup; the rare mismatch is logged once per case.
			const auto& requested_extent = desc.info.extent;
			const auto& served_extent    = image.info.extent;
			if (ExtentReport::Differs(
			        {requested_extent.width, requested_extent.height, requested_extent.depth},
			        desc.info.IsBlock(),
			        {served_extent.width, served_extent.height, served_extent.depth},
			        image.info.IsBlock(), image.info.IsVolume(),
			        static_cast<uint32_t>(std::max(view_mip, 0)))) {
				NoteServedExtent(desc, image, view_mip, served, candidates.size());
			}
		}
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		if (view_layer >= 0) {
			desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
		}
		if (desc.type == BindingType::DepthTarget && image.depth_id) {
			// The combined attachment already owns this stencil plane.
			desc.view_info.base_layer += image.stencil_subresources.base_layer;
			result                = image.depth_id;
			desc.view_info.format = m_slot_images[result].backing.format;
		}
		image.tick_accessed_last  = m_gc_tick;
		image.tick_submitted_last = m_scheduler.CurrentTick();
		TouchImage(image);
		if (sole_owner != nullptr) {
			*sole_owner = matched && result == matched;
		}
	}
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto& image = m_slot_images[result];
		const bool guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

bool TextureCache::FindRememberedImage(ImageLookup& lookup, bool exact_format, ImageDesc& desc,
                                       ImageId& id) {
	if (!lookup.valid || lookup.exact_format != exact_format ||
	    lookup.input.type == BindingType::VideoOut) {
		return false;
	}
	if (m_scheduler.Current().IsInvalid()) {
		EXIT("TextureCache: image lookup requires a valid command buffer\n");
	}
	{
		std::scoped_lock lock {m_lock};
		auto*            image = m_slot_images.try_get(lookup.image);
		if (image == nullptr || !image->registered || image->binding.needs_rebind ||
		    image->depth_id ||
		    LayoutChangedSince(lookup.stamp, lookup.input.info.data.address,
		                       lookup.input.info.data.size)) {
			return false;
		}
		image->tick_accessed_last  = m_gc_tick;
		image->tick_submitted_last = m_scheduler.CurrentTick();
		TouchImage(*image);
	}
	desc = lookup.output;
	MaterializeColorClear(lookup.image, desc, desc.metadata_base_layer);
	id = lookup.image;
	return true;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format, ImageLookup& lookup) {
	if (lookup.valid && lookup.exact_format == exact_format && desc.type != BindingType::VideoOut &&
	    lookup.input == desc) {
		ImageId id;
		if (FindRememberedImage(lookup, exact_format, desc, id)) {
			return id;
		}
	}
	// A layout change made by this lookup itself is seen by the next one. Only a description that
	// found the one image overlapping its memory as is gets remembered: with other images there,
	// a lookup also depends on their contents (aliases it re-resolves, overlaps it may delete).
	lookup.stamp        = LayoutNow();
	lookup.input        = desc;
	lookup.generation   = ++m_lookup_generation;
	lookup.exact_format = exact_format;
	bool sole_owner     = false;
	lookup.image        = LookupImage(desc, exact_format, &sole_owner);
	lookup.output       = desc;
	lookup.valid        = sole_owner;
	return lookup.image;
}

void TextureCache::UpdateImage(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		// A displaced image's contents are superseded by the image that displaced it, and memory
		// another image shares may hold that image's bytes instead.
		if (image.displaced) {
			return;
		}
		if (ensure_valid && owner->depth_id) {
			owner = &m_slot_images[owner->depth_id];
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	// Storage readback also queues the first GPU write since the CPU last wrote the image: an
	// image rewritten every frame would otherwise be downloaded at every GL2 writeback. GPU data
	// in the buffer cache over the whole image is not a CPU write. Read before RefreshImage
	// uploads the CPU write.
	const bool first_write =
	    m_readback_storage_images && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
	    !m_buffer_cache.HasOnlyGpuDirtyBytes(image.info.data.address, image.info.data.size);
	// A depth image is bound for storage only through its stencil association (ResolveTexture).
	const bool stencil_storage = desc.type == BindingType::Storage && image.info.IsDepth();
	RefreshImage(id);
	ImageId stencil_id {};
	if (image.info.HasSeparateStencil() && desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		stencil_id = FindStencilPlane(image, image.info.stencil);
		if (stencil_id) {
			RefreshImage(stencil_id);
		}
	}
	if (stencil_storage) {
		// The descriptor names its association, which need not be the depth image's current
		// stencil plane (a layered target last bound with another layer range).
		stencil_id = {};
		ForEachImageInRegion(
		    desc.info.data.address, desc.info.data.size, [&](ImageId candidate, Image& stencil) {
			    if (stencil.depth_id == id && stencil.info.data == desc.info.data) {
				    stencil_id = candidate;
				    return true;
			    }
			    return false;
		    });
		if (!stencil_id) {
			EXIT("TextureCache: depth storage binding without a stencil association: "
			     "addr=0x%016" PRIx64 " size=0x%" PRIx64 " plane=0x%016" PRIx64 "+0x%" PRIx64 "\n",
			     desc.info.data.address, desc.info.data.size, image.info.stencil.address,
			     image.info.stencil.size);
		}
		RefreshImage(stencil_id);
		// Depth/stencil images cannot be storage images: the shader writes a color copy of the
		// plane, which the depth image takes back before its next use.
		auto& association = m_slot_images[stencil_id];
		auto& plane       = image.StencilPlane(association.info, association.stencil_subresources);
		TrackImage(stencil_id);
		CommitGpuWrite(association);
		TrackImageDownload(stencil_id, association);
		return plane.FindView(desc.view_info);
	}
	if (desc.type == BindingType::Texture && image.info.IsDepth() && !stencil_id) {
		// A plane the depth image is not bound with: its values live in its saved copy.
		if (auto* saved = image.SavedStencilPlane(desc.info.data); saved != nullptr) {
			return saved->FindView(desc.view_info);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			CommitGpuWrite(image);
			TrackImageDownload(id, image);
			if (first_write) {
				m_download_images.insert(id);
			}
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	image.usage.render_target = true;
	if ((desc.info.metadata.kind == ImageMetadataKind::Dcc ||
	     desc.info.metadata.kind == ImageMetadataKind::Cmask) &&
	    !(image.target_metadata == desc.info.metadata.range)) {
		m_target_metadata_owners.Forget(image.target_metadata.address, id);
		image.target_metadata = desc.info.metadata.range;
		m_target_metadata_owners.Note(image.target_metadata.address, image.target_metadata.size,
		                              id);
	}
	// Bound as a color target again, the image owns the metadata it names.
	image.lapsed_target_metadata = {};
	RefreshImage(id);
	CommitGpuWrite(image);
	NoteMemoryWriter(image);
	TrackImageDownload(id, image);
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindTargetView(ImageId id, const ImageViewInfo& view) {
	std::scoped_lock lock {m_lock};
	return m_slot_images[id].FindView(view);
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	if (desc.info.HasSeparateStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                             static_cast<uint32_t>(offset / slice_size),
		                             desc.info.resources.layers};
	}
	const bool same_format = desc.info.pixel_format == image.info.pixel_format;
	if (desc.info.HasStencil() && ((same_format && image.info.stencil != desc.info.stencil) ||
	                               !(image.info.metadata == desc.info.metadata))) {
		// A depth image's stencil plane and metadata decide how its stencil association resolves.
		NoteLayoutChange(image.info.data.address, image.info.data.size);
	}
	if (same_format) {
		image.info.stencil = desc.info.stencil;
	}
	image.info.metadata = desc.info.metadata;
	if (desc.info.HasMetadata()) {
		const auto [metadata, inserted] = m_surface_metas.try_emplace(desc.info.metadata.range.address);
		if (inserted) {
			m_resolve_cache.Invalidate();
		}
		if (inserted && image.info.htile_initial_clear) {
			metadata->second.clear_mask.set();
		}
		metadata->second.owner = id;
		const auto size        = desc.info.metadata.range.size;
		if (metadata->second.size == 0 || size < metadata->second.size) {
			metadata->second.size = size;
		}
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	NoteMemoryWriter(image);
	if (image.info.HasSeparateStencil()) {
		if (desc.info.HasSeparateStencil()) {
			const auto  stencil_id  = AssociateStencil(id, desc.info.stencil);
			const auto& association = m_slot_images[stencil_id];
			// Before the guest bytes: a newer guest plane still replaces the restored values.
			if (image.IsValidStencilPlane(association.info, association.stencil_subresources)) {
				image.SelectStencilPlane(association.info, association.stencil_subresources);
			}
			RefreshImage(stencil_id);
		} else {
			const auto plane = FindStencilPlane(image, desc.info.stencil);
			if (plane) RefreshImage(plane);
		}
	}
	return image.FindView(desc.view_info);
}

void TextureCache::MarkGpuWritten(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	image.ClearBufferModified();
	image.RefreshComplete();
	image.MarkGpuModified();
	image.buffer_written        = false;
	image.buffer_written_range  = {};
	image.native_write_sequence = ++m_event_sequence;
}

void TextureCache::NoteMemoryWriter(const Image& image) {
	if (m_skip_overwritten && image.registered && !image.depth_id) {
		m_memory_writers.Note(image.info.data.address, image.info.data.size, m_gc_tick);
	}
}

void TextureCache::NoteStorageWrite(ImageId id) {
	std::scoped_lock lock {m_lock};
	// A stencil plane's color copy: the depth image's own memory is not written.
	if (const auto& image = m_slot_images[id]; !image.info.IsDepth()) {
		NoteMemoryWriter(image);
	}
}

bool TextureCache::Overwritten(GuestRange range) {
	std::scoped_lock lock {m_lock};
	return m_skip_overwritten && m_memory_writers.Overwritten(range.address, range.size, m_gc_tick);
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	std::scoped_lock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&          owner = m_slot_images[id];
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
		} else if (!owner.depth_id && owner.info.data.address == address &&
		           owner.info.data.size == size) {
			candidate = DataAspect(owner.info.pixel_format);
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = owner.depth_id ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear, clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count,
	            subresources.base_layer, subresources.layer_count}, clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	auto& image = m_slot_images[id];
	const auto aspects = ImageAspectMask(image.backing.format);
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty())) {
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasSeparateStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	// Transfer clears use the backing format; aliased clears must encode through their view.
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command.Handle());
		command.Handle().endRendering();
		CommitGpuWrite(image);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command.Handle());
	auto native_range = range;
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        vk::ImageLayout::eTransferDstOptimal,
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(image);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             vk::CommandBuffer     command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.LinearLayout().slice_stride;
	const auto     transfer_bytes   = DepthStencilTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	EXIT_NOT_IMPLEMENTED(guest_slice > full_slice_size);
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled        = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels, destination.Usage() == MemoryUsage::Download);
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}

	std::scoped_lock lock {m_texture_cache.m_lock};
	auto& image = m_texture_cache.m_slot_images[selected];
	// The GPU thread owns image retirement; CPU invalidation can dirty this image after lookup.
	if (!image.SafeToDownload()) {
		return false;
	}
	// A range that starts at a stencil plane selects its depth image.
	if (image.info.HasStencil() && vaddr == image.info.stencil.address) {
		for (const auto id: image.stencil_ids) {
			auto& association = m_texture_cache.m_slot_images[id];
			if (association.info.data != image.info.stencil || association.IsCpuDirty() ||
			    association.IsBufferModified() ||
			    !m_texture_cache.CanDownloadStencil(association) ||
			    !buffer.IsInBounds(association.info.data.address, association.info.data.size)) {
				continue;
			}
			// A stencil plane is memory of its own: its association records the buffer writes.
			KeepBufferWrittenBytes(
			    buffer, association.BufferWrittenRange(), association.info.data, [&] {
				    m_texture_cache.DownloadStencil(association, buffer,
				                                    buffer.Offset(association.info.data.address));
			    });
			return true;
		}
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		// Array and volume slices are strided across the full mip chain.
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	KeepBufferWrittenBytes(
	    buffer, image.BufferWrittenRange(), {image.info.data.address, copy_size},
	    [&] { m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels); });
	return true;
}

template <typename Download>
void BufferCache::KeepBufferWrittenBytes(Buffer& buffer, GuestRange written, GuestRange copied,
                                         Download&& download) {
	// Buffer writes since the image's last native write may have produced newer bytes than the
	// image in `written` (Image::BufferWrittenRange; the Nanite culling queue state of Saros
	// lives in transient memory a GPU-written image also covers). The image's texels land
	// everywhere else, those bytes are put back over them.
	const auto begin = std::max(written.address, copied.address);
	const auto end   = std::min(written.End(), copied.End());
	if (written.size == 0 || begin >= end) {
		download();
		return;
	}
	const auto size  = end - begin;
	auto       saved = GetUtilityBuffer(MemoryUsage::Stream).MapDownload(size, 4);
	m_scheduler.EndRendering();
	auto&             command = m_scheduler.Current();
	vk::MemoryBarrier to_transfer {};
	to_transfer.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	to_transfer.dstAccessMask =
	    vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                 vk::PipelineStageFlagBits::eTransfer, {}, 1, &to_transfer, 0,
	                                 nullptr, 0, nullptr);
	const vk::BufferCopy save {buffer.Offset(begin), saved.offset, size};
	command.Handle().copyBuffer(buffer.Handle(), saved.buffer->Handle(), 1, &save);
	download();
	m_scheduler.EndRendering();
	auto& restore_command = m_scheduler.Current();
	restore_command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                         vk::PipelineStageFlagBits::eTransfer, {}, 1,
	                                         &to_transfer, 0, nullptr, 0, nullptr);
	const vk::BufferCopy restore {saved.offset, buffer.Offset(begin), size};
	restore_command.Handle().copyBuffer(saved.buffer->Handle(), buffer.Handle(), 1, &restore);
	vk::MemoryBarrier to_all {};
	to_all.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	to_all.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	restore_command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                                         vk::PipelineStageFlagBits::eAllCommands, {}, 1,
	                                         &to_all, 0, nullptr, 0, nullptr);
	if (saved.owner) {
		// A range larger than the stream ring got a buffer of its own: it lives until the copies
		// complete.
		m_scheduler.DeferOperation([owner = std::move(saved.owner)] {});
	}
}

bool TextureCache::CanDownloadStencil(const Image& association) const {
	const auto* depth = m_slot_images.try_get(association.depth_id);
	// A plane the image was rebound away from without a saved copy has no values to read.
	return depth != nullptr && depth->backing.image != nullptr && depth->HasStencilAspect() &&
	       depth->HoldsStencilPlane(association.info.data) && depth->backing.samples == 1 &&
	       association.info.resources.layers != 0 &&
	       association.info.data.size % association.info.resources.layers == 0 &&
	       association.info.LinearSize() != 0;
}

void TextureCache::DownloadStencil(Image& association, Buffer& destination,
                                   uint64_t destination_offset) {
	auto& depth = m_slot_images[association.depth_id];
	auto& plane = depth.StencilPlane(association.info, association.stencil_subresources);
	DownloadImage(plane, destination, destination_offset, association.info.data.size,
	              association.info.resources.levels);
}

bool TextureCache::IsTextureMemory(const ImageInfo& info) noexcept {
	return !info.HasMetadata() && !info.IsDepth() &&
	       (info.tile_mode == Prospero::TileMode::kStandard256B ||
	        info.tile_mode == Prospero::TileMode::kStandard4KB ||
	        info.tile_mode == Prospero::TileMode::kStandard64KB);
}

bool TextureCache::DownloadImageMemory(ImageId id, bool held, MemoryReclaim::Rule rule) {
	auto& image = m_slot_images[id];
	if (image.displaced || !image.SafeToDownload() ||
	    (image.depth_id ? !CanDownloadStencil(image) : !CanDownload(image))) {
		return false;
	}
	if (!image.depth_id) {
		// A depth image's stencil plane is guest memory of its own.
		for (const auto association: image.stencil_ids) {
			(void)DownloadImageMemory(association, held, rule);
		}
	}
	const auto range = image.info.data;
	if (rule != MemoryReclaim::Rule::Any && image.info.IsTiled()) {
		// Tiling the image back takes scratch memory of its own.
		const auto texels = static_cast<uint64_t>(image.info.pitch) * image.info.extent.height *
		                    image.info.resources.layers;
		const auto depth_bytes =
		    image.info.IsDepth() ? texels * DepthStencilTransferBytes(image.info.pixel_format) : 0;
		if (!m_tiler.ReserveScratch(
		        std::max({range.size, image.info.LinearSize(), depth_bytes}))) {
			return false;
		}
	}
	// Texture streaming writes the levels of a compressed texture through a raw view of its blocks.
	// Until a shader samples the texture the raw image alone holds them; then they go through the
	// buffer cache into the compressed image (BcAlias::Resolve). A write-back stores them in guest
	// memory and leaves a buffer over that memory as it was, with what an earlier texture had
	// there: the compressed image, read from that buffer, showed the earlier texture (Saros' round
	// energy orbs turned into squares and rocks showed other surfaces once memory was short enough
	// for the collector to write images back). So the blocks go where the texture will be read
	// from. Without a buffer over it the memory is read from the guest, and the write-back does.
	if (held && !image.depth_id && image.HoldsCurrentContents() && IsTextureMemory(image.info) &&
	    m_buffer_cache.IsRegionRegistered(range.address, range.size) &&
	    !MemorySharedWithOtherContents(id)) {
		// Memory reclaim runs inside an allocation: no buffer may be created there.
		if (rule != MemoryReclaim::Rule::Any &&
		    !m_buffer_cache.IsRegionInOneBuffer(range.address, range.size)) {
			return false;
		}
		return BcAlias::Publish(*this, image);
	}
	auto download =
	    m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	        .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4), rule);
	if (download.mapped == nullptr) {
		return false;
	}
	if (!LibKernel::Memory::TryReadBacking(range.address, download.mapped, range.size)) {
		return false;
	}
	download.buffer->Flush(download.offset, range.size);

	if (image.depth_id) {
		DownloadStencil(image, *download.buffer, download.offset);
	} else {
		DownloadImage(image, *download.buffer, download.offset, range.size,
		              image.info.resources.levels);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	// With storage readback, guest accesses to its pages wait until the stored data lands, and so
	// do accesses to the memory of an image that is freed right after this: no cache watches it
	// then, and a guest store into it before the copy lands would be overwritten with older bytes.
	const bool trapped = m_readback_storage_images || held;
	if (trapped) {
		{
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.push_back({range, m_scheduler.CurrentTick()});
			m_write_backs_pending.store(m_write_backs.size(), std::memory_order_release);
		}
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	// The bytes buffer writes produced since the image's last native write are newer than the
	// image there (Image::buffer_written): only the rest of the image lands in guest memory.
	const auto kept = image.BufferWrittenRange();
	{
		const auto kept_begin =
		    kept.size == 0 ? range.End() : std::clamp(kept.address, range.address, range.End());
		const auto kept_end =
		    kept.size == 0 ? range.End() : std::clamp(kept.End(), kept_begin, range.End());
		if (kept_begin > range.address) {
			NoteWrittenBack({range.address, kept_begin - range.address}, m_scheduler.CurrentTick(),
			                WrittenBackLayout::Of(image.info), WrittenBackMetadata::Of(image));
		}
		if (kept_end < range.End()) {
			NoteWrittenBack({kept_end, range.End() - kept_end}, m_scheduler.CurrentTick(),
			                WrittenBackLayout::Of(image.info), WrittenBackMetadata::Of(image));
		}
	}
	m_scheduler.DeferPriorityOperation(
	    [this, download = std::move(download), range, kept, trapped] {
		    download.buffer->Invalidate(download.offset, range.size);
		    const Common::GuestStoreScope store_path(Common::GuestStorePath::ImageWriteBack,
		                                             range.address);
		    const auto kept_begin = std::clamp(kept.address, range.address, range.End());
		    const auto kept_end   = std::clamp(kept.End(), kept_begin, range.End());
		    if (kept.size == 0) {
			    LibKernel::Memory::WriteBacking(range.address, download.mapped, range.size);
		    } else {
			    if (kept_begin > range.address) {
				    LibKernel::Memory::WriteBacking(range.address, download.mapped,
				                                    kept_begin - range.address);
			    }
			    if (kept_end < range.End()) {
				    LibKernel::Memory::WriteBacking(kept_end,
				                                    download.mapped + (kept_end - range.address),
				                                    range.End() - kept_end);
			    }
		    }
		    if (trapped) {
			    m_page_manager.UpdatePageWatchers<false, true>(range.address, range.size);
			    // Priority operations run in queue order, so this write-back is the oldest.
			    std::scoped_lock write_back_lock {m_write_back_mutex};
			    m_write_backs.erase(m_write_backs.begin());
			    m_write_backs_pending.store(m_write_backs.size(), std::memory_order_release);
		    }
	    },
	    GuestWrites {range.address, range.size});
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (m_write_backs_pending.load(std::memory_order_acquire) == 0) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back.range.address < end && begin < write_back.range.End()) {
			tick = std::max(tick, write_back.tick);
		}
	}
	return tick;
}

bool TextureCache::BufferWriteRefreshes(const Image& image, uint64_t address, uint64_t size) {
	// A block-compressed image is only ever filled through a buffer alias, piece by piece
	// (Ghost of Yotei compresses reflection cubes into a 102-layer BC6H array in 64K, 16K and
	// 4K pieces, none at the array's start), so a write anywhere inside it counts.
	const bool inside = image.info.IsBlock() && address >= image.info.data.address &&
	                    address + size <= image.info.data.End();
	return image.info.data.address == address || inside;
}

bool TextureCache::MemorySharedWithOtherContents(ImageId id, ImageId except) {
	const auto& image  = m_slot_images[id];
	bool        shared = false;
	// The walk only reads images, as ForEachImageInRegion requires.
	ForEachImageInRegion(image.info.data.address, image.info.data.size,
	                     [&](ImageId other_id, const Image& other) {
		                     shared = other_id != id && other_id != except &&
		                              (other.IsGpuModified() ||
		                               other.native_write_sequence > image.native_write_sequence);
		                     return shared;
	                     });
	return shared;
}

void TextureCache::PrepareGpuBufferWrite(uint64_t address, uint64_t size,
                                         BufferWriteExtent extent) {
	if (!GuestRange {address, size}.Valid()) {
		return;
	}
	std::scoped_lock lock {m_lock};
	ForgetWrittenBack(address, size, extent == BufferWriteExtent::Conservative);
	m_expanded_htiles.Forget(address, size);
	// The extent of a written V# covers whole heaps of images and proves no write to any of them.
	if (extent == BufferWriteExtent::Exact) {
		m_memory_writers.Forget(address, size);
	}
	// Collected first: publishing reads other images of the region.
	Common::SmallVector<ImageId, 8> ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { ids.push_back(id); });
	for (const auto id: ids) {
		auto&      image = m_slot_images[id];
		const bool covered =
		    address <= image.info.data.address && address + size >= image.info.data.End();
		// A conservative range (the extent of a written storage V#) that covers an image says
		// nothing about which of its bytes the shader writes: written V#s of Saros cover
		// GPU-written images 7,000-10,000 times a second, and they do not refresh the image.
		if (!image.IsGpuModified() || (covered && extent == BufferWriteExtent::Conservative)) {
			continue;
		}
		// The image holds its rendered contents only while no buffer write overlaps them; one
		// that does (conservative write ranges included) leaves the image behind its memory
		// there: Image::buffer_written_range bounds the bytes such writes may have produced.
		const bool current   = !image.buffer_written;
		image.buffer_written = true;
		image.NoteBufferWrite(address, size);
		if (covered) {
			continue;
		}
		// A displaced image's contents are superseded by the image that displaced it, and memory
		// another image shares may hold that image's bytes instead.
		if (!current || image.depth_id || image.displaced || !image.SafeToDownload() ||
		    !BufferWriteRefreshes(image, address, size) || MemorySharedWithOtherContents(id)) {
			continue;
		}
		// The write refreshes the whole image from guest memory, which does not hold what the
		// GPU rendered into it: copy those contents into the buffer before the write lands.
		(void)BcAlias::Publish(*this, image);
	}
}

void TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	m_expanded_htiles.Forget(address, size);
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		if (!BufferWriteRefreshes(image, address, size)) {
			return;
		}
		image.ClearGpuModified();
		image.MarkBufferModified();
	});
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || address < info.data.address ||
	    source_modified) {
		return false;
	}
	// Each layer holds its levels from the smallest up, and the tail levels share one block.
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.pitch        = std::max(info.pitch >> first, 1u);
	part.first_tail_level -= std::min(first, info.first_tail_level);
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
	}
	const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(source, size, false);
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	// The caller writes the memory too, as any recorded buffer write (PrepareGpuBufferWrite).
	ForgetWrittenBack(address, size, false);
	m_expanded_htiles.Forget(address, size);
	return true;
}

void TextureCache::LapseTargetMetadata(ImageId id, Image& image) {
	if (image.target_metadata.size == 0) {
		return;
	}
	m_target_metadata_owners.Forget(image.target_metadata.address, id);
	image.lapsed_target_metadata = std::exchange(image.target_metadata, {});
	MetadataOwnership::LapsedCount().fetch_add(1, std::memory_order_relaxed);
}

void TextureCache::InvalidateMemory(uint64_t address, uint64_t size, bool guest_store) {
	std::scoped_lock lock {m_lock};
	const auto       page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto       page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	// A store that faulted on a page writes the rest of it without another fault.
	m_expanded_htiles.Forget(page_begin, page_end - page_begin);
	m_memory_writers.Forget(page_begin, page_end - page_begin);
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(page_begin, page_end - page_begin,
	                     [&](ImageId id, Image&) { image_ids.push_back(id); });
	if (guest_store) {
		// The guest CPU writes the memory of color targets or of their metadata (the page, as
		// above): the memory may be the guest's for other data now, so the targets stop owning
		// their metadata.
		for (const auto id: image_ids) {
			LapseTargetMetadata(id, m_slot_images[id]);
		}
		for (const auto id:
		     m_target_metadata_owners.Overlapping(page_begin, page_end - page_begin)) {
			LapseTargetMetadata(id, m_slot_images[id]);
		}
	}
	for (const auto id: image_ids) {
		auto& owner = m_slot_images[id];
		if (owner.Overlaps(address, size)) {
			owner.MarkCpuDirty();
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner.info.data.address;
		const auto image_end   = owner.info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else {
			MarkAsMaybeDirty(id, owner);
		}
	}
}

void TextureCache::DescribeForFaultReport(uint64_t begin, uint64_t end,
                                          Common::FaultReportLines* lines) {
	if (!m_lock.try_lock()) {
		(void)lines->Line("    images: busy (another thread holds the texture cache)");
		return;
	}
	bool more = true;
	ForEachImageInRegion(begin, end - begin, [&](ImageId id, Image& image) {
		more = lines->Format(
		    "    image #{} 0x{:016x} size 0x{:x} {}x{}x{} layers {}{}{}{}{}", id.index,
		    image.info.data.address, image.info.data.size, image.info.extent.width,
		    image.info.extent.height, image.info.extent.depth, image.info.resources.layers,
		    image.IsGpuModified() ? ", GPU-written" : "",
		    image.IsBufferModified() ? ", buffer-modified" : "",
		    image.IsCpuDirty() ? ", CPU-dirty" : "", image.displaced ? ", displaced" : "");
		return !more;
	});
	m_lock.unlock();
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	return found != m_surface_metas.end();
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	return found->second.clear_mask.test(slice);
}

bool TextureCache::ClearMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	found->second.clear_mask.set();
	m_expanded_htiles.Forget(address, 1);
	return true;
}

bool TextureCache::ClearMetaByWrite(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || size < found->second.size) {
		return false;
	}
	found->second.clear_mask.set();
	// A consumed clear leaves the memory untouched: the next native depth pass writes it again.
	m_expanded_htiles.Forget(address, size);
	return found->second.size == 0 || size == found->second.size;
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	found->second.clear_mask.set(slice, is_clear);
	if (is_clear) {
		m_expanded_htiles.Forget(address, 1);
	}
	return true;
}

bool TextureCache::IsHtileExpanded(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	return m_expanded_htiles.Covers(address, size);
}

void TextureCache::ExpandHtile(const ImageDesc& desc) {
	const auto& metadata = desc.info.metadata;
	const auto  range    = metadata.range;
	if (metadata.kind != ImageMetadataKind::Htile || !range.Valid() ||
	    ((range.address | range.size) & 3u) != 0) {
		return;
	}
	{
		std::scoped_lock lock {m_lock};
		if (m_expanded_htiles.Covers(range.address, range.size)) {
			return;
		}
	}
	// Partially resident HTile stays as it is: its holes read zero and drop writes.
	if (!LibKernel::Memory::IsBacked(range.address, range.size)) {
		return;
	}
	// The fill forgets every expanded range it overlaps (InvalidateMemory, or the GPU write
	// hooks while GPU writes are pending there), this one too.
	m_buffer_cache.FillMetadataMemory(range.address, range.size,
	                                  ExpandedHtileWord(metadata.stencil_compressed));
	HtileExpansion::Add(range.size);
	std::scoped_lock lock {m_lock};
	m_expanded_htiles.Note(range.address, range.size);
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

void TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	ForgetWrittenBack(address, size, false);
	m_expanded_htiles.Forget(address, size);
	m_memory_writers.Forget(address, size);
	m_surface_metas.erase(m_surface_metas.lower_bound(address),
	                      m_surface_metas.lower_bound(address + size));
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		FreeImage(id);
	}
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	const uint64_t   tick = m_gc_tick++;
	if (m_graphics.CanReportMemoryUsage()) {
		UpdateGcMarks();
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	const auto heaps = m_graphics.SampleMemoryHeaps();
	UpdateLayoutHolds(heaps.device.budget != 0 ? MemoryBudget::UsageLimit(heaps.device.budget) : 0);
	ReleaseDisplaced(m_total_used_memory >= m_pressure_gc_memory);
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	size_t evicted = 0;
	const auto collect = [&](bool allow_aggressive) {
		bool     pressured  = m_total_used_memory >= m_pressure_gc_memory;
		bool     aggressive = allow_aggressive && m_total_used_memory >= m_critical_gc_memory;
		uint64_t age        = 16;
		size_t   deletions  = 10;
		if (aggressive) {
			age       = 160;
			deletions = 40;
		} else if (pressured) {
			age       = 80;
			deletions = 20;
		}
		age = std::min(age, tick);
		std::vector<ImageId> candidates;
		// Deleting depth recursively deletes its stencil association, so finish LRU traversal
		// first.
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
		const auto evict = [&](ImageId id) {
			--deletions;
			FreeImage(id);
			evicted++;
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (m_total_used_memory < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (m_total_used_memory < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		};
		// Images whose contents only the GPU holds must be written back to guest memory first,
		// a synchronous GPU copy each. They go only after the images guest memory still holds,
		// and only while those did not relieve the pressure.
		std::vector<ImageId> written_back;
		for (const auto id: candidates) {
			if (deletions == 0) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			// Kept while it holds GPU-written contents (written back under pressure) or held them.
			const bool kept = owner->SafeToDownload() && !(pressured && !owner->info.HasStencil());
			if (!kept && KeepsUnusedGpuContents(id, *owner)) {
				continue;
			}
			// An edge write means the guest reused the memory: free the image without download.
			MarkDirtyIfEdgesModified(*owner);
			if (owner->SafeToDownload()) {
				if (pressured && !owner->info.HasStencil()) {
					written_back.push_back(id);
				}
				continue;
			}
			evict(id);
		}
		for (const auto id: written_back) {
			if (deletions == 0 || !pressured) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || !owner->SafeToDownload() ||
			    !DownloadImageMemory(id, true)) {
				continue;
			}
			evict(id);
		}
	};
	collect(false);
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(true);
	}
	if (heaps.device.budget != 0 && m_over_limit_collection) {
		evicted += CollectOverLimit(tick, MemoryBudget::UsageLimit(heaps.device.budget));
	}
	m_gc_evicted += evicted;
	if (m_total_used_memory >= m_pressure_gc_memory) {
		const auto now = std::chrono::steady_clock::now();
		if (now - m_gc_last_report >= std::chrono::seconds(30)) {
			m_gc_last_report       = now;
			constexpr uint64_t MiB = 1024ull * 1024;
			LOGF("TextureCache: device memory %" PRIu64 " MiB (pressure %" PRIu64
			     " MiB, critical %" PRIu64 " MiB), %" PRIu64 " images of %" PRIu64 " MiB, %" PRIu64
			     " evicted since the last report\n",
			     m_total_used_memory / MiB, m_pressure_gc_memory / MiB, m_critical_gc_memory / MiB,
			     m_image_count, m_image_bytes / MiB, m_gc_evicted);
			m_gc_evicted = 0;
		}
	}
}

size_t TextureCache::CollectOverLimit(uint64_t tick, uint64_t limit) {
	// Images deleted earlier release their memory only when their deferred destruction runs, about
	// a frame later, and the sampled usage still holds them until then: without them in the
	// deficit, each collection would evict the same bytes again. The images this collection frees
	// leave m_total_used_memory at once.
	const auto pending =
	    std::min(m_release_pending.load(std::memory_order_relaxed), m_total_used_memory);
	limit = limit > UINT64_MAX - pending ? UINT64_MAX : limit + pending;
	if (m_total_used_memory <= limit) {
		return 0;
	}
	// Backings kept for reuse go first, but only as many bytes as the deficit: the pool absorbs
	// the transient targets deleted and created again each frame. Idle tiling scratch next.
	m_total_used_memory -=
	    std::min(m_total_used_memory, m_graphics.TrimRecycledImages(m_total_used_memory - limit));
	m_tiler.ReleaseScratch();
	std::vector<ImageId> candidates;
	m_lru_cache.ForEachItemBelow(tick - std::min(NumFramesBeforeOverLimitRemoval, tick),
	                             [&](ImageId id) { candidates.push_back(id); });
	size_t               evicted = 0;
	std::vector<ImageId> written_back;
	for (const auto id: candidates) {
		if (m_total_used_memory <= limit) {
			break;
		}
		auto* owner = m_slot_images.try_get(id);
		if (owner == nullptr || !owner->registered || owner->depth_id) {
			continue;
		}
		if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
			TouchImage(*owner);
			continue;
		}
		// A displaced image is never written back: an overlapping image superseded its contents.
		// Once unused for NumFramesBeforeRemoval frames, ResolveOverlap deletes it without
		// write-back the next time an overlapping image is looked up; over the limit it goes now
		// (otherwise no collector frees it, and the old end of the LRU fills up with them).
		const bool superseded = owner->displaced && FramesUnused(*owner) > NumFramesBeforeRemoval;
		if (owner->SafeToDownload() && !superseded) {
			if (!owner->info.HasStencil()) {
				written_back.push_back(id);
			}
			continue;
		}
		FreeImage(id);
		evicted++;
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
	}
	uint64_t written = 0;
	for (const auto id: written_back) {
		if (m_total_used_memory <= limit || written >= m_over_limit_write_back_bytes) {
			break;
		}
		auto* owner = m_slot_images.try_get(id);
		if (owner == nullptr || !owner->registered || !owner->SafeToDownload()) {
			continue;
		}
		// Only a completed write-back costs the quota: an image DownloadImageMemory refuses
		// (displaced, multisampled, compressed metadata, ...) stays at the old end of the LRU and
		// would otherwise use it up before any image that can be written back is reached.
		const auto size = owner->AccountedSize();
		if (!DownloadImageMemory(id, true)) {
			continue;
		}
		written += size;
		FreeImage(id);
		evicted++;
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
	}
	return evicted;
}

bool TextureCache::BeginReclaim(MemoryReclaim::Request request) noexcept {
	m_reclaim_rounds = 0;
	return MemoryReclaim::Covers(m_graphics.memory_reclaim, request) && m_gc_tick != 0 &&
	       m_scheduler.Active() && !CommandScheduler::InDeferredOperation() &&
	       m_reclaim_gate.Open(m_gc_tick);
}

bool TextureCache::KeptFromReclaim(ImageId id, const Image& image, const GuestRange& requested) {
	if (!image.registered || image.depth_id || image.backing.image == nullptr ||
	    image.usage.video_out || image.binding.is_bound || image.binding.is_target ||
	    LastUsedFrame(image) == m_gc_tick || image.Overlaps(requested.address, requested.size) ||
	    image.heap_refs.load(std::memory_order_relaxed) != 0u) {
		return true;
	}
	// A bindless slot held it at the last flip: shaders of this frame may sample it untouched.
	if (image.bindless_tick != UINT64_MAX && image.bindless_tick + 1 >= m_gc_tick) {
		return true;
	}
	// The stencil plane has GPU-written values of its own; depth with stencil is not written back.
	if (std::ranges::any_of(image.stencil_ids, [this](ImageId stencil) {
		    return m_slot_images[stencil].IsGpuModified();
	    })) {
		return true;
	}
	// A guest HTile clear that was consumed as a clear of this image and that no depth pass has
	// applied yet: it exists only in the image's metadata record.
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		const auto metadata = m_surface_metas.find(image.info.metadata.range.address);
		if (metadata != m_surface_metas.end() && metadata->second.owner == id &&
		    metadata->second.clear_mask.any()) {
			return true;
		}
	}
	return false;
}

bool TextureCache::ReleaseIdleImages(GuestRange requested, MemoryReclaim::Request request) {
	KYTY_PROFILER_FUNCTION();
	const auto start = std::chrono::steady_clock::now();
	auto&      count = MemoryReclaim::Count();
	if (m_reclaim_rounds++ >= ReclaimRoundLimit) {
		m_reclaim_gate.Close(m_gc_tick);
		return false;
	}
	std::unique_lock lock {m_lock, std::defer_lock};
	if (!m_lock.HeldByCurrentThread()) {
		lock.lock();
	}
	const auto           heaps = m_graphics.SampleMemoryHeaps();
	std::vector<ImageId> candidates;
	m_lru_cache.ForEachItemBelow(m_gc_tick - 1, [&](ImageId id) { candidates.push_back(id); });
	std::vector<std::pair<ImageId, uint64_t>> released;
	ReclaimEvent event {.requested  = requested,
	                    .request    = request,
	                    .candidates = candidates.size(),
	                    .usage      = heaps.device.usage,
	                    .budget     = heaps.device.budget};
	for (const auto id: candidates) {
		if (event.bytes >= requested.size) {
			break;
		}
		auto* image = m_slot_images.try_get(id);
		if (image == nullptr || KeptFromReclaim(id, *image, requested)) {
			continue;
		}
		if (image->IsGpuModified() && image->IsMaybeCpuDirty()) {
			ResolveMaybeCpuDirty(id);
		}
		// An edge write means the guest reused the memory: the image is not written back over it.
		MarkDirtyIfEdgesModified(*image);
		const auto size = image->AccountedSize();
		// An overlapping image superseded a displaced one: never written back, and free to go
		// once ResolveOverlap would delete it (as in CollectOverLimit).
		const bool superseded = image->displaced && FramesUnused(*image) > NumFramesBeforeRemoval;
		if (image->SafeToDownload() && !superseded) {
			if (image->info.HasStencil() ||
			    !DownloadImageMemory(id, true, MemoryReclaim::Rule::AnyOrNull)) {
				continue;
			}
			event.written += size;
		}
		event.bytes += size;
		event.images++;
		released.emplace_back(id, image->serial);
		FreeImage(id);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
	}
	if (lock.owns_lock()) {
		lock.unlock();
	}
	if (released.empty()) {
		m_reclaim_gate.Close(m_gc_tick);
		count.empty.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	// The GPU finishes what uses the images, and the write-backs land, before their memory goes.
	const auto tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	for (const auto& [id, serial]: released) {
		auto* image = m_slot_images.try_get(id);
		if (image == nullptr || image->serial != serial) {
			continue;
		}
		image->ReleaseBacking();
		m_release_pending.fetch_sub(std::exchange(image->release_pending, 0),
		                            std::memory_order_relaxed);
	}
	// The backings went to the pool kept for reuse, and the driver's frees are queued behind the
	// recorded commands: both must be done before the allocation is tried again.
	m_graphics.DestroyRecycledImages();
	VulkanRecording::Drain();
	event.wait_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
	                                          std::chrono::steady_clock::now() - start)
	                                          .count());
	event.pending = true;
	m_reclaim_event = event;
	count.rounds.fetch_add(1, std::memory_order_relaxed);
	count.buffer_rounds.fetch_add(request == MemoryReclaim::Request::Buffer ? 1 : 0,
	                              std::memory_order_relaxed);
	count.images.fetch_add(event.images, std::memory_order_relaxed);
	count.bytes.fetch_add(event.bytes, std::memory_order_relaxed);
	count.written_back.fetch_add(event.written, std::memory_order_relaxed);
	count.wait_us.fetch_add(event.wait_us, std::memory_order_relaxed);
	return true;
}

void TextureCache::ReportReclaim(bool placed) {
	if (!std::exchange(m_reclaim_event.pending, false)) {
		return;
	}
	const auto& event = m_reclaim_event;
	const auto  round = MemoryReclaim::Count().rounds.load(std::memory_order_relaxed);
	if (round > MemoryReclaim::FirstLines) {
		return;
	}
	using MemoryBudget::MiB;
	LOGF("Memory reclaim %" PRIu64 ": no device memory for %s of 0x%" PRIx64 " bytes at 0x%016" PRIx64
	     " (usage %" PRIu64 " of %" PRIu64 " MiB); released %" PRIu64 " of %" PRIu64
	     " idle images, %" PRIu64 " KiB (%" PRIu64 " KiB written back), in %" PRIu64
	     " us, frame %" PRIu64 "; retry %s%s\n",
	     round, event.request == MemoryReclaim::Request::Buffer ? "a buffer" : "an image",
	     event.requested.size, event.requested.address, event.usage / MiB, event.budget / MiB,
	     event.images, event.candidates, event.bytes >> 10u, event.written >> 10u, event.wait_us,
	     m_gc_tick, placed ? "placed in device memory" : "found no room",
	     round == MemoryReclaim::FirstLines ? " (later rounds are only counted)" : "");
}

void TextureCache::ProcessDownloadImages() {
	if (!m_readback_linear_images && !m_readback_tiled_images) {
		return;
	}
	(void)DownloadQueuedImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images && DownloadQueuedImages();
}

bool TextureCache::DownloadQueuedImages() {
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		if (m_slot_images[id].IsGpuModified()) {
			downloaded |= DownloadImageMemory(id);
		}
	}
	m_download_images.clear();
	return downloaded;
}

} // namespace Libs::Graphics
