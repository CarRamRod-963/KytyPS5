#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_

#include "common/alignment.h"
#include "common/assert.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/extentReport.h"
#include "graphics/host_gpu/renderer/cache/unusedLayoutHold.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <algorithm>
#include <atomic>
#include <compare>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class TileManager;
struct ImageTestAccess;

using ImageId = Common::SlotId;

struct CachedImageView {
	ImageViewInfo info;
	vk::ImageView view = nullptr;
};

struct ImageUsage {
	bool render_target = false;
	bool video_out     = false;
};

struct ImageBinding {
	vk::ImageLayout  attachment_layout = vk::ImageLayout::eUndefined;
	vk::AccessFlags2 attachment_access;
	bool             is_bound      = false;
	bool             is_target     = false;
	bool             needs_rebind  = false;
	bool             force_general = false;
	bool             shader_write  = false;
};

class Image final {
public:
	// `memory_class` is the residency class of the backing; depth images are always targets.
	// Without memory for it the emulator stops, or with another `rule` backing.image is null.
	Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& info,
	      MemoryPriority::Class memory_class = MemoryPriority::Class::Cache,
	      MemoryReclaim::Rule   rule         = MemoryReclaim::Rule::Any);
	~Image();
	KYTY_CLASS_NO_COPY(Image);

	// Destroys the views, the copies and the backing. The GPU must have finished using them.
	void ReleaseBacking();

	[[nodiscard]] vk::ImageView FindView(const ImageViewInfo& view_info);
	using Barriers = std::vector<vk::ImageMemoryBarrier2>;
	[[nodiscard]] Barriers GetBarriers(vk::ImageLayout                      destination_layout,
	                                   vk::AccessFlags2                     destination_access,
	                                   vk::PipelineStageFlags2              destination_stage,
	                                   std::optional<ImageSubresourceRange> range);
	void Transit(vk::ImageLayout destination_layout, vk::AccessFlags2 destination_access,
	             std::optional<ImageSubresourceRange> range, vk::CommandBuffer command_buffer);
	// The barriers a shader access of a guest dispatch needs: those of GetBarriers for a
	// compute-shader access, less the ones between two such accesses that keep the layout. The
	// guest orders its dispatches itself with flushes, and BarrierTracker turns those into
	// memory barriers that cover images as well; without a flush the guest's GPU does not order
	// two dispatches either. Saros binds a storage image to most of its ~1,000 dispatches a frame,
	// and each bind used to stop the GPU behind the previous dispatch.
	[[nodiscard]] Barriers GetGuestDispatchBarriers(vk::ImageLayout  destination_layout,
	                                                vk::AccessFlags2 destination_access,
	                                                std::optional<ImageSubresourceRange> range);
	// Transit for a shader access of a guest dispatch (GetGuestDispatchBarriers).
	void TransitForGuestDispatch(vk::ImageLayout                      destination_layout,
	                             vk::AccessFlags2                     destination_access,
	                             std::optional<ImageSubresourceRange> range,
	                             vk::CommandBuffer                    command_buffer);
	void Upload(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	            uint64_t size);
	void Download(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	              uint64_t size);
	void CopyImage(Image& source);
	void Resolve(Image& source, const ImageSubresourceRange& source_range,
	             const ImageSubresourceRange& destination_range);
	void CopyImageWithBuffer(Image& source, Buffer& buffer, TileManager& tiler);
	void CopyMip(Image& source, uint32_t mip, uint32_t layer);

	// An uncompressed view of several layers of one level of a block-compressed 2D image (a
	// shader copying BC mips through integer texels) is a view of a copy of those layers:
	// NVIDIA drivers (621.14) address only the first layer of such a view correctly, so reads
	// return other bytes and writes land in other layers' mips. The copy is refreshed from this
	// image when it is out of date, and goes back into this image before any other access once
	// a shader wrote it (WriteBlockLayerCopy).
	[[nodiscard]] static bool NeedsBlockLayerCopy(const VulkanImage&   image,
	                                              const ImageViewInfo& view) noexcept;
	// The same copy (of one level, as a 2D array or a whole 3D level) serves a storage view of
	// one block per texel of a BC image the device refused storage use for (AMD: BC5, BC6H), or
	// every such view with --force-bc-storage-shadow (DeviceDiagnostics::UsesBcStorageShadow).
	[[nodiscard]] bool UsesBcStorageShadow(const ImageViewInfo& view) const noexcept;
	// The copy that owns `view`, if any.
	[[nodiscard]] Image* BlockLayerCopyOf(vk::ImageView view) noexcept;
	// A shader writes the copy that owns `view` next: its layers are newer than this image's.
	void WriteBlockLayerCopy(vk::ImageView view);

	// Depth/stencil images cannot be storage images, so a shader that writes a stencil plane
	// writes an R8_UINT color copy of it instead. `plane` is the plane's guest layout (its
	// stencil association) and `range` its subresources in this image. Returns the copy holding
	// the plane's current values: for the plane in the stencil aspect, the aspect is copied
	// into it unless it already holds newer values; a plane saved by SelectStencilPlane is
	// returned as saved.
	[[nodiscard]] Image& StencilPlane(const ImageInfo& plane, const ImageSubresourceRange& range);
	// The guest binds one depth image with different stencil planes over time, but the image has
	// one stencil aspect. Binding `plane` where another plane in other memory held the same layers
	// saves that plane's values into its copy and restores `plane`'s saved values, so each plane
	// keeps its own contents. Planes in overlapping memory or on other layers share the aspect.
	void SelectStencilPlane(const ImageInfo& plane, const ImageSubresourceRange& range);
	// Whether `plane` and `range` describe a stencil plane of this image that a color copy can
	// hold (single-sampled, the image's extent, whole mip chains).
	[[nodiscard]] bool IsValidStencilPlane(const ImageInfo&             plane,
	                                       const ImageSubresourceRange& range) const noexcept;
	// The copy of `plane` now receives shader writes. For the plane in the stencil aspect it
	// holds the newer values: the next access to this image through any other path copies them
	// back into the stencil aspect first.
	void WriteStencilPlane(const GuestRange& plane, std::optional<ImageSubresourceRange> range,
	                       vk::CommandBuffer command_buffer);
	// Whether the image holds the values of `plane`, in its stencil aspect or in a saved copy.
	[[nodiscard]] bool HoldsStencilPlane(const GuestRange& plane) const noexcept;
	// The copy holding a plane that is not in the stencil aspect, if one was saved.
	[[nodiscard]] Image* SavedStencilPlane(const GuestRange& plane) noexcept;
	// The stencil plane copy that owns `view`, if any.
	[[nodiscard]] Image* StencilPlaneCopyOf(vk::ImageView view) noexcept;
	[[nodiscard]] bool StencilPlaneIsNewer() const noexcept { return m_stencil_plane_newer; }
	[[nodiscard]] bool HasStencilAspect() const noexcept {
		return static_cast<bool>(ImageAspectMask(backing.format) &
		                         vk::ImageAspectFlagBits::eStencil);
	}

	void MarkCpuDirty() {
		m_cpu_dirty       = true;
		m_maybe_cpu_dirty = false;
		HeapChanged();
	}

	[[nodiscard]] bool IsCpuDirty() const { return m_cpu_dirty || m_maybe_cpu_dirty; }
	[[nodiscard]] bool IsDefinitelyCpuDirty() const { return m_cpu_dirty; }
	[[nodiscard]] bool IsMaybeCpuDirty() const { return m_maybe_cpu_dirty; }
	void               MarkMaybeCpuDirty() {
		if (!IsCpuDirty()) {
			m_maybe_cpu_hash  = HashGuestEdges();
			m_maybe_cpu_dirty = true;
			HeapChanged();
		}
	}
	void ResolveMaybeCpuHash(uint64_t hash) {
		m_maybe_cpu_dirty = false;
		m_cpu_dirty       = hash != m_maybe_cpu_hash;
	}
	void ClearMaybeCpuDirty() { m_maybe_cpu_dirty = false; }

	void RefreshComplete() {
		m_cpu_dirty       = false;
		m_maybe_cpu_dirty = false;
	}

	[[nodiscard]] bool IsGpuModified() const noexcept { return m_gpu_modified; }
	void               MarkGpuModified() noexcept { m_gpu_modified = true; }
	void               ClearGpuModified() noexcept { m_gpu_modified = false; }

	[[nodiscard]] bool IsBufferModified() const noexcept { return m_buffer_modified; }
	void               MarkBufferModified() noexcept {
		m_buffer_modified = true;
		HeapChanged();
	}
	void               ClearBufferModified() noexcept { m_buffer_modified = false; }

	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size) const noexcept {
		return info.data.address < address + size && address < info.data.End();
	}
	[[nodiscard]] bool SafeToDownload() const noexcept {
		return IsGpuModified() && !IsBufferModified() && !IsCpuDirty();
	}
	// The image holds what its memory holds: GPU-written contents that no buffer write overlapped
	// since (buffer_written). Only then may all of the image be copied over its memory.
	[[nodiscard]] bool HoldsCurrentContents() const noexcept {
		return SafeToDownload() && !buffer_written;
	}
	// The part of the image's memory buffer writes may have produced since its last native write
	// (empty when none did): one range around all of them, clipped to the image.
	[[nodiscard]] GuestRange BufferWrittenRange() const noexcept {
		return buffer_written ? buffer_written_range : GuestRange {};
	}
	void NoteBufferWrite(uint64_t address, uint64_t size) noexcept {
		const auto begin = std::max(address, info.data.address);
		const auto end   = std::min(address + size, info.data.End());
		if (begin >= end) {
			return;
		}
		if (buffer_written_range.size != 0) {
			const auto old_end   = buffer_written_range.End();
			const auto first     = std::min(begin, buffer_written_range.address);
			buffer_written_range = {first, std::max(end, old_end) - first};
		} else {
			buffer_written_range = {begin, end - begin};
		}
	}
	[[nodiscard]] bool IsTracked() const noexcept { return track_addr != 0 && track_addr_end != 0; }
	[[nodiscard]] uint64_t AccountedSize() const noexcept {
		return backing.image == nullptr ? 0 : Common::AlignUp(info.data.size, 1024);
	}
	[[nodiscard]] uint64_t HashGuestEdges() const;
	[[nodiscard]] vk::ImageLayout ReadLayout() const noexcept {
		return info.IsDepth() ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
		                      : vk::ImageLayout::eShaderReadOnlyOptimal;
	}
	struct HeapChange {
		GuestRange data;
		uint64_t   serial = 0;
	};

	// Resident image heaps sample an image without rediscovering it until it changes its
	// contents, tracking, identity or layout, which queues a heap change.
	void HeapChanged() const {
		if (heap_refs.load(std::memory_order_relaxed) != 0u) {
			std::scoped_lock lock {heap_mutex};
			heap_changes.push_back({info.data, serial});
		}
	}

	static inline std::mutex              heap_mutex; // After TextureCache::m_lock.
	static inline std::vector<HeapChange> heap_changes;
	static inline std::atomic<uint64_t>   serials {0};

	// Unique per image, unlike ImageId: freed slots are reused.
	const uint64_t   serial = serials.fetch_add(1u, std::memory_order_relaxed) + 1u;
	ImageInfo        info;
	VulkanImage      backing;
	std::vector<CachedImageView> views;
	ImageUsage       usage;
	ImageBinding     binding;
	bool             registered     = false;
	uint64_t         track_addr     = 0;
	uint64_t         track_addr_end = 0;
	// XXH3 of the image's bytes on its untracked head and tail pages; 0 while tracked.
	uint64_t         head_hash      = 0;
	uint64_t         tail_hash      = 0;
	ImageId          depth_id {};
	// Stencil associations that refer to this depth image.
	std::vector<ImageId> stencil_ids;
	// The current stencil plane's mapping into the depth image, also retained by its association.
	ImageSubresourceRange stencil_subresources;
	// Texture cache garbage-collection tick (frame) and scheduler tick (submission) of the last use.
	uint64_t         tick_accessed_last  = 0;
	uint64_t         tick_submitted_last = 0;
	size_t           lru_id             = 0;
	// Resident image heap elements that select this image.
	std::atomic<uint32_t> heap_refs {0};
	// The garbage-collection tick and backing of the last TextureCache::TouchImage: binding an
	// image again within the tick has nothing left to record.
	uint64_t                      touched_tick   = UINT64_MAX;
	// The garbage-collection tick at which a bindless slot last held the image: shaders may
	// sample it through the slot in the next frame without any lookup that would touch it.
	uint64_t                      bindless_tick  = UINT64_MAX;
	// Bytes a deferred destruction still holds (TextureCache::m_release_pending).
	uint64_t                      release_pending = 0;
	const MemoryPriority::Object* touched_memory = nullptr;
	// Displaced by an overlapping image while the texture cache had memory headroom
	// (TextureCache::ResolveOverlap) and not used since: kept for reuse, but its contents are
	// superseded, so it is never a source of guest data and is the first image released under
	// memory pressure.
	bool displaced = false;
	// In TextureCache::m_displaced_images.
	bool displaced_listed = false;
	// Kept unused past the frame age because it holds or held GPU-written contents
	// (TextureCache::KeepsUnusedGpuContents).
	UnusedLayoutHold::ImageState layout_hold;
	// Created at the address and layout of an image freed after the hold released it, at most
	// UnusedLayoutHold::Returns::ReturnFrames frames before, and not yet initialized: reported
	// with its first contents (TextureCache::InitializeImage), with the shader binding that asked.
	UnusedLayoutHold::Return    hold_return;
	ExtentReport::RequestSource hold_return_source;
	// A copy a smaller texture request reads beside the GPU-written image of its layout
	// (TextureCache::CopyTextureBeside): it holds no GPU contents of its own, serves only texture
	// bindings while that image exists, and takes its texels again after each newer native write.
	bool     texture_copy          = false;
	uint64_t copied_write_sequence = 0;
	// TextureCache::ExpandImage: the collector tick (frame) of the last re-creation of this
	// memory in a chain of re-creations at most ExtentReport::ResizeChainFrames apart, and the
	// chain's length.
	uint64_t resize_gc_tick = UINT64_MAX;
	uint32_t resize_chain   = 0;
	// TextureCache event sequence numbers: the last native GPU write to the image and the last
	// time its guest color metadata was read for a clear code. Native rendering leaves the guest
	// metadata untouched, so a code read before a later native write describes an older surface.
	uint64_t         native_write_sequence  = 0;
	uint64_t         metadata_read_sequence = 0;
	uint64_t         metadata_write_sequence = 0;
	// The color metadata (DCC or CMASK) a color target binding of this image named last: the image
	// owns these keys, so a clear it applies from them may expand them in guest memory, as a
	// decompress pass would. A texture descriptor can name any memory as metadata, also memory the
	// guest has reused since (a stale descriptor in a table).
	GuestRange target_metadata {};
	// The color metadata the image owned until a guest CPU store into its data or that metadata
	// ended the ownership (MetadataOwnership): a clear code the CPU wrote there since is no fast
	// clear of this image. Empty again with the next color target binding.
	GuestRange lapsed_target_metadata {};
	// Metadata whose clear was applied to the image without expanding its keys in guest memory
	// (they are not the image's own): read again only after a write to it.
	GuestRange unexpanded_clear {};
	// A GPU buffer write overlapped the image since its last native write (TextureCache::
	// PrepareGpuBufferWrite): its memory may hold newer bytes than the image.
	bool       buffer_written = false;
	GuestRange buffer_written_range {};

private:
	friend struct ImageTestAccess;

	// Records the barriers of a transition, after the pending guest dispatches are ordered.
	void RecordTransition(const Barriers& barriers, vk::CommandBuffer command_buffer);

	[[nodiscard]] static uint32_t             CopyRows(uint64_t row_size, uint32_t rows,
	                                                   uint64_t capacity) noexcept;
	[[nodiscard]] static std::pair<uint32_t, uint32_t>
	SanitizeCopyLayers(const Image& source, const Image& destination, uint32_t depth);

	struct BlockLayerCopy {
		uint32_t                level       = 0;
		uint32_t                base_layer  = 0;
		uint32_t                layer_count = 0;
		vk::Format              format      = vk::Format::eUndefined;
		std::unique_ptr<Image>  image;
		std::unique_ptr<Buffer> staging;
		// The copy holds this image's values of its layers.
		bool current = false;
		// The copy holds values this image does not have yet.
		bool newer = false;
		// A BC storage shadow (counted in DeviceDiagnostics::BcStorageShadows).
		bool               shadow = false;
		[[nodiscard]] bool Overlaps(const BlockLayerCopy& other) const noexcept {
			return level == other.level && base_layer < other.base_layer + other.layer_count &&
			       other.base_layer < base_layer + layer_count;
		}
	};
	[[nodiscard]] vk::ImageView FindBlockLayerCopyView(const ImageViewInfo& view);
	// Copies a copy's layers between it and this image through its staging buffer.
	void CopyBlockLayers(BlockLayerCopy& copy, bool to_copy);
	// Copies the copies a shader wrote back into this image.
	void ReturnBlockLayerCopies();

	struct StencilPlaneCopy {
		ImageInfo               info;
		ImageSubresourceRange   range;
		std::unique_ptr<Image>  color;
		std::unique_ptr<Buffer> staging;
		// The copy holds the plane's values and the stencil aspect does not.
		bool saved = false;

		[[nodiscard]] bool Describes(const ImageInfo&             plane,
		                             const ImageSubresourceRange& plane_range) const noexcept;
	};
	[[nodiscard]] StencilPlaneCopy* FindStencilPlaneCopy(const GuestRange& plane) noexcept;
	[[nodiscard]] StencilPlaneCopy& ObtainStencilPlaneCopy(const ImageInfo&             plane,
	                                                       const ImageSubresourceRange& range);
	void ValidateStencilPlane(const ImageInfo& plane, const ImageSubresourceRange& range) const;

	// Copies the stencil plane's values back into the stencil aspect if they are newer.
	void ReturnStencilPlane();
	// Moves the stencil values between the stencil aspect and a color copy of a plane through
	// the copy's staging buffer.
	void CopyStencilPlane(StencilPlaneCopy& copy, bool to_plane);

	// The last read-only transition that went through the per-subresource states. Repeating it
	// changes nothing and emits no barrier, so it is answered without walking the subresources
	// while the state it left behind is still the image's state.
	struct SettledTransition {
		vk::Image               image = nullptr;
		vk::ImageLayout         layout {};
		vk::AccessFlags2        access {};
		vk::PipelineStageFlags2 stage {};
		ImageSubresourceRange   range;
		VulkanImageState        state;
		size_t                  subresources = 0;
	};
	std::optional<SettledTransition> m_settled;

	std::vector<BlockLayerCopy> m_block_layer_copies;
	bool                        m_block_layer_copy_newer = false;
	// Set while CopyBlockLayers accesses this image: those accesses keep the copies as they are.
	bool m_copying_block_layers = false;

	std::vector<StencilPlaneCopy> m_stencil_planes;
	// The plane whose values the stencil aspect holds, and its subresources in this image.
	std::optional<ImageInfo> m_stencil_owner;
	ImageSubresourceRange    m_stencil_owner_range;
	// The owner's copy holds newer values than the stencil aspect.
	bool m_stencil_plane_newer = false;

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	uint64_t          m_maybe_cpu_hash  = 0;
	bool              m_cpu_dirty       = false;
	bool              m_maybe_cpu_dirty = false;
	bool              m_gpu_modified    = false;
	bool              m_buffer_modified = false;
};

namespace ImageOps {

void                                 Validate(const ImageInfo& info);
[[nodiscard]] Prospero::BufferFormat RenderTargetTransferFormat(uint32_t bytes_per_element);

} // namespace ImageOps

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
