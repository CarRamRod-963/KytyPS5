#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/faultReportLines.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "common/smallVector.h"
#include "graphics/host_gpu/memoryBudget.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/extentReport.h"
#include "graphics/host_gpu/renderer/cache/htileExpansion.h"
#include "graphics/host_gpu/renderer/cache/layoutChangeLog.h"
#include "graphics/host_gpu/renderer/cache/memoryWriters.h"
#include "graphics/host_gpu/renderer/cache/metadataOwnership.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/cache/unusedLayoutHold.h"
#include "graphics/host_gpu/renderer/image/blitHelper.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/tiler.h"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <chrono>
#include <map>
#include <mutex>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

struct GraphicContext;
class Buffer;
class BufferCache;
class CommandBuffer;
class CommandScheduler;
class RenderExecutor;
class ResolveCache;
class TextureCache;
struct TextureCacheTestAccess;

namespace BcAlias {
[[nodiscard]] bool Matches(const ImageInfo& requested, const ImageInfo& cached);
[[nodiscard]] bool Publish(TextureCache& cache, Image& image);
void Resolve(TextureCache& cache, ImageId cached, ImageId merged);
} // namespace BcAlias

class TextureCache {
public:
	enum class BindingType : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

	struct ImageDesc {
		ImageInfo     info;
		ImageViewInfo view_info;
		BindingType   type = BindingType::Texture;
		bool          heap = false; // PS5: resolved for a resident image heap.
		// PS5: set by FindImage.
		ResolveStamp stamp;
		// The view's base layer before an overlap moved it: the layer whose metadata a clear reads.
		uint32_t metadata_base_layer = 0;

		// The stamp tells when FindImage produced the description, not what it describes.
		bool operator==(const ImageDesc& other) const {
			return info == other.info && view_info == other.view_info && type == other.type &&
			       heap == other.heap && metadata_base_layer == other.metadata_base_layer;
		}
	};

	TextureCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	             BufferCache& buffer_cache, ResolveCache& resolve_cache);
	// Which image a descriptor resolves to changes only when an image overlapping its memory is
	// inserted, registered, unregistered, deleted, expanded or given a stencil plane. A stamp
	// taken at a lookup can later be asked whether such a change touched a range since.
	using LayoutStamp = LayoutChangeLog::Stamp;
	[[nodiscard]] LayoutStamp LayoutNow() const noexcept { return m_layout_log.Now(); }
	[[nodiscard]] bool        LayoutChangedSince(LayoutStamp stamp, uint64_t address,
	                                             uint64_t size) const {
		return m_layout_log.ChangedSince(stamp, address, size);
	}
	// One caller's last FindImage: the description it passed, the description and image it got
	// back, and the layout stamp from before the lookup.
	struct ImageLookup {
		ImageDesc   input;
		ImageDesc   output;
		ImageId     image;
		LayoutStamp stamp;
		bool        exact_format = false;
		bool        valid        = false;
		// Unique per refill of `input` across all lookups: a caller that saw this value after its
		// own FindImage knows `input` is still the description it passed.
		uint64_t generation = 0;
	};
	~TextureCache();
	KYTY_CLASS_NO_COPY(TextureCache);

	[[nodiscard]] ImageId       FindImage(ImageDesc& desc, bool exact_format = false);
	// FindImage for a caller that looks up the same description repeatedly (a render target
	// while its registers are unchanged): an equal description resolves to the remembered image
	// while no image overlapping its memory changed layout since that lookup.
	[[nodiscard]] ImageId       FindImage(ImageDesc& desc, bool exact_format, ImageLookup& lookup);
	// FindImage(lookup.input, exact_format, lookup) when it would answer from the remembered
	// result: stores the image and the output description and returns true. Returns false and
	// leaves `desc` as it is otherwise; FindImage then does the full lookup.
	[[nodiscard]] bool FindRememberedImage(ImageLookup& lookup, bool exact_format, ImageDesc& desc,
	                                       ImageId& id);
	void                        UpdateImage(ImageId id);
	[[nodiscard]] ImageId       FindImageFromRange(uint64_t address, uint64_t size,
	                                               bool ensure_valid = true);
	[[nodiscard]] vk::ImageView FindTexture(ImageId id, const ImageDesc& desc);
	// A shader names the storage image itself and writes it.
	void NoteStorageWrite(ImageId id);
	// Whether other images were written over the memory of an image that was written there
	// (--skip-overwritten-textures).
	[[nodiscard]] bool          Overwritten(GuestRange range);
	[[nodiscard]] bool          SkipsOverwritten() const { return m_skip_overwritten; }
	[[nodiscard]] vk::ImageView FindRenderTarget(ImageId id, const ImageDesc& desc);
	// Another view of a target FindRenderTarget/FindDepthTarget acquired for this draw (a window
	// of its layers, RenderExecutor's mesh layer windows).
	[[nodiscard]] vk::ImageView FindTargetView(ImageId id, const ImageViewInfo& view);
	[[nodiscard]] vk::ImageView FindDepthTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] Image&        GetImage(ImageId id) {
		auto& image = m_slot_images[id];
		TouchImage(image);
		return image;
	}
	void MarkGpuWritten(ImageId id);
	// Advances with every deleted image; holders of image views revalidate when it changes.
	[[nodiscard]] uint64_t DeletionEpoch() const noexcept { return m_deletion_epoch; }
	// Texture copies beside GPU-written images taken since the last call (the marker and 30-s
	// report lines, RenderExecutor::ReportBindlessImages).
	[[nodiscard]] ExtentReport::CopyWindow::Taken TakeCopyWindow();
	// The collection marks (device memory usage) above which GPU-written images are written back
	// to be deleted (pressure) and the collectors free more per pass (critical). Updated by
	// RunGarbageCollector; read on the GPU thread.
	[[nodiscard]] uint64_t PressureMark() const noexcept { return m_pressure_gc_memory; }
	[[nodiscard]] uint64_t CriticalMark() const noexcept { return m_critical_gc_memory; }

	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear);
	// `guest_store`: a store of the guest CPU (not of the emulated command processor), which also
	// ends the ownership of color targets over the color metadata of the memory it writes
	// (MetadataOwnership).
	void InvalidateMemory(uint64_t address, uint64_t size, bool guest_store = false);
	// Called before a GPU buffer write of guest memory is recorded. The write refreshes images
	// from guest memory (InvalidateMemoryFromGPU); one it covers only partly keeps its other
	// GPU-written contents, which move into the buffer cache ahead of the write.
	// A conservative range bounds the write (a written V#'s extent); an exact one is written
	// whole (fills and copies).
	enum class BufferWriteExtent : uint8_t { Conservative, Exact };
	void PrepareGpuBufferWrite(uint64_t address, uint64_t size,
	                           BufferWriteExtent extent = BufferWriteExtent::Conservative);
	void               InvalidateMemoryFromGPU(uint64_t address, uint64_t size);
	// Writes a copy into whole levels of one layer of a GPU-written image straight into it, and
	// returns false for any other copy. The memory still lacks the bytes: the caller copies them.
	[[nodiscard]] bool CopyToImage(uint64_t address, uint64_t source, uint64_t size);
	[[nodiscard]] bool IsRegionRegistered(uint64_t address, uint64_t size);

	// For a fatal fault report, from any thread and without waiting for the cache's lock: the
	// images over [begin, end), or "busy" when another thread holds the lock.
	void DescribeForFaultReport(uint64_t begin, uint64_t end, Common::FaultReportLines* lines);

	[[nodiscard]] bool IsMeta(uint64_t address);
	[[nodiscard]] bool IsMetaCleared(uint64_t address, uint32_t slice);
	[[nodiscard]] bool ClearMeta(uint64_t address);
	// A write of [address, address + size) clears the metadata registered at address only when
	// it covers a whole surface registered there: a smaller write is memory the guest reused.
	// True when the write is that clear and nothing else, so that nothing need reach memory: a
	// larger one also writes other memory (a guest reused the HTile of one depth target for the
	// larger metadata of a color target).
	[[nodiscard]] bool ClearMetaByWrite(uint64_t address, uint64_t size);
	[[nodiscard]] bool TouchMeta(uint64_t address, uint32_t slice, bool is_clear);
	// Before a native depth pass writes the depth target `desc`: fills its guest HTile with
	// expanded tiles (ExpandedHtileWord, BufferCache::FillMetadataMemory) unless it still holds
	// them since the last time. The console's depth block updates HTile as it rasterizes; native
	// rendering does not, and a reader of that memory would take its tiles for what the game last
	// wrote there.
	void               ExpandHtile(const ImageDesc& desc);
	[[nodiscard]] bool IsHtileExpanded(uint64_t address, uint64_t size);

	void UnmapMemory(uint64_t address, uint64_t size);
	void ProcessDownloadImages();
	// With storage readback, a GL2 writeback makes GPU-written images visible to the CPU; returns
	// whether a download was recorded.
	[[nodiscard]] bool WriteBackImages();
	// The tick of the latest write-back pending over the range's pages, or 0 when none is.
	[[nodiscard]] uint64_t WriteBackTick(uint64_t address, uint64_t size);
	void RunGarbageCollector();
	// --memory-reclaim. BeginReclaim: whether an allocation starting now may free idle images
	// when it finds no room (it then asks with MemoryReclaim::Rule::DeviceOrNull).
	// ReleaseIdleImages: frees images the frame has not used, least recently used first, until
	// the request is covered, waits for the GPU once and returns their memory; false when
	// nothing was freed, and then until the next frame. The caller may hold m_lock.
	// ReportReclaim: the result of the allocation tried again after it.
	[[nodiscard]] bool BeginReclaim(MemoryReclaim::Request request) noexcept;
	[[nodiscard]] bool ReleaseIdleImages(GuestRange requested, MemoryReclaim::Request request);
	void               ReportReclaim(bool placed);

private:
	struct MetaDataInfo {
		// PS5 DB_DEPTH_VIEW encodes 13-bit base and last array-slice indices.
		std::bitset<8192> clear_mask;
		// The depth image that last acquired this HTile range.
		ImageId owner;
		// The smallest surface registered at the address (0: unknown). Images that alias in
		// memory (a depth target's HTile, a color target's DCC) can share it.
		uint64_t size = 0;
	};

	struct OverlapResult {
		// How an existing image served the request (None: a new image, or no answer).
		enum class Served : uint8_t { None, Reuse, MipView, Depth };

		ImageId image;
		int32_t mip    = -1;
		int32_t layer  = -1;
		Served  served = Served::None;
	};

	// Logs (once per case, see ExtentReport) a request an existing image of another extent served.
	void NoteServedExtent(const ImageDesc& desc, const Image& image, int32_t view_mip,
	                      OverlapResult::Served served, size_t candidates);

	// A recorded image download whose guest pages stay inaccessible until it lands.
	struct WriteBack {
		GuestRange range;
		uint64_t   tick;
	};
	// How an image lays out the memory it was written back to. The stored bytes are what that
	// image held, so they start only an image created again with the same layout. The number format
	// of the texels is no part of it: a guest may write an image as 32_UINT and sample it as
	// 8_8_8_8_UNORM.
	struct WrittenBackLayout {
		uint32_t            bytes_per_block  = 0;
		bool                block_compressed = false;
		Prospero::ImageType type             = Prospero::ImageType::kColor2D;
		vk::Extent3D        extent           = {1, 1, 1};
		ImageSubresources   resources;
		uint32_t            pitch     = 0;
		Prospero::TileMode  tile_mode = Prospero::TileMode::kLinear;

		bool operator==(const WrittenBackLayout&) const = default;

		[[nodiscard]] static WrittenBackLayout Of(const ImageInfo& info) noexcept {
			return {info.bytes_per_block, info.IsBlock(), info.type,     info.extent,
			        info.resources,       info.pitch,     info.tile_mode};
		}
	};
	// What the written-back image knew of its guest color metadata (Image::metadata_read_sequence
	// and the fields beside it): a clear code it read before a later native write is stale, and
	// so it is for an image created again from the stored bytes.
	struct WrittenBackMetadata {
		uint64_t   native_write_sequence   = 0;
		uint64_t   metadata_read_sequence  = 0;
		uint64_t   metadata_write_sequence = 0;
		GuestRange unexpanded_clear {};

		[[nodiscard]] static WrittenBackMetadata Of(const Image& image) noexcept;
	};
	// Guest memory an image write-back stored (it lands when its submission completes), with no
	// buffer write recorded over it since: see TakeWrittenBack.
	struct WrittenBack {
		GuestRange          range;
		uint64_t            tick;
		WrittenBackLayout   layout;
		WrittenBackMetadata metadata;
	};

	// PS5: guest addresses span 44 bits, so an entry keeps the whole image address.
	struct BucketEntry {
		uint64_t address;
		uint32_t size;
		ImageId  id;

		[[nodiscard]] bool Overlaps(uint64_t addr, size_t size) const noexcept {
			return address < addr + size && addr < address + this->size;
		}
	};

	struct alignas(64) Bucket {
		Common::SmallVector<BucketEntry, 3, uint32_t> entries;
	};
	static_assert(sizeof(Bucket) == 64);

	using ImagePageTable = MultiLevelPageTable<Bucket, 20, 44, 14>;

	// Callers pass a nonempty, valid guest range.
	template <typename Func>
	static void ForEachPage(uint64_t address, size_t size, Func&& func) {
		static constexpr bool RETURNS_BOOL =
		    std::is_same_v<std::invoke_result_t<Func, uint64_t>, bool>;
		const uint64_t page_end = (address + size - 1) >> ImagePageTable::kPageBits;
		for (uint64_t page = address >> ImagePageTable::kPageBits; page <= page_end; ++page) {
			if constexpr (RETURNS_BOOL) {
				if (func(page)) {
					break;
				}
			} else {
				func(page);
			}
		}
	}

	// The walks below iterate the page entries in place: func must not insert, register,
	// unregister or free images. Caller holds m_lock.

	// Calls func once per image overlapping the region, from the first page both share; a func
	// returning true stops the walk.
	template <typename Func>
	void ForEachImageInRegion(uint64_t address, size_t size, Func&& func) {
		static constexpr bool BOOL_BREAK =
		    std::is_same_v<std::invoke_result_t<Func, ImageId, Image&>, bool>;
		ImagePageTable::PageRange pages {};
		if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
			return;
		}
		const uint64_t first_page = address >> ImagePageTable::kPageBits;
		ForEachPage(address, size, [&](uint64_t page) {
			const auto* bucket = m_image_page_table.Find(page);
			if (bucket == nullptr) {
				if constexpr (BOOL_BREAK) {
					return false;
				} else {
					return;
				}
			}
			for (const auto& entry: bucket->entries) {
				const uint64_t base_page = entry.address >> ImagePageTable::kPageBits;
				if (page != std::max(first_page, base_page)) {
					continue;
				}
				if (!entry.Overlaps(address, size)) {
					continue;
				}
				Image& image = m_slot_images[entry.id];
				if constexpr (BOOL_BREAK) {
					if (func(entry.id, image)) {
						return true;
					}
				} else {
					func(entry.id, image);
				}
			}
			if constexpr (BOOL_BREAK) {
				return false;
			}
		});
	}

	// Calls func for each image registered at address.
	template <typename Func>
	void ForEachImageWithAddress(uint64_t address, Func&& func) {
		const auto* bucket = m_image_page_table.Find(address >> ImagePageTable::kPageBits);
		if (bucket == nullptr) {
			return;
		}
		for (const auto& entry: bucket->entries) {
			if (entry.address == address) {
				func(entry.id, m_slot_images[entry.id]);
			}
		}
	}

	[[nodiscard]] ImageId
	InsertImage(const ImageInfo&      info,
	            MemoryPriority::Class memory_class = MemoryPriority::Class::Cache);
	void                      RegisterImage(ImageId id);
	void                      UnregisterImage(ImageId id);
	void                      DeleteImage(ImageId id);
	void                      FreeImage(ImageId id);
	void                      TouchImage(Image& image);
	// Keeps an image an overlapping image displaced (Image::displaced).
	void MarkDisplaced(ImageId id);
	// Whether an image holds GPU-written contents guest memory does not have: such images
	// are not deleted for memory pressure alone (the collector keeps or downloads them too).
	[[nodiscard]] static bool HoldsGpuContents(const Image& image);
	// Frames (collector ticks) since the image was last looked up or bound.
	[[nodiscard]] uint64_t FramesUnused(const Image& image) const noexcept;
	// The frame (collector tick) of the image's last lookup or bind.
	[[nodiscard]] uint64_t LastUsedFrame(const Image& image) const noexcept;
	// Asked where a frame-age rule would free an image: whether the image holds or held GPU-written
	// contents and the hold of unused layouts (m_layout_holds) keeps it a while longer.
	[[nodiscard]] bool KeepsUnusedGpuContents(ImageId id, Image& image);
	// Once a frame, after the device memory usage was sampled: starts the hold's frame.
	void UpdateLayoutHolds(uint64_t usage_limit);
	// The hold state and last-use frame of a held image, or a null state once it is gone.
	[[nodiscard]] std::pair<UnusedLayoutHold::ImageState*, uint64_t>
	LayoutHoldState(ImageId id, uint64_t serial);
	// The layout UnusedLayoutHold::Returns compares images by.
	[[nodiscard]] static UnusedLayoutHold::LayoutKey HoldLayoutKey(const ImageInfo& info) noexcept;
	// A deleted image the hold released in its current period: noted for HoldReturnOf.
	void NoteHoldRelease(const Image& image);
	// A new image at the address and layout of one noted by NoteHoldRelease: counted and marked
	// (Image::hold_return).
	void NoteHoldReturn(Image& image);
	// The first contents of an image marked by NoteHoldReturn: one line per distinct case, in
	// episodes (ExtentReport::EpisodeCases).
	void ReportHoldReturn(Image& image, const char* contents);
	// Whether requests that keep alternating between two extents of the image's memory made it
	// be re-created ExtentReport::ResizeChainLimit times in a row, ExtentReport::ResizeHoldFrames
	// ago at most: a larger request is then served by the image instead of re-creating it again.
	[[nodiscard]] bool ResizesHeldBack(const Image& image) const noexcept;
	// Under memory pressure, frees displaced images oldest first until the pressure mark.
	void                             ReleaseDisplaced(bool pressured);
	// Derives the collection marks from the current device memory budget.
	void UpdateGcMarks();
	// Above the device memory usage limit (MemoryBudget::UsageLimit): deletes images unused for a
	// few frames, oldest first, until usage is back under it. Returns the images deleted.
	size_t                           CollectOverLimit(uint64_t tick, uint64_t limit);
	void                      TrackImage(ImageId id);
	void                      UntrackImage(ImageId id);
	void                      UntrackImageHead(ImageId id);
	void                      UntrackImageTail(ImageId id);
	// Marks the image CPU dirty if the guest wrote to its untracked head or tail page.
	void                      MarkDirtyIfEdgesModified(Image& image);
	void                      MarkAsMaybeDirty(ImageId id, Image& image);
	void                      TrackImageDownload(ImageId id, Image& image);
	void                      InheritImageDownload(ImageId destination_id, ImageId source_id);
	[[nodiscard]] static bool SameBacking(const ImageInfo& cached, const ImageInfo& requested,
	                                      bool exact_format);
	[[nodiscard]] static BindingType UploadBinding(const Image& image);
	// Whether a GPU buffer write of [address, address + size) refreshes the image from guest
	// memory.
	[[nodiscard]] static bool BufferWriteRefreshes(const Image& image, uint64_t address,
	                                               uint64_t size);
	// Whether another image over the image's memory holds GPU-written contents or was written
	// natively after it. Aliased images (a title's transient resources placed in one heap) share
	// their bytes, and which of them the memory holds is unknown: a render target binding is not
	// a write of all its texels. `except` is left out of the walk.
	[[nodiscard]] bool MemorySharedWithOtherContents(ImageId id, ImageId except = {});

	// FindImage; sole_owner, when given, tells whether the result is the only image overlapping
	// the description's memory and matched it without an overlap resolution.
	[[nodiscard]] ImageId LookupImage(ImageDesc& desc, bool exact_format, bool* sole_owner);
	[[nodiscard]] OverlapResult ResolveOverlap(const ImageInfo& requested, BindingType binding,
	                                           ImageId cached, ImageId merged, bool exact_format);
	[[nodiscard]] ImageId       ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
	                                                ImageId cached);
	[[nodiscard]] ImageId       ExpandImage(const ImageInfo& info, ImageId source);
	// The layout of `cached` with the extent that contains both its own and `requested`'s, if the
	// larger extent keeps that layout (the same data size, pitch and mip placement).
	[[nodiscard]] static std::optional<ImageInfo> UnionExtent(const ImageInfo& cached,
	                                                          const ImageInfo& requested);
	// An image of `info` beside `source`, a GPU-written image of the same layout that contains
	// its extent, holding a copy of its texels (Image::texture_copy).
	[[nodiscard]] ImageId CopyTextureBeside(const ImageInfo& info, ImageId source);
	// The GPU-written image a texture copy reads its texels from (the one of its layout written
	// natively last), or none.
	[[nodiscard]] ImageId TextureCopySource(ImageId copy);
	// Copies the texels of the copy's source into it again if the source was written natively
	// since, or the copy lost them. A copy whose source went away becomes an ordinary image.
	void RefreshTextureCopy(ImageId copy);
	// An image that took the texels of another image of the same color metadata continues that
	// image's history of it (Image::metadata_read_sequence): a clear code read before the texels
	// were written is stale for them in either image. Without it the lookup that made the copy
	// applied the code to it (Saros' half-resolution shadow mask, copied for a new extent while
	// the dynamic resolution steps: the character was lit without its shadow for one frame).
	static void InheritColorMetadata(Image& image, const Image& source);
	// A texture request of another layout over `cached` reads the bytes `cached` reads: guest
	// memory's, which no GPU write to the image replaced. Both can be images at once.
	[[nodiscard]] static bool SharesGuestBytes(BindingType binding, const Image& cached);
	// Formats whose texels are integers.
	[[nodiscard]] static bool IsIntegerFormat(vk::Format format);
	// Frees `cached` for a request at its address that cannot take it over; the request is
	// inserted afresh and uploads from the buffer cache, where the cached image's GPU-written
	// contents go first. Returns `merged`.
	[[nodiscard]] ImageId       ReplaceOverlappedImage(ImageId cached, ImageId merged);
	void                        RefreshImage(ImageId id);
	void                        MaterializeColorClear(ImageId id, const ImageDesc& desc,
	                                                uint32_t metadata_base_layer);
	void ExpandDccConstantSlice(ImageId id, const ImageDesc& desc, uint64_t metadata_address,
	                            uint64_t metadata_size, uint32_t layer);

	// Write-back records (m_written_back): NoteWrittenBack adds one, ForgetWrittenBack drops those
	// a buffer write or an unmap touches, TakeWrittenBack returns the tick of the one that contains
	// an image's memory when the image has the layout of the image written back (and drops a record
	// of another layout).
	void NoteWrittenBack(const GuestRange& range, uint64_t tick, const WrittenBackLayout& layout,
	                     const WrittenBackMetadata& metadata);
	void ForgetWrittenBack(uint64_t address, uint64_t size, bool covered_ok);
	[[nodiscard]] std::optional<uint64_t> TakeWrittenBack(Image& image);
	// The record whose range holds all of `range`.
	[[nodiscard]] std::map<uint64_t, WrittenBack>::iterator
	FindWrittenBack(const GuestRange& range);
	// An image that has not read its color metadata yet takes the metadata state of the image
	// written back from the memory it was created over (same layout).
	void                        AdoptWrittenBackMetadata(Image& image);
	void                        InitializeImage(ImageId id);
	[[nodiscard]] bool          CanDownload(const Image& image) const;
	void UploadImage(Image& image, Buffer& source, uint64_t source_offset);
	void DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
	                   uint64_t destination_size, uint32_t levels);
	void DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset);
	// The guest bytes of a stencil association's plane, read from its depth image.
	[[nodiscard]] bool CanDownloadStencil(const Image& association) const;
	void DownloadStencil(Image& association, Buffer& destination, uint64_t destination_offset);
	void CommitGpuWrite(Image& image);
	// The image is the target of a write the guest is known to make: a render or depth target, or
	// a storage image the shader names itself. One a table merely lists is no proof.
	void NoteMemoryWriter(const Image& image);
	// Caller holds m_lock. Volume layer ranges select depth slices.
	void ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
	                const vk::ImageSubresourceRange& range, const vk::ClearValue& clear);
	// Caller holds m_lock and ends rendering. Begins rendering `layers` layers of one color mip
	// through a `format` view, clearing them or, when `clear` is null, loading them; returns the
	// render area.
	vk::Rect2D BeginColorRendering(Image& image, vk::Format format, uint32_t level,
	                               uint32_t layer, uint32_t layers, const vk::ClearValue* clear,
	                               vk::CommandBuffer command);
	void RefreshCopySource(ImageId id);
	[[nodiscard]] bool CopyD16(Image& destination, Image& source);
	void               CopyImage(ImageId destination, ImageId source);
	// The depth image's stencil plane record covering exactly range, or none.
	[[nodiscard]] ImageId FindStencilPlane(const Image& depth, GuestRange range) const;
	[[nodiscard]] ImageId AssociateStencil(ImageId depth, GuestRange stencil);
	void CopyImageMip(ImageId destination, ImageId source, uint32_t mip, uint32_t layer);
	void ValidateImageDesc(const ImageDesc& desc) const;

	// Whether the image has the tiling of streamed textures (render targets have their own) and
	// no metadata whose history a write-back record would have to keep.
	[[nodiscard]] static bool IsTextureMemory(const ImageInfo& info) noexcept;
	// Writes a GPU-written image back into its memory when its copy completes. With
	// `held`, guest accesses to that memory wait until it landed (the image is about to be freed,
	// so nothing else watches the memory: a guest store before the copy lands would be lost), and
	// a texture (IsTextureMemory) goes into the buffers that cache its memory instead, if any do:
	// the image created over it next is read from them.
	[[nodiscard]] bool DownloadImageMemory(ImageId id, bool held = false,
	                                       MemoryReclaim::Rule rule = MemoryReclaim::Rule::Any);
	// Whether a maybe-dirty image is CPU-dirty, from its unwatched edge pages.
	void ResolveMaybeCpuDirty(ImageId id);
	// Whether freeing the image without a write-back would lose something other than what
	// DownloadImageMemory saves (ReleaseIdleImages).
	[[nodiscard]] bool KeptFromReclaim(ImageId id, const Image& image, const GuestRange& requested);
	[[nodiscard]] bool DownloadQueuedImages();

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	TrackingSpinLock                                  m_lock;
	PageManager&                                      m_page_manager;
	BlitHelper                                        m_blit_helper;
	TileManager                                       m_tiler;
	BufferCache&                                      m_buffer_cache;
	ResolveCache&                                     m_resolve_cache;
	Common::SlotVector<Image>                         m_slot_images;
	ImagePageTable                                    m_image_page_table;
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_lru_cache;
	std::unordered_set<ImageId>                       m_download_images;
	std::mutex                                        m_write_back_mutex;
	std::vector<WriteBack>                            m_write_backs;
	// m_write_backs.size(), read without the mutex by every guest fault.
	std::atomic<size_t>                               m_write_backs_pending {0};
	// By address; no two overlap. Kept however many follow: with device memory short images are
	// written back by the thousand, and one the guest wrote once and reads all along must not
	// start from an older buffer after them.
	std::map<uint64_t, WrittenBack>                   m_written_back;
	std::map<uint64_t, MetaDataInfo>                  m_surface_metas;
	ExpandedHtiles                                    m_expanded_htiles;
	bool                                              m_skip_overwritten = false;
	MemoryWriters                                     m_memory_writers;
	// Image::target_metadata of every image, by address (MetadataOwnership).
	TargetMetadataOwners<ImageId> m_target_metadata_owners;
	// Ends the image's ownership of its color target metadata (a guest CPU store into its memory).
	void LapseTargetMetadata(ImageId id, Image& image);
	// Orders native image writes against guest metadata reads (see Image).
	uint64_t                                          m_event_sequence = 0;
	uint64_t                                          m_lookup_generation = 0;
	void NoteLayoutChange(uint64_t address, uint64_t size) { m_layout_log.Note(address, size); }
	LayoutChangeLog                                   m_layout_log;
	uint64_t                                          m_deletion_epoch     = 0;
	uint64_t                                          m_total_used_memory  = 0;
	// Replaced images whose GPU-written contents were lost (ReplaceOverlappedImage): each distinct
	// case is logged once, up to ExtentReport::Cases' limit.
	ExtentReport::Cases<ExtentReport::LostKey> m_replace_reporter;
	ExtentReport::Reporter                     m_extent_reporter;
	// GPU-written images deleted over the limit are written back to guest memory first (a GPU copy
	// each, landing when it completes); at most this many bytes per collection.
	uint64_t m_over_limit_write_back_bytes = 256ull << 20u;
	// Accounted bytes of deleted images whose backing waits for its deferred release.
	std::atomic<uint64_t> m_release_pending {0};
	// Displaced images in the order they were displaced, with their serial (ids are reused).
	std::vector<std::pair<ImageId, uint64_t>>         m_displaced_images;
	// GPU-written images of an unused transient layout kept past the frame age.
	UnusedLayoutHold::Holds<ImageId> m_layout_holds;
	// Images freed after the hold released them, and the lines about those that came back.
	UnusedLayoutHold::Returns                               m_hold_returns;
	ExtentReport::EpisodeCases<UnusedLayoutHold::LayoutKey> m_hold_return_reporter;
	// Texture copies beside GPU-written images since the last report line.
	std::mutex               m_copy_window_lock;
	ExtentReport::CopyWindow m_copy_window;
	// GraphicContext::UpdateCacheMarks generation the marks were taken from.
	uint64_t m_gc_marks_generation = 0;
	// Set by tests that configure the marks themselves.
	bool                                              m_gc_marks_pinned    = false;
	uint64_t                                          m_trigger_gc_memory  = 0;
	uint64_t                                          m_pressure_gc_memory = 1536ull * 1024 * 1024;
	uint64_t m_critical_gc_memory      = 3ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick                 = 0;
	// --memory-reclaim, --no-over-limit-collection.
	struct ReclaimEvent {
		GuestRange             requested;
		MemoryReclaim::Request request = MemoryReclaim::Request::Image;
		uint64_t               images = 0, bytes = 0, written = 0, candidates = 0;
		uint64_t               wait_us = 0, usage = 0, budget = 0;
		bool                   pending = false;
	};
	static constexpr uint32_t ReclaimRoundLimit = 4; // Per allocation.
	MemoryReclaim::Gate       m_reclaim_gate;
	ReclaimEvent              m_reclaim_event;
	uint32_t                  m_reclaim_rounds        = 0;
	bool                      m_over_limit_collection = true;
	// Registered images and their accounted bytes, and the garbage collector's report state.
	uint64_t                              m_image_count    = 0;
	uint64_t                              m_image_bytes    = 0;
	uint64_t                              m_gc_evicted     = 0;
	std::chrono::steady_clock::time_point m_gc_last_report = {};
	bool     m_readback_linear_images  = false;
	bool     m_readback_tiled_images   = false;
	bool     m_readback_storage_images = false;

	friend struct TextureCacheTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ImageHeap;
	friend class ResolveCache;
	friend bool BcAlias::Matches(const ImageInfo&, const ImageInfo&);
	friend bool BcAlias::Publish(TextureCache&, Image&);
	friend void BcAlias::Resolve(TextureCache&, ImageId, ImageId);
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
