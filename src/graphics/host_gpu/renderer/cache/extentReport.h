#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_EXTENTREPORT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_EXTENTREPORT_H_

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>

// Which image requests the texture cache served with an image of another extent are worth a log
// line. A view of a wider image shows the shader the wider extent (size queries, normalized
// coordinates, edge clamping), so such a request can read texels the title never wrote for it
// (Saros' bloom chain bound at 800x456 and served by an 808x456 image tinted the picture for a
// whole session). Each distinct case is reported once, up to a fixed number of lines; without
// Vulkan.
namespace Libs::Graphics::ExtentReport {

struct Extent {
	uint32_t width  = 0;
	uint32_t height = 0;
	uint32_t depth  = 0;

	bool operator==(const Extent& other) const = default;
};

// One served request: where, what it asked for, what served it.
struct Key {
	uint64_t address = 0;
	Extent   requested;
	Extent   served;

	bool operator==(const Key& other) const = default;
};

// Whether a request of `requested` texels is served by an image of `served` texels viewed from
// `mip`. A view of a block-compressed image in an uncompressed format of the block size (or the
// reverse) addresses one texel per 4x4 block, so the two compare in blocks.
[[nodiscard]] constexpr bool Differs(Extent requested, bool requested_block, Extent served,
                                     bool served_block, bool served_volume, uint32_t mip) noexcept {
	const auto level = [mip](uint32_t size) {
		const auto shifted = size >> mip;
		return shifted == 0 ? 1u : shifted;
	};
	const auto blocks = [](uint32_t size) { return (size + 3u) / 4u; };
	Extent     view {level(served.width), level(served.height),
	                 served_volume ? level(served.depth) : served.depth};
	if (served_block && !requested_block) {
		view.width  = blocks(view.width);
		view.height = blocks(view.height);
	} else if (requested_block && !served_block) {
		requested.width  = blocks(requested.width);
		requested.height = blocks(requested.height);
	}
	return requested != view;
}

enum class Decision : uint8_t {
	Report,  // A new case: write its line.
	Repeat,  // Reported before.
	Closing, // The first new case past the limit: write the closing line instead.
	Silent,  // A new case after the closing line.
};

// The cases one kind of line was written for. Not thread-safe: the texture cache notes its cases
// under its lock, the renderer its own on the GPU thread.
template <typename CaseKey>
class Cases {
public:
	static constexpr size_t Limit = 32;

	// Called only for the rare events a line is about: at most Limit comparisons.
	[[nodiscard]] Decision Note(const CaseKey& key) noexcept {
		for (size_t i = 0; i < m_count; i++) {
			if (m_keys[i] == key) {
				return Decision::Repeat;
			}
		}
		if (m_count < Limit) {
			m_keys[m_count++] = key;
			return Decision::Report;
		}
		if (!m_closed) {
			m_closed = true;
			return Decision::Closing;
		}
		return Decision::Silent;
	}

	[[nodiscard]] size_t Reported() const noexcept { return m_count; }
	// The case reported last; there is one.
	[[nodiscard]] const CaseKey& Last() const noexcept { return m_keys[m_count - 1]; }
	// The closing line was written: no later case is reported.
	[[nodiscard]] bool Closed() const noexcept { return m_closed; }

private:
	std::array<CaseKey, Limit> m_keys {};
	size_t                     m_count  = 0;
	bool                       m_closed = false;
};

using Reporter = Cases<Key>;

// One image an overlapping request replaced without keeping its GPU-written contents.
struct LostKey {
	uint64_t address = 0;
	Extent   extent;
	bool     shared = false; // another image over the memory may hold newer bytes

	bool operator==(const LostKey& other) const = default;
};

// The shader binding a texture cache request comes from, for the lines above. The renderer sets
// it on its thread around the resolution of a shader's image binding (SourceScope); requests
// made outside such a scope (render targets, depth, copies, other paths) name none.
struct RequestSource {
	const char* stage    = nullptr; // "PS", "CS", ...; nullptr outside a shader binding
	uint64_t    hash     = 0;       // the shader's hash
	uint32_t    index    = 0;       // the image binding, or the bindless heap
	uint32_t    count    = 0;       // image bindings of the shader
	bool        bindless = false;   // a bindless key of heap `index` (no one shader)

	bool operator==(const RequestSource& other) const = default;
};

inline thread_local RequestSource t_request_source {};

class SourceScope {
public:
	explicit SourceScope(const RequestSource& source) noexcept: m_saved(t_request_source) {
		t_request_source = source;
	}
	~SourceScope() { t_request_source = m_saved; }
	SourceScope(const SourceScope&)            = delete;
	SourceScope& operator=(const SourceScope&) = delete;

private:
	RequestSource m_saved;
};

// "from PS 0123456789abcdef image 3 of 12", "from a bindless key (heap 1)", or "from no shader
// binding (a target, copy or other path)"; without allocating.
inline void FormatSource(const RequestSource& source, char* out, size_t size) noexcept {
	if (size == 0) {
		return;
	}
	if (source.bindless) {
		std::snprintf(out, size, "from a bindless key (heap %u)", source.index);
	} else if (source.stage == nullptr) {
		std::snprintf(out, size, "from no shader binding (a target, copy or other path)");
	} else {
		std::snprintf(out, size, "from %s %016llx image %u of %u", source.stage,
		              static_cast<unsigned long long>(source.hash), source.index, source.count);
	}
}

// Cases in episodes: an event (the rare occurrence one of the lines is about) that comes QuietGap
// or more after the previous one starts the next episode with a fresh case list of its own, while
// fewer than MaxEpisodes have begun. An episode that used up its lines early in a session would
// otherwise leave a later, different burst of the same kind unnamed. A log gets at most
// MaxEpisodes * (Limit + 2) lines of one kind (cases, closing line, episode line). Not
// thread-safe, like Cases.
template <typename CaseKey>
class EpisodeCases {
public:
	using Clock = std::chrono::steady_clock;

	static constexpr size_t          Limit       = Cases<CaseKey>::Limit;
	static constexpr uint32_t        MaxEpisodes = 8;
	static constexpr Clock::duration QuietGap    = std::chrono::seconds(30);

	// Notes an event at `now`: O(1) unless it begins a new episode. Returns whether the event may
	// still be reported (its episode's list is not closed); Note() then decides.
	[[nodiscard]] bool Event(Clock::time_point now) noexcept {
		m_started = false;
		if (m_episode == 0 || (now - m_last >= QuietGap && m_episode < MaxEpisodes)) {
			if (m_episode != 0) {
				m_quiet          = now - m_last;
				m_previous_count = m_count;
				m_cases          = {};
			}
			m_episode++;
			m_count   = 0;
			m_started = true;
		}
		m_last = now;
		m_count++;
		return !m_cases.Closed();
	}

	[[nodiscard]] Decision Note(const CaseKey& key) noexcept { return m_cases.Note(key); }

	// The last Event() began an episode after the first: write a line opening it.
	[[nodiscard]] bool Started() const noexcept { return m_started && m_episode > 1; }
	// The current episode, counted from 1; 0 before the first event.
	[[nodiscard]] uint32_t Episode() const noexcept { return m_episode; }
	// No later episode will begin.
	[[nodiscard]] bool LastEpisode() const noexcept { return m_episode >= MaxEpisodes; }
	// The time without an event before the current episode began.
	[[nodiscard]] Clock::duration Quiet() const noexcept { return m_quiet; }
	// Events of the episode before the current one.
	[[nodiscard]] uint64_t       PreviousEvents() const noexcept { return m_previous_count; }
	[[nodiscard]] size_t         Reported() const noexcept { return m_cases.Reported(); }
	[[nodiscard]] const CaseKey& Last() const noexcept { return m_cases.Last(); }
	[[nodiscard]] bool           Closed() const noexcept { return m_cases.Closed(); }

private:
	Cases<CaseKey>    m_cases;
	Clock::time_point m_last {};
	Clock::duration   m_quiet {};
	uint64_t          m_count          = 0;
	uint64_t          m_previous_count = 0;
	uint32_t          m_episode        = 0;
	bool              m_started        = false;
};

// Texture copies beside a GPU-written image (TextureCache::CopyTextureBeside) taken since the
// last report line (RenderExecutor::ReportBindlessImages: after every marker key press and every
// 30 s): how many, of how many distinct copies, and the first few by name. Each copy took the
// GPU-written image's texels at that moment; a copy taken from an image a frame had not finished
// would show stale texels. Fixed size, O(1) per copy; not thread-safe (the texture cache guards
// it).
struct CopyCase {
	uint64_t      address = 0;
	Extent        copy;       // the smaller texture request
	Extent        source;     // the GPU-written image it copies
	uint32_t      format = 0; // the host format
	uint32_t      guest  = 0; // the guest format
	RequestSource request;    // the shader binding that asked, if any
};

class CopyWindow {
public:
	static constexpr size_t Distinct = 64;
	static constexpr size_t Named    = 4;

	struct Taken {
		uint64_t                    copies   = 0;
		uint64_t                    again    = 0; // copies of a copy taken before
		size_t                      distinct = 0;
		bool                        full     = false; // more distinct copies than Distinct
		std::array<CopyCase, Named> named {};
		size_t                      named_count = 0;
	};

	void Note(const CopyCase& copy, bool again) noexcept {
		m_taken.copies++;
		m_taken.again += again ? 1u : 0u;
		auto slot = Slot(copy.address, copy.copy);
		for (size_t probe = 0; probe < Distinct; probe++, slot = (slot + 1) & (Distinct - 1)) {
			auto& key = m_keys[slot];
			if (!key.used) {
				key = {copy.address, copy.copy, true};
				m_taken.distinct++;
				if (m_taken.named_count < Named) {
					m_taken.named[m_taken.named_count++] = copy;
				}
				return;
			}
			if (key.address == copy.address && key.copy == copy.copy) {
				return;
			}
		}
		m_taken.full = true;
	}

	// The window since the last Take, and a new one.
	[[nodiscard]] Taken Take() noexcept {
		const auto taken = m_taken;
		m_taken          = {};
		m_keys           = {};
		return taken;
	}

private:
	struct DistinctKey {
		uint64_t address = 0;
		Extent   copy;
		bool     used = false;
	};

	[[nodiscard]] static size_t Slot(uint64_t address, Extent copy) noexcept {
		const auto mixed = (address >> 8u) ^ (uint64_t {copy.width} << 20u) ^
		                   (uint64_t {copy.height} << 40u) ^ copy.depth;
		return static_cast<size_t>((mixed * 0x9E3779B97F4A7C15ull) >> 58u) & (Distinct - 1);
	}

	Taken                             m_taken;
	std::array<DistinctKey, Distinct> m_keys {};
};

// Re-creations of an image's memory (TextureCache::ExpandImage) at most ResizeChainFrames frames
// apart form a chain. A larger request of the same layout does not re-create an image whose chain
// reached ResizeChainLimit until ResizeHoldFrames frames after the chain's last re-creation:
// requests that alternate between two extents every frame would otherwise copy the image back and
// forth each time.
inline constexpr uint64_t ResizeChainFrames = 2;
inline constexpr uint32_t ResizeChainLimit  = 32;
inline constexpr uint64_t ResizeHoldFrames  = 64;

// Session counts for the periodic GpuTiming line: lookups served by an image of another extent,
// and smaller requests of a shared layout given their own image (copied from the larger one, or
// replaced through guest memory when buffer writes left newer bytes there; shallower volumes are
// counted in either and once more on their own), and larger requests in another format given an
// image of their own in place of the smaller cached image. Also: images re-created at their
// address within ResizeChainFrames of the last re-creation, and larger requests served by the
// smaller image because their extents kept alternating (TextureCache::ResizesHeldBack). And
// texture requests given an image of their own beside a texture of another layout that holds
// nothing but the same guest bytes (TextureCache::SharesGuestBytes). And images an overlapping
// request replaced although their GPU-written contents could not be kept (the texture cache logs
// the first ones). And storage or integer texture requests bound to the larger image of their
// layout the GPU wrote, and such requests the image grew for to the extent containing both. And
// smaller texture requests given a copy beside the GPU-written image of their layout, and copies
// that took its texels again after a newer native write.
enum class Count : uint8_t {
	OtherExtent,
	OwnImageCopied,
	OwnImageReplaced,
	OwnImageShallower,
	LargerOtherFormat,
	RecreatedAgain,
	ResizeHeldBack,
	BesideGuestTexture,
	ReplacedWithoutContents,
	NarrowerBound,
	UnionGrown,
	TextureCopied,
	TextureCopyRefreshed,
	Total
};

struct Counts {
	uint64_t other_extent         = 0;
	uint64_t own_image_copied     = 0;
	uint64_t own_image_replaced   = 0;
	uint64_t own_image_shallower  = 0;
	uint64_t larger_other_format  = 0;
	uint64_t recreated_again      = 0;
	uint64_t resize_held_back     = 0;
	uint64_t beside_guest_texture = 0;
	uint64_t replaced_lost        = 0;
	uint64_t narrower_bound       = 0;
	uint64_t union_grown          = 0;
	uint64_t texture_copied       = 0;
	uint64_t texture_refreshed    = 0;
};

[[nodiscard]] inline std::array<std::atomic<uint64_t>, static_cast<size_t>(Count::Total)>&
CountSlots() noexcept {
	static std::array<std::atomic<uint64_t>, static_cast<size_t>(Count::Total)> slots {};
	return slots;
}

inline void Add(Count count) noexcept {
	CountSlots()[static_cast<size_t>(count)].fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] inline Counts Totals() noexcept {
	const auto& slots = CountSlots();
	return {
	    slots[static_cast<size_t>(Count::OtherExtent)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::OwnImageCopied)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::OwnImageReplaced)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::OwnImageShallower)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::LargerOtherFormat)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::RecreatedAgain)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::ResizeHeldBack)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::BesideGuestTexture)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::ReplacedWithoutContents)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::NarrowerBound)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::UnionGrown)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::TextureCopied)].load(std::memory_order_relaxed),
	    slots[static_cast<size_t>(Count::TextureCopyRefreshed)].load(std::memory_order_relaxed)};
}

} // namespace Libs::Graphics::ExtentReport

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_EXTENTREPORT_H_ */
