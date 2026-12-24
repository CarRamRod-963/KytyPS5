#ifndef KYTY_GRAPHICS_HOST_GPU_DEVICE_DIAGNOSTICS_H_
#define KYTY_GRAPHICS_HOST_GPU_DEVICE_DIAGNOSTICS_H_

#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

// What a release log cannot otherwise tell about how a GPU runs the translated shaders and which
// texture format uses it refuses: the lane width (subgroup size) the driver picked for each guest
// stage, and each refused format use with the fallback taken. A GPU we do not have (AMD's LLPC
// picks 32 or 64 lanes per shader on its own) is only understood through these lines. Each
// distinct case is logged once, up to a fixed number of lines; the counts go into the periodic GPU
// timing line. Without Vulkan.
namespace Libs::Graphics::DeviceDiagnostics {

// Shader stage bits with the values of VkShaderStageFlagBits.
inline constexpr uint32_t StageVertex      = 0x01;
inline constexpr uint32_t StageTessControl = 0x02;
inline constexpr uint32_t StageTessEval    = 0x04;
inline constexpr uint32_t StageGeometry    = 0x08;
inline constexpr uint32_t StageFragment    = 0x10;
inline constexpr uint32_t StageCompute     = 0x20;
inline constexpr uint32_t StageTask        = 0x40;
inline constexpr uint32_t StageMesh        = 0x80;

struct StageName {
	uint32_t    bit;
	const char* name;
};
inline constexpr std::array<StageName, 8> StageNames {{{StageVertex, "VS"},
                                                       {StageTessControl, "HS"},
                                                       {StageTessEval, "DS"},
                                                       {StageGeometry, "GS"},
                                                       {StageFragment, "PS"},
                                                       {StageCompute, "CS"},
                                                       {StageTask, "TS"},
                                                       {StageMesh, "MS"}}};

// The stage's short name, or "?" for a bit that is not one stage.
[[nodiscard]] constexpr const char* StageShortName(uint32_t bit) noexcept {
	for (const auto& stage: StageNames) {
		if (stage.bit == bit) {
			return stage.name;
		}
	}
	return "?";
}

// The names of the stages in `mask`, space separated, or "none".
[[nodiscard]] inline std::string StageList(uint32_t mask) {
	std::string list;
	for (const auto& stage: StageNames) {
		if ((mask & stage.bit) != 0u) {
			if (!list.empty()) {
				list += ' ';
			}
			list += stage.name;
		}
	}
	return list.empty() ? std::string("none") : list;
}

// Which stages a pipeline can require a lane width for (requiredSubgroupSizeStages, only with
// subgroupSizeControl) and which the emulator requires one for: "PS CS TS MS, not VS HS DS GS;
// required for CS".
[[nodiscard]] inline std::string RequiredSizeStages(uint32_t supported, bool size_control,
                                                    uint32_t required) {
	constexpr uint32_t all  = 0xffu;
	const uint32_t     can  = size_control ? (supported & all) : 0u;
	std::string        text = StageList(can);
	if ((all & ~can) != 0u) {
		text += ", not " + StageList(all & ~can);
	}
	text += "; required for " + StageList(required);
	return text;
}

// One guest stage of a built pipeline and the lane width the driver runs it with.
struct StageLanes {
	uint32_t stage       = 0; // Stage bit.
	uint64_t shader_hash = 0;
	uint32_t guest_wave  = 0; // 32 or 64.
	// The host subgroup the translation assumed: 64 = one guest lane per invocation of a 64-lane
	// subgroup, 32 = two guest lanes per invocation, 0 = none (the translation reads the
	// subgroup size at run time or uses no subgroup operations across the wave).
	uint32_t translated_for = 0;
	uint32_t host_lanes     = 0; // The executable's subgroupSize.
	uint32_t required       = 0; // The required subgroup size requested, 0 = none.
	// The device's subgroup size range (VkPhysicalDeviceSubgroupSizeControlProperties), 0 =
	// unknown.
	uint32_t device_min = 0;
	uint32_t device_max = 0;

	bool operator==(const StageLanes& other) const = default;
};

// Whether a reported subgroupSize is a lane width the device runs: within its range when known,
// else a power of two from 4 to 128. Drivers report 0 for executables they give no width (AMD
// for every graphics stage) and other values (1, 128, 256) for some compute executables.
[[nodiscard]] constexpr bool IsLaneWidth(const StageLanes& lanes) noexcept {
	const uint32_t width = lanes.host_lanes;
	if (width == 0u || (width & (width - 1u)) != 0u) {
		return false;
	}
	if (lanes.device_min != 0u && lanes.device_max != 0u) {
		return width >= lanes.device_min && width <= lanes.device_max;
	}
	return width >= 4u && width <= 128u;
}

enum class LaneMatch : uint8_t {
	Matches,
	Differs,      // No size required and the driver runs another width.
	NotAssumed,   // The translation assumes no width.
	NoWidth,      // The driver reports no usable width.
	ReportDiffers // A size was required (which the driver must honour) but it reports another.
};

// Whether the driver runs the stage at the lane width its translation assumed.
[[nodiscard]] constexpr LaneMatch Judge(const StageLanes& lanes) noexcept {
	if (lanes.translated_for == 0u) {
		return LaneMatch::NotAssumed;
	}
	if (!IsLaneWidth(lanes)) {
		return LaneMatch::NoWidth;
	}
	if (lanes.host_lanes == lanes.translated_for) {
		return LaneMatch::Matches;
	}
	return lanes.required != 0u ? LaneMatch::ReportDiffers : LaneMatch::Differs;
}

[[nodiscard]] inline uint64_t Mix(uint64_t hash, uint64_t value) noexcept {
	hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
	return hash;
}

[[nodiscard]] inline uint64_t LanesKey(const StageLanes& lanes) noexcept {
	uint64_t key = Mix(0, lanes.shader_hash);
	key          = Mix(key, (uint64_t {lanes.stage} << 32u) | lanes.guest_wave);
	key = Mix(key, (uint64_t {lanes.translated_for} << 40u) | (uint64_t {lanes.host_lanes} << 20u) |
	                   lanes.required);
	return key;
}

// The line of a new case: "Pipeline lanes: MS 1234567890abcdef wave64 translated for 64 lanes,
// driver runs 32 (no size required, optimized) DIFFERS", "... driver gives no width (64
// required, optimized)", "... driver reports 1, not a lane width (...)".
[[nodiscard]] inline std::string FormatLanes(const StageLanes& lanes, const char* build) {
	char text[320];
	char assumed[48];
	if (lanes.translated_for == 0u) {
		std::snprintf(assumed, sizeof(assumed), "any lane width");
	} else {
		std::snprintf(assumed, sizeof(assumed), "%u lanes", lanes.translated_for);
	}
	char required[32];
	if (lanes.required == 0u) {
		std::snprintf(required, sizeof(required), "no size required");
	} else {
		std::snprintf(required, sizeof(required), "%u required", lanes.required);
	}
	char driver[48];
	if (lanes.host_lanes == 0u) {
		std::snprintf(driver, sizeof(driver), "driver gives no width");
	} else if (!IsLaneWidth(lanes)) {
		std::snprintf(driver, sizeof(driver), "driver reports %u, not a lane width",
		              lanes.host_lanes);
	} else {
		std::snprintf(driver, sizeof(driver), "driver runs %u", lanes.host_lanes);
	}
	const auto  match  = Judge(lanes);
	const char* suffix = match == LaneMatch::Differs ? " DIFFERS"
	                     : match == LaneMatch::ReportDiffers
	                         ? " (report differs from the size required)"
	                         : "";
	std::snprintf(text, sizeof(text),
	              "Pipeline lanes: %s %016" PRIx64 " wave%u translated for %s, %s (%s, %s)%s",
	              StageShortName(lanes.stage), lanes.shader_hash, lanes.guest_wave, assumed, driver,
	              required, build, suffix);
	return text;
}

// Distinct stage cases of built pipelines: the first LineLimit get a line, all are counted per
// stage and lane width.
class LaneReport {
public:
	static constexpr uint32_t LineLimit = 128;

	struct Counts {
		// Per stage (index of StageNames) and lane width: [0] 32, [1] 64, [2] other, [3] no width.
		std::array<std::array<uint32_t, 4>, 8> wave64 {};
		std::array<std::array<uint32_t, 4>, 8> wave32 {};
		// Per stage: cases built with a required subgroup size.
		std::array<uint32_t, 8>                required {};
		uint32_t                               differs  = 0;
		uint32_t                               distinct = 0;
	};

	// The line to log for this case, if any: the case line while under the limit, one closing
	// line when the limit is reached, nothing for a case seen before.
	[[nodiscard]] std::optional<std::string> Record(const StageLanes& lanes, const char* build) {
		std::scoped_lock lock(m_mutex);
		if (!m_seen.insert(LanesKey(lanes)).second) {
			return std::nullopt;
		}
		const uint32_t index = m_counts.distinct++;
		for (size_t i = 0; i < StageNames.size(); i++) {
			if (StageNames[i].bit == lanes.stage) {
				auto&      row = lanes.guest_wave == 64u ? m_counts.wave64[i] : m_counts.wave32[i];
				const auto column = !IsLaneWidth(lanes)       ? 3
				                    : lanes.host_lanes == 32u ? 0
				                    : lanes.host_lanes == 64u ? 1
				                                              : 2;
				row[column]++;
				if (lanes.required != 0u) {
					m_counts.required[i]++;
				}
			}
		}
		if (Judge(lanes) == LaneMatch::Differs) {
			m_counts.differs++;
		}
		m_distinct.store(m_counts.distinct, std::memory_order_relaxed);
		if (index < LineLimit) {
			return FormatLanes(lanes, build);
		}
		if (index == LineLimit) {
			return std::string("Pipeline lanes: more cases are counted, not listed");
		}
		return std::nullopt;
	}

	[[nodiscard]] Counts Snapshot() const {
		std::scoped_lock lock(m_mutex);
		return m_counts;
	}

	// Lock-free: whether any case was recorded.
	[[nodiscard]] uint32_t Distinct() const noexcept {
		return m_distinct.load(std::memory_order_relaxed);
	}

private:
	mutable std::mutex           m_mutex;
	std::unordered_set<uint64_t> m_seen;
	Counts                       m_counts;
	std::atomic<uint32_t>        m_distinct {0};
};

// ", pipeline lanes: wave64 MS 3 at 32 lanes, 12 at 64, 2 with no width; CS 0 at 32 lanes, 140
// at 64; wave32 PS 4 at 32 lanes, 0 at 64; required for MS 12, CS 140; 3 differ from their
// translation" for the GPU timing line; empty without cases.
[[nodiscard]] inline std::string FormatLaneCounts(const LaneReport::Counts& counts) {
	if (counts.distinct == 0u) {
		return {};
	}
	std::string text = ", pipeline lanes:";
	bool        any  = false;
	const auto  rows = [&](const char* wave, const std::array<std::array<uint32_t, 4>, 8>& table) {
		bool first = true;
		for (size_t i = 0; i < table.size(); i++) {
			const auto& row = table[i];
			if (row[0] + row[1] + row[2] + row[3] == 0u) {
				continue;
			}
			text += any ? "; " : " ";
			if (first) {
				text += wave;
				text += ' ';
			}
			char item[64];
			std::snprintf(item, sizeof(item), "%s %u at 32 lanes, %u at 64", StageNames[i].name,
			              row[0], row[1]);
			text += item;
			if (row[2] != 0u) {
				text += ", " + std::to_string(row[2]) + " at other widths";
			}
			if (row[3] != 0u) {
				text += ", " + std::to_string(row[3]) + " with no width";
			}
			first = false;
			any   = true;
		}
	};
	rows("wave64", counts.wave64);
	rows("wave32", counts.wave32);
	std::string required;
	for (size_t i = 0; i < counts.required.size(); i++) {
		if (counts.required[i] != 0u) {
			required += required.empty() ? "; required for " : ", ";
			required += std::string(StageNames[i].name) + " " + std::to_string(counts.required[i]);
		}
	}
	text += required.empty() ? "; no size required" : required;
	text += "; " + std::to_string(counts.differs) + " differ from their translation";
	return text;
}

// A texture format use the device refuses and the emulator wanted.
enum class FormatUse : uint8_t {
	Storage,         // An image created without storage use (shader writes through it are lost).
	Sampled,         // An image created without sampled use.
	ColorAttachment, // An image created without color attachment use.
	StorageView,     // A storage view of an image created without storage use.
	StorageFormat,   // A storage view in a format without storage support.
	Count,
};

[[nodiscard]] constexpr const char* FormatUseName(FormatUse use) noexcept {
	switch (use) {
		case FormatUse::Storage: return "storage images";
		case FormatUse::Sampled: return "sampled images";
		case FormatUse::ColorAttachment: return "color attachments";
		case FormatUse::StorageView: return "storage views of an image without storage use";
		case FormatUse::StorageFormat: return "storage views";
		default: return "?";
	}
}

[[nodiscard]] constexpr bool IsViewUse(FormatUse use) noexcept {
	return use == FormatUse::StorageView || use == FormatUse::StorageFormat;
}

// "Format refused: Bc5UnormBlock for storage images (2D); fallback: created without storage use,
// guest shader writes to it are lost".
[[nodiscard]] inline std::string FormatRefusal(const char* format_name, FormatUse use,
                                               const char* detail, const char* fallback) {
	std::string text = "Format refused: ";
	text += format_name;
	text += " for ";
	text += FormatUseName(use);
	if (detail != nullptr && detail[0] != '\0') {
		text += " (";
		text += detail;
		text += ")";
	}
	text += "; fallback: ";
	text += fallback;
	return text;
}

// Distinct refused (format, use, detail) cases: the first LineLimit get a line; every affected
// image or view is counted. The first UsesPerCase images or views of each case (UseLineLimit in
// all) also get a use line naming the image and the shader binding it was made for, so that a
// report from another GPU tells where a refused format is used.
class FormatRefusals {
public:
	static constexpr uint32_t LineLimit    = 64;
	static constexpr uint32_t UsesPerCase  = 4;
	static constexpr uint32_t UseLineLimit = 32;

	struct Counts {
		uint64_t images   = 0;
		uint64_t views    = 0;
		uint32_t distinct = 0;
	};

	// Counts one affected image or view and returns the line of a new case under the limit
	// (one closing line when the limit is reached).
	[[nodiscard]] std::optional<std::string> Record(uint32_t format, const char* format_name,
	                                                FormatUse use, uint32_t detail_key,
	                                                const char* detail, const char* fallback) {
		(IsViewUse(use) ? m_views : m_images).fetch_add(1, std::memory_order_relaxed);
		std::scoped_lock lock(m_mutex);
		const auto       uses = m_uses[CaseKey(format, use, detail_key)]++;
		if (uses != 0u) {
			return std::nullopt;
		}
		const auto index = static_cast<uint32_t>(m_uses.size() - 1);
		m_distinct.store(index + 1, std::memory_order_relaxed);
		if (index < LineLimit) {
			return FormatRefusal(format_name, use, detail, fallback);
		}
		if (index == LineLimit) {
			return std::string("Format refused: more cases are counted, not listed");
		}
		return std::nullopt;
	}

	// After Record() of the same case: the use line "Format refused use 3: Bc5UnormBlock for
	// storage images (block-compressed 2D): <what>" while the case has had at most UsesPerCase
	// images or views and fewer than UseLineLimit use lines were written in all; then one closing
	// line; else nothing.
	[[nodiscard]] std::optional<std::string> RecordUse(uint32_t format, const char* format_name,
	                                                   FormatUse use, uint32_t detail_key,
	                                                   const char* detail, const char* what) {
		std::scoped_lock lock(m_mutex);
		const auto       it = m_uses.find(CaseKey(format, use, detail_key));
		if (it == m_uses.end() || it->second > UsesPerCase || m_use_lines > UseLineLimit) {
			return std::nullopt;
		}
		const auto index = m_use_lines++;
		if (index == UseLineLimit) {
			return std::string("Format refused use: more uses are counted, not listed");
		}
		std::string text = "Format refused use " + std::to_string(index + 1) + ": ";
		text += format_name;
		text += " for ";
		text += FormatUseName(use);
		if (detail != nullptr && detail[0] != '\0') {
			text += " (";
			text += detail;
			text += ")";
		}
		text += ": ";
		text += what;
		return text;
	}

	// Lock-free.
	[[nodiscard]] Counts Totals() const noexcept {
		return {m_images.load(std::memory_order_relaxed), m_views.load(std::memory_order_relaxed),
		        m_distinct.load(std::memory_order_relaxed)};
	}

private:
	[[nodiscard]] static uint64_t CaseKey(uint32_t format, FormatUse use, uint32_t detail_key) {
		return Mix(Mix(0, format), (uint64_t {static_cast<uint8_t>(use)} << 32u) | detail_key);
	}

	std::mutex                             m_mutex;
	std::unordered_map<uint64_t, uint32_t> m_uses; // images or views per case
	uint32_t                               m_use_lines = 0;
	std::atomic<uint64_t>        m_images {0};
	std::atomic<uint64_t>        m_views {0};
	std::atomic<uint32_t>        m_distinct {0};
};

// ", formats refused for a wanted use: 12 images, 3 views (2 cases)"; empty without any.
[[nodiscard]] inline std::string FormatRefusalCounts(const FormatRefusals::Counts& counts) {
	if (counts.distinct == 0u) {
		return {};
	}
	char text[160];
	std::snprintf(text, sizeof(text),
	              ", formats refused for a wanted use: %" PRIu64 " images, %" PRIu64
	              " views (%u cases)",
	              counts.images, counts.views, counts.distinct);
	return text;
}

// Draws that sample the depth image they render to while the device has no attachment feedback
// loops (VK_EXT_attachment_feedback_loop_layout): the image is bound in the general layout, where
// reading what the same draw writes is undefined.
class DepthFeedback {
public:
	static constexpr uint32_t LineLimit = 32;

	// Counts one draw; the line of a new case (pixel shader and aspects) under the limit. A draw
	// of the last case seen takes no lock.
	[[nodiscard]] std::optional<std::string> Record(uint64_t shader_hash, bool depth,
	                                                bool stencil) {
		m_draws.fetch_add(1, std::memory_order_relaxed);
		const uint64_t key = Mix(shader_hash, (depth ? 1u : 0u) | (stencil ? 2u : 0u));
		if (m_last.load(std::memory_order_relaxed) == key) {
			return std::nullopt;
		}
		m_last.store(key, std::memory_order_relaxed);
		std::scoped_lock lock(m_mutex);
		if (!m_seen.insert(key).second) {
			return std::nullopt;
		}
		const auto index = static_cast<uint32_t>(m_seen.size() - 1);
		m_distinct.store(index + 1, std::memory_order_relaxed);
		if (index < LineLimit) {
			return FormatDepthFeedback(shader_hash, depth, stencil);
		}
		if (index == LineLimit) {
			return std::string("Depth feedback without host support: more shaders are counted, "
			                   "not listed");
		}
		return std::nullopt;
	}

	[[nodiscard]] static std::string FormatDepthFeedback(uint64_t shader_hash, bool depth,
	                                                     bool stencil) {
		const char* aspects = depth && stencil ? "depth and stencil" : depth ? "depth" : "stencil";
		char        text[224];
		std::snprintf(text, sizeof(text),
		              "Depth feedback without host support: shader %016" PRIx64
		              " samples the %s its draw renders to; bound in the general layout",
		              shader_hash, aspects);
		return text;
	}

	[[nodiscard]] uint64_t Draws() const noexcept {
		return m_draws.load(std::memory_order_relaxed);
	}
	[[nodiscard]] uint32_t Distinct() const noexcept {
		return m_distinct.load(std::memory_order_relaxed);
	}

private:
	std::mutex                   m_mutex;
	std::unordered_set<uint64_t> m_seen;
	std::atomic<uint64_t>        m_last {~uint64_t {0}};
	std::atomic<uint64_t>        m_draws {0};
	std::atomic<uint32_t>        m_distinct {0};
};

// ", depth feedback draws without host support 120 (3 cases)"; empty without any.
[[nodiscard]] inline std::string FormatDepthFeedbackCounts(uint64_t draws, uint32_t distinct) {
	if (draws == 0u) {
		return {};
	}
	char text[96];
	std::snprintf(text, sizeof(text),
	              ", depth feedback draws without host support %" PRIu64 " (%u cases)", draws,
	              distinct);
	return text;
}

// The BC storage shadow: a shader-writable (storage) view of a block-compressed image, in the
// uncompressed format of one block per texel, is a view of an uncompressed shadow image holding the
// block bytes of the viewed level and layers where the device cannot give the BC image storage use
// (AMD refuses BC5 and BC6H). The shadow goes back into the BC image before its next other use.
struct BcStorageShadowCase {
	bool block_image       = false; // The image has a block-compressed format.
	bool uncompressed_view = false; // The view format has one texel per block.
	bool storage_view      = false;
	bool single_level      = false;
	bool whole_slices      = false; // 2D image, or a 3D view of all slices of a 3D image.
	bool image_has_storage = false; // The device gave the BC image storage use.
	bool enabled           = true;  // --bc-storage-shadow (the default is off).
	bool forced            = false; // --force-bc-storage-shadow (diagnostic).
};

[[nodiscard]] constexpr bool UsesBcStorageShadow(const BcStorageShadowCase& view) noexcept {
	if (!view.enabled || !view.block_image || !view.uncompressed_view || !view.storage_view ||
	    !view.single_level || !view.whole_slices) {
		return false;
	}
	return view.forced || !view.image_has_storage;
}

// "BC storage shadow: on for Bc5UnormBlock, Bc6HUfloatBlock (refused storage)"; `refused` lists the
// BC formats the device refuses storage use for, separated by ", ".
[[nodiscard]] inline std::string BcStorageShadowLine(bool enabled, bool forced,
                                                     const std::string& refused) {
	std::string text = "BC storage shadow: ";
	if (!enabled) {
		text += "off (--bc-storage-shadow turns it on)";
		if (!refused.empty()) {
			text +=
			    "; storage refused for " + refused + ", writes through such views are undefined";
		}
		return text;
	}
	if (forced) {
		text += "forced for every BC format (--force-bc-storage-shadow)";
		if (!refused.empty()) {
			text += "; storage refused for " + refused;
		}
		return text;
	}
	if (refused.empty()) {
		return text + "not needed (the device gives every BC format storage use)";
	}
	return text + "on for " + refused +
	       " (storage refused; shader writes go to an uncompressed copy)";
}

// Shadow images made, copies of BC blocks into them and back, and the bytes moved. Lock-free.
class BcStorageShadowCounts {
public:
	struct Counts {
		uint64_t shadows     = 0;
		uint64_t copies_in   = 0;
		uint64_t copies_back = 0;
		uint64_t bytes       = 0;
	};
	void AddShadow() noexcept { m_shadows.fetch_add(1, std::memory_order_relaxed); }
	void AddCopy(bool back, uint64_t bytes) noexcept {
		(back ? m_copies_back : m_copies_in).fetch_add(1, std::memory_order_relaxed);
		m_bytes.fetch_add(bytes, std::memory_order_relaxed);
	}
	[[nodiscard]] Counts Totals() const noexcept {
		return {
		    m_shadows.load(std::memory_order_relaxed), m_copies_in.load(std::memory_order_relaxed),
		    m_copies_back.load(std::memory_order_relaxed), m_bytes.load(std::memory_order_relaxed)};
	}

private:
	std::atomic<uint64_t> m_shadows {0};
	std::atomic<uint64_t> m_copies_in {0};
	std::atomic<uint64_t> m_copies_back {0};
	std::atomic<uint64_t> m_bytes {0};
};

// ", BC storage shadows 3 (12 copies in, 40 copies back, 150 MiB)"; empty without any.
[[nodiscard]] inline std::string
FormatBcStorageShadowCounts(const BcStorageShadowCounts::Counts& counts) {
	if (counts.shadows == 0u) {
		return {};
	}
	char text[160];
	std::snprintf(text, sizeof(text),
	              ", BC storage shadows %" PRIu64 " (%" PRIu64 " copies in, %" PRIu64
	              " copies back, %" PRIu64 " MiB)",
	              counts.shadows, counts.copies_in, counts.copies_back, counts.bytes >> 20u);
	return text;
}

// The process-wide reports.
[[nodiscard]] inline LaneReport& Lanes() {
	static LaneReport report;
	return report;
}
[[nodiscard]] inline FormatRefusals& Formats() {
	static FormatRefusals report;
	return report;
}
[[nodiscard]] inline DepthFeedback& DepthFeedbackDraws() {
	static DepthFeedback report;
	return report;
}
[[nodiscard]] inline BcStorageShadowCounts& BcStorageShadows() {
	static BcStorageShadowCounts counts;
	return counts;
}

} // namespace Libs::Graphics::DeviceDiagnostics

#endif /* KYTY_GRAPHICS_HOST_GPU_DEVICE_DIAGNOSTICS_H_ */
