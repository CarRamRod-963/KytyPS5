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

	bool operator==(const StageLanes& other) const = default;
};

enum class LaneMatch : uint8_t { Matches, Differs, NotAssumed };

// Whether the driver runs the stage at the lane width its translation assumed.
[[nodiscard]] constexpr LaneMatch Judge(const StageLanes& lanes) noexcept {
	if (lanes.translated_for == 0u) {
		return LaneMatch::NotAssumed;
	}
	return lanes.host_lanes == lanes.translated_for ? LaneMatch::Matches : LaneMatch::Differs;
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
// driver runs 32 (no size required, optimized) DIFFERS".
[[nodiscard]] inline std::string FormatLanes(const StageLanes& lanes, const char* build) {
	char text[256];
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
	const auto  match  = Judge(lanes);
	const char* suffix = match == LaneMatch::Differs ? " DIFFERS" : "";
	std::snprintf(text, sizeof(text),
	              "Pipeline lanes: %s %016" PRIx64
	              " wave%u translated for %s, driver runs %u (%s, %s)%s",
	              StageShortName(lanes.stage), lanes.shader_hash, lanes.guest_wave, assumed,
	              lanes.host_lanes, required, build, suffix);
	return text;
}

// Distinct stage cases of built pipelines: the first LineLimit get a line, all are counted per
// stage and lane width.
class LaneReport {
public:
	static constexpr uint32_t LineLimit = 128;

	struct Counts {
		// Per stage (index of StageNames) and lane width: [0] 32, [1] 64, [2] other.
		std::array<std::array<uint32_t, 3>, 8> wave64 {};
		std::array<std::array<uint32_t, 3>, 8> wave32 {};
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
				const auto column = lanes.host_lanes == 32u ? 0 : lanes.host_lanes == 64u ? 1 : 2;
				row[column]++;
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

// ", pipeline lanes: wave64 MS 3 at 32 lanes, 12 at 64; CS 0 at 32 lanes, 140 at 64; wave32 PS 4
// at 32 lanes, 0 at 64; 3 differ from their translation" for the GPU timing line; empty without
// cases.
[[nodiscard]] inline std::string FormatLaneCounts(const LaneReport::Counts& counts) {
	if (counts.distinct == 0u) {
		return {};
	}
	std::string text = ", pipeline lanes:";
	bool        any  = false;
	const auto  rows = [&](const char* wave, const std::array<std::array<uint32_t, 3>, 8>& table) {
		bool first = true;
		for (size_t i = 0; i < table.size(); i++) {
			const auto& row = table[i];
			if (row[0] + row[1] + row[2] == 0u) {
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
			first = false;
			any   = true;
		}
	};
	rows("wave64", counts.wave64);
	rows("wave32", counts.wave32);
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
// image or view is counted.
class FormatRefusals {
public:
	static constexpr uint32_t LineLimit = 64;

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
		const uint64_t key =
		    Mix(Mix(0, format), (uint64_t {static_cast<uint8_t>(use)} << 32u) | detail_key);
		std::scoped_lock lock(m_mutex);
		if (!m_seen.insert(key).second) {
			return std::nullopt;
		}
		const auto index = static_cast<uint32_t>(m_seen.size() - 1);
		m_distinct.store(index + 1, std::memory_order_relaxed);
		if (index < LineLimit) {
			return FormatRefusal(format_name, use, detail, fallback);
		}
		if (index == LineLimit) {
			return std::string("Format refused: more cases are counted, not listed");
		}
		return std::nullopt;
	}

	// Lock-free.
	[[nodiscard]] Counts Totals() const noexcept {
		return {m_images.load(std::memory_order_relaxed), m_views.load(std::memory_order_relaxed),
		        m_distinct.load(std::memory_order_relaxed)};
	}

private:
	std::mutex                   m_mutex;
	std::unordered_set<uint64_t> m_seen;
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

} // namespace Libs::Graphics::DeviceDiagnostics

#endif /* KYTY_GRAPHICS_HOST_GPU_DEVICE_DIAGNOSTICS_H_ */
