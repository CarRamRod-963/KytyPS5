#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_INPLACEREADBACKS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_INPLACEREADBACKS_H_

#include "common/emulatorConfig.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

// Whether a readback of GPU-written bytes reads a host-readable buffer's mapping (in place) or
// copies the bytes on the GPU into host memory first. Reads of device-local memory through the
// mapping (resizable BAR) run at ~1.5 GB/s on some hosts and at tens of MB/s on others, while a
// GPU copy costs a submission and a wait whatever the host: which one is cheaper depends on the
// host and on the size. A probe at startup times both at a few sizes (BufferCache::
// ProbeInPlaceReadbacks) and once more a while later; this combines and decides from those times,
// without Vulkan.
namespace Libs::Graphics::InPlaceReadbacks {

// The best of a few repetitions of each path for one size.
struct Sample {
	uint64_t bytes       = 0;
	int64_t  in_place_ns = 0; // Reading the bytes through the mapping.
	int64_t  copy_ns     = 0; // Recording a GPU copy, submitting it, waiting, reading host memory.
};

struct Decision {
	// The largest readback read in place; 0 = none (every readback is a GPU copy).
	uint64_t    max_bytes = 0;
	const char* reason    = "";
};

// Off: never in place. On: up to `limit` bytes. Auto: in place up to the size where reading in
// place stops being cheaper than a GPU copy. `samples` are sorted by size; between two sizes both
// costs are taken as linear in the size, so the limit is where the two lines cross; past the
// largest size the limit is `limit`. Without samples (the probe found no host-readable memory
// for its buffer) Auto reads nothing in place: game buffers placed in such memory earlier would
// otherwise be read at an unknown speed, and a GPU copy is never slow.
[[nodiscard]] inline Decision Decide(Config::InPlaceReadbacks mode, std::span<const Sample> samples,
                                     uint64_t limit) {
	if (mode == Config::InPlaceReadbacks::Off) {
		return {0, "off"};
	}
	if (mode == Config::InPlaceReadbacks::On) {
		return {limit, "on"};
	}
	if (samples.empty()) {
		return {0, "auto, not measured: no host-readable memory for the probe"};
	}
	const auto margin = [](const Sample& sample) { return sample.copy_ns - sample.in_place_ns; };
	if (margin(samples.front()) < 0) {
		return {0, "auto, slower than a GPU copy"};
	}
	for (size_t i = 1; i < samples.size(); i++) {
		const auto& below = samples[i - 1];
		const auto& above = samples[i];
		if (above.bytes > limit) {
			break;
		}
		if (margin(above) < 0) {
			// margin(below) >= 0 > margin(above): the lines cross between the two sizes.
			const auto gain  = static_cast<double>(margin(below));
			const auto drop  = gain - static_cast<double>(margin(above));
			const auto cross = static_cast<double>(below.bytes) +
			                   static_cast<double>(above.bytes - below.bytes) * gain / drop;
			return {static_cast<uint64_t>(cross), "auto, up to where a GPU copy is faster"};
		}
	}
	return {limit, "auto, faster than a GPU copy"};
}

// Combines two probes made at different times: per size the faster of each path. A slow window
// (other threads, bus traffic, a busy driver) only ever makes a read or a copy slower, and one
// that lasts a few milliseconds can slow every repetition of a size within one probe; a second
// probe seconds later is unlikely to meet it at the same size. Probes of different sizes (one
// without samples) are not combined: the one with samples is kept.
[[nodiscard]] inline std::vector<Sample> Combine(std::span<const Sample> first,
                                                 std::span<const Sample> second) {
	if (first.empty() || second.empty() || first.size() != second.size()) {
		return {first.empty() ? second.begin() : first.begin(),
		        first.empty() ? second.end() : first.end()};
	}
	std::vector<Sample> combined(first.begin(), first.end());
	for (size_t i = 0; i < combined.size(); i++) {
		if (second[i].bytes != combined[i].bytes) {
			return {first.begin(), first.end()};
		}
		combined[i].in_place_ns = std::min(combined[i].in_place_ns, second[i].in_place_ns);
		combined[i].copy_ns     = std::min(combined[i].copy_ns, second[i].copy_ns);
	}
	return combined;
}

// The GPU copy time of a readback of `bytes` from samples sorted by size: linear between two sizes,
// the nearest sample's time outside them; 0 without samples.
[[nodiscard]] inline int64_t CopyNs(std::span<const Sample> samples, uint64_t bytes) {
	if (samples.empty()) {
		return 0;
	}
	if (bytes <= samples.front().bytes) {
		return samples.front().copy_ns;
	}
	for (size_t i = 1; i < samples.size(); i++) {
		const auto& below = samples[i - 1];
		const auto& above = samples[i];
		if (bytes <= above.bytes) {
			const auto part = static_cast<double>(bytes - below.bytes) /
			                  static_cast<double>(above.bytes - below.bytes);
			return below.copy_ns +
			       static_cast<int64_t>(static_cast<double>(above.copy_ns - below.copy_ns) * part);
		}
	}
	return samples.back().copy_ns;
}

// Whether a guest thread waiting for a readback copies the bytes from the mapping itself. It
// waits for them anyway, and the GPU thread is spared the read, but the copy runs at whatever
// speed reads of the mapping have on the guest thread's core while other guest threads read and
// the GPU thread works: on some hosts several times slower than the probe measured, so slow
// that the guest threads spend more time copying than a GPU copy of the bytes would have made
// them wait. The copies' own cost decides: over a window of at least MinCopies copies and
// WindowNs, the mean time of a copy against the GPU copy time the probe measured for the mean
// size. A window is slow when its copies took more than SlowFactor times that: up to there the
// copies still pay off, as they spare the GPU thread, which every draw goes through, the read.
// Two slow windows in a row (a load or a busy moment makes one) pause the copies (the GPU thread
// serves every readback, as without them) for a back-off that doubles while copies tried again
// fail their first window (FirstPauseNs up to MaxPauseNs) and starts over after a window that
// passes. Without a probe (no host-readable
// memory, or in-place reads not on Auto) there is nothing to compare with: copies stay on.
// Vulkan-free; the GPU thread updates it with running totals of the copies.
class GuestCopyRule {
public:
	static constexpr uint64_t MinCopies = 128;
	// SlowFactor 1.5, in halves: a copy is slow above copy_ns * SlowFactorX2 / 2.
	static constexpr int64_t  SlowFactorX2 = 3;
	static constexpr int64_t  WindowNs  = int64_t {1'000'000'000};
	static constexpr int64_t  StaleNs   = int64_t {10'000'000'000}; // Too few copies: start over.
	static constexpr int64_t  FirstPauseNs = int64_t {30'000'000'000};
	static constexpr int64_t  MaxPauseNs   = int64_t {480'000'000'000};

	enum class Change { None, Paused, Resumed };

	// Running totals of the copies made: count, bytes, time.
	struct Totals {
		uint64_t copies = 0;
		uint64_t bytes  = 0;
		uint64_t ns     = 0;
	};

	// The last window judged (for the log line of a change).
	struct Judged {
		Totals  copies;
		int64_t mean_ns = 0; // Per copy.
		int64_t copy_ns = 0; // The probe's GPU copy time for the mean size.
	};

	void SetReference(std::span<const Sample> samples) {
		m_samples.assign(samples.begin(), samples.end());
	}

	[[nodiscard]] bool    Active() const { return m_active; }
	[[nodiscard]] int64_t PauseNs() const { return m_pause_ns; }
	[[nodiscard]] Judged  Last() const { return m_last; }

	// `now_ns`: a monotonic time; `totals`: the copies made so far.
	Change Update(int64_t now_ns, const Totals& totals) {
		if (!m_started) {
			Restart(now_ns, totals);
			m_started = true;
			return Change::None;
		}
		if (!m_active) {
			if (now_ns < m_resume_at) {
				return Change::None;
			}
			m_active = true;
			m_trial  = true;
			Restart(now_ns, totals);
			return Change::Resumed;
		}
		const Totals window {totals.copies - m_start.copies, totals.bytes - m_start.bytes,
		                     totals.ns - m_start.ns};
		const auto   elapsed = now_ns - m_start_ns;
		if (m_samples.empty() || (window.copies < MinCopies && elapsed >= StaleNs)) {
			Restart(now_ns, totals);
			return Change::None;
		}
		if (window.copies < MinCopies || elapsed < WindowNs) {
			return Change::None;
		}
		m_last.copies  = window;
		m_last.mean_ns = static_cast<int64_t>(window.ns / window.copies);
		m_last.copy_ns = CopyNs(m_samples, window.bytes / window.copies);
		Restart(now_ns, totals);
		if (m_last.mean_ns * 2 <= m_last.copy_ns * SlowFactorX2) {
			if (m_trial) {
				m_pause_ns = FirstPauseNs;
			}
			m_trial = false;
			m_slow  = 0;
			return Change::None;
		}
		if (!m_trial && ++m_slow < 2) {
			return Change::None;
		}
		m_slow = 0;
		if (m_trial) {
			m_pause_ns = std::min(m_pause_ns * 2, MaxPauseNs);
		}
		m_trial     = false;
		m_active    = false;
		m_resume_at = now_ns + m_pause_ns;
		return Change::Paused;
	}

private:
	void Restart(int64_t now_ns, const Totals& totals) {
		m_start    = totals;
		m_start_ns = now_ns;
	}

	std::vector<Sample> m_samples;
	Totals              m_start;
	int64_t             m_start_ns  = 0;
	int64_t             m_resume_at = 0;
	int64_t             m_pause_ns  = FirstPauseNs;
	Judged              m_last;
	bool                m_started = false;
	bool                m_active  = true;
	bool                m_trial   = false; // The first window after a pause.
	uint32_t            m_slow    = 0;     // Slow windows in a row.
};

} // namespace Libs::Graphics::InPlaceReadbacks

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_INPLACEREADBACKS_H_ */
