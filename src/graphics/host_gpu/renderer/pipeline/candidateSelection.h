#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_CANDIDATESELECTION_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_CANDIDATESELECTION_H_

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace Libs::Graphics {

// Which candidates of the GPU-selected image tables shaders actually select, as the selection
// feedback reports it frame by frame (SelectionFeedback), and which candidates a stage may
// therefore bind as null descriptors.
//
// A program enumerates every texture its table could select and binds each of them, so a table
// that keeps descriptors of textures it no longer uses (Saros lists thousands of past transient
// placements in one table its draw never even samples) keeps an image alive per descriptor. A
// candidate is demoted - bound as a null descriptor, neither looked up nor touched - once the
// shader went QuietFrames observed frames without selecting it, or without selecting anything
// of its table. Only frames in which the candidate was bound with feedback count, so a program
// that does not run makes no candidate quiet. A demoted candidate is still reported when it is
// selected: that is a miss (the access read the null descriptor), after which the table binds
// every candidate for the rest of the session. Tables a shader writes are never demoted: a store
// to a null descriptor is dropped (the caller passes `writes`). A table that went QuietFrames
// frames without any selection is demoted as a whole at any time (BindsNull): its draw does not
// sample it. Single quiet candidates of a table in use are demoted only while device memory is
// short (NullingGate), because a candidate selected again reads null until the miss turns the table
// eager; the selections are recorded either way, so the first frame under pressure demotes the
// candidates that were already quiet and none that were selected recently.
//
// Not thread-safe: the GPU thread prepares the bindings and reads the feedback.
class CandidateSelection {
public:
	static constexpr uint32_t QuietFrames = 64;
	// Candidates not bound for this many frames are forgotten; bound again they start quiet-free.
	static constexpr uint64_t ForgetFrames = 1024;

	struct Candidate {
		uint64_t last_bound = 0; // Frame of the last binding.
		uint64_t observed   = 0; // Last frame whose feedback counted for it.
		uint64_t selected   = 0; // Last frame it was selected in.
		uint32_t quiet      = 0; // Observed frames since its last selection.
	};

	struct Table {
		uint64_t key        = 0;
		uint64_t last_bound = 0;
		uint64_t observed   = 0;
		uint64_t selected   = 0;
		uint32_t quiet      = 0; // Observed frames in which nothing of the table was selected.
		bool     eager      = false;
		std::unordered_map<uint64_t, Candidate> candidates;
	};

	Table& FindTable(uint64_t key, uint64_t frame) {
		auto& table      = m_tables[key];
		table.key        = key;
		table.last_bound = frame;
		return table;
	}

	static Candidate& FindCandidate(Table& table, uint64_t key, uint64_t frame) {
		auto& candidate      = table.candidates[key];
		candidate.last_bound = frame;
		return candidate;
	}

	[[nodiscard]] static bool Demotes(const Table& table, const Candidate& candidate, bool writes) {
		return !writes && !table.eager &&
		       (table.quiet >= QuietFrames || candidate.quiet >= QuietFrames);
	}

	// Whether a candidate binds as null: always when its whole table is quiet, a single quiet
	// candidate of a table in use only while `nulling_candidates` (the NullingGate is open).
	[[nodiscard]] static bool BindsNull(const Table& table, const Candidate& candidate, bool writes,
	                                    bool nulling_candidates) {
		return Demotes(table, candidate, writes) &&
		       (nulling_candidates || table.quiet >= QuietFrames);
	}

	// Whether a demoted candidate was demoted with its whole table.
	[[nodiscard]] static bool TableQuiet(const Table& table) { return table.quiet >= QuietFrames; }

	// Feedback of a decoded frame: first every selection of the frame (Selected), then every
	// candidate bound in it (Observed). `candidate` is null for the root's own ordinal and spares.
	static void Selected(Table& table, Candidate* candidate, uint64_t frame) {
		table.selected = frame;
		if (candidate != nullptr) {
			candidate->selected = frame;
		}
	}
	static void Observed(Table& table, Candidate* candidate, uint64_t frame) {
		if (table.observed != frame) {
			table.observed = frame;
			table.quiet    = table.selected == frame ? 0u : Saturated(table.quiet);
		}
		if (candidate != nullptr && candidate->observed != frame) {
			candidate->observed = frame;
			candidate->quiet    = candidate->selected == frame ? 0u : Saturated(candidate->quiet);
		}
	}
	// A demoted candidate was selected. Returns true when this turned the table eager.
	bool Missed(Table& table) {
		m_misses++;
		if (table.eager) return false;
		table.eager = true;
		m_eager_tables++;
		return true;
	}

	// Drops candidates not bound since `frame` - ForgetFrames; `frame` must be no later than the
	// oldest frame whose feedback is still to be read, so no pending record names them.
	void Forget(uint64_t frame) {
		if (frame <= ForgetFrames) return;
		const auto limit = frame - ForgetFrames;
		for (auto& [key, table]: m_tables) {
			std::erase_if(table.candidates,
			              [&](const auto& entry) { return entry.second.last_bound < limit; });
		}
	}

	[[nodiscard]] size_t   TableCount() const noexcept { return m_tables.size(); }
	[[nodiscard]] size_t   EagerTables() const noexcept { return m_eager_tables; }
	[[nodiscard]] uint64_t Misses() const noexcept { return m_misses; }

private:
	static uint32_t Saturated(uint32_t quiet) { return std::min(quiet + 1u, QuietFrames * 4u); }

	std::unordered_map<uint64_t, Table> m_tables;
	size_t                              m_eager_tables = 0;
	uint64_t                            m_misses       = 0;
};

// Whether long unselected candidates bind as null at all. A selection of a null candidate is
// learned only frames after the access read zeros, and what a shader computes from them can last
// (a temporally accumulated volume keeps a few frames of zeros; a demoted texture that binds
// again is created anew), so candidates are demoted only while device memory is short, where
// binding every candidate of tables that list thousands of past placements pushes the caches
// past their marks and the OS pages memory over the bus.
//
// The gate opens once usage reaches `on_mark` and closes once usage stayed below `off_mark` for
// ReleaseHoldMs and the gate was open for its minimum time. Closing makes every demoted candidate
// bind again at once, which brings their memory back, so a gate that opens again within
// RestartWindowMs of closing stays open twice as long before it may close (up to MaxActiveMs):
// the gate cannot follow usage up and down every few frames. `off_mark` is kept below `on_mark`.
// Without a mark (`on_mark` 0: no budget known) the gate keeps its state. O(1).
class NullingGate {
public:
	static constexpr uint64_t ReleaseHoldMs   = 30'000;
	static constexpr uint64_t MinActiveMs     = 60'000;
	static constexpr uint64_t MaxActiveMs     = 16 * MinActiveMs;
	static constexpr uint64_t RestartWindowMs = 10 * MinActiveMs;

	// Returns true when the gate opened or closed.
	bool Update(uint64_t usage, uint64_t on_mark, uint64_t off_mark, uint64_t now_ms) {
		if (on_mark == 0) return false;
		if (!m_active) {
			if (usage < on_mark) return false;
			const bool restart = m_starts != 0 && now_ms - m_stopped_ms < RestartWindowMs;
			m_min_active       = restart ? std::min(m_min_active * 2, MaxActiveMs) : MinActiveMs;
			m_active           = true;
			m_below            = false;
			m_since_ms         = now_ms;
			m_starts++;
			return true;
		}
		const auto off = std::min(off_mark, on_mark - on_mark / 4);
		if (usage >= off) {
			m_below = false;
			return false;
		}
		if (!m_below) {
			m_below          = true;
			m_below_since_ms = now_ms;
		}
		if (now_ms - m_below_since_ms < ReleaseHoldMs || now_ms - m_since_ms < m_min_active) {
			return false;
		}
		m_active = false;
		m_below  = false;
		m_active_total_ms += now_ms - m_since_ms;
		m_stopped_ms = now_ms;
		return true;
	}

	[[nodiscard]] bool     Active() const noexcept { return m_active; }
	[[nodiscard]] uint64_t Starts() const noexcept { return m_starts; }
	// How long the gate must stay open after its last opening.
	[[nodiscard]] uint64_t MinActive() const noexcept { return m_min_active; }
	// Time open since the last opening (0 while closed), and in total, up to `now_ms`.
	[[nodiscard]] uint64_t CurrentMs(uint64_t now_ms) const noexcept {
		return m_active && now_ms > m_since_ms ? now_ms - m_since_ms : 0;
	}
	[[nodiscard]] uint64_t TotalMs(uint64_t now_ms) const noexcept {
		return m_active_total_ms + CurrentMs(now_ms);
	}

private:
	uint64_t m_since_ms        = 0;
	uint64_t m_below_since_ms  = 0;
	uint64_t m_stopped_ms      = 0;
	uint64_t m_active_total_ms = 0;
	uint64_t m_min_active      = MinActiveMs;
	uint64_t m_starts          = 0;
	bool     m_active          = false;
	bool     m_below           = false;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_CANDIDATESELECTION_H_
