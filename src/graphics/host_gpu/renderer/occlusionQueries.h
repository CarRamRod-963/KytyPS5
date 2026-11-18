#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_OCCLUSIONQUERIES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_OCCLUSIONQUERIES_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
struct GraphicContext;

// The guest's query results (16-byte aligned): a begin/end pair of running z-pass counters per DB,
// 16 bytes apart; bit 63 marks a written counter. A query's samples are the sum of end - begin.
constexpr uint32_t OCCLUSION_QUERY_DBS   = 16;
constexpr uint64_t OCCLUSION_QUERY_READY = 1ull << 63u;

// A dump of the running count, all of it in DB 0. A begin also clears its end counters.
inline void WriteZPassCounters(volatile uint64_t* results, uint64_t samples, bool begin) {
	for (uint32_t db = 0; db < OCCLUSION_QUERY_DBS; db++) {
		results[db * 2] = OCCLUSION_QUERY_READY | (db == 0 ? samples : 0);
		if (begin) {
			results[db * 2 + 1] = 0;
		}
	}
}

// The guest side of the z-pass dumps, without Vulkan: whether a guest query is open, and the
// samples credited to draws that took no host query. A dump's counter is the samples of the host
// queries before it plus those credits.
class ZPassLedger {
public:
	struct Dump {
		uint64_t address;
		// Host queries begun before the dump.
		uint64_t queries;
		// Samples credited before the dump.
		uint64_t uncounted;
	};

	// A guest query is open: draws count their samples.
	[[nodiscard]] bool Counting() const { return m_open != 0; }
	// One sample for a draw that took no host query (the pool had no free query).
	void Credit() { m_uncounted++; }
	// A draw the host does not issue while a guest query is open, because it cannot run it or
	// replaces it with other work, counts one sample. Its object is then visible: a hidden result
	// (no samples) would let the guest cull geometry its draw shows, while a visible one costs
	// at most the work the guest would have done anyway.
	void CountUnissuedDraw() {
		if (m_open != 0) {
			m_uncounted++;
		}
	}
	// A PIXEL_PIPE_STAT_DUMP to address after `queries` host queries: begins dump to the
	// results, ends 8 bytes into them.
	Dump Record(uint64_t address, uint64_t queries) {
		if ((address & 8u) == 0) {
			m_open++;
		} else if (m_open != 0) {
			m_open--;
		}
		return {address, queries, m_uncounted};
	}

private:
	uint32_t m_open      = 0;
	uint64_t m_uncounted = 0;
};

// The guest queries whose results were written, counted from their dumps in the order they are
// written: a query ends with no samples when its end dump writes the counter its begin dump
// wrote. Begins of the last few queries are kept, enough for the ones a guest nests or
// interleaves; an end whose begin was not kept is not counted.
class ZPassQueryCounter {
public:
	struct Counts {
		uint64_t ended = 0;
		uint64_t empty = 0;
	};

	void Note(uint64_t address, uint64_t samples) {
		if ((address & 8u) == 0) {
			m_begins[m_next++ % m_begins.size()] = {address, samples};
			return;
		}
		for (auto& begin: m_begins) {
			if (begin.address != 0 && begin.address == address - 8u) {
				m_counts.ended++;
				m_counts.empty += samples == begin.samples ? 1u : 0u;
				begin.address = 0;
				return;
			}
		}
	}
	// The counts since the last call.
	Counts Take() { return std::exchange(m_counts, {}); }

private:
	struct Begin {
		uint64_t address = 0;
		uint64_t samples = 0;
	};
	std::array<Begin, 16> m_begins {};
	uint32_t              m_next = 0;
	Counts                m_counts;
};

// The guest memory a z-pass dump writes, at most, from its address (WriteZPassCounters): a begin
// dump the 16 begin/end pairs, an end dump (8 bytes in) one word of each.
constexpr uint64_t OCCLUSION_QUERY_DUMP_SIZE = OCCLUSION_QUERY_DBS * 2u * sizeof(uint64_t);

// A dump's counter value: the samples its queries passed, as dumped to address.
struct ZPassCounter {
	uint64_t address;
	uint64_t samples;
};

// The guest's z-pass counters from host occlusion queries: a draw counts its samples while a guest
// query is open. The dumps are published like end-of-pipe labels: the completion thread reads
// their queries once the GPU has run them and writes the counters, before the labels and the
// flip queued after them reach the guest. The GPU thread does not wait for them.
class OcclusionQueries {
public:
	OcclusionQueries(GraphicContext& graphics, CommandScheduler& scheduler);
	~OcclusionQueries();
	KYTY_CLASS_NO_COPY(OcclusionQueries);

	[[nodiscard]] bool Enabled() const { return m_pool != nullptr; }

	// In the draw's rendering: the query that counts its samples, or -1.
	[[nodiscard]] int32_t Begin(vk::CommandBuffer command) {
		return m_ledger.Counting() ? BeginQuery(command) : -1;
	}
	// Whether a draw recorded now counts its samples for a guest query.
	[[nodiscard]] bool Counting() const { return m_ledger.Counting(); }
	// See ZPassLedger::CountUnissuedDraw.
	void CountUnissuedDraw() { m_ledger.CountUnissuedDraw(); }
	void End(vk::CommandBuffer command, int32_t query) const {
		if (query >= 0) {
			command.endQuery(m_pool, static_cast<uint32_t>(query));
		}
	}

	// A PIXEL_PIPE_STAT_DUMP to address, after the draws recorded so far.
	void Dump(uint64_t address);
	// The guest queries that ended since the last call (ZPassQueryCounter).
	[[nodiscard]] ZPassQueryCounter::Counts TakeQueryCounts() {
		std::scoped_lock lock(m_query_counter_mutex);
		return m_query_counter.Take();
	}
	// Before a label, a flush or a flip: the counters of the dumps recorded so far are written
	// once the GPU has run them, ahead of what the guest is told next. `now`: the caller reads
	// the counters itself (predication) and waits until they are written.
	void Publish(bool now = false) {
		if (!m_dumps.empty() || (now && m_queued_tick != 0)) {
			PublishDumps(now);
		}
	}

private:
	int32_t BeginQuery(vk::CommandBuffer command);
	void    PublishDumps(bool now);
	// Completion thread: reads the dumps' queries and delivers their counters.
	void Complete(const std::vector<ZPassLedger::Dump>& dumps);

	CommandScheduler&        m_scheduler;
	vk::Device               m_device;
	vk::QueryPool            m_pool;
	vk::QueryControlFlags    m_control;
	// GPU thread.
	std::vector<ZPassLedger::Dump> m_dumps;
	ZPassLedger                    m_ledger;
	uint64_t                       m_begun = 0;
	// The tick the dumps queued last wait for; 0 once a predication waited for them.
	uint64_t m_queued_tick = 0;
	// Queries read and reset: the completion thread advances it, BeginQuery reads it.
	std::atomic<uint64_t> m_read {0};
	// Completion thread.
	std::vector<uint64_t>     m_results;
	std::vector<ZPassCounter> m_counters;
	uint64_t                  m_samples = 0;
	// Completion thread; taken by the GPU thread for reports.
	std::mutex        m_query_counter_mutex;
	ZPassQueryCounter m_query_counter;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_OCCLUSIONQUERIES_H_
