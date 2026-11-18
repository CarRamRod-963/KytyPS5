#include "graphics/host_gpu/renderer/occlusionQueries.h"

#include "common/guestStoreRing.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>

namespace Libs::Graphics {

// Queries no dump has read yet; past them a draw counts one sample.
constexpr uint32_t QUERY_COUNT = 16384;

OcclusionQueries::OcclusionQueries(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_scheduler(scheduler) {
	if (!graphics.occlusion_queries_enabled) {
		return;
	}
	m_device = graphics.device;
	const vk::QueryPoolCreateInfo info {.queryType  = vk::QueryType::eOcclusion,
	                                    .queryCount = QUERY_COUNT};
	RequireVulkanSuccess(m_device.createQueryPool(&info, nullptr, &m_pool), "vkCreateQueryPool");
	m_device.resetQueryPool(m_pool, 0, QUERY_COUNT);
	m_results.resize(QUERY_COUNT);
	if (graphics.occlusion_query_precise_enabled) {
		m_control = vk::QueryControlFlagBits::ePrecise;
	}
}

OcclusionQueries::~OcclusionQueries() {
	if (m_pool) {
		m_device.destroyQueryPool(m_pool, nullptr);
	}
}

int32_t OcclusionQueries::BeginQuery(vk::CommandBuffer command) {
	// A query is begun again only once the completion thread read and reset it.
	if (m_begun - m_read.load(std::memory_order_acquire) == QUERY_COUNT) {
		m_ledger.Credit();
		return -1;
	}
	const auto query = static_cast<uint32_t>(m_begun++ % QUERY_COUNT);
	command.beginQuery(m_pool, query, m_control);
	return static_cast<int32_t>(query);
}

void OcclusionQueries::Dump(uint64_t address) {
	m_dumps.push_back(m_ledger.Record(address, m_begun));
}

void OcclusionQueries::PublishDumps(bool now) {
	if (!m_dumps.empty()) {
		// The guest memory the counters land in: an unmap of it waits for them.
		uint64_t first = UINT64_MAX;
		uint64_t last  = 0;
		for (const auto& dump: m_dumps) {
			first = std::min(first, dump.address);
			last  = std::max(last, dump.address + OCCLUSION_QUERY_DUMP_SIZE);
		}
		// They depend only on draws recorded before this call, as an end-of-pipe label does, and
		// the completion thread runs them in queue order: ahead of the labels queued later.
		const auto tick = m_scheduler.DeferPriorityOperationAfterRecorded(
		    [this, dumps = std::move(m_dumps)] { Complete(dumps); },
		    GuestWrites {first, last - first});
		m_dumps.clear();
		if (tick != 0) {
			m_queued_tick = tick;
		}
	}
	if (now && m_queued_tick != 0) {
		m_scheduler.Wait(m_queued_tick);
		m_scheduler.WaitPriorityOperations(m_queued_tick);
		m_queued_tick = 0;
		// The counters the completion thread handed to this thread are written here, before the
		// caller reads them.
		m_scheduler.Context().WritePendingZPassCounters();
	}
}

void OcclusionQueries::Complete(const std::vector<ZPassLedger::Dump>& dumps) {
	// A scheduler that shuts down runs the operation at once: the GPU may not have run the
	// queries, and nobody reads the counters any more.
	if (!CommandScheduler::InDeferredOperation()) {
		return;
	}
	const auto last = dumps.back().queries;
	auto       read = m_read.load(std::memory_order_relaxed);
	// The unread queries wrap around the pool at most once.
	for (uint64_t at = read; at < last;) {
		const auto first = static_cast<uint32_t>(at % QUERY_COUNT);
		const auto count =
		    static_cast<uint32_t>(std::min<uint64_t>(last - at, QUERY_COUNT - first));
		RequireVulkanSuccess(
		    m_device.getQueryPoolResults(m_pool, first, count, count * sizeof(uint64_t),
		                                 m_results.data() + first, sizeof(uint64_t),
		                                 vk::QueryResultFlagBits::e64),
		    "vkGetQueryPoolResults");
		m_device.resetQueryPool(m_pool, first, count);
		at += count;
	}
	m_counters.clear();
	for (const auto& dump: dumps) {
		for (; read < dump.queries; read++) {
			m_samples += m_results[read % QUERY_COUNT];
		}
		const auto samples = m_samples + dump.uncounted;
		m_query_counter.Note(dump.address, samples);
		m_counters.push_back({dump.address, samples});
	}
	// After the resets: BeginQuery takes a query again only once it is read.
	m_read.store(read, std::memory_order_release);
	m_scheduler.Context().DeliverZPassCounters(m_counters);
}

} // namespace Libs::Graphics
