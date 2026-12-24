#include "graphics/host_gpu/renderer/gpuTimestamps.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/commandLog.h"
#include "graphics/host_gpu/deviceDiagnostics.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/memoryReclaim.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/renderer/cache/extentReport.h"
#include "graphics/host_gpu/renderer/cache/htileExpansion.h"
#include "graphics/host_gpu/renderer/cache/memoryWriters.h"
#include "graphics/host_gpu/renderer/cache/metadataOwnership.h"
#include "graphics/host_gpu/renderer/cache/unusedLayoutHold.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef min
#undef max
#endif

namespace Libs::Graphics {

namespace {

constexpr int64_t WINDOW_NS      = 1'000'000'000;
constexpr double  LOG_INTERVAL_S = 10.0;

int64_t NowNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

// The calibrated host domain that std::chrono::steady_clock reads: QueryPerformanceCounter on
// Windows, CLOCK_MONOTONIC with libstdc++. Other platforms report GPU busy time only.
std::optional<vk::TimeDomainKHR> SteadyClockDomain() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return vk::TimeDomainKHR::eQueryPerformanceCounter;
#elif defined(__linux__)
	return vk::TimeDomainKHR::eClockMonotonic;
#else
	return std::nullopt;
#endif
}

PFN_vkGetCalibratedTimestampsKHR CalibratedTimestampsFunction() {
	const auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
	return dispatcher.vkGetCalibratedTimestampsKHR != nullptr
	           ? dispatcher.vkGetCalibratedTimestampsKHR
	           : dispatcher.vkGetCalibratedTimestampsEXT;
}

bool SupportsTimeDomain(vk::PhysicalDevice device, vk::TimeDomainKHR domain) {
	const auto& dispatcher = VULKAN_HPP_DEFAULT_DISPATCHER;
	auto        enumerate  = dispatcher.vkGetPhysicalDeviceCalibrateableTimeDomainsKHR != nullptr
	                             ? dispatcher.vkGetPhysicalDeviceCalibrateableTimeDomainsKHR
	                             : dispatcher.vkGetPhysicalDeviceCalibrateableTimeDomainsEXT;
	if (enumerate == nullptr) {
		return false;
	}
	uint32_t count = 0;
	if (enumerate(device, &count, nullptr) != VK_SUCCESS || count == 0) {
		return false;
	}
	std::vector<VkTimeDomainKHR> domains(count);
	if (enumerate(device, &count, domains.data()) != VK_SUCCESS) {
		return false;
	}
	bool has_device = false;
	bool has_domain = false;
	for (uint32_t i = 0; i < count; i++) {
		has_device = has_device || domains[i] == VK_TIME_DOMAIN_DEVICE_KHR;
		has_domain = has_domain || domains[i] == static_cast<VkTimeDomainKHR>(domain);
	}
	return has_device && has_domain;
}

} // namespace

GpuTimestamps::GpuTimestamps(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	uint32_t family_count = 0;
	graphics.physical_device.getQueueFamilyProperties(&family_count, nullptr);
	std::vector<vk::QueueFamilyProperties> families(family_count);
	graphics.physical_device.getQueueFamilyProperties(&family_count, families.data());
	const uint32_t valid_bits = graphics.queue_family < family_count
	                                ? families[graphics.queue_family].timestampValidBits
	                                : 0;
	const float    period     = graphics.GetPhysicalDeviceProperties().limits.timestampPeriod;
	if (valid_bits == 0 || !(period > 0.0f)) {
		LOGF("GpuTiming: the queue has no timestamps, GPU timing disabled\n");
		return;
	}
	m_valid_mask = valid_bits >= 64 ? ~uint64_t {0} : (uint64_t {1} << valid_bits) - 1;
	m_period_ns  = period;

	vk::QueryPoolCreateInfo create {};
	create.queryType  = vk::QueryType::eTimestamp;
	create.queryCount = RING_SIZE * 2;
	if (graphics.device.createQueryPool(&create, nullptr, &m_pool) != vk::Result::eSuccess) {
		m_pool = nullptr;
		LOGF("GpuTiming: could not create a timestamp query pool, GPU timing disabled\n");
		return;
	}

	const auto domain = SteadyClockDomain();
	if (graphics.calibrated_timestamps_enabled && domain && CalibratedTimestampsFunction() &&
	    SupportsTimeDomain(graphics.physical_device, *domain)) {
		m_host_domain = *domain;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		LARGE_INTEGER frequency {};
		QueryPerformanceFrequency(&frequency);
		m_host_frequency = static_cast<uint64_t>(frequency.QuadPart);
#endif
		m_calibration = true;
		Calibrate();
	}
	LOGF("GpuTiming: %u-bit timestamps, %.3f ns/tick, %s\n", valid_bits, m_period_ns,
	     m_calibrated ? "calibrated to the host clock" : "durations only (no calibration)");
	m_window_start_ns = NowNs();
	m_window_flips    = Common::GpuTiming::GuestFlips();
	m_accumulator.SetCalibrated(m_calibrated);
}

GpuTimestamps::~GpuTimestamps() {
	if (m_pool != nullptr) {
		m_graphics.device.destroyQueryPool(m_pool, nullptr);
	}
}

void GpuTimestamps::Calibrate() {
	std::array<VkCalibratedTimestampInfoKHR, 2> infos {};
	infos[0].sType      = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
	infos[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
	infos[1].sType      = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR;
	infos[1].timeDomain = static_cast<VkTimeDomainKHR>(m_host_domain);
	std::array<uint64_t, 2> timestamps {};
	uint64_t                deviation = 0;
	if (CalibratedTimestampsFunction()(m_graphics.device, 2, infos.data(), timestamps.data(),
	                                   &deviation) != VK_SUCCESS) {
		return;
	}
	const uint64_t host = timestamps[1];
	if (m_host_frequency != 0) {
		const uint64_t whole = host / m_host_frequency;
		const uint64_t part  = host % m_host_frequency;
		m_cal_host_ns        = static_cast<int64_t>(whole * 1'000'000'000) +
		                       static_cast<int64_t>(static_cast<double>(part) * 1e9 /
		                                            static_cast<double>(m_host_frequency));
	} else {
		m_cal_host_ns = static_cast<int64_t>(host);
	}
	m_cal_device = timestamps[0];
	m_calibrated = true;
}

uint64_t GpuTimestamps::DeviceNs(uint64_t ticks) const {
	return static_cast<uint64_t>(static_cast<double>(ticks & m_valid_mask) * m_period_ns);
}

std::optional<int64_t> GpuTimestamps::HostNs(uint64_t device_ticks) const {
	if (!m_calibrated) {
		return std::nullopt;
	}
	// Signed distance from the calibration point within the valid timestamp bits.
	uint64_t delta = (device_ticks - m_cal_device) & m_valid_mask;
	if (m_valid_mask != ~uint64_t {0} && (delta & ((m_valid_mask >> 1u) + 1)) != 0) {
		delta |= ~m_valid_mask;
	}
	return m_cal_host_ns + static_cast<int64_t>(std::llround(
	                           static_cast<double>(static_cast<int64_t>(delta)) * m_period_ns));
}

void GpuTimestamps::Begin(vk::CommandBuffer buffer, uint64_t tick) {
	if (m_pool == nullptr) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	auto&            slot = SlotOf(tick);
	if (slot.tick > m_collected) {
		Collect();
		if (slot.tick > m_collected) {
			// More submissions in flight than the ring holds; leave this one untimed.
			return;
		}
	}
	slot             = {};
	slot.tick        = tick;
	const auto first = static_cast<uint32_t>(tick % RING_SIZE) * 2;
	buffer.resetQueryPool(m_pool, first, 2);
	buffer.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, m_pool, first);
}

void GpuTimestamps::End(vk::CommandBuffer buffer, uint64_t tick) {
	if (m_pool == nullptr) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	auto&            slot = SlotOf(tick);
	if (slot.tick != tick) {
		return;
	}
	buffer.writeTimestamp2(vk::PipelineStageFlagBits2::eBottomOfPipe, m_pool,
	                       static_cast<uint32_t>(tick % RING_SIZE) * 2 + 1);
	slot.ended = true;
}

void GpuTimestamps::Submitted(uint64_t tick, int64_t submit_ns,
                              Common::GpuTiming::SyncReason reason, uint32_t commands) {
	if (m_pool == nullptr) {
		return;
	}
	std::scoped_lock lock(m_mutex);
	auto&            slot = SlotOf(tick);
	if (slot.tick == tick) {
		slot.submit_ns = submit_ns;
		slot.submitted = true;
		slot.reason    = reason;
		slot.commands  = commands;
	}
	Collect();
	MaybeRotate(NowNs());
}

void GpuTimestamps::Collect() {
	const auto known = m_master.KnownGpuTick();
	for (uint64_t tick = m_collected + 1; tick <= known; tick++) {
		auto& slot = SlotOf(tick);
		if (slot.tick != tick || !slot.ended || !slot.submitted) {
			m_accumulator.AddUntimedSubmission();
			continue;
		}
		std::array<uint64_t, 2> data {};
		// The submission signalled its timeline value, so both queries are available; a
		// result that is not ready is dropped rather than waited for.
		const auto result = m_graphics.device.getQueryPoolResults(
		    m_pool, static_cast<uint32_t>(tick % RING_SIZE) * 2, 2, sizeof(data), data.data(),
		    sizeof(uint64_t), vk::QueryResultFlagBits::e64);
		if (result != vk::Result::eSuccess) {
			m_accumulator.AddUntimedSubmission();
			continue;
		}
		const uint64_t begin = data[0] & m_valid_mask;
		const uint64_t span  = (data[1] - begin) & m_valid_mask;
		// Busy time needs a monotonic device clock: extend the valid bits across wraps.
		if (begin < m_last_raw && m_last_raw - begin > (m_valid_mask >> 1u)) {
			m_wrap_ns += DeviceNs(m_valid_mask) + static_cast<uint64_t>(m_period_ns);
		}
		m_last_raw = begin;
		Common::GpuTiming::Submission submission;
		submission.submit_ns     = slot.submit_ns;
		submission.gpu_begin_ns  = m_wrap_ns + DeviceNs(begin);
		submission.gpu_end_ns    = submission.gpu_begin_ns + DeviceNs(span);
		submission.host_begin_ns = HostNs(begin);
		submission.reason        = slot.reason;
		submission.commands      = slot.commands;
		slot.host_begin_ns       = submission.host_begin_ns;
		slot.host_end_ns         = HostNs(data[1]);
		m_accumulator.AddSubmission(submission);
	}
	m_collected = std::max(m_collected, known);
}

void GpuTimestamps::RecordEndLatency(uint64_t tick, bool label, int64_t floor_ns) {
	if (m_pool == nullptr || !m_calibrated) {
		return;
	}
	const auto       now = NowNs();
	std::scoped_lock lock(m_mutex);
	Collect();
	const auto& slot = SlotOf(tick);
	if (slot.tick != tick || tick > m_collected || !slot.host_end_ns) {
		return;
	}
	const auto latency = now - std::max(*slot.host_end_ns, floor_ns);
	if (label) {
		m_accumulator.AddLabel(latency);
	} else {
		m_accumulator.AddWake(latency);
	}
}

void GpuTimestamps::RecordWake(uint64_t tick) {
	RecordEndLatency(tick, false);
}

void GpuTimestamps::RecordLabel(uint64_t tick, int64_t issued_ns) {
	RecordEndLatency(tick, true, issued_ns);
}

std::optional<int64_t> GpuTimestamps::CompletedEndNs(uint64_t tick) {
	if (m_pool == nullptr || !m_calibrated) {
		return std::nullopt;
	}
	std::scoped_lock lock(m_mutex);
	Collect();
	const auto& slot = SlotOf(tick);
	if (slot.tick != tick || tick > m_collected) {
		return std::nullopt;
	}
	return slot.host_end_ns;
}

std::optional<int64_t> GpuTimestamps::CompletedStartNs(uint64_t tick) {
	if (!CompletedEndNs(tick)) {
		return std::nullopt;
	}
	std::scoped_lock lock(m_mutex);
	const auto&      slot = SlotOf(tick);
	if (slot.tick != tick || !slot.host_begin_ns) {
		return std::nullopt;
	}
	auto        start  = *slot.host_begin_ns;
	const auto& before = SlotOf(tick - 1);
	if (before.tick == tick - 1 && before.host_end_ns) {
		start = std::max(start, *before.host_end_ns);
	}
	return start;
}

void GpuTimestamps::MaybeRotate(int64_t now_ns) {
	if (now_ns - m_window_start_ns < WINDOW_NS) {
		return;
	}
	const auto flips = Common::GpuTiming::GuestFlips();
	m_accumulator.AddFlips(flips - m_window_flips);
	m_window_flips    = flips;
	if (m_primary) {
		const auto sync = Common::GpuTiming::Sync().Snapshot();
		m_accumulator.SetSync(sync.Since(m_last_sync));
		m_last_sync = sync;
	}
	const auto window = m_accumulator.Take(static_cast<double>(now_ns - m_window_start_ns) / 1e9);
	m_window_start_ns = now_ns;
	if (m_primary) {
		Common::GpuTiming::Publish(window);
	}
	m_log_window.Merge(window);
	if (m_log_window.seconds >= LOG_INTERVAL_S) {
		auto line = Common::GpuTiming::FormatSummary(m_log_window);
		if (m_primary) {
			// The page manager stops the emulator past 255 write watchers on one page.
			const auto peak = PageManager::WriteWatcherPeak();
			char       watchers[96];
			std::snprintf(watchers, sizeof(watchers),
			              ", write watchers per page: peak %u (page 0x%016" PRIx64 ")", peak.count,
			              peak.page);
			line += watchers;
			// Session counts; the texture cache logs the first cases of the former.
			const auto extents = ExtentReport::Totals();
			char       extent_counts[896];
			std::snprintf(
			    extent_counts, sizeof(extent_counts),
			    ", texture lookups served by another extent %" PRIu64
			    ", smaller requests given their own image %" PRIu64 " (%" PRIu64
			    " through memory, %" PRIu64 " shallower volumes), larger requests in "
			    "another format given their own image %" PRIu64
			    ", images re-created within %" PRIu64 " frames %" PRIu64 " (%" PRIu64
			    " held back), texture requests given an image beside a guest texture of another "
			    "layout %" PRIu64 ", images replaced without their GPU contents %" PRIu64
			    ", narrower requests bound to the wider GPU-written image %" PRIu64
			    ", GPU-written images grown to contain a request %" PRIu64
			    ", smaller textures given a copy beside the GPU-written image %" PRIu64 " (%" PRIu64
			    " copied again)",
			    extents.other_extent, extents.own_image_copied + extents.own_image_replaced,
			    extents.own_image_replaced, extents.own_image_shallower,
			    extents.larger_other_format, ExtentReport::ResizeChainFrames,
			    extents.recreated_again, extents.resize_held_back, extents.beside_guest_texture,
			    extents.replaced_lost, extents.narrower_bound, extents.union_grown,
			    extents.texture_copied, extents.texture_refreshed);
			line += extent_counts;
			const auto holds = UnusedLayoutHold::Totals();
			char       hold_counts[320];
			std::snprintf(hold_counts, sizeof(hold_counts),
			              ", GPU-written images of unused layouts kept %" PRIu64 " (%" PRIu64
			              " MiB now, %" PRIu64 " released by the cap, %" PRIu64
			              " when memory was short, %" PRIu64
			              " released ones came back within %" PRIu64 " frames)",
			              holds.kept, holds.held_bytes >> 20u, holds.released_cap,
			              holds.released_short, holds.returned,
			              UnusedLayoutHold::Returns::ReturnFrames);
			line += hold_counts;
			// Table textures bound as null because their memory was rendered over.
			if (const auto skipped = OverwrittenCandidates::Count().load(std::memory_order_relaxed);
			    skipped != 0) {
				char skip_counts[96];
				std::snprintf(skip_counts, sizeof(skip_counts),
				              ", table textures of overwritten memory skipped %" PRIu64, skipped);
				line += skip_counts;
			}
			// Depth targets whose guest HTile was written as expanded before a native pass.
			const auto htile = HtileExpansion::Totals();
			char       htile_counts[96];
			std::snprintf(htile_counts, sizeof(htile_counts),
			              ", HTile ranges written as expanded %" PRIu64 " (%" PRIu64 " MiB)",
			              htile.writes, htile.bytes >> 20u);
			line += htile_counts;
			// Game buffers moved out of nearly empty memory blocks.
			char moved_counts[160];
			std::snprintf(moved_counts, sizeof(moved_counts),
			              ", game buffers moved to empty a block %" PRIu64 " (%" PRIu64
			              " MiB, longest step %.1f ms)",
			              BlockCompaction::g_moved_buffers.load(std::memory_order_relaxed),
			              BlockCompaction::g_moved_bytes.load(std::memory_order_relaxed) >> 20u,
			              static_cast<double>(
			                  BlockCompaction::g_longest_step.load(std::memory_order_relaxed)) /
			                  1000.0);
			line += moved_counts;
			// Color targets whose memory the guest CPU wrote, and the clears their stale
			// descriptors then neither expanded in guest memory nor applied.
			const auto owners = MetadataOwnership::Read();
			if (owners.lapsed != 0) {
				char owner_counts[160];
				std::snprintf(owner_counts, sizeof(owner_counts),
				              ", color target metadata given up on guest CPU stores %" PRIu64
				              " (clears not expanded %" PRIu64 ", not applied %" PRIu64 ")",
				              owners.lapsed, owners.declined, owners.ignored);
				line += owner_counts;
			}
			// Rounds that freed idle images for an allocation, and what still lives in host memory.
			const auto& reclaim = MemoryReclaim::Count();
			const auto  value   = [](const std::atomic<uint64_t>& counter) {
				return counter.load(std::memory_order_relaxed);
			};
			char uploads[48];
			std::snprintf(uploads, sizeof(uploads), ", texture uploads %" PRIu64 " MiB",
			              value(reclaim.upload_bytes) >> 20u);
			line += uploads;
			if (value(reclaim.rounds) != 0 || value(reclaim.empty) != 0) {
				char reclaim_counts[320];
				std::snprintf(reclaim_counts, sizeof(reclaim_counts),
				              ", memory reclaims %" PRIu64 " (%" PRIu64 " for buffers) freed %" PRIu64
				              " images (%" PRIu64 " MiB, %" PRIu64
				              " MiB written back) in %" PRIu64 " ms, %" PRIu64
				              " found nothing to free",
				              value(reclaim.rounds), value(reclaim.buffer_rounds),
				              value(reclaim.images), value(reclaim.bytes) >> 20u,
				              value(reclaim.written_back) >> 20u, value(reclaim.wait_us) / 1000,
				              value(reclaim.empty));
				line += reclaim_counts;
			}
			if (value(reclaim.host_buffers) != 0 || value(reclaim.host_images) != 0) {
				char host_counts[224];
				std::snprintf(host_counts, sizeof(host_counts),
				              ", placed in host memory: game buffers %" PRIu64 " (%" PRIu64
				              " MiB now), images %" PRIu64 " (%" PRIu64 " MiB now)",
				              value(reclaim.host_buffers), value(reclaim.host_buffer_bytes) >> 20u,
				              value(reclaim.host_images), value(reclaim.host_image_bytes) >> 20u);
				line += host_counts;
			}
			// Every scheduler's upload scatters since the last line, and the largest one.
			line += CommandLog::FormatUploadScatters(CommandLog::UploadScatters().Take());
			// Images and views created without a use the device refuses for their format.
			line += DeviceDiagnostics::FormatRefusalCounts(DeviceDiagnostics::Formats().Totals());
			// Storage views of BC images served from uncompressed shadow images.
			line += DeviceDiagnostics::FormatBcStorageShadowCounts(
			    DeviceDiagnostics::BcStorageShadows().Totals());
			// Draws that read the depth they write where the device has no feedback loops.
			line += DeviceDiagnostics::FormatDepthFeedbackCounts(
			    DeviceDiagnostics::DepthFeedbackDraws().Draws(),
			    DeviceDiagnostics::DepthFeedbackDraws().Distinct());
			// --log-pipeline-executables: the lane widths the driver gave the guest stages.
			if (DeviceDiagnostics::Lanes().Distinct() != 0u) {
				line += DeviceDiagnostics::FormatLaneCounts(DeviceDiagnostics::Lanes().Snapshot());
			}
		}
		LOGF("%s\n", line.c_str());
		m_log_window = {};
	}
	// Device and host clocks drift apart slowly; recalibrate once per window.
	if (m_calibration) {
		Calibrate();
		m_accumulator.SetCalibrated(m_calibrated);
	}
}

} // namespace Libs::Graphics
