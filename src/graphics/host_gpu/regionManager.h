#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <atomic>
#include <mutex>
#include <span>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

class TrackingSpinLock final {
public:
	void lock() noexcept {
		const auto thread = CurrentThread();
		while (m_lock.test_and_set(std::memory_order_acquire)) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			while (m_lock.test(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
				_mm_pause();
#elif defined(_M_ARM64)
				__yield();
#elif defined(__aarch64__)
				asm volatile("yield");
#endif
			}
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	// Takes the lock only when it is free (a fault report must not wait for a lock the faulting
	// thread may hold).
	[[nodiscard]] bool try_lock() noexcept {
		if (m_lock.test_and_set(std::memory_order_acquire)) {
			return false;
		}
		m_owner.store(CurrentThread(), std::memory_order_relaxed);
		return true;
	}
	void unlock() noexcept {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
		m_lock.clear(std::memory_order_release);
	}
	[[nodiscard]] bool HeldByCurrentThread() const noexcept {
		return m_owner.load(std::memory_order_relaxed) == CurrentThread();
	}

private:
	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		return GetCurrentThreadId();
#elif defined(__APPLE__)
		// mach thread port is a nonzero per-thread id (0 is the "no owner" sentinel).
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	std::atomic_flag     m_lock = ATOMIC_FLAG_INIT;
	std::atomic_uint32_t m_owner {0};
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

class RegionManager final {
public:
	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
		m_writable.Fill();
		m_readable.Fill();
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	// Answers a query of the tracking state without the lock, as a query under the lock would,
	// or returns false when the state changed meanwhile (the caller then takes the lock). The
	// GPU thread asks such questions for every buffer it binds while guest threads take the lock
	// for their write faults; a query that does not write the lock does not contend with them.
	template <typename Query>
	[[nodiscard]] bool TryQueryUnlocked(Query&& query, bool& result) const {
		const auto version = m_version.load(std::memory_order_acquire);
		if ((version & 1u) != 0u) {
			return false;
		}
		result = query();
		std::atomic_thread_fence(std::memory_order_acquire);
		return m_version.load(std::memory_order_relaxed) == version;
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		const StateChange change(*this);
		auto&             bits = GetBits<source>();
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Gpu) {
				m_stale_readable.UnsetRange(start, end);
			}
		}
		if constexpr (source == DirtySource::Cpu) {
			UpdateProtection<!enable, false>();
		} else {
			UpdateProtection<enable, true>();
		}
	}

	// Only the GPU-dirty pages of the range take the mark: a clean page left with it would stay
	// readable with its old bytes once the GPU writes it while no download is recorded for it.
	// A GPU-dirty page whose guest bytes are still current (every earlier GPU write of it was
	// published before the pending one was recorded) stays readable: the guest sees what the
	// console would show before the pending write executes, and the publish of that write
	// refreshes the bytes in place. Pages that lose that property become unreadable again.
	void SetStaleReadable(uint64_t offset, uint64_t size, bool readable) {
		const auto [start, end] = GetPageRange(offset, size);
		if (readable) {
			const RegionBits dirty(m_gpu_dirty, start, end);
			if (dirty.None()) {
				return;
			}
			const StateChange change(*this);
			m_stale_readable |= dirty;
			UpdateProtection<false, true>();
		} else {
			const StateChange change(*this);
			m_stale_readable.UnsetRange(start, end);
			UpdateProtection<true, true>();
		}
	}
	// SetStaleReadable for each page (a guest address) of `page_size` bytes, with one protection
	// update.
	void SetStaleReadable(std::span<const uint64_t> pages, uint64_t page_size, bool readable) {
		const StateChange change(*this);
		for (const auto page: pages) {
			const auto [start, end] = GetPageRange(page - m_cpu_addr, page_size);
			if (!readable) {
				m_stale_readable.UnsetRange(start, end);
			} else if (m_gpu_dirty.FirstRangeFrom(start).first < end) {
				m_stale_readable |= RegionBits(m_gpu_dirty, start, end);
			}
		}
		if (readable) {
			UpdateProtection<false, true>();
		} else {
			UpdateProtection<true, true>();
		}
	}
	// Bits of PageState.
	static constexpr uint8_t PageCpuDirty = 1u << 0u; // written by the CPU, not write-protected
	static constexpr uint8_t PageGpuDirty = 1u << 1u; // the GPU holds newer bytes
	static constexpr uint8_t PageStaleReadable = 1u << 2u; // GPU-dirty, kept readable meanwhile

	// The state of the page at `offset` without the lock, or false when a change ran meanwhile.
	[[nodiscard]] bool TryPageStateUnlocked(uint64_t offset, uint8_t* state) const {
		const auto version = m_version.load(std::memory_order_acquire);
		if ((version & 1u) != 0u) {
			return false;
		}
		const auto page = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		uint8_t    bits = 0;
		bits |= m_cpu_dirty.Any(page, page + 1) ? PageCpuDirty : 0;
		bits |= m_gpu_dirty.Any(page, page + 1) ? PageGpuDirty : 0;
		bits |= m_stale_readable.FirstRangeFrom(page).first < page + 1 ? PageStaleReadable : 0;
		std::atomic_thread_fence(std::memory_order_acquire);
		if (m_version.load(std::memory_order_relaxed) != version) {
			return false;
		}
		*state = bits;
		return true;
	}

	[[nodiscard]] bool IsStaleReadable(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return m_stale_readable.FirstRangeFrom(start).first < end;
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear && source == DirtySource::Gpu) {
			// A publication: the bytes go into the guest first, then the pages become clean and
			// readable. The other order lets a guest read in between pass with the old bytes.
			for (const auto [first, last]: mask) {
				func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
			}
			const StateChange change(*this);
			bits.UnsetRange(start, end);
			m_stale_readable.UnsetRange(start, end);
			UpdateProtection<false, true>();
			return;
		}
		if constexpr (clear) {
			const StateChange change(*this);
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Gpu) {
				m_stale_readable.UnsetRange(start, end);
			}
			if constexpr (source == DirtySource::Cpu) {
				UpdateProtection<true, false>();
			} else {
				UpdateProtection<false, true>();
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// ForEachModifiedRange<DirtySource::Cpu, true> without the protection update: the caller
	// takes the CPU-modified pages of several ranges of this region under one hold of `lock`, then
	// write-protects them all with ProtectCpuClean before it releases the lock and copies them.
	template <typename Func>
	void TakeCpuModifiedRanges(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		if (m_cpu_dirty.FirstRangeFrom(start).first >= end) {
			return;
		}
		RegionBits mask(m_cpu_dirty, start, end);
		{
			const StateChange change(*this);
			m_cpu_dirty.UnsetRange(start, end);
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}
	// Write-protects the pages TakeCpuModifiedRanges took. They can lie anywhere in the region:
	// one request per cluster of them, since a request costs about as much as reaching over
	// MaxProtectionGap pages whose protection it does not change (Windows: ~1.5 us per request,
	// ~25 ns per page).
	void ProtectCpuClean() {
		const StateChange change(*this);
		const auto        mask = m_cpu_dirty ^ m_writable;
		if (mask.None()) {
			return;
		}
		m_writable = m_cpu_dirty;
		RegionBits cluster;
		size_t     cluster_end = 0;
		bool       open        = false;
		for (const auto [first, last]: mask) {
			if (open && first - cluster_end > MaxProtectionGap) {
				m_page_manager.UpdatePageWatchersForRegion<true, false>(m_cpu_addr, cluster);
				cluster.Clear();
			}
			cluster.SetRange(first, last);
			cluster_end = last;
			open        = true;
		}
		m_page_manager.UpdatePageWatchersForRegion<true, false>(m_cpu_addr, cluster);
	}
	static constexpr size_t MaxProtectionGap = 64;

	TrackingSpinLock lock;

private:
	// Brackets a change of the tracking state and the protection that follows it (under `lock`):
	// m_version is odd while it runs, for TryQueryUnlocked.
	class StateChange {
	public:
		explicit StateChange(RegionManager& region): m_region(region) {
			const auto version = m_region.m_version.load(std::memory_order_relaxed);
			m_region.m_version.store(version + 1u, std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_release);
		}
		~StateChange() {
			const auto version = m_region.m_version.load(std::memory_order_relaxed);
			m_region.m_version.store(version + 1u, std::memory_order_release);
		}
		KYTY_CLASS_NO_COPY(StateChange);

	private:
		RegionManager& m_region;
	};

	template <bool track, bool is_read>
	void UpdateProtection() {
		const auto protection = is_read ? ~m_gpu_dirty | m_stale_readable : m_cpu_dirty;
		auto&      previous   = is_read ? m_readable : m_writable;
		auto       mask       = protection ^ previous;
		if (mask.None()) {
			return;
		}
		previous = protection;
		m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, mask);
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty;
	RegionBits   m_gpu_dirty;
	RegionBits   m_stale_readable;
	RegionBits   m_writable;
	RegionBits   m_readable;
	// See StateChange.
	std::atomic<uint32_t> m_version {0};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
