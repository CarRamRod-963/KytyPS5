#include "graphics/host_gpu/pageManager.h"

#include "common/alignment.h"
#include "common/logging/log.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace Libs::Graphics {
namespace {

constexpr uint64_t PAGE_SIZE    = TRACKER_PAGE_SIZE;
constexpr uint64_t REGION_SIZE  = TRACKER_REGION_SIZE;
constexpr uint64_t ADDRESS_SIZE = TRACKER_ADDRESS_SIZE;
constexpr uint64_t REGION_COUNT = ADDRESS_SIZE / REGION_SIZE;

constexpr uint64_t REGION_PAGES = REGION_SIZE / PAGE_SIZE;

// Callers hold a region spin lock or run in the fault handler, so the message is formatted on
// the stack; it goes to the log file (flushed) and the console before the process ends.
[[noreturn]] void Fatal(const char* format, ...) {
	char       message[512];
	const auto prefix = std::snprintf(message, sizeof(message), "PageManager fatal: ");
	va_list    args;
	va_start(args, format);
	std::vsnprintf(message + prefix, sizeof(message) - static_cast<size_t>(prefix), format, args);
	va_end(args);
	const auto length = std::strlen(message);
	if (length + 1 < sizeof(message)) {
		message[length]     = '\n';
		message[length + 1] = '\0';
	}
	Log::WriteToConsoleAndLog(message);
	std::fflush(nullptr);
	std::_Exit(322);
}

class SpinGuard final {
public:
	explicit SpinGuard(std::atomic_flag& lock): m_lock(lock) {
		while (m_lock.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(_M_X64)
			_mm_pause();
#elif defined(_M_ARM64)
			__yield();
#elif defined(__aarch64__)
			asm volatile("yield");
#endif
		}
	}
	~SpinGuard() { m_lock.clear(std::memory_order_release); }
	KYTY_CLASS_NO_COPY(SpinGuard);

private:
	std::atomic_flag& m_lock;
};

// The write-watcher peak of the process: count << PeakCountShift | page address.
constexpr uint32_t    PeakCountShift = 48;
std::atomic<uint64_t> g_write_watcher_peak {0};
constexpr size_t      WarnLevels = std::size(PageManager::WarnWriteWatchers);
std::atomic<bool>     g_write_watcher_warned[WarnLevels] {};
static_assert(ADDRESS_SIZE <= (1ull << PeakCountShift));
static_assert(PageManager::MaxWatchers < (1ull << (64 - PeakCountShift)));

void NoteWriteWatcherPeak(uint64_t page, uint32_t count) noexcept {
	const auto packed = (static_cast<uint64_t>(count) << PeakCountShift) | page;
	auto       peak   = g_write_watcher_peak.load(std::memory_order_relaxed);
	while ((peak >> PeakCountShift) < count &&
	       !g_write_watcher_peak.compare_exchange_weak(peak, packed, std::memory_order_relaxed)) {
	}
}

// Pages that reached a warning level under a region lock; reported once the lock is released.
class WatcherWarnings final {
public:
	WatcherWarnings() = default;
	~WatcherWarnings() {
		for (const auto& warning: m_warnings) {
			if (warning.counts.total != 0) {
				LOGF("PageManager: page 0x%016" PRIx64
				     " has %u write watchers (%u texture cache images, %u image heap, %u memory "
				     "tracker), newest: %s; the emulator stops at %u\n",
				     warning.page, warning.counts.total, warning.counts.texture_image,
				     warning.counts.image_heap, warning.counts.MemoryTracker(),
				     PageWatcherName(warning.watcher), PageManager::MaxWatchers + 1u);
			}
		}
	}
	KYTY_CLASS_NO_COPY(WatcherWarnings);

	void Note(uint64_t page, const PageWatcherCounts& counts, PageWatcher watcher) noexcept {
		NoteWriteWatcherPeak(page, counts.total);
		for (size_t level = 0; level < WarnLevels; level++) {
			if (counts.total == PageManager::WarnWriteWatchers[level] &&
			    !g_write_watcher_warned[level].exchange(true, std::memory_order_relaxed)) {
				m_warnings[level] = {page, counts, watcher};
			}
		}
	}

private:
	struct Warning {
		uint64_t          page = 0;
		PageWatcherCounts counts;
		PageWatcher       watcher = PageWatcher::MemoryTracker;
	};
	std::array<Warning, WarnLevels> m_warnings {};
};

void ValidateRange(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		Fatal("invalid range vaddr=0x%016" PRIx64 ", size=0x%016" PRIx64, vaddr, size);
	}
}

} // namespace

struct PageManager::Impl {
	struct PageState {
		uint16_t write_watchers  = 0;
		uint16_t access_watchers = 0;
		// Of write_watchers; the memory tracker holds the rest.
		uint16_t image_watchers = 0;
		uint16_t heap_watchers  = 0;

		[[nodiscard]] PageWatcherCounts WriteCounts() const noexcept {
			return {write_watchers, image_watchers, heap_watchers};
		}

		// Watchers of one owner never exceed the page's total, which is checked first. A
		// mismatched release only loses the split, never the total.
		void AddOwner(PageWatcher watcher, int delta) noexcept {
			uint16_t* count = nullptr;
			switch (watcher) {
				case PageWatcher::TextureImage: count = &image_watchers; break;
				case PageWatcher::ImageHeap: count = &heap_watchers; break;
				case PageWatcher::MemoryTracker: return;
			}
			if (delta > 0) {
				(*count)++;
			} else if (*count != 0) {
				(*count)--;
			}
		}

		[[nodiscard]] Common::VirtualMemory::Mode Perms() const noexcept {
			if (access_watchers != 0) {
				return Common::VirtualMemory::Mode::NoAccess;
			}
			if (write_watchers != 0) {
				return Common::VirtualMemory::Mode::Read;
			}
			return Common::VirtualMemory::Mode::ReadWrite;
		}

		template <int delta, bool is_read>
		uint32_t AddDelta(uint64_t address, PageWatcher watcher = PageWatcher::MemoryTracker) {
			static_assert(delta >= -1 && delta <= 1);
			if constexpr (is_read) {
				if constexpr (delta == 1) {
					if (access_watchers == MaxWatchers) {
						Fatal("read-watcher overflow at 0x%016" PRIx64, address);
					}
					return ++access_watchers;
				} else if constexpr (delta == -1) {
					if (access_watchers == 0) {
						Fatal("read-watcher underflow at 0x%016" PRIx64, address);
					}
					return --access_watchers;
				} else {
					return access_watchers;
				}
			} else {
				if constexpr (delta == 1) {
					if (write_watchers == MaxWatchers) {
						const auto counts = WriteCounts();
						Fatal("write-watcher overflow at 0x%016" PRIx64
						      " (%u watchers: %u texture cache images, %u image heap, %u memory "
						      "tracker; adding: %s)",
						      address, counts.total, counts.texture_image, counts.image_heap,
						      counts.MemoryTracker(), PageWatcherName(watcher));
					}
					AddOwner(watcher, 1);
					return ++write_watchers;
				} else if constexpr (delta == -1) {
					if (write_watchers == 0) {
						Fatal("write-watcher underflow at 0x%016" PRIx64, address);
					}
					AddOwner(watcher, -1);
					return --write_watchers;
				} else {
					return write_watchers;
				}
			}
		}
	};
	static_assert(sizeof(PageState) == 8 && MaxWatchers == UINT16_MAX);

	struct Region {
		std::atomic_flag                    lock = ATOMIC_FLAG_INIT;
		std::array<PageState, REGION_PAGES> pages;
	};

	Impl() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		SYSTEM_INFO info {};
		GetSystemInfo(&info);
		if (info.dwPageSize != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32,
			      static_cast<uint32_t>(info.dwPageSize));
		}
#elif defined(__APPLE__)
		// Under Rosetta the host page size is 4 KB, matching TRACKER_PAGE_SIZE.
		if (static_cast<uint64_t>(getpagesize()) != PAGE_SIZE) {
			Fatal("unsupported host page size 0x%08" PRIx32, static_cast<uint32_t>(getpagesize()));
		}
#else
		const auto host_page_size = ::sysconf(_SC_PAGESIZE);
		if (host_page_size < 0 || static_cast<uint64_t>(host_page_size) != PAGE_SIZE) {
			Fatal("unsupported host page size %ld", static_cast<long>(host_page_size));
		}
#endif
		regions = std::make_unique<std::atomic<Region*>[]>(REGION_COUNT);
	}

	~Impl() {
		for (const auto& region: region_storage) {
			SpinGuard lock(region->lock);
			for (auto& page: region->pages) {
				if (page.write_watchers != 0 || page.access_watchers != 0) {
					Fatal("destroyed with live page state");
				}
			}
		}
	}

	Region* FindRegion(uint64_t vaddr) const noexcept {
		return regions[vaddr / REGION_SIZE].load(std::memory_order_acquire);
	}

	Region* GetOrCreateRegion(uint64_t vaddr) {
		const auto index = vaddr / REGION_SIZE;
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		std::lock_guard lock(region_mutex);
		if (auto* region = regions[index].load(std::memory_order_acquire); region != nullptr) {
			return region;
		}
		auto  region = std::make_unique<Region>();
		auto* ptr    = region.get();
		region_storage.push_back(std::move(region));
		regions[index].store(ptr, std::memory_order_release);
		return ptr;
	}

	void Protect(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode) noexcept {
		if (!Libs::LibKernel::Memory::ProtectGuestHostMemory(vaddr, size, mode)) {
			Fatal("address-space protection failed at 0x%016" PRIx64 ", mode=0x%08" PRIx32, vaddr,
			      static_cast<uint32_t>(mode));
		}
	}

	template <bool track, bool is_read, bool masked>
	void UpdateRegionWatchers(Region& region, uint64_t base_addr, size_t first, size_t last,
	                          const RegionBits* mask    = nullptr,
	                          PageWatcher       watcher = PageWatcher::MemoryTracker) {
		// Declared before the lock, so that its warnings are logged after the lock is released.
		WatcherWarnings warnings;
		SpinGuard       lock(region.lock);
		auto      perms                 = region.pages[first].Perms();
		uint64_t  range_begin           = 0;
		uint64_t  range_bytes           = 0;
		uint64_t  potential_range_bytes = 0;

		const auto release_pending = [&] {
			if (range_bytes != 0) {
				Protect(base_addr + range_begin * PAGE_SIZE, range_bytes, perms);
				range_bytes           = 0;
				potential_range_bytes = 0;
			}
		};

		constexpr int delta = track ? 1 : -1;
		for (size_t page_index = first; page_index < last; page_index++) {
			auto&      page    = region.pages[page_index];
			const auto address = base_addr + page_index * PAGE_SIZE;
			const bool update  = !masked || mask->Get(page_index);

			const auto old_perms = page.Perms();
			const auto new_count = update ? page.AddDelta<delta, is_read>(address, watcher)
			                              : page.AddDelta<0, is_read>(address);
			const auto new_perms = page.Perms();

			if (new_perms != perms) [[unlikely]] {
				release_pending();
				perms = new_perms;
			} else if (range_bytes != 0) {
				potential_range_bytes += PAGE_SIZE;
			}

			if (!update) {
				continue;
			}
			if constexpr (track && !is_read) {
				if (new_count > (g_write_watcher_peak.load(std::memory_order_relaxed) >>
				                 PeakCountShift)) [[unlikely]] {
					warnings.Note(address, page.WriteCounts(), watcher);
				}
			}

			const bool watcher_edge = (track && new_count == 1) || (!track && new_count == 0);
			if (watcher_edge && old_perms != new_perms) {
				if (range_bytes == 0) {
					range_begin           = page_index;
					potential_range_bytes = PAGE_SIZE;
				}
				range_bytes = potential_range_bytes;
			}
		}

		release_pending();
	}

	template <bool track, bool is_read>
	void UpdatePageWatchers(uint64_t vaddr, uint64_t size, PageWatcher watcher) {
		ValidateRange(vaddr, size);
		const auto begin = Common::AlignDown(vaddr, PAGE_SIZE);
		const auto end   = Common::AlignUp(vaddr + size, PAGE_SIZE);
		for (auto chunk_begin = begin; chunk_begin < end;) {
			const auto chunk_end = std::min(end, Common::AlignUp(chunk_begin + 1, REGION_SIZE));
			const auto region_base = Common::AlignDown(chunk_begin, REGION_SIZE);
			auto*      region = track ? GetOrCreateRegion(chunk_begin) : FindRegion(chunk_begin);
			if (region == nullptr) {
				Fatal("untracking unknown page 0x%016" PRIx64, chunk_begin);
			}
			const auto first = static_cast<size_t>((chunk_begin - region_base) / PAGE_SIZE);
			const auto last  = static_cast<size_t>((chunk_end - region_base) / PAGE_SIZE);
			UpdateRegionWatchers<track, is_read, false>(*region, region_base, first, last, nullptr,
			                                            watcher);
			chunk_begin = chunk_end;
		}
	}

	std::unique_ptr<std::atomic<Region*>[]> regions;
	std::vector<std::unique_ptr<Region>>    region_storage;
	std::mutex                              region_mutex;
};

static_assert(std::atomic<void*>::is_always_lock_free);

PageManager::PageManager(): m_impl(std::make_unique<Impl>()) {}

PageManager::~PageManager() = default;

template <bool track, bool is_read>
void PageManager::UpdatePageWatchers(uint64_t vaddr, uint64_t size, PageWatcher watcher) {
	m_impl->UpdatePageWatchers<track, is_read>(vaddr, size, watcher);
}

template void PageManager::UpdatePageWatchers<true, true>(uint64_t, uint64_t, PageWatcher);
template void PageManager::UpdatePageWatchers<true, false>(uint64_t, uint64_t, PageWatcher);
template void PageManager::UpdatePageWatchers<false, true>(uint64_t, uint64_t, PageWatcher);
template void PageManager::UpdatePageWatchers<false, false>(uint64_t, uint64_t, PageWatcher);

template <bool track, bool is_read>
void PageManager::UpdatePageWatchersForRegion(uint64_t base_addr, RegionBits& mask) {
	const auto start_range = mask.FirstRange();
	const auto end_range   = mask.LastRange();
	const auto first       = start_range.first;
	const auto last        = end_range.second;
	if (start_range.second == end_range.second) {
		m_impl->UpdatePageWatchers<track, is_read>(
		    base_addr + first * PAGE_SIZE, (last - first) * PAGE_SIZE, PageWatcher::MemoryTracker);
		return;
	}

	auto* region = track ? m_impl->GetOrCreateRegion(base_addr) : m_impl->FindRegion(base_addr);
	if (region == nullptr) {
		Fatal("untracking unknown region 0x%016" PRIx64, base_addr);
	}
	m_impl->UpdateRegionWatchers<track, is_read, true>(*region, base_addr, first, last, &mask);
}

bool PageManager::TryWriteUnwatched(uint64_t vaddr, const void* data, uint64_t size) {
	return WithUnwatched(
	    vaddr, size, [&] { return Libs::LibKernel::Memory::TryWriteBacking(vaddr, data, size); });
}

bool PageManager::TryWriteUnwatchedWords(uint64_t vaddr, const uint64_t* words, uint32_t count,
                                         uint32_t stride) {
	if (count == 0 || stride < sizeof(uint64_t)) {
		return false;
	}
	const uint64_t size = uint64_t {count - 1u} * stride + sizeof(uint64_t);
	return WithUnwatched(vaddr, size, [&] {
		for (uint32_t i = 0; i < count; i++) {
			if (!Libs::LibKernel::Memory::TryWriteBacking(vaddr + uint64_t {i} * stride, &words[i],
			                                              sizeof(uint64_t))) {
				return false;
			}
		}
		return true;
	});
}

bool PageManager::IsUnwatched(uint64_t vaddr, uint64_t size) {
	return WithUnwatched(vaddr, size, [] { return true; });
}

PageWatcherPeak PageManager::WriteWatcherPeak() noexcept {
	const auto peak = g_write_watcher_peak.load(std::memory_order_relaxed);
	return {static_cast<uint32_t>(peak >> PeakCountShift), peak & ((1ull << PeakCountShift) - 1u)};
}

void PageManager::ResetWriteWatcherPeak() noexcept {
	g_write_watcher_peak.store(0, std::memory_order_relaxed);
	for (auto& warned: g_write_watcher_warned) {
		warned.store(false, std::memory_order_relaxed);
	}
}

PageWatcherCounts PageManager::WriteWatchers(uint64_t vaddr) {
	if (vaddr >= ADDRESS_SIZE) {
		return {};
	}
	auto* region = m_impl->FindRegion(vaddr);
	if (region == nullptr) {
		return {};
	}
	const auto page = static_cast<size_t>((vaddr % REGION_SIZE) / PAGE_SIZE);
	SpinGuard  lock(region->lock);
	return region->pages[page].WriteCounts();
}

const char* PageWatcherName(PageWatcher watcher) noexcept {
	switch (watcher) {
		case PageWatcher::MemoryTracker: return "memory tracker";
		case PageWatcher::TextureImage: return "texture cache image";
		case PageWatcher::ImageHeap: return "image heap";
	}
	return "unknown";
}

template <typename Action>
bool PageManager::WithUnwatched(uint64_t vaddr, uint64_t size, Action&& action) {
	if (!GuestRange {vaddr, size}.Valid() || vaddr >= ADDRESS_SIZE || size > ADDRESS_SIZE - vaddr) {
		return false;
	}
	const auto region_base = Common::AlignDown(vaddr, REGION_SIZE);
	if (vaddr + size > region_base + REGION_SIZE) {
		return false;
	}
	// Created when missing: a region created and watched after an unlocked check could
	// otherwise miss this write.
	auto&      region = *m_impl->GetOrCreateRegion(vaddr);
	const auto first  = static_cast<size_t>((vaddr - region_base) / PAGE_SIZE);
	const auto last   = static_cast<size_t>((vaddr + size - 1u - region_base) / PAGE_SIZE);
	SpinGuard  lock(region.lock);
	for (auto page = first; page <= last; page++) {
		if (region.pages[page].write_watchers != 0 || region.pages[page].access_watchers != 0) {
			return false;
		}
	}
	return action();
}

template void PageManager::UpdatePageWatchersForRegion<true, true>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<true, false>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<false, true>(uint64_t, RegionBits&);
template void PageManager::UpdatePageWatchersForRegion<false, false>(uint64_t, RegionBits&);

} // namespace Libs::Graphics
