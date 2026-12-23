#include "common/hostException.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/bdaSyncQueue.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <semaphore>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach-o/dyld.h>
#include <csignal>
#include <limits.h>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#else
#include <csignal>
#include <map>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using Libs::Graphics::GuestRange;
using Libs::Graphics::MemoryTracker;
using Libs::Graphics::PageManager;
using Libs::Graphics::RangeSet;
using Libs::Graphics::TRACKER_ADDRESS_SIZE;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "MemoryTrackerTests: failed: %s\n", text);
    std::abort();
  }
}

#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
using DWORD = uint32_t;
constexpr uint32_t PAGE_NOACCESS = 1;
constexpr uint32_t PAGE_READONLY = 2;
constexpr uint32_t PAGE_READWRITE = 3;
constexpr uint32_t MEM_RESERVE = 0;
constexpr uint32_t MEM_COMMIT = 0;
constexpr uint32_t MEM_RELEASE = 0;

int ToHostProt(uint32_t protection) {
  switch (protection) {
  case PAGE_NOACCESS:
    return PROT_NONE;
  case PAGE_READONLY:
    return PROT_READ;
  default:
    return PROT_READ | PROT_WRITE;
  }
}

uint32_t Protection(const void *address) {
#if defined(__APPLE__)
  mach_vm_address_t region_address =
      reinterpret_cast<mach_vm_address_t>(address);
  mach_vm_size_t region_size = 0;
  vm_region_basic_info_data_64_t info{};
  mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
  mach_port_t object_name = MACH_PORT_NULL;
  Check(mach_vm_region(mach_task_self(), &region_address, &region_size,
                       VM_REGION_BASIC_INFO_64,
                       reinterpret_cast<vm_region_info_t>(&info), &info_count,
                       &object_name) == KERN_SUCCESS,
        "mach_vm_region failed");
  if (object_name != MACH_PORT_NULL) {
    mach_port_deallocate(mach_task_self(), object_name);
  }
  return (info.protection & VM_PROT_WRITE) != 0
             ? PAGE_READWRITE
             : (info.protection & VM_PROT_READ) != 0 ? PAGE_READONLY
                                                     : PAGE_NOACCESS;
#else
  const auto addr = reinterpret_cast<uintptr_t>(address);
  std::FILE *maps = std::fopen("/proc/self/maps", "r");
  Check(maps != nullptr, "open /proc/self/maps failed");
  char line[512];
  uint32_t result = 0;
  while (std::fgets(line, sizeof(line), maps) != nullptr) {
    unsigned long start = 0;
    unsigned long end = 0;
    char perms[8]{};
    if (std::sscanf(line, "%lx-%lx %7s", &start, &end, perms) != 3) {
      continue;
    }
    if (addr >= start && addr < end) {
      result = perms[1] == 'w'   ? PAGE_READWRITE
               : perms[0] == 'r' ? PAGE_READONLY
                                 : PAGE_NOACCESS;
      break;
    }
  }
  std::fclose(maps);
  return result;
#endif
}

std::map<void *, size_t> &AllocationSizes() {
  static std::map<void *, size_t> sizes;
  return sizes;
}

void *VirtualAlloc(void *address, size_t size, DWORD, uint32_t protection) {
#if defined(__APPLE__)
  mach_vm_address_t raw_address = reinterpret_cast<mach_vm_address_t>(address);
  const auto flags = address != nullptr ? VM_FLAGS_FIXED : VM_FLAGS_ANYWHERE;
  if (mach_vm_allocate(mach_task_self(), &raw_address, size, flags) !=
      KERN_SUCCESS) {
    return nullptr;
  }
  if (mach_vm_protect(mach_task_self(), raw_address, size, false,
                      static_cast<vm_prot_t>(ToHostProt(protection))) !=
      KERN_SUCCESS) {
    mach_vm_deallocate(mach_task_self(), raw_address, size);
    return nullptr;
  }
  void *raw = reinterpret_cast<void *>(raw_address);
  AllocationSizes()[raw] = size;
  return raw;
#else
  const int extra = address != nullptr ? MAP_FIXED_NOREPLACE : 0;
  void *raw = ::mmap(address, size, ToHostProt(protection),
                     MAP_PRIVATE | MAP_ANONYMOUS | extra, -1, 0);
  if (raw == MAP_FAILED) {
    return nullptr;
  }
  AllocationSizes()[raw] = size;
  return raw;
#endif
}

int VirtualFree(void *address, size_t, DWORD) {
  auto &sizes = AllocationSizes();
  auto it = sizes.find(address);
  if (it == sizes.end()) {
    return 0;
  }
#if defined(__APPLE__)
  const int ok = mach_vm_deallocate(mach_task_self(),
                                    reinterpret_cast<mach_vm_address_t>(address),
                                    it->second) == KERN_SUCCESS
                     ? 1
                     : 0;
#else
  const int ok = ::munmap(address, it->second) == 0 ? 1 : 0;
#endif
  sizes.erase(it);
  return ok;
}

int VirtualProtect(void *address, size_t size, uint32_t protection,
                   DWORD *old_protection) {
  if (old_protection != nullptr) {
    *old_protection = Protection(address);
  }
#if defined(__APPLE__)
  return mach_vm_protect(mach_task_self(),
                         reinterpret_cast<mach_vm_address_t>(address), size,
                         false, static_cast<vm_prot_t>(ToHostProt(protection))) ==
                 KERN_SUCCESS
             ? 1
             : 0;
#else
  return ::mprotect(address, size, ToHostProt(protection)) == 0 ? 1 : 0;
#endif
}
#else
uint32_t Protection(const void *address) {
  MEMORY_BASIC_INFORMATION info{};
  Check(VirtualQuery(address, &info, sizeof(info)) != 0, "VirtualQuery failed");
  return info.Protect;
}
#endif

bool IsWritable(const void *address) {
  return Protection(address) == PAGE_READWRITE;
}

uint64_t g_protection_calls = 0;

struct ProtectionCall {
  uint64_t address;
  uint64_t size;
  Common::VirtualMemory::Mode mode;
};

std::vector<ProtectionCall> g_protection_log;
std::mutex g_protection_log_mutex;

void ResetProtectionLog() {
  g_protection_calls = 0;
  g_protection_log.clear();
}

bool ProtectAddressSpace(uint64_t vaddr, uint64_t size,
                         Common::VirtualMemory::Mode mode) {
  uint32_t protection = PAGE_NOACCESS;
  if (mode == Common::VirtualMemory::Mode::Read) {
    protection = PAGE_READONLY;
  } else if (mode == Common::VirtualMemory::Mode::ReadWrite) {
    protection = PAGE_READWRITE;
  }
  DWORD old_protection = 0;
  {
    std::lock_guard lock(g_protection_log_mutex);
    g_protection_calls++;
    g_protection_log.push_back({vaddr, size, mode});
  }
  return VirtualProtect(reinterpret_cast<void *>(vaddr), size, protection,
                        &old_protection) != 0;
}

struct TrackerHarness {
  TrackerHarness() : tracker(page_manager) {}

  PageManager page_manager;
  MemoryTracker tracker;
};

uint8_t *AllocateFixedGuestRange(uint64_t size, uintptr_t offset) {
  // Keep the mapping inside the tracker's guest address space and preserve the
  // requested region alignment. A fixed address can be occupied by the host
  // process (notably by the macOS runner's ASLR layout).
  constexpr uintptr_t first_base = 0x0000000200000000ull;
  constexpr uintptr_t stride = 0x0000000100000000ull;
  for (uintptr_t attempt = 0; attempt < 256; attempt++) {
    auto *wanted = reinterpret_cast<void *>(first_base + offset + attempt * stride);
    auto *memory = static_cast<uint8_t *>(
        VirtualAlloc(wanted, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (memory == wanted) {
      return memory;
    }
    if (memory != nullptr) {
      Check(VirtualFree(memory, 0, MEM_RELEASE) != 0,
            "release unexpected fixed allocation failed");
    }
  }
  Check(false, "no free fixed guest address found");
  return nullptr;
}

uint8_t *Allocate(uint64_t pages) {
  const auto size = Libs::Graphics::TRACKER_PAGE_SIZE * pages;
  return AllocateFixedGuestRange(size, 0x10000);
}

void Release(uint8_t *memory) {
  Check(VirtualFree(memory, 0, MEM_RELEASE) != 0, "VirtualFree failed");
}

void MarkGpuModified(MemoryTracker &tracker, uint64_t address, uint64_t size) {
  tracker.ForEachUploadRange(
      address, size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
}

void TestRangeSet() {
  RangeSet ranges;
  ranges.Add(0x1000, 0x80);
  ranges.Add(0x1080, 0x80);
  ranges.Add(0x1200, 0x40);
  // A covered range changes nothing; an adjacent or overlapping one merges.
  Check(!ranges.Add(0x1010, 0x20) && !ranges.Add(0x1000, 0x100) &&
            !ranges.Add(0x1200, 0x40) && ranges.Add(0x1240, 0x10) &&
            ranges.Contains(0x1200, 0x50) && !ranges.Add(0x1248, 0x8),
        "range set reported the wrong change for an added range");
  ranges.Subtract(0x1240, 0x10);
  Check(ranges.Contains(0x1010, 0xe0) && !ranges.Contains(0x1010, 0x200),
        "range set containment did not require full coverage");
  Check(ranges.Intersects(0x0fff, 2) && ranges.Intersects(0x11ff, 2) &&
            !ranges.Intersects(0x1100, 0x100) &&
            !ranges.Intersects(0x1240, 1),
        "range set intersection did not preserve half-open boundaries");
  std::vector<std::pair<uint64_t, uint64_t>> intersections;
  ranges.ForEachInRange(0x1070, 0x1b0, [&](uint64_t start, uint64_t end) {
    intersections.emplace_back(start, end);
  });
  Check(intersections.size() == 2 && intersections[0].first == 0x1070 &&
            intersections[0].second == 0x1100 &&
            intersections[1].first == 0x1200 && intersections[1].second == 0x1220,
        "range set did not merge and intersect exact byte ranges");
  ranges.Subtract(0x1040, 0x1e0);
  intersections.clear();
  ranges.ForEachInRange(0x1000, 0x300, [&](uint64_t start, uint64_t end) {
    intersections.emplace_back(start, end);
  });
  Check(intersections.size() == 2 && intersections[0].first == 0x1000 &&
            intersections[0].second == 0x1040 &&
            intersections[1].first == 0x1220 && intersections[1].second == 0x1240,
        "range set subtraction did not preserve both exact tails");
}

std::vector<std::pair<uint64_t, uint64_t>> Ranges(const RangeSet &ranges) {
  std::vector<std::pair<uint64_t, uint64_t>> result;
  ranges.ForEach(
      [&](uint64_t begin, uint64_t end) { result.emplace_back(begin, end); });
  return result;
}

std::vector<std::pair<uint64_t, uint64_t>>
Take(Libs::Graphics::BdaSyncQueue &queue) {
  Libs::Graphics::BdaSyncDue due;
  queue.Take(due);
  std::vector<std::pair<uint64_t, uint64_t>> result;
  due.ForEach(
      [&](uint64_t begin, uint64_t end) { result.emplace_back(begin, end); });
  return result;
}

// A small deterministic generator for the model tests.
struct TestRandom {
  uint32_t state;
  uint32_t operator()() {
    state = state * 1664525u + 1013904223u;
    return state >> 8u;
  }
};

// ForEachUnion yields what Add-ing both sets into one would hold.
void TestRangeSetUnion() {
  using Ranges_t = std::vector<std::pair<uint64_t, uint64_t>>;
  TestRandom random{0x2468ace0u};
  for (int round = 0; round < 2000; round++) {
    RangeSet a;
    RangeSet b;
    RangeSet merged;
    const auto count = random() % 12u;
    for (uint32_t i = 0; i < count; i++) {
      const uint64_t address = uint64_t{1 + random() % 64u} << 12u;
      const uint64_t size = uint64_t{1 + random() % 6u} << 12u;
      (random() % 2u == 0 ? a : b).Add(address, size);
      merged.Add(address, size);
    }
    Ranges_t unite;
    a.ForEachUnion(b, [&](uint64_t begin, uint64_t end) {
      unite.emplace_back(begin, end);
    });
    Check(unite == Ranges(merged),
          "a range-set union differs from the merged set");
    Ranges_t reversed;
    b.ForEachUnion(a, [&](uint64_t begin, uint64_t end) {
      reversed.emplace_back(begin, end);
    });
    Check(reversed == unite, "a range-set union depends on the operand order");
  }
}

// ForEachInRange with a cursor yields what it yields without one, whatever the
// order of the queries.
void TestRangeSetCursor() {
  using Ranges_t = std::vector<std::pair<uint64_t, uint64_t>>;
  TestRandom random{0x13579bdfu};
  for (int round = 0; round < 2000; round++) {
    RangeSet set;
    const auto count = random() % 12u;
    for (uint32_t i = 0; i < count; i++) {
      set.Add(uint64_t{1 + random() % 64u} << 12u,
              uint64_t{1 + random() % 6u} << 12u);
    }
    RangeSet::Cursor cursor;
    const bool ascending = round % 2 == 0;
    uint64_t address = 0x1000;
    for (int query = 0; query < 16; query++) {
      address = ascending ? address + (uint64_t{random() % 8u} << 12u)
                          : uint64_t{1 + random() % 72u} << 12u;
      const uint64_t size = uint64_t{1 + random() % 5u} << 12u;
      Ranges_t plain;
      set.ForEachInRange(address, size, [&](uint64_t begin, uint64_t end) {
        plain.emplace_back(begin, end);
      });
      Ranges_t cursored;
      set.ForEachInRange(address, size, cursor,
                         [&](uint64_t begin, uint64_t end) {
                           cursored.emplace_back(begin, end);
                         });
      Check(cursored == plain,
            "a range-set query with a cursor differs from one without");
    }
  }
}

// A set holds maximal ranges (touching ones merge): it contains a run of
// adjacent ranges exactly when it contains each of them (the color-metadata
// check asks once for the slices of a full-slice view).
void TestRangeSetContainsRun() {
  TestRandom random{0x0badf00du};
  for (int round = 0; round < 2000; round++) {
    RangeSet set;
    const auto count = random() % 16u;
    for (uint32_t i = 0; i < count; i++) {
      const uint64_t address = uint64_t{1 + random() % 64u} << 12u;
      const uint64_t size = uint64_t{1 + random() % 6u} << 12u;
      if (random() % 4u == 0) {
        set.Subtract(address, size);
      } else {
        set.Add(address, size);
      }
    }
    for (int query = 0; query < 16; query++) {
      const uint64_t slice = uint64_t{1 + random() % 4u} << 12u;
      const uint64_t base = uint64_t{1 + random() % 64u} << 12u;
      const uint32_t slices = 1 + random() % 8u;
      bool each = true;
      for (uint32_t i = 0; i < slices; i++) {
        each = each && set.Contains(base + slice * i, slice);
      }
      Check(set.Contains(base, slice * slices) == each,
            "a range set holds a run of ranges unlike each of its ranges");
    }
  }
}

void TestBdaSyncQueue() {
  using Ranges_t = std::vector<std::pair<uint64_t, uint64_t>>;
  Libs::Graphics::BdaSyncQueue queue;
  // Before the first synchronization everything is due.
  queue.Queue(0x1000, 0x1000, true);
  queue.Queue(0x8000, 0x1000, false);
  Check(Take(queue) == Ranges_t{{0x1000, 0x2000}, {0x8000, 0x9000}},
        "the first BDA synchronization did not take every queued range");
  Check(Take(queue).empty(), "a BDA synchronization took a range twice");

  // A guest store waits for the next ordering point; other writes are due at
  // once.
  queue.Queue(0x2000, 0x1000, true);
  queue.Queue(0x3000, 0x1000, false);
  Check(Take(queue) == Ranges_t{{0x3000, 0x4000}},
        "a guest store was synchronized before an ordering point");
  queue.Queue(0x2000, 0x2000, true);
  Check(Take(queue).empty(),
        "a guest store was synchronized before an ordering point");
  queue.NoteOrderingPoint();
  // A store queued after the point and before the synchronization rides along.
  queue.Queue(0x6000, 0x1000, true);
  queue.Queue(0x5000, 0x1000, false);
  Check(Take(queue) == Ranges_t{{0x2000, 0x4000}, {0x5000, 0x7000}},
        "an ordering point did not release the queued guest stores");
  // One synchronization per point: later stores wait for the next one.
  queue.Queue(0x2000, 0x1000, true);
  Check(Take(queue).empty(),
        "an ordering point released stores queued after its synchronization");
  queue.NoteOrderingPoint();
  queue.NoteOrderingPoint();
  Check(Take(queue) == Ranges_t{{0x2000, 0x3000}},
        "an ordering point did not release a store queued before it");
  Check(Take(queue).empty(), "repeated ordering points released a store twice");
}

// Take hands over the queued sets unmerged: a synchronization that walks
// their union takes exactly what merging both into one set under the lock
// took, and a due object reused (cleared) between Takes changes nothing.
void TestBdaSyncQueueModel() {
  using Ranges_t = std::vector<std::pair<uint64_t, uint64_t>>;
  // The queue before Take exchanged its sets: it merged them on Take.
  struct MergingQueue {
    RangeSet next_access;
    RangeSet at_ordering_point;
    bool ordering_point = true;
    Ranges_t Take() {
      RangeSet taken;
      next_access.ForEach(
          [&](uint64_t begin, uint64_t end) { taken.Add(begin, end - begin); });
      next_access.Clear();
      if (std::exchange(ordering_point, false)) {
        at_ordering_point.ForEach([&](uint64_t begin, uint64_t end) {
          taken.Add(begin, end - begin);
        });
        at_ordering_point.Clear();
      }
      return Ranges(taken);
    }
  };
  MergingQueue model;
  Libs::Graphics::BdaSyncQueue queue;
  Libs::Graphics::BdaSyncDue due;
  TestRandom random{0x12345678u};
  for (int i = 0; i < 20000; i++) {
    const auto op = random() % 8u;
    if (op < 4) {
      const uint64_t address = uint64_t{1 + random() % 64u} << 12u;
      const uint64_t size = uint64_t{1 + random() % 4u} << 12u;
      const bool at_point = op != 0;
      queue.Queue(address, size, at_point);
      (at_point ? model.at_ordering_point : model.next_access)
          .Add(address, size);
    } else if (op == 4) {
      queue.NoteOrderingPoint();
      model.ordering_point = true;
    } else {
      queue.Take(due);
      Ranges_t taken;
      due.ForEach([&](uint64_t begin, uint64_t end) {
        taken.emplace_back(begin, end);
      });
      due.Clear();
      Check(taken == model.Take(),
            "a BDA synchronization took other ranges than merging the queued "
            "sets on Take");
    }
  }

  // A thread queues under the owner's lock while the taking thread takes
  // under it and walks outside it: no range is lost or taken twice.
  Libs::Graphics::BdaSyncQueue shared;
  std::mutex mutex;
  std::atomic<bool> done{false};
  uint64_t taken_bytes = 0;
  RangeSet taken;
  std::thread producer([&] {
    for (uint64_t page = 1; page <= 4096; page++) {
      std::lock_guard lock(mutex);
      shared.Queue(page << 12u, 0x1000, (page & 1u) != 0);
    }
    done.store(true, std::memory_order_release);
  });
  const auto take = [&] {
    {
      std::lock_guard lock(mutex);
      shared.Take(due);
    }
    due.ForEach([&](uint64_t begin, uint64_t end) {
      taken_bytes += end - begin;
      taken.Add(begin, end - begin);
    });
    due.Clear();
  };
  for (uint32_t round = 0; !done.load(std::memory_order_acquire); round++) {
    if ((round & 3u) == 0) {
      shared.NoteOrderingPoint();
    }
    take();
  }
  producer.join();
  shared.NoteOrderingPoint();
  take();
  Check(Ranges(taken) == Ranges_t{{0x1000, uint64_t{4097} << 12u}} &&
            taken_bytes == uint64_t{4096} << 12u,
        "a range queued during exchanging Takes was lost or taken twice");
}

// Guest stores are kept by store epoch: an ordering point of a submission
// releases only the stores queued before the submission began its epoch; a
// point of every epoch (a wait) releases all of them.
void TestBdaSyncQueueEpochs() {
  using Ranges_t = std::vector<std::pair<uint64_t, uint64_t>>;
  Libs::Graphics::BdaSyncQueue queue;
  Check(Take(queue).empty(), "an empty BDA queue took a range");
  queue.Queue(0x1000, 0x1000, true);
  const uint64_t first = queue.BeginStoreEpoch();
  // Written after the submission: the guest prepares the next one.
  queue.Queue(0x3000, 0x1000, true);
  const uint64_t second = queue.BeginStoreEpoch();
  queue.Queue(0x5000, 0x1000, true);
  queue.Queue(0x8000, 0x1000, false);
  queue.NoteOrderingPoint(first);
  Check(Take(queue) == Ranges_t{{0x1000, 0x2000}, {0x8000, 0x9000}},
        "a submission's ordering point did not release exactly the stores "
        "queued before it");
  Check(Take(queue).empty(),
        "stores of later epochs were taken without an ordering point");
  // An older point releases nothing new; the next submission's point releases
  // the stores before it.
  queue.NoteOrderingPoint(first);
  Check(Take(queue).empty(), "a repeated ordering point released later stores");
  queue.NoteOrderingPoint(second);
  Check(Take(queue) == Ranges_t{{0x3000, 0x4000}},
        "the second submission's point did not release the store before it");
  // A store of an epoch an earlier take already passed is still released by
  // the next point that orders it.
  queue.Queue(0x2000, 0x1000, true);
  queue.NoteOrderingPoint();
  queue.Queue(0x6000, 0x1000, true);
  Check(Take(queue) == Ranges_t{{0x2000, 0x3000}, {0x5000, 0x7000}},
        "an ordering point of every epoch did not release every store");
  Check(Take(queue).empty(), "a store was taken twice");

  // Model: every store carries its epoch; a take releases the next-access
  // ranges and the stores of the epochs below the highest point since the
  // previous take.
  struct Model {
    RangeSet next_access;
    std::vector<std::pair<uint64_t, RangeSet>> stores;
    uint64_t epoch = 0;
    uint64_t ordered = UINT64_MAX;
    Ranges_t Take() {
      RangeSet taken;
      next_access.ForEach(
          [&](uint64_t begin, uint64_t end) { taken.Add(begin, end - begin); });
      next_access.Clear();
      for (auto it = stores.begin(); it != stores.end();) {
        if (it->first < ordered) {
          it->second.ForEach([&](uint64_t begin, uint64_t end) {
            taken.Add(begin, end - begin);
          });
          it = stores.erase(it);
        } else {
          ++it;
        }
      }
      ordered = 0;
      return Ranges(taken);
    }
  };
  Model model;
  Libs::Graphics::BdaSyncQueue checked;
  Libs::Graphics::BdaSyncDue due;
  std::vector<uint64_t> epochs{0};
  TestRandom random{0x9e3779b9u};
  for (int i = 0; i < 40000; i++) {
    const auto op = random() % 16u;
    if (op < 7) {
      const uint64_t address = uint64_t{1 + random() % 64u} << 12u;
      const uint64_t size = uint64_t{1 + random() % 4u} << 12u;
      const bool at_point = op != 0;
      checked.Queue(address, size, at_point);
      if (!at_point) {
        model.next_access.Add(address, size);
      } else {
        if (model.stores.empty() || model.stores.back().first != model.epoch) {
          model.stores.emplace_back(model.epoch, RangeSet{});
        }
        model.stores.back().second.Add(address, size);
      }
    } else if (op < 9) {
      const auto epoch = checked.BeginStoreEpoch();
      model.epoch++;
      Check(epoch == model.epoch, "store epochs are not consecutive");
      epochs.push_back(epoch);
    } else if (op < 11) {
      // A submission's first command: any epoch handed out so far.
      const auto epoch = epochs[random() % epochs.size()];
      checked.NoteOrderingPoint(epoch);
      model.ordered = std::max(model.ordered, epoch);
    } else if (op == 11) {
      checked.NoteOrderingPoint();
      model.ordered = UINT64_MAX;
    } else {
      checked.Take(due);
      Ranges_t taken;
      due.ForEach([&](uint64_t begin, uint64_t end) {
        taken.emplace_back(begin, end);
      });
      due.Clear();
      Check(taken == model.Take(),
            "a BDA synchronization took other ranges than the epoch model");
    }
  }
}

void TestGuestRange() {
  constexpr GuestRange empty{};
  constexpr GuestRange first_byte{1, 1};
  constexpr uint64_t extended_end = Libs::LibKernel::Memory::kExtendedMemoryBase +
                                    Libs::LibKernel::Memory::kExtendedMemorySize;
  constexpr GuestRange last_byte{extended_end - 1, 1};

  static_assert(empty.Empty() && !empty.Valid() && empty.ValidOrEmpty());
  static_assert(!first_byte.Empty() && first_byte.Valid() &&
                first_byte.ValidOrEmpty() && first_byte.End() == 2);
  static_assert(last_byte.Valid() && last_byte.End() == extended_end);

  Check(!GuestRange{0, 1}.Empty() && !GuestRange{0, 1}.ValidOrEmpty(),
        "zero-address nonempty guest range is rejected");
  Check(!GuestRange{1, 0}.Empty() && !GuestRange{1, 0}.ValidOrEmpty(),
        "nonzero-address empty guest range is rejected");
  Check(GuestRange{Libs::LibKernel::Memory::kExtendedMemoryBase, 1}.Valid() &&
            !GuestRange{Libs::Graphics::LOWER_ADDRESS_SIZE, 1}.Valid() &&
            !GuestRange{Libs::LibKernel::Memory::kExtendedMemoryBase - 1, 2}.Valid() &&
            !GuestRange{extended_end - 1, 2}.Valid(),
        "extended range and gap boundaries are enforced");
  Check(!GuestRange{TRACKER_ADDRESS_SIZE, 1}.Valid(),
        "first address beyond the guest range is rejected");
  Check(!GuestRange{TRACKER_ADDRESS_SIZE - 1, 2}.Valid(),
        "guest range crossing the address-space end is rejected");
  Check(!GuestRange{UINT64_MAX, 2}.Valid(), "wrapping guest range is rejected");
}

void TestQueriesDoNotRequireMappedOwnership() {
  constexpr uint64_t address = 0x0000000203000000ull;
  TrackerHarness harness;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  Check(harness.tracker.IsRegionCpuModified(address, page_size) &&
            !harness.tracker.IsRegionGpuModified(address, page_size),
        "unowned tracker range did not expose its initial CPU-dirty state");
}

void TestConcurrentRegionPublication() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  std::binary_semaphore start_first{0};
  std::binary_semaphore start_second{0};
  std::atomic_uint32_t cpu_dirty_results{0};
  std::jthread first([&] {
    start_first.acquire();
    if (tracker.IsRegionCpuModified(address, page_size)) {
      cpu_dirty_results.fetch_add(1, std::memory_order_relaxed);
    }
  });
  std::jthread second([&] {
    start_second.acquire();
    if (tracker.IsRegionCpuModified(address, page_size)) {
      cpu_dirty_results.fetch_add(1, std::memory_order_relaxed);
    }
  });
  start_first.release();
  start_second.release();
  first.join();
  second.join();

  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
  Check(cpu_dirty_results.load(std::memory_order_relaxed) == 2,
        "concurrent region publication lost initial CPU ownership");
}

void TestCpuDirtyUpload() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);
  Check(tracker.IsRegionCpuModified(address + 16, 32),
        "new region was not CPU dirty");

  uint32_t ranges = 0;
  bool uploaded = false;
  tracker.ForEachUploadRange(
      address + 16, 32, false,
      [&](uint64_t upload_address, uint64_t upload_size) noexcept {
        Check(upload_address == address && upload_size == page_size,
              "upload range was not page aligned");
        ranges++;
      },
      [&]() noexcept { uploaded = true; });
  Check(ranges == 1 && uploaded &&
            !tracker.IsRegionCpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "upload did not clear CPU dirty state and arm protection");

  tracker.MarkRegionAsCpuModified(address + 16, 32);
  Check(tracker.IsRegionCpuModified(address, page_size) && IsWritable(memory),
        "explicit CPU dirtiness did not release write protection");
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestCleanUploadPreservesOwnership() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(region_size * 2, region_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  tracker.ForEachUploadRange(address, region_size * 2, false,
                             [](uint64_t, uint64_t) noexcept {},
                             []() noexcept {});

  for (const auto start : {address + 63 * page_size,
                           address + region_size - page_size}) {
    const auto before = start - page_size;
    const auto after = start + 2 * page_size;
    tracker.MarkRegionAsCpuModified(before, page_size);
    tracker.MarkRegionAsCpuModified(after, page_size);
    uint32_t ranges = 0;
    uint32_t completions = 0;
    ResetProtectionLog();
    tracker.ForEachUploadRange(
        start, 2 * page_size, false,
        [&](uint64_t, uint64_t) noexcept { ranges++; },
        [&]() noexcept { completions++; });
    Check(ranges == 0 && completions == 1 && g_protection_calls == 0 &&
              !tracker.IsRegionCpuModified(start, 2 * page_size),
          "clean read-only upload changed dirty state or protection");

    tracker.ForEachUploadRange(
        start, 2 * page_size, true,
        [&](uint64_t, uint64_t) noexcept { ranges++; },
        [&]() noexcept { completions++; });
    Check(ranges == 0 && completions == 2 &&
              tracker.IsRegionGpuModified(start, page_size) &&
              tracker.IsRegionGpuModified(start + page_size, page_size) &&
              Protection(reinterpret_cast<void *>(start)) == PAGE_NOACCESS &&
              Protection(reinterpret_cast<void *>(start + page_size)) ==
                  PAGE_NOACCESS &&
              tracker.IsRegionCpuModified(before, page_size) &&
              tracker.IsRegionCpuModified(after, page_size) &&
              !tracker.IsRegionGpuModified(before, page_size) &&
              !tracker.IsRegionGpuModified(after, page_size) &&
              IsWritable(reinterpret_cast<void *>(before)) &&
              IsWritable(reinterpret_cast<void *>(after)),
          "clean written upload lost GPU ownership or changed dirty neighbors");
    tracker.UnmarkRegionAsGpuModified(start, 2 * page_size);
  }
  tracker.MarkRegionAsCpuModified(address, region_size * 2);
  Release(memory);
}

void BenchmarkCleanUploads() {
  constexpr uint64_t size = 256ull * 1024 * 1024;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(size, 0);
  const auto address = reinterpret_cast<uint64_t>(memory);
  tracker.ForEachUploadRange(address, size, false,
                             [](uint64_t, uint64_t) noexcept {},
                             []() noexcept {});
  std::puts("chunk_bytes,sweeps,calls,elapsed_ns,ns_per_sweep,ns_per_call");
  for (const uint64_t chunk : {size, Libs::Graphics::TRACKER_REGION_SIZE,
                               uint64_t{64 * 1024}}) {
    uint64_t ranges = 0;
    uint64_t completions = 0;
    uint64_t sweeps = 0;
    ResetProtectionLog();
    const auto start = std::chrono::steady_clock::now();
    std::chrono::nanoseconds elapsed{};
    do {
      for (uint64_t offset = 0; offset < size; offset += chunk) {
        tracker.ForEachUploadRange(
            address + offset, chunk, false,
            [&](uint64_t, uint64_t) noexcept { ranges++; },
            [&]() noexcept { completions++; });
      }
      sweeps++;
      elapsed = std::chrono::steady_clock::now() - start;
    } while (elapsed < std::chrono::milliseconds(250));
    Check(ranges == 0 && completions == sweeps * (size / chunk) &&
              g_protection_calls == 0,
          "clean upload benchmark changed ranges, completion, or protection");
    std::printf("%llu,%llu,%llu,%lld,%.2f,%.2f\n",
                static_cast<unsigned long long>(chunk),
                static_cast<unsigned long long>(sweeps),
                static_cast<unsigned long long>(completions),
                static_cast<long long>(elapsed.count()),
                static_cast<double>(elapsed.count()) / sweeps,
                static_cast<double>(elapsed.count()) / completions);
  }
  tracker.MarkRegionAsCpuModified(address, size);
  Release(memory);
}

void TestRangeInvalidation() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr uint64_t size = Libs::Graphics::TRACKER_REGION_SIZE * 2;
  auto *memory = AllocateFixedGuestRange(size, 0x1000000);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, size) && !IsWritable(memory),
        "range invalidation setup did not establish GPU ownership");
  uint32_t flushes = 0;
  tracker.InvalidateRegion(address + 16, size - 32, [&] {
    flushes++;
    tracker.ForEachDownloadRange<true>(address + 16, size - 32,
                                       [](uint64_t, uint64_t) noexcept {});
    tracker.MarkRegionAsCpuModified(address + 16, size - 32);
  });
  Check(flushes == 1 && !tracker.IsRegionGpuModified(address, size) &&
            tracker.IsRegionCpuModified(address, size) && IsWritable(memory) &&
            IsWritable(memory + size - 1),
        "range invalidation did not batch ownership transfer across regions");
  tracker.InvalidateRegion(address + 16, size - 32, [&] { flushes++; });
  Check(flushes == 1,
        "clean range invalidation unnecessarily requested a GPU flush");
  tracker.MarkRegionAsCpuModified(address, size);
  Release(memory);
}

void TestGpuReacquisitionAfterInvalidation() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionCpuModified(address, page_size),
        "reacquisition setup did not establish GPU ownership");

  uint32_t flushes = 0;
  uint32_t uploads = 0;
  std::binary_semaphore reacquire{0};
  std::binary_semaphore reacquired{0};
  std::jthread publisher([&] {
    reacquire.acquire();
    tracker.ForEachUploadRange(
        address + 16, 32, true,
        [&](uint64_t, uint64_t) noexcept { uploads++; }, []() noexcept {});
    reacquired.release();
  });
  tracker.InvalidateRegion(address + 16, 32, [&] {
    flushes++;
    tracker.ForEachDownloadRange<true>(address + 16, 32,
                                       [](uint64_t, uint64_t) noexcept {});
    tracker.MarkRegionAsCpuModified(address + 16, 32);
    reacquire.release();
    reacquired.acquire();
  });
  publisher.join();
  Check(flushes == 1 && uploads == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionCpuModified(address, page_size) &&
            !IsWritable(memory),
        "invalidation rejected a new generation of GPU ownership");

  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
}

void TestGpuDirtyBits() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, page_size) &&
            !tracker.IsRegionGpuModified(address + page_size, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "GPU dirty state escaped the requested range");
  // CPU-dirtying the next page does not conflict with the GPU-dirty one.
  tracker.MarkRegionAsCpuModified(address + page_size, page_size);
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  Check(!tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "GPU dirty state did not restore write-only tracking");
  // Nor does CPU-dirtying the previous page.
  MarkGpuModified(tracker, address + page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  tracker.UnmarkRegionAsGpuModified(address + page_size, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestPublishGpuModifiedHonoursAccept() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(tracker.IsRegionGpuModified(address, page_size),
        "publish test setup did not mark the page GPU-dirty");

  // A rejected publish (the GPU wrote the page again after the download) keeps
  // the dirty state and writes nothing.
  int writes = 0;
  tracker.PublishGpuModified(
      address, page_size * 2, [] { return false; },
      [&](uint64_t, uint64_t) noexcept { writes++; });
  Check(writes == 0 && tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "rejected publish changed the GPU dirty state");

  // An accepted publish reports exactly the dirty page and cleans it; the clean
  // page is skipped.
  uint64_t written_address = 0;
  uint64_t written_size = 0;
  uint32_t protection_at_write = 0;
  tracker.PublishGpuModified(
      address, page_size * 2, [] { return true; },
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        writes++;
        written_address = range_address;
        written_size = range_size;
        protection_at_write = Protection(memory);
      });
  Check(writes == 1 && written_address == address && written_size == page_size,
        "accepted publish did not report the dirty page once");
  // The page becomes readable only once its bytes are written: a guest read
  // while the publication writes them faults and waits.
  Check(protection_at_write == PAGE_NOACCESS,
        "publish made the page readable before writing its bytes");
  Check(!tracker.IsRegionGpuModified(address, page_size * 2) &&
            Protection(memory) == PAGE_READONLY,
        "accepted publish did not restore write-only tracking");
  tracker.MarkRegionAsCpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

// The page states a fault report reads without the lock, and the lock it may
// only try.
void TestDescribePagesUnlocked() {
  Libs::Graphics::TrackingSpinLock lock;
  Check(lock.try_lock(), "a free lock is taken");
  Check(!lock.try_lock(), "a held lock is not taken again");
  lock.unlock();
  Check(lock.try_lock(), "an unlocked lock is taken");
  lock.unlock();

  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  using Region = Libs::Graphics::RegionManager;
  auto *memory = Allocate(3);
  const auto address = reinterpret_cast<uint64_t>(memory);
  std::vector<std::pair<uint64_t, uint8_t>> pages;
  auto describe = [&] {
    pages.clear();
    tracker.DescribePagesUnlocked(
        address, page_size * 3,
        [&](uint64_t page, uint8_t state) { pages.emplace_back(page, state); });
  };
  tracker.ForEachUploadRange(
      address, page_size * 3, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  tracker.SetGpuModifiedReadable(address + page_size, page_size, true);
  tracker.UnmarkRegionAsGpuModified(address + 2 * page_size, page_size);
  describe();
  Check(pages.size() == 3 && pages[0].first == address &&
            pages[0].second == Region::PageGpuDirty &&
            pages[1].second ==
                (Region::PageGpuDirty | Region::PageStaleReadable) &&
            pages[2].second == 0,
        "GPU-dirty, stale-readable and synced pages are told apart");
  tracker.UnmarkRegionAsGpuModified(address, page_size * 3);
  tracker.MarkRegionAsCpuModified(address, page_size * 3);
  describe();
  Check(pages.size() == 3 && pages[2].second == Region::PageCpuDirty,
        "a page the CPU wrote is CPU-dirty again");
  Release(memory);
}

void TestGpuModifiedReadablePages() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);

  // A clean page is not kept readable: there is no pending write to wait for.
  tracker.SetGpuModifiedReadable(address, page_size, true);
  Check(!tracker.IsGpuModifiedReadable(address, page_size),
        "clean page became stale-readable");

  tracker.ForEachUploadRange(
      address, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  Check(Protection(memory) == PAGE_NOACCESS,
        "GPU dirty page was readable by default");

  // Readable while the pending write has not executed: reads pass, writes still
  // fault.
  tracker.SetGpuModifiedReadable(address, page_size, true);
  Check(tracker.IsGpuModifiedReadable(address, page_size) &&
            tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "stale-readable page did not become read-only");
  tracker.SetGpuModifiedReadable(address, page_size, false);
  Check(!tracker.IsGpuModifiedReadable(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "stale-readable page did not return to no-access");

  // Publishing the write clears the readable state with the dirty state.
  tracker.SetGpuModifiedReadable(address, page_size, true);
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  Check(!tracker.IsGpuModifiedReadable(address, page_size) &&
            !tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "unmark left the stale-readable state behind");
  tracker.MarkRegionAsCpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

// Keeping a caching page readable marks only its GPU-dirty tracker pages: a
// clean neighbour the GPU writes later must not be readable with old bytes.
void TestStaleReadableOnlyDirtyPages() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  constexpr auto caching_page = page_size * 4;
  auto *memory = Allocate(8);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto second = address + caching_page;
  const std::array<uint64_t, 1> pages{second};

  MarkGpuModified(tracker, address, page_size);
  MarkGpuModified(tracker, second, page_size);
  tracker.SetGpuModifiedReadable(address, caching_page, true);
  tracker.SetGpuModifiedReadable(pages, caching_page, true);
  for (const auto base : {address, second}) {
    Check(tracker.IsGpuModifiedReadable(base, page_size),
          "the dirty page of a caching page did not become readable");
    Check(!tracker.IsGpuModifiedReadable(base + page_size, page_size * 3),
          "a clean neighbour page took the readable mark");
    // A later GPU write of the neighbour: no download is recorded for it, so
    // it must fault.
    MarkGpuModified(tracker, base + page_size, page_size);
    Check(Protection(reinterpret_cast<void *>(base + page_size)) ==
              PAGE_NOACCESS,
          "a neighbour written later stayed readable with old bytes");
  }
  tracker.UnmarkRegionAsGpuModified(address, caching_page * 2);
  tracker.MarkRegionAsCpuModified(address, caching_page * 2);
  Release(memory);
}

// The page-list form gives each page exactly the single-page result (a clean
// page is never kept readable) and updates the protection once per region: the
// changed pages and an unchanged page between them that already has their
// protection go in one call.
void TestGpuModifiedReadablePageList() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(4);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const std::array<uint64_t, 4> pages{address, address + page_size,
                                      address + page_size * 2,
                                      address + page_size * 3};

  tracker.ForEachUploadRange(
      address, page_size * 2, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  tracker.ForEachUploadRange(
      pages[3], page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  tracker.ForEachUploadRange(
      pages[2], page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});

  ResetProtectionLog();
  tracker.SetGpuModifiedReadable(pages, page_size, true);
  Check(tracker.IsGpuModifiedReadable(pages[0], page_size) &&
            tracker.IsGpuModifiedReadable(pages[1], page_size) &&
            !tracker.IsGpuModifiedReadable(pages[2], page_size) &&
            tracker.IsGpuModifiedReadable(pages[3], page_size),
        "page list kept a clean page readable or missed a dirty one");
  Check(Protection(memory) == PAGE_READONLY &&
            Protection(memory + page_size * 2) == PAGE_READONLY &&
            Protection(memory + page_size * 3) == PAGE_READONLY &&
            g_protection_calls == 1,
        "page list did not update the protection with one call");

  ResetProtectionLog();
  tracker.SetGpuModifiedReadable(std::span{pages}.first(2), page_size, false);
  Check(!tracker.IsGpuModifiedReadable(pages[0], page_size * 2) &&
            tracker.IsGpuModifiedReadable(pages[3], page_size) &&
            Protection(memory) == PAGE_NOACCESS &&
            Protection(memory + page_size) == PAGE_NOACCESS &&
            g_protection_calls == 1,
        "page list did not return its dirty pages to no-access in one call");

  tracker.UnmarkRegionAsGpuModified(address, page_size * 4);
  tracker.MarkRegionAsCpuModified(address, page_size * 4);
  tracker.MarkRegionAsCpuModified(address, page_size * 4);
  Release(memory);
}

void TestExactDirtyIntervalsSharingTrackerPage() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  RangeSet exact_dirty;
  exact_dirty.Add(address + 64, 16);
  exact_dirty.Add(address + 192, 32);

  ResetProtectionLog();
  MarkGpuModified(tracker, address + 64, 16);
  MarkGpuModified(tracker, address + 192, 32);
  Check(g_protection_calls == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "disjoint byte dirtiness duplicated the page watcher");

  exact_dirty.Subtract(address + 64, 16);
  if (!exact_dirty.Intersects(address, page_size)) {
    tracker.UnmarkRegionAsGpuModified(address, page_size);
  }
  Check(g_protection_calls == 1 &&
            tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_NOACCESS,
        "draining one exact interval prematurely released its shared page");

  exact_dirty.Subtract(address + 192, 32);
  if (!exact_dirty.Intersects(address, page_size)) {
    tracker.UnmarkRegionAsGpuModified(address, page_size);
  }
  Check(g_protection_calls == 2 &&
            !tracker.IsRegionGpuModified(address, page_size) &&
            Protection(memory) == PAGE_READONLY,
        "draining the final exact interval did not release its tracker page");

  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
}

void TestGpuDownloadProtectionMirrors() {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(4);
  const auto address = reinterpret_cast<uint64_t>(memory);

  tracker.ForEachUploadRange(
      address, page_size * 4, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, address + 16, 32);
  MarkGpuModified(tracker, address + page_size * 2 + 16, 32);

  std::vector<std::pair<uint64_t, uint64_t>> visited;
  ResetProtectionLog();
  tracker.ForEachDownloadRange<false>(
      address, page_size * 3,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        visited.push_back({range_address, range_size});
      });
  Check(visited.size() == 2 && visited[0].first == address &&
            visited[0].second == page_size &&
            visited[1].first == address + page_size * 2 &&
            visited[1].second == page_size && g_protection_calls == 0 &&
            tracker.IsRegionGpuModified(address, page_size * 3),
        "non-clearing download changed protection or lost sparse ranges");

  visited.clear();
  bool protected_during_download = false;
  tracker.ForEachDownloadRange<true>(
      address + 16, 32,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        protected_during_download = Protection(memory) == PAGE_NOACCESS;
        visited.push_back({range_address, range_size});
      });
  Check(protected_during_download && visited.size() == 1 &&
            visited[0].first == address &&
            visited[0].second == page_size && g_protection_log.size() == 1 &&
            g_protection_log[0].address == address &&
            g_protection_log[0].size == page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
            !tracker.IsRegionGpuModified(address, page_size) &&
            tracker.IsRegionGpuModified(address + page_size * 2, page_size) &&
            Protection(memory) == PAGE_READONLY &&
            Protection(memory + page_size * 2) == PAGE_NOACCESS,
        "partial download did not preserve the CPU/GPU protection mirrors");

  visited.clear();
  ResetProtectionLog();
  tracker.ForEachDownloadRange<true>(
      address + 16, 32,
      [&](uint64_t range_address, uint64_t range_size) noexcept {
        visited.push_back({range_address, range_size});
      });
  Check(visited.empty() && g_protection_calls == 0 &&
            tracker.IsRegionGpuModified(address + page_size * 2, page_size),
        "idempotent partial download disturbed another GPU-owned page");

  tracker.UnmarkRegionAsGpuModified(address, page_size * 3);
  Check(!tracker.IsRegionGpuModified(address, page_size * 3) &&
            Protection(memory + page_size * 2) == PAGE_READONLY,
        "broad final unmark did not restore write-only tracking");
  ResetProtectionLog();
  tracker.MarkRegionAsCpuModified(address + 16, 32);
  Check(
      g_protection_log.size() == 1 && g_protection_log[0].address == address &&
          g_protection_log[0].size == page_size &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::ReadWrite &&
          IsWritable(memory) && !IsWritable(memory + page_size),
      "CPU-dirty transition did not release only its write watcher");

  tracker.MarkRegionAsCpuModified(address, page_size * 4);
  Release(memory);
}

void TestCrossRegionUpload() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = AllocateFixedGuestRange(region_size * 2, 0x10000);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto boundary = (address + region_size - 1) & ~(region_size - 1);
  for (const bool is_written : {false, true}) {
    TrackerHarness harness;
    auto &tracker = harness.tracker;
    uint32_t ranges = 0;
    tracker.ForEachUploadRange(
        boundary - page_size, page_size * 2, is_written,
        [&](uint64_t start, uint64_t size) noexcept {
          Check(start == boundary - page_size + ranges * page_size &&
                    size == page_size,
                "cold upload did not visit both region boundaries exactly");
          ranges++;
        },
        [&]() noexcept {
          Check(ranges == 2 &&
                    Protection(reinterpret_cast<void *>(boundary - page_size)) ==
                        PAGE_READONLY &&
                    Protection(reinterpret_cast<void *>(boundary)) == PAGE_READONLY,
                "cold upload completed before clearing and protecting both regions");
        });
    for (const auto page : {boundary - page_size, boundary}) {
      Check(!tracker.IsRegionCpuModified(page, page_size) &&
                tracker.IsRegionGpuModified(page, page_size) == is_written &&
                Protection(reinterpret_cast<void *>(page)) ==
                    (is_written ? PAGE_NOACCESS : PAGE_READONLY),
            "cross-region upload did not preserve final ownership and protection");
    }
    Check(IsWritable(reinterpret_cast<void *>(boundary - 2 * page_size)) &&
              IsWritable(reinterpret_cast<void *>(boundary + page_size)),
          "cross-region upload changed neighboring pages");
    tracker.UnmarkRegionAsGpuModified(boundary - page_size, 2 * page_size);
    tracker.MarkRegionAsCpuModified(address, region_size * 2);
  }
  Release(memory);
}

void TestConcurrentColdUploads() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = AllocateFixedGuestRange(region_size * 2, region_size);
  const auto address = reinterpret_cast<uint64_t>(memory);
  std::counting_semaphore<2> start{0};
  std::counting_semaphore<2> upload_entered{0};
  std::counting_semaphore<2> finish_upload{0};
  std::vector<std::jthread> workers;
  for (const auto page : {address, address + region_size}) {
    workers.emplace_back([&, page] {
      start.acquire();
      uint32_t ranges = 0;
      tracker.ForEachUploadRange(
          page, page_size, true,
          [&](uint64_t upload_address, uint64_t upload_size) noexcept {
            Check(upload_address == page && upload_size == page_size,
                  "concurrent cold upload lost its dirty page");
            ranges++;
          },
          [&]() noexcept {
            Check(ranges == 1, "concurrent cold upload skipped its dirty page");
            upload_entered.release();
            finish_upload.acquire();
          });
    });
  }
  start.release(2);
  const bool first_entered = upload_entered.try_acquire_for(std::chrono::seconds(5));
  const bool second_entered = upload_entered.try_acquire_for(std::chrono::seconds(5));
  finish_upload.release(2);
  for (auto &worker : workers) {
    worker.join();
  }
  Check(first_entered && second_entered,
        "cold writable uploads serialized disjoint regions");
  for (const auto page : {address, address + region_size}) {
    Check(!tracker.IsRegionCpuModified(page, page_size) &&
              tracker.IsRegionGpuModified(page, page_size) &&
              Protection(reinterpret_cast<void *>(page)) == PAGE_NOACCESS,
          "concurrent cold upload did not retain GPU ownership");
    tracker.UnmarkRegionAsGpuModified(page, page_size);
  }
  tracker.MarkRegionAsCpuModified(address, region_size * 2);
  Release(memory);
}

// Runs probe on a thread while an upload of the page at address is parked in
// its callback, holding that region's lock, and returns whether the probe
// finished within 5 s.
template <typename Probe>
bool RunDuringParkedUpload(MemoryTracker &tracker, uint64_t address,
                           Probe &&probe) {
  std::binary_semaphore upload_entered{0};
  std::binary_semaphore finish_upload{0};
  std::binary_semaphore probe_finished{0};
  std::jthread uploader([&] {
    tracker.ForEachUploadRange(
        address, Libs::Graphics::TRACKER_PAGE_SIZE, true,
        [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          upload_entered.release();
          finish_upload.acquire();
        });
  });
  upload_entered.acquire();
  std::jthread worker([&] {
    probe();
    probe_finished.release();
  });
  const bool finished = probe_finished.try_acquire_for(std::chrono::seconds(5));
  finish_upload.release();
  uploader.join();
  worker.join();
  return finished;
}

void TestUploadDoesNotSerializeDisjointRegion() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto second_region =
      (allocation_base & ~(region_size - 1)) + region_size;
  Check(second_region + page_size <= allocation_base + region_size * 2,
        "test allocation does not span two tracker regions");

  // Publish both managers before the concurrent section so this test measures
  // tracker access serialization rather than manager allocation.
  Check(tracker.IsRegionCpuModified(allocation_base, page_size) &&
            tracker.IsRegionCpuModified(second_region, page_size),
        "disjoint upload setup did not initialize both regions");

  const bool completed_while_upload_blocked =
      RunDuringParkedUpload(tracker, allocation_base, [&] {
        MarkGpuModified(tracker, second_region, page_size);
      });
  const bool second_marked =
      tracker.IsRegionGpuModified(second_region, page_size);

  tracker.UnmarkRegionAsGpuModified(allocation_base, page_size);
  tracker.UnmarkRegionAsGpuModified(second_region, page_size);
  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
  Check(completed_while_upload_blocked && second_marked,
        "upload callback serialized an unrelated tracker region");
}

void TestQueriesSkipRegionLock() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);

  bool cpu_modified = true;
  bool gpu_modified = true;
  // The upload holds the region lock until its writes are marked.
  const bool completed_while_upload_blocked =
      RunDuringParkedUpload(tracker, address, [&] {
        cpu_modified = tracker.IsRegionCpuModified(address, page_size);
        gpu_modified = tracker.IsRegionGpuModified(address, page_size);
        tracker.ForEachUploadRange(
            address, page_size, false, [](uint64_t, uint64_t) noexcept {},
            []() noexcept {});
      });

  const bool marked = tracker.IsRegionGpuModified(address, page_size);
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  Release(memory);
  Check(completed_while_upload_blocked && !cpu_modified && !gpu_modified &&
            marked,
        "dirty queries or a clean read-only upload waited for the region lock");
}

// Queries of the dirty state read it without the region lock: a query of a page
// in a region whose lock another thread holds (here across an upload callback)
// answers without waiting for it.
void TestQueryDoesNotWaitForRegionLock() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto second = address + page_size;
  Check(tracker.IsRegionCpuModified(second, page_size),
        "lock-free query setup did not initialize the region");

  std::binary_semaphore upload_entered{0};
  std::binary_semaphore finish_upload{0};
  std::binary_semaphore query_finished{0};
  std::atomic_bool cpu_result{false};
  std::atomic_bool gpu_result{true};
  std::jthread uploader([&] {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          upload_entered.release();
          // Bounded, so a query that waits for the lock fails the test
          // instead of hanging it.
          (void)finish_upload.try_acquire_for(std::chrono::seconds(5));
        });
  });
  upload_entered.acquire();
  std::jthread query([&] {
    cpu_result.store(tracker.IsRegionCpuModified(second, page_size),
                     std::memory_order_relaxed);
    gpu_result.store(tracker.IsRegionGpuModified(second, page_size),
                     std::memory_order_relaxed);
    query_finished.release();
  });
  const bool answered_while_locked =
      query_finished.try_acquire_for(std::chrono::seconds(4));
  finish_upload.release();
  uploader.join();
  query.join();

  Check(tracker.IsRegionGpuModified(address, page_size),
        "upload did not leave its page GPU-dirty");
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
  Check(answered_while_locked &&
            cpu_result.load(std::memory_order_relaxed) &&
            !gpu_result.load(std::memory_order_relaxed),
        "a dirty-state query waited for the region lock");
}

void TestDownloadDoesNotSerializeDisjointRegion() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto second_region =
      (allocation_base & ~(region_size - 1)) + region_size;
  Check(second_region + page_size <= allocation_base + region_size * 2,
        "test allocation does not span two tracker regions");

  tracker.ForEachUploadRange(
      allocation_base, page_size, true, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  tracker.ForEachUploadRange(
      second_region, page_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});

  std::binary_semaphore download_entered{0};
  std::binary_semaphore finish_download{0};
  std::binary_semaphore mutation_finished{0};
  std::jthread downloader([&] {
    tracker.ForEachDownloadRange<false>(
        allocation_base, second_region + page_size - allocation_base,
        [&](uint64_t address, uint64_t) noexcept {
          if (address == allocation_base) {
            download_entered.release();
            finish_download.acquire();
          }
        });
  });
  download_entered.acquire();
  std::jthread mutation([&] {
    MarkGpuModified(tracker, second_region, page_size);
    mutation_finished.release();
  });

  const bool completed_while_download_blocked =
      mutation_finished.try_acquire_for(std::chrono::seconds(5));
  finish_download.release();
  downloader.join();
  mutation.join();

  const bool both_gpu_owned =
      tracker.IsRegionGpuModified(allocation_base, page_size) &&
      tracker.IsRegionGpuModified(second_region, page_size);
  tracker.UnmarkRegionAsGpuModified(allocation_base, page_size);
  tracker.UnmarkRegionAsGpuModified(second_region, page_size);
  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
  Check(completed_while_download_blocked && both_gpu_owned,
        "download callback serialized an unrelated tracker region");
}

void TestGpuUnmarkUsesRegionMask() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size + page_size <=
            allocation_base + region_size * 2,
        "test allocation does not span two complete tracker regions");

  const auto sparse_begin = region_base + page_size;
  tracker.ForEachUploadRange(
      sparse_begin, page_size * 3, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, sparse_begin, page_size);
  MarkGpuModified(tracker, sparse_begin + page_size * 2, page_size);
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(sparse_begin, page_size * 3);
  Check(
      g_protection_calls == 1 && g_protection_log.size() == 1 &&
          g_protection_log[0].address == sparse_begin &&
          g_protection_log[0].size == page_size * 3 &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
          !tracker.IsRegionGpuModified(sparse_begin, page_size * 3) &&
          Protection(reinterpret_cast<void *>(sparse_begin)) == PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(sparse_begin + page_size)) ==
              PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(sparse_begin + page_size * 2)) ==
              PAGE_READONLY,
      "GPU unmark did not coalesce a sparse 4 MiB region mask");
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(sparse_begin, page_size * 3);
  Check(g_protection_calls == 0,
        "idempotent GPU unmark performed a protection call");

  const auto boundary = region_base + region_size;
  const auto cross_begin = boundary - page_size;
  tracker.ForEachUploadRange(
      cross_begin, page_size * 2, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, cross_begin, page_size * 2);
  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(cross_begin, page_size * 2);
  Check(g_protection_calls == 2 && g_protection_log.size() == 2 &&
            g_protection_log[0].address == cross_begin &&
            g_protection_log[0].size == page_size &&
            g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
            g_protection_log[1].address == boundary &&
            g_protection_log[1].size == page_size &&
            g_protection_log[1].mode == Common::VirtualMemory::Mode::Read &&
            !tracker.IsRegionGpuModified(cross_begin, page_size * 2),
        "cross-region GPU unmark did not use one update per 4 MiB region");

  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
}

void TestFullRegionGpuUnmarkBatching() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 2 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  Check(region_base + region_size <= allocation_base + region_size * 2,
        "test allocation does not contain a complete tracker region");

  tracker.ForEachUploadRange(
      region_base, region_size, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  MarkGpuModified(tracker, region_base, region_size);
  Check(tracker.IsRegionGpuModified(region_base, region_size) &&
            Protection(reinterpret_cast<void *>(region_base)) ==
                PAGE_NOACCESS &&
            Protection(reinterpret_cast<void *>(region_base + region_size -
                                                page_size)) == PAGE_NOACCESS,
        "full-region setup did not establish GPU read protection");

  ResetProtectionLog();
  tracker.UnmarkRegionAsGpuModified(region_base, region_size);
  Check(
      g_protection_log.size() == 1 &&
          g_protection_log[0].address == region_base &&
          g_protection_log[0].size == region_size &&
          g_protection_log[0].mode == Common::VirtualMemory::Mode::Read &&
          !tracker.IsRegionGpuModified(region_base, region_size) &&
          Protection(reinterpret_cast<void *>(region_base)) == PAGE_READONLY &&
          Protection(reinterpret_cast<void *>(region_base + region_size -
                                              page_size)) == PAGE_READONLY,
      "full-region GPU unmark did not use one exact 4 MiB protection request");

  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 2);
  Release(memory);
}

void TestCleanUploadDoesNotWaitForRegionLock() {
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(2);
  const auto address = reinterpret_cast<uint64_t>(memory);
  const auto second = address + page_size;
  tracker.ForEachUploadRange(second, page_size, false, [](uint64_t, uint64_t) noexcept {},
                             []() noexcept {});

  std::binary_semaphore upload_entered{0};
  std::binary_semaphore finish_upload{0};
  std::binary_semaphore clean_finished{0};
  std::atomic_uint32_t clean_ranges{0};
  std::jthread uploader([&] {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          upload_entered.release();
          (void)finish_upload.try_acquire_for(std::chrono::seconds(5));
        });
  });
  upload_entered.acquire();
  std::jthread clean([&] {
    tracker.ForEachUploadRange(
        second, page_size, false,
        [&](uint64_t, uint64_t) noexcept { clean_ranges.fetch_add(1); },
        []() noexcept {});
    clean_finished.release();
  });
  const bool finished_while_locked =
      clean_finished.try_acquire_for(std::chrono::seconds(4));
  finish_upload.release();
  uploader.join();
  clean.join();
  Check(finished_while_locked && clean_ranges.load() == 0,
        "an upload of clean pages waited for the region lock");

  // A dirty page still takes the lock and is uploaded.
  tracker.MarkRegionAsCpuModified(second, 1);
  uint32_t dirty_ranges = 0;
  tracker.ForEachUploadRange(
      second, page_size, false, [&](uint64_t, uint64_t) noexcept { dirty_ranges++; },
      []() noexcept {});
  Check(dirty_ranges == 1 && Protection(reinterpret_cast<void *>(second)) == PAGE_READONLY,
        "an upload of a dirty page after a clean one was not taken");
  tracker.UnmarkRegionAsGpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size);
  tracker.MarkRegionAsCpuModified(address, page_size * 2);
  Release(memory);
}

void TestBatchedUploadRanges() {
  constexpr auto region_size = Libs::Graphics::TRACKER_REGION_SIZE;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  auto *memory = Allocate(region_size * 3 / page_size);
  const auto allocation_base = reinterpret_cast<uint64_t>(memory);
  const auto region_base =
      (allocation_base + region_size - 1) & ~(region_size - 1);
  tracker.ForEachUploadRange(
      region_base, region_size * 2, false, [](uint64_t, uint64_t) noexcept {},
      []() noexcept {});
  const auto page = [&](uint64_t index) { return region_base + index * page_size; };
  const std::array<Libs::Graphics::GuestRange, 6> ranges{{
      {page(1), page_size},
      {page(5) + 8, 16},
      {page(9), page_size * 2},
      {page(20), page_size},
      {page(300), page_size},
      {page(1024 + 3), page_size},
  }};
  for (const auto index : {1, 5, 9, 10, 300, 1024 + 3}) {
    tracker.MarkRegionAsCpuModified(page(index), page_size);
  }
  Check(IsWritable(reinterpret_cast<void *>(page(5))) &&
            !IsWritable(reinterpret_cast<void *>(page(20))),
        "batched upload setup did not dirty its pages");

  ResetProtectionLog();
  std::vector<std::pair<size_t, Libs::Graphics::GuestRange>> taken;
  bool uploaded = false;
  tracker.ForEachUploadRanges(
      ranges,
      [&](size_t index, uint64_t address, uint64_t size) noexcept {
        taken.push_back({index, {address, size}});
      },
      [&]() noexcept {
        uploaded = true;
        for (const auto index : {1, 5, 9, 10, 300, 1024 + 3}) {
          Check(Protection(reinterpret_cast<void *>(page(index))) == PAGE_READONLY,
                "batched upload copied before protecting a taken page");
        }
      });
  const std::vector<std::pair<size_t, Libs::Graphics::GuestRange>> expected{
      {0, {page(1), page_size}},
      {1, {page(5), page_size}},
      {2, {page(9), page_size * 2}},
      {4, {page(300), page_size}},
      {5, {page(1024 + 3), page_size}},
  };
  Check(uploaded && taken == expected,
        "batched upload did not report each range's CPU-modified pages");
  // Pages 1..10 share one request with the clean pages between them; page 300 is too far from
  // them to stretch that request over.
  Check(g_protection_log.size() == 3 && g_protection_log[0].address == page(1) &&
            g_protection_log[0].size == page_size * 10 &&
            g_protection_log[1].address == page(300) &&
            g_protection_log[1].size == page_size &&
            g_protection_log[2].address == page(1024 + 3) &&
            g_protection_log[2].size == page_size,
        "batched upload did not protect each region's nearby pages with one request");
  for (const auto index : {1, 5, 9, 10, 300, 1024 + 3}) {
    Check(!tracker.IsRegionCpuModified(page(index), page_size),
          "batched upload left a taken page CPU dirty");
  }
  Check(IsWritable(reinterpret_cast<void *>(page(1024 + 4))) == false,
        "batched upload changed untaken state");

  tracker.MarkRegionAsCpuModified(page(5) + 3, 1);
  Check(IsWritable(reinterpret_cast<void *>(page(5))),
        "a write after a batched upload was not tracked again");
  tracker.MarkRegionAsCpuModified(allocation_base, region_size * 3);
  Release(memory);
}

[[noreturn]] void RunDeathCase(const char *name) {
  TrackerHarness harness;
  auto &tracker = harness.tracker;
  constexpr auto page_size = Libs::Graphics::TRACKER_PAGE_SIZE;
  auto *memory = Allocate(1);
  const auto address = reinterpret_cast<uint64_t>(memory);
  if (std::strcmp(name, "gpu-dirty-explicit-cpu") == 0) {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        []() noexcept {});
    tracker.MarkRegionAsCpuModified(address, page_size);
  } else if (std::strcmp(name, "reentrant-upload") == 0) {
    tracker.ForEachUploadRange(
        address, page_size, true, [](uint64_t, uint64_t) noexcept {},
        [&]() noexcept {
          tracker.MarkRegionAsCpuModified(address, page_size);
        });
  } else if (std::strcmp(name, "recursive-tracking-lock") == 0) {
    Libs::Graphics::TrackingSpinLock lock;
    lock.lock();
    lock.lock();
  } else if (std::strcmp(name, "non-owner-tracking-unlock") == 0) {
    Libs::Graphics::TrackingSpinLock lock;
    lock.lock();
    std::thread worker([&] { lock.unlock(); });
    worker.join();
  }
  std::_Exit(0x7f);
}

void CheckDeathCase(const char *name) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
  char path[MAX_PATH]{};
  Check(GetModuleFileNameA(nullptr, path, MAX_PATH) != 0,
        "GetModuleFileName failed");
  std::string command = std::string("\"") + path + "\" --death " + name;
  std::vector<char> mutable_command(command.begin(), command.end());
  mutable_command.push_back('\0');
  STARTUPINFOA startup{sizeof(startup)};
  PROCESS_INFORMATION process{};
  Check(CreateProcessA(nullptr, mutable_command.data(), nullptr, nullptr, FALSE,
                       CREATE_NO_WINDOW, nullptr, nullptr, &startup,
                       &process) != 0,
        "CreateProcess failed");
  Check(WaitForSingleObject(process.hProcess, 10000) == WAIT_OBJECT_0,
        "MemoryTracker death test timed out");
  DWORD exit_code = 0;
  Check(
      GetExitCodeProcess(process.hProcess, &exit_code) != 0 &&
          (exit_code == 321 || exit_code == EXCEPTION_NONCONTINUABLE_EXCEPTION),
      "MemoryTracker death path used the wrong exit");
  CloseHandle(process.hThread);
  CloseHandle(process.hProcess);
#else
#if defined(__APPLE__)
  std::vector<char> path(PATH_MAX);
  uint32_t path_size = static_cast<uint32_t>(path.size());
  if (_NSGetExecutablePath(path.data(), &path_size) != 0) {
    path.resize(path_size);
    Check(_NSGetExecutablePath(path.data(), &path_size) == 0,
          "_NSGetExecutablePath failed");
  }
#endif
  const pid_t pid = ::fork();
  Check(pid >= 0, "fork failed");
  if (pid == 0) {
#if defined(__APPLE__)
    ::execl(path.data(), "MemoryTrackerTests", "--death", name, nullptr);
#else
    ::execl("/proc/self/exe", "MemoryTrackerTests", "--death", name, nullptr);
#endif
    std::_Exit(0x7e);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid, "waitpid failed");
  const bool fatal_exit =
      WIFEXITED(status) && WEXITSTATUS(status) == (321 & 0xff);
  Check(fatal_exit || WIFSIGNALED(status),
        "MemoryTracker death path used the wrong exit");
#endif
}

void TestTrackingLockOwner() {
  Libs::Graphics::TrackingSpinLock lock;
  Check(!lock.HeldByCurrentThread(), "a free tracking lock named an owner");
  lock.lock();
  bool held_elsewhere = true;
  std::thread([&] { held_elsewhere = lock.HeldByCurrentThread(); }).join();
  Check(lock.HeldByCurrentThread() && !held_elsewhere,
        "a held tracking lock did not name only its owner");
  lock.unlock();
  Check(!lock.HeldByCurrentThread(), "a released tracking lock kept its owner");
}

void TestFatalPaths() {
  for (const char *name : {"gpu-dirty-explicit-cpu", "reentrant-upload",
                           "recursive-tracking-lock", "non-owner-tracking-unlock"}) {
    CheckDeathCase(name);
  }
}

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
void *g_fault_stack = nullptr;
constexpr size_t FAULT_STACK_SIZE = 64 * 1024;
volatile sig_atomic_t g_stack_faults = 0;

bool HandleStackFault(const Common::HostException::ExceptionInfo &info) {
  using namespace Common::HostException;
  stack_t active_stack{};
  const auto fault_address = reinterpret_cast<uintptr_t>(g_fault_stack) +
                             FAULT_STACK_SIZE - sizeof(uintptr_t);
  if (info.type != ExceptionType::AccessViolation ||
      info.access_violation_type != AccessViolationType::Write ||
      info.access_violation_vaddr != fault_address ||
      ::sigaltstack(nullptr, &active_stack) != 0 ||
      (active_stack.ss_flags & SS_ONSTACK) == 0) {
    std::_Exit(1);
  }
  g_stack_faults = 1;
  return ::mprotect(g_fault_stack, FAULT_STACK_SIZE,
                    PROT_READ | PROT_WRITE) == 0;
}

// A stack write must fault before any signal frame can use the protected stack.
__attribute__((naked)) void WriteProtectedStack(void *) {
  asm volatile("mov %rsp, %rax\n"
               "mov %rdi, %rsp\n"
               "push %rax\n"
               "pop %rsp\n"
               "ret\n");
}

void TestFaultOnProtectedStack() {
  const pid_t pid = ::fork();
  Check(pid >= 0, "stack fault fork failed");
  if (pid == 0) {
    std::thread worker([] {
      Check(Common::HostException::InitializeThreadSignalStack(),
            "initialize thread signal stack failed");
      Check(Common::HostException::InstallHandler(HandleStackFault),
            "install stack fault handler failed");
      g_fault_stack = ::mmap(nullptr, FAULT_STACK_SIZE, PROT_READ,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      Check(g_fault_stack != MAP_FAILED, "allocate protected stack failed");
      WriteProtectedStack(static_cast<char *>(g_fault_stack) + FAULT_STACK_SIZE);
      Check(g_stack_faults == 1, "protected stack write did not resume");
      struct sigaction action{};
      Check(::sigaction(SIGSEGV, nullptr, &action) == 0 &&
                action.sa_handler != SIG_DFL,
            "stack fault reset the process handler");
      Check(::munmap(g_fault_stack, FAULT_STACK_SIZE) == 0,
            "release protected stack failed");
    });
    worker.join();
    std::_Exit(0);
  }
  int status = 0;
  Check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0,
        "fault on a protected stack did not recover");
}
#endif

} // namespace

namespace Libs::LibKernel::Memory {

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size,
                            Common::VirtualMemory::Mode mode) {
  return ProtectAddressSpace(vaddr, size, mode);
}

bool TryWriteBacking(uint64_t vaddr, const void *data, uint64_t size) {
  std::memcpy(reinterpret_cast<void *>(vaddr), data, size);
  return true;
}

} // namespace Libs::LibKernel::Memory

int main(int argc, char **argv) {
  if (argc == 3 && std::strcmp(argv[1], "--death") == 0) {
    RunDeathCase(argv[2]);
  }
  if (argc == 2 && std::strcmp(argv[1], "--benchmark-clean-upload") == 0) {
    BenchmarkCleanUploads();
    return 0;
  }
  TestGuestRange();
  TestRangeSet();
  TestRangeSetUnion();
  TestRangeSetCursor();
  TestRangeSetContainsRun();
  TestBdaSyncQueue();
  TestBdaSyncQueueModel();
  TestBdaSyncQueueEpochs();
  TestQueriesDoNotRequireMappedOwnership();
  TestConcurrentRegionPublication();
  TestCpuDirtyUpload();
  TestCleanUploadPreservesOwnership();
  TestRangeInvalidation();
  TestGpuReacquisitionAfterInvalidation();
  TestGpuDirtyBits();
  TestPublishGpuModifiedHonoursAccept();
  TestGpuModifiedReadablePages();
  TestDescribePagesUnlocked();
  TestGpuModifiedReadablePageList();
  TestStaleReadableOnlyDirtyPages();
  TestExactDirtyIntervalsSharingTrackerPage();
  TestGpuDownloadProtectionMirrors();
  TestCrossRegionUpload();
  TestBatchedUploadRanges();
  TestCleanUploadDoesNotWaitForRegionLock();
  TestConcurrentColdUploads();
  TestUploadDoesNotSerializeDisjointRegion();
  TestQueriesSkipRegionLock();
  TestDownloadDoesNotSerializeDisjointRegion();
  TestQueryDoesNotWaitForRegionLock();
  TestGpuUnmarkUsesRegionMask();
  TestFullRegionGpuUnmarkBatching();
  TestTrackingLockOwner();
  TestFatalPaths();
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
  TestFaultOnProtectedStack();
#endif
  std::puts("MemoryTrackerTests: all cases passed");
  return 0;
}
