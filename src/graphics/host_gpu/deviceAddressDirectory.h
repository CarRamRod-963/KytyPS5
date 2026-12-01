#ifndef KYTY_GRAPHICS_HOST_GPU_DEVICE_ADDRESS_DIRECTORY_H_
#define KYTY_GRAPHICS_HOST_GPU_DEVICE_ADDRESS_DIRECTORY_H_

#include "graphics/host_gpu/deviceFault.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

// The device address ranges of the buffers the renderer holds, and of the buffers it destroyed
// last, so that a lost-device report can say what a faulting device address was. Vulkan-free.
namespace Libs::Graphics {

class DeviceAddressDirectory {
public:
	// Buffers kept at once; a buffer created while the directory is full is not listed (counted).
	static constexpr uint32_t Capacity = 1u << 16u;
	// The most recently destroyed buffers kept.
	static constexpr uint32_t DestroyedCapacity = 4096;
	static constexpr uint32_t NoHandle          = UINT32_MAX;
	// Matches listed per fault address.
	static constexpr size_t MaxMatches = 4;

	struct Entry {
		uint64_t base  = 0;
		uint64_t size  = 0;
		uint64_t guest = 0;
		// What the buffer is (a string with static storage), never null.
		const char* label = "";
		// The scheduler tick when the buffer was created, or destroyed for a destroyed one.
		uint64_t tick = 0;
	};

	struct Lookup {
		std::array<Entry, MaxMatches> containing {};
		size_t                        containing_count = 0;
		// The nearest live buffers wholly below and wholly above the range, when no live buffer
		// overlaps it (size 0 when there is none).
		Entry                         below;
		Entry                         above;
		std::array<Entry, MaxMatches> destroyed {};
		size_t                        destroyed_count = 0;
		// Live entries a writer was changing during the lookup (left out).
		size_t busy = 0;
	};

	DeviceAddressDirectory()
	    : m_slots(std::make_unique<Slot[]>(Capacity)),
	      m_destroyed(std::make_unique<Slot[]>(DestroyedCapacity)) {}

	// Lists a buffer. Returns the handle to pass to Remove, NoHandle when the directory is full
	// or the range is empty.
	uint32_t Add(uint64_t base, uint64_t size, uint64_t guest, const char* label, uint64_t tick) {
		if (size == 0) {
			return NoHandle;
		}
		std::scoped_lock lock(m_mutex);
		uint32_t         handle = NoHandle;
		if (!m_free.empty()) {
			handle = m_free.back();
			m_free.pop_back();
		} else if (m_used.load(std::memory_order_relaxed) < Capacity) {
			handle = m_used.load(std::memory_order_relaxed);
		} else {
			m_left_out.fetch_add(1, std::memory_order_relaxed);
			return NoHandle;
		}
		Write(m_slots[handle], {base, size, guest, Label(label), tick});
		if (handle >= m_used.load(std::memory_order_relaxed)) {
			m_used.store(handle + 1, std::memory_order_release);
		}
		return handle;
	}

	void SetLabel(uint32_t handle, const char* label) {
		if (handle >= Capacity) {
			return;
		}
		std::scoped_lock lock(m_mutex);
		auto             entry = Read(m_slots[handle]);
		entry.label            = Label(label);
		Write(m_slots[handle], entry);
	}

	// Moves a buffer to the destroyed ring, as destroyed at `tick`.
	void Remove(uint32_t handle, uint64_t tick) {
		if (handle >= Capacity) {
			return;
		}
		std::scoped_lock lock(m_mutex);
		auto             entry = Read(m_slots[handle]);
		Write(m_slots[handle], {});
		m_free.push_back(handle);
		entry.tick       = tick;
		const auto count = m_destroyed_count.load(std::memory_order_relaxed);
		Write(m_destroyed[count % DestroyedCapacity], entry);
		m_destroyed_count.store(count + 1, std::memory_order_release);
	}

	[[nodiscard]] uint64_t LeftOut() const noexcept {
		return m_left_out.load(std::memory_order_relaxed);
	}
	[[nodiscard]] uint64_t DestroyedCount() const noexcept {
		return m_destroyed_count.load(std::memory_order_acquire);
	}

	// What the directory knows about [begin, end). Takes no lock: safe at any point, including
	// while another thread adds or removes buffers (an entry caught being written is skipped and
	// counted in `busy`). Time is bounded by Capacity + DestroyedCapacity entries.
	[[nodiscard]] Lookup Find(uint64_t begin, uint64_t end) const {
		Lookup     out;
		const auto used = std::min(m_used.load(std::memory_order_acquire), Capacity);
		for (uint32_t index = 0; index < used; index++) {
			Entry entry;
			if (!TryRead(m_slots[index], entry)) {
				out.busy++;
				continue;
			}
			if (entry.size == 0) {
				continue;
			}
			const auto entry_end = entry.base + entry.size;
			if (entry.base < end && begin < entry_end) {
				if (out.containing_count < MaxMatches) {
					out.containing[out.containing_count] = entry;
				}
				out.containing_count++;
			} else if (entry_end <= begin) {
				if (out.below.size == 0 || entry_end > out.below.base + out.below.size) {
					out.below = entry;
				}
			} else if (out.above.size == 0 || entry.base < out.above.base) {
				out.above = entry;
			}
		}
		const auto count = m_destroyed_count.load(std::memory_order_acquire);
		const auto kept  = std::min<uint64_t>(count, DestroyedCapacity);
		for (uint64_t n = 0; n < kept && out.destroyed_count < MaxMatches; n++) {
			Entry entry;
			// Newest first.
			if (!TryRead(m_destroyed[(count - 1 - n) % DestroyedCapacity], entry) ||
			    entry.size == 0) {
				continue;
			}
			if (entry.base < end && begin < entry.base + entry.size) {
				out.destroyed[out.destroyed_count++] = entry;
			}
		}
		return out;
	}

	// One line per invalid-access fault address (read, write, execute) of a device fault record:
	// the buffers that hold it, or the nearest ones when none does, and the destroyed buffers that
	// held it, newest first. Lines end in a newline.
	[[nodiscard]] std::string
	DescribeFaults(std::span<const DeviceFault::AddressInfo> addresses) const {
		std::string out;
		bool        any = false;
		for (size_t i = 0; i < addresses.size(); i++) {
			const auto& a = addresses[i];
			if (a.type < 1 || a.type > 3) {
				continue;
			}
			any               = true;
			const bool ranged = a.precision > 1 && (a.precision & (a.precision - 1)) == 0;
			const auto begin  = ranged ? a.address & ~(a.precision - 1) : a.address;
			const auto end    = ranged ? begin + a.precision : a.address + 1;
			out += DescribeRange(i, begin, end, Find(begin, end));
		}
		if (any) {
			char line[200];
			std::snprintf(
			    line, sizeof(line),
			    "Device fault objects: buffers with a device address only (images are not "
			    "listed); %" PRIu64 " destroyed so far, %" PRIu64 " never listed\n",
			    DestroyedCount(), LeftOut());
			out += line;
		}
		return out;
	}

	[[nodiscard]] static std::string DescribeRange(size_t index, uint64_t begin, uint64_t end,
	                                               const Lookup& lookup) {
		std::string out;
		char        line[320];
		const auto  entry_text = [](const Entry& entry, const char* tick_name) {
			char text[200];
			if (entry.guest != 0) {
				std::snprintf(text, sizeof(text),
				              "%s 0x%016" PRIx64 "-0x%016" PRIx64 " (guest 0x%016" PRIx64
				              ", %s at tick %" PRIu64 ")",
				              entry.label, entry.base, entry.base + entry.size, entry.guest,
				              tick_name, entry.tick);
			} else {
				std::snprintf(text, sizeof(text),
				              "%s 0x%016" PRIx64 "-0x%016" PRIx64 " (%s at tick %" PRIu64 ")",
				              entry.label, entry.base, entry.base + entry.size, tick_name,
				              entry.tick);
			}
			return std::string(text);
		};
		if (lookup.containing_count != 0) {
			for (size_t i = 0; i < std::min(lookup.containing_count, MaxMatches); i++) {
				std::snprintf(line, sizeof(line), "Device fault address %zu is in %s\n", index,
				              entry_text(lookup.containing[i], "created").c_str());
				out += line;
			}
			if (lookup.containing_count > MaxMatches) {
				std::snprintf(line, sizeof(line),
				              "Device fault address %zu is in %zu more buffers not shown\n", index,
				              lookup.containing_count - MaxMatches);
				out += line;
			}
		} else {
			std::snprintf(line, sizeof(line),
			              "Device fault address %zu (0x%016" PRIx64 "-0x%016" PRIx64
			              ") is in no buffer we hold\n",
			              index, begin, end);
			out += line;
			if (lookup.below.size != 0) {
				std::snprintf(line, sizeof(line),
				              "Device fault address %zu nearest below: %s, 0x%" PRIx64
				              " bytes below\n",
				              index, entry_text(lookup.below, "created").c_str(),
				              begin - (lookup.below.base + lookup.below.size));
				out += line;
			}
			if (lookup.above.size != 0) {
				std::snprintf(
				    line, sizeof(line),
				    "Device fault address %zu nearest above: %s, 0x%" PRIx64 " bytes above\n",
				    index, entry_text(lookup.above, "created").c_str(), lookup.above.base - end);
				out += line;
			}
		}
		for (size_t i = 0; i < lookup.destroyed_count; i++) {
			std::snprintf(line, sizeof(line), "Device fault address %zu was in %s\n", index,
			              entry_text(lookup.destroyed[i], "destroyed").c_str());
			out += line;
		}
		if (lookup.busy != 0) {
			std::snprintf(
			    line, sizeof(line),
			    "Device fault address %zu: %zu buffers were being changed and are left out\n",
			    index, lookup.busy);
			out += line;
		}
		return out;
	}

private:
	// A sequence lock per entry: odd while written. One writer at a time (m_mutex).
	struct Slot {
		std::atomic<uint32_t>  sequence {0};
		std::atomic<uint64_t>  base {0};
		std::atomic<uint64_t>  size {0};
		std::atomic<uint64_t>  guest {0};
		std::atomic<uintptr_t> label {0};
		std::atomic<uint64_t>  tick {0};
	};

	static const char* Label(const char* label) { return label != nullptr ? label : "buffer"; }

	static void Write(Slot& slot, const Entry& entry) {
		slot.sequence.store(slot.sequence.load(std::memory_order_relaxed) + 1u,
		                    std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_release);
		slot.base.store(entry.base, std::memory_order_relaxed);
		slot.size.store(entry.size, std::memory_order_relaxed);
		slot.guest.store(entry.guest, std::memory_order_relaxed);
		slot.label.store(reinterpret_cast<uintptr_t>(entry.label), std::memory_order_relaxed);
		slot.tick.store(entry.tick, std::memory_order_relaxed);
		slot.sequence.store(slot.sequence.load(std::memory_order_relaxed) + 1u,
		                    std::memory_order_release);
	}

	// Under m_mutex only.
	static Entry Read(const Slot& slot) {
		Entry entry;
		TryRead(slot, entry);
		return entry;
	}

	static bool TryRead(const Slot& slot, Entry& entry) {
		const auto sequence = slot.sequence.load(std::memory_order_acquire);
		if ((sequence & 1u) != 0) {
			return false;
		}
		entry.base       = slot.base.load(std::memory_order_relaxed);
		entry.size       = slot.size.load(std::memory_order_relaxed);
		entry.guest      = slot.guest.load(std::memory_order_relaxed);
		const auto label = slot.label.load(std::memory_order_relaxed);
		entry.label      = label != 0 ? reinterpret_cast<const char*>(label) : "buffer";
		entry.tick       = slot.tick.load(std::memory_order_relaxed);
		std::atomic_thread_fence(std::memory_order_acquire);
		return slot.sequence.load(std::memory_order_relaxed) == sequence;
	}

	std::mutex              m_mutex;
	std::unique_ptr<Slot[]> m_slots;
	std::unique_ptr<Slot[]> m_destroyed;
	std::vector<uint32_t>   m_free;
	std::atomic<uint32_t>   m_used {0};
	std::atomic<uint64_t>   m_destroyed_count {0};
	std::atomic<uint64_t>   m_left_out {0};
};

} // namespace Libs::Graphics

#endif /* KYTY_GRAPHICS_HOST_GPU_DEVICE_ADDRESS_DIRECTORY_H_ */
