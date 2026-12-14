#ifndef KYTY_COMMON_DIAGNOSTIC_MARKER_H_
#define KYTY_COMMON_DIAGNOSTIC_MARKER_H_

#include <atomic>
#include <chrono>
#include <cstdint>

namespace Common {

// A marker key press (ScrollLock or F9 in the game window): numbered marks a player sets in the log
// while something looks wrong, and again when it looks right, so that the reports printed right
// after each mark can be compared. The window thread requests a mark, the GPU thread takes it
// once a frame.
class DiagnosticMarker {
public:
	// How long the window shows that a mark was taken.
	static constexpr uint64_t SignNs = 2'000'000'000;

	// The number of the new mark (1, 2, ...).
	static uint32_t Request() { return Request(NowNs()); }
	static uint32_t Request(uint64_t now_ns) {
		const auto number = s_count.fetch_add(1, std::memory_order_relaxed) + 1u;
		s_shown_since_ns.store(now_ns, std::memory_order_relaxed);
		s_shown.store(number, std::memory_order_release);
		s_pending.store(number, std::memory_order_release);
		return number;
	}

	// The mark to show on the screen at now_ns (the newest one, for SignNs after its key press),
	// or 0. A tester playing in fullscreen sees no log and no window title.
	static uint32_t Shown(uint64_t now_ns) {
		const auto number = s_shown.load(std::memory_order_acquire);
		if (number == 0) {
			return 0;
		}
		const auto since = s_shown_since_ns.load(std::memory_order_relaxed);
		return now_ns >= since && now_ns - since < SignNs ? number : 0;
	}

	static uint64_t NowNs() {
		return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                 std::chrono::steady_clock::now().time_since_epoch())
		                                 .count());
	}

	// The newest mark requested since the last call, or 0.
	static uint32_t TakePending() {
		if (s_pending.load(std::memory_order_relaxed) == 0) {
			return 0;
		}
		return s_pending.exchange(0, std::memory_order_acquire);
	}

private:
	static inline std::atomic<uint32_t> s_count {0};
	static inline std::atomic<uint32_t> s_pending {0};
	static inline std::atomic<uint32_t> s_shown {0};
	static inline std::atomic<uint64_t> s_shown_since_ns {0};
};

} // namespace Common

#endif // KYTY_COMMON_DIAGNOSTIC_MARKER_H_
