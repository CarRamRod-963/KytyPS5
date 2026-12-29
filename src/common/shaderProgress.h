#ifndef KYTY_COMMON_SHADER_PROGRESS_H_
#define KYTY_COMMON_SHADER_PROGRESS_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

namespace Common {

// What the player is told about shaders built in the background: the system overlay and the
// window title show it while the builds run. The pipeline cache publishes its counts under its
// own lock (one writer at a time); readers only load atomics, so a frame never waits for it.
class ShaderProgress {
public:
	// Work that is over sooner than this is not worth a sign.
	static constexpr uint64_t ShowDelayNs = 2'000'000'000;
	// How long the sign says that the shaders are ready.
	static constexpr uint64_t ReadyNs = 2'000'000'000;
	// While the guest may still bring more work (SetOpenEnded), a pause this short is part of it.
	static constexpr uint64_t PauseNs = 3'000'000'000;
	// The amount of open-ended work counts as known once it has not grown for this long, or has
	// not started to grow.
	static constexpr uint64_t SettleNs      = 10'000'000'000;
	static constexpr uint64_t FirstGrowthNs = 60'000'000'000;
	// The sign is redrawn this often while the guest presents nothing.
	static constexpr uint64_t RefreshNs = 250'000'000;

	// How the player ends a wait (BeginWait).
	static constexpr const char* SkipHint =
	    "Press Enter, or Options on the controller, to play now";

	enum class Kind : uint8_t { None, Building, Ready };
	struct View {
		Kind     kind = Kind::None;
		uint64_t done = 0;
		// 0 while the amount of work is not known.
		uint64_t total = 0;
		// The game starts once the builds are done (BeginWait).
		bool waiting = false;

		bool operator==(const View&) const = default;
	};

	// The progress of this process.
	static ShaderProgress& Get() {
		static ShaderProgress progress;
		return progress;
	}

	static uint64_t NowNs() {
		return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                 std::chrono::steady_clock::now().time_since_epoch())
		                                 .count());
	}

	// The builds queued and finished so far; the work runs while they differ.
	void Publish(uint64_t queued, uint64_t finished, uint64_t now_ns) {
		const bool running = finished < queued;
		m_done.store(finished, std::memory_order_relaxed);
		m_total.store(queued, std::memory_order_relaxed);
		if (running == m_running.load(std::memory_order_relaxed)) {
			return;
		}
		if (running) {
			// Work that comes back while the sign is still up continues it.
			const auto idle = m_idle_ns.load(std::memory_order_relaxed);
			if (idle == 0 || Elapsed(now_ns, idle) >= Pause() + ReadyNs) {
				m_since_ns.store(now_ns, std::memory_order_relaxed);
			}
		} else {
			m_idle_ns.store(now_ns, std::memory_order_relaxed);
		}
		m_running.store(running, std::memory_order_release);
	}

	// Whether the guest may still add work (entries of a pipeline list wait for the shaders it
	// creates).
	void SetOpenEnded(bool open_ended, uint64_t now_ns) {
		m_growth_ns.store(now_ns, std::memory_order_relaxed);
		m_grew.store(false, std::memory_order_relaxed);
		m_open_ended.store(open_ended, std::memory_order_release);
	}
	// The guest added work.
	void NoteGrowth(uint64_t now_ns) {
		m_growth_ns.store(now_ns, std::memory_order_relaxed);
		m_grew.store(true, std::memory_order_relaxed);
	}

	// Whether builds next to the running game are shown (--no-shader-progress); a wait before the
	// game always is.
	void ShowBackground(bool show) { m_show_background.store(show, std::memory_order_relaxed); }

	// The game waits for the builds, from BeginWait until EndWait; the player may cut that short.
	void BeginWait() {
		m_skip.store(false, std::memory_order_relaxed);
		m_waiting.store(true, std::memory_order_release);
	}
	void               EndWait() { m_waiting.store(false, std::memory_order_release); }
	[[nodiscard]] bool Waiting() const { return m_waiting.load(std::memory_order_acquire); }
	void               RequestSkip() { m_skip.store(true, std::memory_order_release); }
	[[nodiscard]] bool SkipRequested() const { return m_skip.load(std::memory_order_acquire); }

	// What to show at now_ns.
	[[nodiscard]] View Shown(uint64_t now_ns) const {
		if (Waiting()) {
			auto view    = Counts(now_ns);
			view.waiting = true;
			// Nothing can add work before the guest runs.
			view.total = std::max(view.done, m_total.load(std::memory_order_relaxed));
			return view;
		}
		if (!m_show_background.load(std::memory_order_relaxed)) {
			return {};
		}
		const bool running = m_running.load(std::memory_order_acquire);
		const auto idle    = m_idle_ns.load(std::memory_order_relaxed);
		if (!running && idle == 0) {
			return {};
		}
		const auto end = running ? now_ns : idle;
		if (Elapsed(end, m_since_ns.load(std::memory_order_relaxed)) < ShowDelayNs) {
			return {};
		}
		const auto rest = running ? 0 : Elapsed(now_ns, idle);
		if (running || rest < Pause()) {
			return Counts(now_ns);
		}
		return rest < Pause() + ReadyNs ? View {.kind = Kind::Ready} : View {};
	}

	// The counts at now_ns without the delays of the sign.
	[[nodiscard]] View Counts(uint64_t now_ns) const {
		const auto done   = m_done.load(std::memory_order_relaxed);
		const auto total  = m_total.load(std::memory_order_relaxed);
		const auto settle = m_grew.load(std::memory_order_relaxed) ? SettleNs : FirstGrowthNs;
		const bool known  = !m_open_ended.load(std::memory_order_acquire) ||
		                    Elapsed(now_ns, m_growth_ns.load(std::memory_order_relaxed)) >= settle;
		// The two counts are not read as one.
		return {.kind = Kind::Building, .done = done, .total = known ? std::max(done, total) : 0};
	}

	// Changes when a sign that nothing else redraws is out of date; 0 without a sign.
	[[nodiscard]] uint64_t Revision(uint64_t now_ns) const {
		switch (Shown(now_ns).kind) {
			case Kind::None: break;
			case Kind::Building: return now_ns / RefreshNs + 2u;
			case Kind::Ready: return 1;
		}
		return 0;
	}

	[[nodiscard]] static std::string Text(const View& view) {
		switch (view.kind) {
			case Kind::None: break;
			case Kind::Building:
				if (view.total != 0) {
					return "Building shaders: " + Grouped(view.done) + " of " + Grouped(view.total);
				}
				return view.done != 0 ? "Building shaders: " + Grouped(view.done) + " so far"
				                      : "Building shaders";
			case Kind::Ready: return "Shaders ready";
		}
		return {};
	}
	// The filled part of the progress bar, or a negative number without a bar.
	[[nodiscard]] static float Fraction(const View& view) {
		if (view.kind != Kind::Building || view.total == 0) {
			return -1.0f;
		}
		return static_cast<float>(static_cast<double>(view.done) / static_cast<double>(view.total));
	}

private:
	static uint64_t Elapsed(uint64_t now_ns, uint64_t since_ns) {
		return now_ns > since_ns ? now_ns - since_ns : 0;
	}
	static std::string Grouped(uint64_t value) {
		auto text = std::to_string(value);
		for (auto at = static_cast<int64_t>(text.size()) - 3; at > 0; at -= 3) {
			text.insert(static_cast<size_t>(at), 1, ',');
		}
		return text;
	}
	[[nodiscard]] uint64_t Pause() const {
		return m_open_ended.load(std::memory_order_relaxed) ? PauseNs : 0;
	}

	std::atomic<uint64_t> m_done {0};
	std::atomic<uint64_t> m_total {0};
	std::atomic<bool>     m_running {false};
	std::atomic<bool>     m_open_ended {false};
	std::atomic<bool>     m_grew {false};
	std::atomic<bool>     m_show_background {true};
	std::atomic<bool>     m_waiting {false};
	std::atomic<bool>     m_skip {false};
	std::atomic<uint64_t> m_since_ns {0};
	std::atomic<uint64_t> m_idle_ns {0};
	std::atomic<uint64_t> m_growth_ns {0};
};

} // namespace Common

#endif // KYTY_COMMON_SHADER_PROGRESS_H_
