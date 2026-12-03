#include "graphics/host_gpu/renderer/cache/inPlaceReadbacks.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using Config::InPlaceReadbacks;
using Libs::Graphics::InPlaceReadbacks::Decide;
using Libs::Graphics::InPlaceReadbacks::Sample;

constexpr uint64_t KiB = 1024;
constexpr uint64_t Limit = 512 * KiB;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "InPlaceReadbacksTests: failed: %s\n", text);
    std::abort();
  }
}

// Reads at `mbps` MB/s against GPU copies of `copy_us` us plus `copy_mbps`.
std::vector<Sample> Host(double mbps, double copy_us, double copy_mbps) {
  std::vector<Sample> samples;
  for (const uint64_t bytes : {4 * KiB, 16 * KiB, 64 * KiB, 256 * KiB, Limit}) {
    samples.push_back(
        {bytes, static_cast<int64_t>(static_cast<double>(bytes) * 1e3 / mbps),
         static_cast<int64_t>(copy_us * 1e3 +
                              static_cast<double>(bytes) * 1e3 / copy_mbps)});
  }
  return samples;
}

void TestModes() {
  const auto fast = Host(1500, 60, 10000);
  Check(Decide(InPlaceReadbacks::Off, fast, Limit).max_bytes == 0,
        "off never reads in place");
  const auto slow = Host(19, 60, 10000);
  Check(Decide(InPlaceReadbacks::On, slow, Limit).max_bytes == Limit,
        "on reads in place however slow");
  Check(Decide(InPlaceReadbacks::Auto, {}, Limit).max_bytes == 0,
        "auto without a measurement reads nothing in place");
}

void TestAuto() {
  // Faster than a copy at every size: the limit.
  Check(
      Decide(InPlaceReadbacks::Auto, Host(20000, 60, 10000), Limit).max_bytes ==
          Limit,
      "fast reads stay in place up to the limit");
  // 19 MB/s: 4 KiB alone takes 216 us, more than a 60 us copy: off.
  const auto slow = Decide(InPlaceReadbacks::Auto, Host(19, 60, 10000), Limit);
  Check(slow.max_bytes == 0, "19 MB/s reads are never in place");
  // 1.5 GB/s against 60 us + 10 GB/s copies: the lines cross at
  // 60 us / (1/1500 - 1/10000) us per byte... ~105.9 KB, between 64 and 256
  // KiB.
  const auto mid = Decide(InPlaceReadbacks::Auto, Host(1500, 60, 10000), Limit);
  const double exact = 60e-6 / (1.0 / 1500e6 - 1.0 / 10000e6);
  Check(mid.max_bytes > 64 * KiB && mid.max_bytes < 256 * KiB,
        "the crossing lies between the samples around it");
  Check(static_cast<double>(mid.max_bytes) > exact * 0.97 &&
            static_cast<double>(mid.max_bytes) < exact * 1.03,
        "linear costs cross where the model says");
  // A limit below the crossing caps it.
  Check(Decide(InPlaceReadbacks::Auto, Host(1500, 60, 10000), 64 * KiB)
                .max_bytes == 64 * KiB,
        "the limit caps the crossing");
}

// A probe whose sizes from `from` on were met by a slow window: every
// repetition of those sizes took `factor` times as long, reads and copies
// alike.
std::vector<Sample> SlowWindow(std::vector<Sample> samples, uint64_t from,
                               int64_t factor) {
  for (auto &sample : samples) {
    if (sample.bytes >= from) {
      sample.in_place_ns *= factor;
      sample.copy_ns *= factor;
    }
  }
  return samples;
}

void TestCombine() {
  const auto clean = Host(1500, 60, 10000);
  const double exact = 60e-6 / (1.0 / 1500e6 - 1.0 / 10000e6);
  const auto near_exact = [&](uint64_t bytes) {
    return static_cast<double>(bytes) > exact * 0.97 &&
           static_cast<double>(bytes) < exact * 1.03;
  };
  // A window that slowed only the reads of 16 KiB and 64 KiB (a few ms): one
  // probe alone caps between 4 and 16 KiB, as two boots in 64 did.
  auto window = clean;
  window[1].in_place_ns *= 30;
  window[2].in_place_ns *= 30;
  const auto alone = Decide(InPlaceReadbacks::Auto, window, Limit);
  Check(alone.max_bytes < 16 * KiB, "a slow window lowers one probe's limit");
  Check(near_exact(
            Decide(InPlaceReadbacks::Auto,
                   Libs::Graphics::InPlaceReadbacks::Combine(window, clean),
                   Limit)
                .max_bytes),
        "a slow window in the first probe does not lower the combined limit");
  Check(near_exact(
            Decide(InPlaceReadbacks::Auto,
                   Libs::Graphics::InPlaceReadbacks::Combine(clean, window),
                   Limit)
                .max_bytes),
        "a slow window in the second probe does not lower the combined limit");
  // A window over the copies of the large sizes would raise one probe's limit;
  // combined, not.
  auto slow_copies = clean;
  slow_copies[3].copy_ns *= 20;
  slow_copies[4].copy_ns *= 20;
  Check(Decide(InPlaceReadbacks::Auto, slow_copies, Limit).max_bytes == Limit,
        "slow copies raise one probe's limit");
  Check(near_exact(Decide(InPlaceReadbacks::Auto,
                          Libs::Graphics::InPlaceReadbacks::Combine(slow_copies,
                                                                    clean),
                          Limit)
                       .max_bytes),
        "slow copies in one probe do not raise the combined limit");
  // Windows that met different sizes in the two probes cancel out.
  auto small_window = clean;
  small_window[0].in_place_ns *= 10;
  small_window[0].copy_ns *= 10;
  small_window[1].in_place_ns *= 10;
  small_window[1].copy_ns *= 10;
  Check(near_exact(Decide(InPlaceReadbacks::Auto,
                          Libs::Graphics::InPlaceReadbacks::Combine(
                              SlowWindow(clean, 64 * KiB, 10), small_window),
                          Limit)
                       .max_bytes),
        "windows over different sizes cancel out");

  // A slow BAR stays slow in both probes.
  Check(Decide(InPlaceReadbacks::Auto,
               Libs::Graphics::InPlaceReadbacks::Combine(Host(19, 60, 10000),
                                                         Host(19, 60, 10000)),
               Limit)
                .max_bytes == 0,
        "19 MB/s reads stay off with two probes");
  const auto mbps87 = Decide(InPlaceReadbacks::Auto,
                             Libs::Graphics::InPlaceReadbacks::Combine(
                                 Host(87, 60, 10000), Host(87, 60, 10000)),
                             Limit);
  Check(mbps87.max_bytes > 4 * KiB && mbps87.max_bytes < 16 * KiB,
        "87 MB/s reads keep a small limit with two probes");
  // A slow window in one probe of a slow BAR does not raise it either.
  Check(Decide(InPlaceReadbacks::Auto,
               Libs::Graphics::InPlaceReadbacks::Combine(
                   Host(87, 60, 10000), SlowWindow(Host(87, 60, 10000), 0, 5)),
               Limit)
                .max_bytes == mbps87.max_bytes,
        "a slow window does not change a slow BAR's limit");

  // Probes that cannot be paired: the one with samples.
  Check(Libs::Graphics::InPlaceReadbacks::Combine({}, clean).size() ==
                clean.size() &&
            Libs::Graphics::InPlaceReadbacks::Combine(window, {})
                    .front()
                    .in_place_ns == window.front().in_place_ns,
        "a probe without samples leaves the other one");
  const std::vector<Sample> shorter(clean.begin(), clean.end() - 1);
  Check(Libs::Graphics::InPlaceReadbacks::Combine(window, shorter)[1]
                .in_place_ns == window[1].in_place_ns,
        "probes of different sizes are not combined");
  auto other_sizes = clean;
  other_sizes[2].bytes = 32 * KiB;
  Check(Libs::Graphics::InPlaceReadbacks::Combine(window, other_sizes)[1]
                .in_place_ns == window[1].in_place_ns,
        "probes of other sizes are not combined");
}

} // namespace

int main() {
  TestModes();
  TestAuto();
  TestCombine();
  std::printf("InPlaceReadbacksTests: all passed\n");
  return 0;
}
