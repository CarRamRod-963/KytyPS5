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

using Libs::Graphics::InPlaceReadbacks::CopyNs;
using Libs::Graphics::InPlaceReadbacks::GuestCopyRule;
constexpr int64_t Second = 1'000'000'000;

void TestCopyNs() {
  const auto host = Host(1500, 60, 10000);
  Check(CopyNs({}, 4 * KiB) == 0, "no samples, no copy time");
  Check(CopyNs(host, 1) == host.front().copy_ns,
        "below the smallest size: its time");
  Check(CopyNs(host, 4 * Limit) == host.back().copy_ns,
        "above the largest size: its time");
  Check(CopyNs(host, 16 * KiB) == host[1].copy_ns, "a sampled size: its time");
  const auto mid = CopyNs(host, 10 * KiB);
  Check(mid > host[0].copy_ns && mid < host[1].copy_ns,
        "between two sizes: between their times");
}

// A guest thread's copies: `count` of `bytes` each at `us` microseconds.
GuestCopyRule::Totals Add(GuestCopyRule::Totals totals, uint64_t count,
                          uint64_t bytes, double us) {
  totals.copies += count;
  totals.bytes += count * bytes;
  totals.ns += static_cast<uint64_t>(static_cast<double>(count) * us * 1e3);
  return totals;
}

void TestGuestCopyRule() {
  constexpr uint64_t N = 2 * GuestCopyRule::MinCopies;
  // GPU copies of ~60 us. Copies of 4 KiB at 13 us (a fast host) stay on, and
  // so do copies up to 1.5 times as slow as a GPU copy (80 us).
  for (const double us : {13.0, 80.0}) {
    GuestCopyRule rule;
    rule.SetReference(Host(1500, 60, 10000));
    GuestCopyRule::Totals totals;
    int64_t now = 0;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::None, "start");
    for (int i = 0; i < 20; i++) {
      totals = Add(totals, N, 4 * KiB, us);
      now += Second;
      Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
                rule.Active(),
            "copies cheaper than 1.5 GPU copies stay on");
    }
  }
  // Copies of 4 KiB at 200 us (the issue #23 host): paused after two windows,
  // tried again after the pause, the pause doubling while a try fails.
  {
    GuestCopyRule rule;
    rule.SetReference(Host(100, 60, 10000));
    GuestCopyRule::Totals totals;
    int64_t now = 0;
    (void)rule.Update(now, totals);
    totals = Add(totals, N, 4 * KiB, 200);
    now += Second / 2;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
              rule.Active(),
          "no judgement before a whole window");
    now += Second / 2;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
              rule.Active(),
          "one slow window does not pause");
    Check(rule.Last().mean_ns == 200'000 && rule.Last().copy_ns > 60'000 &&
              rule.Last().copy_ns < 70'000,
          "the judged window holds the mean copy and the GPU copy time");
    totals = Add(totals, N, 4 * KiB, 200);
    now += Second;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::Paused &&
              !rule.Active(),
          "two slow windows in a row pause");
    now += GuestCopyRule::FirstPauseNs - 1;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
              !rule.Active(),
          "the pause lasts its time");
    now += 1;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::Resumed &&
              rule.Active(),
          "tried again after the pause");
    totals = Add(totals, N, 4 * KiB, 200);
    now += Second;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::Paused,
          "a try that fails its first window pauses again");
    Check(rule.PauseNs() == 2 * GuestCopyRule::FirstPauseNs,
          "a failed try doubles the pause");
    for (int i = 0; i < 10; i++) {
      now += rule.PauseNs();
      (void)rule.Update(now, totals);
      totals = Add(totals, N, 4 * KiB, 200);
      now += Second;
      (void)rule.Update(now, totals);
    }
    Check(rule.PauseNs() == GuestCopyRule::MaxPauseNs, "the pause is capped");
    // The host got faster: the try passes, the pause starts over.
    now += rule.PauseNs();
    Check(rule.Update(now, totals) == GuestCopyRule::Change::Resumed, "tried");
    totals = Add(totals, N, 4 * KiB, 13);
    now += Second;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
              rule.Active(),
          "a passing try keeps the copies");
    Check(rule.PauseNs() == GuestCopyRule::FirstPauseNs,
          "a passing try resets the pause");
  }
  // Slow windows apart (a load, a busy moment) never pause; two in a row
  // pause for the first pause only.
  {
    GuestCopyRule rule;
    rule.SetReference(Host(1500, 60, 10000));
    GuestCopyRule::Totals totals;
    int64_t now = 0;
    (void)rule.Update(now, totals);
    for (int i = 0; i < 9; i++) { // Ends with a fast window.
      totals = Add(totals, N, 4 * KiB, i % 2 == 0 ? 13 : 120);
      now += Second;
      Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
                rule.Active(),
            "slow windows between fast ones do not pause");
    }
    totals = Add(totals, N, 4 * KiB, 120);
    now += Second;
    (void)rule.Update(now, totals);
    totals = Add(totals, N, 4 * KiB, 120);
    now += Second;
    Check(rule.Update(now, totals) == GuestCopyRule::Change::Paused,
          "two slow windows in a row pause");
    Check(rule.PauseNs() == GuestCopyRule::FirstPauseNs,
          "a first pause is the shortest");
  }
  // Too few copies are never judged, and old ones do not pile up.
  {
    GuestCopyRule rule;
    rule.SetReference(Host(100, 60, 10000));
    GuestCopyRule::Totals totals;
    int64_t now = 0;
    (void)rule.Update(now, totals);
    for (int i = 0; i < 30; i++) {
      totals = Add(totals, GuestCopyRule::MinCopies / 16, 4 * KiB, 200);
      now += Second;
      Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
                rule.Active(),
            "a window of too few copies is not judged");
    }
  }
  // Without a probe there is nothing to compare with: copies stay on.
  {
    GuestCopyRule rule;
    GuestCopyRule::Totals totals;
    int64_t now = 0;
    (void)rule.Update(now, totals);
    for (int i = 0; i < 5; i++) {
      totals = Add(totals, N, 4 * KiB, 900);
      now += Second;
      Check(rule.Update(now, totals) == GuestCopyRule::Change::None &&
                rule.Active(),
            "no reference: copies stay on");
    }
  }
}

} // namespace

int main() {
  TestModes();
  TestAuto();
  TestCombine();
  TestCopyNs();
  TestGuestCopyRule();
  std::printf("InPlaceReadbacksTests: all passed\n");
  return 0;
}
