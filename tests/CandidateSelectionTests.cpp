#include "graphics/host_gpu/renderer/pipeline/candidateSelection.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using Libs::Graphics::CandidateSelection;
using Libs::Graphics::NullingGate;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "CandidateSelectionTests: failed: %s\n", text);
    std::abort();
  }
}

constexpr uint32_t Quiet = CandidateSelection::QuietFrames;

// One frame of a table binding two candidates; `select` picks which ones the
// shader selected (bit 0: a, bit 1: b, bit 2: the root's own ordinal), then the
// frame is read.
struct Fixture {
  CandidateSelection selection;
  uint64_t frame = 1;

  void Frame(CandidateSelection::Table &table, CandidateSelection::Candidate &a,
             CandidateSelection::Candidate &b, uint32_t select) {
    if (select & 1u)
      CandidateSelection::Selected(table, &a, frame);
    if (select & 2u)
      CandidateSelection::Selected(table, &b, frame);
    if (select & 4u)
      CandidateSelection::Selected(table, nullptr, frame);
    CandidateSelection::Observed(table, nullptr, frame);
    CandidateSelection::Observed(table, &a, frame);
    CandidateSelection::Observed(table, &b, frame);
    ++frame;
  }
};

void TestQuietCandidate() {
  Fixture f;
  auto &table = f.selection.FindTable(1, f.frame);
  auto &a = CandidateSelection::FindCandidate(table, 10, f.frame);
  auto &b = CandidateSelection::FindCandidate(table, 11, f.frame);
  for (uint32_t i = 0; i + 1 < Quiet; i++)
    f.Frame(table, a, b, 1u);
  Check(!CandidateSelection::Demotes(table, b, false),
        "a candidate is demoted before QuietFrames observed frames");
  f.Frame(table, a, b, 1u);
  Check(CandidateSelection::Demotes(table, b, false),
        "a candidate unselected for QuietFrames frames stays bound");
  Check(!CandidateSelection::Demotes(table, a, false),
        "the selected candidate is demoted");
  Check(!CandidateSelection::Demotes(table, b, true),
        "a candidate of a written table is demoted");
  // Selected again while bound: quiet again from scratch, no miss.
  f.Frame(table, a, b, 2u);
  Check(!CandidateSelection::Demotes(table, b, false),
        "a reselected candidate stays demoted");
  Check(f.selection.Misses() == 0,
        "a selection of a bound candidate counts as a miss");
}

void TestUnobservedFramesDoNotCount() {
  Fixture f;
  auto &table = f.selection.FindTable(1, f.frame);
  auto &a = CandidateSelection::FindCandidate(table, 10, f.frame);
  auto &b = CandidateSelection::FindCandidate(table, 11, f.frame);
  f.Frame(table, a, b, 1u);
  // Frames pass without the program running: nothing is observed.
  f.frame += 10 * Quiet;
  Check(!CandidateSelection::Demotes(table, b, false),
        "frames in which the candidate was not bound made it quiet");
  // Observing a candidate twice in one frame counts once.
  CandidateSelection::Observed(table, &b, f.frame);
  CandidateSelection::Observed(table, &b, f.frame);
  Check(b.quiet == 2u, "a frame with two bindings counted twice");
}

void TestIdleTable() {
  Fixture f;
  auto &table = f.selection.FindTable(2, f.frame);
  auto &a = CandidateSelection::FindCandidate(table, 10, f.frame);
  auto &b = CandidateSelection::FindCandidate(table, 11, f.frame);
  for (uint32_t i = 0; i < Quiet; i++)
    f.Frame(table, a, b, 0u);
  // A table that selected nothing for QuietFrames frames demotes a new
  // candidate at once.
  auto &fresh = CandidateSelection::FindCandidate(table, 12, f.frame);
  Check(fresh.quiet == 0 && CandidateSelection::Demotes(table, fresh, false),
        "a new candidate of an idle table is bound");
  // The root's own ordinal (a key outside the table) keeps the table busy.
  auto &busy = f.selection.FindTable(3, f.frame);
  auto &c = CandidateSelection::FindCandidate(busy, 10, f.frame);
  auto &d = CandidateSelection::FindCandidate(busy, 11, f.frame);
  for (uint32_t i = 0; i < Quiet; i++)
    f.Frame(busy, c, d, 4u);
  auto &other = CandidateSelection::FindCandidate(busy, 12, f.frame);
  Check(!CandidateSelection::Demotes(busy, other, false),
        "a table selecting its root ordinal counts as idle");
}

// A table quiet as a whole binds null with the gate closed; a single quiet
// candidate of a table in use only with the gate open.
void TestBindsNullGateSplit() {
  Fixture f;
  auto &used = f.selection.FindTable(6, f.frame);
  auto &a = CandidateSelection::FindCandidate(used, 10, f.frame);
  auto &b = CandidateSelection::FindCandidate(used, 11, f.frame);
  auto &idle = f.selection.FindTable(7, f.frame);
  auto &c = CandidateSelection::FindCandidate(idle, 10, f.frame);
  auto &d = CandidateSelection::FindCandidate(idle, 11, f.frame);
  for (uint32_t i = 0; i < Quiet; i++) {
    f.Frame(used, a, b, 1u);
    --f.frame;
    f.Frame(idle, c, d, 0u);
  }
  Check(CandidateSelection::TableQuiet(idle) &&
            !CandidateSelection::TableQuiet(used),
        "setup: table quiet states");
  Check(CandidateSelection::BindsNull(idle, c, false, false) &&
            CandidateSelection::BindsNull(idle, d, false, false),
        "a table quiet as a whole is bound with the gate closed");
  Check(!CandidateSelection::BindsNull(used, b, false, false),
        "a quiet candidate of a used table binds null with the gate closed");
  Check(CandidateSelection::BindsNull(used, b, false, true),
        "a quiet candidate of a used table is bound with the gate open");
  Check(!CandidateSelection::BindsNull(used, a, false, true),
        "the selected candidate binds null with the gate open");
  Check(!CandidateSelection::BindsNull(idle, c, true, false) &&
            !CandidateSelection::BindsNull(idle, c, true, true),
        "a written quiet table binds null");
  Check(f.selection.Missed(idle) &&
            !CandidateSelection::BindsNull(idle, c, false, false),
        "an eager quiet table binds null");
}

void TestMissMakesTableEager() {
  Fixture f;
  auto &table = f.selection.FindTable(4, f.frame);
  auto &a = CandidateSelection::FindCandidate(table, 10, f.frame);
  auto &b = CandidateSelection::FindCandidate(table, 11, f.frame);
  for (uint32_t i = 0; i < Quiet; i++)
    f.Frame(table, a, b, 1u);
  Check(CandidateSelection::Demotes(table, b, false), "setup: b not demoted");
  Check(f.selection.Missed(table),
        "the first miss did not turn the table eager");
  Check(!f.selection.Missed(table), "a second miss reported a new eager table");
  Check(f.selection.EagerTables() == 1 && f.selection.Misses() == 2,
        "miss counters");
  for (uint32_t i = 0; i < 4 * Quiet; i++)
    f.Frame(table, a, b, 0u);
  Check(!CandidateSelection::Demotes(table, b, false) &&
            !CandidateSelection::Demotes(table, a, false),
        "an eager table demotes again");
}

void TestForget() {
  Fixture f;
  auto &table = f.selection.FindTable(5, 1);
  CandidateSelection::FindCandidate(table, 10, 1);
  CandidateSelection::FindCandidate(table, 11, 900);
  f.selection.Forget(1 + CandidateSelection::ForgetFrames);
  Check(table.candidates.size() == 2,
        "a candidate bound ForgetFrames ago was forgotten early");
  f.selection.Forget(2 + CandidateSelection::ForgetFrames);
  Check(table.candidates.size() == 1 && table.candidates.contains(11),
        "an old candidate was kept or a recent one forgotten");
}

// The gate opens at the on mark, stays open between the marks, and closes only
// after usage stayed below the off mark for ReleaseHoldMs and the gate was open
// for its minimum time.
void TestNullingGateMarks() {
  constexpr uint64_t on = 1000, off = 600;
  uint64_t now = 1'000'000;
  NullingGate gate;
  Check(!gate.Update(5000, 0, 0, now) && !gate.Active(),
        "the gate opened without a known mark");
  Check(!gate.Update(999, on, off, now) && !gate.Active(),
        "the gate opened below the on mark");
  Check(gate.Update(1000, on, off, now) && gate.Active() && gate.Starts() == 1,
        "the gate did not open at the on mark");
  const auto opened = now;
  Check(!gate.Update(700, on, off, now += 1000) && gate.Active(),
        "the gate closed between the marks");
  Check(!gate.Update(5000, 0, 0, now) && gate.Active(),
        "the gate closed without a known mark");
  // Below the off mark from here; the minimum open time ends first.
  now = opened + NullingGate::MinActiveMs;
  Check(!gate.Update(599, on, off, now) && gate.Active(),
        "the gate closed on the first reading below the off mark");
  Check(!gate.Update(599, on, off, now + NullingGate::ReleaseHoldMs - 1) &&
            gate.Active(),
        "the gate closed before usage held below the off mark");
  // A reading at the off mark restarts the hold.
  Check(!gate.Update(600, on, off, now + NullingGate::ReleaseHoldMs - 1) &&
            gate.Active(),
        "the gate closed at the off mark");
  now += NullingGate::ReleaseHoldMs;
  Check(!gate.Update(599, on, off, now) && gate.Active(),
        "a reading at the off mark did not restart the hold");
  now += NullingGate::ReleaseHoldMs;
  Check(gate.Update(599, on, off, now) && !gate.Active(),
        "the gate stayed open after usage held below the off mark");
  Check(gate.TotalMs(now) == now - opened && gate.CurrentMs(now) == 0,
        "the open time was not recorded");
}

// A held usage below the off mark does not close a gate that opened less than
// its minimum time ago.
void TestNullingGateMinimumTime() {
  constexpr uint64_t on = 1000, off = 600;
  uint64_t now = 1'000'000;
  NullingGate gate;
  Check(gate.Update(1500, on, off, now), "setup: the gate did not open");
  const auto opened = now;
  Check(!gate.Update(10, on, off, now += 1),
        "the gate closed at once below the off mark");
  now = opened + NullingGate::ReleaseHoldMs + 1;
  Check(!gate.Update(10, on, off, now) && gate.Active(),
        "the gate closed before its minimum open time");
  now = opened + NullingGate::MinActiveMs;
  Check(gate.Update(10, on, off, now) && !gate.Active(),
        "the gate stayed open after its minimum open time");
}

// Opening again soon after closing doubles the minimum open time (up to
// MaxActiveMs); opening after RestartWindowMs starts from MinActiveMs again.
void TestNullingGateBackOff() {
  constexpr uint64_t on = 1000, off = 600;
  uint64_t now = 1'000'000;
  NullingGate gate;
  const auto cycle = [&] {
    Check(gate.Update(on, on, off, now) && gate.Active(),
          "the gate did not open");
    const auto opened = now;
    Check(!gate.Update(0, on, off, now), "the gate closed at once");
    now = opened + gate.MinActive();
    Check(!gate.Update(0, on, off, now - 1),
          "the gate closed before its minimum open time");
    Check(gate.Update(0, on, off, now) && !gate.Active(),
          "the gate did not close after its minimum open time");
    now += 1000;
  };
  cycle();
  Check(gate.MinActive() == NullingGate::MinActiveMs, "first minimum time");
  uint64_t expected = NullingGate::MinActiveMs;
  for (int i = 0; i < 8; i++) {
    cycle();
    expected = expected * 2 > NullingGate::MaxActiveMs
                   ? NullingGate::MaxActiveMs
                   : expected * 2;
    Check(gate.MinActive() == expected,
          "a quick reopening did not double the minimum time up to its cap");
  }
  Check(gate.MinActive() == NullingGate::MaxActiveMs,
        "the minimum open time passed its cap");
  now += NullingGate::RestartWindowMs;
  cycle();
  Check(gate.MinActive() == NullingGate::MinActiveMs,
        "a late reopening kept the doubled minimum time");
  Check(gate.Starts() == 10, "openings were not counted");
}

// An off mark at or above the on mark is moved below it, so the gate cannot
// close and open on one reading.
void TestNullingGateMarkOrder() {
  uint64_t now = 1'000'000;
  NullingGate gate;
  Check(gate.Update(1000, 1000, 2000, now), "setup: the gate did not open");
  now += NullingGate::MinActiveMs + NullingGate::ReleaseHoldMs;
  // 999 is below the given off mark but above the moved one (750): held for
  // a whole ReleaseHoldMs it must not close the gate.
  Check(!gate.Update(999, 1000, 2000, now) && gate.Active(),
        "a reading between the marks closed the gate");
  now += NullingGate::ReleaseHoldMs;
  Check(!gate.Update(999, 1000, 2000, now) && gate.Active(),
        "a reading between the marks counted as below an off mark above the on "
        "mark");
  Check(!gate.Update(749, 1000, 2000, now) && gate.Active(),
        "setup: the hold started at once");
  Check(gate.Update(749, 1000, 2000, now + NullingGate::ReleaseHoldMs) &&
            !gate.Active(),
        "a reading below the moved off mark did not close the gate");
}

} // namespace

int main() {
  TestQuietCandidate();
  TestUnobservedFramesDoNotCount();
  TestIdleTable();
  TestBindsNullGateSplit();
  TestMissMakesTableEager();
  TestForget();
  TestNullingGateMarks();
  TestNullingGateMinimumTime();
  TestNullingGateBackOff();
  TestNullingGateMarkOrder();
  std::printf("CandidateSelectionTests: ok\n");
  return 0;
}
