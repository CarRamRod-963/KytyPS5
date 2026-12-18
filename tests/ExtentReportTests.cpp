#include "graphics/host_gpu/renderer/cache/extentReport.h"
#include "graphics/host_gpu/renderer/cache/htileExpansion.h"
#include "graphics/host_gpu/renderer/cache/metadataOwnership.h"
#include "graphics/host_gpu/renderer/cache/unusedLayoutHold.h"
#include "graphics/host_gpu/renderer/pipeline/unboundBindingReport.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

using Libs::Graphics::ExtentReport::Decision;
using Libs::Graphics::ExtentReport::Differs;
using Libs::Graphics::ExtentReport::Key;
using Libs::Graphics::ExtentReport::Reporter;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "ExtentReportTests: failed: %s\n", text);
    std::abort();
  }
}

Key Case(uint64_t address, uint32_t width, uint32_t served_width) {
  return {address, {width, 456, 1}, {served_width, 456, 1}};
}

void TestOncePerCase() {
  Reporter reporter;
  Check(reporter.Note(Case(0x1000, 800, 808)) == Decision::Report,
        "a new case is reported");
  Check(reporter.Note(Case(0x1000, 800, 808)) == Decision::Repeat,
        "the same case is reported once");
  Check(reporter.Note(Case(0x2000, 800, 808)) == Decision::Report,
        "another address is another case");
  Check(reporter.Note(Case(0x1000, 808, 800)) == Decision::Report,
        "the reverse extents are another case");
  Key depth = Case(0x1000, 800, 808);
  depth.served.depth = 2;
  Check(reporter.Note(depth) == Decision::Report,
        "another served depth is another case");
  Check(reporter.Reported() == 4, "four cases reported");
}

void TestLimit() {
  Reporter reporter;
  for (uint64_t i = 0; i < Reporter::Limit; i++) {
    Check(reporter.Note(Case(0x10000 * (i + 1), 800, 808)) == Decision::Report,
          "cases up to the limit are reported");
  }
  Check(reporter.Note(Case(0x10000, 800, 808)) == Decision::Repeat,
        "a reported case stays a repeat at the limit");
  Check(reporter.Note(Case(0xf0000000, 800, 808)) == Decision::Closing,
        "the first case past the limit closes the report");
  Check(reporter.Note(Case(0xf1000000, 800, 808)) == Decision::Silent,
        "later cases are silent");
  Check(reporter.Note(Case(0xf0000000, 800, 808)) == Decision::Silent,
        "the closing case is not remembered");
  Check(reporter.Reported() == Reporter::Limit, "the limit holds");
}

// The cases of the line about an image binding left without an image.
void TestUnboundBindingCases() {
  namespace Unbound = Libs::Graphics::UnboundBindingReport;
  using Libs::Graphics::ExtentReport::Cases;
  const auto image = [](uint64_t address, uint32_t width) {
    Unbound::Party party;
    party.present = true;
    party.address = address;
    party.size = 0x10000;
    party.width = width;
    party.height = 456;
    party.depth = 1;
    return party;
  };
  Cases<Unbound::Key> cases;
  Unbound::Key key{image(0x1000, 800), image(0x1000, 800), image(0x1000, 808)};
  Check(!cases.Closed(), "a new list is open");
  Check(cases.Note(key) == Decision::Report, "a new pair is reported");
  Check(cases.Note(key) == Decision::Repeat, "the same pair is reported once");
  auto other_displacing = key;
  other_displacing.displacing.host_format = 7;
  Check(cases.Note(other_displacing) == Decision::Report,
        "another displacing image is another case");
  auto other_usage = key;
  other_usage.requested.usage = Unbound::Usage::Storage;
  Check(cases.Note(other_usage) == Decision::Report,
        "another binding kind is another case");
  auto none = key;
  none.displacing = {};
  Check(cases.Note(none) == Decision::Report,
        "no displacing image is another case");
  Check(cases.Reported() == 4, "four pairs reported");
  Check(cases.Last() == none, "the last reported pair is kept");
  for (uint64_t i = 4; i < Cases<Unbound::Key>::Limit; i++) {
    auto next = key;
    next.requested.address = 0x100000 * i;
    Check(cases.Note(next) == Decision::Report, "pairs up to the limit");
  }
  Check(!cases.Closed(), "the list stays open at the limit");
  auto past = key;
  past.requested.address = 0xf0000000;
  Check(cases.Note(past) == Decision::Closing && cases.Closed(),
        "the first pair past the limit closes the list");
  Check(cases.Note(key) == Decision::Repeat, "a reported pair stays a repeat");

  // Which image over a binding's memory the line names.
  const Unbound::Party absent;
  const auto same = image(0x1000, 808);
  auto inside = image(0x2000, 64);
  inside.size = 0x1000;
  auto wide = image(0x0, 4096);
  wide.size = 0x40000;
  Check(Unbound::SharedBytes(0x1000, 0x10000, same) == 0x10000 &&
            Unbound::SharedBytes(0x1000, 0x10000, inside) == 0x1000 &&
            Unbound::SharedBytes(0x1000, 0x10000, wide) == 0x10000 &&
            Unbound::SharedBytes(0x1000, 0x10000, image(0x11000, 8)) == 0 &&
            Unbound::SharedBytes(0x1000, 0x10000, image(0x0, 8)) == 0xf000,
        "shared bytes of overlapping, contained, containing and adjacent "
        "images");
  Check(Unbound::Displaces(0x1000, 0x10000, same, absent),
        "the first image found is named");
  Check(!Unbound::Displaces(0x1000, 0x10000, absent, same),
        "no image never replaces one");
  Check(Unbound::Displaces(0x1000, 0x10000, same, wide) &&
            !Unbound::Displaces(0x1000, 0x10000, wide, same),
        "an image at the binding's address comes before a containing one");
  Check(Unbound::Displaces(0x1000, 0x10000, wide, inside) &&
            !Unbound::Displaces(0x1000, 0x10000, inside, wide),
        "elsewhere, the image sharing more bytes is named");
  Check(!Unbound::Displaces(0x1000, 0x10000, same, same),
        "the first image stays on a tie");
}

void TestDiffers() {
  Check(!Differs({800, 456, 1}, false, {800, 456, 1}, false, false, 0),
        "equal extents do not differ");
  Check(Differs({800, 456, 1}, false, {808, 456, 1}, false, false, 0),
        "a narrower request differs");
  Check(Differs({808, 456, 1}, false, {800, 456, 1}, false, false, 0),
        "a wider request differs");
  Check(Differs({64, 64, 36}, false, {64, 64, 52}, false, true, 0),
        "a shallower volume differs");
  Check(!Differs({400, 228, 1}, false, {800, 456, 1}, false, false, 1),
        "a mip view compares with its level");
  Check(Differs({400, 228, 1}, false, {808, 456, 1}, false, false, 1),
        "a mip view of a wider image differs");
  Check(!Differs({1, 1, 1}, false, {800, 456, 1}, false, false, 10),
        "levels end at 1x1");
  Check(!Differs({16, 16, 8}, false, {32, 32, 16}, false, true, 1),
        "volume depth follows the level");
  Check(!Differs({32, 32, 6}, false, {64, 64, 6}, false, false, 1),
        "array layers do not follow the level");
  Check(!Differs({2040, 2040, 1}, false, {8160, 8160, 1}, true, false, 0),
        "a raw view of a block image compares in blocks");
  Check(!Differs({8160, 8160, 1}, true, {2040, 2040, 1}, false, false, 0),
        "a block view of a raw image compares in blocks");
  Check(!Differs({2482, 2482, 1}, false, {9928, 9928, 1}, true, false, 0),
        "a raw view of a padded block image compares in blocks");
  Check(Differs({2041, 2040, 1}, false, {8160, 8160, 1}, true, false, 0),
        "a raw view wider than the block image differs");
  Check(!Differs({8160, 8160, 1}, true, {8160, 8160, 1}, true, false, 0),
        "two block extents compare in texels");
}

// Episodes: a burst of events after a quiet gap gets a fresh case list; the
// number of episodes, and so the number of lines, stays bounded.
void TestEpisodes() {
  using Libs::Graphics::ExtentReport::EpisodeCases;
  using Episodes = EpisodeCases<Key>;
  using Clock = Episodes::Clock;
  const Clock::time_point start{};
  const auto at = [&](int64_t ms) {
    return start + std::chrono::milliseconds(ms);
  };
  const int64_t gap =
      std::chrono::duration_cast<std::chrono::milliseconds>(Episodes::QuietGap)
          .count();
  Episodes episodes;
  Check(episodes.Episode() == 0, "no episode before the first event");
  Check(episodes.Event(at(1000)), "the first event may be reported");
  Check(episodes.Episode() == 1 && !episodes.Started(),
        "the first event begins episode 1 without an opening line");
  for (uint64_t i = 0; i < Episodes::Limit; i++) {
    Check(episodes.Note(Case(0x10000 * (i + 1), 800, 808)) == Decision::Report,
          "episode 1 reports up to the limit");
  }
  Check(episodes.Event(at(1000 + gap - 1)), "an event before the gap is open");
  Check(episodes.Note(Case(0xf0000000, 800, 808)) == Decision::Closing,
        "past the limit the episode closes");
  Check(!episodes.Event(at(1000 + 2 * gap - 2)) && episodes.Episode() == 1,
        "events closer than the gap stay in the closed episode");
  Check(!episodes.Started(), "no episode began");

  // A gap of QuietGap without an event begins episode 2 with a fresh list.
  Check(episodes.Event(at(1000 + 3 * gap - 2)), "the next episode is open");
  Check(episodes.Episode() == 2 && episodes.Started(),
        "a quiet gap begins episode 2 with an opening line");
  Check(episodes.Quiet() == std::chrono::milliseconds(gap) &&
            episodes.PreviousEvents() == 3,
        "the opening line names the gap and episode 1's events");
  Check(episodes.Reported() == 0, "episode 2 starts with no case");
  Check(episodes.Note(Case(0x10000, 800, 808)) == Decision::Report,
        "a case reported in episode 1 is reported again in episode 2");
  Check(episodes.Event(at(1000 + 3 * gap)) && !episodes.Started(),
        "the next event stays in episode 2");
  Check(episodes.Note(Case(0x10000, 800, 808)) == Decision::Repeat,
        "within an episode a case is reported once");
  Check(!episodes.LastEpisode(), "more episodes may follow");

  // The number of episodes is bounded.
  int64_t now = 1000 + 3 * gap;
  for (uint32_t i = 3; i <= Episodes::MaxEpisodes; i++) {
    now += gap;
    Check(episodes.Event(at(now)) && episodes.Started() &&
              episodes.Episode() == i,
          "every quiet gap begins an episode up to the bound");
  }
  Check(episodes.LastEpisode(), "the bound is reached");
  for (uint64_t i = 0; i < Episodes::Limit; i++) {
    (void)episodes.Note(Case(0x20000 * (i + 1), 800, 808));
  }
  Check(episodes.Note(Case(0xf0000000, 800, 808)) == Decision::Closing,
        "the last episode closes");
  now += 10 * gap;
  Check(!episodes.Event(at(now)) && !episodes.Started() &&
            episodes.Episode() == Episodes::MaxEpisodes,
        "no episode begins past the bound");
}

// The shader binding a request came from: named while a scope is open, restored
// when it closes, and "no shader binding" outside any.
void TestRequestSource() {
  namespace Report = Libs::Graphics::ExtentReport;
  char text[96];
  Report::FormatSource(Report::t_request_source, text, sizeof(text));
  Check(std::strcmp(text, "from no shader binding (a target, copy or other "
                          "path)") == 0,
        "no source outside a scope");
  {
    const Report::SourceScope outer({"PS", 0x7464a9b4435b277eull, 3, 12});
    Report::FormatSource(Report::t_request_source, text, sizeof(text));
    Check(std::strcmp(text, "from PS 7464a9b4435b277e image 3 of 12") == 0,
          "a shader binding names stage, hash and image");
    {
      const Report::SourceScope inner({nullptr, 0, 2, 0, true});
      Report::FormatSource(Report::t_request_source, text, sizeof(text));
      Check(std::strcmp(text, "from a bindless key (heap 2)") == 0,
            "a bindless key names its heap");
    }
    Report::FormatSource(Report::t_request_source, text, sizeof(text));
    Check(std::strcmp(text, "from PS 7464a9b4435b277e image 3 of 12") == 0,
          "an inner scope restores the outer source");
  }
  Check(Report::t_request_source == Report::RequestSource{},
        "the source is cleared after the scope");
  char small[8];
  Report::FormatSource({"CS", 1, 0, 1}, small, sizeof(small));
  Check(std::strlen(small) == sizeof(small) - 1, "a short buffer is cut");
}

// Images replaced without their GPU contents: once per case, up to the limit.
void TestLostCases() {
  using Libs::Graphics::ExtentReport::Cases;
  using Libs::Graphics::ExtentReport::LostKey;
  Cases<LostKey> cases;
  const LostKey first{0x3000, {334, 200, 1}, true};
  Check(cases.Note(first) == Decision::Report, "a lost image is reported");
  Check(cases.Note(first) == Decision::Repeat, "the same one once");
  LostKey other = first;
  other.shared = false;
  Check(cases.Note(other) == Decision::Report,
        "another reason is another case");
  for (uint64_t i = 2; i < Cases<LostKey>::Limit; i++) {
    Check(cases.Note({0x10000 * i, {267, 200, 1}, true}) == Decision::Report,
          "cases up to the limit");
  }
  Check(cases.Note({0xf0000000, {267, 200, 1}, true}) == Decision::Closing,
        "past the limit: the closing line");
  Check(cases.Note({0xf1000000, {267, 200, 1}, true}) == Decision::Silent,
        "then silence");
}

// The hold of GPU-written images of an unused layout (UnusedLayoutHold::Holds):
// a fake image table with a last-use frame and a serial per image.
struct FakeImage {
  Libs::Graphics::UnusedLayoutHold::ImageState state;
  uint64_t last_use = 0;
  uint64_t serial = 0;
  uint64_t bytes = 0;
  bool live = true;
};

struct FakeTable {
  std::vector<FakeImage> images;
  auto Lookup() {
    return [this](uint32_t id, uint64_t serial) {
      auto &image = images[id];
      return image.live && image.serial == serial
                 ? std::pair{&image.state, image.last_use}
                 : std::pair<Libs::Graphics::UnusedLayoutHold::ImageState *,
                             uint64_t>{nullptr, 0};
    };
  }
};

void TestLayoutHold() {
  namespace Hold = Libs::Graphics::UnusedLayoutHold;
  constexpr uint64_t MiB = 1ull << 20u;
  FakeTable table;
  for (uint32_t i = 0; i < 4; i++) {
    table.images.push_back({{}, 0, 100u + i, 200 * MiB, true});
  }
  Hold::Holds<uint32_t> holds;
  auto lookup = table.Lookup();
  const auto keep = [&](uint32_t id, uint64_t frame) {
    auto &image = table.images[id];
    return holds.Keep(image.state, id, image.serial, image.last_use, frame,
                      image.bytes, lookup);
  };
  const auto before = Hold::Totals();

  Check(!keep(0, 20), "no hold before the first frame update");
  holds.Update(20, true, UINT64_MAX, lookup);
  Check(keep(0, 20), "an image unused 20 frames is kept");
  Check(keep(0, 21) && holds.HeldCount() == 1 && holds.HeldBytes() == 200 * MiB,
        "a held image is counted once");
  Check(keep(1, 21) && holds.HeldBytes() == 400 * MiB, "second hold");

  // A third hold passes the cap: the oldest hold is released, for this
  // unused period only.
  Check(keep(2, 22), "third hold kept");
  Check(holds.HeldBytes() == 400 * MiB && holds.HeldCount() == 2,
        "the cap released one hold");
  Check(!keep(0, 22), "the released (oldest) image is no longer kept");
  Check(keep(1, 22) && keep(2, 22), "the newer holds stay");
  Check(Hold::Totals().released_cap == before.released_cap + 1,
        "cap release counted");

  // Used again: its hold ends at the next update and a new period starts.
  table.images[0].last_use = 30;
  table.images[1].last_use = 30;
  holds.Update(31, true, UINT64_MAX, lookup);
  Check(holds.HeldCount() == 1 && holds.HeldBytes() == 200 * MiB,
        "images used again leave the hold");
  Check(keep(0, 60), "a released image is kept again after a new use");

  // Past HoldFrames unused: not kept, and dropped from the hold.
  Check(!keep(2, Hold::HoldFrames + 1), "an image past the hold age is freed");
  holds.Update(Hold::HoldFrames + 1, true, UINT64_MAX, lookup);
  Check(holds.HeldCount() == 1, "an expired hold leaves the list");

  // A freed image leaves the hold; its id may be reused under another serial.
  table.images[0].live = false;
  holds.Update(Hold::HoldFrames + 2, true, UINT64_MAX, lookup);
  Check(holds.HeldCount() == 0 && holds.HeldBytes() == 0,
        "a freed image leaves the hold");

  // Memory short: every hold is released and nothing new is held.
  table.images[3].last_use = 200;
  holds.Update(220, true, UINT64_MAX, lookup);
  Check(keep(3, 220), "held before memory ran short");
  holds.Update(221, false, UINT64_MAX, lookup);
  Check(holds.HeldCount() == 0 && !keep(3, 221) && !keep(1, 221),
        "nothing is held while memory is short");
  Check(Hold::Totals().released_short == before.released_short + 1,
        "release for short memory counted");
  holds.Update(222, true, UINT64_MAX, lookup);
  Check(!keep(3, 222), "released when memory was short: not held again");

  // The room below the point where memory is short limits the hold like the
  // cap: a smaller room releases the oldest holds at the next update.
  table.images[0] = {{}, 230, 300, 200 * MiB, true};
  table.images[2].last_use = 230;
  holds.Update(240, true, UINT64_MAX, lookup);
  Check(keep(0, 240) && keep(2, 240) && holds.HeldBytes() == 400 * MiB,
        "two holds with room");
  holds.Update(241, true, 300 * MiB, lookup);
  Check(holds.HeldBytes() == 200 * MiB && !keep(0, 241) && keep(2, 241),
        "less room released the oldest hold");
  holds.Update(242, true, 0, lookup);
  Check(holds.HeldCount() == 0 && !keep(2, 242), "no room: nothing is held");
  holds.Update(243, true, UINT64_MAX, lookup);

  // An image larger than the cap is never held.
  holds.SetCap(100 * MiB);
  table.images[1].last_use = 300;
  Check(!keep(1, 320), "an image larger than the cap is not held");
  Check(Hold::Totals().kept == before.kept + 7, "holds started counted");
  Check(Hold::Totals().held_bytes == 0, "held bytes published");
}

// The hold says why it released an image, and a new image of the same layout
// at the address of a released and freed one, soon enough, came straight back.
void TestHoldReturns() {
  namespace Hold = Libs::Graphics::UnusedLayoutHold;
  constexpr uint64_t MiB = 1ull << 20u;
  FakeTable table;
  for (uint32_t i = 0; i < 3; i++) {
    table.images.push_back({{}, 0, 100u + i, 300 * MiB, true});
  }
  Hold::Holds<uint32_t> holds;
  auto lookup = table.Lookup();
  const auto keep = [&](uint32_t id, uint64_t frame) {
    auto &image = table.images[id];
    return holds.Keep(image.state, id, image.serial, image.last_use, frame,
                      image.bytes, lookup);
  };
  holds.Update(10, true, UINT64_MAX, lookup);
  Check(keep(0, 10) &&
            table.images[0].state.reason == Hold::ReleaseReason::None,
        "a held image has no release reason");
  Check(keep(1, 11), "the second hold passes the cap");
  Check(table.images[0].state.reason == Hold::ReleaseReason::Cap &&
            table.images[0].state.released == 0,
        "the cap released the oldest: reason Cap");
  holds.SetCap(100 * MiB);
  Check(!keep(2, 12) &&
            table.images[2].state.reason == Hold::ReleaseReason::Cap,
        "an image larger than the cap: released by the cap");
  holds.SetCap(Hold::CapBytes);
  holds.Update(13, false, UINT64_MAX, lookup);
  Check(table.images[1].state.reason == Hold::ReleaseReason::Short,
        "memory short: reason Short");

  const Hold::LayoutKey key{0x30e5710000, 0x1000000, 2304, 1296, 1, 97,
                            12,           1,         1,    1,    27};
  auto other = key;
  other.width = 2048;
  Hold::Returns returns;
  returns.NoteFreed({key, 100, 12 * MiB, Hold::ReleaseReason::None});
  Check(!returns.TakeReturn(key, 100), "a free without a release is no return");
  returns.NoteFreed({key, 100, 12 * MiB, Hold::ReleaseReason::Cap});
  returns.NoteFreed({key, 100, 1, Hold::ReleaseReason::None});
  Check(!returns.TakeReturn(other, 101),
        "another layout at the address is no return");
  Check(!returns.TakeReturn(key, 99), "an image created before the free");
  const auto back = returns.TakeReturn(key, 100 + Hold::Returns::ReturnFrames);
  Check(back && back->reason == Hold::ReleaseReason::Cap &&
            back->bytes == 12 * MiB && back->frame == 100,
        "the same layout within the window came back");
  Check(!returns.TakeReturn(key, 101), "a release returns once");
  returns.NoteFreed({key, 200, 12 * MiB, Hold::ReleaseReason::Short});
  Check(!returns.TakeReturn(key, 201 + Hold::Returns::ReturnFrames),
        "past the window: no return");
  returns.NoteFreed({key, 300, 12 * MiB, Hold::ReleaseReason::Short});
  auto later = key;
  later.address += 0x1000000;
  returns.NoteFreed({later, 301, 1, Hold::ReleaseReason::Cap});
  const auto first = returns.TakeReturn(key, 305);
  const auto second = returns.TakeReturn(later, 305);
  Check(first && first->reason == Hold::ReleaseReason::Short && second,
        "releases at two addresses are kept apart");
}

// The copy window counts copies and distinct copies, names the first few and
// starts again when taken.
void TestCopyWindow() {
  using Libs::Graphics::ExtentReport::CopyCase;
  using Libs::Graphics::ExtentReport::CopyWindow;
  CopyWindow window;
  const auto copy = [](uint64_t address, uint32_t width) {
    CopyCase c{};
    c.address = address;
    c.copy = {width, 200, 1};
    c.source = {334, 200, 1};
    c.format = 83;
    return c;
  };
  Check(window.Take().copies == 0, "an empty window");
  window.Note(copy(0x30e4000000, 267), false);
  window.Note(copy(0x30e4000000, 267), true);
  window.Note(copy(0x30e4000000, 267), true);
  window.Note(copy(0x30e4000000, 248), false);
  window.Note(copy(0x30e5000000, 267), false);
  auto taken = window.Take();
  Check(taken.copies == 5 && taken.again == 2, "copies and copies again");
  Check(taken.distinct == 3 && !taken.full, "distinct by address and extent");
  Check(taken.named_count == 3 && taken.named[0].copy.width == 267 &&
            taken.named[1].copy.width == 248 &&
            taken.named[2].address == 0x30e5000000,
        "named in the order first seen");
  Check(window.Take().copies == 0, "a taken window starts again");
  window.Note(copy(0x30e4000000, 267), true);
  Check(window.Take().distinct == 1, "a copy of the last window is new again");
  for (uint32_t i = 0; i < CopyWindow::Distinct + 10; i++) {
    window.Note(copy(0x30e4000000 + uint64_t{i} * 0x10000, 267), false);
  }
  taken = window.Take();
  Check(taken.distinct == CopyWindow::Distinct && taken.full &&
            taken.named_count == CopyWindow::Named &&
            taken.copies == CopyWindow::Distinct + 10,
        "past the table: counted as more");
}

// Expanded HTile ranges stay until a write, a clear or an unmap overlaps them.
void TestExpandedHtiles() {
  using Libs::Graphics::ExpandedHtiles;
  using Libs::Graphics::ExpandedHtileWord;
  Check(ExpandedHtileWord(false) == 0xfffc000fu &&
            ExpandedHtileWord(true) == 0xfffff3ffu,
        "expanded words: ZMask 15, widest Z range, uncompressed stencil");
  ExpandedHtiles htiles;
  htiles.Note(0x10000, 0x1000);
  htiles.Note(0x20000, 0x8000);
  Check(htiles.Covers(0x10000, 0x1000) && !htiles.Covers(0x10000, 0x2000) &&
            !htiles.Covers(0x11000, 0x1000),
        "a noted range covers itself only");
  htiles.Forget(0x11000, 0x1000);
  htiles.Forget(0x1f000, 0x1000);
  Check(htiles.Covers(0x10000, 0x1000) && htiles.Covers(0x20000, 0x8000),
        "writes next to a range leave it");
  htiles.Forget(0x27ffc, 4);
  Check(!htiles.Covers(0x20000, 0x8000) && htiles.Covers(0x10000, 0x1000),
        "a write into the end of a range forgets that range only");
  htiles.Forget(0x0, 0x10001);
  Check(htiles.Size() == 0, "a write over the start of a range forgets it");
}

// A color target's metadata is its own until a guest CPU store ends that; keys
// the CPU wrote into memory a target no longer owns are no clear.
void TestMetadataOwnership() {
  using Libs::Graphics::MetadataOwnership::ClearUse;
  using Libs::Graphics::MetadataOwnership::Decide;
  Check(Decide(true, false, true, false) == ClearUse::Expand,
        "a color target binding owns the keys it names");
  Check(Decide(false, true, false, false) == ClearUse::Expand,
        "a texture of a target expands its own keys");
  Check(Decide(false, false, false, false) == ClearUse::ImageOnly,
        "keys the image never owned go to the image only");
  Check(Decide(false, false, true, false) == ClearUse::Ignore,
        "keys the CPU wrote after the target's memory changed hands are no "
        "clear");
  Check(Decide(false, false, true, true) == ClearUse::ImageOnly,
        "a GPU clear of a lapsed target's keys goes to the image only");

  Libs::Graphics::TargetMetadataOwners<uint32_t> owners;
  owners.Note(0x20000, 0x1000, 1);
  owners.Note(0x20000, 0x1000, 2);
  owners.Note(0x40000, 0x8000, 3);
  owners.Note(0x50000, 0, 4);
  const auto at = [&](uint64_t address, uint64_t size) {
    auto ids = owners.Overlapping(address, size);
    std::sort(ids.begin(), ids.end());
    return ids;
  };
  Check(at(0x20000, 0x1000) == std::vector<uint32_t>{1, 2},
        "every owner of a range is found");
  Check(at(0x47000, 0x1000) == std::vector<uint32_t>{3},
        "a store into the end of a range finds its owner");
  Check(at(0x21000, 0x1000).empty() && at(0x1f000, 0x1000).empty() &&
            at(0x48000, 0x10000).empty(),
        "stores beside the ranges find nothing");
  owners.Forget(0x20000, 1);
  owners.Forget(0x20000, 7);
  Check(at(0x20000, 0x1000) == std::vector<uint32_t>{2} && owners.Size() == 2,
        "forgetting one owner keeps the other");
}

} // namespace

int main() {
  TestDiffers();
  TestOncePerCase();
  TestLimit();
  TestUnboundBindingCases();
  TestEpisodes();
  TestRequestSource();
  TestLostCases();
  TestLayoutHold();
  TestHoldReturns();
  TestCopyWindow();
  TestExpandedHtiles();
  TestMetadataOwnership();
  std::printf("ExtentReportTests: ok\n");
  return 0;
}
