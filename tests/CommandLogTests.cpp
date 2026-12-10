#include "graphics/host_gpu/commandLog.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Libs::Graphics::CommandLog::BindlessCounters;
using Libs::Graphics::CommandLog::BindlessReusesBound;
using Libs::Graphics::CommandLog::BindlessSlotTally;
using Libs::Graphics::CommandLog::BindlessWritesBound;
using Libs::Graphics::CommandLog::BufferRange;
using Libs::Graphics::CommandLog::Checkpoint;
using Libs::Graphics::CommandLog::Command;
using Libs::Graphics::CommandLog::CommandRanges;
using Libs::Graphics::CommandLog::CompletedTick;
using Libs::Graphics::CommandLog::Describe;
using Libs::Graphics::CommandLog::Entry;
using Libs::Graphics::CommandLog::FlagAsyncCompute;
using Libs::Graphics::CommandLog::FlagBindless;
using Libs::Graphics::CommandLog::Format;
using Libs::Graphics::CommandLog::FormatCounterNote;
using Libs::Graphics::CommandLog::FormatUploadScatters;
using Libs::Graphics::CommandLog::Kind;
using Libs::Graphics::CommandLog::MakeMarker;
using Libs::Graphics::CommandLog::PackBindless;
using Libs::Graphics::CommandLog::Ring;
using Libs::Graphics::CommandLog::ShownCommands;
using Libs::Graphics::CommandLog::ShownRanges;
using Libs::Graphics::CommandLog::ShownShaders;
using Libs::Graphics::CommandLog::UnpackBindless;
using Libs::Graphics::CommandLog::UploadScatterStats;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "CommandLogTests: failed: %s\n", text);
    std::abort();
  }
}

void CheckText(const std::string &actual, const std::string &expected,
               const char *text) {
  if (actual != expected) {
    std::fprintf(stderr, "CommandLogTests: got:\n%s\nexpected:\n%s\n",
                 actual.c_str(), expected.c_str());
  }
  Check(actual == expected, text);
}

size_t Count(const std::string &text, std::string_view part) {
  size_t count = 0;
  for (size_t at = text.find(part); at != std::string::npos;
       at = text.find(part, at + 1)) {
    count++;
  }
  return count;
}

Command Dispatch(uint64_t shader, uint32_t x, uint32_t y = 1, uint32_t z = 1) {
  return {.kind = Kind::Dispatch, .shader0 = shader, .x = x, .y = y, .z = z};
}

void TestReportOfLostSubmission() {
  Ring ring(3, 64);
  ring.Note(5, Dispatch(0x11, 1));
  ring.Note(6, Dispatch(0xf716f0efbbc7e677, 1440));
  ring.Note(6, {.kind = Kind::DrawIndexed,
                .shader0 = 0xaa,
                .shader1 = 0xbb,
                .x = 36,
                .y = 2});
  ring.Note(6, {.kind = Kind::Internal, .name = "tiling pass"});
  ring.Note(6, {.kind = Kind::DispatchIndirect,
                .flags = FlagAsyncCompute,
                .shader0 = 0xf716f0efbbc7e677,
                .x = 0x40010,
                .y = 0x30,
                .address = 0x4300a0100});
  ring.Note(7, Dispatch(0x22, 3));
  ring.Note(8, Dispatch(0x22, 4));
  CheckText(
      Format(ring, "main", 5, 8),
      "Lost submission (main): tick 6, GPU at 5, submitted up to 8, 4 "
      "command(s) noted\n"
      "Lost submission (main) command 0: dispatch CS f716f0efbbc7e677 groups "
      "1440x1x1\n"
      "Lost submission (main) command 1: draw indexed VS 00000000000000aa PS "
      "00000000000000bb count 36 instances 2\n"
      "Lost submission (main) command 2: internal tiling pass\n"
      "Lost submission (main) command 3: dispatch indirect CS "
      "f716f0efbbc7e677 args 0x4300a0100 (guest 0x3000040010) (compute "
      "queue)\n"
      "Lost submission (main) shader: CS f716f0efbbc7e677 x 2\n"
      "Lost submission (main) shader: VS 00000000000000aa PS "
      "00000000000000bb x 1\n"
      "Lost submission (main) later submissions: 2 command(s) noted\n",
      "lost submission report");
  // A submission without noted commands, and one not submitted yet.
  CheckText(Format(ring, "present", 6, 6),
            "Lost submission (present): none, GPU at tick 6\n",
            "nothing submitted past the GPU");
  CheckText(Format(ring, "main", 8, 9),
            "Lost submission (main): tick 9, GPU at 8, submitted up to 9, 0 "
            "command(s) noted\n",
            "submission without noted commands");
}

// The facts that tell the causes of a boot-time loss apart: what an upload
// scatter read, whether a command binds the bindless table and how many slot
// writes it saw, where an indirect dispatch reads its arguments.
void TestLossFacts() {
  Ring ring(3, 64);
  ring.Note(11, {.kind = Kind::Scatter,
                 .x = 0x48d0000,
                 .y = 0x48f2000,
                 .z = 34,
                 .address = 0x500000000,
                 .table = 0x500a00100});
  ring.Note(11, {.kind = Kind::UploadCopies,
                 .x = 0x100,
                 .y = 0x200,
                 .address = 0x500000000});
  ring.Note(11, {.kind = Kind::Dispatch,
                 .flags = FlagBindless,
                 .shader0 = 0xb5710780d3d8eb7b,
                 .x = 32,
                 .y = 32,
                 .z = 16,
                 .bindless_writes = 412,
                 .bindless_highest = 380,
                 .bindless_reuses = 21});
  ring.Note(11, {.kind = Kind::DrawIndexed,
                 .flags = FlagBindless | FlagAsyncCompute,
                 .shader0 = 0xaa,
                 .shader1 = 0xbb,
                 .x = 3,
                 .y = 1,
                 .bindless_writes = 413});
  ring.Note(11, {.kind = Kind::Internal, .name = "tiling pass"});
  CheckText(
      Format(ring, "main", 10, 11),
      "Lost submission (main): tick 11, GPU at 10, submitted up to 11, 5 "
      "command(s) noted\n"
      "Lost submission (main) command 0: upload scatter source 0x500000000 "
      "offsets 0x48d0000-0x48f2000 pieces 34 table 0x500a00100\n"
      "Lost submission (main) command 1: upload copies source 0x500000000 "
      "offsets 0x100-0x200\n"
      "Lost submission (main) command 2: dispatch CS b5710780d3d8eb7b groups "
      "32x32x16 bindless (slot writes 412, highest slot 380, reuses 21)\n"
      "Lost submission (main) command 3: draw indexed VS 00000000000000aa PS "
      "00000000000000bb count 3 instances 1 bindless (slot writes 413, highest "
      "slot 0, reuses 0) "
      "(compute queue)\n"
      "Lost submission (main) command 4: internal tiling pass\n"
      "Lost submission (main) shader: CS b5710780d3d8eb7b x 1\n"
      "Lost submission (main) shader: VS 00000000000000aa PS "
      "00000000000000bb x 1\n",
      "loss facts");
  // Each kind keeps its own field in the shared slot word.
  Entry entry;
  Check(ring.Read(1, entry) && entry.command.table == 0x500a00100 &&
            entry.command.bindless_writes == 0 &&
            entry.command.name == nullptr &&
            entry.command.address == 0x500000000,
        "scatter fields read back");
  Check(ring.Read(3, entry) && entry.command.bindless_writes == 412 &&
            entry.command.bindless_highest == 380 &&
            entry.command.bindless_reuses == 21 && entry.command.table == 0 &&
            entry.command.name == nullptr,
        "bindless counters read back");
  Check(ring.Read(5, entry) && entry.command.bindless_writes == 0 &&
            std::string_view(entry.command.name) == "tiling pass",
        "pass name read back");
  // Without the flag a command shows no bindless count.
  Check(Describe({.kind = Kind::Dispatch,
                  .shader0 = 1,
                  .x = 1,
                  .y = 1,
                  .z = 1,
                  .bindless_writes = 7})
                .find("bindless") == std::string::npos,
        "bindless count without the flag");
}

// A lost device reports, for each pending bindless command, the slots the
// table wrote and handed out again while it was pending.
void TestBindlessCountersSinceRecording() {
  // The packed word keeps each counter modulo its bound.
  const BindlessCounters big{BindlessWritesBound + 5, 4095,
                             BindlessReusesBound * 3 + 9};
  const auto unpacked = UnpackBindless(PackBindless(big));
  Check(unpacked.writes == 5 && unpacked.highest == 4095 &&
            unpacked.reuses == 9,
        "packed counters");
  Check(UnpackBindless(PackBindless({7, 0, 0})).writes == 7 &&
            UnpackBindless(PackBindless({0, 0, 1})).reuses == 1 &&
            UnpackBindless(PackBindless({0, 1, 0})).highest == 1,
        "packed fields are separate");

  Ring ring(3, 64);
  // Recorded just before the counters wrapped.
  ring.Note(20, {.kind = Kind::Dispatch,
                 .flags = FlagBindless,
                 .shader0 = 0x2a40620300000000,
                 .x = 32,
                 .y = 32,
                 .z = 16,
                 .bindless_writes = BindlessWritesBound - 4,
                 .bindless_highest = 811,
                 .bindless_reuses = BindlessReusesBound - 1});
  ring.Note(20, Dispatch(0x77, 1));
  const BindlessCounters now{BindlessWritesBound + 80, 830, 36};
  CheckText(
      Format(ring, "main", 19, 20, {}, now),
      "Lost submission (main): tick 20, GPU at 19, submitted up to 20, 2 "
      "command(s) noted\n"
      "Lost submission (main) command 0: dispatch CS 2a40620300000000 groups "
      "32x32x16 bindless (slot writes 4294967292, highest slot 811, reuses "
      "1048575; since: 84 slot writes, 37 reuses, highest slot 830)\n"
      "Lost submission (main) command 1: dispatch CS 0000000000000077 groups "
      "1x1x1\n"
      "Lost submission (main) shader: CS 2a40620300000000 x 1\n"
      "Lost submission (main) shader: CS 0000000000000077 x 1\n",
      "bindless counters since the command was recorded");
  // Without the table's counters only the recorded ones are shown.
  Check(Count(Format(ring, "main", 19, 20), "since") == 0,
        "no since without the counters now");
}

// The table's tally: writes, the highest slot, reuses (an image written into a
// slot that held a descriptor before) and the unwritten slots below the
// highest.
void TestBindlessSlotTally() {
  BindlessSlotTally tally;
  Check(tally.Writes() == 0 && tally.NeverWritten() == 0, "empty tally");
  tally.Note(0, false); // the placeholder
  tally.Note(1, true);
  tally.Note(2, true);
  Check(tally.NeverWritten() == 0 && tally.Counters().highest == 2 &&
            tally.Counters().reuses == 0,
        "slots handed out in order");
  tally.Note(2, false); // freed
  tally.Note(2, true);  // handed out again
  tally.Note(6, true);  // above slots that never got a descriptor
  const auto counters = tally.Counters();
  Check(counters.writes == 6 && counters.highest == 6 && counters.reuses == 1,
        "reuse and highest slot");
  Check(tally.NeverWritten() == 3, "slots 3 to 5 never written");
  tally.Note(4, true);
  Check(tally.NeverWritten() == 2 && tally.Counters().reuses == 1,
        "a first write is no reuse");
}

// After a lost device the timeline counter may read UINT64_MAX (or fail):
// such a value is no completed tick, and the report must still name the
// commands of a submission the GPU may not have finished.
void TestUnknownCompletedTick() {
  // Only a submitted tick is taken from the counter.
  Check(CompletedTick(true, 41, 30, 45) == 41, "counter taken");
  Check(CompletedTick(true, 45, 30, 45) == 45, "counter at the last submitted");
  Check(CompletedTick(true, UINT64_MAX, 30, 45) == 30, "UINT64_MAX ignored");
  Check(CompletedTick(true, 46, 30, 45) == 30,
        "counter past submitted ignored");
  Check(CompletedTick(false, 41, 30, 45) == 30, "failed read ignored");
  Check(CompletedTick(false, 0, 50, 45) == 45, "known value bounded");
  CheckText(FormatCounterNote("main", true, 41, 30, 45), "",
            "no note for a used counter");
  CheckText(FormatCounterNote("main", true, UINT64_MAX, 30, 45),
            "Lost submission (main): GPU counter after the loss "
            "18446744073709551615 is not a submitted tick; using the last one "
            "read before, 30\n",
            "note for UINT64_MAX");
  CheckText(FormatCounterNote("present", false, 0, 7, 9),
            "Lost submission (present): GPU counter unreadable after the "
            "loss; using the last one read before, 7\n",
            "note for a failed read");

  // The known tick is current: its successor's commands are listed.
  Ring ring(1, 8);
  ring.Note(30, Dispatch(0x30, 1));
  ring.Note(31, Dispatch(0x31, 1));
  ring.Note(31, Dispatch(0x32, 2));
  ring.Note(32, Dispatch(0x33, 3));
  const auto text =
      Format(ring, "main", CompletedTick(true, UINT64_MAX, 30, 32), 32);
  Check(text.find("Lost submission (main): tick 31, GPU at 30, submitted up "
                  "to 32, 2 command(s) noted\n") != std::string::npos &&
            text.find("command 1: dispatch CS 0000000000000032 groups 2x1x1") !=
                std::string::npos,
        "known tick used after an unreadable counter");

  // UINT64_MAX given directly: the oldest held submission is listed, not
  // "tick 0 ... 0 commands".
  const auto unknown = Format(ring, "main", UINT64_MAX, 32);
  Check(unknown.find("Lost submission (main): tick 30 (the oldest held: the "
                     "first unfinished one is not held), GPU at unknown, "
                     "submitted up to 32, 1 command(s) noted\n") !=
                std::string::npos &&
            unknown.find("command 0: dispatch CS 0000000000000030") !=
                std::string::npos &&
            unknown.find("later submissions: 3 command(s) noted\n") !=
                std::string::npos,
        "oldest held submission for an unknown tick");
  Check(unknown.find("tick 0,") == std::string::npos, "no tick 0 report");

  // A stale known tick whose successor was overwritten: the oldest held
  // submission is listed (bounded like any other).
  Ring small(1, 4);
  for (uint32_t i = 0; i < 9; i++) {
    small.Note(100 + i / 3, Dispatch(0x40 + i, i));
  }
  const auto stale = Format(small, "main", 50, 102);
  Check(
      stale.find("Lost submission (main): tick 101 (the oldest held: the "
                 "first unfinished one is not held), GPU at 50, submitted up "
                 "to 102, 1 command(s) noted (earlier ones overwritten)\n") !=
              std::string::npos &&
          stale.find("command 0: dispatch CS 0000000000000045 groups 5x1x1") !=
              std::string::npos,
      "oldest held submission for an overwritten tick");
}

void TestReadAndMarkers() {
  Ring ring(7, 4);
  Check(ring.Capacity() == 4, "capacity");
  Check(ring.LogId() == 7, "log id");
  Entry entry;
  Check(!ring.Read(0, entry), "sequence 0 read");
  Check(!ring.Read(1, entry), "read before any note");
  for (uint32_t i = 1; i <= 6; i++) {
    Check(ring.Note(i, Dispatch(i, i)) == i, "sequence numbers");
  }
  Check(ring.Count() == 6, "count");
  Check(!ring.Read(2, entry), "overwritten command read");
  Check(!ring.Read(7, entry), "future command read");
  Check(ring.Read(3, entry) && entry.tick == 3 && entry.command.x == 3 &&
            entry.command.shader0 == 3 && entry.sequence == 3,
        "held command read");
  Check(MakeMarker(7, 5) == ((uint64_t{7} << 56u) | 5u), "marker layout");
  Check(Ring(1, 5).Capacity() == 8, "capacity rounds up");
}

void TestOverwrittenStart() {
  Ring ring(1, 8);
  for (uint32_t i = 0; i < 20; i++) {
    ring.Note(4, Dispatch(0x33, i));
  }
  const auto text = Format(ring, "main", 3, 4);
  Check(text.find("tick 4, GPU at 3, submitted up to 4, 8 command(s) noted "
                  "(earlier ones overwritten)\n") != std::string::npos,
        "overwritten start reported");
  Check(text.find("command 0: dispatch CS 0000000000000033 groups 12x1x1") !=
            std::string::npos,
        "oldest held command first");
  Check(Count(text, " command ") == 8, "every held command shown");
}

void TestLongSubmission() {
  Ring ring(1, 1024);
  const uint64_t total = 3 * ShownCommands;
  for (uint64_t i = 0; i < total; i++) {
    ring.Note(10, Dispatch(0x44, static_cast<uint32_t>(i)));
  }
  const auto text = Format(ring, "main", 9, 10);
  Check(Count(text, ") command ") == 2 * ShownCommands, "first and last shown");
  Check(text.find("commands not shown: 64\n") != std::string::npos,
        "hidden commands counted");
  Check(text.find("command 63: dispatch CS 0000000000000044 groups 63x") !=
            std::string::npos,
        "last of the first part");
  Check(text.find("command 128: dispatch CS 0000000000000044 groups 128x") !=
            std::string::npos,
        "first of the last part");
  Check(text.find("command 64:") == std::string::npos, "middle hidden");
  Check(text.find("shader: CS 0000000000000044 x 192\n") != std::string::npos,
        "summary counts hidden commands");
}

void TestShaderSummaryLimit() {
  Ring ring(1, 256);
  for (uint64_t i = 0; i < ShownShaders + 8; i++) {
    ring.Note(2, Dispatch(0x1000 + i, 1));
    ring.Note(2, Dispatch(0x1000 + i, 2));
  }
  const auto text = Format(ring, "main", 1, 2);
  Check(Count(text, "shader: CS ") == ShownShaders, "distinct shaders capped");
  Check(text.find("shader: others x 16\n") != std::string::npos,
        "others counted");
}

void TestCheckpoints() {
  Ring ring(2, 16);
  ring.Note(1, Dispatch(0x55, 1));
  ring.Note(2, Dispatch(0x66, 2));
  const uint64_t third = ring.Note(2, Dispatch(0x77, 3));
  const Checkpoint checkpoints[] = {
      {"TopOfPipe", MakeMarker(2, third)},
      {"BottomOfPipe", MakeMarker(2, 1)},
      {"TopOfPipe", MakeMarker(3, third)}, // another log's marker
      {"BottomOfPipe", MakeMarker(2, 100)},
  };
  const auto text = Format(ring, "main", 1, 2, checkpoints);
  Check(text.find("Lost submission (main) checkpoint TopOfPipe: command 1 "
                  "of tick 2, dispatch CS 0000000000000077 groups 3x1x1\n") !=
            std::string::npos,
        "checkpoint in the lost submission");
  Check(text.find("Lost submission (main) checkpoint BottomOfPipe: tick 1, "
                  "dispatch CS 0000000000000055 groups 1x1x1\n") !=
            std::string::npos,
        "checkpoint of a finished submission");
  Check(text.find("checkpoint BottomOfPipe: command #100 (overwritten)\n") !=
            std::string::npos,
        "checkpoint without a held command");
  Check(Count(text, "checkpoint ") == 3, "other logs' checkpoints left out");
}

CommandRanges Ranges(std::initializer_list<BufferRange> list) {
  CommandRanges ranges;
  for (const auto &range : list) {
    ranges.Add(range);
  }
  return ranges;
}

uint64_t NoteWith(Ring &ring, uint64_t tick, const Command &command,
                  const CommandRanges &ranges) {
  return ring.Note(tick, command, &ranges);
}

// The buffers a lost submission's dispatches bind and its uploads write, and
// which of them overlap: the question behind a loop shader that never ended
// after a large upload.
void TestUploadOverlaps() {
  Ring ring(3, 64);
  // Binds the guest range the scatter below writes later in the submission.
  NoteWith(
      ring, 21, Dispatch(0x6aa4c0aec1b9c5d1, 1),
      Ranges({{.guest = 0x2000000000, .device = 0x900000000, .size = 0x1000},
              {.guest = 0x3000100000,
               .device = 0x910100000,
               .size = 0x100,
               .written = true}}));
  NoteWith(ring, 21,
           {.kind = Kind::Scatter,
            .shader0 = 0x3000000000,
            .shader1 = 0x3000200000,
            .x = 0x1000,
            .y = 0x19000000,
            .z = 111311,
            .address = 0x500000000,
            .table = 0x500a00100},
           Ranges({{.guest = 0x3000000000,
                    .device = 0x910000000,
                    .size = 0x180000,
                    .written = true},
                   {.guest = 0x30001c0000,
                    .device = 0x920000000,
                    .size = 0x40000,
                    .written = true}}));
  // Overlaps destination 1 by its device range only (another cache buffer
  // holds that guest memory).
  NoteWith(
      ring, 21, Dispatch(0x6aa4c0aec1b9c5d1, 12),
      Ranges({{.guest = 0x4000000000, .device = 0x920010000, .size = 0x10},
              {.guest = 0x3000100000, .device = 0x910100000, .size = 0x100}}));
  NoteWith(
      ring, 21, Dispatch(0x77, 2),
      Ranges({{.guest = 0x5000000000, .device = 0x930000000, .size = 0x20}}));
  // A scatter with more destination buffers than kept: compared by its span.
  CommandRanges many;
  for (uint64_t i = 0; i < ShownRanges + 2; i++) {
    many.Add({.guest = 0x6000000000 + i * 0x10000,
              .device = 0x940000000 + i * 0x10000,
              .size = 0x1000,
              .written = true});
  }
  NoteWith(ring, 21,
           {.kind = Kind::Scatter,
            .shader0 = 0x6000000000,
            .shader1 = 0x6000061000,
            .z = 7,
            .address = 0x500000000,
            .table = 0x500a00200},
           many);
  NoteWith(
      ring, 21, Dispatch(0x88, 1),
      Ranges({{.guest = 0x6000060800, .device = 0x9a0000000, .size = 0x10}}));
  ring.Note(21, Dispatch(0x99, 1)); // nothing bound noted
  CheckText(
      Format(ring, "main", 20, 21),
      "Lost submission (main): tick 21, GPU at 20, submitted up to 21, 7 "
      "command(s) noted\n"
      "Lost submission (main) command 0: dispatch CS 6aa4c0aec1b9c5d1 groups "
      "1x1x1\n"
      "Lost submission (main) command 0 buffers: 2 bound; 0 guest "
      "0x2000000000-0x2000001000 device 0x900000000-0x900001000; 1 guest "
      "0x3000100000-0x3000100100 device 0x910100000-0x910100100 written\n"
      "Lost submission (main) command 1: upload scatter source 0x500000000 "
      "offsets 0x1000-0x19000000 pieces 111311 table 0x500a00100 to guest "
      "0x3000000000-0x3000200000\n"
      "Lost submission (main) command 1 buffers: 2 destination buffer(s); 0 "
      "guest 0x3000000000-0x3000180000 device 0x910000000-0x910180000 "
      "written; 1 guest 0x30001c0000-0x3000200000 device "
      "0x920000000-0x920040000 written\n"
      "Lost submission (main) command 2: dispatch CS 6aa4c0aec1b9c5d1 groups "
      "12x1x1\n"
      "Lost submission (main) command 2 buffers: 2 bound; 0 guest "
      "0x4000000000-0x4000000010 device 0x920010000-0x920010010; 1 guest "
      "0x3000100000-0x3000100100 device 0x910100000-0x910100100\n"
      "Lost submission (main) command 3: dispatch CS 0000000000000077 groups "
      "2x1x1\n"
      "Lost submission (main) command 3 buffers: 1 bound; 0 guest "
      "0x5000000000-0x5000000020 device 0x930000000-0x930000020\n"
      "Lost submission (main) command 4: upload scatter source 0x500000000 "
      "offsets 0x0-0x0 pieces 7 table 0x500a00200 to guest "
      "0x6000000000-0x6000061000\n"
      "Lost submission (main) command 4 buffers: 7 destination buffer(s); 0 "
      "guest 0x6000000000-0x6000001000 device 0x940000000-0x940001000 "
      "written; 1 guest 0x6000010000-0x6000011000 device "
      "0x940010000-0x940011000 written; 2 guest 0x6000020000-0x6000021000 "
      "device 0x940020000-0x940021000 written; 3 guest "
      "0x6000030000-0x6000031000 device 0x940030000-0x940031000 written; 4 "
      "guest 0x6000040000-0x6000041000 device 0x940040000-0x940041000 "
      "written; 2 more not kept\n"
      "Lost submission (main) command 5: dispatch CS 0000000000000088 groups "
      "1x1x1\n"
      "Lost submission (main) command 5 buffers: 1 bound; 0 guest "
      "0x6000060800-0x6000060810 device 0x9a0000000-0x9a0000010\n"
      "Lost submission (main) command 6: dispatch CS 0000000000000099 groups "
      "1x1x1\n"
      "Lost submission (main) shader: CS 6aa4c0aec1b9c5d1 x 2\n"
      "Lost submission (main) shader: CS 0000000000000077 x 1\n"
      "Lost submission (main) shader: CS 0000000000000088 x 1\n"
      "Lost submission (main) shader: CS 0000000000000099 x 1\n"
      "Lost submission (main) overlap: command 0 CS 6aa4c0aec1b9c5d1: buffer "
      "1 in upload command 1 destination 0 (after it)\n"
      "Lost submission (main) overlap: command 2 CS 6aa4c0aec1b9c5d1: buffer "
      "0 in upload command 1 destination 1 (before it); buffer 1 in upload "
      "command 1 destination 0 (before it)\n"
      "Lost submission (main) overlap: command 3 CS 0000000000000077: no "
      "bound buffer overlaps an upload of this submission (1 of 1 bound "
      "buffers kept, 2 upload(s) compared)\n"
      "Lost submission (main) overlap: command 5 CS 0000000000000088: buffer "
      "0 in the guest span of upload command 4 (before it)\n",
      "upload overlaps");
  // Without uploads in the submission no overlap lines are written.
  Ring plain(3, 64);
  NoteWith(plain, 5, Dispatch(0x11, 1),
           Ranges({{.guest = 0x1000, .device = 0x2000, .size = 0x10}}));
  Check(Format(plain, "main", 4, 5).find("overlap") == std::string::npos,
        "no overlap lines without uploads");
}

// Kept ranges read back exactly; more than kept are counted; a later command
// in the same slot without ranges shows none.
void TestRangesReadBack() {
  Ring ring(3, 4);
  CommandRanges ranges;
  for (uint64_t i = 0; i < ShownRanges + 3; i++) {
    ranges.Add({.guest = 0x1000 * (i + 1),
                .device = 0x9000 * (i + 1),
                .size = i == 1 ? uint64_t{1} << 33u : i + 1,
                .written = (i % 2) == 0});
  }
  Check(ranges.total == ShownRanges + 3 && ranges.count == ShownRanges,
        "ranges counted past the kept ones");
  ring.Note(1, Dispatch(1, 1), &ranges);
  CommandRanges read;
  Check(ring.ReadRanges(1, read), "ranges read");
  Check(read.total == ShownRanges + 3 && read.count == ShownRanges,
        "range counts read back");
  for (uint32_t i = 0; i < ShownRanges; i++) {
    const auto &r = read.ranges[i];
    Check(r.guest == 0x1000 * (i + 1u) && r.device == 0x9000 * (i + 1u) &&
              r.written == ((i % 2) == 0),
          "range read back");
    Check(r.size == (i == 1 ? uint64_t{UINT32_MAX} : i + 1u),
          "range size read back");
  }
  Check(!ring.ReadRanges(2, read), "command not noted yet");
  for (uint64_t i = 2; i <= 5; i++) {
    ring.Note(i, Dispatch(i, 1));
  }
  Check(!ring.ReadRanges(1, read), "overwritten ranges");
  Check(!ring.ReadRanges(5, read), "command noted without ranges");
}

// The largest upload scatter of a window and the window's totals.
void TestUploadScatterStats() {
  UploadScatterStats stats;
  stats.Note(34, 34 * 4096);
  stats.Note(111311, 418500000);
  stats.Note(1028, 4000000);
  const auto window = stats.Take();
  Check(window.scatters == 3 && window.pieces == 34 + 111311 + 1028 &&
            window.bytes == 34 * 4096 + 418500000 + 4000000,
        "scatter totals");
  Check(window.largest_pieces == 111311 &&
            window.largest_bytes == uint64_t{408692} * 1024u,
        "largest scatter by pieces, bytes in whole KiB");
  const auto empty = stats.Take();
  Check(empty.scatters == 0 && empty.pieces == 0 && empty.bytes == 0 &&
            empty.largest_pieces == 0 && empty.largest_bytes == 0,
        "next window starts empty");
  CheckText(FormatUploadScatters(window),
            ", upload scatters 3 (112373 pieces, 403.1 MiB), largest 111311 "
            "pieces (399.1 MiB)",
            "upload scatter line");
}

// A writer notes while a reader reads: a read either fails or returns the
// fields of one command, never a mix.
void TestConcurrentNotes() {
  Ring ring(1, 64);
  std::atomic<bool> done{false};
  std::thread writer([&] {
    for (uint64_t i = 1; i <= 2000000; i++) {
      NoteWith(ring, i,
               {.kind = Kind::Dispatch,
                .shader0 = i * 3,
                .shader1 = i * 5,
                .x = static_cast<uint32_t>(i),
                .y = static_cast<uint32_t>(i >> 32u),
                .z = static_cast<uint32_t>(i * 7),
                .address = i * 11,
                .bindless_writes = i * 13},
               Ranges({{.guest = i * 17, .device = i * 19, .size = i},
                       {.guest = i * 23,
                        .device = i * 29,
                        .size = i * 2,
                        .written = (i % 2) == 0}}));
    }
    done.store(true, std::memory_order_release);
  });
  uint64_t reads = 0;
  while (!done.load(std::memory_order_acquire)) {
    const uint64_t newest = ring.Count();
    for (uint64_t s = newest > 64 ? newest - 63 : 1; s <= newest; s++) {
      Entry entry;
      if (!ring.Read(s, entry)) {
        continue;
      }
      reads++;
      Check(entry.sequence == s && entry.tick == s &&
                entry.command.shader0 == s * 3 &&
                entry.command.shader1 == s * 5 &&
                entry.command.x == static_cast<uint32_t>(s) &&
                entry.command.z == static_cast<uint32_t>(s * 7) &&
                entry.command.address == s * 11 &&
                entry.command.bindless_writes == s * 13 &&
                entry.command.kind == Kind::Dispatch,
            "torn read");
      CommandRanges ranges;
      if (!ring.ReadRanges(s, ranges)) {
        continue;
      }
      Check(ranges.total == 2 && ranges.count == 2 &&
                ranges.ranges[0].guest == s * 17 &&
                ranges.ranges[0].device == s * 19 &&
                ranges.ranges[0].size == s && !ranges.ranges[0].written &&
                ranges.ranges[1].guest == s * 23 &&
                ranges.ranges[1].device == s * 29 &&
                ranges.ranges[1].size == s * 2 &&
                ranges.ranges[1].written == ((s % 2) == 0),
            "torn ranges read");
    }
  }
  writer.join();
  Check(reads > 0, "no reads while writing");
}

} // namespace

int main() {
  TestReportOfLostSubmission();
  TestLossFacts();
  TestBindlessCountersSinceRecording();
  TestBindlessSlotTally();
  TestUnknownCompletedTick();
  TestReadAndMarkers();
  TestOverwrittenStart();
  TestLongSubmission();
  TestShaderSummaryLimit();
  TestCheckpoints();
  TestUploadOverlaps();
  TestRangesReadBack();
  TestUploadScatterStats();
  TestConcurrentNotes();
  std::printf("CommandLogTests: all passed\n");
  return 0;
}
