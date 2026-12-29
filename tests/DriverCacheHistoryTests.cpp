#include "graphics/host_gpu/renderer/pipeline/driverCacheCoverage.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheFile.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheHistory.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheListed.h"
#include "graphics/host_gpu/renderer/pipeline/driverCacheRebuild.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Libs::Graphics::DriverCacheHistory;
namespace DriverCacheFile = Libs::Graphics::DriverCacheFile;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "DriverCacheHistoryTests: failed: %s\n", text);
    std::abort();
  }
}

std::filesystem::path TempDir() {
  auto dir = std::filesystem::temp_directory_path() /
             "kyty_driver_cache_history_tests";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

constexpr char DriverSignature[] = "KytyPC2:000010de:00002684:00000000:0123\n";

void TestBuiltAndMissed() {
  DriverCacheHistory history;
  Check(!history.Missed(0x1234), "a pipeline never given to the cache is not "
                                 "stale");
  Check(history.StaleCount() == 0, "nothing is stale yet");
  history.Built(0x1234);
  history.Built(0x1234);
  history.Built(0);
  Check(history.Size() == 1, "a pipeline is remembered once, zero never");
  Check(history.Missed(0x1234), "a miss of a pipeline the cache was given is "
                                "stale");
  Check(history.Missed(0x1234), "every such miss counts");
  Check(!history.Missed(0x5678), "another pipeline is not stale");
  Check(!history.Missed(0), "zero is never stale");
  Check(history.StaleCount() == 2, "two stale misses");
  history.Clear();
  Check(history.Size() == 0 && history.StaleCount() == 0,
        "Clear forgets the pipelines and the stale misses");
  Check(!history.Missed(0x1234), "a cleared history has nothing stale");
}

void TestSnapshotIsSorted() {
  DriverCacheHistory history;
  for (const uint64_t fingerprint : {uint64_t{9}, uint64_t{3}, uint64_t{7}}) {
    history.Built(fingerprint);
  }
  Check(history.Snapshot() == std::vector<uint64_t>{3, 7, 9},
        "the snapshot holds every fingerprint, sorted");
}

void TestRoundTrip() {
  const auto dir = TempDir();
  const auto path = DriverCacheHistory::PathFor(dir, "PPSA00000");
  Check(path.filename() == "PPSA00000.v1.built", "the file is named after the "
                                                 "title");
  const auto signature = DriverCacheHistory::Signature(DriverSignature, 0xabc);
  DriverCacheHistory history;
  Check(!history.Load(path, signature), "a missing file does not load");
  history.Built(0x1111);
  history.Built(0x2222);
  Check(DriverCacheHistory::Store(path, signature, history.Snapshot(), 3),
        "the history is stored");
  Check(!std::filesystem::exists(path.string() + ".tmp"),
        "the temporary file is renamed");

  DriverCacheHistory loaded;
  loaded.Built(0x9999);
  Check(loaded.Load(path, signature), "the history loads");
  Check(loaded.Snapshot() == std::vector<uint64_t>{0x1111, 0x2222},
        "the loaded history replaces the previous one");
  Check(loaded.StaleCount() == 3 && loaded.SessionStaleCount() == 0,
        "the stale misses of earlier sessions load");
  Check(loaded.Missed(0x2222), "a loaded pipeline is stale when missed");
  Check(loaded.StaleCount() == 4 && loaded.SessionStaleCount() == 1,
        "this session's stale misses add to them");
  loaded.Clear();
  Check(loaded.StaleCount() == 0, "Clear (a rebuilt cache) forgets them");

  // Another cache file (another payload hash) or another driver: a new history.
  DriverCacheHistory other;
  Check(
      !other.Load(path, DriverCacheHistory::Signature(DriverSignature, 0xabd)),
      "the history of another cache file does not load");
  Check(other.Size() == 0, "a history that did not load is empty");
  Check(!other.Load(path,
                    DriverCacheHistory::Signature(
                        "KytyPC2:000010de:00002684:00000001:0123\n", 0xabc)),
        "the history of another driver does not load");

  // A damaged file is ignored.
  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(-1, std::ios::end);
    file.put('\x7f');
  }
  Check(!other.Load(path, signature) && other.Size() == 0,
        "a damaged history does not load");
}

void TestCacheFilePayloadHash() {
  const auto dir = TempDir();
  const auto path = dir / "cache.bin";
  const std::vector<uint8_t> payload{1, 2, 3, 4, 5, 6, 7, 8, 9};
  uint64_t hash = 0;
  Check(DriverCacheFile::Store(path, DriverSignature, payload.data(),
                               payload.size(),
                               DriverCacheFile::DefaultChunkSize, &hash),
        "the cache file is stored");
  const auto loaded = DriverCacheFile::Load(path, DriverSignature);
  Check(loaded.status == DriverCacheFile::LoadStatus::Loaded,
        "the cache file loads");
  Check(hash != 0 && loaded.payload_hash == hash,
        "the stored and the loaded payload hash agree");
}

void TestRebuildPolicy() {
  using Libs::Graphics::DriverCacheRebuildPolicy;
  using State = DriverCacheRebuildPolicy::State;
  DriverCacheRebuildPolicy off;
  Check(!off.ShouldStart(5, false) && off.GetState() == State::Off,
        "a session without the rebuild never starts one");
  DriverCacheRebuildPolicy policy;
  policy.Enable();
  Check(policy.GetState() == State::Watching && !policy.Running(),
        "an enabled rebuild waits for a stale entry");
  Check(!policy.ShouldStart(0, false), "nothing stale: no rebuild");
  Check(!policy.ShouldStart(3, true),
        "an open precompile run delays the rebuild");
  Check(!policy.ShouldReplace(true), "nothing to replace before a start");
  Check(policy.ShouldStart(3, false), "a stale entry on record starts it");
  policy.Started();
  Check(policy.Running() && !policy.ShouldStart(3, false),
        "a running rebuild is not started again");
  Check(!policy.ShouldReplace(false),
        "the cache is replaced only once every build finished");
  Check(policy.ShouldReplace(true), "a complete rebuild replaces the cache");
  policy.Finished();
  policy.Enable();
  Check(policy.GetState() == State::Done && !policy.ShouldStart(9, false) &&
            !policy.ShouldReplace(true),
        "a session rebuilds once");
}

void TestCoverage() {
  namespace Coverage = Libs::Graphics::DriverCacheCoverage;
  using Decision = Coverage::Decision;
  const auto dir = TempDir();
  const auto path = Coverage::PathFor(dir, "PPSA00000");
  Check(path.filename() == "PPSA00000.v2.covered", "the record's file name");
  Check(!Coverage::Load(path, "x").has_value(), "no file: no coverage");
  const auto signature = Coverage::Signature(DriverSignature, 0x1234);
  Check(signature != Coverage::Signature(DriverSignature, 0x1235),
        "another cache payload has another signature");
  const Coverage::Record record{.build = 77, .entries = 10};
  Check(Coverage::Store(path, signature, record), "the record is written");
  Check(Coverage::Load(path, signature) == record,
        "the record names its build and entries");
  Check(!Coverage::Load(path, Coverage::Signature(DriverSignature, 0x9999))
             .has_value(),
        "a rewritten cache file has no coverage");
  Check(!Coverage::Load(
             path, Coverage::Signature(
                       "KytyPC2:000010de:00002684:00000001:0123\n", 0x1234))
             .has_value(),
        "another driver has no coverage");

  Coverage::Inputs in;
  in.recorded = 10;
  in.cache_loaded = true;
  in.covered = record;
  in.build = 77;
  Check(Coverage::Decide(in) == Decision::Covered,
        "a cache this build covers starts nothing");
  in.recorded = 11;
  Check(Coverage::Decide(in) == Decision::StartNewEntries,
        "an entry recorded after the last save (the session crashed) is built");
  in.recorded = 9;
  Check(Coverage::Decide(in) == Decision::Covered,
        "a manifest that lost entries starts nothing");
  in.recorded = 10;
  in.build = 78;
  Check(Coverage::Decide(in) == Decision::StartOtherBuild,
        "a cache another build filled is built again");
  in.covered.reset();
  Check(Coverage::Decide(in) == Decision::StartOtherBuild,
        "a cache without a record is built again");
  in.cache_loaded = false;
  in.covered = Coverage::Record{.build = 78, .entries = 10};
  Check(Coverage::Decide(in) == Decision::StartEmptyCache,
        "no cache data: everything is built");
  in.recorded = 0;
  Check(Coverage::Decide(in) == Decision::NothingRecorded,
        "nothing recorded: nothing to build");
  in.recorded = 10;
  in.other_run = true;
  Check(Coverage::Decide(in) == Decision::Off,
        "another run builds the records already");
  in.other_run = false;
  in.enabled = false;
  Check(Coverage::Decide(in) == Decision::Off, "--no-boot-precompile");
  in.enabled = true;
  in.build = 0;
  Check(Coverage::Decide(in) == Decision::Off,
        "an unknown build would start every session");
  Check(Coverage::Starts(Decision::StartEmptyCache) &&
            Coverage::Starts(Decision::StartOtherBuild) &&
            Coverage::Starts(Decision::StartNewEntries) &&
            !Coverage::Starts(Decision::Covered) &&
            !Coverage::Starts(Decision::Off),
        "which decisions start a run");
}

} // namespace

void TestListed() {
  namespace Listed = Libs::Graphics::DriverCacheListed;
  const auto dir = TempDir();
  const auto path = Listed::PathFor(dir, "PPSA00000");
  Check(path.filename() == "PPSA00000.v1.listed", "the listed record's name");
  const auto signature = Listed::Signature(DriverSignature, 0x1234);
  Check(!Listed::Load(path, signature, 77).has_value(),
        "no file: nothing listed");
  Check(Listed::Store(path, signature, 77, {5, 3, 5, 9}),
        "the listed record is written");
  const auto keys = Listed::Load(path, signature, 77);
  Check(keys.has_value() && *keys == std::vector<uint64_t>{3, 5, 9},
        "the record holds each key once");
  Check(!Listed::Load(path, signature, 78).has_value(),
        "another emulator build has nothing listed");
  Check(!Listed::Load(path, signature, 0).has_value() &&
            !Listed::Store(path, signature, 0, {1}),
        "an unknown build neither reads nor writes");
  Check(!Listed::Load(path, Listed::Signature(DriverSignature, 0x9999), 77)
             .has_value(),
        "a rewritten cache file has nothing listed");
  Check(Listed::Signature(DriverSignature, 0x1234) !=
            Libs::Graphics::DriverCacheCoverage::Signature(DriverSignature,
                                                           0x1234),
        "the record cannot be read as a coverage record");
  Check(Listed::Store(path, signature, 77, {}) &&
            Listed::Load(path, signature, 77)->empty(),
        "an empty record reads back empty");
  // A record whose count does not match its size is damage.
  {
    std::vector<uint64_t> payload = {77, 3, 1};
    Check(Libs::Graphics::DriverCacheFile::Store(
              path, signature,
              reinterpret_cast<const uint8_t *>(payload.data()),
              payload.size() * sizeof(uint64_t)),
          "a damaged record is written");
    Check(!Listed::Load(path, signature, 77).has_value(),
          "a damaged record lists nothing");
  }
}

int main() {
  TestBuiltAndMissed();
  TestSnapshotIsSorted();
  TestRoundTrip();
  TestCacheFilePayloadHash();
  TestRebuildPolicy();
  TestCoverage();
  TestListed();
  std::printf("DriverCacheHistoryTests: ok\n");
  return 0;
}
