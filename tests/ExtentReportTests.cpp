#include "graphics/host_gpu/renderer/cache/extentReport.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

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

} // namespace

int main() {
  TestDiffers();
  TestOncePerCase();
  TestLimit();
  std::printf("ExtentReportTests: ok\n");
  return 0;
}
