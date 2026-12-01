#include "graphics/host_gpu/deviceAddressDirectory.h"
#include "graphics/host_gpu/deviceFault.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Libs::Graphics::DeviceFault::AddressInfo;
using Libs::Graphics::DeviceFault::AddressTypeName;
using Libs::Graphics::DeviceFault::Format;
using Libs::Graphics::DeviceFault::MaxAddressInfos;
using Libs::Graphics::DeviceFault::MaxVendorInfos;
using Libs::Graphics::DeviceFault::Record;
using Libs::Graphics::DeviceFault::VendorInfo;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "DeviceFaultTests: failed: %s\n", text);
    std::abort();
  }
}

void CheckText(const std::string &actual, const std::string &expected,
               const char *text) {
  if (actual != expected) {
    std::fprintf(stderr, "DeviceFaultTests: got:\n%s\nexpected:\n%s\n",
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

void TestTypeNames() {
  Check(std::string_view(AddressTypeName(1)) == "ReadInvalid",
        "type 1 is not ReadInvalid");
  Check(std::string_view(AddressTypeName(2)) == "WriteInvalid",
        "type 2 is not WriteInvalid");
  Check(std::string_view(AddressTypeName(3)) == "ExecuteInvalid",
        "type 3 is not ExecuteInvalid");
  Check(std::string_view(AddressTypeName(4)) == "InstructionPointerUnknown",
        "type 4 is not InstructionPointerUnknown");
  Check(std::string_view(AddressTypeName(5)) == "InstructionPointerInvalid",
        "type 5 is not InstructionPointerInvalid");
  Check(std::string_view(AddressTypeName(6)) == "InstructionPointerFault",
        "type 6 is not InstructionPointerFault");
  Check(std::string_view(AddressTypeName(7)) == "Unknown",
        "an unknown type has a name");
}

void TestRecord() {
  // A driver description fills its array; the text ends at the first NUL.
  char description[256] = "Page fault\n in \"shader\"";
  const char vendor_text[256] = "MMU fault";
  const std::vector<AddressInfo> addresses = {
      {.type = 1, .address = 0x43f55c123, .precision = 0x1000},
      {.type = 6, .address = 0x7fff0010, .precision = 0},
      {.type = 2, .address = 0x6304c0000, .precision = 3},
  };
  const std::vector<VendorInfo> vendors = {
      {.description = {vendor_text, sizeof(vendor_text)},
       .code = 0x1f,
       .data = 0xdeadbeef},
  };
  const auto text = Format({.description = {description, sizeof(description)},
                            .address_count = 3,
                            .vendor_count = 1,
                            .addresses = addresses,
                            .vendors = vendors});
  CheckText(
      text,
      "Device fault: \"Page fault? in ?shader?\", 3 address record(s), 1 "
      "vendor record(s)\n"
      "Device fault address 0: ReadInvalid at 0x000000043f55c123 (range "
      "0x000000043f55c000-0x000000043f55d000)\n"
      "Device fault address 1: InstructionPointerFault at "
      "0x000000007fff0010 (precision 0)\n"
      "Device fault address 2: WriteInvalid at 0x00000006304c0000 "
      "(precision 3)\n"
      "Device fault vendor 0: \"MMU fault\", code 0x1f, data 0xdeadbeef\n",
      "a record is not written as expected");
}

void TestEmptyRecord() {
  const auto text = Format({.description = "Device lost"});
  CheckText(text,
            "Device fault: \"Device lost\", 0 address record(s), 0 vendor "
            "record(s)\n",
            "an empty record is not one line");
}

void TestClamped() {
  // The driver reported more records than were queried: the rest are counted.
  std::vector<AddressInfo> addresses(MaxAddressInfos + 4,
                                     {.type = 1, .address = 0x1000});
  std::vector<VendorInfo> vendors(MaxVendorInfos + 2,
                                  {.description = "v", .code = 1});
  auto text = Format({.description = "many",
                      .address_count = 100,
                      .vendor_count = 50,
                      .addresses = addresses,
                      .vendors = vendors});
  Check(Count(text, ": ReadInvalid at ") == MaxAddressInfos,
        "more address records than the maximum are written");
  Check(Count(text, "\"v\", code") == MaxVendorInfos,
        "more vendor records than the maximum are written");
  Check(text.find("Device fault address records not shown: 84\n") !=
            std::string::npos,
        "the address records not shown are not counted");
  Check(text.find("Device fault vendor records not shown: 42\n") !=
            std::string::npos,
        "the vendor records not shown are not counted");
  Check(text.find(", 100 address record(s), 50 vendor record(s)") !=
            std::string::npos,
        "the reported counts are not written");

  // Fewer records filled than reported (VK_INCOMPLETE): only those are read.
  text = Format({.description = "short",
                 .address_count = 3,
                 .vendor_count = 0,
                 .addresses = std::span(addresses).first(1)});
  Check(Count(text, ": ReadInvalid at ") == 1,
        "records past the filled ones are read");
  Check(text.find("Device fault address records not shown: 2\n") !=
            std::string::npos,
        "records reported but not filled are not counted");

  // A count below the filled records limits them.
  text = Format({.description = "less",
                 .address_count = 2,
                 .vendor_count = 1,
                 .addresses = addresses,
                 .vendors = vendors});
  Check(Count(text, ": ReadInvalid at ") == 2 &&
            Count(text, "\"v\", code") == 1,
        "the reported counts do not limit the records written");
  Check(text.find("not shown") == std::string::npos,
        "records are reported missing although all were written");
}

void TestLongDescription() {
  const std::string long_text(1000, 'x');
  const auto text = Format({.description = long_text});
  Check(Count(text, "x") == 256, "a description is not cut at 256 characters");
}

using Libs::Graphics::DeviceAddressDirectory;

std::string Describe(const DeviceAddressDirectory &directory, uint32_t type,
                     uint64_t address, uint64_t precision) {
  const AddressInfo info{
      .type = type, .address = address, .precision = precision};
  return directory.DescribeFaults(std::span(&info, 1));
}

void TestDirectoryContaining() {
  DeviceAddressDirectory directory;
  const auto staging =
      directory.Add(0x330400000, 0x20000000, 0, "upload staging ring", 5);
  const auto game =
      directory.Add(0x63f000000, 0x100000, 0x8fc0000000, "game buffer", 7);
  Check(staging != DeviceAddressDirectory::NoHandle &&
            game != DeviceAddressDirectory::NoHandle,
        "a buffer is not listed");
  // The fault range (4 KiB precision) lies inside the game buffer.
  auto text = Describe(directory, 1, 0x63f080123, 0x1000);
  CheckText(text,
            "Device fault address 0 is in game buffer "
            "0x000000063f000000-0x000000063f100000 (guest 0x0000008fc0000000, "
            "created at tick 7)\n"
            "Device fault objects: buffers with a device address only (images "
            "are not listed); 0 destroyed so far, 0 never listed\n",
            "a fault inside a live buffer is not named");
  // Instruction pointer records name shader code, not data: no lines.
  Check(Describe(directory, 6, 0x63f080000, 0x1000).empty(),
        "an instruction pointer record is described");
  // A range that only touches the end of a buffer is not in it.
  text = Describe(directory, 2, 0x63f100000, 0x1000);
  Check(text.find("is in no buffer we hold") != std::string::npos,
        "a range past the end is described as inside");
  Check(text.find("nearest below: game buffer") != std::string::npos &&
            text.find(", 0x0 bytes below") != std::string::npos,
        "the nearest buffer below is not named");
  Check(text.find("nearest above") == std::string::npos,
        "a nearest buffer above is named although none exists");
  text = Describe(directory, 1, 0x48a6000, 0x1000);
  Check(text.find("nearest below") == std::string::npos &&
            text.find("nearest above: upload staging ring "
                      "0x0000000330400000-0x0000000350400000 (created at tick "
                      "5), 0x32bb59000 bytes above") != std::string::npos,
        "the nearest buffer above is not named");
}

void TestDirectoryDestroyed() {
  DeviceAddressDirectory directory;
  const auto first = directory.Add(0x63f000000, 0x100000, 0, "tile scratch", 3);
  directory.Remove(first, 40);
  // The handle is reused, and a second buffer at the same address is destroyed
  // later.
  const auto second =
      directory.Add(0x63f000000, 0x200000, 0, "image heap slot table", 41);
  Check(second == first, "a free handle is not reused");
  directory.Remove(second, 90);
  const auto text = Describe(directory, 1, 0x63f080000, 0x1000);
  CheckText(text,
            "Device fault address 0 (0x000000063f080000-0x000000063f081000) is "
            "in no buffer we hold\n"
            "Device fault address 0 was in image heap slot table "
            "0x000000063f000000-0x000000063f200000 (destroyed at tick 90)\n"
            "Device fault address 0 was in tile scratch "
            "0x000000063f000000-0x000000063f100000 (destroyed at tick 40)\n"
            "Device fault objects: buffers with a device address only (images "
            "are not listed); 2 destroyed so far, 0 never listed\n",
            "destroyed buffers are not listed newest first");
  // A label set after creation is the one reported.
  const auto named = directory.Add(0x1000000, 0x1000, 0, nullptr, 1);
  directory.SetLabel(named, "BDA page table");
  Check(Describe(directory, 1, 0x1000000, 0).find("is in BDA page table") !=
            std::string::npos,
        "a changed label is not reported");
}

void TestDirectoryLimits() {
  DeviceAddressDirectory directory;
  // An empty buffer is not listed.
  Check(directory.Add(0x1000, 0, 0, "empty", 1) ==
            DeviceAddressDirectory::NoHandle,
        "an empty range is listed");
  // The destroyed ring keeps the newest DestroyedCapacity buffers only.
  for (uint32_t i = 0; i < DeviceAddressDirectory::DestroyedCapacity + 10;
       i++) {
    directory.Remove(
        directory.Add(0x100000000 + uint64_t{i} * 0x1000, 0x1000, 0, "old", i),
        i);
  }
  Check(directory.Find(0x100000000, 0x100001000).destroyed_count == 0,
        "a destroyed buffer older than the ring is still listed");
  const auto newest =
      0x100000000 +
      uint64_t{DeviceAddressDirectory::DestroyedCapacity + 9} * 0x1000;
  Check(directory.Find(newest, newest + 0x1000).destroyed_count == 1,
        "the newest destroyed buffer is lost");
  // More matches than MaxMatches are counted, not listed.
  DeviceAddressDirectory overlap;
  for (uint32_t i = 0; i < DeviceAddressDirectory::MaxMatches + 2; i++) {
    overlap.Add(0x2000000, 0x1000, 0, "alias", i);
  }
  const auto text = Describe(overlap, 1, 0x2000000, 0x1000);
  Check(Count(text, " is in alias ") == DeviceAddressDirectory::MaxMatches &&
            text.find("is in 2 more buffers not shown") != std::string::npos,
        "matches past the limit are not counted");
  // A full directory counts the buffers it cannot list.
  DeviceAddressDirectory full;
  for (uint32_t i = 0; i < DeviceAddressDirectory::Capacity; i++) {
    full.Add(0x10000 + uint64_t{i} * 0x10, 0x10, 0, "x", 0);
  }
  Check(full.Add(0x90000000, 0x10, 0, "late", 0) ==
                DeviceAddressDirectory::NoHandle &&
            full.LeftOut() == 1,
        "a buffer past the capacity is not counted");
}

// Lookups while another thread adds and removes buffers never see a torn entry.
void TestDirectoryConcurrentLookups() {
  DeviceAddressDirectory directory;
  std::atomic<bool> stop{false};
  std::thread writer([&] {
    for (uint32_t i = 0; i < 200000; i++) {
      const auto handle =
          directory.Add(0x700000000, 0x10000, 0x8000000000 + i, "churn", i);
      directory.Remove(handle, i);
    }
    stop = true;
  });
  size_t lookups = 0;
  while (!stop.load()) {
    const auto lookup = directory.Find(0x700000000, 0x700001000);
    for (size_t i = 0; i < std::min(lookup.containing_count,
                                    DeviceAddressDirectory::MaxMatches);
         i++) {
      const auto &entry = lookup.containing[i];
      Check(entry.base == 0x700000000 && entry.size == 0x10000 &&
                entry.guest - 0x8000000000 == entry.tick,
            "a lookup saw a torn live entry");
    }
    for (size_t i = 0; i < lookup.destroyed_count; i++) {
      const auto &entry = lookup.destroyed[i];
      Check(entry.base == 0x700000000 &&
                entry.guest - 0x8000000000 == entry.tick,
            "a lookup saw a torn destroyed entry");
    }
    lookups++;
  }
  writer.join();
  Check(lookups != 0, "no lookup ran");
}

} // namespace

int main() {
  TestTypeNames();
  TestRecord();
  TestEmptyRecord();
  TestClamped();
  TestLongDescription();
  TestDirectoryContaining();
  TestDirectoryDestroyed();
  TestDirectoryLimits();
  TestDirectoryConcurrentLookups();
  std::printf("DeviceFaultTests: ok\n");
  return 0;
}
