#include "UnrealTestFiles.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace UnrealTestFiles;
void TestContainer() {
  const Chunk a{Id(1, ChunkType::ShaderCodeLibrary), Pattern(200, 3)};
  const Chunk b{Id(2, ChunkType::ShaderCode), Pattern(1, 9)};
  const Chunk c{Id(3, ChunkType::ShaderCode), Pattern(300, 77)};
  const Chunk none{Id(4, ChunkType::ShaderCode), {}};
  const auto files = MakeContainer({a, b, c, none});
  Check(files.data.size() == 3, "the test data spans partitions");
  Container container;
  std::string error;
  Check(Container::Parse(files.toc, container, error), "a container is read");
  Check(container.Chunks().size() == 4 && !container.Compressed(),
        "all chunks are listed");
  Check(TypeOf(container.Chunks()[0]) == ChunkType::ShaderCodeLibrary,
        "the chunk type is the last byte of the id");
  Data data;
  for (const auto &chunk : {a, b, c, none}) {
    Check(container.ReadChunk(chunk.id, files.Reader(), {}, data, error) &&
              data == chunk.data,
          "a chunk is read across blocks and partitions");
  }
  Check(!container.ReadChunk(Id(5, ChunkType::ShaderCode), files.Reader(), {},
                             data, error),
        "an unknown chunk is refused");
  auto cut = files;
  cut.data.at(2).pop_back();
  Check(!container.ReadChunk(c.id, cut.Reader(), {}, data, error),
        "missing data is refused");

  // A chunk inside another one's blocks: ids and offset+size entries follow the
  // header, one per chunk.
  auto inside = files;
  const auto entry = 144 + 4 * 12 + 1 * 10;
  Data range;
  Put(range, 70, 5, true);
  Put(range, 100, 5, true);
  std::copy(range.begin(), range.end(), inside.toc.begin() + entry);
  Check(Container::Parse(inside.toc, container, error) &&
            container.ReadChunk(b.id, files.Reader(), {}, data, error) &&
            data == Data(a.data.begin() + 70, a.data.begin() + 170),
        "a chunk may start and end inside a block");
  // The first block's stored size, after the tables of 4 chunks and 5 seeds.
  auto shorter = files;
  Set(shorter.toc, 144 + 4 * 22 + 5 * 4 + 5, 63, 3);
  Check(Container::Parse(shorter.toc, container, error) &&
            !container.ReadChunk(a.id, files.Reader(), {}, data, error),
        "a stored block shorter than its contents is refused");
}

void TestCompressedContainer() {
  const Chunk a{Id(1, ChunkType::ShaderCode), Pattern(192, 3, true)};
  const Chunk b{Id(2, ChunkType::ShaderCode), Pattern(100, 5)};
  auto files = MakeContainer({a, b}, true);
  Container container;
  std::string error;
  Data data;
  Check(Container::Parse(files.toc, container, error) && container.Compressed(),
        "a compressed container is read");
  for (const auto &chunk : {a, b}) {
    Check(container.ReadChunk(chunk.id, files.Reader(), Unpack, data, error) &&
              data == chunk.data,
          "packed and stored blocks are read");
  }
  Check(!container.ReadChunk(a.id, files.Reader(), {}, data, error),
        "packed blocks need a decompressor");
  files.data.at(0)[0] = 0;
  Check(!container.ReadChunk(a.id, files.Reader(), Unpack, data, error),
        "a block that does not unpack is refused");
  // Another method than Oodle.
  std::memcpy(files.toc.data() + files.toc.size() - 32, "Zlib\0", 5);
  Check(Container::Parse(files.toc, container, error) &&
            container.ReadChunk(b.id, files.Reader(), Unpack, data, error) &&
            !container.ReadChunk(a.id, files.Reader(), Unpack, data, error),
        "only stored blocks are read with an unknown method");
}

void TestDamagedContainer() {
  const Chunk a{Id(1, ChunkType::ShaderCode), Pattern(200, 3)};
  const auto files = MakeContainer({a});
  Container container;
  std::string error;
  Data data;
  const auto refused = [&](size_t at, uint64_t value, uint32_t size) {
    auto toc = files.toc;
    Set(toc, at, value, size);
    return !Container::Parse(toc, container, error);
  };
  Check(refused(0, 0, 1), "the magic is checked");
  Check(refused(16, 2, 1), "containers without partitions are refused");
  Check(refused(80, 2, 1) && error == "encrypted container",
        "encrypted containers are refused by name");
  Check(refused(24, 0xffffffff, 4) && refused(28, 0xffffffff, 4) &&
            refused(84, 0xffffffff, 4) && refused(96, 0xffffffff, 4),
        "counts past the file are refused");
  Check(refused(44, 0, 4) && refused(88, 0, 8), "zero sizes are refused");
  for (size_t size = 0; size < files.toc.size(); size++) {
    Check(!Container::Parse(std::span(files.toc).first(size), container, error),
          "a cut table of contents is refused");
  }
  // Every byte of the tables damaged: never past the end, whatever it reads.
  for (size_t at = 144; at < files.toc.size(); at++) {
    auto toc = files.toc;
    toc[at] ^= 0xffu;
    if (Container::Parse(toc, container, error)) {
      for (const auto &id : container.Chunks()) {
        (void)container.ReadChunk(id, files.Reader(), Unpack, data, error);
      }
    }
  }
}

void TestLibrary() {
  const auto id = [](uint64_t name) { return Id(name, ChunkType::ShaderCode); };
  // Shader 1 comes first in group 0; an offset above 2^28 needs all 30 bits.
  const auto data =
      MakeLibrary({{5, 0, 40}, {3, 0, 0}, {15, 1, 0x3fffffff}, {0, 1, 0}},
                  {{id(7), 0, 2, 100, 51}, {id(8), 2, 1, 60, 60}}, {1, 0, 3});
  ShaderLibrary library;
  std::string error;
  Check(ShaderLibrary::Parse(data, library, error), "a library is read");
  Check(library.shaders.size() == 4 && library.groups.size() == 2 &&
            library.shaders[0].frequency == 5 &&
            library.shaders[0].offset == 40 && library.shaders[2].group == 1 &&
            library.shaders[2].offset == 0x3fffffff &&
            library.groups[1].chunk == id(8),
        "the fields are where the engine writes them");

  auto half = Pattern(50, 1);
  Data group = half;
  group.insert(group.end(), half.begin(), half.end());
  Data out;
  Check(ShaderLibrary::Unpack(library.groups[0], Pack(group), Unpack, out) &&
            out == group,
        "a packed group is unpacked");
  Check(!ShaderLibrary::Unpack(library.groups[0], Pack(group), {}, out),
        "a packed group needs a decompressor");
  auto padded = Pattern(60, 9);
  padded.push_back(0);
  Check(ShaderLibrary::Unpack(library.groups[1], padded, {}, out) &&
            out == Pattern(60, 9),
        "a group stored unpacked is copied");
  Check(!ShaderLibrary::Unpack(library.groups[1], Pattern(59, 9), {}, out),
        "a short chunk is refused");

  std::vector<std::pair<uint8_t, size_t>> seen;
  Check(library.ForEachShader(
            library.groups[0], group,
            [&](const ShaderLibrary::Shader &shader,
                std::span<const uint8_t> bytes) {
              Check(bytes.data() == group.data() + shader.offset,
                    "a shader starts at its offset");
              seen.emplace_back(shader.frequency, bytes.size());
            }) &&
            seen == std::vector<std::pair<uint8_t, size_t>>{{3, 40}, {5, 60}},
        "shaders end where the next one starts, the last at the group's end");
  const auto none = [](const ShaderLibrary::Shader &,
                       std::span<const uint8_t>) {
    Check(false, "no shader of a damaged group is passed on");
  };
  Check(!library.ForEachShader(library.groups[0], std::span(group).first(99),
                               none),
        "a group of another size is refused");
  std::swap(library.indices[0], library.indices[1]);
  Check(!library.ForEachShader(library.groups[0], group, none),
        "offsets that go back are refused");
  std::swap(library.indices[0], library.indices[1]);
  library.shaders[0].offset = 100;
  Check(!library.ForEachShader(library.groups[0], group, none),
        "an offset past the group is refused");
}

void TestDamagedLibrary() {
  const auto id = Id(7, ChunkType::ShaderCode);
  const std::vector<LibraryShader> shaders{{5, 0, 0}, {3, 0, 40}};
  ShaderLibrary library;
  std::string error;
  const auto refused = [&](const Data &data) {
    return !ShaderLibrary::Parse(data, library, error);
  };
  const auto good = MakeLibrary(shaders, {{id, 0, 2, 100, 51}}, {0, 1});
  Check(!refused(good), "the undamaged library is read");
  Check(refused(MakeLibrary(shaders, {{id, 1, 2, 100, 51}}, {0, 1})),
        "a group past the index list is refused");
  Check(refused(MakeLibrary(shaders, {{id, 0, 2, 100, 51}}, {0, 2})),
        "an unknown shader is refused");
  Check(refused(MakeLibrary({{5, 1, 0}}, {{id, 0, 1, 100, 51}}, {0})),
        "an unknown group is refused");
  Check(refused(MakeLibrary(shaders, {{id, 0, 2, 0x7fffffff, 51}}, {0, 1})),
        "a group of an absurd size is refused");
  auto version = good;
  version[0] = 2;
  Check(refused(version), "another version is refused");
  for (size_t size = 0; size < good.size(); size++) {
    Check(refused(Data(good.begin(),
                       good.begin() + static_cast<std::ptrdiff_t>(size))),
          "a cut library is refused");
  }
}

void TestAgcBinaries() {
  const auto one = Pattern(64, 1);
  const auto two = Pattern(32, 2);
  Data shader = Pattern(13, 5); // engine data before, and an odd address
  const auto first = Agc(0, 0x60, one);
  const auto second = Agc(1, 0x90, two);
  shader.insert(shader.end(), first.begin(), first.end());
  shader.insert(shader.end(), second.begin(), second.end());
  shader.resize(shader.size() + 9, 0x77);
  std::vector<std::pair<uint8_t, Data>> seen;
  const auto note = [&](const AgcBinary &binary) {
    Check(binary.header[0] == '1' &&
              binary.header.data() + binary.header.size() == binary.code.data(),
          "the header comes with the code");
    seen.emplace_back(binary.type,
                      Data(binary.code.begin(), binary.code.end()));
  };
  Check(ForEachAgcBinary(shader, note) == 2 && seen.size() == 2 &&
            seen[0] == std::pair{uint8_t{0}, one} &&
            seen[1] == std::pair{uint8_t{1}, two},
        "both binaries of a shader are found");
  for (size_t size = 0; size < first.size(); size++) {
    Check(ForEachAgcBinary(std::span(first).first(size), note) == 0,
          "a cut binary is not found");
  }
  const auto refused = [&](size_t at, uint64_t value, uint32_t size) {
    auto data = first;
    Set(data, at, value, size);
    return ForEachAgcBinary(data, note) == 0;
  };
  Check(refused(0x5a, 9, 1), "an unknown type is not a binary");
  Check(refused(0x44, 0, 4) && refused(0x44, 62, 4) &&
            refused(0x44, 0xfffffffc, 4) && refused(0x40, 0xffffffff, 4) &&
            refused(0x40, 0x20, 4),
        "impossible sizes are not a binary");
  // A header that turns out to be none does not hide the next one.
  Data stray = {0x31, 0x32, 0x33, 0x34, 0x18, 0, 0, 0};
  stray.insert(stray.end(), first.begin(), first.end());
  seen.clear();
  Check(ForEachAgcBinary(stray, note) == 1 && seen[0].second == one,
        "a stray magic is skipped");
}

void TestProgramShaders() {
  // Two headers in one place, their code in another, 256-byte aligned and
  // ending with the footer.
  Data headers(5, 0x99);
  Data code;
  std::vector<Data> shaders;
  for (const uint8_t type : {0, 1}) {
    auto shader = Pattern(200 + type * 100, static_cast<uint8_t>(9 + type));
    std::memcpy(shader.data() + shader.size() - 0x30, "barefoot", 8);
    const auto header = Agc(type, 0x90, shader);
    headers.insert(headers.end(), header.begin(), header.begin() + 0x90);
    code.insert(code.end(), shader.begin(), shader.end());
    code.resize((code.size() + 255) / 256 * 256);
    shaders.push_back(shader);
  }
  std::vector<std::pair<uint8_t, Data>> seen;
  const auto note = [&](uint8_t type, std::span<const uint8_t> bytes) {
    seen.emplace_back(type, Data(bytes.begin(), bytes.end()));
  };
  const auto find = [&](std::span<const uint8_t> a,
                        std::span<const uint8_t> b) {
    seen.clear();
    const std::span<const uint8_t> data[] = {a, b};
    return ForEachProgramShader(data, note);
  };
  Check(find(headers, code) == 2 &&
            seen[0] == std::pair{uint8_t{0}, shaders[0]} &&
            seen[1] == std::pair{uint8_t{1}, shaders[1]},
        "shaders are found where a footer fits a header");
  Check(find(code, headers) == 2, "whatever comes first");
  Check(find(headers, std::span(code).first(256 + 299)) == 1,
        "a cut footer is not one");
  Check(find(code, code) == 0, "no header, no shader");
  auto moved = code;
  moved.insert(moved.begin(), 4, 0);
  Check(find(headers, moved) == 0, "code starts at 256 bytes");
}

} // namespace

int main() {
  TestContainer();
  TestCompressedContainer();
  TestDamagedContainer();
  TestLibrary();
  TestDamagedLibrary();
  TestAgcBinaries();
  TestProgramShaders();
  std::puts("UnrealShaderLibraryTests: passed");
  return 0;
}
