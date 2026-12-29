#ifndef TESTS_UNREALTESTFILES_H_
#define TESTS_UNREALTESTFILES_H_

// Containers, shader libraries and shader binaries as Unreal Engine 5 writes
// them, for the tests that read them.

#include "graphics/shader/unrealShaderLibrary.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace UnrealTestFiles {

using namespace Libs::Graphics::UnrealShaders;
using Data = std::vector<uint8_t>;

inline void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "test failed: %s\n", text);
    std::abort();
  }
}

inline void Put(Data &data, uint64_t value, uint32_t size, bool big = false) {
  for (uint32_t i = 0; i < size; i++) {
    data.push_back(
        static_cast<uint8_t>(value >> (big ? size - 1 - i : i) * 8u));
  }
}

inline void Set(Data &data, size_t at, uint64_t value, uint32_t size) {
  for (uint32_t i = 0; i < size; i++) {
    data[at + i] = static_cast<uint8_t>(value >> i * 8u);
  }
}

inline ChunkId Id(uint64_t name, ChunkType type) {
  ChunkId id{};
  std::memcpy(id.data(), &name, sizeof(name));
  id[11] = static_cast<uint8_t>(type);
  return id;
}

// "Packing" of these tests: every byte xor 0x5a after an 0x8c, half the size
// where the second half repeats the first.
inline Data Pack(const Data &data) {
  Data packed{0x8c};
  for (size_t i = 0; i < data.size() / 2; i++)
    packed.push_back(data[i] ^ 0x5au);
  return packed;
}

inline bool Unpack(std::span<const uint8_t> packed, std::span<uint8_t> out) {
  if (packed.empty() || packed[0] != 0x8c ||
      (packed.size() - 1) * 2 != out.size()) {
    return false;
  }
  for (size_t i = 0; i < out.size(); i++) {
    out[i] = packed[1 + i % (out.size() / 2)] ^ 0x5au;
  }
  return true;
}

struct Files {
  Data toc;
  std::map<uint32_t, Data> data;

  [[nodiscard]] ReadData Reader() const {
    return [this](uint32_t partition, uint64_t offset, std::span<uint8_t> out) {
      const auto found = data.find(partition);
      if (found == data.end() || offset + out.size() > found->second.size())
        return false;
      std::copy_n(found->second.begin() + static_cast<std::ptrdiff_t>(offset),
                  out.size(), out.begin());
      return true;
    };
  }
};

constexpr uint32_t BlockSize = 64;
constexpr uint64_t PartitionSize = 256;

struct Chunk {
  ChunkId id;
  Data data;
};

// A container as the engine writes it: chunks start at a block, a block never
// crosses a partition.
inline Files MakeContainer(const std::vector<Chunk> &chunks,
                           bool compressed = false, uint8_t version = 5) {
  Files files;
  Data ids, ranges, blocks;
  uint32_t block_count = 0;
  uint64_t place = 0;
  for (const auto &chunk : chunks) {
    ids.insert(ids.end(), chunk.id.begin(), chunk.id.end());
    Put(ranges, uint64_t{block_count} * BlockSize, 5, true);
    Put(ranges, chunk.data.size(), 5, true);
    for (size_t at = 0; at < chunk.data.size(); at += BlockSize) {
      const auto size = std::min<size_t>(BlockSize, chunk.data.size() - at);
      Data block(chunk.data.begin() + static_cast<std::ptrdiff_t>(at),
                 chunk.data.begin() + static_cast<std::ptrdiff_t>(at + size));
      const bool twice =
          size % 2 == 0 && std::equal(block.begin(), block.begin() + size / 2,
                                      block.begin() + size / 2);
      const auto stored = compressed && twice ? Pack(block) : block;
      if (place % PartitionSize + stored.size() > PartitionSize) {
        place = (place / PartitionSize + 1) * PartitionSize;
      }
      Put(blocks, place, 5);
      Put(blocks, stored.size(), 3);
      Put(blocks, size, 3);
      Put(blocks, compressed && twice ? 1 : 0, 1);
      auto &file = files.data[static_cast<uint32_t>(place / PartitionSize)];
      file.resize(place % PartitionSize);
      file.insert(file.end(), stored.begin(), stored.end());
      place += stored.size();
      block_count++;
    }
  }
  auto &toc = files.toc;
  for (const char c : std::string("-==--==--==--==-"))
    toc.push_back(static_cast<uint8_t>(c));
  toc.resize(144);
  toc[16] = version;
  Set(toc, 20, 144, 4);
  Set(toc, 24, chunks.size(), 4);
  Set(toc, 28, block_count, 4);
  Set(toc, 32, 12, 4);
  Set(toc, 36, compressed ? 1 : 0, 4);
  Set(toc, 40, 32, 4);
  Set(toc, 44, BlockSize, 4);
  Set(toc, 52, files.data.size(), 4);
  toc[80] = compressed ? 1 : 0;
  Set(toc, 84, 3, 4); // perfect hash seeds
  Set(toc, 88, PartitionSize, 8);
  Set(toc, 96, 2, 4); // chunks without a perfect hash
  toc.insert(toc.end(), ids.begin(), ids.end());
  toc.insert(toc.end(), ranges.begin(), ranges.end());
  toc.resize(toc.size() + 4 * (3 + 2), 0xee);
  toc.insert(toc.end(), blocks.begin(), blocks.end());
  if (compressed) {
    Data name(32);
    std::memcpy(name.data(), "Oodle", 5);
    toc.insert(toc.end(), name.begin(), name.end());
  }
  return files;
}

inline Data Pattern(size_t size, uint8_t seed, bool twice = false) {
  Data data(size);
  for (size_t i = 0; i < size; i++) {
    const auto k = twice ? i % (BlockSize / 2) : i;
    data[i] = static_cast<uint8_t>(seed + k * 7);
  }
  return data;
}

inline Data Agc(uint8_t type, uint32_t header_size, const Data &code) {
  Data data(header_size, 0x11);
  Set(data, 0, 0x34333231, 4);
  Set(data, 4, 0x18, 4);
  Set(data, 0x40, header_size, 4);
  Set(data, 0x44, code.size(), 4);
  data[0x5a] = type;
  data.insert(data.end(), code.begin(), code.end());
  return data;
}

struct LibraryShader {
  uint8_t frequency;
  uint32_t group;
  uint32_t offset;
};

inline Data MakeLibrary(const std::vector<LibraryShader> &shaders,
                        const std::vector<ShaderLibrary::Group> &groups,
                        const std::vector<uint32_t> &indices) {
  Data data;
  Put(data, 1, 4);
  Put(data, 2, 4); // shader maps
  data.resize(data.size() + 2 * 20, 0xaa);
  Put(data, shaders.size(), 4);
  data.resize(data.size() + shaders.size() * 20, 0xbb);
  Put(data, groups.size(), 4);
  for (const auto &group : groups)
    data.insert(data.end(), group.chunk.begin(), group.chunk.end());
  Put(data, 2, 4);
  data.resize(data.size() + 2 * 8, 0xcc);
  Put(data, shaders.size(), 4);
  for (const auto &shader : shaders) {
    Put(data,
        shader.frequency | uint64_t{shader.group} << 4u |
            uint64_t{shader.offset} << 34u,
        8);
  }
  Put(data, groups.size(), 4);
  for (const auto &group : groups) {
    Put(data, group.first, 4);
    Put(data, group.count, 4);
    Put(data, group.size, 4);
    Put(data, group.packed_size, 4);
  }
  Put(data, indices.size(), 4);
  for (const auto index : indices)
    Put(data, index, 4);
  return data;
}

} // namespace UnrealTestFiles

#endif // TESTS_UNREALTESTFILES_H_
