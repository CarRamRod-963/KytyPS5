#include "UnrealTestFiles.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/host_gpu/renderer/pipeline/programManifest.h"
#include "graphics/host_gpu/renderer/pipeline/shaderUnpacker.h"
#include "graphics/shader/oodleDecoder.h"
#include "loader/elf.h"
#include "loader/guestImageCopy.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace UnrealTestFiles;
using Libs::Graphics::OodleDecoder;
using Libs::Graphics::ShaderCodeId;
using Libs::Graphics::ShaderCodeStore;
using Loader::GuestImageCopy;
namespace Unpacker = Libs::Graphics::ShaderUnpacker;
using Unpacker::Outcome;

std::filesystem::path Folder() {
  return std::filesystem::temp_directory_path() / "kyty_shader_unpacker_tests";
}

void Write(const std::filesystem::path &path, const Data &data) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(data.data()),
             static_cast<std::streamsize>(data.size()));
}

// The test's decompressor as guest code, UnrealTestFiles::Unpack in the calling
// convention of OodleLZ_Decompress. `name` is the distance from its lea to the
// text that names it.
Data DecoderCode(int32_t name) {
  Data code = {0x55, 0x48, 0x89, 0xe5, 0x48, 0x8d, 0x05};
  Put(code, static_cast<uint32_t>(name), 4);
  const uint8_t rest[] = {
      0x31, 0xc0,                   // xor eax, eax
      0x80, 0x3f, 0x8c,             // cmp byte [rdi], 0x8c
      0x75, 0x2e,                   // jne end
      0x48, 0xff, 0xce,             // dec rsi
      0x4c, 0x8d, 0x04, 0x36,       // lea r8, [rsi + rsi]
      0x49, 0x39, 0xc8,             // cmp r8, rcx
      0x75, 0x22,                   // jne end
      0x4c, 0x8d, 0x14, 0x32,       // lea r10, [rdx + rsi]
      0x48, 0x39, 0xf0,             // loop: cmp rax, rsi
      0x74, 0x16,                   // je done
      0x44, 0x8a, 0x4c, 0x07, 0x01, // mov r9b, [rdi + rax + 1]
      0x41, 0x80, 0xf1, 0x5a,       // xor r9b, 0x5a
      0x44, 0x88, 0x0c, 0x02,       // mov [rdx + rax], r9b
      0x45, 0x88, 0x0c, 0x02,       // mov [r10 + rax], r9b
      0x48, 0xff, 0xc0,             // inc rax
      0xeb, 0xe5,                   // jmp loop
      0x4c, 0x89, 0xc0,             // done: mov rax, r8
      0x5d, 0xc3,                   // end: pop rbp; ret
  };
  code.insert(code.end(), std::begin(rest), std::end(rest));
  return code;
}

constexpr uint64_t DataAddress = 0x4000;
constexpr uint64_t DataOffset = 0x1000; // in the ELF
constexpr uint64_t CodeOffset = 0x400;
constexpr uint64_t FunctionAddress = 0x21;
constexpr uint64_t NameAddress = DataAddress + 1;
constexpr uint64_t PointerAddress = DataAddress + 0x20;
constexpr uint64_t ImportAddress = DataAddress + 0x28;
constexpr uint64_t UnknownAddress = DataAddress + 0x30;
constexpr uint64_t StringsAddress = DataAddress + 0x40;
constexpr uint64_t SymbolsAddress = DataAddress + 0x80;
constexpr uint64_t RelaAddress = DataAddress + 0x100;
constexpr uint64_t JmpRelAddress = DataAddress + 0x140;
constexpr uint64_t DynamicAddress = DataAddress + 0x200;
constexpr uint64_t ImageSize = 0x5000;

struct ProgramOptions {
  bool named = true;   // the decoder's name is there
  uint32_t copies = 1; // functions that name it
  Data shader;         // a shader binary among its data
};

// A small program with everything a title's has: code, data, relocations.
Data MakeProgram(const ProgramOptions &options = {}) {
  Data code(FunctionAddress, 0xcc);
  for (uint32_t i = 0; i < options.copies; i++) {
    const auto lea_end = code.size() + 11;
    const auto function =
        DecoderCode(static_cast<int32_t>(NameAddress - lea_end));
    code.insert(code.end(), function.begin(), function.end());
    code.push_back(0xcc);
  }
  Data data(0x300);
  const char *name =
      options.named ? "OodleLZ_Decompress" : "OodleLZ_Decompresx";
  std::memcpy(data.data() + NameAddress - DataAddress, name, 19);
  const auto at = [](uint64_t address) { return address - DataAddress; };
  std::memcpy(data.data() + at(StringsAddress) + 1, "Q3VBxCXhUHs#A#B", 16);
  std::memcpy(data.data() + at(StringsAddress) + 17, "unknown#A#B", 12);
  Set(data, at(SymbolsAddress) + 24, 1, 4);
  Set(data, at(SymbolsAddress) + 48, 17, 4);
  const auto rela = [&](uint64_t entry, uint64_t target, uint32_t type,
                        uint32_t symbol, uint64_t addend) {
    Set(data, at(entry), target, 8);
    Set(data, at(entry) + 8, uint64_t{symbol} << 32u | type, 8);
    Set(data, at(entry) + 16, addend, 8);
  };
  rela(RelaAddress, PointerAddress, 8, 0, FunctionAddress);
  rela(RelaAddress + 24, UnknownAddress, 6, 2, 0);
  rela(JmpRelAddress, ImportAddress, 7, 1, 0);
  uint64_t dynamic = at(DynamicAddress);
  for (const auto &[tag, value] :
       std::vector<std::pair<uint64_t, uint64_t>>{{5, StringsAddress},
                                                  {10, 0x40},
                                                  {6, SymbolsAddress},
                                                  {7, RelaAddress},
                                                  {8, 48},
                                                  {23, JmpRelAddress},
                                                  {2, 24},
                                                  {0, 0}}) {
    Set(data, dynamic, tag, 8);
    Set(data, dynamic + 8, value, 8);
    dynamic += 16;
  }
  if (!options.shader.empty()) {
    // The header and the code of a linked shader lie apart.
    const auto shader = Agc(3, 0x60, options.shader);
    data.insert(data.end(), shader.begin(), shader.begin() + 0x60);
    data.resize(0x500);
    data.insert(data.end(), options.shader.begin(), options.shader.end());
    data.resize(data.size() + 20);
  }

  Data elf(CodeOffset);
  const uint8_t ident[] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 9};
  std::memcpy(elf.data(), ident, sizeof(ident));
  Set(elf, 16, 0xfe10, 2);
  Set(elf, 18, 62, 2);
  Set(elf, 20, 1, 4);
  Set(elf, 32, 64, 8); // program headers
  Set(elf, 52, 64, 2);
  Set(elf, 54, 56, 2);
  Set(elf, 56, 3, 2);
  const auto header = [&](uint32_t index, uint32_t type, uint32_t flags,
                          uint64_t offset, uint64_t address, uint64_t file_size,
                          uint64_t memory_size) {
    const auto h = 64 + index * 56;
    Set(elf, h, type, 4);
    Set(elf, h + 4, flags, 4);
    Set(elf, h + 8, offset, 8);
    Set(elf, h + 16, address, 8);
    Set(elf, h + 32, file_size, 8);
    Set(elf, h + 40, memory_size, 8);
  };
  header(0, 1, 5, CodeOffset, 0, code.size(), code.size());
  header(1, 1, 6, DataOffset, DataAddress, data.size(),
         ImageSize - DataAddress);
  header(2, 2, 6, DataOffset + at(DynamicAddress), DynamicAddress, 0x80, 0x80);
  elf.insert(elf.end(), code.begin(), code.end());
  elf.resize(DataOffset);
  elf.insert(elf.end(), data.begin(), data.end());
  return elf;
}

// The same program in a SELF: headers, then the segments one after another.
Data MakeSelf(const Data &elf) {
  Data self;
  const uint8_t magic[] = {0x4f, 0x15, 0x3d, 0x1d, 0, 1, 1, 0x12};
  self.insert(self.end(), std::begin(magic), std::end(magic));
  self.resize(32 + 2 * 32);
  Set(self, 24, 2, 2);
  self.insert(self.end(), elf.begin(), elf.begin() + 0x200);
  for (uint32_t i = 0; i < 2; i++) {
    uint64_t offset = 0;
    uint64_t size = 0;
    std::memcpy(&offset, elf.data() + 64 + i * 56 + 8, 8);
    std::memcpy(&size, elf.data() + 64 + i * 56 + 32, 8);
    Set(self, 32 + i * 32, 0x800u | uint64_t{i} << 20u, 8);
    Set(self, 32 + i * 32 + 8, self.size(), 8);
    Set(self, 32 + i * 32 + 16, size, 8);
    Set(self, 32 + i * 32 + 24, size, 8);
    const auto from = elf.begin() + static_cast<std::ptrdiff_t>(offset);
    self.insert(self.end(), from, from + static_cast<std::ptrdiff_t>(size));
  }
  Set(self, 16, self.size(), 8);
  return self;
}

void TestImage() {
  const auto path = Folder() / "program.bin";
  const auto elf = MakeProgram();
  std::string error;
  for (const auto &file : {elf, MakeSelf(elf)}) {
    Write(path, file);
    const auto image = GuestImageCopy::Load(path, error);
    Check(image != nullptr, "an ELF and a SELF are loaded");
    Check(image->Bytes().size() == ImageSize && image->Segments().size() == 2 &&
              image->Segments()[0].executable &&
              !image->Segments()[1].executable,
          "the segments are where the program wants them");
    const auto bytes = image->Bytes();
    Check(bytes[FunctionAddress] == 0x55 && bytes[NameAddress] == 'O' &&
              bytes[ImageSize - 1] == 0,
          "the contents are in place and the rest is zero");
    Check(OodleDecoder::Find(*image) == FunctionAddress,
          "the function that names itself is found");
    const auto import = [](std::string_view nid) -> uint64_t {
      return nid == "Q3VBxCXhUHs" ? 0x1234u : 0u;
    };
    Check(image->Relocate(import, error), "the program is relocated");
    const auto word = [&](uint64_t address) {
      uint64_t value = 0;
      std::memcpy(&value, bytes.data() + address, sizeof(value));
      return value;
    };
    Check(word(PointerAddress) ==
              reinterpret_cast<uint64_t>(bytes.data()) + FunctionAddress,
          "addresses of the program move with it");
    Check(word(ImportAddress) == 0x1234u && word(UnknownAddress) != 0,
          "imports are resolved by NID, unknown ones to a function");
  }
}

void TestDecoder() {
  const auto path = Folder() / "decoder.bin";
  std::string error;
  Write(path, MakeProgram());
  auto image = GuestImageCopy::Load(path, error);
  const auto decoder = OodleDecoder::Create(*image, error);
  Check(decoder != nullptr, "the decoder is created");
  auto data = Pattern(500, 3);
  data.insert(data.end(), data.begin(), data.begin() + 500);
  Data out(data.size());
  Check(decoder->Decompress(Pack(data), out) && out == data,
        "the program's own code unpacks");
  out.resize(out.size() - 2);
  Check(!decoder->Decompress(Pack(data), out) &&
            !decoder->Decompress({}, out) &&
            !decoder->Decompress(Pack(data), std::span<uint8_t>{}),
        "a stream of another size does not");

  Write(path, MakeProgram({.named = false}));
  image = GuestImageCopy::Load(path, error);
  Check(image != nullptr && OodleDecoder::Create(*image, error) == nullptr &&
            !error.empty(),
        "a program without the name has no decoder");
  Write(path, MakeProgram({.copies = 0}));
  image = GuestImageCopy::Load(path, error);
  Check(!OodleDecoder::Find(*image).has_value(),
        "a name nothing refers to is no decoder");
  Write(path, MakeProgram({.copies = 2}));
  image = GuestImageCopy::Load(path, error);
  Check(!OodleDecoder::Find(*image).has_value(),
        "two functions with the name are none");
}

void TestDamagedProgram() {
  const auto path = Folder() / "damaged.bin";
  const auto elf = MakeProgram();
  std::string error;
  const auto loads = [&](const Data &file) {
    Write(path, file);
    error.clear();
    const auto image = GuestImageCopy::Load(path, error);
    const bool ok = image != nullptr && image->Relocate({}, error) &&
                    OodleDecoder::Find(*image).has_value();
    Check(ok || image != nullptr || !error.empty(), "a refusal has a reason");
    return ok;
  };
  const auto refused = [&](size_t at, uint64_t value, uint32_t size) {
    auto file = elf;
    Set(file, at, value, size);
    return !loads(file);
  };
  Check(loads(elf), "the undamaged program is read");
  Check(!loads({}) && !loads(Data(20)), "no program is refused");
  Check(refused(0, 0, 1) && refused(18, 3, 2) && refused(54, 57, 2) &&
            refused(56, 0xffff, 2) && refused(32, ~uint64_t{0}, 8),
        "a damaged header is refused");
  const auto data_header = 64 + 56;
  Check(refused(data_header + 16, ~uint64_t{0}, 8) &&
            refused(data_header + 40, uint64_t{1} << 40u, 8) &&
            refused(data_header + 40, uint64_t{3} << 30u, 8) &&
            refused(data_header + 32, 0x100000, 8) &&
            refused(data_header + 8, ~uint64_t{0}, 8),
        "a segment that leaves the file or the address space is refused");
  const auto in_file = [](uint64_t address) {
    return DataOffset + address - DataAddress;
  };
  Check(refused(in_file(RelaAddress), ImageSize - 7, 8) &&
            refused(in_file(RelaAddress), ~uint64_t{0}, 8) &&
            refused(in_file(JmpRelAddress) + 12, 0x7fffffff, 4) &&
            refused(in_file(SymbolsAddress) + 24, 0xffffff, 4),
        "a relocation that leaves the image is refused");
  Check(refused(in_file(DynamicAddress) + 8, ~uint64_t{0}, 8) &&
            refused(in_file(DynamicAddress) + 4 * 16 + 8, 0x10000, 8),
        "a table that leaves the image is refused");
  // Every byte of the headers and tables: refused or not, nothing is read or
  // written outside the image.
  const auto self = MakeSelf(elf);
  for (const auto &[file, begin, end] :
       {std::tuple{elf, size_t{0}, size_t{64 + 3 * 56}},
        std::tuple{elf, size_t{in_file(StringsAddress)},
                   size_t{in_file(DynamicAddress) + 0x80}},
        std::tuple{self, size_t{0}, size_t{96}}}) {
    for (size_t at = begin; at < end; at++) {
      for (const uint8_t bits : {0xff, 0x80, 0x01}) {
        auto damaged = file;
        damaged[at] ^= bits;
        (void)loads(damaged);
      }
    }
  }
  for (size_t size = 0; size < elf.size(); size += 13) {
    (void)loads(
        Data(elf.begin(), elf.begin() + static_cast<std::ptrdiff_t>(size)));
  }
}

std::vector<uint32_t> Words(const Data &data) {
  std::vector<uint32_t> words(data.size() / 4);
  std::memcpy(words.data(), data.data(), data.size());
  return words;
}

// The code of a linked shader ends with its footer.
Data Linked(size_t size, uint8_t seed) {
  auto code = Pattern(size, seed);
  code.resize(size + 0x30);
  std::memcpy(code.data() + size, "barefoot", 8);
  return code;
}

// A game folder: a program with one shader of its own, and a container whose
// library holds two groups of shaders, the first one packed.
struct Game {
  Data embedded = Linked(112, 40);
  Data first = Pattern(128, 50);
  Data second = Pattern(96, 60);
  Data third = Pattern(32, 70);
  std::filesystem::path folder;
  std::filesystem::path toc;
  std::filesystem::path data;

  explicit Game(const char *name, bool oodle = true) {
    folder = Folder() / name;
    std::filesystem::remove_all(folder);
    Write(folder / "eboot.bin",
          MakeProgram({.named = oodle, .shader = embedded}));
    // Packing needs a group whose second half repeats the first.
    auto group = Agc(0, 0x60, first);
    group.insert(group.end(), group.begin(),
                 group.begin() + static_cast<std::ptrdiff_t>(group.size()));
    auto other = Agc(1, 0x90, second);
    const auto offset = static_cast<uint32_t>(other.size());
    const auto last = Agc(0, 0x60, third);
    other.insert(other.end(), last.begin(), last.end());
    const auto packed = Pack(group);
    const auto size = static_cast<uint32_t>(group.size());
    const auto other_size = static_cast<uint32_t>(other.size());
    const auto id = [](uint64_t n) { return Id(n, ChunkType::ShaderCode); };
    const auto library =
        MakeLibrary({{5, 0, 0}, {5, 0, size / 2}, {3, 1, 0}, {5, 1, offset}},
                    {{id(7), 0, 2, size, static_cast<uint32_t>(packed.size())},
                     {id(8), 2, 2, other_size, other_size}},
                    {0, 1, 2, 3});
    const auto files =
        MakeContainer({{Id(1, ChunkType::ShaderCodeLibrary), library},
                       {id(7), packed},
                       {id(8), other}});
    // Dumps differ in the case of names.
    const auto paks = folder / "guest" / "Content" / "paks";
    toc = paks / "chunk0.UTOC";
    data = paks / "chunk0.ucas";
    Write(toc, files.toc);
    for (const auto &[partition, bytes] : files.data) {
      Write(partition == 0
                ? data
                : paks / ("chunk0_s" + std::to_string(partition) + ".ucas"),
            bytes);
    }
    std::filesystem::create_directories(folder / "sce_sys");
  }

  [[nodiscard]] Unpacker::Names All() const {
    return {ShaderCodeId::Of(Words(embedded)), ShaderCodeId::Of(Words(first)),
            ShaderCodeId::Of(Words(second)), ShaderCodeId::Of(Words(third))};
  }
};

void TestUnpack() {
  const Game game("unpack");
  std::vector<std::pair<uint8_t, std::vector<uint32_t>>> got;
  const auto sink = [&](uint8_t type, std::span<const uint32_t> code) {
    got.emplace_back(type, std::vector<uint32_t>(code.begin(), code.end()));
  };
  const auto unpack = [&](const Unpacker::Names &names) {
    got.clear();
    return Unpacker::Unpack(game.folder, game.folder / "eboot.bin", names,
                            sink);
  };
  auto report = unpack(game.All());
  Check(report.outcome == Outcome::Unpacked && report.counts.libraries == 1 &&
            report.counts.groups == 2 && report.counts.damaged == 0 &&
            report.counts.wanted == 4 && report.counts.found == 4,
        "every shader of the program and the containers is found");
  Check(got.size() == 4 && got[0].first == 3 &&
            got[0].second == Words(game.embedded) &&
            got[1].second == Words(game.first) && got[2].first == 1 &&
            got[2].second == Words(game.second) &&
            got[3].second == Words(game.third),
        "each is passed on once, with its type");
  report = unpack({ShaderCodeId::Of(Words(game.third))});
  Check(report.counts.found == 1 && got.size() == 1 &&
            got[0].second == Words(game.third),
        "only wanted shaders are kept");
  Check(unpack({}).outcome == Outcome::NoList, "no names, nothing to do");

  const Game foreign("foreign", false);
  Check(Unpacker::Unpack(foreign.folder, foreign.folder / "eboot.bin",
                         game.All(), sink)
                .outcome == Outcome::NoDecoder,
        "a title without the decoder is declined");
  Check(
      Unpacker::Unpack(game.folder, game.folder / "none.bin", game.All(), sink)
              .outcome == Outcome::BadProgram,
      "a missing program is declined");
  Check(Unpacker::Unpack(game.folder / "sce_sys", game.folder / "eboot.bin",
                         game.All(), sink)
                .outcome == Outcome::NoContainers,
        "a title that is not Unreal's is declined");
}

void TestDamagedContainers() {
  const Game good("damaged");
  std::ifstream file(good.toc, std::ios::binary);
  const Data toc((std::istreambuf_iterator<char>(file)), {});
  file.close();
  std::ifstream data_file(good.data, std::ios::binary);
  const Data data((std::istreambuf_iterator<char>(data_file)), {});
  data_file.close();
  const auto wanted = good.All();
  const auto run = [&] {
    uint64_t kept = 0;
    const auto report = Unpacker::Unpack(
        good.folder, good.folder / "eboot.bin", wanted,
        [&](uint8_t, std::span<const uint32_t> code) {
          Check(wanted.contains(ShaderCodeId::Of(code)),
                "damaged files never give a shader that was not asked for");
          kept++;
        });
    Check(kept == report.counts.found, "the report counts what was kept");
    return report;
  };
  Check(run().counts.found == 4, "the undamaged files");
  for (size_t at = 0; at < toc.size(); at++) {
    auto damaged = toc;
    damaged[at] ^= 0xffu;
    Write(good.toc, damaged);
    (void)run();
  }
  Write(good.toc, toc);
  for (size_t at = 0; at < data.size(); at++) {
    auto damaged = data;
    damaged[at] ^= 0xffu;
    Write(good.data, damaged);
    (void)run();
  }
  Write(good.data, Data(data.begin(), data.begin() + 40));
  Check(run().outcome == Outcome::BadContainer, "cut data is no library");
  std::filesystem::remove(good.data);
  Check(run().outcome == Outcome::BadContainer, "missing data is no library");
  Write(good.data, data);
  Write(good.toc, {1, 2, 3});
  Check(run().outcome == Outcome::BadContainer, "no container is no library");
}

std::filesystem::path WriteList(const char *name,
                                const std::vector<Data> &shaders) {
  Libs::Graphics::ProgramManifest programs;
  for (const auto &shader : shaders) {
    Libs::Graphics::ComputeProgramRecord record;
    record.code = std::make_shared<std::vector<uint32_t>>(Words(shader));
    record.shader_hash = ShaderCodeId::Of(*record.code).hash;
    record.user_data_count = 4;
    record.input.threads_num[0] = 64;
    record.input.threads_num[1] = 1;
    record.input.threads_num[2] = 1;
    programs.Add(record);
  }
  const auto path = Folder() / name;
  std::filesystem::remove(path);
  Check(Libs::Graphics::PipelineList::Write(
            path, Libs::Graphics::PipelineList::FromManifests(
                      "TEST00001", &programs, nullptr, nullptr)),
        "the list is written");
  return path;
}

void TestPrepare() {
  const Game game("prepare");
  const auto cache = Folder() / "cache";
  std::filesystem::remove_all(cache);
  Unpacker::Request request{
      .game_folder = game.folder,
      .program = game.folder / "eboot.bin",
      .cache_folder = cache,
      .title_id = "TEST00001",
      .game_version = "01.00",
      .lists = {WriteList("first.kyplist", {game.first, game.third})},
      .emulator = "emulator"};
  uint32_t runs = 0;
  bool ends = true;
  bool works = true;
  const Unpacker::RunTool run = [&](const std::vector<std::string> &args) {
    runs++;
    Check(args[0] == "emulator" && args[1] == "--unpack-shaders",
          "the emulator is started as the tool");
    if (works) {
      Check(Unpacker::ToolMain(std::span(args).subspan(2)) == 0, "the tool");
    } else {
      // What a process that died half way leaves behind.
      Write(Common::PathFromUtf8(args[4]), Pattern(100, 1));
    }
    return ends;
  };
  const auto store_path = ShaderCodeStore::PathFor(cache, "TEST00001");
  const auto stored = [&] { return ShaderCodeStore(store_path).Size(); };
  const auto clean = [&] {
    for (const auto &entry : std::filesystem::directory_iterator(cache)) {
      if (entry.path().string().find("unpacking") != std::string::npos)
        return false;
    }
    return true;
  };
  Unpacker::Prepare(request, run);
  Check(runs == 1 && stored() == 2 && clean(),
        "the listed shaders are in the store and nothing else is left");
  Unpacker::Prepare(request, run);
  Check(runs == 1, "it is done once");
  {
    ShaderCodeStore store(store_path);
    store.Add(1, Words(Pattern(40, 9)));
  }
  Unpacker::Prepare(request, run);
  Check(runs == 1, "a store that grew is fine");
  std::filesystem::remove(store_path);
  Unpacker::Prepare(request, run);
  Check(runs == 2 && stored() == 2, "a store that was deleted is filled again");
  request.lists.push_back(WriteList("second.kyplist", {game.embedded}));
  Unpacker::Prepare(request, run);
  Check(runs == 3 && stored() == 3, "another list is unpacked for");
  request.game_version = "01.01";
  Unpacker::Prepare(request, run);
  Check(runs == 4, "a game update is unpacked for");

  works = false;
  request.game_version = "01.02";
  for (uint32_t i = 1; i <= Unpacker::MaxTries + 2; i++) {
    ends = i != 2; // one of them hangs instead
    Unpacker::Prepare(request, run);
    Check(runs == 4 + std::min(i, Unpacker::MaxTries) && stored() == 3 &&
              clean(),
          "a process that fails is tried a few times and changes nothing");
  }
  works = true;
  ends = true;
  Write(request.program, MakeProgram({.named = false}));
  runs = 0;
  Unpacker::Prepare(request, run);
  Unpacker::Prepare(request, run);
  Check(runs == 1, "a definite answer is not asked for again");
  std::filesystem::remove(request.program);
  Unpacker::Prepare(request, run);
  request.lists.clear();
  Unpacker::Prepare(request, run);
  Check(runs == 1, "nothing runs without a program or without a list");
}

void TestReports() {
  const auto path = Folder() / "report";
  const Unpacker::Report report{.outcome = Outcome::DoesNotUnpack,
                                .counts = {1, 2, 3, 4, 5, 6}};
  Check(Unpacker::WriteReport(path, report) &&
            Unpacker::ReadReport(path) == report,
        "a report reads back");
  Check(Unpacker::WriteReport(path, {.outcome = Outcome::Crashed}) &&
            !Unpacker::ReadReport(path).has_value(),
        "a process does not report its own crash");
  Write(path, Pattern(80, 1));
  Check(!Unpacker::ReadReport(path).has_value(), "damage is not a report");

  using Unpacker::ShouldRun;
  using Unpacker::Stamp;
  Check(ShouldRun({}, 0), "without a stamp it runs");
  Check(!ShouldRun(Stamp{Outcome::Unpacked, 1, 100}, 100) &&
            ShouldRun(Stamp{Outcome::Unpacked, 9, 100}, 99),
        "it runs again for a smaller store");
  Check(!ShouldRun(Stamp{Outcome::NoDecoder, 1, 0}, 0),
        "a definite answer stands");
  Check(ShouldRun(Stamp{Outcome::Crashed, Unpacker::MaxTries - 1, 0}, 0) &&
            !ShouldRun(Stamp{Outcome::Crashed, Unpacker::MaxTries, 0}, 0),
        "a crash is tried again a few times");
}

} // namespace

int main() {
  std::filesystem::remove_all(Folder());
  std::filesystem::create_directories(Folder());
  TestImage();
  TestDecoder();
  TestDamagedProgram();
  TestUnpack();
  TestDamagedContainers();
  TestPrepare();
  TestReports();
  std::filesystem::remove_all(Folder());
  std::puts("ShaderUnpackerTests: passed");
  return 0;
}
