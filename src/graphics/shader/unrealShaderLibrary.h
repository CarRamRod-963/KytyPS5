#ifndef EMULATOR_SRC_GRAPHICS_SHADER_UNREALSHADERLIBRARY_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_UNREALSHADERLIBRARY_H_

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

// Reads the shader binaries of an Unreal Engine 5 title out of its own files: the containers
// (<name>.utoc, a table of contents, and <name>.ucas, the data), the shader libraries in them and
// the AGC shader binaries in those. The files are untrusted input: every count, offset and size is
// checked before use, and a file that does not add up is refused with a reason.
//
// This file does no decompression and no file access of its own; the caller supplies both.
namespace Libs::Graphics::UnrealShaders {

using ChunkId = std::array<uint8_t, 12>;

enum class ChunkType : uint8_t {
	ShaderCodeLibrary = 8, // the index of a shader library
	ShaderCode        = 9, // one group of shaders of a library
};

constexpr ChunkType TypeOf(const ChunkId& id) {
	return static_cast<ChunkType>(id[11]);
}

struct ChunkIdHash {
	size_t operator()(const ChunkId& id) const noexcept;
};

// Reads bytes of a container's data: partition 0 is <name>.ucas, n is <name>_s<n>.ucas. Returns
// whether all of them were read.
using ReadData = std::function<bool(uint32_t partition, uint64_t offset, std::span<uint8_t> out)>;
// Unpacks one Oodle stream into exactly out.size() bytes. Returns whether it did.
using Decompress = std::function<bool(std::span<const uint8_t> packed, std::span<uint8_t> out)>;

// The table of contents of one container.
class Container {
public:
	// Encrypted containers and unknown layouts are refused.
	static bool Parse(std::span<const uint8_t> toc, Container& container, std::string& error);

	// Every chunk, in the order of the file.
	[[nodiscard]] std::span<const ChunkId> Chunks() const { return m_ids; }
	[[nodiscard]] bool Contains(const ChunkId& id) const { return m_index.contains(id); }
	// Whether chunks are stored in packed blocks, which ReadChunk needs `decompress` for.
	[[nodiscard]] bool Compressed() const { return m_compressed; }

	bool ReadChunk(const ChunkId& id, const ReadData& read, const Decompress& decompress,
	               std::vector<uint8_t>& data, std::string& error) const;

private:
	struct Range {
		uint64_t offset = 0;
		uint64_t size   = 0;
	};
	struct Block {
		uint64_t offset      = 0;
		uint32_t stored_size = 0;
		uint32_t size        = 0;
		uint8_t  method      = 0;
	};

	std::vector<ChunkId>                               m_ids;
	std::vector<Range>                                 m_ranges;
	std::vector<Block>                                 m_blocks;
	std::vector<bool>                                  m_method_is_oodle; // [0] = stored
	std::unordered_map<ChunkId, uint32_t, ChunkIdHash> m_index;
	uint64_t                                           m_partition_size = 0;
	uint32_t                                           m_block_size     = 0;
	bool                                               m_compressed     = false;
};

// The index of one shader library ("ShaderArchive-<name>").
struct ShaderLibrary {
	struct Shader {
		uint8_t  frequency = 0; // EShaderFrequency
		uint32_t group     = 0;
		uint32_t offset    = 0; // in the unpacked group
	};
	struct Group {
		ChunkId  chunk {};
		uint32_t first       = 0; // of its shaders in `indices`
		uint32_t count       = 0;
		uint32_t size        = 0;
		uint32_t packed_size = 0; // = size: not packed
	};

	std::vector<Shader>   shaders;
	std::vector<Group>    groups;
	std::vector<uint32_t> indices;

	static bool Parse(std::span<const uint8_t> data, ShaderLibrary& library, std::string& error);

	// Unpacks a group's chunk. A group that is stored unpacked is copied.
	static bool Unpack(const Group& group, std::span<const uint8_t> chunk,
	                   const Decompress& decompress, std::vector<uint8_t>& data);

	// Calls for each shader of an unpacked group with its bytes (the engine's data around the AGC
	// binaries included). Returns false, before any call, when the offsets do not add up.
	bool
	ForEachShader(const Group& group, std::span<const uint8_t> data,
	              const std::function<void(const Shader&, std::span<const uint8_t>)>& func) const;
};

// An AGC shader binary: the header sceAgcCreateShader takes and the code it points to.
struct AgcBinary {
	uint8_t                  type = 0; // Prospero::ShaderBinaryType
	std::span<const uint8_t> header;
	std::span<const uint8_t> code;
};

// Finds the AGC binaries in one shader's bytes. Their bytes need not be aligned in memory.
// Returns how many there were.
size_t ForEachAgcBinary(std::span<const uint8_t>                     shader,
                        const std::function<void(const AgcBinary&)>& func);

// What the shaders that lie in a program itself can be: a linker puts their headers into one place
// and their code, at 256-byte addresses and ending with its footer, into another, so that a header
// only tells its code's size. Calls `func` for every place of every footer that fits a header;
// which of them are shaders their content has to tell. Returns how many there were.
size_t
ForEachProgramShader(std::span<const std::span<const uint8_t>>                          data,
                     const std::function<void(uint8_t type, std::span<const uint8_t>)>& func);

} // namespace Libs::Graphics::UnrealShaders

#endif // EMULATOR_SRC_GRAPHICS_SHADER_UNREALSHADERLIBRARY_H_
