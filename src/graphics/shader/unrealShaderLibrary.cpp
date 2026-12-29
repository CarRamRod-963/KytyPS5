#include "graphics/shader/unrealShaderLibrary.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <set>
#include <string_view>
#include <utility>

namespace Libs::Graphics::UnrealShaders {

namespace {

constexpr std::string_view TocMagic       = "-==--==--==--==-";
constexpr uint32_t         TocHeaderSize  = 144;
constexpr uint32_t         TocBlockSize   = 12;
constexpr uint8_t          TocMinVersion  = 3; // partitions, which place the data
constexpr uint8_t          FlagCompressed = 1;
constexpr uint8_t          FlagEncrypted  = 2;

constexpr uint32_t LibraryVersion = 1;
// Far above any real group (Saros: 1 MiB) and chunk; keeps a damaged size from allocating wildly.
constexpr uint32_t MaxGroupSize = 64u << 20u;
constexpr uint64_t MaxChunkSize = 256ull << 20u;

constexpr uint32_t AgcMagic        = 0x34333231;
constexpr uint32_t AgcVersion      = 0x18;
constexpr uint32_t AgcHeaderSizeAt = 0x40; // Shader::header_size, then shader_size
constexpr uint32_t AgcTypeAt       = 0x5a; // Shader::type
constexpr uint32_t AgcMinHeader    = 0x60;
constexpr uint8_t  AgcTypeCount    = 9;

// Little-endian values out of bytes; past the end it returns 0 and Failed() stays true.
class Bytes {
public:
	explicit Bytes(std::span<const uint8_t> data): m_data(data) {}

	[[nodiscard]] bool   Failed() const { return m_failed; }
	[[nodiscard]] size_t Left() const { return m_data.size() - m_offset; }

	std::span<const uint8_t> Take(uint64_t size) {
		if (m_failed || size > Left()) {
			m_failed = true;
			return {};
		}
		const auto bytes = m_data.subspan(m_offset, static_cast<size_t>(size));
		m_offset += static_cast<size_t>(size);
		return bytes;
	}
	// `count` elements of `size` bytes; the product cannot overflow.
	std::span<const uint8_t> TakeArray(uint32_t count, uint32_t size) {
		return Take(uint64_t {count} * size);
	}
	uint32_t U32() {
		const auto bytes = Take(4);
		return bytes.empty() ? 0 : static_cast<uint32_t>(Little(bytes));
	}
	static uint64_t Little(std::span<const uint8_t> bytes) {
		uint64_t value = 0;
		for (size_t i = bytes.size(); i-- > 0;)
			value = value << 8u | bytes[i];
		return value;
	}
	static uint64_t Big(std::span<const uint8_t> bytes) {
		uint64_t value = 0;
		for (const auto byte: bytes)
			value = value << 8u | byte;
		return value;
	}

private:
	std::span<const uint8_t> m_data;
	size_t                   m_offset = 0;
	bool                     m_failed = false;
};

ChunkId ToChunkId(std::span<const uint8_t> bytes) {
	ChunkId id {};
	std::copy_n(bytes.begin(), id.size(), id.begin());
	return id;
}

bool Refuse(std::string& error, const char* reason) {
	error = reason;
	return false;
}

} // namespace

size_t ChunkIdHash::operator()(const ChunkId& id) const noexcept {
	uint64_t name  = 0; // already a hash
	uint32_t index = 0;
	std::memcpy(&name, id.data(), sizeof(name));
	std::memcpy(&index, id.data() + sizeof(name), sizeof(index));
	return static_cast<size_t>(name ^ (uint64_t {index} * 0x9e3779b97f4a7c15ull));
}

bool Container::Parse(std::span<const uint8_t> toc, Container& container, std::string& error) {
	container = {};
	if (toc.size() < TocHeaderSize ||
	    std::memcmp(toc.data(), TocMagic.data(), TocMagic.size()) != 0) {
		return Refuse(error, "not a container");
	}
	const auto u32 = [&](size_t offset) {
		return static_cast<uint32_t>(Bytes::Little(toc.subspan(offset, 4)));
	};
	const auto version        = toc[16];
	const auto header_size    = u32(20);
	const auto chunks         = u32(24);
	const auto blocks         = u32(28);
	const auto block_entry    = u32(32);
	const auto methods        = u32(36);
	const auto method_length  = u32(40);
	const auto block_size     = u32(44);
	const auto flags          = toc[80];
	const auto hash_seeds     = u32(84);
	const auto partition_size = Bytes::Little(toc.subspan(88, 8));
	const auto without_hash   = u32(96);
	if (version < TocMinVersion || header_size < TocHeaderSize || header_size > toc.size() ||
	    block_entry != TocBlockSize || block_size == 0 || partition_size == 0) {
		return Refuse(error, "unknown container layout");
	}
	if ((flags & FlagEncrypted) != 0) {
		return Refuse(error, "encrypted container");
	}

	Bytes      bytes(toc.subspan(header_size));
	const auto ids    = bytes.TakeArray(chunks, 12);
	const auto ranges = bytes.TakeArray(chunks, 10);
	bytes.TakeArray(hash_seeds, 4);
	bytes.TakeArray(without_hash, 4);
	const auto block_table = bytes.TakeArray(blocks, TocBlockSize);
	const auto names       = bytes.TakeArray(methods, method_length);
	if (bytes.Failed()) {
		return Refuse(error, "damaged container");
	}

	container.m_block_size     = block_size;
	container.m_partition_size = partition_size;
	container.m_compressed     = (flags & FlagCompressed) != 0;
	container.m_method_is_oodle.push_back(false);
	for (uint32_t i = 0; i < methods; i++) {
		const auto name = names.subspan(size_t {i} * method_length, method_length);
		const auto end  = std::find(name.begin(), name.end(), uint8_t {0});
		container.m_method_is_oodle.push_back(
		    std::string_view(reinterpret_cast<const char*>(name.data()),
		                     static_cast<size_t>(end - name.begin())) == "Oodle");
	}
	container.m_blocks.reserve(blocks);
	for (uint32_t i = 0; i < blocks; i++) {
		const auto entry = block_table.subspan(size_t {i} * TocBlockSize, TocBlockSize);
		container.m_blocks.push_back(
		    {.offset      = Bytes::Little(entry.first(5)),
		     .stored_size = static_cast<uint32_t>(Bytes::Little(entry.subspan(5, 3))),
		     .size        = static_cast<uint32_t>(Bytes::Little(entry.subspan(8, 3))),
		     .method      = entry[11]});
	}
	container.m_ids.reserve(chunks);
	container.m_ranges.reserve(chunks);
	container.m_index.reserve(chunks);
	for (uint32_t i = 0; i < chunks; i++) {
		const auto range = ranges.subspan(size_t {i} * 10, 10);
		container.m_ids.push_back(ToChunkId(ids.subspan(size_t {i} * 12, 12)));
		container.m_ranges.push_back(
		    {.offset = Bytes::Big(range.first(5)), .size = Bytes::Big(range.subspan(5, 5))});
		container.m_index.try_emplace(container.m_ids.back(), i);
	}
	return true;
}

bool Container::ReadChunk(const ChunkId& id, const ReadData& read, const Decompress& decompress,
                          std::vector<uint8_t>& data, std::string& error) const {
	data.clear();
	const auto found = m_index.find(id);
	if (found == m_index.end()) {
		return Refuse(error, "chunk not in the container");
	}
	const auto& range = m_ranges[found->second];
	if (range.size > MaxChunkSize) {
		return Refuse(error, "chunk too large");
	}
	// Chunks are placed in the unpacked data, which is cut into blocks of one size.
	const auto end = range.offset + range.size;
	if (range.size != 0 && (end - 1) / m_block_size >= m_blocks.size()) {
		return Refuse(error, "chunk past the end of the container");
	}
	data.reserve(static_cast<size_t>(range.size));
	std::vector<uint8_t> stored;
	std::vector<uint8_t> unpacked;
	for (auto offset = range.offset; offset < end;) {
		const auto& block = m_blocks[static_cast<size_t>(offset / m_block_size)];
		const auto  skip  = offset % m_block_size;
		const auto  size  = std::min<uint64_t>(end - offset, m_block_size - skip);
		if (skip + size > block.size || block.method >= m_method_is_oodle.size() ||
		    (block.method == 0 && block.stored_size < block.size)) {
			return Refuse(error, "damaged container block");
		}
		if (block.method != 0 && (!m_method_is_oodle[block.method] || !decompress)) {
			return Refuse(error, "container block packed with an unknown method");
		}
		stored.resize(block.stored_size);
		if (!read(static_cast<uint32_t>(block.offset / m_partition_size),
		          block.offset % m_partition_size, stored)) {
			return Refuse(error, "container data cannot be read");
		}
		const auto* bytes = &stored;
		if (block.method != 0) {
			unpacked.resize(block.size);
			if (!decompress(stored, unpacked)) {
				return Refuse(error, "container block does not unpack");
			}
			bytes = &unpacked;
		}
		const auto first = bytes->begin() + static_cast<std::ptrdiff_t>(skip);
		data.insert(data.end(), first, first + static_cast<std::ptrdiff_t>(size));
		offset += size;
	}
	return true;
}

bool ShaderLibrary::Parse(std::span<const uint8_t> data, ShaderLibrary& library,
                          std::string& error) {
	library = {};
	Bytes bytes(data);
	if (bytes.U32() != LibraryVersion) {
		return Refuse(error, "unknown shader library version");
	}
	// Arrays: a count, then the elements.
	const auto array = [&](uint32_t element) { return bytes.TakeArray(bytes.U32(), element); };
	array(20); // hashes of the shader maps
	array(20); // hashes of the shaders
	const auto chunks = array(12);
	array(8); // the shader maps
	const auto shaders = array(8);
	const auto groups  = array(16);
	const auto indices = array(4);
	if (bytes.Failed() || chunks.size() / 12 != groups.size() / 16) {
		return Refuse(error, "damaged shader library");
	}

	library.indices.reserve(indices.size() / 4);
	for (size_t i = 0; i < indices.size(); i += 4) {
		library.indices.push_back(static_cast<uint32_t>(Bytes::Little(indices.subspan(i, 4))));
	}
	const auto group_count = groups.size() / 16;
	library.shaders.reserve(shaders.size() / 8);
	for (size_t i = 0; i < shaders.size(); i += 8) {
		// 4 bits frequency, 30 bits group, 30 bits offset.
		const auto bits  = Bytes::Little(shaders.subspan(i, 8));
		const auto group = static_cast<uint32_t>(bits >> 4u & 0x3fffffffu);
		if (group >= group_count) {
			return Refuse(error, "damaged shader library");
		}
		library.shaders.push_back({.frequency = static_cast<uint8_t>(bits & 0xfu),
		                           .group     = group,
		                           .offset    = static_cast<uint32_t>(bits >> 34u)});
	}
	Bytes entries(groups);
	for (size_t i = 0; i < group_count; i++) {
		Group group;
		group.chunk       = ToChunkId(chunks.subspan(i * 12, 12));
		group.first       = entries.U32();
		group.count       = entries.U32();
		group.size        = entries.U32();
		group.packed_size = entries.U32();
		if (uint64_t {group.first} + group.count > library.indices.size() ||
		    group.size > MaxGroupSize || group.packed_size > MaxGroupSize) {
			return Refuse(error, "damaged shader library");
		}
		library.groups.push_back(group);
	}
	for (const auto index: library.indices) {
		if (index >= library.shaders.size()) {
			return Refuse(error, "damaged shader library");
		}
	}
	return true;
}

bool ShaderLibrary::Unpack(const Group& group, std::span<const uint8_t> chunk,
                           const Decompress& decompress, std::vector<uint8_t>& data) {
	data.clear();
	if (group.size == 0 || group.packed_size == 0 || chunk.size() < group.packed_size) {
		return false;
	}
	const auto packed = chunk.first(group.packed_size);
	if (group.size == group.packed_size) {
		data.assign(packed.begin(), packed.end());
		return true;
	}
	data.resize(group.size);
	return decompress && decompress(packed, data);
}

bool ShaderLibrary::ForEachShader(
    const Group& group, std::span<const uint8_t> data,
    const std::function<void(const Shader&, std::span<const uint8_t>)>& func) const {
	if (data.size() != group.size || uint64_t {group.first} + group.count > indices.size()) {
		return false;
	}
	const auto members  = std::span(indices).subspan(group.first, group.count);
	uint32_t   previous = 0;
	for (const auto index: members) {
		if (index >= shaders.size() || shaders[index].offset < previous ||
		    shaders[index].offset >= group.size) {
			return false;
		}
		previous = shaders[index].offset;
	}
	for (size_t i = 0; i < members.size(); i++) {
		const auto& shader = shaders[members[i]];
		const auto  end    = i + 1 < members.size() ? shaders[members[i + 1]].offset : group.size;
		func(shader, data.subspan(shader.offset, end - shader.offset));
	}
	return true;
}

namespace {

struct AgcHeader {
	uint64_t header_size = 0;
	uint64_t code_size   = 0;
	uint8_t  type        = 0;
};

// Moves `left` to the next bytes that look like a shader's header. False at the end.
bool NextAgcHeader(std::span<const uint8_t>& left, AgcHeader& header) {
	constexpr uint8_t Start[8] = {AgcMagic & 0xffu,
	                              AgcMagic >> 8u & 0xffu,
	                              AgcMagic >> 16u & 0xffu,
	                              AgcMagic >> 24u,
	                              AgcVersion,
	                              0,
	                              0,
	                              0};
	while (left.size() >= AgcMinHeader) {
		const auto found =
		    std::search(left.begin(), left.end(), std::begin(Start), std::end(Start));
		left = left.subspan(static_cast<size_t>(found - left.begin()));
		if (left.size() < AgcMinHeader) {
			break;
		}
		header.header_size = Bytes::Little(left.subspan(AgcHeaderSizeAt, 4));
		header.code_size   = Bytes::Little(left.subspan(AgcHeaderSizeAt + 4, 4));
		header.type        = left[AgcTypeAt];
		if (header.header_size >= AgcMinHeader && header.header_size <= left.size() &&
		    header.code_size != 0 && header.code_size % 4 == 0 && header.type < AgcTypeCount) {
			return true;
		}
		left = left.subspan(sizeof(Start));
	}
	return false;
}

} // namespace

size_t ForEachAgcBinary(std::span<const uint8_t>                     shader,
                        const std::function<void(const AgcBinary&)>& func) {
	size_t    count = 0;
	AgcHeader header;
	for (auto left = shader; NextAgcHeader(left, header);) {
		// The code follows its header.
		const auto header_size = static_cast<size_t>(header.header_size);
		if (header.code_size > left.size() - header_size) {
			left = left.subspan(sizeof(uint64_t));
			continue;
		}
		const auto code_size = static_cast<size_t>(header.code_size);
		func({.type   = header.type,
		      .header = left.first(header_size),
		      .code   = left.subspan(header_size, code_size)});
		count++;
		left = left.subspan(header_size + code_size);
	}
	return count;
}

size_t
ForEachProgramShader(std::span<const std::span<const uint8_t>>                          data,
                     const std::function<void(uint8_t type, std::span<const uint8_t>)>& func) {
	constexpr char   Footer[]      = "barefoot";
	constexpr size_t FooterText    = sizeof(Footer) - 1;
	constexpr size_t FooterSize    = 0x30;
	constexpr size_t CodeAlignment = 256;

	std::set<std::pair<uint64_t, uint8_t>> sizes;
	for (auto left: data) {
		for (AgcHeader header; NextAgcHeader(left, header);) {
			sizes.emplace(header.code_size, header.type);
			left = left.subspan(static_cast<size_t>(header.header_size));
		}
	}
	size_t count = 0;
	for (const auto bytes: data) {
		for (auto from = bytes.begin();;) {
			const auto found = std::search(from, bytes.end(), Footer, Footer + FooterText);
			const auto end   = static_cast<size_t>(found - bytes.begin()) + FooterSize;
			if (end > bytes.size()) {
				break;
			}
			for (const auto& [size, type]: sizes) {
				if (size > end) break;
				const auto start = end - static_cast<size_t>(size);
				if (size > FooterSize && start % CodeAlignment == 0) {
					func(type, bytes.subspan(start, static_cast<size_t>(size)));
					count++;
				}
			}
			from = found + FooterText;
		}
	}
	return count;
}

} // namespace Libs::Graphics::UnrealShaders
