#ifndef EMULATOR_SRC_GRAPHICS_SHADER_SHADERPROGRAMSIZE_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_SHADERPROGRAMSIZE_H_

#include <cstdint>
#include <cstring>
#include <span>

namespace Libs::Graphics {

// The program's code and, at align16(code size), its literal buffer, as sized by the 0x30-byte
// footer that ends a binary; the whole binary when the footer is unknown.
inline uint32_t ShaderProgramSize(const uint32_t* binary, uint32_t size) {
	constexpr uint32_t FooterSize = 0x30;
	if (size < FooterSize) return size;
	// Magic, then version, code size and literal buffer size at +0x10.
	const auto* footer = binary + (size - FooterSize) / 4;
	const auto  end    = ((uint64_t {footer[5]} + 15u) & ~uint64_t {15u}) + footer[6];
	if (std::memcmp(footer, "barefoot", 8) != 0 || footer[4] != 1 || footer[5] == 0 ||
	    end % 4 != 0 || end > size - FooterSize) {
		return size;
	}
	return static_cast<uint32_t>(end);
}

// The words of a created shader binary that translation reads and pipeline records name.
inline std::span<const uint32_t> ShaderProgramWords(std::span<const uint32_t> binary) {
	return binary.first(
	    ShaderProgramSize(binary.data(), static_cast<uint32_t>(binary.size_bytes())) /
	    sizeof(uint32_t));
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_SHADER_SHADERPROGRAMSIZE_H_
