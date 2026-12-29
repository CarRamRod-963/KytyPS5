#ifndef EMULATOR_SRC_GRAPHICS_SHADER_OODLEDECODER_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_OODLEDECODER_H_

#include "common/abi.h"
#include "loader/guestImageCopy.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

// The Oodle decompressor a title carries in its own program: OodleLZ_Decompress is a
// self-contained function that needs memcpy, memmove, memset and the stack check, so it runs out
// of a copy of the program (Loader::GuestImageCopy). Nothing of it ships with the emulator. The
// function is found by the one place that names it, not by an address. It is foreign code on
// input nobody vouches for: call it only in a process that may end (ShaderUnpacker).
class OodleDecoder {
public:
	// The address of OodleLZ_Decompress in the image: the only function that takes the address of
	// that name's text. None when there is no such function, or more than one.
	[[nodiscard]] static std::optional<uint64_t> Find(const Loader::GuestImageCopy& image);

	// Finds the function and relocates the image, which must outlive the decoder. Null with a
	// reason in `error` on failure.
	static std::unique_ptr<OodleDecoder> Create(Loader::GuestImageCopy& image, std::string& error);

	// Unpacks one stream into exactly out.size() bytes. Returns whether it did.
	bool Decompress(std::span<const uint8_t> packed, std::span<uint8_t> out);

private:
	// (packed, size, out, size, fuzz safe, check CRC, verbosity, window, window size, progress
	// callback, its data, decoder memory, its size, thread phase) -> bytes written, or 0.
	using Function = KYTY_SYSV_ABI int64_t (*)(const void*, int64_t, void*, int64_t, int32_t,
	                                           int32_t, int32_t, void*, int64_t, void*, void*,
	                                           void*, int64_t, int32_t);

	OodleDecoder() = default;

	Function             m_function = nullptr;
	std::vector<uint8_t> m_memory;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_SHADER_OODLEDECODER_H_
