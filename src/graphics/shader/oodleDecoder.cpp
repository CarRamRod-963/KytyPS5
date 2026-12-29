#include "graphics/shader/oodleDecoder.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace Libs::Graphics {

namespace {

constexpr char Name[] = "OodleLZ_Decompress";
// The function starts within this many bytes before the place that names it.
constexpr uint64_t MaxFunctionSize = 0x4000;
// Oodle's upper bound for its decoder memory is about half of this.
constexpr size_t DecoderMemory = size_t {1} << 20u;
// Guest code has no stack probes: the pages it may use (11 KiB measured) are touched before.
constexpr size_t StackRoom = size_t {256} << 10u;

KYTY_SYSV_ABI void* GuestMemcpy(void* to, const void* from, size_t size) {
	return std::memcpy(to, from, size);
}
KYTY_SYSV_ABI void* GuestMemmove(void* to, const void* from, size_t size) {
	return std::memmove(to, from, size);
}
KYTY_SYSV_ABI void* GuestMemset(void* to, int value, size_t size) {
	return std::memset(to, value, size);
}
KYTY_SYSV_ABI void GuestStackCheckFailed() {
	std::_Exit(3);
}
uint64_t g_stack_guard = 0x5a17c0de00ff0a0dull;

uint64_t Import(std::string_view nid) {
	if (nid == "Q3VBxCXhUHs") return reinterpret_cast<uint64_t>(&GuestMemcpy);
	if (nid == "+P6FRGH4LfA") return reinterpret_cast<uint64_t>(&GuestMemmove);
	if (nid == "8zTFvBIAIN8") return reinterpret_cast<uint64_t>(&GuestMemset);
	if (nid == "Ou3iL1abvng") return reinterpret_cast<uint64_t>(&GuestStackCheckFailed);
	if (nid == "f7uOxY9mM1U") return reinterpret_cast<uint64_t>(&g_stack_guard);
	return 0;
}

__attribute__((noinline)) void TouchStack() {
	volatile uint8_t room[StackRoom];
	for (size_t i = sizeof(room); i >= 1024; i -= 1024) {
		room[i - 1] = 0;
	}
}

// `push rbp; mov rbp, rsp` behind padding, another function's end or data.
bool StartsFunction(std::span<const uint8_t> code, uint64_t at) {
	constexpr uint8_t Prologue[] = {0x55, 0x48, 0x89, 0xe5};
	if (at == 0 || code.size() - at < sizeof(Prologue) ||
	    std::memcmp(code.data() + at, Prologue, sizeof(Prologue)) != 0) {
		return false;
	}
	const auto before = code[at - 1];
	return before == 0xcc || before == 0x90 || before == 0xc3 || before == 0x00;
}

} // namespace

std::optional<uint64_t> OodleDecoder::Find(const Loader::GuestImageCopy& image) {
	const auto            bytes = image.Bytes();
	std::vector<uint64_t> names;
	for (const auto& segment: image.Segments()) {
		if (segment.executable) continue;
		const auto data = bytes.subspan(segment.address, segment.size);
		for (auto from = data.begin();;) {
			// With its terminator, and not the end of a longer text.
			const auto found = std::search(from, data.end(), std::begin(Name), std::end(Name));
			if (found == data.end()) break;
			const auto at = static_cast<uint64_t>(found - data.begin());
			if (at == 0 || data[at - 1] == 0) {
				names.push_back(segment.address + at);
			}
			from = found + 1;
		}
	}
	if (names.empty()) {
		return std::nullopt;
	}
	std::optional<uint64_t> function;
	for (const auto& segment: image.Segments()) {
		if (!segment.executable) continue;
		const auto code = bytes.subspan(segment.address, segment.size);
		for (uint64_t at = 0; at + 6 <= code.size(); at++) {
			// lea reg, [rip + offset]
			if (code[at] != 0x8d || (code[at + 1] & 0xc7u) != 5) continue;
			int32_t offset = 0;
			std::memcpy(&offset, code.data() + at + 2, sizeof(offset));
			const auto target =
			    segment.address + at + 6 + static_cast<uint64_t>(static_cast<int64_t>(offset));
			if (std::ranges::find(names, target) == names.end()) continue;
			for (auto start = at; start > 0 && at - start < MaxFunctionSize; start--) {
				if (!StartsFunction(code, start)) continue;
				if (function.has_value() && *function != segment.address + start) {
					return std::nullopt;
				}
				function = segment.address + start;
				break;
			}
		}
	}
	return function;
}

std::unique_ptr<OodleDecoder> OodleDecoder::Create(Loader::GuestImageCopy& image,
                                                   std::string&            error) {
	const auto address = Find(image);
	if (!address.has_value()) {
		error = "no Oodle decoder in the game's program";
		return nullptr;
	}
	if (!image.Relocate(Import, error)) {
		return nullptr;
	}
	std::unique_ptr<OodleDecoder> decoder(new OodleDecoder);
	decoder->m_function = reinterpret_cast<Function>(
	    const_cast<uint8_t*>(image.Bytes().data() + static_cast<size_t>(*address)));
	decoder->m_memory.resize(DecoderMemory);
	return decoder;
}

bool OodleDecoder::Decompress(std::span<const uint8_t> packed, std::span<uint8_t> out) {
	if (packed.empty() || out.empty()) {
		return false;
	}
	TouchStack();
	const auto written =
	    m_function(packed.data(), static_cast<int64_t>(packed.size()), out.data(),
	               static_cast<int64_t>(out.size()), 1, 1, 0, nullptr, 0, nullptr, nullptr,
	               m_memory.data(), static_cast<int64_t>(m_memory.size()), 3);
	return written == static_cast<int64_t>(out.size());
}

} // namespace Libs::Graphics
