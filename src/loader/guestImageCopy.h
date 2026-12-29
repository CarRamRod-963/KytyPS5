#ifndef EMULATOR_SRC_LOADER_GUESTIMAGECOPY_H_
#define EMULATOR_SRC_LOADER_GUESTIMAGECOPY_H_

#include "common/common.h"
#include "loader/elf.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace Loader {

// A guest program in plain host memory, beside the one the runtime linker loads and independent
// of it: no guest memory, threads, patches or symbol database. It serves host code that needs
// something out of the program file, such as a self-contained function to call. The file is
// untrusted input: a program that does not add up is refused with a reason.
class GuestImageCopy {
public:
	// The file's part of a loadable segment.
	struct Segment {
		uint64_t address    = 0;
		uint64_t size       = 0;
		bool     executable = false;
	};
	// The host address of an import by its NID; 0 leaves the import to a function that returns 0.
	using Import = std::function<uint64_t(std::string_view nid)>;

	~GuestImageCopy();
	KYTY_CLASS_NO_COPY(GuestImageCopy);

	// Reads the segments of a decrypted ELF or SELF. Null with a reason in `error` on failure.
	static std::unique_ptr<GuestImageCopy> Load(const std::filesystem::path& file,
	                                            std::string&                 error);
	// Applies the relocations, so that the program's code can run where it is.
	bool Relocate(const Import& import, std::string& error);

	// The image by program address (the file's addresses start at zero).
	[[nodiscard]] std::span<const uint8_t> Bytes() const { return {m_base, m_size}; }
	[[nodiscard]] std::span<const Segment> Segments() const { return m_segments; }

private:
	GuestImageCopy() = default;

	uint8_t*               m_base        = nullptr;
	size_t                 m_size        = 0;
	size_t                 m_mapped_size = 0;
	std::vector<Segment>   m_segments;
	std::vector<Elf64_Dyn> m_dynamic;
};

} // namespace Loader

#endif // EMULATOR_SRC_LOADER_GUESTIMAGECOPY_H_
