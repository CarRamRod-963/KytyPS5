#include "loader/guestImageCopy.h"

#include "common/abi.h"
#include "common/file.h"
#include "common/virtualMemory.h"

#include <algorithm>
#include <cstring>
#include <optional>

namespace Loader {

namespace {

// Far above any program (Saros: 199 MiB); keeps a damaged header from mapping without end.
constexpr uint64_t MaxImageSize     = uint64_t {2} << 30u;
constexpr uint32_t MaxHeaders       = 64;
constexpr uint64_t MaxDynamicSize   = uint64_t {1} << 20u;
constexpr uint64_t SelfSegmentFlag  = 0x800; // The segment holds a program header's bytes.
constexpr uint64_t MappingAlignment = 0x10000;

// Any free range will do: the image is position independent.
constexpr uint64_t FirstAddress = 0x0000'2000'0000'0000;
constexpr uint64_t AddressStep  = uint64_t {1} << 36u;
constexpr uint32_t AddressTries = 64;

bool Refuse(std::string& error, const char* reason) {
	error = reason;
	return false;
}

// The program file: an ELF, or one in a SELF whose segments are stored as they are.
class ProgramFile {
public:
	bool Open(const std::filesystem::path& path, std::string& error) {
		if (!m_file.Open(path, Common::File::Mode::Read) || m_file.IsInvalid()) {
			return Refuse(error, "the program file cannot be opened");
		}
		SelfHeader self {};
		uint64_t   elf = 0;
		if (Read(0, &self, sizeof(self)) && IsSelf(self)) {
			m_self_size = self.file_size;
			m_self.resize(self.segments_num);
			if (!Read(sizeof(self), m_self.data(), m_self.size() * sizeof(SelfSegment))) {
				return Refuse(error, "damaged program file");
			}
			elf = sizeof(self) + m_self.size() * sizeof(SelfSegment);
		}
		Elf64_Ehdr header {};
		if (!Read(elf, &header, sizeof(header)) ||
		    std::memcmp(header.e_ident,
		                "\x7f"
		                "ELF",
		                4) != 0 ||
		    header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_ident[EI_DATA] != ELFDATA2LSB ||
		    header.e_machine != EM_X86_64) {
			return Refuse(error, "not a program for this machine");
		}
		if (header.e_phentsize != sizeof(Elf64_Phdr) || header.e_phnum == 0 ||
		    header.e_phnum > MaxHeaders || header.e_phoff > m_file.Size()) {
			return Refuse(error, "damaged program file");
		}
		m_headers.resize(header.e_phnum);
		if (!Read(elf + header.e_phoff, m_headers.data(), m_headers.size() * sizeof(Elf64_Phdr))) {
			return Refuse(error, "damaged program file");
		}
		return true;
	}

	[[nodiscard]] std::span<const Elf64_Phdr> Headers() const { return m_headers; }

	// The bytes of the file that `header` names.
	bool ReadSegment(const Elf64_Phdr& header, uint8_t* out) {
		const auto at = Locate(header);
		return at.has_value() && Read(*at, out, header.p_filesz);
	}

private:
	static bool IsSelf(const SelfHeader& self) {
		constexpr uint8_t Ps4[4] = {0x4f, 0x15, 0x3d, 0x1d};
		constexpr uint8_t Ps5[4] = {0x54, 0x14, 0xf5, 0xee};
		return std::memcmp(self.ident, Ps4, sizeof(Ps4)) == 0 ||
		       std::memcmp(self.ident, Ps5, sizeof(Ps5)) == 0;
	}

	bool Read(uint64_t offset, void* out, uint64_t size) {
		const auto file_size = m_file.Size();
		if (offset > file_size || size > file_size - offset || !m_file.Seek(offset)) {
			return false;
		}
		constexpr uint64_t Piece = uint64_t {64} << 20u;
		for (uint64_t done = 0; done < size;) {
			const auto piece = static_cast<uint32_t>(std::min(size - done, Piece));
			uint32_t   read  = 0;
			m_file.Read(static_cast<uint8_t*>(out) + done, piece, &read);
			if (read != piece) {
				return false;
			}
			done += piece;
		}
		return true;
	}

	// Where the file holds the bytes of a program header. A SELF stores whole segments, and the
	// headers inside them (dynamic, relro) by their place in the ELF.
	[[nodiscard]] std::optional<uint64_t> Locate(const Elf64_Phdr& header) const {
		if (m_self.empty()) {
			return header.p_offset;
		}
		for (const auto& segment: m_self) {
			const auto index = segment.type >> 20u & 0xfffu;
			if ((segment.type & SelfSegmentFlag) == 0 || index >= m_headers.size()) {
				continue;
			}
			const auto& owner = m_headers[static_cast<size_t>(index)];
			if (header.p_offset < owner.p_offset ||
			    header.p_offset - owner.p_offset >= owner.p_filesz) {
				continue;
			}
			const auto skip = header.p_offset - owner.p_offset;
			if (segment.compressed_size != segment.decompressed_size ||
			    segment.decompressed_size != owner.p_filesz ||
			    header.p_filesz > owner.p_filesz - skip) {
				return std::nullopt;
			}
			return segment.offset + skip;
		}
		// Data some tools append behind the SELF.
		if (m_file.Size() >= m_self_size && m_file.Size() - m_self_size == header.p_filesz) {
			return m_self_size;
		}
		return std::nullopt;
	}

	Common::File             m_file;
	std::vector<SelfSegment> m_self;
	uint64_t                 m_self_size = 0;
	std::vector<Elf64_Phdr>  m_headers;
};

// What an import without a host address runs.
KYTY_SYSV_ABI uint64_t ReturnZero() {
	return 0;
}

} // namespace

GuestImageCopy::~GuestImageCopy() {
	if (m_base != nullptr) {
		(void)Common::VirtualMemory::Free(reinterpret_cast<uint64_t>(m_base), m_mapped_size);
	}
}

std::unique_ptr<GuestImageCopy> GuestImageCopy::Load(const std::filesystem::path& path,
                                                     std::string&                 error) {
	ProgramFile file;
	if (!file.Open(path, error)) {
		return nullptr;
	}
	std::unique_ptr<GuestImageCopy> image(new GuestImageCopy);
	uint64_t                        size = 0;
	for (const auto& header: file.Headers()) {
		if (header.p_type != PT_LOAD) {
			continue;
		}
		const auto length = std::max(header.p_memsz, header.p_filesz);
		if (header.p_vaddr > MaxImageSize || length > MaxImageSize - header.p_vaddr) {
			error = "damaged program file";
			return nullptr;
		}
		size = std::max(size, header.p_vaddr + length);
	}
	if (size == 0) {
		error = "the program file has nothing to load";
		return nullptr;
	}
	const auto mapped = (size + MappingAlignment - 1) & ~(MappingAlignment - 1);
	for (uint32_t i = 0; i < AddressTries && image->m_base == nullptr; i++) {
		const auto address = FirstAddress + i * AddressStep;
		if (Common::VirtualMemory::AllocFixed(address, mapped,
		                                      Common::VirtualMemory::Mode::ExecuteReadWrite)) {
			image->m_base        = reinterpret_cast<uint8_t*>(address);
			image->m_size        = static_cast<size_t>(size);
			image->m_mapped_size = static_cast<size_t>(mapped);
		}
	}
	if (image->m_base == nullptr) {
		error = "no memory for the program";
		return nullptr;
	}
	for (const auto& header: file.Headers()) {
		if (header.p_type == PT_LOAD && header.p_filesz != 0) {
			if (!file.ReadSegment(header, image->m_base + header.p_vaddr)) {
				error = "a segment of the program file cannot be read";
				return nullptr;
			}
			image->m_segments.push_back({.address    = header.p_vaddr,
			                             .size       = header.p_filesz,
			                             .executable = (header.p_flags & PF_X) != 0});
		} else if (header.p_type == PT_DYNAMIC) {
			if (header.p_filesz > MaxDynamicSize) {
				error = "damaged program file";
				return nullptr;
			}
			image->m_dynamic.resize(static_cast<size_t>(header.p_filesz / sizeof(Elf64_Dyn)));
			auto entries     = header;
			entries.p_filesz = image->m_dynamic.size() * sizeof(Elf64_Dyn);
			if (!file.ReadSegment(entries, reinterpret_cast<uint8_t*>(image->m_dynamic.data()))) {
				error = "the dynamic section of the program file cannot be read";
				return nullptr;
			}
		}
	}
	return image;
}

bool GuestImageCopy::Relocate(const Import& import, std::string& error) {
	const auto value = [&](Elf64_Sxword tag) -> uint64_t {
		for (const auto& entry: m_dynamic) {
			if (entry.d_tag == DT_NULL) break;
			if (entry.d_tag == tag) return entry.d_un.d_val;
		}
		return 0;
	};
	// A table of the image by its dynamic tags; false when it leaves the image.
	const auto inside = [&](uint64_t address, uint64_t size) {
		return address <= m_size && size <= m_size - address;
	};
	const auto strings      = value(DT_STRTAB);
	const auto strings_size = value(DT_STRSZ);
	const auto symbols      = value(DT_SYMTAB);
	if (strings == 0 || symbols == 0 || !inside(strings, strings_size) || !inside(symbols, 0)) {
		return Refuse(error, "the program has no symbol tables this reader knows");
	}
	const auto base = reinterpret_cast<uint64_t>(m_base);
	// A symbol's name is its NID, then '#' and its library and module.
	const auto resolve = [&](uint32_t index, uint64_t& address) {
		const auto at = symbols + uint64_t {index} * sizeof(Elf64_Sym);
		Elf64_Sym  symbol {};
		if (!inside(at, sizeof(symbol))) {
			return false;
		}
		std::memcpy(&symbol, m_base + at, sizeof(symbol));
		if (symbol.st_name >= strings_size) {
			return false;
		}
		std::string_view name(reinterpret_cast<const char*>(m_base + strings + symbol.st_name),
		                      static_cast<size_t>(strings_size - symbol.st_name));
		name    = name.substr(0, name.find('\0'));
		name    = name.substr(0, name.find('#'));
		address = import ? import(name) : 0;
		if (address == 0) {
			address = reinterpret_cast<uint64_t>(&ReturnZero);
		}
		return true;
	};
	const auto apply = [&](uint64_t table, uint64_t size) {
		if (!inside(table, size)) {
			return false;
		}
		for (uint64_t at = 0; size - at >= sizeof(Elf64_Rela); at += sizeof(Elf64_Rela)) {
			Elf64_Rela entry {};
			std::memcpy(&entry, m_base + table + at, sizeof(entry));
			uint64_t target = 0;
			switch (entry.GetType()) {
				case R_X86_64_RELATIVE:
					target = base + static_cast<uint64_t>(entry.r_addend);
					break;
				case R_X86_64_64:
				case R_X86_64_GLOB_DAT:
				case R_X86_64_JUMP_SLOT:
					if (!resolve(entry.GetSymbol(), target)) {
						return false;
					}
					if (entry.GetType() == R_X86_64_64) {
						target += static_cast<uint64_t>(entry.r_addend);
					}
					break;
				default: continue; // Thread-local storage, which there is none of here.
			}
			if (!inside(entry.r_offset, sizeof(target))) {
				return false;
			}
			std::memcpy(m_base + entry.r_offset, &target, sizeof(target));
		}
		return true;
	};
	if (!apply(value(DT_RELA), value(DT_RELASZ)) || !apply(value(DT_JMPREL), value(DT_PLTRELSZ))) {
		return Refuse(error, "damaged relocations in the program file");
	}
	return Common::VirtualMemory::FlushInstructionCache(base, m_mapped_size) ||
	       Refuse(error, "the program's code cannot be prepared");
}

} // namespace Loader
