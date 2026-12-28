#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <algorithm>
#include <bit>
#include <optional>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

// Selects the storage buffer variable of the loads emitted in its lifetime: a load without GLC/DLC
// uses the cached alias (see BufferDefinition::coherent_variable).
struct CoherentBufferAccessScope {
	CoherentBufferAccessScope(EmitterState& state_, bool coherent)
	    : state(state_), saved(state_.coherent_buffer_access) {
		state.coherent_buffer_access = coherent;
	}
	~CoherentBufferAccessScope() { state.coherent_buffer_access = saved; }
	CoherentBufferAccessScope(const CoherentBufferAccessScope&)            = delete;
	CoherentBufferAccessScope& operator=(const CoherentBufferAccessScope&) = delete;

	EmitterState& state;
	bool          saved;
};

uint32_t AndCondition(EmitterState& state, uint32_t lhs, uint32_t rhs) {
	return Binary(state, spv::OpLogicalAnd, TypeBool(state), lhs, rhs);
}

uint32_t EmitDsMaskedLaneRead(EmitterState& state, uint32_t source, uint32_t target,
                              uint32_t exec) {
	if (state.lane_count == 2) {
		target = Binary(state, spv::OpBitwiseAnd, TypeU32(state), target, ConstantU32(state, 31));
	}
	target              = EmitLaneGroupLane(state, target);
	const auto shuffled = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), shuffled,
	                          ConstantU32(state, spv::ScopeSubgroup), source, target);
	if (state.program.stage == ShaderType::Compute && exec == ConstantBool(state, true)) {
		// EXEC is known to hold every lane of the wave: each source lane is active.
		return shuffled;
	}
	const auto source_exec = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeBool(state), source_exec,
	                          ConstantU32(state, spv::ScopeSubgroup), exec, target);
	const auto source_active =
	    AndCondition(state, source_exec, EmitSubgroupLaneActiveBool(state, target));
	return Select(state, TypeU32(state), source_active, shuffled, ConstantU32(state, 0));
}

struct BufferAddress {
	uint32_t offset;
	uint32_t byte;
};

BufferAddress CalculateBufferAddress(EmitterState& state, uint32_t index, uint32_t offset,
                                     uint32_t soffset, uint32_t immediate, uint32_t stride,
                                     uint32_t swizzle, uint32_t index_stride) {
	const auto zero = ConstantU32(state, 0);
	const auto one  = ConstantU32(state, 1);
	const auto add = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero ? rhs : rhs == zero ? lhs
		                                      : Binary(state, spv::OpIAdd, TypeU32(state), lhs, rhs);
	};
	const auto mul = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero || rhs == zero ? zero
		       : lhs == one              ? rhs
		       : rhs == one              ? lhs
		                                 : Binary(state, spv::OpIMul, TypeU32(state), lhs, rhs);
	};
	if (immediate != 0u) {
		offset = add(offset, ConstantU32(state, immediate));
	}
	auto address = add(mul(index, stride), offset);
	if (swizzle != 0u) {
		const auto index_shift =
		    Binary(state, spv::OpIAdd, TypeU32(state), index_stride, ConstantU32(state, 3));
		const auto indices = Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		                            ConstantU32(state, 1), index_shift);
		const auto index_msb =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), index, index_shift);
		const auto index_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), index,
		           Binary(state, spv::OpISub, TypeU32(state), indices, ConstantU32(state, 1)));
		const auto offset_msb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, ~3u));
		const auto offset_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, 3u));
		const auto msb = mul(add(mul(index_msb, stride), offset_msb), indices);
		const auto lsb = add(Binary(state, spv::OpShiftLeftLogical, TypeU32(state), index_lsb,
		                            ConstantU32(state, 2u)), offset_lsb);
		address = Select(state, TypeU32(state), swizzle, add(msb, lsb), address);
	}
	return {offset, add(address, soffset)};
}

uint32_t BufferLane(EmitterState& state) {
	// ADD_TID: the GCN lane. The subgroup of a lane-local program is half its wave: the lane is the
	// invocation's index in the group.
	const auto id = state.program.lane_local ? EmitLocalInvocationIndex(state)
	                                         : EmitSubgroupLocalInvocationId(state);
	return Binary(state, spv::OpBitwiseAnd, TypeU32(state), id,
	              ConstantU32(state, state.lane_groups ? 31 : 63));
}

uint32_t BufferByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                           const MemoryResourceAccess* access) {
	auto&      state  = ctx.state;
	const auto packed = StorageBufferPackedStride(state, mem);
	const auto zero   = ConstantU32(state, 0);
	auto       index  = ctx.Arg(inst, 1);
	if ((packed & (1u << 20u)) != 0u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index, BufferLane(state));
	}
	const bool has_stride = (packed & 0x3fffu) != 0u;
	const bool swizzle    = has_stride && (packed & (1u << 14u)) != 0u;
	// A zero index needs no stride: index * stride is zero and so is the swizzled index part.
	const auto stride = has_stride && index != zero ? EmitBufferStride(state, mem, access) : zero;
	return CalculateBufferAddress(state, index, ctx.Arg(inst, 2), ctx.Arg(inst, 3), mem.offset,
	                              stride, swizzle ? ConstantBool(state, true) : 0u,
	                              ConstantU32(state, (packed >> 16u) & 3u))
	    .byte;
}

uint32_t AddU64Low(EmitterState& state, uint32_t low, uint32_t high, uint32_t add_low,
                   uint32_t add_high, uint32_t& out_high) {
	const auto result = Binary(state, spv::OpIAdd, TypeU32(state), low, add_low);
	const auto carry  = Binary(state, spv::OpULessThan, TypeBool(state), result, low);
	out_high =
	    Binary(state, spv::OpIAdd, TypeU32(state),
	           Binary(state, spv::OpIAdd, TypeU32(state), high, add_high),
	           Select(state, TypeU32(state), carry, ConstantU32(state, 1), ConstantU32(state, 0)));
	return result;
}

uint32_t AddAddressOffset(EmitterState& state, const IR::MemoryInfo& mem, uint32_t low,
                          uint32_t& high) {
	const auto immediate = static_cast<int32_t>(mem.offset);
	if (immediate == 0) return low;
	const auto immediate_low  = ConstantU32(state, static_cast<uint32_t>(immediate));
	const auto immediate_high = ConstantU32(state, immediate < 0 ? UINT32_MAX : 0u);
	return AddU64Low(state, low, high, immediate_low, immediate_high, high);
}

uint32_t ScratchByteAddress(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t low,
                            uint32_t high) {
	auto& state = ctx.state;
	low = AddAddressOffset(state, mem, low, high);
	const auto valid = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, 0));
	return Select(state, TypeU32(state), valid, low, ConstantU32(state, UINT32_MAX));
}

uint32_t GuestAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem) {
	auto& state = ctx.state;
	auto  low   = ctx.Arg(inst, 1);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, ~3u));
	}
	uint32_t address = 0;
	if (mem.address_is_full) {
		address = PackU64(state, low, ctx.Arg(inst, 2));
	} else {
		const auto* handle = inst.Arg(0).Resolve().TryInstruction();
		if (handle == nullptr || handle->GetOpcode() != IR::ValueOpcode::GetAddressResource ||
		    handle->NumArgs() != 2) {
			ctx.Fail(inst, "has no address base pair");
			return ConstantU64(state, 0);
		}
		auto base_low = ctx.Arg(*handle, 0);
		if (mem.kind == IR::ResourceKind::ScalarAddress) {
			base_low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), base_low,
			                  ConstantU32(state, ~3u));
		}
		const auto base = PackU64(state, base_low, ctx.Arg(*handle, 1));
		address         = Binary(state, spv::OpIAdd, TypeU64(state), base,
		                         Unary(state, spv::OpUConvert, TypeU64(state), low));
	}
	auto immediate = static_cast<int32_t>(mem.offset);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		immediate = static_cast<int32_t>(static_cast<uint32_t>(immediate) & ~3u);
	}
	return immediate == 0
	           ? address
	           : Binary(state, spv::OpIAdd, TypeU64(state), address,
	                    ConstantU64(state, static_cast<uint64_t>(static_cast<int64_t>(immediate))));
}

uint32_t FaultElementPointer(EmitterState& state, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.fault_buffer_variable, ConstantU32(state, 0), index);
	return pointer;
}

struct BdaPage {
	uint32_t page;  // Index into the page table and the fault bitmap.
	uint32_t entry; // Device address of the page, zero when it is not resident.
	// Whether the host watches the page (BufferCache::BdaWatchBit): an access is reported in
	// the fault bitmap as a fault is, and still made. Zero when the entry is not read.
	uint32_t watched = 0;
};

// The page of a guest address in the page table (see GetBdaPointer); `entry` is not read.
BdaPage BdaPageOf(EmitterState& state, uint32_t address) {
	const auto type     = TypeU64(state);
	const auto extended = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), address,
	                             ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase));
	const auto packed   = Select(
	    state, type, extended,
	    Binary(state, spv::OpISub, type, address,
	           ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase - LOWER_ADDRESS_SIZE)),
	    address);
	const auto page64 = Binary(state, spv::OpShiftRightLogical, type, packed,
	                           ConstantU32(state, BufferCache::CACHING_PAGEBITS));
	return {Unary(state, spv::OpUConvert, TypeU32(state), page64), 0u};
}

// The page table entry of a guest address (see GetBdaPointer).
BdaPage BdaPageEntry(EmitterState& state, uint32_t address) {
	const auto type          = TypeU64(state);
	const auto page          = BdaPageOf(state, address).page;
	const auto entry_pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state, 64),
	                          entry_pointer, state.bda_pagetable_variable, ConstantU32(state, 0),
	                          page);
	const auto raw = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, raw, entry_pointer);
	const auto watch_bit = ConstantU64(state, BufferCache::BdaWatchBit);
	const auto entry =
	    Binary(state, spv::OpBitwiseAnd, type, raw, Unary(state, spv::OpNot, type, watch_bit));
	const auto watched =
	    Binary(state, spv::OpINotEqual, TypeBool(state),
	           Binary(state, spv::OpBitwiseAnd, type, raw, watch_bit), ConstantU64(state, 0));
	return {page, entry, watched};
}

void RecordBdaFault(EmitterState& state, uint32_t page) {
	const auto word =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), page, ConstantU32(state, 5));
	const auto bit =
	    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ConstantU32(state, 1),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), page, ConstantU32(state, 31)));
	// One atomic OR: lanes faulting on pages of the same bitmap word keep each other's bits.
	state.builder.AddFunction(spv::OpAtomicOr, TypeU32(state), state.builder.AllocateId(),
	                          FaultElementPointer(state, word),
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone), bit);
}

uint32_t ConstructU32Composite(EmitterState& state, uint32_t components,
                               const std::array<uint32_t, 4>& values);

// A coherent (GLC) DWORD load that reads memory each time it runs, also inside a poll loop.
uint32_t EmitCoherentAtomicLoadU32(EmitterState& state, uint32_t pointer) {
	const auto value = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAtomicLoad, TypeU32(state), value, pointer,
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone));
	return value;
}

uint32_t LoadBdaDwordAt(EmitterState& state, uint32_t bda, bool coherent) {
	auto pointer = state.builder.AllocateId();
	if (coherent) {
		const auto block =
		    state.builder.DecoratedType(spv::OpTypeStruct,
		                                {{spv::OpMemberDecorate, {0, spv::DecorationOffset, 0}},
		                                 {spv::OpMemberDecorate, {0, spv::DecorationCoherent}},
		                                 {spv::OpDecorate, {spv::DecorationBlock}}},
		                                TypeU32(state));
		state.builder.AddFunction(spv::OpConvertUToPtr,
		                          TypePointer(state, spv::StorageClassPhysicalStorageBuffer, block),
		                          pointer, bda);
		const auto base = pointer;
		pointer         = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, TypePhysicalU32Pointer(state), pointer, base,
		                          ConstantU32(state, 0));
	} else {
		state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
		                          bda);
	}
	if (coherent && state.profile.atomic_coherent_loads) {
		return EmitCoherentAtomicLoadU32(state, pointer);
	}
	const auto         value     = state.builder.AllocateId();
	constexpr uint32_t alignment = sizeof(uint32_t);
	state.builder.AddFunction(
	    spv::OpLoad, TypeU32(state), value, pointer,
	    spv::MemoryAccessAlignedMask |
	        (coherent ? spv::MemoryAccessVolatileMask : spv::MemoryAccessMaskNone),
	    alignment);
	return value;
}

uint32_t AnyCondition(EmitterState& state, std::span<const uint32_t> conditions) {
	auto any = conditions[0];
	for (size_t index = 1; index < conditions.size(); index++) {
		any = Binary(state, spv::OpLogicalOr, TypeBool(state), any, conditions[index]);
	}
	return any;
}

// Reads one DWORD per guest address where its condition holds; the others read zero. The
// addresses are consecutive DWORDs of one access. A page
// that is not resident reads zero and records a fault, as GetBdaPointer does. The page table is
// read for every address (a robust storage buffer read; the entries of unwanted addresses are
// ignored), so all faults share one branch and all loads another: inlined into every access, a
// branch per DWORD and per page lookup made the driver's work grow with every load.
std::array<uint32_t, 4> LoadBdaDwords(EmitterState& state, std::span<const uint32_t> addresses,
                                      std::span<const uint32_t> conditions, bool coherent) {
	EXIT_IF(addresses.empty() || addresses.size() > 4u || conditions.size() != addresses.size());
	const auto              count  = addresses.size();
	const auto              always = ConstantBool(state, true);
	std::array<uint32_t, 4> pages {}, pointers {}, hits {}, misses {};
	// DWORDs of one access span at most two pages: the first and the last address's.
	const auto first_page = BdaPageEntry(state, addresses[0]);
	const auto last_page  = count == 1u ? first_page : BdaPageEntry(state, addresses[count - 1]);
	for (size_t index = 0; index < count; index++) {
		auto [page, entry, watched] = index == 0u           ? first_page
		                              : index + 1u == count ? last_page
		                                                    : BdaPageOf(state, addresses[index]);
		if (index != 0u && index + 1u != count) {
			const auto on_first =
			    Binary(state, spv::OpIEqual, TypeBool(state), page, first_page.page);
			entry = Select(state, TypeU64(state), on_first, first_page.entry, last_page.entry);
			watched =
			    Select(state, TypeBool(state), on_first, first_page.watched, last_page.watched);
		}
		const auto present =
		    Binary(state, spv::OpINotEqual, TypeBool(state), entry, ConstantU64(state, 0));
		// A watched page is read as a resident one and reported as a fault.
		const auto reported =
		    Binary(state, spv::OpLogicalOr, TypeBool(state),
		           Unary(state, spv::OpLogicalNot, TypeBool(state), present), watched);
		const auto wanted = conditions[index];
		pages[index]      = page;
		hits[index]       = wanted == always ? present : AndCondition(state, wanted, present);
		misses[index]     = wanted == always ? reported : AndCondition(state, wanted, reported);
		pointers[index] = Binary(state, spv::OpIAdd, TypeU64(state), entry,
		                         Binary(state, spv::OpBitwiseAnd, TypeU64(state), addresses[index],
		                                ConstantU64(state, BufferCache::CACHING_PAGESIZE - 1)));
	}
	const auto any_miss = AnyCondition(state, {misses.data(), count});
	EmitIfCondition(state, any_miss, [&]() {
		if (count == 1u) {
			RecordBdaFault(state, pages[0]);
			return;
		}
		// Every address ORs into the bitmap: one that did not fault ORs zero into the word of a
		// page that did, which leaves the word as it is.
		auto fallback = pages[count - 1];
		for (size_t index = count - 1; index-- > 0;) {
			fallback = Select(state, TypeU32(state), misses[index], pages[index], fallback);
		}
		for (size_t index = 0; index < count; index++) {
			const auto page = Select(state, TypeU32(state), misses[index], pages[index], fallback);
			const auto bit  = Binary(
			    state, spv::OpShiftLeftLogical, TypeU32(state), ConstantU32(state, 1),
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), page, ConstantU32(state, 31)));
			state.builder.AddFunction(
			    spv::OpAtomicOr, TypeU32(state), state.builder.AllocateId(),
			    FaultElementPointer(state, Binary(state, spv::OpShiftRightLogical, TypeU32(state),
			                                      page, ConstantU32(state, 5))),
			    ConstantU32(state, spv::ScopeDevice),
			    ConstantU32(state, spv::MemorySemanticsMaskNone),
			    Select(state, TypeU32(state), misses[index], bit, ConstantU32(state, 0)));
		}
	});
	// Inside the load branch some address is resident; the others read its DWORD and drop it.
	auto first = pointers[count - 1];
	for (size_t index = count - 1; index-- > 0;) {
		first = Select(state, TypeU64(state), hits[index], pointers[index], first);
	}
	const auto              composite = TypeU32Composite(state, static_cast<uint32_t>(count));
	std::array<uint32_t, 4> zero {ConstantU32(state, 0), ConstantU32(state, 0),
	                              ConstantU32(state, 0), ConstantU32(state, 0)};
	const auto              loaded = EmitValueOrDefaultIfCondition(
	    state, AnyCondition(state, {hits.data(), count}), composite,
	    ConstructU32Composite(state, static_cast<uint32_t>(count), zero), [&]() {
		    std::array<uint32_t, 4> values {};
		    for (size_t index = 0; index < count; index++) {
			    values[index] =
			        LoadBdaDwordAt(state,
			                       count == 1u ? pointers[0]
			                                   : Select(state, TypeU64(state), hits[index],
			                                            pointers[index], first),
			                       coherent);
		    }
		    return ConstructU32Composite(state, static_cast<uint32_t>(count), values);
	    });
	// A page that no buffer backs yet reads as zero, except in BVH traversal shaders: there it
	// reads as all ones, the absent-node link bvh_intersect returns, because guest list walks end
	// on negative links and would advance over zero entries forever. Unwanted addresses read zero.
	// A watched page is among the misses (it is reported) but resident and read: a hit takes its
	// DWORD before a miss is considered, or a watched BVH would end every traversal.
	const bool              all_ones = state.program.info.bvh;
	std::array<uint32_t, 4> result {};
	if (count == 1u) {
		result[0] = all_ones ? Select(state, TypeU32(state), hits[0], loaded,
		                              Select(state, TypeU32(state), misses[0],
		                                     ConstantU32(state, ~0u), ConstantU32(state, 0)))
		                     : loaded;
		return result;
	}
	for (size_t index = 0; index < count; index++) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, loaded,
		                          static_cast<uint32_t>(index));
		const auto other = all_ones ? Select(state, TypeU32(state), misses[index],
		                                     ConstantU32(state, ~0u), ConstantU32(state, 0))
		                            : ConstantU32(state, 0);
		result[index]    = Select(state, TypeU32(state), hits[index], value, other);
	}
	return result;
}

uint32_t LoadBdaDword(ValueEmitContext& ctx, uint32_t address, bool coherent = false,
                      uint32_t condition = 0) {
	auto&            state = ctx.state;
	const std::array conditions {condition == 0 ? ConstantBool(state, true) : condition};
	return LoadBdaDwords(state, {&address, 1}, conditions, coherent)[0];
}

uint32_t LoadBda(ValueEmitContext& ctx, uint32_t address, uint32_t active, uint32_t bits,
                 bool coherent = false) {
	auto&      state   = ctx.state;
	const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
	                            ConstantU64(state, ~uint64_t {3}));
	const auto byte =
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	           Unary(state, spv::OpUConvert, TypeU32(state), address), ConstantU32(state, 3));
	// Inactive lanes read zero from both DWORDs, which merges to zero.
	uint32_t first  = 0;
	uint32_t second = ConstantU32(state, 0);
	if (bits == 8u) {
		first = LoadBdaDword(ctx, aligned, coherent, active);
	} else {
		const auto crosses =
		    Binary(state, bits == 16u ? spv::OpUGreaterThan : spv::OpINotEqual, TypeBool(state),
		           byte, ConstantU32(state, bits == 16u ? 2u : 0u));
		const std::array addresses {aligned, Binary(state, spv::OpIAdd, TypeU64(state), aligned,
		                                            ConstantU64(state, sizeof(uint32_t)))};
		const std::array conditions {active, AndCondition(state, active, crosses)};
		const auto       values = LoadBdaDwords(state, addresses, conditions, coherent);
		first                   = values[0];
		second                  = values[1];
	}
	const auto shift =
	    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3));
	const auto upper_shift =
	    Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                  Binary(state, spv::OpISub, TypeU32(state), ConstantU32(state, 4), byte),
	                  ConstantU32(state, 3)),
	           ConstantU32(state, 3));
	const auto merged =
	    Binary(state, spv::OpBitwiseOr, TypeU32(state),
	           Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, shift),
	           Binary(state, spv::OpShiftLeftLogical, TypeU32(state), second, upper_shift));
	return bits == 32u ? merged
	                   : Binary(state, spv::OpBitwiseAnd, TypeU32(state), merged,
	                            ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
}

// The address in the host binding of the first of `dwords` consecutive guest DWORDs. The host
// prefix must not wrap an out-of-range guest address into the buffer: addresses it would take one
// of the DWORDs past 32 bits with are bounded to one that is out of every buffer's range.
uint32_t AddBindingPrefix(EmitterState& state, uint32_t address, uint32_t prefix, uint32_t dwords) {
	const auto last = ConstantU32(state, UINT32_MAX - (dwords - 1u) * 4u);
	return EmitAddU32(
	    state, EmitUMin32(state, address, Binary(state, spv::OpISub, TypeU32(state), last, prefix)),
	    prefix);
}

uint32_t ByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                     const MemoryResourceAccess* access = nullptr) {
	if (mem.kind == IR::ResourceKind::Buffer) {
		const auto resource = ctx.state.program.info.buffers.at(mem.resource).descriptor_index;
		auto       prefix   = access != nullptr ? access->byte_offset : 0u;
		if (prefix == 0u) prefix = ctx.state.memory_byte_offsets[resource];
		return AddBindingPrefix(ctx.state, BufferByteAddress(ctx, inst, mem, access), prefix, 1u);
	}
	if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
		if (mem.offset == 0u) {
			return ctx.Arg(inst, 0);
		}
		return Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), ctx.Arg(inst, 0),
		              ConstantU32(ctx.state, mem.offset));
	}
	if (mem.kind != IR::ResourceKind::Scratch) {
		EXIT("physical address memory must use the BDA emitter\n");
	}
	return ScratchByteAddress(ctx, mem, ctx.Arg(inst, 1), ctx.Arg(inst, 2));
}

uint32_t DwordIndex(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                    const MemoryResourceAccess* access = nullptr) {
	return Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state),
	              ByteAddress(ctx, inst, mem, access), ConstantU32(ctx.state, 2));
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index);

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits);

template <typename Fn>
auto EmitBufferAccess(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                      uint32_t components, Fn&& emit) {
	auto& state = ctx.state;
	constexpr bool has_result = !std::is_void_v<
	    std::invoke_result_t<Fn, const IR::MemoryInfo&, const MemoryResourceAccess&>>;
	const auto access = [&](uint32_t resource) {
		mem.resource = resource;
		if (mem.kind == IR::ResourceKind::Buffer) {
			const auto& buffer = state.program.info.buffers[resource];
			if (buffer.packed_stride == 0u &&
			    buffer.source < state.program.descriptor_sources.size() &&
			    state.program.descriptor_sources[buffer.source].indirect_descriptor) {
				// Empty candidates still carry the format/swizzle needed for OOB loads.
				return emit(mem, MemoryResourceAccess{});
			}
		}
		return emit(mem, PrepareMemoryResourceAccess(state, mem));
	};
	if (mem.kind != IR::ResourceKind::Buffer ||
	    state.program.info.buffers[mem.resource].indirect_root != mem.resource) {
		return access(mem.resource);
	}
	const auto root_resource = mem.resource;
	const auto& buffer = state.program.info.buffers[root_resource];
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto selected = ctx.Arg(handle, 0);
	const auto representative = SharedIndirectBufferResource(state, root_resource);
	const auto shared = representative != UINT32_MAX;
	// Candidates grouped by layout: a switch over the layouts, each one indexed access.
	const auto runs =
	    shared ? std::vector<IndirectBufferRun> {} : IndirectBufferLayoutRuns(state, root_resource);
	const auto indexed         = shared || !runs.empty();
	const auto empty_root      = indexed && buffer.packed_stride == 0u;
	const auto selected_access = [&]() {
		if (shared) {
			const auto root_slot = buffer.descriptor_index;
			const auto child_slot = state.program.info.buffers[buffer.indirect_resources[1]].descriptor_index;
			auto slot = EmitAddU32(state, selected, ConstantU32(state, child_slot - 1u));
			if (!empty_root && child_slot != root_slot + 1u) {
				slot = Select(state, TypeU32(state),
				    Binary(state, spv::OpIEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
				    ConstantU32(state, root_slot), slot);
			}
			mem.resource = representative;
			return emit(mem, PrepareMemoryResourceAccess(state, mem, slot));
		}
		if (!runs.empty()) {
			// The run of the selected ordinal is the number of later runs starting at or below it.
			auto run = ConstantU32(state, 0u);
			for (size_t index = 1; index < runs.size(); ++index) {
				run = EmitAddU32(
				    state, run,
				    Select(state, TypeU32(state),
				           Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selected,
				                  ConstantU32(state, runs[index].first_ordinal)),
				           ConstantU32(state, 1u), ConstantU32(state, 0u)));
			}
			return EmitIndexSwitch(
			    state, run, static_cast<uint32_t>(runs.size()),
			    has_result ? TypeU32Composite(state, components) : 0u, [&](uint32_t item) {
				    const auto& entry = runs[item];
				    if (state.program.info.buffers[entry.representative].packed_stride == 0u)
					    return access(entry.representative);
				    const auto slot =
				        EmitAddU32(state, selected,
				                   ConstantU32(state, entry.first_slot - entry.first_ordinal));
				    mem.resource = entry.representative;
				    return emit(mem, PrepareMemoryResourceAccess(state, mem, slot));
			    });
		}
		return EmitIndexSwitch(state, selected, buffer.indirect_resources.size(),
		                       has_result ? TypeU32Composite(state, components) : 0u,
		                       [&](uint32_t item) { return access(buffer.indirect_resources[item]); });
	};
	if constexpr (!has_result) {
		if (!indexed) return selected_access();
	}
	auto valid = Binary(state, spv::OpULessThan, TypeBool(state), selected,
	                          ConstantU32(state, buffer.indirect_resources.size()));
	if constexpr (has_result) {
		return EmitValueOrDefaultIfCondition(state, valid, TypeU32Composite(state, components),
		    ConstantU32CompositeZero(state, components), [&]() {
			    if (!empty_root) return selected_access();
			    return EmitValueOrDefaultIfCondition(state,
			        Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
			        TypeU32Composite(state, components), access(root_resource), selected_access);
		    });
	} else {
		if (empty_root) valid = AndCondition(state, valid,
		    Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)));
		EmitIfCondition(state, valid, selected_access);
	}
}

uint32_t BufferIndexInBounds(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             uint32_t payload_in_bounds) {
	if (mem.kind != IR::ResourceKind::Buffer) return payload_in_bounds;
	auto& state = ctx.state;
	const auto& buffer = state.program.info.buffers[mem.resource];
	const auto& sources = state.program.descriptor_sources;
	if (buffer.source >= sources.size() || !sources[buffer.source].indirect_descriptor ||
	    !sources[buffer.source].indirect_descriptor->indexed) return payload_in_bounds;
	const auto bytes = Binary(state, spv::OpIMul, TypeU32(state), resource.length,
	                          ConstantU32(state, resource.element_bits / 8u));
	const auto first_byte = mem.offset == 0u ? resource.byte_offset
	    : EmitAddU32(state, resource.byte_offset, ConstantU32(state, mem.offset));
	const auto nonempty = Binary(state, spv::OpUGreaterThan, TypeBool(state), bytes, first_byte);
	// Record zero is in range whenever the binding has a byte past the offset.
	if (ctx.Arg(inst, 1) == ConstantU32(state, 0u)) {
		return AndCondition(state, payload_in_bounds, nonempty);
	}
	const auto available = Binary(state, spv::OpISub, TypeU32(state), bytes, first_byte);
	// Bound the original index before multiplying by the stride and adding the field offset.
	const auto last_record =
	    Binary(state, spv::OpUDiv, TypeU32(state),
	           Binary(state, spv::OpISub, TypeU32(state), available, ConstantU32(state, 1u)),
	           EmitBufferStride(state, mem, &resource));
	return AndCondition(state, payload_in_bounds,
	                    AndCondition(state, nonempty,
	                                 Binary(state, spv::OpULessThanEqual, TypeBool(state),
	                                        ctx.Arg(inst, 1), last_record)));
}

uint32_t LoadWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource) {
	const auto index = DwordIndex(ctx, inst, mem, &resource);
	return EmitValueOrZeroIfCondition(
	    ctx.state, EmitStorageElementInBounds(ctx.state, resource, index),
	    [&]() { return LoadWordInBounds(ctx, resource, index); });
}

uint32_t LoadWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		return LoadWordPrepared(ctx, inst, mem, resource);
	});
}

uint32_t LoadSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                             const MemoryResourceAccess& resource, uint32_t bits) {
	const auto address = ByteAddress(ctx, inst, mem, &resource);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	return EmitValueOrZeroIfCondition(
	    ctx.state, EmitStorageElementInBounds(ctx.state, resource, index),
	    [&]() { return LoadSubwordInBounds(ctx, resource, address, index, bits); });
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index) {
	if ((resource.memory_access & spv::MemoryAccessVolatileMask) != 0 &&
	    ctx.state.profile.atomic_coherent_loads) {
		return EmitCoherentAtomicLoadU32(ctx.state,
		                                 EmitMemoryElementPointer(ctx.state, resource, index));
	}
	// The value's id comes first: another order renumbers the ids of every module with a buffer
	// load, and the driver caches recorded for them would be built again.
	const auto value   = ctx.state.builder.AllocateId();
	const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
	ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), value, pointer,
	                              resource.memory_access);
	return value;
}

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits) {
	uint32_t value;
	if (resource.element_bits < 32u) {
		const auto loaded = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad,
		                              ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type, loaded,
		                              EmitMemoryElementPointer(ctx.state, resource, index),
		                              resource.memory_access);
		value = Unary(ctx.state, spv::OpUConvert, TypeU32(ctx.state), loaded);
	} else {
		const auto word = LoadWordInBounds(ctx, resource, index);
		const auto byte = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
		                         ConstantU32(ctx.state, 3));
		const auto shift = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state), byte,
		                          ConstantU32(ctx.state, 3));
		value = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state),
		               Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), word, shift),
		               ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu));
	}
	return value;
}

uint32_t LoadSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                     uint32_t bits) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		return LoadSubwordPrepared(ctx, inst, mem, resource, bits);
	});
}

Prospero::BufferFormat BufferFormat(const ValueEmitContext& ctx, const IR::MemoryInfo& mem) {
	return mem.typed ? Format::DecodeTBufferFormat(mem.data_format, mem.number_format)
	                 : StorageBufferFormat(ctx.state, mem);
}

IR::MemoryInfo RebaseRawComponent(IR::MemoryInfo mem, uint32_t component) {
	mem.offset += component * 4u;
	mem.data_dwords     = 1u;
	mem.component_index = component;
	return mem;
}

using Format::FormattedSource;
using Format::FormattedSourceKind;

FormattedSource ResolveFormattedSource(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                       const Format::BufferFormatInfo& info,
                                       uint32_t                        output_component) {
	if (mem.typed) {
		return output_component < info.component_count
		           ? FormattedSource {FormattedSourceKind::Memory, output_component}
		           : FormattedSource {};
	}
	const auto selector = GetDstSel(ctx.state.program.info.buffers[mem.resource].descriptor_swizzle,
	                                output_component);
	const auto source = Format::ResolveFormattedSource(info, selector);
	if (source.kind == FormattedSourceKind::Invalid) {
		ExitDescriptorBindingFailure(ctx.state, IR::DescriptorBindingKind::Buffers, mem.resource,
		                             "buffer descriptor has reserved dst_sel");
	}
	return source;
}

uint32_t FormattedConstant(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                           FormattedSourceKind kind) {
	return ConstantU32(ctx.state, Format::FormattedConstantBits(info, kind));
}

template <typename LoadWordFn, typename LoadSubwordFn>
uint32_t LoadFormattedComponent(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                                FormattedSource source, LoadWordFn&& load_word,
                                LoadSubwordFn&& load_subword) {
	if (source.kind != FormattedSourceKind::Memory) {
		return FormattedConstant(ctx, info, source.kind);
	}
	const auto component = source.component;
	const auto bits      = info.component_bits[component];
	auto raw = info.packed_bitfield || bits == 32u ? load_word(component)
	                                                : load_subword(component, bits);
	if (info.packed_bitfield || (bits < 32u && IsSignedFormatComponent(info.type))) {
		const auto type =
		    IsSignedFormatComponent(info.type) ? TypeI32(ctx.state) : TypeU32(ctx.state);
		const auto source_value =
		    type == TypeI32(ctx.state) ? Unary(ctx.state, spv::OpBitcast, type, raw) : raw;
		const auto extracted = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(IsSignedFormatComponent(info.type) ? spv::OpBitFieldSExtract
		                                                                 : spv::OpBitFieldUExtract,
		                              type, extracted, source_value,
		                              ConstantU32(ctx.state, info.packed_bitfield
		                                                         ? info.component_bit_offset[component]
		                                                         : 0u),
		                              ConstantU32(ctx.state, bits));
		raw = type == TypeI32(ctx.state)
		          ? Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), extracted)
		          : extracted;
	}
	return NormalizeFormatComponent(ctx.state, info, component, raw);
}

void StoreSubwordInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t address, uint32_t index,
                          uint32_t bits, uint32_t data) {
	const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
	if (resource.element_bits < 32u) {
		ctx.state.builder.AddFunction(
		    spv::OpStore, pointer,
		    Unary(ctx.state, spv::OpUConvert,
		          ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type, data),
		    resource.memory_access);
		return;
	}
	const auto shift   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
	                                   ConstantU32(ctx.state, 3)),
	                            ConstantU32(ctx.state, 3));
	const auto mask    = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu), shift);
	const auto value   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), data,
	                                   ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu)),
	                            shift);
	const auto merge   = [&](uint32_t old) {
		return Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state),
		              Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), old,
		                     Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), mask)),
		              value);
	};
	if (mem.kind == IR::ResourceKind::Scratch) {
		const auto old = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), old, pointer);
		ctx.state.builder.AddFunction(spv::OpStore, pointer, merge(old));
	} else {
		AtomicUpdate(ctx.state, pointer, mem.kind, merge);
	}
}

void StoreSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t bits, uint32_t data) {
	if (resource.object_pointer == 0u) return;
	const auto address = ByteAddress(ctx, inst, mem, &resource);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	// 32-bit views merge subwords in a compare-exchange loop, and out-of-range atomics return
	// undefined values.
	const auto in_bounds = resource.element_bits < 32u
	                           ? EmitStorageElementInBounds(ctx.state, resource, index)
	                           : EmitMemoryElementInBounds(ctx.state, resource, index);
	EmitIfCondition(ctx.state, BufferIndexInBounds(ctx, inst, mem, resource, in_bounds), [&]() {
		StoreSubwordInBounds(ctx, mem, resource, address, index, bits, data);
	});
}

void StoreSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem, uint32_t bits) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreSubwordPrepared(ctx, inst, selected, resource, bits, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

void StoreWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                       uint32_t data) {
	ctx.state.builder.AddFunction(spv::OpStore,
	                              EmitMemoryElementPointer(ctx.state, resource, index), data,
	                              resource.memory_access);
}

template <typename Fn>
void ForEachLocalFlatAccess(ValueEmitContext& ctx, const IR::Inst& inst, Fn&& emit) {
	auto& state = ctx.state;
	auto mem = ctx.Memory(inst);
	auto high = ctx.Arg(inst, 2);
	const auto low = AddAddressOffset(state, mem, ctx.Arg(inst, 1), high);
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), low, ConstantU32(state, 2));
	const auto aligned = Binary(state, spv::OpIEqual, TypeBool(state), ConstantU32(state, 0),
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 3)));
	for (const auto kind: {IR::ResourceKind::Scratch, IR::ResourceKind::Lds}) {
		mem.kind = kind;
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto aperture = kind == IR::ResourceKind::Scratch ? Decoder::PrivateApertureHigh
		                                                       : Decoder::SharedApertureHigh;
		const auto selected = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, aperture));
		const auto valid = AndCondition(state, aligned,
		    AndCondition(state, selected, EmitMemoryElementInBounds(state, resource, index)));
		emit(resource, index, valid);
	}
}

uint32_t LoadLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		uint32_t result = 0;
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			const auto value = EmitValueOrZeroIfCondition(ctx.state, valid, [&]() {
				return LoadWordInBounds(ctx, resource, index);
			});
			result = result == 0 ? value : Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state), result, value);
		});
		return result;
	});
}

void StoreLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			EmitIfCondition(ctx.state, valid, [&]() {
				StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, inst.NumArgs() - 2));
			});
		});
	});
}

void StoreWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t data) {
	if (resource.object_pointer == 0u) return;
	const auto index     = DwordIndex(ctx, inst, mem, &resource);
	const auto in_bounds = BufferIndexInBounds(ctx, inst, mem, resource,
	    EmitStorageElementInBounds(ctx.state, resource, index));
	EmitIfCondition(ctx.state, in_bounds, [&]() {
		StoreWordInBounds(ctx, resource, index, data);
	});
}

void StoreWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreWordPrepared(ctx, inst, selected, resource, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

template <typename Fn>
uint32_t EmitAtomicAccess(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& operation) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		auto index = DwordIndex(ctx, inst, mem);
		if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
			// Keep region-address truncation local to DS atomics.
			index = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), index,
			               ConstantU32(ctx.state, 0x3fffu));
		}
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		return EmitValueOrZeroIfCondition(
		    ctx.state, EmitMemoryElementInBounds(ctx.state, resource, index), [&]() {
			    return operation(EmitMemoryElementPointer(ctx.state, resource, index));
		    });
	});
}

template <typename Fn>
uint32_t EmitAtomicUpdate(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& replacement) {
	const auto value = ctx.Arg(inst, inst.NumArgs() - 2);
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		return AtomicUpdate(ctx.state, pointer, mem.kind, [&](uint32_t old) {
			return replacement(ctx.state, old, value);
		});
	});
}

uint32_t AtomicIncrement(EmitterState& state, uint32_t old, uint32_t limit) {
	// old >= limit ? 0 : old + 1 (unsigned).
	const auto wrap = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), old, limit);
	const auto next = Binary(state, spv::OpIAdd, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, ConstantU32(state, 0), next);
}

uint32_t AtomicDecrement(EmitterState& state, uint32_t old, uint32_t limit) {
	// old == 0 || old > limit ? limit : old - 1 (unsigned).
	const auto zero  = Binary(state, spv::OpIEqual, TypeBool(state), old, ConstantU32(state, 0));
	const auto above = Binary(state, spv::OpUGreaterThan, TypeBool(state), old, limit);
	const auto wrap  = Binary(state, spv::OpLogicalOr, TypeBool(state), zero, above);
	const auto next  = Binary(state, spv::OpISub, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, limit, next);
}

struct PreparedFormattedMemory {
	Format::BufferFormatInfo info;
	MemoryResourceAccess     resource;
	uint32_t                 base = 0;
	uint32_t                 in_bounds = 0;
};

PreparedFormattedMemory PrepareFormattedMemory(ValueEmitContext& ctx, const IR::Inst& inst,
                                               const IR::MemoryInfo& mem,
                                               const MemoryResourceAccess& resource,
                                               const Format::BufferFormatInfo& info) {
	PreparedFormattedMemory plan;
	plan.info      = info;
	plan.resource  = resource;
	const auto start = ByteAddress(ctx, inst, mem, &resource);
	// Check the whole, unaligned format span before aligning the actual memory address.
	const auto end = Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), start,
	                        ConstantU32(ctx.state, info.byte_size - 1u));
	const auto last_index = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), end,
	                               ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	plan.in_bounds = BufferIndexInBounds(ctx, inst, mem, resource, AndCondition(
	    ctx.state, Binary(ctx.state, spv::OpUGreaterThanEqual, TypeBool(ctx.state), end, start),
	    EmitMemoryElementInBounds(ctx.state, plan.resource, last_index)));
	plan.base = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), start,
	                   ConstantU32(ctx.state, ~(std::min(4u, info.byte_size) - 1u)));
	return plan;
}

std::pair<uint32_t, uint32_t> FormattedComponentAddress(EmitterState& state,
                                                       const PreparedFormattedMemory& plan,
                                                       uint32_t component) {
	// Components advance sequentially from one address; do not reapply buffer swizzling.
	const auto offset = Format::GetFormatComponentByteOffset(plan.info, component);
	const auto address = offset == 0u ? plan.base : Binary(
	    state, spv::OpIAdd, TypeU32(state), plan.base, ConstantU32(state, offset));
	return {address, Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                        ConstantU32(state, std::countr_zero(plan.resource.element_bits / 8u)))};
}

uint32_t LoadFormattedInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                               const PreparedFormattedMemory& plan, uint32_t output_component) {
	return LoadFormattedComponent(
	    ctx, plan.info, ResolveFormattedSource(ctx, mem, plan.info, output_component),
	    [&](uint32_t component) {
		    return LoadWordInBounds(ctx, plan.resource,
		                            FormattedComponentAddress(ctx.state, plan, component).second);
	    },
	    [&](uint32_t component, uint32_t bits) {
		    const auto [address, index] = FormattedComponentAddress(ctx.state, plan, component);
		    return LoadSubwordInBounds(ctx, plan.resource, address, index, bits);
	    });
}

uint32_t ConstructU32Composite(EmitterState& state, uint32_t components,
                               const std::array<uint32_t, 4>& values) {
	if (components == 1u) return values[0];
	const auto            result = state.builder.AllocateId();
	std::vector<uint32_t> words {spv::OpCompositeConstruct, TypeU32Composite(state, components),
	                             result};
	words.insert(words.end(), values.begin(), values.begin() + components);
	state.builder.AddFunction(words);
	return result;
}

uint32_t FormattedOutOfBoundsValue(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                   const PreparedFormattedMemory& plan, uint32_t components) {
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < components; component++) {
		const auto source = ResolveFormattedSource(ctx, mem, plan.info, component);
		values[component] = FormattedConstant(ctx, plan.info, source.kind);
	}
	return ConstructU32Composite(ctx.state, components, values);
}

uint32_t LoadFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                               const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                               const Format::BufferFormatInfo& info, uint32_t components) {
	auto&      state = ctx.state;
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const auto plan = resource.object_pointer == 0u ? PreparedFormattedMemory{.info = info}
	                                              : PrepareFormattedMemory(ctx, inst, mem, resource, info);
	const auto out_of_bounds = FormattedOutOfBoundsValue(ctx, mem, plan, count);
	const auto value = resource.object_pointer == 0u ? out_of_bounds : EmitValueOrDefaultIfCondition(
	    state, plan.in_bounds, TypeU32Composite(state, count), out_of_bounds, [&]() {
		    std::array<uint32_t, 4> values {};
		    for (uint32_t component = 0; component < count; component++) {
			    values[component] = LoadFormattedInBounds(ctx, mem, plan, component);
		    }
		    return ConstructU32Composite(state, count, values);
	    });
	if (mem.data_bits != 16u) return value;
	const bool integer = info.type == Format::ComponentType::Uint ||
	                     info.type == Format::ComponentType::Sint;
	const auto scalar = [&](uint32_t component) {
		if (component >= count) return integer ? ConstantU32(state, 0u) : ConstantF32(state, 0);
		auto result = value;
		if (count != 1u) {
			result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), result, value,
			                          component);
		}
		if (info.type == Format::ComponentType::Uint) {
			return EmitUMin32(state, result, ConstantU32(state, 0xffffu));
		}
		if (info.type == Format::ComponentType::Sint) {
			const auto lower = EmitSMax32(state, result, ConstantU32(state, 0xffff8000u));
			return EmitSMin32(state, lower, ConstantU32(state, 0x7fffu));
		}
		return EmitBitCastF32U32(state, result);
	};
	std::array<uint32_t, 4> packed {};
	for (uint32_t word = 0; word < components; word++) {
		const auto low  = scalar(word * 2u);
		const auto high = scalar(word * 2u + 1u);
		if (integer) {
			packed[word] = Binary(
			    state, spv::OpBitwiseOr, TypeU32(state),
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 0xffffu)),
			    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), high, ConstantU32(state, 16u)));
		} else {
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair,
			                          low, high);
			packed[word] = EmitPackHalf2x16(state, pair);
		}
	}
	return ConstructU32Composite(state, components, packed);
}

void StoreFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             const Format::BufferFormatInfo& info, uint32_t data,
                             uint32_t components) {
	if (resource.object_pointer == 0u) return;
	// RDNA2 formatted stores transfer the entire format, zero-filling missing VGPRs.
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const auto plan = PrepareFormattedMemory(ctx, inst, mem, resource, info);
	EmitIfCondition(ctx.state, plan.in_bounds, [&]() {
		auto packed = ConstantU32(ctx.state, 0);
		for (uint32_t component = 0; component < info.component_count; component++) {
			auto value = ConstantU32(ctx.state, 0);
			if (component < count) {
				const auto word = mem.data_bits == 16u ? component / 2u : component;
				value = data;
				if (components != 1u) {
					value = ctx.state.builder.AllocateId();
					ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state),
					                              value, data, word);
				}
				if (mem.data_bits == 16u && (component & 1u) != 0u)
					value = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), value,
					               ConstantU32(ctx.state, 16u));
			}
			value = EncodeFormattedStoreComponent(ctx.state, info, component, value, mem.data_bits);
			const auto bits = info.component_bits[component];
			if (info.packed_bitfield) {
				packed = EmitBitFieldInsert(
				    ctx.state, packed, value,
				    ConstantU32(ctx.state, info.component_bit_offset[component]),
				    ConstantU32(ctx.state, bits));
			} else {
				const auto [address, index] = FormattedComponentAddress(ctx.state, plan, component);
				if (bits == 8u || bits == 16u) {
					StoreSubwordInBounds(ctx, mem, plan.resource, address, index, bits, value);
				} else {
					StoreWordInBounds(ctx, plan.resource, index, value);
				}
			}
		}
		if (info.packed_bitfield) {
			StoreWordInBounds(ctx, plan.resource,
			                  FormattedComponentAddress(ctx.state, plan, 0u).second, packed);
		}
	});
}

uint32_t LoadIndirectScalarBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state  = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto  word1  = ctx.Arg(handle, 1);
	const auto  stride = EmitBitFieldUExtract(state, word1, ConstantU32(state, 16),
	                                         ConstantU32(state, 14));
	const auto  size   = Binary(state, spv::OpIMul, TypeU64(state),
	                            Unary(state, spv::OpUConvert, TypeU64(state),
	                                  EmitUMax32(state, stride, ConstantU32(state, 1))),
	                            Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(handle, 2)));
	const auto  offset = Binary(state, spv::OpIAdd, TypeU64(state),
	                            Unary(state, spv::OpUConvert, TypeU64(state),
	                                  Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                                         ctx.Arg(inst, 1), ConstantU32(state, ~3u))),
	                            ConstantU64(state, ctx.Memory(inst).offset & ~3u));
	const auto  end =
	    Binary(state, spv::OpIAdd, TypeU64(state), offset, ConstantU64(state, sizeof(uint32_t)));
	const auto base = PackU64(
	    state,
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), ctx.Arg(handle, 0),
	           ConstantU32(state, ~3u)),
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), word1, ConstantU32(state, 0xffffu)));
	return LoadBdaDword(ctx, Binary(state, spv::OpIAdd, TypeU64(state), base, offset), false,
	                    Binary(state, spv::OpULessThanEqual, TypeBool(state), end, size));
}

struct IndirectBufferAccess {
	uint32_t address;
	uint32_t offset;
	uint32_t stride;
	uint32_t swizzle;
	uint32_t format;
	uint32_t selector;  // DST_SEL_X of a formatted access.
	uint32_t selectors; // Word 3: DST_SEL_X/Y/Z/W at bits 0, 3, 6 and 9.
	uint32_t mode;
	uint32_t records;
	uint32_t index_in_bounds;
	uint32_t scalar_in_bounds;
	uint32_t raw_records;
	uint32_t raw_index_in_bounds;
};

std::array<uint32_t, 8> IndirectBufferArgs(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	auto offset = ctx.Arg(inst, 2);
	if (ctx.Memory(inst).offset != 0u) {
		const auto immediate = ConstantU32(state, ctx.Memory(inst).offset);
		offset = offset == ConstantU32(state, 0) ? immediate
		    : Binary(state, spv::OpIAdd, TypeU32(state), offset, immediate);
	}
	return {ctx.Arg(handle, 0), ctx.Arg(handle, 1), ctx.Arg(handle, 2), ctx.Arg(handle, 3),
	        ctx.Arg(inst, 1), offset, ctx.Arg(inst, 3), BufferLane(state)};
}

IndirectBufferAccess PrepareIndirectBuffer(EmitterState& state,
                                           const std::array<uint32_t, 8>& args, bool formatted) {
	const auto& [word0, word1, records, word3, input_index, offset, soffset, lane] = args;
	const auto field = [&](uint32_t word, uint32_t first, uint32_t count) {
		return EmitBitFieldUExtract(state, word, ConstantU32(state, first), ConstantU32(state, count));
	};
	const auto nonzero = [&](uint32_t value) {
		return Binary(state, spv::OpINotEqual, TypeBool(state), value, ConstantU32(state, 0));
	};
	const auto stride  = field(word1, 16, 14);
	const auto swizzle = AndCondition(state, nonzero(stride), nonzero(field(word1, 31, 1)));
	const auto index = Binary(
	    state, spv::OpIAdd, TypeU32(state), input_index,
	    Select(state, TypeU32(state), nonzero(field(word3, 23, 1)), lane,
	           ConstantU32(state, 0)));
	const auto address = CalculateBufferAddress(state, index, offset, soffset, 0u, stride, swizzle,
	                                            field(word3, 21, 2));
	const auto base        = PackU64(state, word0, field(word1, 0, 16));
	const auto raw_records = Binary(state, spv::OpISub, TypeU32(state), records, soffset);
	return {
	    .address          = Binary(state, spv::OpIAdd, TypeU64(state), base,
	                               Unary(state, spv::OpUConvert, TypeU64(state), address.byte)),
	    .offset           = address.offset,
	    .stride           = stride,
	    .swizzle          = swizzle,
	    .format           = field(word3, 12, 7),
	    .selector         = formatted ? field(word3, 0, 3) : 0u,
	    .selectors        = word3,
	    .mode             = field(word3, 28, 2),
	    .records          = records,
	    .index_in_bounds  = Binary(state, spv::OpULessThan, TypeBool(state), index, records),
	    .scalar_in_bounds = Binary(state, spv::OpULessThanEqual, TypeBool(state), soffset, records),
	    .raw_records      = raw_records,
	    .raw_index_in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index, raw_records),
	};
}

uint32_t IndirectBufferInBounds(EmitterState& state, const IndirectBufferAccess& buffer,
                                uint32_t displacement, uint32_t bytes, bool formatted) {
	const auto offset = displacement == 0u ? buffer.offset : Binary(
	    state, spv::OpIAdd, TypeU32(state), buffer.offset, ConstantU32(state, displacement));
	const auto has_payload = [&](uint32_t size) {
		return AndCondition(
		    state, Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), size, bytes),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state), offset,
		           Binary(state, spv::OpISub, TypeU32(state), size, bytes)));
	};
	const auto structured = AndCondition(
	    state, buffer.index_in_bounds,
	    formatted ? has_payload(buffer.stride)
	              : Binary(state, spv::OpULessThan, TypeBool(state), offset, buffer.stride));
	// OOB_SELECT=3 reduces NUM_RECORDS by SOFFSET before its offset/index checks.
	const auto raw = AndCondition(
	    state, buffer.scalar_in_bounds,
	    Select(state, TypeBool(state), buffer.swizzle,
	           AndCondition(state, buffer.raw_index_in_bounds, has_payload(buffer.stride)),
	           has_payload(buffer.raw_records)));
	auto in_bounds = Select(
	    state, TypeBool(state),
	    Binary(state, spv::OpIEqual, TypeBool(state), buffer.mode, ConstantU32(state, 0)),
	    structured, buffer.index_in_bounds);
	in_bounds = Select(
	    state, TypeBool(state),
	    Binary(state, spv::OpULessThan, TypeBool(state), buffer.mode, ConstantU32(state, 2)),
	    in_bounds,
	    Select(state, TypeBool(state),
	           Binary(state, spv::OpIEqual, TypeBool(state), buffer.mode, ConstantU32(state, 2)),
	           Binary(state, spv::OpINotEqual, TypeBool(state), buffer.records, ConstantU32(state, 0)),
	           raw));
	return in_bounds;
}

// `active` is the lane's EXEC bit: an inactive lane reads zero, as a component out of bounds does.
uint32_t LoadIndirectBuffer(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                            uint32_t bits, uint32_t components, bool coherent, uint32_t active) {
	auto& state = ctx.state;
	const auto valid_format = AndCondition(
	    state, active,
	    Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format, ConstantU32(state, 0)));
	const auto base         = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                                 ConstantU64(state, ~uint64_t {3}));
	std::array<uint32_t, 4> addresses {}, conditions {};
	for (uint32_t component = 0; component < components; ++component) {
		addresses[component] = component == 0u ? base
		                                       : Binary(state, spv::OpIAdd, TypeU64(state), base,
		                                                ConstantU64(state, component * 4u));
		conditions[component] =
		    AndCondition(state, valid_format,
		                 IndirectBufferInBounds(state, buffer, component * 4u,
		                                        ConstantU32(state, bits / 8u), false));
	}
	auto values = LoadBdaDwords(state, {addresses.data(), components},
	                            {conditions.data(), components}, coherent);
	if (bits != 32u) {
		const auto byte = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		                         Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
		                         ConstantU32(state, bits == 8u ? 3u : 2u));
		const auto shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3u));
		for (uint32_t component = 0; component < components; ++component) {
			values[component] =
			    EmitBitFieldUExtract(state, values[component], shift, ConstantU32(state, bits));
		}
	}
	return ConstructU32Composite(state, components, values);
}

// The device address of a guest address that `condition` wants written, and whether it is
// resident; a wanted page that is not resident records a fault.
std::pair<uint32_t, uint32_t> ResolveBdaStore(EmitterState& state, uint32_t address,
                                              uint32_t condition) {
	const auto [page, entry, watched] = BdaPageEntry(state, address);
	const auto present =
	    Binary(state, spv::OpINotEqual, TypeBool(state), entry, ConstantU64(state, 0));
	// A watched page is written as a resident one and reported as a fault.
	const auto reported =
	    Binary(state, spv::OpLogicalOr, TypeBool(state),
	           Unary(state, spv::OpLogicalNot, TypeBool(state), present), watched);
	EmitIfCondition(state, AndCondition(state, condition, reported),
	                [&]() { RecordBdaFault(state, page); });
	const auto pointer = Binary(state, spv::OpIAdd, TypeU64(state), entry,
	                            Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
	                                   ConstantU64(state, BufferCache::CACHING_PAGESIZE - 1)));
	return {AndCondition(state, condition, present), pointer};
}

// A raw store through a GPU-selected V#: the same address and bounds rules as an indirect load,
// written through the device address of the selected buffer. A byte or short is merged into its
// DWORD atomically, as for a bound buffer. The lane, bounds and residency conditions share one
// branch for the fault and one for the store.
void StoreIndirectBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t bits) {
	auto&      state  = ctx.state;
	const auto buffer = PrepareIndirectBuffer(state, IndirectBufferArgs(ctx, inst), false);
	const auto valid_format =
	    Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format, ConstantU32(state, 0));
	const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                            ConstantU64(state, ~uint64_t {3}));
	const auto data    = ctx.Arg(inst, inst.NumArgs() - 2);
	const auto wanted =
	    AndCondition(state, ctx.Arg(inst, inst.NumArgs() - 1),
	                 AndCondition(state, valid_format,
	                              IndirectBufferInBounds(state, buffer, 0u,
	                                                     ConstantU32(state, bits / 8u), false)));
	const auto [resident, bda] = ResolveBdaStore(state, aligned, wanted);
	EmitIfCondition(state, resident, [&]() {
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
		                          bda);
		if (bits == 32u) {
			constexpr uint32_t alignment = sizeof(uint32_t);
			state.builder.AddFunction(spv::OpStore, pointer, data, spv::MemoryAccessAlignedMask,
			                          alignment);
			return;
		}
		const auto field = ConstantU32(state, bits == 8u ? 0xffu : 0xffffu);
		const auto shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		           Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		                  Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
		                  ConstantU32(state, 3)),
		           ConstantU32(state, 3));
		const auto mask = Binary(state, spv::OpShiftLeftLogical, TypeU32(state), field, shift);
		const auto value =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		           Binary(state, spv::OpBitwiseAnd, TypeU32(state), data, field), shift);
		AtomicUpdate(state, pointer, IR::ResourceKind::Buffer, [&](uint32_t old) {
			return Binary(state, spv::OpBitwiseOr, TypeU32(state),
			              Binary(state, spv::OpBitwiseAnd, TypeU32(state), old,
			                     Unary(state, spv::OpNot, TypeU32(state), mask)),
			              value);
		});
	});
}

// The V# format of a GPU-selected buffer is only known at run time. Rather than switching over
// every format per load, each load reads its format's layout from one Private table: three DWORDs
// per format up to k32_32_32_32Float holding the component widths and bit offsets (a byte each)
// and the number type | component count << 4 | element bytes << 8. Unknown formats are zero.
uint32_t IndirectFormatTable(EmitterState& state) {
	if (state.indirect_format_table != 0) return state.indirect_format_table;
	constexpr uint32_t Formats =
	    static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	std::vector<uint32_t> words;
	words.reserve(Formats * 3u);
	for (uint32_t format = 0; format < Formats; ++format) {
		const auto info   = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		uint32_t   widths = 0, offsets = 0, meta = 0;
		if (info.type != Format::ComponentType::Unknown) {
			for (uint32_t component = 0; component < info.component_count; ++component) {
				widths |= info.component_bits[component] << (component * 8u);
				offsets |= info.component_bit_offset[component] << (component * 8u);
			}
			meta = static_cast<uint32_t>(info.type) | (info.component_count << 4u) |
			       (info.byte_size << 8u);
		}
		words.push_back(ConstantU32(state, widths));
		words.push_back(ConstantU32(state, offsets));
		words.push_back(ConstantU32(state, meta));
	}
	const auto array = state.builder.Type(spv::OpTypeArray, TypeU32(state),
	                                      ConstantU32(state, static_cast<uint32_t>(words.size())));
	const auto initializer =
	    state.builder.Constant(spv::OpConstantComposite, array, std::span<const uint32_t>(words));
	state.indirect_format_table = state.builder.DefineGlobalVariable(
	    TypePointer(state, spv::StorageClassPrivate, array), spv::StorageClassPrivate, initializer);
	// AddEntryPoint lists every global variable as an interface from SPIR-V 1.4 on.
	return state.indirect_format_table;
}

// One component of a formatted load through a GPU-selected V#, with the same rules as a bound
// formatted load: DST_SEL constants, sign extension, and normalization per number type.
uint32_t DecodeIndirectFormatted(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                                 uint32_t selector, bool d16) {
	auto&      state = ctx.state;
	const auto u32   = TypeU32(state);
	const auto f32   = TypeF32(state);
	const auto table = IndirectFormatTable(state);
	const auto entry = [&](uint32_t slot) {
		const auto index =
		    Binary(state, spv::OpIAdd, u32,
		           Binary(state, spv::OpIMul, u32, buffer.format, ConstantU32(state, 3)),
		           ConstantU32(state, slot));
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassPrivate, u32), pointer, table,
		                          index);
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, value, pointer);
		return value;
	};
	const auto field = [&](uint32_t word, uint32_t first, uint32_t count) {
		return EmitBitFieldUExtract(state, word, first, ConstantU32(state, count));
	};
	const auto equal = [&](uint32_t value, uint32_t constant) {
		return Binary(state, spv::OpIEqual, TypeBool(state), value, ConstantU32(state, constant));
	};
	const auto is_type = [&](Format::ComponentType type, uint32_t value) {
		return equal(value, static_cast<uint32_t>(type));
	};
	// Formats past the table read as unknown.
	const auto format_in_table = Binary(
	    state, spv::OpULessThanEqual, TypeBool(state), buffer.format,
	    ConstantU32(state, static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float)));
	return EmitValueOrZeroIfCondition(state, format_in_table, [&]() {
		const auto widths  = entry(0);
		const auto offsets = entry(1);
		const auto meta    = entry(2);
		const auto type    = field(meta, ConstantU32(state, 0), 4);
		const auto count   = field(meta, ConstantU32(state, 4), 4);
		const auto bytes   = field(meta, ConstantU32(state, 8), 8);
		const auto integer = AndCondition(
		    state,
		    Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), type, ConstantU32(state, 1)),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state), type, ConstantU32(state, 2)));
		const auto is_signed = Binary(state, spv::OpLogicalOr, TypeBool(state),
		                              is_type(Format::ComponentType::Sint, type),
		                              Binary(state, spv::OpLogicalOr, TypeBool(state),
		                                     is_type(Format::ComponentType::Snorm, type),
		                                     is_type(Format::ComponentType::Sscaled, type)));
		// DST_SEL: 0 = zero, 1 = one, 4-7 = component (wrapped by the component count).
		const auto one      = Select(state, u32, integer, ConstantU32(state, 1u),
		                             ConstantU32(state, std::bit_cast<uint32_t>(1.0f)));
		const auto constant = Select(state, u32, equal(selector, 1u), one, ConstantU32(state, 0));
		const auto value    = EmitValueOrDefaultIfCondition(
		    state,
		    Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selector,
		           ConstantU32(state, 4)),
		    u32, constant, [&]() {
			    const auto component =
			        Binary(state, spv::OpUMod, u32,
			               Binary(state, spv::OpISub, u32, selector, ConstantU32(state, 4)),
			               EmitUMax32(state, count, ConstantU32(state, 1)));
			    const auto shift8 =
			        Binary(state, spv::OpShiftLeftLogical, u32, component, ConstantU32(state, 3));
			    const auto width =
			        EmitBitFieldUExtract(state, widths, shift8, ConstantU32(state, 8));
			    const auto offset =
			        EmitBitFieldUExtract(state, offsets, shift8, ConstantU32(state, 8));
			    // The element is aligned to min(4, bytes); a field never straddles a DWORD.
			    const auto align =
			        Select(state, u32,
			               Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), bytes,
			                      ConstantU32(state, 4)),
			               ConstantU32(state, 4), EmitUMax32(state, bytes, ConstantU32(state, 1)));
			    const auto base = Binary(
			        state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
			        Unary(state, spv::OpNot, TypeU64(state),
			              Unary(state, spv::OpUConvert, TypeU64(state),
			                    Binary(state, spv::OpISub, u32, align, ConstantU32(state, 1)))));
			    const auto element = Binary(state, spv::OpIAdd, TypeU64(state), base,
			                                Unary(state, spv::OpUConvert, TypeU64(state),
			                                      Binary(state, spv::OpShiftRightLogical, u32,
			                                             offset, ConstantU32(state, 3))));
			    const auto shift =
			        Binary(state, spv::OpIAdd, u32,
			               Binary(state, spv::OpShiftLeftLogical, u32,
			                      Binary(state, spv::OpBitwiseAnd, u32,
			                             Unary(state, spv::OpUConvert, u32, element),
			                             ConstantU32(state, 3)),
			                      ConstantU32(state, 3)),
			               Binary(state, spv::OpBitwiseAnd, u32, offset, ConstantU32(state, 7)));
			    const auto in_bounds = IndirectBufferInBounds(state, buffer, 0u, bytes, true);
			    const auto word = LoadBdaDword(ctx,
			                                   Binary(state, spv::OpBitwiseAnd, TypeU64(state),
			                                          element, ConstantU64(state, ~uint64_t {3})),
			                                   false, in_bounds);
			    const auto full = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), width,
			                             ConstantU32(state, 32));
			    const auto clamped_width = EmitUMin32(state, width, ConstantU32(state, 31));
			    const auto unsigned_raw =
			        Select(state, u32, full, word,
			               EmitBitFieldUExtract(state, word, shift, clamped_width));
			    const auto sign_extracted = state.builder.AllocateId();
			    state.builder.AddFunction(spv::OpBitFieldSExtract, TypeI32(state), sign_extracted,
			                              Unary(state, spv::OpBitcast, TypeI32(state), word), shift,
			                              clamped_width);
			    const auto signed_raw = Select(state, u32, full, word,
			                                   Unary(state, spv::OpBitcast, u32, sign_extracted));
			    const auto raw        = Select(state, u32, is_signed, signed_raw, unsigned_raw);
			    // Normalization, as NormalizeFormatComponent with a run-time width.
			    const auto as_float = [&](uint32_t value) {
				    return Unary(state, spv::OpBitcast, u32, value);
			    };
			    const auto unsigned_f = Unary(state, spv::OpConvertUToF, f32, raw);
			    const auto signed_f   = Unary(state, spv::OpConvertSToF, f32,
			                                  Unary(state, spv::OpBitcast, TypeI32(state), raw));
			    const auto unorm_max  = Unary(state, spv::OpConvertUToF, f32,
			                                  Binary(state, spv::OpISub, u32,
			                                         Binary(state, spv::OpShiftLeftLogical, u32,
			                                                ConstantU32(state, 1), clamped_width),
			                                         ConstantU32(state, 1)));
			    const auto snorm_max =
			        Unary(state, spv::OpConvertUToF, f32,
			              Binary(state, spv::OpISub, u32,
			                     Binary(state, spv::OpShiftLeftLogical, u32, ConstantU32(state, 1),
			                            Binary(state, spv::OpISub, u32, clamped_width,
			                                   ConstantU32(state, 1))),
			                     ConstantU32(state, 1)));
			    // A run-time divisor is not folded exactly, so the end points are selected: the
			    // largest code is exactly 1.0 and the most negative SNORM codes are exactly -1.0.
			    const auto one_f     = ConstantF32Value(state, 1.0f);
			    const auto unorm_top = Binary(state, spv::OpFOrdGreaterThanEqual, TypeBool(state),
			                                  unsigned_f, unorm_max);
			    const auto unorm =
			        as_float(Select(state, f32, unorm_top, one_f,
			                        Binary(state, spv::OpFDiv, f32, unsigned_f, unorm_max)));
			    const auto snorm_top = Binary(state, spv::OpFOrdGreaterThanEqual, TypeBool(state),
			                                  signed_f, snorm_max);
			    const auto snorm_low =
			        Binary(state, spv::OpFOrdLessThanEqual, TypeBool(state), signed_f,
			               Unary(state, spv::OpFNegate, f32, snorm_max));
			    const auto snorm =
			        as_float(Select(state, f32, snorm_top, one_f,
			                        Select(state, f32, snorm_low, ConstantF32Value(state, -1.0f),
			                               Binary(state, spv::OpFDiv, f32, signed_f, snorm_max))));
			    const auto float_value =
			        Select(state, u32, full, raw,
			               Select(state, u32, equal(width, 16u),
			                      EmitBitcastF32ToU32(state, EmitF16BitsToF32(state, raw)),
			                      Select(state, u32, equal(width, 11u),
			                             EmitUFloatToF32Bits(state, raw, 11u),
			                             EmitUFloatToF32Bits(state, raw, 10u))));
			    auto result = raw; // Uint, Sint
			    result =
			        Select(state, u32, is_type(Format::ComponentType::Unorm, type), unorm, result);
			    result =
			        Select(state, u32, is_type(Format::ComponentType::Snorm, type), snorm, result);
			    result = Select(state, u32, is_type(Format::ComponentType::Uscaled, type),
			                    as_float(unsigned_f), result);
			    result = Select(state, u32, is_type(Format::ComponentType::Sscaled, type),
			                    as_float(signed_f), result);
			    return Select(state, u32, is_type(Format::ComponentType::Float, type), float_value,
			                  result);
		    });
		// Unknown formats (no table entry) read as zero.
		const auto decoded = Select(state, u32, equal(type, 0u), ConstantU32(state, 0), value);
		if (!d16) return decoded;
		// D16 VGPR form: integers saturate to 16 bits, everything else converts to half.
		const auto uint16 = EmitUMin32(state, decoded, ConstantU32(state, 0xffffu));
		const auto sint16 =
		    EmitSMin32(state, EmitSMax32(state, decoded, ConstantU32(state, 0xffff8000u)),
		               ConstantU32(state, 0x7fffu));
		const auto half = EmitConvertF16F32(state, EmitBitCastF32U32(state, decoded));
		return Select(state, u32, is_type(Format::ComponentType::Uint, type), uint16,
		              Select(state, u32, is_type(Format::ComponentType::Sint, type), sint16, half));
	});
}

// A formatted X/XY/XYZ/XYZW load through a GPU-selected V#: every output component takes its own
// DST_SEL from the descriptor and converts through the run-time format.
uint32_t LoadIndirectFormatted(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                               uint32_t components, bool coherent, uint32_t active) {
	auto& state = ctx.state;
	// Everything but the load is arithmetic, so an inactive lane computes it and drops it: one
	// select instead of a branch around every formatted load.
	const auto geometry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, 4), geometry,
	                          state.indirect_format_geometry_function, buffer.format);
	const auto field = [&](uint32_t index) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, geometry, index);
		return value;
	};
	const auto bytes     = field(0);
	const auto count     = field(1);
	const auto spacing   = field(2);
	const auto alignment = Unary(state, spv::OpUConvert, TypeU64(state), field(3));
	const auto base      = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                              Unary(state, spv::OpNot, TypeU64(state), alignment));
	const auto in_bounds = AndCondition(
	    state, active,
	    AndCondition(state,
	                 Binary(state, spv::OpINotEqual, TypeBool(state), bytes, ConstantU32(state, 0)),
	                 IndirectBufferInBounds(state, buffer, 0u, bytes, true)));
	std::array<uint32_t, 4> values {};
	for (uint32_t output = 0; output < components; ++output) {
		const auto selector  = output == 0u ? buffer.selector
		                                    : EmitBitFieldUExtract(state, buffer.selectors,
		                                                           ConstantU32(state, output * 3u),
		                                                           ConstantU32(state, 3u));
		const auto component = Binary(
		    state, spv::OpUMod, TypeU32(state),
		    Binary(state, spv::OpISub, TypeU32(state), selector, ConstantU32(state, 4)), count);
		const auto address =
		    Binary(state, spv::OpIAdd, TypeU64(state), base,
		           Unary(state, spv::OpUConvert, TypeU64(state),
		                 Binary(state, spv::OpIMul, TypeU32(state), component, spacing)));
		const auto from_memory = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selector,
		                                ConstantU32(state, 4));
		// Format alignment and component spacing keep every selected component within one DWORD.
		const auto word = LoadBdaDword(ctx,
		                               Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
		                                      ConstantU64(state, ~uint64_t {3})),
		                               coherent, AndCondition(state, from_memory, in_bounds));
		const auto byte =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		           Unary(state, spv::OpUConvert, TypeU32(state), address), ConstantU32(state, 3));
		const auto raw = Binary(
		    state, spv::OpShiftRightLogical, TypeU32(state), word,
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3)));
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, TypeU32(state), result,
		                          state.indirect_format_function, buffer.format, selector,
		                          component, raw);
		values[output] = Select(state, TypeU32(state), active, result, ConstantU32(state, 0));
	}
	return ConstructU32Composite(state, components, values);
}

// A typed (MTBUF) load through a GPU-selected V#: the instruction supplies the format and the
// channels in order; the V# supplies address, bounds and validity. An invalid V# reads zero.
uint32_t LoadIndirectTyped(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                           const IR::MemoryInfo& mem, uint32_t components, uint32_t active) {
	auto&      state = ctx.state;
	const auto info  = Format::GetFormatInfo(BufferFormat(ctx, mem));
	if (info.byte_size == 0u) return ConstantU32CompositeZero(state, components);
	const auto valid = AndCondition(
	    state, active,
	    AndCondition(
	        state,
	        Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format, ConstantU32(state, 0u)),
	        IndirectBufferInBounds(state, buffer, 0u, ConstantU32(state, info.byte_size), true)));
	const auto              base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                                      ConstantU64(state, ~uint64_t {3}));
	std::array<uint32_t, 4> words {};
	const auto              load_word = [&](uint32_t component) {
		const auto slot = Format::GetFormatComponentByteOffset(info, component) / 4u;
		auto&      word = words[slot];
		if (word != 0u) return word;
		const auto address = slot == 0u ? base
		                                : Binary(state, spv::OpIAdd, TypeU64(state), base,
		                                         ConstantU64(state, slot * 4u));
		word               = LoadBdaDword(ctx, address, mem.coherent, valid);
		if (info.byte_size < 4u) {
			const auto byte = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
			                         Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
			                         ConstantU32(state, 4u - info.byte_size));
			word            = Binary(state, spv::OpShiftRightLogical, TypeU32(state), word,
			                         Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte,
			                                ConstantU32(state, 3)));
		}
		return word;
	};
	const auto load_subword = [&](uint32_t component, uint32_t bits) {
		const auto byte = Format::GetFormatComponentByteOffset(info, component) % 4u;
		return EmitBitFieldUExtract(state, load_word(component), ConstantU32(state, byte * 8u),
		                            ConstantU32(state, bits));
	};
	std::array<uint32_t, 4> values {};
	for (uint32_t output = 0; output < components; ++output) {
		const auto value = LoadFormattedComponent(
		    ctx, info, ResolveFormattedSource(ctx, mem, info, output), load_word, load_subword);
		// Constant channels of an invalid or out-of-bounds access read zero as well.
		values[output] = Select(state, TypeU32(state), valid, value, ConstantU32(state, 0));
	}
	return ConstructU32Composite(state, components, values);
}

uint32_t LoadRawBuffer(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t components) {
	auto&      state  = ctx.state;
	const auto scalar = [&] {
		std::array<uint32_t, 4> values {};
		const bool swizzled = (StorageBufferPackedStride(state, mem) & (1u << 14u)) != 0u;
		// (A coherent pair keeps its two addresses: its single load compares them.)
		if (components > 1u && !swizzled && !mem.IsCoherentBufferPairLoad(inst.GetOpcode())) {
			// Consecutive DWORDs index from the first one's address.
			const auto first =
			    Binary(state, spv::OpShiftRightLogical, TypeU32(state),
			           AddBindingPrefix(state, BufferByteAddress(ctx, inst, mem, &resource),
			                            resource.byte_offset, components),
			           ConstantU32(state, 2));
			for (uint32_t component = 0; component < components; component++) {
				const auto index  = component == 0u
				                        ? first
				                        : EmitAddU32(state, first, ConstantU32(state, component));
				values[component] = EmitValueOrZeroIfCondition(
				    state, EmitStorageElementInBounds(state, resource, index),
				    [&]() { return LoadWordInBounds(ctx, resource, index); });
			}
			return ConstructU32Composite(state, components, values);
		}
		for (uint32_t component = 0; component < components; component++) {
			values[component] =
			    LoadWordPrepared(ctx, inst, RebaseRawComponent(mem, component), resource);
		}
		return ConstructU32Composite(state, components, values);
	};
	if (!mem.IsCoherentBufferPairLoad(inst.GetOpcode())) return scalar();

	const auto first  = ByteAddress(ctx, inst, mem, &resource);
	const auto second = ByteAddress(ctx, inst, RebaseRawComponent(mem, 1), &resource);
	const auto wide =
	    PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3],
	                                       resource.non_uniform ? resource.descriptor_index : 0u);
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, ConstantU32(state, 3));
	auto atomic =
	    Binary(state, spv::OpIEqual, TypeBool(state),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 7)),
	           ConstantU32(state, 0));
	atomic = AndCondition(state, atomic,
	                      Binary(state, spv::OpIEqual, TypeBool(state), second,
	                             EmitAddU32(state, first, ConstantU32(state, 4))));
	// The 64-bit alias requires the entire pair; partial and swizzled reads retain DWORD bounds.
	atomic = AndCondition(state, atomic, EmitMemoryElementInBounds(state, wide, index));
	const auto atomic_label = state.builder.AllocateId(), scalar_label = state.builder.AllocateId();
	const auto merge = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, atomic, atomic_label, scalar_label);
	EmitLabel(state, atomic_label);
	const auto pointer = EmitStorageBufferElementPointer(
	    state, wide, index, TypeStorageBufferElementPointer(state, 64));
	const auto snapshot = state.builder.AllocateId();
	// An acquire would be an S_BARRIER on AMD (Profile::subgroup_scope_fences): relaxed there,
	// followed by a subgroup-scope acquire that only keeps later accesses after it.
	state.builder.AddFunction(spv::OpAtomicLoad, TypeU64(state), snapshot, pointer,
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, state.subgroup_scope_fences
	                                                 ? spv::MemorySemanticsMaskNone
	                                                 : spv::MemorySemanticsAcquireMask |
	                                                       spv::MemorySemanticsUniformMemoryMask));
	if (state.subgroup_scope_fences) {
		state.builder.AddFunction(spv::OpMemoryBarrier, ConstantU32(state, spv::ScopeSubgroup),
		                          ConstantU32(state, spv::MemorySemanticsAcquireMask |
		                                                 spv::MemorySemanticsUniformMemoryMask));
	}
	const std::array<uint32_t, 4> words {
	    EmitCompositeExtractU64(state, snapshot, IR::Value(0u)),
	    EmitCompositeExtractU64(state, snapshot, IR::Value(1u))};
	const auto pair = ConstructU32Composite(state, 2, words);
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, scalar_label);
	const auto fallback    = scalar();
	const auto scalar_exit = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, merge);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeU32Composite(state, 2), result, pair, atomic_label,
	                          fallback, scalar_exit);
	return result;
}

// A D16 formatted X load through a GPU-selected V#: the selected component is decoded with the
// run-time format's layout and converted to its 16-bit VGPR form.
uint32_t LoadIndirectFormattedD16X(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                                   uint32_t active) {
	return EmitValueOrZeroIfCondition(ctx.state, active, [&]() {
		return DecodeIndirectFormatted(ctx, buffer, buffer.selector, true);
	});
}

// The load function of a GPU-selected access: data bits, components, coherence, formatted flag
// and, for a typed load, the instruction's format.
std::array<uint32_t, 5> IndirectBufferLoadKey(const IR::MemoryInfo& mem, uint32_t components) {
	return {mem.data_bits, components, uint32_t(mem.coherent), uint32_t(mem.formatted),
	        mem.typed ? uint32_t(Format::DecodeTBufferFormat(mem.data_format, mem.number_format))
	                  : UINT32_MAX};
}

uint32_t LoadBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto mem = ctx.Memory(inst);
	if (mem.kind == IR::ResourceKind::IndirectBuffer) {
		// The function reads zero for an inactive lane; a branch around every call would give the
		// driver one more region per inlined copy.
		const auto function =
		    state.indirect_buffer_load_functions.at(IndirectBufferLoadKey(mem, components));
		const auto            args   = IndirectBufferArgs(ctx, inst);
		const auto            result = state.builder.AllocateId();
		std::vector<uint32_t> words {spv::OpFunctionCall, TypeU32Composite(state, components),
		                             result, function};
		words.insert(words.end(), args.begin(), args.end());
		words.push_back(ctx.Arg(inst, inst.NumArgs() - 1));
		state.builder.AddFunction(words);
		return result;
	}
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU32Composite(state, components),
	    ConstantU32CompositeZero(state, components), [&]() {
		    return EmitBufferAccess(ctx, inst, mem, components, [&](const auto& selected, const auto& resource) {
			    const auto info = Format::GetFormatInfo(
			        selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			    if (info.type != Format::ComponentType::Unknown) {
				    return LoadFormattedPrepared(ctx, inst, selected, resource, info, components);
			    }
			    if (resource.object_pointer == 0u) return ConstantU32CompositeZero(state, components);
			    return LoadRawBuffer(ctx, inst, selected, resource, components);
		    });
	    });
}

void StoreBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto mem = ctx.Memory(inst);
		const auto composite = ctx.Arg(inst, inst.NumArgs() - 2);
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			const auto info = Format::GetFormatInfo(
			    selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			if (info.type != Format::ComponentType::Unknown) {
				StoreFormattedPrepared(ctx, inst, selected, resource, info, composite, components);
				return;
			}
			for (uint32_t component = 0; component < components; component++) {
				auto data = composite;
				if (components != 1u) {
					data = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite,
					                          component);
				}
				StoreWordPrepared(ctx, inst, RebaseRawComponent(selected, component), resource, data);
			}
		});
	});
}

uint32_t LoadWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU32Composite(state, components),
	    ConstantU32CompositeZero(state, components), [&]() {
		    const auto              mem      = ctx.Memory(inst);
		    const auto              resource = PrepareMemoryResourceAccess(state, mem);
		    const auto              base     = ByteAddress(ctx, inst, mem);
		    std::array<uint32_t, 4> values {};
		    for (uint32_t component = 0; component < components; component++) {
			    const auto address   = component == 0u
			                               ? base
			                               : Binary(state, spv::OpIAdd, TypeU32(state), base,
			                                        ConstantU32(state, component * 4u));
			    const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state),
			                                  address, ConstantU32(state, 2));
			    values[component]    = EmitValueOrZeroIfCondition(
			        state, EmitMemoryElementInBounds(state, resource, index),
			        [&]() { return LoadWordInBounds(ctx, resource, index); });
		    }
		    return ConstructU32Composite(state, components, values);
	    });
}

void StoreWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto mem      = ctx.Memory(inst);
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto base     = ByteAddress(ctx, inst, mem);
		for (uint32_t component = 0; component < components; component++) {
			const auto address = component == 0u ? base
			                                     : Binary(state, spv::OpIAdd, TypeU32(state), base,
			                                              ConstantU32(state, component * 4u));
			const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
			                              ConstantU32(state, 2));
			EmitIfCondition(state, EmitMemoryElementInBounds(state, resource, index),
			                [&]() {
				                StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, component + 1u));
			                });
		}
	});
}

} // namespace

uint32_t GetBdaPointer(EmitterState& state, uint32_t address) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU64(state), result,
	                          state.bda_pointer_function, address);
	return result;
}

void DefineIndirectBufferLoads(ValueEmitContext& ctx) {
	auto&      state = ctx.state;
	const auto key   = [&](const IR::Inst& inst) -> std::optional<std::array<uint32_t, 5>> {
		const auto components = IR::BufferComponentCount(inst.GetOpcode());
		if (components == 0u || inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer) {
			return std::nullopt;
		}
		const auto& memory = ctx.Memory(inst);
		if (memory.kind != IR::ResourceKind::IndirectBuffer ||
		    !memory.SupportsIndirectBufferLoad(inst.GetOpcode())) {
			return std::nullopt;
		}
		return IndirectBufferLoadKey(memory, components);
	};
	std::map<std::array<uint32_t, 5>, uint32_t> calls;
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			if (const auto found = key(inst)) calls[*found] += state.lane_count;
		}
	}
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			const auto found = key(inst);
			if (!found) continue;
			auto [entry, inserted] = state.indirect_buffer_load_functions.try_emplace(*found, 0u);
			if (!inserted) continue;
			const auto& memory     = ctx.Memory(inst);
			// Formatted loads convert through these; the D16 form decodes from the table and a
			// typed load takes its format from the instruction.
			if (memory.formatted && !memory.typed && memory.data_bits != 16u &&
			    state.indirect_format_function == 0u) {
				DefineIndirectBufferFormats(ctx);
			}
			const auto  components = (*found)[1];
			const auto function = entry->second = state.builder.AllocateId();
			const auto type = TypeU32(state);
			const auto result_type = TypeU32Composite(state, components);
			const auto signature =
			    state.builder.Type(spv::OpTypeFunction, result_type, type, type, type, type, type,
			                       type, type, type, TypeBool(state));
			const auto name = "load_indirect_buffer_" + std::to_string(memory.data_bits) + "x" +
			                  std::to_string(components) + (memory.coherent ? "_coherent" : "") +
			                  (memory.typed       ? "_typed" + std::to_string((*found)[4])
			                   : memory.formatted ? std::string("_formatted")
			                                      : std::string());
			state.builder.AddName(function, name.c_str());
			// NVIDIA inlines every call, and its compile time grows faster than the program: a
			// shader with hundreds of GPU-selected loads took minutes. From OutlinedLoadCalls call
			// sites the function stays a call.
			const auto control = calls[*found] >= OutlinedLoadCalls
			                         ? spv::FunctionControlDontInlineMask
			                         : spv::FunctionControlMaskNone;
			state.builder.AddFunction(spv::OpFunction, result_type, function, control, signature);
			std::array<uint32_t, 8> args;
			for (auto& arg: args) {
				arg = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFunctionParameter, type, arg);
			}
			const auto active = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionParameter, TypeBool(state), active);
			EmitLabel(state, state.builder.AllocateId());
			const auto buffer = PrepareIndirectBuffer(state, args, memory.formatted);
			const auto result =
			    memory.typed        ? LoadIndirectTyped(ctx, buffer, memory, components, active)
			    : !memory.formatted ? LoadIndirectBuffer(ctx, buffer, memory.data_bits, components,
			                                             memory.coherent, active)
			    : memory.data_bits == 16u
			        ? LoadIndirectFormattedD16X(ctx, buffer, active)
			        : LoadIndirectFormatted(ctx, buffer, components, memory.coherent, active);
			state.builder.AddFunction(spv::OpReturnValue, result);
			state.builder.AddFunction(spv::OpFunctionEnd);
		}
	}
}

void DefineIndirectBufferFormats(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	const auto type = TypeU32(state);
	constexpr auto format_count =
	    static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	{
		const auto result_type = TypeU32Composite(state, 4);
		const auto function_type = state.builder.Type(spv::OpTypeFunction, result_type, type);
		state.indirect_format_geometry_function = state.builder.AllocateId();
		const auto format = state.builder.AllocateId();
		state.builder.AddName(state.indirect_format_geometry_function,
		                      "indirect_buffer_format_geometry");
		state.builder.AddFunction(spv::OpFunction, result_type,
		                          state.indirect_format_geometry_function,
		                          spv::FunctionControlMaskNone, function_type);
		state.builder.AddFunction(spv::OpFunctionParameter, type, format);
		EmitLabel(state, state.builder.AllocateId());
		// A Private table rather than a switch: inlined at every formatted load, a switch over
		// every format gave the driver dozens of blocks per load. Formats past the table read
		// the first entry, as the switch's default did.
		std::vector<uint32_t> entries;
		entries.reserve(format_count);
		for (uint32_t item = 0; item < format_count; item++) {
			const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(item));
			entries.push_back(state.builder.Constant(
			    spv::OpConstantComposite, result_type, ConstantU32(state, info.byte_size),
			    ConstantU32(state, std::max(1u, info.component_count)),
			    ConstantU32(state, info.packed_bitfield ? 0u : info.component_bits[0] / 8u),
			    ConstantU32(state, info.byte_size == 0u ? 0u : std::min(4u, info.byte_size) - 1u)));
		}
		const auto array =
		    state.builder.Type(spv::OpTypeArray, result_type, ConstantU32(state, format_count));
		const auto table = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, array), spv::StorageClassPrivate,
		    state.builder.Constant(spv::OpConstantComposite, array,
		                           std::span<const uint32_t>(entries)));
		const auto index   = Select(state, type,
		                            Binary(state, spv::OpULessThan, TypeBool(state), format,
		                                   ConstantU32(state, format_count)),
		                            format, ConstantU32(state, 0));
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassPrivate, result_type),
		                          pointer, table, index);
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, result_type, result, pointer);
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
	const auto function_type = state.builder.Type(spv::OpTypeFunction, type, type, type, type, type);
	state.indirect_format_function = state.builder.AllocateId();
	const auto format = state.builder.AllocateId();
	const auto selector = state.builder.AllocateId();
	const auto component = state.builder.AllocateId();
	const auto raw = state.builder.AllocateId();
	state.builder.AddName(state.indirect_format_function, "convert_indirect_buffer_format");
	state.builder.AddFunction(spv::OpFunction, type, state.indirect_format_function,
	                          spv::FunctionControlMaskNone, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, format);
	state.builder.AddFunction(spv::OpFunctionParameter, type, selector);
	state.builder.AddFunction(spv::OpFunctionParameter, type, component);
	state.builder.AddFunction(spv::OpFunctionParameter, type, raw);
	EmitLabel(state, state.builder.AllocateId());
	const auto result = EmitIndexSwitch(
	    state, format, format_count, TypeU32(state), [&](uint32_t format) {
		    const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		    if (info.type == Format::ComponentType::Unknown) return ConstantU32(state, 0);
		    const auto constant = Select(
		        state, TypeU32(state),
		        Binary(state, spv::OpIEqual, TypeBool(state), selector, ConstantU32(state, 1)),
		        FormattedConstant(ctx, info, FormattedSourceKind::One), ConstantU32(state, 0));
		    // The conversions are arithmetic on `raw`: selects keep each format one block.
		    const auto emit_component = [&](uint32_t component) {
			    return LoadFormattedComponent(
			        ctx, info, {FormattedSourceKind::Memory, component},
			        [&](uint32_t) { return raw; },
			        [&](uint32_t, uint32_t bits) {
				        return Binary(state, spv::OpBitwiseAnd, TypeU32(state), raw,
				                      ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
			        });
		    };
		    // A component past the format's count converts as the first, as the switch's
		    // default did.
		    auto converted = emit_component(0u);
		    for (uint32_t item = 1; info.packed_bitfield && item < info.component_count; item++) {
			    converted = Select(state, TypeU32(state),
			                       Binary(state, spv::OpIEqual, TypeBool(state), component,
			                              ConstantU32(state, item)),
			                       emit_component(item), converted);
		    }
		    return Select(state, TypeU32(state),
		                  Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selector,
		                         ConstantU32(state, 4)),
		                  converted, constant);
	    });
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

void DefineGetBdaPointer(EmitterState& state) {
	// Loads and stores read the page table inline (LoadBdaDwords, ResolveBdaStore); only the BVH
	// node fetches of both intersection forms call this function.
	const auto& info = state.program.info;
	if (!info.uses_dma || !(info.bvh || info.bvh8)) {
		return;
	}
	const auto type            = TypeU64(state);
	const auto function_type   = state.builder.Type(spv::OpTypeFunction, type, type);
	state.bda_pointer_function = state.builder.AllocateId();
	const auto address         = state.builder.AllocateId();
	const auto entry_label     = state.builder.AllocateId();
	state.builder.AddName(state.bda_pointer_function, "get_bda_pointer");
	state.builder.AddFunction(spv::OpFunction, type, state.bda_pointer_function,
	                          spv::FunctionControlMaskNone, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, address);
	EmitLabel(state, entry_label);

	const auto [page, base, watched] = BdaPageEntry(state, address);
	const auto missing = Binary(state, spv::OpIEqual, TypeBool(state), base, ConstantU64(state, 0));
	// A watched page is resident and reported as a fault.
	EmitIfCondition(state, Binary(state, spv::OpLogicalOr, TypeBool(state), missing, watched),
	                [&]() { RecordBdaFault(state, page); });
	const auto offset    = Binary(state, spv::OpBitwiseAnd, type, address,
	                              ConstantU64(state, BufferCache::CACHING_PAGESIZE - 1));
	const auto available = Binary(state, spv::OpIAdd, type, base, offset);
	const auto result    = Select(state, type, missing, ConstantU64(state, 0), available);
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

uint32_t EmitAtomic32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem = ctx.Memory(inst);
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		const auto scope =
		    mem.kind == IR::ResourceKind::Lds ? spv::ScopeWorkgroup : spv::ScopeDevice;
		const auto old = EmitAtomicOperation(ctx, inst, pointer, scope);
		EmitAtomicMemoryBarrier(ctx.state, mem.kind);
		return old;
	});
}

uint32_t EmitBufferAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem   = ctx.Memory(inst);
	auto&       state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU64(state), ConstantU64(state, 0), [&]() {
		    const auto resource =
		        PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3]);
		    const auto byte_address = ByteAddress(ctx, inst, mem);
		    const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), byte_address,
		                              ConstantU32(state, 3u));
		    return EmitValueOrDefaultIfCondition(
		        state, EmitMemoryElementInBounds(state, resource, index), TypeU64(state),
		        ConstantU64(state, 0), [&]() {
			        const auto pointer = EmitStorageBufferElementPointer(
			            state, resource, index, TypeStorageBufferElementPointer(state, 64));
			        const auto old = EmitAtomicOperation(ctx, inst, pointer, spv::ScopeDevice);
			        EmitAtomicMemoryBarrier(state, mem.kind);
			        return old;
		        });
	    });
}

void EmitSharedAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	EnsureLdsStorage(state);
	const auto address = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                            ByteAddress(ctx, inst, mem), ConstantU32(state, 0xfff8u));
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                          ConstantU32(state, 3u));
	const auto in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index,
	                              ConstantU32(state, LdsDwordCount(state) / 2u));
	const auto active = EmitLogicalAndBool(state, ctx.Arg(inst, inst.NumArgs() - 1), in_bounds);
	const auto emit = [&]() {
		auto native_index = index;
		auto semantics = spv::MemorySemanticsWorkgroupMemoryMask;
		if (state.lds_storage_class == spv::StorageClassStorageBuffer) {
			native_index = EmitAddU32(state, index, EmitBinaryU32(
			    state, spv::OpShiftRightLogical, state.lds_base_dwords, ConstantU32(state, 1)));
			semantics = spv::MemorySemanticsUniformMemoryMask;
		}
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpAccessChain, TypePointer(state, state.lds_storage_class, TypeU64(state)),
		    pointer, state.lds_u64_variable, ConstantU32(state, 0), native_index);
		const auto old = state.builder.AllocateId();
		const auto opcode = SpirvAtomicOpcode(inst.GetOpcode());
		const auto scope = ConstantU32(state, spv::ScopeWorkgroup);
		// Ordered atomics can be an S_BARRIER on AMD (Profile::subgroup_scope_fences): relaxed
		// there, followed by a subgroup-scope barrier.
		const bool relaxed = state.subgroup_scope_fences;
		const auto acquire_release =
		    ConstantU32(state, relaxed ? spv::MemorySemanticsMaskNone
		                               : spv::MemorySemanticsAcquireReleaseMask | semantics);
		if (opcode == spv::OpAtomicCompareExchange) {
			// RDNA2 DS compares DATA and stores DATA2, opposite to BUFFER atomics.
			const auto acquire =
			    ConstantU32(state, relaxed ? spv::MemorySemanticsMaskNone
			                               : spv::MemorySemanticsAcquireMask | semantics);
			state.builder.AddFunction(opcode, TypeU64(state), old, pointer, scope, acquire_release,
			                          acquire, ctx.Arg(inst, 2), ctx.Arg(inst, 1));
		} else {
			state.builder.AddFunction(opcode, TypeU64(state), old, pointer, scope,
			                          acquire_release, ctx.Arg(inst, 1));
		}
		if (relaxed) {
			EmitAtomicMemoryBarrier(state, IR::ResourceKind::Lds);
		}
		return old;
	};
	if (inst.HasUses()) {
		ctx.Define(inst, EmitValueOrDefaultIfCondition(
		    state, active, TypeU64(state), ConstantU64(state, 0), emit));
	} else {
		EmitIfCondition(state, active, emit);
	}
}

uint32_t EmitBufferFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem       = ctx.Memory(inst);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::BufferAtomicFMax32;
	return EmitAtomicUpdate(ctx, inst, mem,
	                        [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                        return EmitFloatAtomicReplacement(state, old, value, max_value);
	                        });
}

void EmitSharedFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem       = ctx.Memory(inst);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::SharedAtomicFMax32;
	EmitAtomicUpdate(ctx, inst, mem,
	                 [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                 return EmitDsFloatAtomicReplacement(state, old, value, max_value);
	                 });
}

uint32_t EmitAppendConsume(ValueEmitContext& ctx, const IR::Inst& inst) {
	const bool append = inst.GetOpcode() == IR::ValueOpcode::DataAppend;
	auto&      state  = ctx.state;
	if (ctx.half == 1) {
		return ctx.other_half->Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	}
	const auto mem           = ctx.Memory(inst);
	const auto offset        = mem.offset & 0xfffcu;
	auto       address       = ConstantU32(state, offset);
	uint32_t   region_bounds = 0;
	if (mem.kind == IR::ResourceKind::Gds) {
		const auto m0 = ctx.Arg(inst, 0);
		const auto base =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), m0, ConstantU32(state, 16));
		const auto size =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), m0, ConstantU32(state, 0xffffu));
		address = Binary(state, spv::OpIAdd, TypeU32(state), base, address);
		// The entire M0 region must fit the PS5's 48 KiB GDS partition.
		region_bounds = AndCondition(
		    state, Binary(state, spv::OpULessThan, TypeBool(state),
		                  ConstantU32(state, offset + 3u), size),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state),
		           Binary(state, spv::OpIAdd, TypeU32(state), base, size),
		           ConstantU32(state, 0xc000u)));
	}
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), address, ConstantU32(state, 2));
	const auto access = PrepareMemoryResourceAccess(state, mem);
	// Elect and count from the guest EXEC words, which V_MBCNT also ranks lanes by.
	const auto low   = ctx.Arg(inst, 1);
	const auto high  = ctx.Arg(inst, 2);
	const auto count = Binary(state, spv::OpIAdd, TypeU32(state),
	                          Unary(state, spv::OpBitCount, TypeU32(state), low),
	                          Unary(state, spv::OpBitCount, TypeU32(state), high));
	const auto mask  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), mask, low, high,
	                          ConstantU32(state, 0), ConstantU32(state, 0));
	const auto first = ctx.FirstLane(mask);
	const auto source_lane =
	    state.lane_count == 2
	        ? Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 31))
	        : first;
	const auto is_first = Binary(
	    state, spv::OpIEqual, TypeBool(state),
	    state.lane_groups ? EmitLaneId(state) : EmitSubgroupLocalInvocationId(state), source_lane);
	auto bounds = EmitMemoryElementInBounds(state, access, index);
	if (mem.kind == IR::ResourceKind::Gds) {
		bounds = AndCondition(state, bounds, region_bounds);
	}
	const auto condition = AndCondition(
	    state, is_first,
	    AndCondition(state,
	                 Binary(state, spv::OpINotEqual, TypeBool(state), count, ConstantU32(state, 0)),
	                 bounds));
	const auto atomic = EmitValueOrZeroIfCondition(state, condition, [&]() {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(append ? spv::OpAtomicIAdd : spv::OpAtomicISub, TypeU32(state),
		                          value, EmitMemoryElementPointer(state, access, index),
		                          ConstantU32(state, mem.kind == IR::ResourceKind::Gds
		                                                 ? spv::ScopeDevice
		                                                 : spv::ScopeWorkgroup),
		                          ConstantU32(state, spv::MemorySemanticsMaskNone), count);
		return value;
	});
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), atomic,
	                          EmitLaneGroupLane(state, source_lane));
	return result;
}

uint32_t EmitReadConst(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.flattened_srt_variable == 0) {
		ctx.Fail(inst, "requires the flattened SRT descriptor");
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.flattened_srt_variable, ConstantU32(state, 0),
	                          ctx.Arg(inst, 1));
	return EmitNative<spv::OpLoad, IR::Type::U32>(state, pointer);
}

void EmitReadConstBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto mem = ctx.Memory(inst);
	if (mem.planning_only) return;
	if (mem.kind == IR::ResourceKind::IndirectBuffer) {
		ctx.Define(inst, LoadIndirectScalarBuffer(ctx, inst));
		return;
	}
	auto& state        = ctx.state;
	const CoherentBufferAccessScope coherent(state, mem.coherent);
	mem.kind           = IR::ResourceKind::ScalarBuffer;
	const auto offset = inst.Arg(1).Resolve();
	auto       index  = offset.IsImmediate()
	                        ? ConstantU32(state, (offset.U32() >> 2u) + (mem.offset >> 2u))
	                        : Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                                 ctx.Arg(inst, 1), ConstantU32(state, 2));
	if (!offset.IsImmediate() && mem.offset >= 4u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index, ConstantU32(state, mem.offset >> 2u));
	}
	const auto access    = PrepareMemoryResourceAccess(state, mem);
	// Scalar buffer addressing aligns the base and each offset independently.
	auto element = Binary(
	    state, spv::OpIAdd, TypeU32(state), index,
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), access.byte_offset, ConstantU32(state, 2)));
	// The device computes byte offsets in 32 bits, so elements from 2^30 on would wrap back into
	// the range; the host prefix adds at most 63.
	constexpr uint32_t last_element = UINT32_MAX >> 2u;
	if (state.profile.robust_buffer_access &&
	    (!offset.IsImmediate() || (offset.U32() >> 2u) + (mem.offset >> 2u) > last_element - 63u)) {
		element = EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, element,
		                                                  ConstantU32(state, last_element));
	}
	const auto condition = EmitStorageElementInBounds(state, access, element);
	ctx.Define(inst, EmitValueOrZeroIfCondition(state, condition, [&]() {
		           return EmitNative<spv::OpLoad, IR::Type::U32>(
		               state, EmitMemoryElementPointer(state, access, element));
	           }));
}

uint32_t EmitLoadDeviceAddressU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	return EmitValueOrZeroIfCondition(state, ctx.Arg(inst, 3), [&]() {
		const auto address = Binary(
		    state, spv::OpIAdd, TypeU64(state), PackU64(state, ctx.Arg(inst, 0), ctx.Arg(inst, 1)),
		    Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(inst, 2)));
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpLoad, TypeU32(state), value,
		    Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address),
		    spv::MemoryAccessAlignedMask, 4u);
		return value;
	});
}

uint32_t EmitGetBufferResourceIndex(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& buffer = ctx.state.program.info.buffers.at(inst.Flags<uint32_t>());
	if (buffer.indirect_resources.empty()) return ConstantU32(ctx.state, 0u);
	return EmitIndirectResourceIndex(ctx.state, ctx.Arg(inst, 0), buffer.indirect_mapping_offset,
	                                 buffer.indirect_mapping_header,
	                                 buffer.indirect_search_iterations, UINT32_MAX);
}

void EmitLoadMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op  = inst.GetOpcode();
	const auto& mem = ctx.Memory(inst);
	if (op == IR::ValueOpcode::LoadAddressU32 && mem.planning_only) return;
	const auto buffer_components = IR::BufferComponentCount(op);
	const auto shared_components = IR::SharedComponentCount(op);
	const auto address_info      = IR::AddressOpcodeInfoOf(op);
	const CoherentBufferAccessScope coherent(ctx.state, mem.coherent);
	uint32_t   value;
	if (mem.kind == IR::ResourceKind::FlatLocal)
		value = LoadLocalFlat(ctx, inst);
	else if (buffer_components > 1u ||
	         (buffer_components == 1u && mem.kind == IR::ResourceKind::IndirectBuffer) ||
	         (op == IR::ValueOpcode::LoadBufferU32 && mem.formatted))
		value = LoadBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		value = LoadWideShared(ctx, inst, shared_components);
	else if (mem.kind == IR::ResourceKind::ScalarAddress)
		value = LoadBdaDword(ctx, GuestAddress(ctx, inst, mem));
	else if (address_info.access == IR::AddressAccess::Read &&
	         mem.kind != IR::ResourceKind::Scratch)
		value = LoadBda(ctx, GuestAddress(ctx, inst, mem), ctx.Arg(inst, inst.NumArgs() - 1),
		                address_info.data_bits, mem.coherent);
	else if (inst.GetType() == IR::Type::U8)
		value = LoadSubword(ctx, inst, mem, 8);
	else if (inst.GetType() == IR::Type::U16)
		value = LoadSubword(ctx, inst, mem, 16);
	else
		value = LoadWord(ctx, inst, mem);
	ctx.Define(inst, value);
}

void EmitStoreMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op                = inst.GetOpcode();
	const auto& mem               = ctx.Memory(inst);
	const auto  buffer_components = IR::BufferComponentCount(op);
	const auto  shared_components = IR::SharedComponentCount(op);
	const auto  type              = inst.Arg(inst.NumArgs() - 2).GetType();
	if (mem.kind == IR::ResourceKind::FlatLocal)
		StoreLocalFlat(ctx, inst);
	else if (mem.kind == IR::ResourceKind::IndirectBuffer)
		StoreIndirectBuffer(ctx, inst,
		                    type == IR::Type::U8    ? 8u
		                    : type == IR::Type::U16 ? 16u
		                                            : 32u);
	else if (buffer_components > 1u)
		StoreBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		StoreWideShared(ctx, inst, shared_components);
	else if (op == IR::ValueOpcode::StoreBufferU32 && mem.formatted)
		StoreBuffer(ctx, inst, 1u);
	else if (type == IR::Type::U8)
		StoreSubword(ctx, inst, mem, 8);
	else if (type == IR::Type::U16)
		StoreSubword(ctx, inst, mem, 16);
	else
		StoreWord(ctx, inst, mem);
}

uint32_t EmitSharedIncDec(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto replacement =
	    inst.GetOpcode() == IR::ValueOpcode::SharedAtomicInc32 ? AtomicIncrement : AtomicDecrement;
	return EmitAtomicUpdate(ctx, inst, ctx.Memory(inst), replacement);
}

void EmitSharedAtomicMaskedOr32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto keep = Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), ctx.Arg(inst, 1));
	EmitAtomicUpdate(ctx, inst, ctx.Memory(inst),
	                 [keep](EmitterState& state, uint32_t old, uint32_t value) {
		                 return Binary(state, spv::OpBitwiseOr, TypeU32(state),
		                               Binary(state, spv::OpBitwiseAnd, TypeU32(state), old, keep), value);
	                 });
}

uint32_t EmitSwizzleU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	state.builder.AddFunction(spv::OpStore, ctx.scratch_u32_variable, ctx.Arg(inst, 0));
	const auto source = EmitNative<spv::OpLoad, IR::Type::U32>(state, ctx.scratch_u32_variable);
	const auto target = EmitDsSwizzleTargetLane(state, EmitSubgroupLocalInvocationId(state),
	                                            inst.Arg(1).IsImmediate() ? inst.Arg(1).U32() : 0);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

uint32_t EmitPermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state   = ctx.state;
	auto       lane    = EmitSubgroupLocalInvocationId(state);
	if (state.lane_count == 2) {
		lane = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane, ConstantU32(state, 31));
	}
	const auto address = ctx.Arg(inst, 1);
	const auto word    = Binary(state, spv::OpShiftRightLogical, TypeU32(state), lane,
	                            ConstantU32(state, 5));
	const auto ballot_word = [&](uint32_t predicate) {
		const auto ballot = state.builder.AllocateId();
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot,
		                          ConstantU32(state, spv::ScopeSubgroup), predicate);
		state.builder.AddFunction(spv::OpVectorExtractDynamic, TypeU32(state), result, ballot, word);
		return result;
	};
	// RDNA2 permutes independently within each 32-lane half. Intersect the source
	// address bit ballots to find this destination's enabled writers without LDS.
	auto writers = ballot_word(ctx.Arg(inst, 2));
	for (uint32_t bit = 0; bit < 5; ++bit) {
		const auto address_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), address,
		                                ConstantU32(state, 1u << (bit + 2)));
		const auto mask = ballot_word(Binary(state, spv::OpINotEqual, TypeBool(state),
		                                      address_bit, ConstantU32(state, 0)));
		const auto lane_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
		                             ConstantU32(state, 1u << bit));
		const auto selected = Select(
		    state, TypeU32(state),
		    Binary(state, spv::OpINotEqual, TypeBool(state), lane_bit, ConstantU32(state, 0)),
		    mask, Unary(state, spv::OpNot, TypeU32(state), mask));
		writers = Binary(state, spv::OpBitwiseAnd, TypeU32(state), writers, selected);
	}
	const auto active = Binary(state, spv::OpINotEqual, TypeBool(state), writers,
	                           ConstantU32(state, 0));
	const auto base = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
	                         ConstantU32(state, ~31u));
	const auto source = Select(state, TypeU32(state), active,
	                           Binary(state, spv::OpBitwiseOr, TypeU32(state), base,
	                                  EmitFindUMsb32(state, writers)), lane);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 0), source);
	return Select(state, TypeU32(state), active, result, ConstantU32(state, 0));
}

uint32_t EmitBpermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto source = ctx.Arg(inst, 0);
	const auto index  = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                                  ctx.Arg(inst, 1), ConstantU32(state, 2)),
	                           ConstantU32(state, 31));
	const auto base   = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           EmitSubgroupLocalInvocationId(state), ConstantU32(state, ~31u));
	const auto target = Binary(state, spv::OpBitwiseOr, TypeU32(state), base, index);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
