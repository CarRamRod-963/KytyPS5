#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVDRIVERSIMPLIFY_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVDRIVERSIMPLIFY_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

struct DriverSimplifyStats {
	uint32_t speculated_branches = 0;
	uint32_t clamped_loads       = 0;
	uint32_t forwarded_operands  = 0;
	uint32_t removed             = 0;
	// Values replaced by an equal value: a local identity (KYTY_NO_SPV_PEEPHOLE) or a dominating
	// duplicate (KYTY_NO_SPV_CSE).
	uint32_t folded       = 0;
	uint32_t deduplicated = 0;
	// Blocks whose instructions were moved next to their users (KYTY_NO_SPV_SINK).
	uint32_t sunk_blocks = 0;
};

// Steps of SimplifyForDriver a GPU test can leave out (--shader-simplification; the KYTY_NO_SPV_*
// environment switches leave out the same steps). Bits of the steps left out; 0 = every step.
enum DriverSimplifySkip : uint32_t {
	SkipNone = 0,
	// Loads and access chains of guarded (bounds-checked) branches stay guarded; lane-local
	// arithmetic is still speculated.
	SkipMemorySpeculation = 1u << 0u,
	SkipPeephole          = 1u << 1u,
	SkipCse               = 1u << 2u,
	SkipSink              = 1u << 3u,
};
// The steps SimplifyForDriver leaves out in this process: the set ones and the environment's.
uint32_t DriverSimplifySkipped();
void     SetDriverSimplifySkipped(uint32_t skipped);
// The part of a simplified-store key that tells the outputs of different step sets apart; 0 when
// every step runs (the key of every store written before the steps could be left out).
constexpr uint64_t DriverSimplifyVariant(uint32_t skipped) {
	return ((skipped & SkipPeephole) != 0 ? 1u : 0u) | ((skipped & SkipCse) != 0 ? 2u : 0u) |
	       ((skipped & SkipSink) != 0 ? 4u : 0u) |
	       ((skipped & SkipMemorySpeculation) != 0 ? 8u : 0u);
}

bool SimplifyForDriver(std::vector<uint32_t>& words, DriverSimplifyStats* stats = nullptr);

class SimplifiedStore;
// The store SimplifyForDriverStored uses (null: none); the caller keeps it alive while it is set.
void SetSimplifiedStore(SimplifiedStore* store);
// SimplifyForDriver through the store: a module simplified before (in this or an earlier session)
// takes the stored words, a new one is simplified and stored.
bool SimplifyForDriverStored(std::vector<uint32_t>& words);

uint32_t DriverSimplifyMinWords();
void     SetDriverSimplifyMinWords(uint32_t words);

// Whether an emitted module of `words` words goes through SimplifyForDriver: modules of at least
// `min_words` words, unless the profile turns the pass off (--no-shader-simplification).
constexpr bool SimplifiesForDriver(bool enabled, size_t words, uint32_t min_words) {
	return enabled && words >= min_words;
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVDRIVERSIMPLIFY_H_ */
