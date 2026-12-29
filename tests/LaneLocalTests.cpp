// The wave64 lane-locality proof (IsWaveLaneLocal). Without arguments: small
// RDNA2 programs with the expected verdict (the patterns a half running alone
// gets wrong). With files of raw shader code: prints "yes" or the refusal for
// each
// (-d first: and the decoded program; -c first: with cooperative halves
// allowed). From the Demon's Souls fork (chenxiao07/KytyPS5,
// tests/LaneLocalTests.cpp).
#include "common/assert.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/frontend/translate/Translate.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The emulator's fatal handlers, which this test does not link.
namespace Common {

void DbgExitIfHandler(const char *expr, const char *, int) {
  throw std::runtime_error(std::string(expr));
}

void DbgNotImplementedHandler(const char *expr, const char *, int) {
  throw std::runtime_error(std::string(expr));
}

void DbgExitHandler(const char *, int, std::string_view text) {
  throw std::runtime_error(std::string(text));
}

} // namespace Common

namespace {

using namespace Libs::Graphics::ShaderRecompiler;

// "yes" or the reason (`cooperative`: a 64-thread group's halves may cooperate:
// "yes (cooperative: ...)").
std::string Classify(std::span<const uint32_t> code, bool cooperative = false,
                     uint32_t threads = 64u) {
  Decoder::Program decoded;
  Decoder::DecodeProgram(code, decoded);
  std::string reason;
  if (!cooperative)
    return Frontend::IsWaveLaneLocal(decoded, threads, &reason) ? "yes"
                                                                : reason;
  Frontend::LaneLocalProof proof;
  if (!Frontend::ProveWaveLaneLocal(decoded, threads, cooperative, proof,
                                    &reason))
    return reason;
  if (!proof.Cooperative())
    return "yes";
  // (The program's VGPRs: what running two lanes per invocation doubles.)
  uint32_t vgprs = 0;
  for (const auto &inst : decoded.instructions)
    for (const auto *operand : {&inst.dst, &inst.dst2, &inst.src0, &inst.src1,
                                &inst.src2, &inst.src3})
      if (operand->kind == Decoder::OperandKind::Vgpr)
        vgprs = std::max(vgprs, operand->reg + 1u);
  std::string text = "yes (cooperative: vgprs " + std::to_string(vgprs) + ", " +
                     std::to_string(decoded.instructions.size()) +
                     " instructions,";
  for (const auto pc : proof.exchange_reads)
    text += " read@" + std::to_string(pc);
  for (const auto pc : proof.wave_branches)
    text += " branch@" + std::to_string(pc);
  return text + ")";
}

struct Case {
  const char *name;
  const char *refusal; // (empty: lane-local)
  std::vector<uint32_t> code;
  uint32_t threads = 64; // (of the group)
};

// EXEC narrowed first by v_cmpx_ne_u32 exec, 0, v0 unless said otherwise; L:
// the branch target.
const Case Cases[] = {
    // s_cbranch_execz L; s_add_u32 s5, s5, 1; L: s_mov_b64 exec, -1; v_mov_b32
    // v1, s5
    {"escape_s5",
     "scalar state escapes",
     {0x7daa0080, 0xbf880001, 0x80058105, 0xbefe04c1, 0x7e020205, 0xbf810000}},
    // the same, reading s6 after the merge
    {"noescape",
     "",
     {0x7daa0080, 0xbf880001, 0x80058105, 0xbefe04c1, 0x7e020206, 0xbf810000}},
    // v_cmp_ne_u32 vcc, 0, v0; s_cbranch_vccz L; v_mov_b32 v1, 1; L:
    {"vcc_lane",
     "a branch on VCC",
     {0x7d8a0080, 0xbf860001, 0x7e020281, 0xbf810000}},
    // v_mov_b32 v2, s4; v_cmp_ne_u32 vcc, 0, v2; s_cbranch_vccz L; v_mov_b32
    // v1, 1; L:
    {"vcc_uniform",
     "",
     {0x7e040204, 0x7d8a0480, 0xbf860001, 0x7e020281, 0xbf810000}},
    // s_mov_b64 s[8:9], exec; ...; s_cbranch_execz L; s_mov_b64 exec, s[8:9];
    // v_mov_b32 v1, 1; L: s_mov_b64 exec, s[8:9]
    {"exec_widen",
     "EXEC gaining",
     {0xbe88047e, 0x7daa0080, 0xbf880002, 0xbefe0408, 0x7e020281, 0xbefe0408,
      0xbf810000}},
    // v_mov_b32 v2, s4; ...; v_readfirstlane_b32 s5, v2; s_mov_b64 exec, -1;
    // v_mov_b32 v1, s5
    {"rfl_empty",
     "V_READFIRSTLANE where",
     {0x7e040204, 0x7daa0080, 0x7e0a0502, 0xbefe04c1, 0x7e020205, 0xbf810000}},
    // the same behind s_cbranch_execz L (s5 read before the merge only)
    {"rfl_skip",
     "",
     {0x7e040204, 0x7daa0080, 0xbf880002, 0x7e0a0502, 0x7e020205, 0xbefe04c1,
      0xbf810000}},
    // v_cmp_ne_u32 vcc, 0, v0; s_and_b64 s[6:7], exec, vcc; s_cselect_b64
    // s[8:9], exec, 0
    {"scc_mask",
     "SCC made from",
     {0x7d8a0080, 0x87866a7e, 0x8588807e, 0xbf810000}},
    // the same with s_mov_b32 s5, s4 (SCC kept) before the select
    {"scc_kept",
     "SCC made from",
     {0x7d8a0080, 0x87866a7e, 0xbe850304, 0x8588807e, 0xbf810000}},
    // s_mov_b64 s[10:11], 0; L: v_cmp_ne_u32 vcc, 0, v0; s_or_b64 s[10:11],
    // s[10:11], vcc;
    // s_andn2_b64 exec, exec, vcc; s_cbranch_execnz L; s_or_b64 exec, exec,
    // s[10:11]; v_mov_b32 v1, 1
    {"loop_acc",
     "",
     {0xbe8a0480, 0x7d8a0080, 0x888a6a0a, 0x8afe6a7e, 0xbf89fffc, 0x88fe0a7e,
      0x7e020281, 0xbf810000}},
    // s_mov_b64 s[4:5], 0; L: s_add_u32 s5, s5, 1; v_cmp_ne_u32 vcc, 0, v0;
    // s_andn2_b64 exec, exec, vcc;
    // s_cbranch_execnz L; s_mov_b64 exec, -1; v_mov_b32 v1, s5
    {"loop_count",
     "scalar state escapes",
     {0xbe840480, 0x80058105, 0x7d8a0080, 0x8afe6a7e, 0xbf89fffc, 0xbefe04c1,
      0x7e020205, 0xbf810000}},
    // s_cbranch_execz L; s_barrier; L: s_mov_b64 exec, -1
    {"barrier",
     "a barrier",
     {0x7daa0080, 0xbf880001, 0xbf8a0000, 0xbefe04c1, 0xbf810000}},
    // v_cmp_ne_u32 vcc, 0, v1; s_and_saveexec_b64 s[8:9], vcc; s_cbranch_execz
    // L; v_cmp_ne_u32 vcc, 0, v0;
    // L: s_mov_b64 exec, s[8:9]; s_and_b64 exec, exec, vcc; v_mov_b32 v1, 1
    {"vcc_after",
     "scalar state escapes",
     {0x7d8a0280, 0xbe88246a, 0xbf880001, 0x7d8a0080, 0xbefe0408, 0x87fe6a7e,
      0x7e020281, 0xbf810000}},
    // (Without v_cmpx.) s_mov_b32 exec_hi, 0
    {"exec_half", "EXEC set from the wave's layout", {0xbeff0380, 0xbf810000}},
    // s_mov_b64 s[4:5], 0xffff; s_and_b64 exec, exec, s[4:5]
    {"literal_mask",
     "EXEC set from the wave's layout",
     {0xbe8404ff, 0x0000ffff, 0x87fe047e, 0xbf810000}},
    // v_cmp_ne_u32 vcc, 0, v0; s_mov_b32 s4, vcc_lo; s_mov_b32 s5, vcc_hi;
    // s_and_b64 exec, exec, s[4:5]
    {"mask_half",
     "EXEC set from the wave's layout",
     {0x7d8a0080, 0xbe84036a, 0xbe85036b, 0x87fe047e, 0xbf810000}},
    // s_mov_b64 s[4:5], 0xffff; s_and_saveexec_b64 s[8:9], s[4:5]
    {"saveexec_loaded",
     "EXEC set from the wave's layout",
     {0xbe8404ff, 0x0000ffff, 0xbe882404, 0xbf810000}},
    // v_cmp_ne_u32 vcc, 0, v0; s_and_b64 vcc, s[0:1], vcc (a pointer's bits:
    // unused)
    {"layout_dead", "", {0x7d8a0080, 0x87ea6a00, 0xbf810000}},
    // the same; v_cndmask_b32 v1, 0, v2 (selected by it)
    {"layout_select",
     "a lane select from the wave's layout",
     {0x7d8a0080, 0x87ea6a00, 0x02020480, 0xbf810000}},
    // (Without v_cmpx.) v_cmp_ne_u32 vcc, 0, v0; s_mov_b64 s[10:11], vcc;
    // buffer_load_dword v1, v2, s[8:11], 0 idxen
    // (a mask as the V#'s third word)
    {"vsharp_mask",
     "a lane mask used as an address",
     {0x7d8a0080, 0xbe8a046a, 0xe0302000, 0x80020102, 0xbf810000}},
    // s_mov_b64 s[0:1], exec; image_load v1, v[2:3], s[4:11], s[0:3] dmask:0x1
    // dim:2d (no sampler read)
    {"sampler_unused", "", {0xbe80047e, 0xf0000108, 0x00010102, 0xbf810000}},
    // v_mov_b32 v1, v0; v_mov_b32 v2, s5; v_add_f16 v1, s4, v2 (v1's high half
    // stays); v_readfirstlane_b32 s6, v1
    {"half16",
     "V_READFIRSTLANE of a lane value",
     {0x7e020300, 0x7e040205, 0x64020404, 0x7e0c0501, 0xbf810000}},
    // the same with v_add_f32
    {"half32",
     "",
     {0x7e020300, 0x7e040205, 0x06020404, 0x7e0c0501, 0xbf810000}},
    // A loop left early by all lanes at once or by lanes on a compare (as the
    // console's compiler writes it):
    // s[44:45] = s[46:47] = exec; L: s_cbranch_execz E; s_cmp_lt_u32 s52, s51;
    // s_cselect_b64 vcc, exec, 0;
    // s_orn2_b64 s[16:17], vcc, exec; vcc = s[16:17]; s[46:47] &= s[16:17];
    // exec &= s[16:17]; s_cbranch_vccz E;
    // v27 = 5; exec = s[46:47]; v_cmpx_ge_u32 4, v27; s_cbranch_execz E; v27 =
    // 0; s52 += 1; s_branch L;
    // E: exec = s[46:47]; v_cmpx_eq_u32 5, v27; v64 = 1; exec = s[44:45]
    {"loop_break",
     "",
     {0xbeac047e, 0xbeae047e, 0xbf88000e, 0xbf0a3334, 0x85ea807e, 0x8b907e6a,
      0xbeea0410, 0x87ae102e, 0x87fe107e, 0xbf860007, 0x7e360285, 0xbefe042e,
      0x7dac3684, 0xbf880003, 0x7e360280, 0x81348134, 0xbf82fff1, 0xbefe042e,
      0x7da43685, 0x7e800281, 0xbefe042c, 0xbf810000}},
    // the same, the body also running exec = s[46:47]; v_cmpx_eq_u32 5, v27
    // (lanes that left come back)
    {"loop_rejoin",
     "EXEC gaining",
     {0xbeac047e, 0xbeae047e, 0xbf880010, 0xbf0a3334, 0x85ea807e, 0x8b907e6a,
      0xbeea0410, 0x87ae102e, 0x87fe107e, 0xbf860009, 0x7e360285, 0xbefe042e,
      0x7da43685, 0xbefe042e, 0x7dac3684, 0xbf880003, 0x7e360280, 0x81348134,
      0xbf82ffef, 0xbefe042e, 0x7da43685, 0x7e800281, 0xbefe042c, 0xbf810000}},
    // the same, the mask copied to VCC before it is changed (s[16:17] = exec
    // after it): VCC holds no more EXEC's lanes
    {"loop_stale",
     "a branch on VCC",
     {0xbeac047e, 0xbeae047e, 0xbf88000e, 0xbf0a3334, 0x85ea807e, 0x8b907e6a,
      0xbeea0410, 0xbe90042c, 0x87fe107e, 0xbf860007, 0x7e360285, 0xbefe042e,
      0x7dac3684, 0xbf880003, 0x7e360280, 0x81348134, 0xbf82fff1, 0xbefe042e,
      0x7da43685, 0x7e800281, 0xbefe042c, 0xbf810000}},
    // loop_break with the mask of the repeated compare set again (s[46:47] =
    // s[44:45]): lanes come back
    {"loop_refill",
     "EXEC gaining",
     {0xbeac047e, 0xbeae047e, 0xbf88000e, 0xbf0a3334, 0x85ea807e, 0x8b907e6a,
      0xbeea0410, 0xbeae042c, 0x87fe107e, 0xbf860007, 0x7e360285, 0xbefe042e,
      0x7dac3684, 0xbf880003, 0x7e360280, 0x81348134, 0xbf82fff1, 0xbefe042c,
      0x7da43685, 0x7e800281, 0xbefe042c, 0xbf810000}},
    // s[10:11] = exec; v_cmp_ne_u32 vcc, 0, v1; s[8:9] = exec & vcc; exec =
    // s[8:9]; v_cmpx_ne_u32 0, v0; s_cbranch_execz L; s_nop; exec = s[8:9];
    // v_cmpx_ne_u32 0, v0 (the same compare of the same lanes: none again);
    // L: exec = s[10:11]; v_mov_b32 v2, 1
    {"repeat",
     "",
     {0xbe8a047e, 0x7d8a0280, 0x87886a7e, 0xbefe0408, 0x7daa0080, 0xbf880003,
      0xbf800000, 0xbefe0408, 0x7daa0080, 0xbefe040a, 0x7e040281, 0xbf810000}},
    // the same with s[8:9] = s[10:11] for the s_nop: more lanes than the
    // branch's compare had
    {"repeat_wider",
     "EXEC gaining",
     {0xbe8a047e, 0x7d8a0280, 0x87886a7e, 0xbefe0408, 0x7daa0080, 0xbf880003,
      0xbe88040a, 0xbefe0408, 0x7daa0080, 0xbefe040a, 0x7e040281, 0xbf810000}},
    // loop_break with exec = exec & ~s[16:17]: VCC holds none of EXEC's lanes
    {"loop_complement",
     "a branch on VCC",
     {0xbeac047e, 0xbeae047e, 0xbf88000e, 0xbf0a3334, 0x85ea807e, 0x8b907e6a,
      0xbeea0410, 0x87ae102e, 0x8afe107e, 0xbf860007, 0x7e360285, 0xbefe042e,
      0x7dac3684, 0xbf880003, 0x7e360280, 0x81348134, 0xbf82fff1, 0xbefe042e,
      0x7da43685, 0x7e800281, 0xbefe042c, 0xbf810000}},
    // s_cbranch_execz L; s_and_b64 vcc, s[0:1], vcc; L: s_mov_b64 exec, -1;
    // s_and_b64 vcc, s[0:1], vcc (a delay)
    {"delay",
     "",
     {0x7daa0080, 0xbf880001, 0x87ea6a00, 0xbefe04c1, 0x87ea6a00, 0xbf810000}},
    // m0 = 0; ds_write_addtid_b32 v0; ds_read_addtid_b32 v0 (a lane's spill
    // slot)
    {"spill",
     "",
     {0xb07c0000, 0xdac00000, 0x00000000, 0xdac40000, 0x00000000, 0xbf810000}},
    // the same with M0 unknown, from byte 4, and in a group of two waves
    {"spill_m0",
     "LDS",
     {0xdac00000, 0x00000000, 0xdac40000, 0x00000000, 0xbf810000}},
    {"spill_offset",
     "LDS",
     {0xb07c0000, 0xdac00004, 0x00000000, 0xdac40004, 0x00000000, 0xbf810000}},
    {"spill_waves",
     "LDS",
     {0xb07c0000, 0xdac00000, 0x00000000, 0xdac40000, 0x00000000, 0xbf810000},
     128},
    // v_mbcnt_lo_u32_b32 v0, -1, 0; v_mbcnt_hi_u32_b32 v18, -1, v0 (the lane's
    // number)
    {"lane_number",
     "",
     {0xd7650000, 0x000100c1, 0xd7660012, 0x000200c1, 0xbf810000}},
    // v_mbcnt_lo_u32_b32 v0, exec_lo, 0
    {"lane_count", "V_MBCNT", {0xd7650000, 0x0001007e, 0xbf810000}},
    // buffer_store_dword v1, v2, s[8:11] idxen; s_waitcnt_vscnt null, 0;
    // buffer_load_dword v1, v2, s[8:11] idxen
    {"memory",
     "memory read after",
     {0xe0702000, 0x80020102, 0xbbfd0000, 0xe0302000, 0x80020102, 0xbf810000}},
    // the same without the wait, and in a group of two waves (which would have
    // an S_BARRIER)
    {"memory_nowait",
     "",
     {0xe0702000, 0x80020102, 0xe0302000, 0x80020102, 0xbf810000}},
    {"memory_waves",
     "",
     {0xe0702000, 0x80020102, 0xbbfd0000, 0xe0302000, 0x80020102, 0xbf810000},
     128},
};

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    int failed = 0;
    for (const auto &test : Cases) {
      const auto verdict = Classify(test.code, false, test.threads);
      const bool pass = *test.refusal == '\0'
                            ? verdict == "yes"
                            : verdict.find(test.refusal) != std::string::npos;
      if (!pass) {
        std::printf("FAIL %s: %s\n", test.name, verdict.c_str());
        ++failed;
      }
    }
    std::printf("%d of %d lane-local cases passed\n",
                static_cast<int>(std::size(Cases)) - failed,
                static_cast<int>(std::size(Cases)));
    return failed == 0 ? 0 : 1;
  }
  // (-d first: the decoded programs too; -c first: cooperative halves allowed.)
  const bool cooperative = std::string_view(argv[1]) == "-c";
  const bool dump = std::string_view(argv[1]) == "-d";
  const int first = dump || cooperative ? 2 : 1;
  int yes = 0;
  for (int a = first; a < argc; ++a) {
    std::ifstream file(argv[a], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
    std::vector<uint32_t> code(bytes.size() / 4);
    std::memcpy(code.data(), bytes.data(), code.size() * 4);
    try {
      const auto verdict = Classify(code, cooperative);
      yes += verdict.starts_with("yes") ? 1 : 0;
      std::printf("%s: %s\n", argv[a], verdict.c_str());
      if (dump) {
        Decoder::Program decoded;
        Decoder::DecodeProgram(code, decoded);
        std::printf("%s", Decoder::ProgramToString(decoded).c_str());
      }
    } catch (const std::exception &error) {
      std::printf("%s: error %s\n", argv[a], error.what());
    }
  }
  std::printf("%d of %d lane-local\n", yes, argc - first);
  return 0;
}
