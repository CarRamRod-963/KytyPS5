#include "graphics/host_gpu/deviceDiagnostics.h"
#include "graphics/host_gpu/subgroupPlan.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace {

using Libs::Graphics::DecideMaximalReconvergence;
using Libs::Graphics::DriverIdAmdOpenSource;
using Libs::Graphics::DriverIdAmdProprietary;
using Libs::Graphics::MaximalReconvergenceRequest;
using Libs::Graphics::PlanSubgroups;
using Libs::Graphics::RequiredComputeSubgroupSize;
using Libs::Graphics::SubgroupDevice;
using Libs::Graphics::SubgroupPlan;

void Check(bool value, const char *text) {
  if (!value) {
    std::fprintf(stderr, "SubgroupPlanTests: failed: %s\n", text);
    std::abort();
  }
}

// The size a compute pipeline of a wave_size shader requires on a device
// planned with emulate_wave64; the shader is translated for the plan's host
// subgroup.
uint32_t Required(const SubgroupDevice &device, bool emulate_wave64,
                  uint32_t wave_size) {
  const auto plan = PlanSubgroups(device, emulate_wave64);
  return RequiredComputeSubgroupSize(plan, device, wave_size,
                                     plan.compute_host_subgroup_size);
}

// AMD RDNA: wave64 by default, 32 or 64 lanes on request.
void TestNativeWave64Device() {
  const SubgroupDevice amd{.default_size = 64,
                           .min_size = 32,
                           .max_size = 64,
                           .compute_size_control = true};

  const auto native = PlanSubgroups(amd, false);
  Check(native.compute_size_control,
        "a 32-64 device does not control compute subgroups");
  Check(native.compute_host_subgroup_size == 64,
        "wave64 does not run natively by default");
  Check(!native.emulation_unavailable,
        "native wave64 reports a failed emulation");
  Check(Required(amd, false, 64) == 64,
        "a native wave64 shader does not require 64 lanes");
  Check(Required(amd, false, 32) == 32,
        "a wave32 shader does not require 32 lanes");

  const auto emulated = PlanSubgroups(amd, true);
  Check(emulated.compute_size_control,
        "emulation turns the subgroup size control off");
  Check(emulated.compute_host_subgroup_size == 32,
        "emulated wave64 is not translated for 32-lane subgroups");
  Check(!emulated.emulation_unavailable,
        "an available emulation is reported unavailable");
  // Two guest lanes per invocation need 32-lane subgroups: a 64-lane subgroup
  // would hold two guest waves.
  Check(Required(amd, true, 64) == 32,
        "an emulated wave64 shader does not require 32 lanes");
  Check(Required(amd, true, 32) == 32,
        "a wave32 shader does not require 32 lanes when emulating");
}

// NVIDIA: 32 lanes only. Nothing changes with the option: no pipeline requires
// a size.
void TestWave32Device() {
  const SubgroupDevice nvidia{.default_size = 32,
                              .min_size = 32,
                              .max_size = 32,
                              .compute_size_control = true};
  for (const bool emulate : {false, true}) {
    const auto plan = PlanSubgroups(nvidia, emulate);
    Check(!plan.compute_size_control,
          "a 32-lane device controls compute subgroups");
    Check(plan.compute_host_subgroup_size == 32,
          "a 32-lane device runs wave64 natively");
    Check(!plan.emulation_unavailable,
          "a 32-lane device reports a failed emulation");
    Check(Required(nvidia, emulate, 64) == 0,
          "a 32-lane device requires a subgroup size");
    Check(Required(nvidia, emulate, 32) == 0,
          "a 32-lane device requires a subgroup size");
  }
}

// A 64-lane device without size control cannot run 32-lane compute subgroups.
void TestUncontrolledWave64Device() {
  const SubgroupDevice device{.default_size = 64,
                              .min_size = 64,
                              .max_size = 64,
                              .compute_size_control = false};
  const auto plan = PlanSubgroups(device, true);
  Check(plan.compute_host_subgroup_size == 64,
        "emulation ignores a fixed 64-lane device");
  Check(plan.emulation_unavailable, "an impossible emulation is not reported");
  Check(Required(device, true, 64) == 0,
        "an uncontrolled device requires a subgroup size");

  // Size control limited to 64 lanes: wave64 stays native.
  const SubgroupDevice fixed64{.default_size = 64,
                               .min_size = 64,
                               .max_size = 64,
                               .compute_size_control = true};
  const auto fixed = PlanSubgroups(fixed64, true);
  Check(fixed.compute_host_subgroup_size == 64 && fixed.emulation_unavailable,
        "a 64-only device takes the emulation");
  Check(Required(fixed64, true, 64) == 64,
        "a 64-only device does not require 64 lanes");
}

// Compute size control without 64 lanes (8-32 lane devices) stays off, as
// before the option.
void TestNarrowDevice() {
  const SubgroupDevice intel{.default_size = 32,
                             .min_size = 8,
                             .max_size = 32,
                             .compute_size_control = true};
  const auto plan = PlanSubgroups(intel, true);
  Check(!plan.compute_size_control,
        "an 8-32 lane device controls compute subgroups");
  Check(plan.compute_host_subgroup_size == 32,
        "an 8-32 lane device runs wave64 natively");
  Check(!plan.emulation_unavailable,
        "an 8-32 lane device reports a failed emulation");
  Check(Required(intel, true, 64) == 0,
        "an 8-32 lane device requires a subgroup size");
}

// VkDriverId values of drivers that keep the request in Auto.
constexpr uint32_t DriverIdMesaRadv = 3;
constexpr uint32_t DriverIdNvidiaProprietary = 4;
constexpr uint32_t DriverIdIntelWindows = 5;

bool Use(bool uniform_control_flow, bool maximal_reconvergence,
         uint32_t driver_id, MaximalReconvergenceRequest request) {
  return DecideMaximalReconvergence(uniform_control_flow, maximal_reconvergence,
                                    driver_id, request)
      .enabled;
}

// Maximal reconvergence needs both device features; Auto leaves it to AMD's
// LLPC drivers, On and Off override Auto.
void TestMaximalReconvergence() {
  constexpr auto Auto = MaximalReconvergenceRequest::Auto;
  constexpr auto On = MaximalReconvergenceRequest::On;
  constexpr auto Off = MaximalReconvergenceRequest::Off;
  for (uint32_t driver : {0u, DriverIdMesaRadv, DriverIdNvidiaProprietary,
                          DriverIdIntelWindows}) {
    Check(Use(true, true, driver, Auto),
          "auto does not request maximal reconvergence on a non-LLPC driver");
    Check(Use(true, true, driver, On),
          "on does not request maximal reconvergence");
    Check(!Use(true, true, driver, Off),
          "off still requests maximal reconvergence");
  }
  for (uint32_t driver : {DriverIdAmdProprietary, DriverIdAmdOpenSource}) {
    Check(!Use(true, true, driver, Auto),
          "auto requests maximal reconvergence on an AMD LLPC driver");
    Check(Use(true, true, driver, On),
          "on does not request maximal reconvergence on an AMD LLPC driver");
    Check(!Use(true, true, driver, Off),
          "off still requests maximal reconvergence on an AMD LLPC driver");
  }
  for (auto request : {Auto, On, Off}) {
    Check(!Use(false, true, DriverIdNvidiaProprietary, request),
          "maximal reconvergence without uniform control flow is requested");
    Check(!Use(true, false, DriverIdNvidiaProprietary, request),
          "maximal reconvergence without device support is requested");
  }
  const auto llpc =
      DecideMaximalReconvergence(true, true, DriverIdAmdProprietary, Auto);
  Check(llpc.reason != nullptr && llpc.reason[0] != '\0',
        "the auto decision on an LLPC driver has no reason");
}

namespace Diagnostics = Libs::Graphics::DeviceDiagnostics;

bool Contains(const std::string &text, const char *part) {
  return text.find(part) != std::string::npos;
}

// The startup line names the stages a pipeline can require a lane width for.
void TestRequiredSizeStages() {
  Check(Diagnostics::StageList(0) == "none", "empty stage list");
  Check(Diagnostics::StageList(0xf0) == "PS CS TS MS", "AMD stage list");
  // RX 9070 XT: requiredSubgroupSizeStages 0xf0.
  const auto amd =
      Diagnostics::RequiredSizeStages(0xf0, true, Diagnostics::StageCompute);
  Check(amd == "PS CS TS MS, not VS HS DS GS; required for CS", "AMD line");
  // Without subgroupSizeControl no stage can require a width.
  const auto none = Diagnostics::RequiredSizeStages(0xff, false, 0);
  Check(none == "none, not VS HS DS GS PS CS TS MS; required for none",
        "no size control line");
  Check(Diagnostics::RequiredSizeStages(0xff, true, 0) ==
            "VS HS DS GS PS CS TS MS; required for none",
        "every stage line");
}

// A stage whose translation assumed a width is judged by it.
void TestLaneJudgement() {
  Diagnostics::StageLanes mesh{.stage = Diagnostics::StageMesh,
                               .shader_hash = 0x1234,
                               .guest_wave = 64,
                               .translated_for = 64,
                               .host_lanes = 32};
  Check(Diagnostics::Judge(mesh) == Diagnostics::LaneMatch::Differs,
        "64-lane mesh run at 32 differs");
  mesh.host_lanes = 64;
  Check(Diagnostics::Judge(mesh) == Diagnostics::LaneMatch::Matches,
        "64-lane mesh run at 64 matches");
  Diagnostics::StageLanes pixel{.stage = Diagnostics::StageFragment,
                                .shader_hash = 0x99,
                                .guest_wave = 64,
                                .host_lanes = 32};
  Check(Diagnostics::Judge(pixel) == Diagnostics::LaneMatch::NotAssumed,
        "pixel stage assumes no width");
  mesh.host_lanes = 32;
  const auto line = Diagnostics::FormatLanes(mesh, "optimized");
  Check(line == "Pipeline lanes: MS 0000000000001234 wave64 translated for 64 "
                "lanes, driver runs 32 (no size required, optimized) DIFFERS",
        "mesh lane line");
  Diagnostics::StageLanes compute{.stage = Diagnostics::StageCompute,
                                  .shader_hash = 0xabcdef,
                                  .guest_wave = 64,
                                  .translated_for = 32,
                                  .host_lanes = 32,
                                  .required = 32};
  Check(Diagnostics::FormatLanes(compute, "unoptimized") ==
            "Pipeline lanes: CS 0000000000abcdef wave64 translated for 32 "
            "lanes, driver runs 32 (32 required, unoptimized)",
        "compute lane line");
  Check(Contains(Diagnostics::FormatLanes(pixel, "optimized"),
                 "translated for any lane width, driver runs 32"),
        "pixel lane line");
}

// Each distinct case gets one line up to the limit; every case is counted.
void TestLaneReport() {
  Diagnostics::LaneReport report;
  Diagnostics::StageLanes mesh{.stage = Diagnostics::StageMesh,
                               .shader_hash = 1,
                               .guest_wave = 64,
                               .translated_for = 64,
                               .host_lanes = 32};
  Check(report.Record(mesh, "optimized").has_value(), "first case logged");
  Check(!report.Record(mesh, "optimized-cached").has_value(),
        "repeated case not logged");
  Check(report.Distinct() == 1, "one distinct case");
  // The same shader at another width is another case.
  mesh.host_lanes = 64;
  Check(report.Record(mesh, "optimized").has_value(), "other width logged");
  const Diagnostics::StageLanes pixel{.stage = Diagnostics::StageFragment,
                                      .shader_hash = 2,
                                      .guest_wave = 32,
                                      .host_lanes = 32};
  Check(report.Record(pixel, "optimized").has_value(), "pixel case logged");
  auto counts = report.Snapshot();
  Check(counts.distinct == 3 && counts.differs == 1, "counts");
  // MS is StageNames index 7, PS index 4.
  Check(counts.wave64[7][0] == 1 && counts.wave64[7][1] == 1, "mesh counts");
  Check(counts.wave32[4][0] == 1, "pixel counts");
  const auto text = Diagnostics::FormatLaneCounts(counts);
  Check(text == ", pipeline lanes: wave64 MS 1 at 32 lanes, 1 at 64; wave32 "
                "PS 1 at 32 lanes, 0 at 64; 1 differ from their translation",
        "count text");
  Check(Diagnostics::FormatLaneCounts({}).empty(), "no counts, no text");

  Diagnostics::LaneReport capped;
  uint32_t lines = 0;
  bool closing = false;
  for (uint64_t hash = 0; hash < Diagnostics::LaneReport::LineLimit + 10;
       hash++) {
    const Diagnostics::StageLanes stage{.stage = Diagnostics::StageCompute,
                                        .shader_hash = hash,
                                        .guest_wave = 64,
                                        .translated_for = 64,
                                        .host_lanes = 64};
    if (auto line = capped.Record(stage, "optimized")) {
      if (Contains(*line, "more cases")) {
        closing = true;
      } else {
        lines++;
      }
    }
  }
  Check(lines == Diagnostics::LaneReport::LineLimit, "line limit");
  Check(closing, "closing line");
  Check(capped.Distinct() == Diagnostics::LaneReport::LineLimit + 10,
        "cases past the limit counted");
}

// Refused format uses: one line per case up to the limit, every image or view
// counted.
void TestFormatRefusals() {
  using Diagnostics::FormatUse;
  Check(Diagnostics::FormatRefusal("Bc5UnormBlock", FormatUse::Storage,
                                   "block-compressed 2D",
                                   "created without storage use") ==
            "Format refused: Bc5UnormBlock for storage images "
            "(block-compressed 2D); fallback: created without storage use",
        "refusal line");
  Check(Diagnostics::FormatRefusal("R8Srgb", FormatUse::ColorAttachment, "",
                                   "none") ==
            "Format refused: R8Srgb for color attachments; fallback: none",
        "refusal line without detail");
  Diagnostics::FormatRefusals report;
  Check(Diagnostics::FormatRefusalCounts(report.Totals()).empty(),
        "no refusals, no text");
  Check(report.Record(146, "Bc5UnormBlock", FormatUse::Storage, 2, "2D", "x")
            .has_value(),
        "first image logged");
  Check(!report.Record(146, "Bc5UnormBlock", FormatUse::Storage, 2, "2D", "x")
             .has_value(),
        "second image not logged");
  // Another detail (3D) or another use is another case.
  Check(report.Record(146, "Bc5UnormBlock", FormatUse::Storage, 3, "3D", "x")
            .has_value(),
        "3D case logged");
  Check(report
            .Record(109, "R32G32B32A32Uint", FormatUse::StorageView, 146,
                    "Bc5UnormBlock", "x")
            .has_value(),
        "view case logged");
  const auto totals = report.Totals();
  Check(totals.images == 3 && totals.views == 1 && totals.distinct == 3,
        "refusal totals");
  Check(Diagnostics::FormatRefusalCounts(totals) ==
            ", formats refused for a wanted use: 3 images, 1 views (3 cases)",
        "refusal count text");
  Diagnostics::FormatRefusals capped;
  uint32_t lines = 0;
  for (uint32_t format = 0; format < Diagnostics::FormatRefusals::LineLimit + 5;
       format++) {
    if (auto line =
            capped.Record(format, "F", FormatUse::Sampled, 0, "", "x")) {
      lines += Contains(*line, "more cases") ? 0u : 1u;
    }
  }
  Check(lines == Diagnostics::FormatRefusals::LineLimit, "refusal line limit");
  Check(capped.Totals().distinct == Diagnostics::FormatRefusals::LineLimit + 5,
        "refusals past the limit counted");
}

// Depth feedback draws: one line per shader and aspects, every draw counted.
void TestDepthFeedback() {
  Diagnostics::DepthFeedback report;
  Check(Diagnostics::FormatDepthFeedbackCounts(0, 0).empty(),
        "no feedback draws, no text");
  const auto line = report.Record(0xfeed, true, false);
  Check(line.has_value() &&
            *line == "Depth feedback without host support: shader "
                     "000000000000feed samples the depth its draw renders to; "
                     "bound in the general layout",
        "feedback line");
  Check(!report.Record(0xfeed, true, false).has_value(), "same draw again");
  Check(report.Record(0xfeed, true, true).has_value(), "other aspects logged");
  Check(report.Record(0xbeef, true, false).has_value(), "other shader logged");
  // A case seen before, but not the last one, is not logged again.
  Check(!report.Record(0xfeed, true, false).has_value(), "earlier case again");
  Check(report.Draws() == 5 && report.Distinct() == 3, "feedback counts");
  Check(Diagnostics::FormatDepthFeedbackCounts(report.Draws(),
                                               report.Distinct()) ==
            ", depth feedback draws without host support 5 (3 cases)",
        "feedback count text");
}

} // namespace

int main() {
  TestNativeWave64Device();
  TestWave32Device();
  TestUncontrolledWave64Device();
  TestNarrowDevice();
  TestMaximalReconvergence();
  TestRequiredSizeStages();
  TestLaneJudgement();
  TestLaneReport();
  TestFormatRefusals();
  TestDepthFeedback();
  std::printf("SubgroupPlanTests: ok\n");
  return 0;
}
