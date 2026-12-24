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
using Libs::Graphics::GraphicsSubgroupPlan;
using Libs::Graphics::MaximalReconvergenceRequest;
using Libs::Graphics::PlanGraphicsSubgroups;
using Libs::Graphics::PlanSubgroups;
using Libs::Graphics::RequiredComputeSubgroupSize;
using Libs::Graphics::RequiredGraphicsSubgroupSize;
using Libs::Graphics::SubgroupDevice;
using Libs::Graphics::SubgroupPlan;
using Libs::Graphics::SubgroupStageMesh;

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

// The size a mesh pipeline of a wave_size shader requires, translated for the
// plan's mesh host subgroup.
uint32_t RequiredMesh(const SubgroupDevice &device,
                      const GraphicsSubgroupPlan &plan, uint32_t wave_size) {
  return RequiredGraphicsSubgroupSize(plan, device, SubgroupStageMesh,
                                      wave_size, plan.mesh_host_subgroup_size);
}

// RX 9070 XT: requiredSubgroupSizeStages PS CS TS MS (0xf0). Mesh shaders are
// translated for 64-lane subgroups and require them; the option leaves the
// width to the driver; emulation translates them for 32 lanes and requires
// those.
void TestGraphicsNativeWave64Device() {
  const SubgroupDevice amd{.default_size = 64, .min_size = 32, .max_size = 64};
  const auto required = PlanGraphicsSubgroups(amd, 0xf0, true, false);
  Check(required.mesh_host_subgroup_size == 64,
        "mesh shaders are not translated for the 64-lane default");
  Check(required.required_stages == SubgroupStageMesh,
        "a 32-64 device does not require the mesh width");
  Check(!required.mesh_emulated && !required.mesh_emulation_unavailable,
        "native mesh reports an emulation");
  Check(RequiredMesh(amd, required, 64) == 64,
        "a wave64 mesh shader does not require 64 lanes");
  Check(RequiredMesh(amd, required, 32) == 32,
        "a wave32 mesh shader does not require 32 lanes");
  Check(RequiredGraphicsSubgroupSize(required, amd, 0x10, 64, 64) == 0,
        "a pixel stage requires a width it was not translated for");

  const auto free = PlanGraphicsSubgroups(amd, 0xf0, false, false);
  Check(free.mesh_host_subgroup_size == 64 && free.required_stages == 0,
        "--no-required-lane-widths still requires the mesh width");
  Check(RequiredMesh(amd, free, 64) == 0,
        "a free mesh pipeline requires a size");

  for (const bool require : {true, false}) {
    const auto emulated = PlanGraphicsSubgroups(amd, 0xf0, require, true);
    Check(emulated.mesh_emulated && emulated.mesh_host_subgroup_size == 32,
          "emulation does not translate mesh shaders for 32 lanes");
    // Two guest lanes per invocation need 32-lane subgroups whatever the
    // option says.
    Check(RequiredMesh(amd, emulated, 64) == 32,
          "an emulated wave64 mesh shader does not require 32 lanes");
  }

  // Size control without mesh: nothing can be required.
  const auto compute_only = PlanGraphicsSubgroups(amd, 0x20, true, true);
  Check(compute_only.required_stages == 0 &&
            compute_only.mesh_host_subgroup_size == 64 &&
            compute_only.mesh_emulation_unavailable,
        "a device that cannot require mesh widths");
  Check(PlanGraphicsSubgroups(amd, 0, true, false).required_stages == 0,
        "no size control, but a mesh width is required");
}

// NVIDIA: one 32-lane width. Pipelines stay as they are whatever the options
// say.
void TestGraphicsWave32Device() {
  const SubgroupDevice nvidia{
      .default_size = 32, .min_size = 32, .max_size = 32};
  for (const bool require : {false, true}) {
    for (const bool emulate : {false, true}) {
      const auto plan = PlanGraphicsSubgroups(nvidia, 0xff, require, emulate);
      Check(plan.mesh_host_subgroup_size == 32 && plan.required_stages == 0 &&
                !plan.mesh_emulated && !plan.mesh_emulation_unavailable,
            "a 32-lane device changes its mesh pipelines");
      Check(RequiredMesh(nvidia, plan, 64) == 0,
            "a 32-lane device requires a mesh width");
    }
  }
  // An 8-32 lane device translates mesh shaders for its default and requires
  // it where mesh widths can be required.
  const SubgroupDevice intel{.default_size = 32, .min_size = 8, .max_size = 32};
  const auto plan = PlanGraphicsSubgroups(intel, 0xff, true, true);
  Check(plan.mesh_host_subgroup_size == 32 && !plan.mesh_emulated,
        "an 8-32 lane device emulates wave64 mesh shaders");
  Check(RequiredMesh(intel, plan, 64) == 32,
        "an 8-32 lane device does not require its mesh width");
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
  // AMD reports 0 for graphics executables: no width, not a difference.
  mesh.host_lanes = 0;
  Check(Diagnostics::Judge(mesh) == Diagnostics::LaneMatch::NoWidth,
        "a mesh stage without a reported width differs");
  Check(Diagnostics::FormatLanes(mesh, "optimized") ==
            "Pipeline lanes: MS 0000000000001234 wave64 translated for 64 "
            "lanes, driver gives no width (no size required, optimized)",
        "no width line");
  // ... and 1, 128 or 256 for some compute executables of a 32-64 device.
  compute.device_min = 32;
  compute.device_max = 64;
  for (const uint32_t odd : {1u, 128u, 256u, 48u}) {
    compute.host_lanes = odd;
    Check(Diagnostics::Judge(compute) == Diagnostics::LaneMatch::NoWidth,
          "a reported value outside the device's widths is judged");
  }
  compute.host_lanes = 1;
  Check(Contains(Diagnostics::FormatLanes(compute, "optimized"),
                 "driver reports 1, not a lane width (32 required"),
        "odd width line");
  // A required size binds the driver; another reported width is a report
  // quirk, not a difference.
  compute.host_lanes = 64;
  Check(Diagnostics::Judge(compute) == Diagnostics::LaneMatch::ReportDiffers,
        "a required size reported otherwise is called a difference");
  const auto quirk = Diagnostics::FormatLanes(compute, "optimized");
  Check(!Contains(quirk, "DIFFERS") &&
            Contains(quirk, "driver runs 64 (32 required, optimized) (report "
                            "differs from the size required)"),
        "report quirk line");
  // Without device limits a power of two from 4 to 128 is a width.
  Diagnostics::StageLanes unknown{.stage = Diagnostics::StageMesh,
                                  .guest_wave = 64,
                                  .translated_for = 64,
                                  .host_lanes = 128};
  Check(Diagnostics::Judge(unknown) == Diagnostics::LaneMatch::Differs,
        "a 128-lane report of an unknown device");
  unknown.host_lanes = 3;
  Check(Diagnostics::Judge(unknown) == Diagnostics::LaneMatch::NoWidth,
        "a non power of two is a width");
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
                "PS 1 at 32 lanes, 0 at 64; no size required; 1 differ from "
                "their translation",
        "count text");
  // A required mesh case the driver gives no width.
  mesh.shader_hash = 3;
  mesh.host_lanes = 0;
  mesh.required = 64;
  Check(report.Record(mesh, "optimized").has_value(), "no width case logged");
  counts = report.Snapshot();
  Check(counts.wave64[7][3] == 1 && counts.required[7] == 1 &&
            counts.differs == 1,
        "no width counts");
  Check(Diagnostics::FormatLaneCounts(counts) ==
            ", pipeline lanes: wave64 MS 1 at 32 lanes, 1 at 64, 1 with no "
            "width; wave32 PS 1 at 32 lanes, 0 at 64; required for MS 1; 1 "
            "differ from their translation",
        "no width count text");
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
  // Use lines: the first UsesPerCase images of a case are named, then none.
  Diagnostics::FormatRefusals uses;
  Check(!uses.RecordUse(146, "Bc5UnormBlock", FormatUse::Storage, 2, "2D", "a")
             .has_value(),
        "a use line before its case was recorded");
  uint32_t use_lines = 0;
  for (uint32_t i = 0; i < Diagnostics::FormatRefusals::UsesPerCase + 3; i++) {
    (void)uses.Record(146, "Bc5UnormBlock", FormatUse::Storage, 2, "2D", "x");
    if (auto line =
            uses.RecordUse(146, "Bc5UnormBlock", FormatUse::Storage, 2, "2D",
                           "image 4x4x1 at 0x10, from CS 1 image 0 of 1")) {
      if (use_lines == 0) {
        Check(*line == "Format refused use 1: Bc5UnormBlock for storage images "
                       "(2D): image 4x4x1 at 0x10, from CS 1 image 0 of 1",
              "use line");
      }
      use_lines++;
    }
  }
  Check(use_lines == Diagnostics::FormatRefusals::UsesPerCase,
        "use lines per case");
  // Another case still gets its use lines, up to the total, then one closing
  // line.
  uint32_t total = use_lines;
  bool use_closing = false;
  for (uint32_t format = 0; format < Diagnostics::FormatRefusals::UseLineLimit;
       format++) {
    (void)uses.Record(format, "F", FormatUse::Sampled, 0, "", "x");
    if (auto line =
            uses.RecordUse(format, "F", FormatUse::Sampled, 0, "", "y")) {
      if (Contains(*line, "more uses")) {
        use_closing = true;
      } else {
        total++;
      }
    }
  }
  Check(total == Diagnostics::FormatRefusals::UseLineLimit && use_closing,
        "use line limit");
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

// The BC storage shadow serves single-level storage views of one block per
// texel where the device refused storage use for the BC format, or every one
// when forced; never with the shadow off.
void TestBcStorageShadow() {
  Diagnostics::BcStorageShadowCase refused{.block_image = true,
                                           .uncompressed_view = true,
                                           .storage_view = true,
                                           .single_level = true,
                                           .whole_slices = true,
                                           .image_has_storage = false};
  Check(Diagnostics::UsesBcStorageShadow(refused), "refused BC storage view");
  auto with_storage = refused;
  with_storage.image_has_storage = true;
  Check(!Diagnostics::UsesBcStorageShadow(with_storage),
        "BC image with storage use: direct view");
  with_storage.forced = true;
  Check(Diagnostics::UsesBcStorageShadow(with_storage), "forced shadow");
  for (const auto clear : {&Diagnostics::BcStorageShadowCase::block_image,
                           &Diagnostics::BcStorageShadowCase::uncompressed_view,
                           &Diagnostics::BcStorageShadowCase::storage_view,
                           &Diagnostics::BcStorageShadowCase::single_level,
                           &Diagnostics::BcStorageShadowCase::whole_slices,
                           &Diagnostics::BcStorageShadowCase::enabled}) {
    auto view = refused;
    view.forced = true;
    view.*clear = false;
    Check(!Diagnostics::UsesBcStorageShadow(view),
          "a view the shadow does not serve");
  }
  Check(Diagnostics::BcStorageShadowLine(true, false, "") ==
            "BC storage shadow: not needed (the device gives every BC format "
            "storage use)",
        "shadow line without refusals");
  Check(
      Diagnostics::BcStorageShadowLine(true, false, "Bc5UnormBlock (2D/3D)") ==
          "BC storage shadow: on for Bc5UnormBlock (2D/3D) (storage "
          "refused; shader writes go to an uncompressed copy)",
      "shadow line with refusals");
  Check(Diagnostics::BcStorageShadowLine(false, false, "Bc5UnormBlock (2D)")
                .rfind("BC storage shadow: off (--bc-storage-shadow turns it on)",
                       0) ==
            0,
        "shadow line when off");
  Diagnostics::BcStorageShadowCounts counts;
  Check(Diagnostics::FormatBcStorageShadowCounts(counts.Totals()).empty(),
        "no shadows, no text");
  counts.AddShadow();
  counts.AddCopy(false, 1u << 20u);
  counts.AddCopy(true, 2u << 20u);
  counts.AddCopy(true, 1u << 20u);
  Check(Diagnostics::FormatBcStorageShadowCounts(counts.Totals()) ==
            ", BC storage shadows 1 (1 copies in, 2 copies back, 4 MiB)",
        "shadow count text");
}

} // namespace

int main() {
  TestNativeWave64Device();
  TestWave32Device();
  TestUncontrolledWave64Device();
  TestNarrowDevice();
  TestGraphicsNativeWave64Device();
  TestGraphicsWave32Device();
  TestMaximalReconvergence();
  TestRequiredSizeStages();
  TestLaneJudgement();
  TestLaneReport();
  TestFormatRefusals();
  TestDepthFeedback();
  TestBcStorageShadow();
  std::printf("SubgroupPlanTests: ok\n");
  return 0;
}
