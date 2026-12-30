#include "forkSettingsPage.h"

#include "configuration.h"

#include <QCheckBox>
#include <QComboBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QTabWidget>
#include <QVBoxLayout>

// Upstream boxes whose settings ForkSettings::Write and AddArgs replace.
static constexpr const char* REPLACED_BOXES[] = {
    "checkBox_occlusion_queries", "checkBox_shader_cache", "checkBox_red_zone_protection"};

static QFormLayout* AddGroup(QVBoxLayout* column, const QString& title) {
	auto* group = new QGroupBox(title);
	auto* rows  = new QFormLayout(group);
	column->addWidget(group);
	return rows;
}

static void AddHint(QFormLayout* rows, const QString& text) {
	auto* hint = new QLabel(text);
	hint->setWordWrap(true);
	rows->addRow(hint);
}

ForkSettingsPage::ForkSettingsPage(QTabWidget* tabs): QWidget(tabs) {
	auto* columns = new QHBoxLayout(this);
	auto* left    = new QVBoxLayout;
	auto* right   = new QVBoxLayout;
	columns->addLayout(left, 1);
	columns->addLayout(right, 1);
	AddRows(left, right);
	left->addStretch(1);
	right->addStretch(1);

	for (const auto* name: REPLACED_BOXES) {
		if (auto* box = tabs->findChild<QCheckBox*>(QLatin1String(name)); box != nullptr) {
			box->hide();
		}
	}
	tabs->insertTab(1, this, tr("Saros build"));
}

void ForkSettingsPage::Load(const ForkSettings& settings) {
	for (const auto& control: m_controls) {
		control.load(settings);
	}
}

void ForkSettingsPage::Store(ForkSettings& settings) const {
	for (const auto& control: m_controls) {
		control.store(settings);
	}
}

void ForkSettingsPage::AddBox(QFormLayout* rows, bool ForkSettings::* setting, const char* name,
                              const QString& text, const QString& tool_tip) {
	auto* box = new QCheckBox(text);
	box->setObjectName(QLatin1String(name));
	box->setToolTip(tool_tip);
	rows->addRow(box);
	m_controls.push_back({[=](const ForkSettings& s) { box->setChecked(s.*setting); },
	                      [=](ForkSettings& s) { s.*setting = box->isChecked(); }});
}

template <class T>
void ForkSettingsPage::AddChoice(QFormLayout* rows, T ForkSettings::* setting, const char* name,
                                 const QString& text, const QString& tool_tip) {
	auto* combo = new QComboBox;
	combo->setObjectName(QLatin1String(name));
	combo->setToolTip(tool_tip);
	combo->addItems(EnumToList<T>());
	rows->addRow(text, combo);
	m_controls.push_back(
	    {[=](const ForkSettings& s) { combo->setCurrentText(EnumToText(s.*setting)); },
	     [=](ForkSettings& s) { s.*setting = TextToEnum<T>(combo->currentText()); }});
}

void ForkSettingsPage::AddRows(QVBoxLayout* left, QVBoxLayout* right) {
	QFormLayout* rows = nullptr;

	rows = AddGroup(left, tr("Graphics"));
	AddBox(rows, &ForkSettings::occlusion_queries, "checkBox_occlusion_queries",
	       tr("Enable occlusion queries"),
	       tr("Count the samples of occlusion queries on the GPU, so hidden lights and objects "
	          "stay hidden and the game can skip drawing them. On by default; turned off, the "
	          "game treats every query as visible and draws more."));
	AddBox(rows, &ForkSettings::skip_pending_draws, "checkBox_skip_pending_draws",
	       tr("Draw objects late instead of pausing for a new shader"),
	       tr("An object whose shader is new appears up to 2 seconds late instead of the whole "
	          "game stopping. Untick this if something stays missing or looks wrong."));
	AddBox(rows, &ForkSettings::emulate_wave64, "checkBox_emulate_wave64",
	       tr("Emulate wave64 compute and mesh shaders"),
	       tr("Run wave64 compute and mesh shaders 32 lanes wide, as on GPUs with 32-lane "
	          "subgroups, also on GPUs that support 64 lanes."));
	AddBox(rows, &ForkSettings::no_async_pipelines, "checkBox_no_async_pipelines",
	       tr("Build shader pipelines fully optimized (no quick first build)"),
	       tr("Build each new shader pipeline fully optimized before it is used, instead of a "
	          "quick unoptimized build first. New shaders take longer to appear; can help on "
	          "GPUs whose driver crashes during the quick build."));
	AddChoice(
	    rows, &ForkSettings::maximal_reconvergence, "comboBox_maximal_reconvergence",
	    tr("Maximal reconvergence:"),
	    tr("Whether shaders ask the GPU driver for maximal reconvergence. Auto asks for it "
	       "except on AMD drivers, whose shader compiler crashes with it; On and Off override "
	       "Auto."));
	AddBox(rows, &ForkSettings::no_shader_simplification, "checkBox_no_shader_simplification",
	       tr("Skip shader simplification for the driver"),
	       tr("Give the GPU driver the shaders as translated, without the emulator's "
	          "simplification pass. Can help on GPUs whose driver crashes while building "
	          "shaders; first builds may take longer."));
	AddBox(rows, &ForkSettings::no_selection_feedback, "checkBox_no_selection_feedback",
	       tr("Keep every listed texture loaded (uses more video memory)"),
	       tr("Turn selection feedback off: every texture a shader's table lists stays loaded "
	          "and bound, as in v0.1.9, instead of only the ones the GPU has used recently. Uses "
	          "more video memory; meant for checking missing or flickering textures and fog "
	          "glitches."));
	AddBox(rows, &ForkSettings::lazy_bda_sync, "checkBox_lazy_bda_sync",
	       tr("Lazy GPU memory synchronization (faster)"),
	       tr("Copy the game's memory writes to the GPU only for the buffers its shaders read by "
	          "address; the others get them when they are bound. Faster in fights and busy "
	          "scenes. Untick it if textures or geometry look wrong or the game crashes."));
	AddChoice(
	    rows, &ForkSettings::in_place_readbacks, "comboBox_in_place_readbacks",
	    tr("Read GPU results in place:"),
	    tr("How the emulator reads data the GPU wrote: straight from the GPU's memory (On) or "
	       "through a copy the GPU makes into system memory (Off). Some PCs read GPU memory "
	       "very slowly. Auto measures both at start and picks the faster one; On and Off "
	       "override Auto."));
	AddBox(rows, &ForkSettings::game_thread_readbacks, "checkBox_game_thread_readbacks",
	       tr("Let game threads fetch GPU results themselves (faster)"),
	       tr("Let a game thread that waits for results from the GPU copy them itself, and fetch "
	          "only the memory the game asks for instead of a larger block around it. Takes this "
	          "work off the emulator's graphics thread. Untick it if the game crashes or "
	          "misbehaves with it; the graphics thread then fetches every result, as before."));
	AddBox(rows, &ForkSettings::skip_overwritten_textures, "checkBox_skip_overwritten_textures",
	       tr("Skip overwritten textures (for cards with 12 GB or less)"),
	       tr("Free the video memory of textures the game still lists but has rendered over and "
	          "no longer uses. Off by default. Try it on graphics cards with 12 GB or less, "
	          "where the game can run out of video memory. Does nothing together with \"Keep "
	          "every listed texture loaded\". Untick it if textures are missing."));

	rows = AddGroup(left, tr("CPU options"));
	AddHint(rows, tr("Keep these as they are when you make a log for a report, unless we ask."));
	AddBox(rows, &ForkSettings::gpu_thread_priority, "checkBox_gpu_thread_priority",
	       tr("Run the GPU thread at higher priority"),
	       tr("Run the emulator's graphics thread, and the second recording thread, at the "
	          "highest normal priority. May help on CPUs with fast and slow cores (most recent "
	          "Intel CPUs), where Windows can move it to a slow core. Off by default."));
	AddBox(rows, &ForkSettings::recording_thread, "checkBox_recording_thread",
	       tr("Record GPU commands on a second thread (faster)"),
	       tr("Make the graphics driver's command recording calls on a second thread, so the "
	          "emulator's graphics thread has less to do: faster in fights and busy scenes on "
	          "any CPU. On by default. Uses about half a CPU core more. Untick it on CPUs with "
	          "few cores or if the game crashes."));

	rows = AddGroup(right, tr("GPU reports and tests"));
	AddBox(rows, &ForkSettings::log_pipeline_executables, "checkBox_log_pipeline_executables",
	       tr("Log shader lane widths (GPU report)"),
	       tr("Write to the log how many lanes the GPU driver runs each shader with, and which "
	          "shaders it runs at another width than the emulator translated them for. For "
	          "reports about broken pictures; off for normal play."));
	AddBox(rows, &ForkSettings::no_required_lane_widths, "checkBox_no_required_lane_widths",
	       tr("Let the driver pick mesh shader lane widths (GPU test)"),
	       tr("Let the GPU driver pick how many lanes mesh shaders run with, as before. By "
	          "default the emulator asks for the width it translated them for where the GPU "
	          "could pick another (AMD Radeon). For comparing pictures in a report; off for "
	          "normal play."));
	AddBox(rows, &ForkSettings::no_quad_helper_reads, "checkBox_no_quad_helper_reads",
	       tr("Read neighbour pixels without quad operations (GPU test)"),
	       tr("Read the neighbouring pixels of a 2x2 pixel group through subgroup shuffles, as "
	          "before. By default quad operations are used, which also read the extra (helper) "
	          "pixels along triangle edges on every GPU; AMD Radeon leaves them out of shuffles. "
	          "For comparing pictures in a report; off for normal play."));
	AddBox(rows, &ForkSettings::bc_storage_shadow, "checkBox_bc_storage_shadow",
	       tr("Write compressed textures through an uncompressed copy (GPU test)"),
	       tr("Where the GPU does not let shaders write a compressed (BC) texture format (AMD "
	          "Radeon refuses BC5 and BC6H), let them write an uncompressed copy that is then "
	          "copied into the texture. Slower. For comparing pictures in a report; off for "
	          "normal play."));
	AddChoice(
	    rows, &ForkSettings::shader_simplification, "comboBox_shader_simplification",
	    tr("Shader simplification (GPU test):"),
	    tr("Which steps of the emulator's shader simplification run. Full is normal. NoLoads "
	       "keeps bounds-checked memory reads behind their checks; NoPeephole, NoCse and "
	       "NoSink leave out one step each; Off gives the GPU driver the shaders as "
	       "translated. For comparing pictures in a report (AMD Radeon); Full for normal play."));

	rows = AddGroup(right, tr("Radeon fixes (GPU test)"));
	AddHint(rows,
	        tr("All fixes are on when these are left as they are. Change one at a time only to "
	           "compare pictures in a report."));
	AddBox(rows, &ForkSettings::no_wave32_lane_groups, "checkBox_no_wave32_lane_groups",
	       tr("Run wave32 shaders as one wave per subgroup (Radeon holes fix off)"),
	       tr("Turns off the fix for holes in the character on AMD Radeon: wave32 shaders treat "
	          "each 32 lanes of a 64-lane subgroup as one wave. Ticked = as in earlier builds. "
	          "For comparing pictures in a report; off for normal play."));
	AddBox(rows, &ForkSettings::no_subgroup_scope_fences, "checkBox_no_subgroup_scope_fences",
	       tr("Emit memory orderings as on other GPUs (Radeon start hang fix off)"),
	       tr("Turns off the fix for the hang at the start of gameplay on older AMD Radeon cards "
	          "(RX 6000 and older): memory barriers and ordered atomics inside one wave get "
	          "subgroup scope. Ticked = as in earlier builds; may hang. For comparing in a "
	          "report; off for normal play."));
	AddBox(rows, &ForkSettings::no_mesh_layer_block, "checkBox_no_mesh_layer_block",
	       tr("Declare mesh Layer outputs on their own (Radeon compiler crash fix off)"),
	       tr("Turns off the fix for a driver compiler crash on older AMD Radeon cards: mesh "
	          "shaders write their Layer output as a block member. Ticked = as in earlier "
	          "builds; may crash older cards. For comparing in a report; off for normal play."));
	AddBox(rows, &ForkSettings::no_mesh_outputs_at_entry, "checkBox_no_mesh_outputs_at_entry",
	       tr("Allocate mesh outputs after the shader (Radeon mesh output fix off)"),
	       tr("Turns off allocating mesh shader outputs at the start of the shader with the "
	          "declared maxima on AMD Radeon. Ticked = as in earlier builds. For comparing in a "
	          "report; off for normal play."));
	AddBox(rows, &ForkSettings::no_native_half_rte, "checkBox_no_native_half_rte",
	       tr("Convert 16-bit floats with integer math (Radeon speed fix off)"),
	       tr("Turns off the faster 16-bit float conversion on AMD Radeon: shaders convert with "
	          "integer arithmetic instead. The picture should be the same. Ticked = as in "
	          "earlier builds, slower. For comparing speed in a report; off for normal play."));
	AddChoice(rows, &ForkSettings::mesh_layer_windows, "comboBox_mesh_layer_windows",
	          tr("Mesh layer windows (Radeon colour fix):"),
	          tr("Fix for wrong colours (white or black world) on older AMD Radeon cards, whose "
	             "driver keeps only 3 bits of a mesh shader's Layer: layered mesh draws are drawn "
	             "in windows of 8 layers. Auto (normal) decides with a test at start; On always; "
	             "Off = as in earlier builds."));
}
