#ifndef LAUNCHER_INCLUDE_FORKSETTINGS_H_
#define LAUNCHER_INCLUDE_FORKSETTINGS_H_

#include <QJsonObject>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QVariant>

#include <functional>

class Configuration;

// The emulator settings this fork adds to the launcher. Configuration holds one and stores it in
// the same settings section as its own keys; ForkSettingsPage shows it. No widgets here.
//
// A new setting needs a member and a line in ForEach, a line in AddArgs, and a row in
// ForkSettingsPage.
struct ForkSettings {
	Q_GADGET

public:
	enum class MaximalReconvergence { Auto, On, Off };
	Q_ENUM(MaximalReconvergence)

	// --shader-simplification (GPU test).
	enum class ShaderSimplification { Full, NoLoads, NoPeephole, NoCse, NoSink, Off };
	Q_ENUM(ShaderSimplification)

	// --mesh-layer-windows (Radeon fix, GPU test).
	enum class MeshLayerWindows { Auto, On, Off };
	Q_ENUM(MeshLayerWindows)

	enum class InPlaceReadbacks { Auto, On, Off };
	Q_ENUM(InPlaceReadbacks)

	bool                 occlusion_queries         = true;
	bool                 emulate_wave64            = false;
	bool                 no_async_pipelines        = false;
	MaximalReconvergence maximal_reconvergence     = MaximalReconvergence::Auto;
	bool                 no_shader_simplification  = false;
	bool                 no_selection_feedback     = false;
	bool                 lazy_bda_sync             = true;
	InPlaceReadbacks     in_place_readbacks        = InPlaceReadbacks::Auto;
	bool                 game_thread_readbacks     = true;
	bool                 skip_overwritten_textures = false;
	bool                 gpu_thread_priority       = false;
	bool                 recording_thread          = true;
	bool                 log_pipeline_executables  = false;
	bool                 no_required_lane_widths   = false;
	bool                 no_quad_helper_reads      = false;
	bool                 bc_storage_shadow         = false;
	ShaderSimplification shader_simplification     = ShaderSimplification::Full;
	bool                 no_wave32_lane_groups     = false;
	bool                 no_subgroup_scope_fences  = false;
	bool                 no_mesh_layer_block       = false;
	bool                 no_mesh_outputs_at_entry  = false;
	bool                 no_native_half_rte        = false;
	MeshLayerWindows     mesh_layer_windows        = MeshLayerWindows::Auto;
	bool                 skip_pending_draws        = true;

	// Calls visit(key, member) for every setting; the key is its name in settings files.
	template <class Settings, class Visitor>
	static void ForEach(Settings& s, const Visitor& visit) {
		visit("occlusion_queries", s.occlusion_queries);
		visit("emulate_wave64", s.emulate_wave64);
		visit("no_async_pipelines", s.no_async_pipelines);
		visit("maximal_reconvergence", s.maximal_reconvergence);
		visit("no_shader_simplification", s.no_shader_simplification);
		visit("no_selection_feedback", s.no_selection_feedback);
		visit("lazy_bda_sync", s.lazy_bda_sync);
		visit("in_place_readbacks", s.in_place_readbacks);
		visit("game_thread_readbacks", s.game_thread_readbacks);
		visit("skip_overwritten_textures", s.skip_overwritten_textures);
		visit("gpu_thread_priority", s.gpu_thread_priority);
		visit("recording_thread", s.recording_thread);
		visit("log_pipeline_executables", s.log_pipeline_executables);
		visit("no_required_lane_widths", s.no_required_lane_widths);
		visit("no_quad_helper_reads", s.no_quad_helper_reads);
		visit("bc_storage_shadow", s.bc_storage_shadow);
		visit("shader_simplification", s.shader_simplification);
		visit("no_wave32_lane_groups", s.no_wave32_lane_groups);
		visit("no_subgroup_scope_fences", s.no_subgroup_scope_fences);
		visit("no_mesh_layer_block", s.no_mesh_layer_block);
		visit("no_mesh_outputs_at_entry", s.no_mesh_outputs_at_entry);
		visit("no_native_half_rte", s.no_native_half_rte);
		visit("mesh_layer_windows", s.mesh_layer_windows);
		visit("skip_pending_draws", s.skip_pending_draws);
	}

	// Adds the settings to a configuration's values and takes out the keys of upstream settings
	// this fork replaces or does not have.
	void Write(QVariantMap& values) const;
	// value(key) is the stored value, invalid where the key is missing; missing keys keep the
	// current value.
	void Read(const std::function<QVariant(const QString&)>& value);
	// Exported settings without the keys that are accepted but not used.
	[[nodiscard]] static QJsonObject WithoutIgnoredKeys(QJsonObject settings);
	// Completes the emulator arguments built from the upstream settings.
	static void AddArgs(QStringList& args, const Configuration& info);
};

#endif /* LAUNCHER_INCLUDE_FORKSETTINGS_H_ */
