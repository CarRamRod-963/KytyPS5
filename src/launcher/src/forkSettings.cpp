#include "forkSettings.h"

#include "configuration.h"

#include <type_traits>

// Upstream settings the launcher neither shows nor stores:
// - occlusion_queries_enabled: occlusion queries are on by default here, under the key
//   occlusion_queries. The old key held the old default (off) for everyone who never touched the
//   box, so it is not read.
// - shader_cache_enabled: the emulator always caches and has no such option.
// - red_zone_protection_enabled: --redzone makes every start minutes longer, while the emulator
//   protects red zones by itself.
static const QStringList REPLACED_KEYS {QStringLiteral("occlusion_queries_enabled"),
                                        QStringLiteral("shader_cache_enabled"),
                                        QStringLiteral("red_zone_protection_enabled")};
static const QStringList REPLACED_OPTIONS {QStringLiteral("--occlusion-queries"),
                                           QStringLiteral("--shader-cache"),
                                           QStringLiteral("--redzone")};

// Earlier keys of this fork. They held the old default (off) for everyone who never touched the
// box; only a choice stored under the new key (game_thread_readbacks, recording_thread) counts.
static const QStringList EARLIER_KEYS {QStringLiteral("narrow_readbacks"),
                                       QStringLiteral("guest_thread_readbacks"),
                                       QStringLiteral("vulkan_recording_thread")};

void ForkSettings::Write(QVariantMap& values) const {
	ForEach(*this, [&values](const char* key, const auto& setting) {
		values.insert(QLatin1String(key), QVariant::fromValue(setting).toString());
	});
	for (const auto& key: REPLACED_KEYS) {
		values.remove(key);
	}
}

void ForkSettings::Read(const std::function<QVariant(const QString&)>& value) {
	ForEach(*this, [&value](const char* key, auto& setting) {
		using T           = std::remove_reference_t<decltype(setting)>;
		const auto stored = value(QLatin1String(key));
		if (!stored.isValid()) {
			return;
		}
		setting = stored.template value<T>();
		if constexpr (std::is_enum_v<T>) {
			if (EnumToText(setting).isEmpty()) {
				setting = T {};
			}
		}
	});
	// Settings from before the three-way choice stored a checkbox.
	if (!value(QStringLiteral("maximal_reconvergence")).isValid() &&
	    value(QStringLiteral("no_maximal_reconvergence")).toBool()) {
		maximal_reconvergence = MaximalReconvergence::Off;
	}
}

QJsonObject ForkSettings::WithoutIgnoredKeys(QJsonObject settings) {
	for (const auto& key: REPLACED_KEYS + EARLIER_KEYS) {
		settings.remove(key);
	}
	return settings;
}

void ForkSettings::AddArgs(QStringList& args, const Configuration& info) {
	for (const auto& option: REPLACED_OPTIONS) {
		args.removeAll(option);
	}

	const auto& fork = info.fork;
	const auto  flag = [&args](bool enabled, const char* name) {
		if (enabled) {
			args << QLatin1String(name);
		}
	};
	flag(!fork.occlusion_queries, "--no-occlusion-queries");
	flag(fork.emulate_wave64, "--emulate-wave64");
	flag(fork.no_async_pipelines, "--no-async-pipelines");
	args << "--maximal-reconvergence" << EnumToText(fork.maximal_reconvergence);
	flag(fork.no_shader_simplification, "--no-shader-simplification");
	flag(fork.no_selection_feedback, "--no-selection-feedback");
	flag(!fork.lazy_bda_sync, "--no-lazy-bda-sync");
	args << "--in-place-readbacks" << EnumToText(fork.in_place_readbacks);
	flag(!fork.game_thread_readbacks, "--no-guest-thread-readbacks");
	flag(!fork.game_thread_readbacks, "--no-narrow-readbacks");
	flag(fork.skip_overwritten_textures, "--skip-overwritten-textures");
	flag(fork.gpu_thread_priority, "--gpu-thread-priority");
	flag(!fork.recording_thread, "--no-vulkan-recording-thread");
	flag(fork.log_pipeline_executables, "--log-pipeline-executables");
	flag(fork.no_required_lane_widths, "--no-required-lane-widths");
	flag(fork.no_quad_helper_reads, "--no-quad-helper-reads");
	flag(fork.bc_storage_shadow, "--bc-storage-shadow");
	if (fork.shader_simplification != ShaderSimplification::Full) {
		args << "--shader-simplification" << EnumToText(fork.shader_simplification);
	}
	flag(fork.no_wave32_lane_groups, "--no-wave32-lane-groups");
	flag(fork.no_subgroup_scope_fences, "--no-subgroup-scope-fences");
	flag(fork.no_mesh_layer_block, "--no-mesh-layer-block");
	flag(fork.no_mesh_outputs_at_entry, "--no-mesh-outputs-at-entry");
	flag(fork.no_native_half_rte, "--no-native-half-rte");
	if (fork.mesh_layer_windows != MeshLayerWindows::Auto) {
		args << "--mesh-layer-windows" << EnumToText(fork.mesh_layer_windows);
	}
	flag(!fork.skip_pending_draws, "--no-skip-pending-draws");
}
