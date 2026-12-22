#ifndef LAUNCHER_INCLUDE_CONFIGURATION_H_
#define LAUNCHER_INCLUDE_CONFIGURATION_H_

#include "common/emulatorConfig.h"

#include <QByteArray>
#include <QChar>
#include <QColor>
#include <QJsonObject>
#include <QMetaEnum>
#include <QMetaType>
#include <QObject>
#include <QSettings>
#include <QString>
#include <QStringList>
#include <QVariant>

template <class T>
inline QStringList EnumToList() {
	QStringList ret;
	auto        me    = QMetaEnum::fromType<T>();
	int         count = me.keyCount();
	for (int i = 0; i < count; i++) {
		ret << QString(me.key(i));
	}
	return ret;
}

template <class T>
T TextToEnum(const QString& text) {
	auto me = QMetaEnum::fromType<T>();
	return static_cast<T>(me.keyToValue(text.toUtf8().constData()));
}

template <class T>
QString EnumToText(T value) {
	return QString(QMetaEnum::fromType<T>().valueToKey(static_cast<int>(value)));
}

struct ControllerSettings {
	QString color;
	int     speaker_volume      = 50;
	int     vibration_intensity = 100;
	// 0 shares player 1 with the first gamepad; 1..MAX_PLAYERS dedicates that player to the keyboard.
	int     keyboard_player     = 0;

	void WriteSettings(QSettings* s) const {
		s->setValue("controller_color", color);
		s->setValue("controller_speaker_volume", speaker_volume);
		s->setValue("controller_vibration_intensity", vibration_intensity);
		s->setValue("controller_keyboard_player", keyboard_player);
	}

	void ReadSettings(QSettings* s) {
		const QColor saved_color(s->value("controller_color").toString());
		color = saved_color.isValid() ? saved_color.name(QColor::HexRgb) : QString {};
		const auto read_percent = [s](const char* key, int fallback) {
			bool      ok    = false;
			const int value = s->value(key, fallback).toInt(&ok);
			return ok ? qBound(0, value, 100) : fallback;
		};
		speaker_volume      = read_percent("controller_speaker_volume", 50);
		vibration_intensity = read_percent("controller_vibration_intensity", 100);
		keyboard_player = qBound(0, s->value("controller_keyboard_player", 0).toInt(),
		                         Config::MAX_PLAYERS);
	}
};

class Configuration: public QObject {
	Q_OBJECT

public:
	static constexpr int DEFAULT_CONSOLE_LANGUAGE = 1;
	static constexpr int MAX_CONSOLE_LANGUAGE     = 30;

	static constexpr int MIN_SCREEN_SIZE = 320;
	static constexpr int MAX_SCREEN_SIZE = 16384;

	static QString NormalizeResolution(const QString& text);

	enum class PresentMode { Fifo, Mailbox, Immediate };
	Q_ENUM(PresentMode)

	enum class LogDirection { Silent, Console, File };
	Q_ENUM(LogDirection)

	enum class PssrUpscaler { Linear, DLSS, FSR };
	Q_ENUM(PssrUpscaler)

	enum class AudioOutput { TV, AVReceiver, SoundBar, Headphones };
	Q_ENUM(AudioOutput)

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

	enum class GameStatus { Unknown, InGame, Logo, DoesntBoot, MainMenu };
	Q_ENUM(GameStatus)

	Configuration() = default;

	QString     name;
	QString     title_id;    /* Serial / title id from sce_sys/param.json */
	QString     gameVersion; /* appVersion / contentVersion from sce_sys/param.json */
	QString     firmwareVer; /* requiredSystemSoftwareVersion from sce_sys/param.json */
	QString     basedir;     /* Game base directory */
	QString     game_path;   /* Launcher-unique game path */
	QString     addons_dir;  /* Global setting; not saved per game. */
	QStringList addcont;     /* User add-ons ("LABEL" or "LABEL=DIR"), saved by title ID. */
	bool        custom_settings = false;
	bool        pro_supported   = false; /* attribute3 bit 22 from sce_sys/param.json */
	bool        vr_supported    = false; /* attribute3 bits 10/11 from sce_sys/param.json */
	bool        activity_intent = false; /* launchActivity in sce_sys/param.json gameIntent */
	GameStatus  game_status     = GameStatus::Unknown;
	QString     game_comment;
	// Activity to launch into for one run; not saved.
	QString launch_activity;

	// Controller preferences always come from the global configuration.
	ControllerSettings controller;

	QString                screen_resolution           = QStringLiteral("1280x720");
	QString                user_name                   = "Kyty";
	int                    user_id                     = Config::DEFAULT_USER_ID;
	QString                audio_input_device;
	AudioOutput            audio_output                = AudioOutput::TV;
	bool                   audio_3d_enabled            = false;
	PresentMode            present_mode                = PresentMode::Mailbox;
	int                    gpu_index                   = -1;
	bool                   fullscreen_enabled          = false;
	bool                   hdr_enabled                 = false;
	bool                   hide_cursor_enabled         = false;
	bool                   stretch_enabled             = false;
	bool                   readback_linear_images      = false;
	bool                   readback_tiled_images       = false;
	bool                   readback_storage_images     = false;
	bool                   sync_raw_image_buffers      = false;
	int                    flush_draws                 = 0;
	bool                   tessellation_enabled        = false;
	bool                   occlusion_queries           = true;
	bool                   relaxed_shader_float        = false;
	bool                   native_rt                   = false;
	bool                   emulate_wave64              = false;
	bool                   no_async_pipelines          = false;
	MaximalReconvergence   maximal_reconvergence       = MaximalReconvergence::Auto;
	InPlaceReadbacks       in_place_readbacks          = InPlaceReadbacks::Auto;
	bool                   no_shader_simplification    = false;
	bool                   no_selection_feedback       = false;
	bool                   lazy_bda_sync               = true;
	bool                   game_thread_readbacks       = true;
	bool                   gpu_thread_priority         = false;
	bool                   recording_thread            = true;
	bool                   trophy_enabled              = true;
	int                    trophy_duration_seconds     = 6;
	bool                   perf_overlay_enabled        = false;
	bool                   skip_notice_screen          = false;
	bool                   network_connected           = false;
	bool                   psn_emulation_enabled       = false;
	int                    vblank_frequency            = 60;
	int                    console_language            = DEFAULT_CONSOLE_LANGUAGE;
	bool                   vulkan_validation_enabled   = false;
	bool                   shader_validation_enabled   = false;
	LogDirection           shader_log_direction        = LogDirection::Silent;
	QString                shader_log_folder           = "_Shaders";
	bool                   command_buffer_dump_enabled = false;
	QString                command_buffer_dump_folder  = "_Buffers";
	LogDirection           printf_direction            = LogDirection::Silent;
	QString                printf_output_file          = "_kyty.txt";
	bool                   profiler_enabled            = false;
	bool                   log_pipeline_executables    = false;
	bool                   no_required_lane_widths     = false;
	bool                   no_quad_helper_reads        = false;
	bool                   no_bc_storage_shadow        = false;
	ShaderSimplification   shader_simplification       = ShaderSimplification::Full;
	bool                   no_wave32_lane_groups       = false;
	bool                   no_subgroup_scope_fences    = false;
	bool                   no_mesh_layer_block         = false;
	bool                   no_mesh_outputs_at_entry    = false;
	bool                   no_native_half_rte          = false;
	MeshLayerWindows       mesh_layer_windows          = MeshLayerWindows::Auto;
	bool                   renderdoc_enabled           = false;
	bool                   pro_enabled                 = false;
	PssrUpscaler           pssr_upscaler               = PssrUpscaler::Linear;
	QString                dlss_folder;
	QString                fsr_folder;
	bool                   amd_cpu_enabled             = false;
	bool                   guest_tsc_enabled           = false;
	QStringList host_input_mapping;

	QString elf = QStringLiteral("eboot.bin");

	void CopyEmulatorSettingsFrom(const Configuration& other) {
		screen_resolution           = other.screen_resolution;
		user_name                   = other.user_name;
		user_id                     = other.user_id;
		audio_input_device          = other.audio_input_device;
		audio_output                = other.audio_output;
		audio_3d_enabled            = other.audio_3d_enabled;
		present_mode                = other.present_mode;
		gpu_index                   = other.gpu_index;
		fullscreen_enabled          = other.fullscreen_enabled;
		hdr_enabled                 = other.hdr_enabled;
		hide_cursor_enabled         = other.hide_cursor_enabled;
		stretch_enabled             = other.stretch_enabled;
		readback_linear_images      = other.readback_linear_images;
		readback_tiled_images       = other.readback_tiled_images;
		readback_storage_images     = other.readback_storage_images;
		sync_raw_image_buffers      = other.sync_raw_image_buffers;
		flush_draws                 = other.flush_draws;
		tessellation_enabled        = other.tessellation_enabled;
		occlusion_queries           = other.occlusion_queries;
		relaxed_shader_float        = other.relaxed_shader_float;
		native_rt                   = other.native_rt;
		emulate_wave64              = other.emulate_wave64;
		no_async_pipelines          = other.no_async_pipelines;
		maximal_reconvergence       = other.maximal_reconvergence;
		in_place_readbacks          = other.in_place_readbacks;
		no_shader_simplification    = other.no_shader_simplification;
		no_selection_feedback       = other.no_selection_feedback;
		lazy_bda_sync               = other.lazy_bda_sync;
		game_thread_readbacks       = other.game_thread_readbacks;
		gpu_thread_priority         = other.gpu_thread_priority;
		recording_thread            = other.recording_thread;
		trophy_enabled              = other.trophy_enabled;
		trophy_duration_seconds     = other.trophy_duration_seconds;
		perf_overlay_enabled        = other.perf_overlay_enabled;
		skip_notice_screen          = other.skip_notice_screen;
		network_connected           = other.network_connected;
		psn_emulation_enabled       = other.psn_emulation_enabled;
		vblank_frequency            = other.vblank_frequency;
		console_language            = other.console_language;
		vulkan_validation_enabled   = other.vulkan_validation_enabled;
		shader_validation_enabled   = other.shader_validation_enabled;
		shader_log_direction        = other.shader_log_direction;
		shader_log_folder           = other.shader_log_folder;
		command_buffer_dump_enabled = other.command_buffer_dump_enabled;
		command_buffer_dump_folder  = other.command_buffer_dump_folder;
		printf_direction            = other.printf_direction;
		printf_output_file          = other.printf_output_file;
		profiler_enabled            = other.profiler_enabled;
		log_pipeline_executables    = other.log_pipeline_executables;
		no_required_lane_widths     = other.no_required_lane_widths;
		no_quad_helper_reads        = other.no_quad_helper_reads;
		no_bc_storage_shadow        = other.no_bc_storage_shadow;
		shader_simplification       = other.shader_simplification;
		no_wave32_lane_groups       = other.no_wave32_lane_groups;
		no_subgroup_scope_fences    = other.no_subgroup_scope_fences;
		no_mesh_layer_block         = other.no_mesh_layer_block;
		no_mesh_outputs_at_entry    = other.no_mesh_outputs_at_entry;
		no_native_half_rte          = other.no_native_half_rte;
		mesh_layer_windows          = other.mesh_layer_windows;
		renderdoc_enabled           = other.renderdoc_enabled;
		pro_enabled                 = other.pro_enabled;
		pssr_upscaler               = other.pssr_upscaler;
		dlss_folder                 = other.dlss_folder;
		fsr_folder                  = other.fsr_folder;
		amd_cpu_enabled             = other.amd_cpu_enabled;
		guest_tsc_enabled           = other.guest_tsc_enabled;
		host_input_mapping = other.host_input_mapping;
	}

	void CopyGameInfoFrom(const Configuration& other) {
		name            = other.name;
		title_id        = other.title_id;
		gameVersion     = other.gameVersion;
		firmwareVer     = other.firmwareVer;
		basedir         = other.basedir;
		game_path       = other.game_path;
		custom_settings = other.custom_settings;
		pro_supported   = other.pro_supported;
		vr_supported    = other.vr_supported;
		activity_intent = other.activity_intent;
		game_status     = other.game_status;
		game_comment    = other.game_comment;
	}

	void WriteSettings(QSettings* s) const;
	void ReadSettings(QSettings* s);

	[[nodiscard]] QVariantMap GameSettings() const;
	// Call on a temporary configuration: validation can fail after loading values.
	bool SetGameSettings(const QJsonObject& settings, QString& error);

private:
	template <class Settings>
	void ReadGameSettingsValues(const Settings& s);
};

Q_DECLARE_METATYPE(Configuration*)

#endif /* LAUNCHER_INCLUDE_CONFIGURATION_H_ */
