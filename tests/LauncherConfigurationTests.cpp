// Launcher settings: keys a section does not hold take their defaults, and this
// fork's settings (ForkSettings) keep their keys, defaults and emulator
// arguments.
#include "configuration.h"
#include "forkGameFolders.h"
#include "forkSettingsLocation.h"
#include "forkSettingsPage.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonObject>
#include <QSettings>
#include <QTabWidget>
#include <QTemporaryDir>

#include <gtest/gtest.h>

#include <memory>
#include <random>

namespace {

constexpr char GROUP[] = "GlobalConfiguration";

class LauncherConfigurationTests : public ::testing::Test {
protected:
  void SetUp() override { ASSERT_TRUE(m_dir.isValid()); }

  // Opens the ini file of this test; each call sees what earlier calls wrote.
  std::unique_ptr<QSettings> Settings() {
    return std::make_unique<QSettings>(
        m_dir.filePath(QStringLiteral("Kyty.ini")), QSettings::IniFormat);
  }

  // Writes the given keys into the section, then reads the section into a new
  // configuration.
  QVariantMap ReadSection(const QVariantMap &keys) {
    {
      auto s = Settings();
      s->beginGroup(GROUP);
      for (auto it = keys.constBegin(); it != keys.constEnd(); ++it) {
        s->setValue(it.key(), it.value());
      }
      s->endGroup();
    }
    auto s = Settings();
    s->beginGroup(GROUP);
    Configuration read;
    read.ReadSettings(s.get());
    s->endGroup();
    return read.GameSettings();
  }

  QTemporaryDir m_dir;
};

} // namespace

TEST_F(LauncherConfigurationTests, KeysMissingFromASectionTakeTheirDefaults) {
  const Configuration defaults;
  const auto expected = defaults.GameSettings();

  const auto read =
      ReadSection({{QStringLiteral("name"), QStringLiteral("Global")}});

  ASSERT_EQ(read.size(), expected.size());
  for (auto it = expected.constBegin(); it != expected.constEnd(); ++it) {
    EXPECT_EQ(read.value(it.key()).toString(), it.value().toString())
        << it.key().toStdString();
  }
}

TEST_F(LauncherConfigurationTests,
       APartialSectionKeepsItsKeysAndDefaultsTheRest) {
  const auto read =
      ReadSection({{QStringLiteral("printf_direction"), QStringLiteral("File")},
                   {QStringLiteral("vblank_frequency"), 120},
                   {QStringLiteral("flush_draws"), 8}});

  EXPECT_EQ(read.value("printf_direction").toString(), QStringLiteral("File"));
  EXPECT_EQ(read.value("vblank_frequency").toString(), QStringLiteral("120"));
  EXPECT_EQ(read.value("flush_draws").toString(), QStringLiteral("8"));
  EXPECT_EQ(read.value("printf_output_file").toString(),
            QStringLiteral("_kyty.txt"));
  EXPECT_EQ(read.value("shader_log_folder").toString(),
            QStringLiteral("_Shaders"));
  EXPECT_EQ(read.value("command_buffer_dump_folder").toString(),
            QStringLiteral("_Buffers"));
  EXPECT_EQ(read.value("present_mode").toString(), QStringLiteral("Mailbox"));
  EXPECT_EQ(read.value("pssr_upscaler").toString(), QStringLiteral("Linear"));
  EXPECT_EQ(read.value("audio_output").toString(), QStringLiteral("TV"));
  EXPECT_EQ(read.value("trophy_duration_seconds").toString(),
            QStringLiteral("6"));
  EXPECT_EQ(read.value("trophy_enabled").toString(), QStringLiteral("true"));
  EXPECT_EQ(read.value("occlusion_queries").toString(), QStringLiteral("true"));
  EXPECT_EQ(read.value("game_thread_readbacks").toString(),
            QStringLiteral("true"));
}

// Launchers before guest-thread copies of narrow readbacks became the default
// stored two boxes, off unless ticked; their keys neither turn the readbacks
// off nor on, and are not written back.
TEST_F(LauncherConfigurationTests, EarlierReadbackKeysAreNotRead) {
  for (const bool stored : {false, true}) {
    const auto read =
        ReadSection({{QStringLiteral("narrow_readbacks"), stored},
                     {QStringLiteral("guest_thread_readbacks"), stored}});
    EXPECT_EQ(read.value("game_thread_readbacks").toString(),
              QStringLiteral("true"));
    EXPECT_FALSE(read.contains("narrow_readbacks"));
    EXPECT_FALSE(read.contains("guest_thread_readbacks"));
  }

  const auto off =
      ReadSection({{QStringLiteral("narrow_readbacks"), true},
                   {QStringLiteral("guest_thread_readbacks"), true},
                   {QStringLiteral("game_thread_readbacks"), false}});
  EXPECT_EQ(off.value("game_thread_readbacks").toString(),
            QStringLiteral("false"));
}

// Settings exported with the earlier keys still load.
TEST_F(LauncherConfigurationTests, ExportsWithEarlierReadbackKeysLoad) {
  Configuration configuration;
  QString error;
  EXPECT_TRUE(configuration.SetGameSettings(
      QJsonObject{
          {QStringLiteral("narrow_readbacks"), QStringLiteral("false")},
          {QStringLiteral("guest_thread_readbacks"), QStringLiteral("false")},
          {QStringLiteral("flush_draws"), QStringLiteral("8")}},
      error))
      << error.toStdString();
  EXPECT_TRUE(configuration.fork.game_thread_readbacks);
  EXPECT_EQ(configuration.flush_draws, 8);

  EXPECT_TRUE(configuration.SetGameSettings(
      QJsonObject{
          {QStringLiteral("game_thread_readbacks"), QStringLiteral("false")}},
      error))
      << error.toStdString();
  EXPECT_FALSE(configuration.fork.game_thread_readbacks);
}

// Skipping textures the game has rendered over is off unless its box is ticked.
TEST_F(LauncherConfigurationTests, SkipOverwrittenTexturesIsOffByDefault) {
  EXPECT_FALSE(Configuration().fork.skip_overwritten_textures);
  const auto missing =
      ReadSection({{QStringLiteral("no_selection_feedback"), false}});
  EXPECT_EQ(missing.value("skip_overwritten_textures").toString(),
            QStringLiteral("false"));
  const auto ticked =
      ReadSection({{QStringLiteral("skip_overwritten_textures"), true}});
  EXPECT_EQ(ticked.value("skip_overwritten_textures").toString(),
            QStringLiteral("true"));
}

TEST_F(LauncherConfigurationTests, StoredValuesReadBackUnchanged) {
  Configuration written;
  written.present_mode = Configuration::PresentMode::Immediate;
  written.printf_direction = Configuration::LogDirection::File;
  written.printf_output_file = QStringLiteral("game.log");
  written.shader_log_folder = QStringLiteral("shaders");
  written.pssr_upscaler = Configuration::PssrUpscaler::FSR;
  written.fork.in_place_readbacks = ForkSettings::InPlaceReadbacks::Off;
  written.fork.maximal_reconvergence = ForkSettings::MaximalReconvergence::On;
  written.flush_draws = 16;
  written.trophy_duration_seconds = 9;
  written.fork.occlusion_queries = false;
  written.fork.recording_thread = false;
  written.fork.game_thread_readbacks = false;
  written.fork.skip_overwritten_textures = true;
  written.fullscreen_enabled = true;
  written.command_buffer_dump_folder = QString();
  {
    auto s = Settings();
    s->beginGroup(GROUP);
    written.WriteSettings(s.get());
    s->endGroup();
  }
  auto s = Settings();
  s->beginGroup(GROUP);
  Configuration read;
  read.ReadSettings(s.get());

  const auto expected = written.GameSettings();
  const auto actual = read.GameSettings();
  for (auto it = expected.constBegin(); it != expected.constEnd(); ++it) {
    EXPECT_EQ(actual.value(it.key()).toString(), it.value().toString())
        << it.key().toStdString();
  }
}

// The Windows red zone box is gone: a value earlier launchers stored is not
// read (so it cannot pass --redzone), is dropped when the section is written
// again, and exports that hold it still load.
TEST_F(LauncherConfigurationTests, TheRedZoneBoxKeyIsDropped) {
  const auto read =
      ReadSection({{QStringLiteral("red_zone_protection_enabled"), true}});
  EXPECT_FALSE(read.contains("red_zone_protection_enabled"));

  {
    auto s = Settings();
    s->beginGroup(GROUP);
    Configuration configuration;
    configuration.ReadSettings(s.get());
    s->remove(QString()); // As the launcher does before it writes a section.
    configuration.WriteSettings(s.get());
    s->endGroup();
  }
  auto s = Settings();
  s->beginGroup(GROUP);
  EXPECT_FALSE(s->contains(QStringLiteral("red_zone_protection_enabled")));
  s->endGroup();

  Configuration imported;
  QString error;
  EXPECT_TRUE(imported.SetGameSettings(
      QJsonObject{{QStringLiteral("red_zone_protection_enabled"),
                   QStringLiteral("true")}},
      error))
      << error.toStdString();
  EXPECT_FALSE(imported.GameSettings().contains("red_zone_protection_enabled"));
}

namespace {

void WriteFile(const QString &path, const QByteArray &bytes) {
  QFile f(path);
  ASSERT_TRUE(f.open(QIODevice::WriteOnly));
  ASSERT_EQ(f.write(bytes), bytes.size());
}

QByteArray FileHash(const QString &path) {
  QFile f(path);
  if (!f.open(QIODevice::ReadOnly)) {
    return {};
  }
  return QCryptographicHash::hash(f.readAll(), QCryptographicHash::Sha256);
}

// The value of every setting that differs from its default: the other state of
// a box, each other entry of a choice.
std::vector<std::pair<QString, QString>> OtherValues() {
  std::vector<std::pair<QString, QString>> values;
  const ForkSettings defaults;
  ForkSettings::ForEach(defaults, [&values](const char *key,
                                            const auto &setting) {
    using T = std::remove_cvref_t<decltype(setting)>;
    if constexpr (std::is_enum_v<T>) {
      for (const auto &name : EnumToList<T>()) {
        if (name != EnumToText(setting)) {
          values.emplace_back(QLatin1String(key), name);
        }
      }
    } else {
      values.emplace_back(QLatin1String(key), QVariant(!setting).toString());
    }
  });
  return values;
}

ForkSettings FromValues(const QVariantMap &values) {
  ForkSettings settings;
  settings.Read([&values](const QString &key) { return values.value(key); });
  return settings;
}

QVariantMap ToValues(const ForkSettings &settings) {
  QVariantMap values;
  settings.Write(values);
  return values;
}

// The arguments the v0.1.26 launcher passed for this fork's settings, from the
// values a settings file holds. Do not follow later changes here.
QStringList EarlierArgs(const QVariantMap &values) {
  QStringList args;
  const auto on = [&](const char *key) {
    return values.value(QLatin1String(key)).toString() ==
           QStringLiteral("true");
  };
  const auto flag = [&](bool enabled, const char *name) {
    if (enabled) {
      args << QLatin1String(name);
    }
  };
  const auto choice = [&](const char *key, const char *name, const char *skip) {
    const auto value = values.value(QLatin1String(key)).toString();
    if (value != QLatin1String(skip)) {
      args << QLatin1String(name) << value;
    }
  };
  flag(!on("occlusion_queries"), "--no-occlusion-queries");
  flag(on("emulate_wave64"), "--emulate-wave64");
  flag(on("no_async_pipelines"), "--no-async-pipelines");
  choice("maximal_reconvergence", "--maximal-reconvergence", "");
  flag(on("no_shader_simplification"), "--no-shader-simplification");
  flag(on("no_selection_feedback"), "--no-selection-feedback");
  flag(!on("lazy_bda_sync"), "--no-lazy-bda-sync");
  choice("in_place_readbacks", "--in-place-readbacks", "");
  flag(!on("game_thread_readbacks"), "--no-guest-thread-readbacks");
  flag(!on("game_thread_readbacks"), "--no-narrow-readbacks");
  flag(on("skip_overwritten_textures"), "--skip-overwritten-textures");
  flag(on("gpu_thread_priority"), "--gpu-thread-priority");
  flag(!on("recording_thread"), "--no-vulkan-recording-thread");
  flag(on("log_pipeline_executables"), "--log-pipeline-executables");
  flag(on("no_required_lane_widths"), "--no-required-lane-widths");
  flag(on("no_quad_helper_reads"), "--no-quad-helper-reads");
  flag(on("bc_storage_shadow"), "--bc-storage-shadow");
  choice("shader_simplification", "--shader-simplification", "Full");
  flag(on("no_wave32_lane_groups"), "--no-wave32-lane-groups");
  flag(on("no_subgroup_scope_fences"), "--no-subgroup-scope-fences");
  flag(on("no_mesh_layer_block"), "--no-mesh-layer-block");
  flag(on("no_mesh_outputs_at_entry"), "--no-mesh-outputs-at-entry");
  flag(on("no_native_half_rte"), "--no-native-half-rte");
  choice("mesh_layer_windows", "--mesh-layer-windows", "Auto");
  return args;
}

QStringList CurrentArgs(const QVariantMap &values) {
  Configuration info;
  info.fork = FromValues(values);
  QStringList args{QStringLiteral("--fullscreen")};
  ForkSettings::AddArgs(args, info);
  EXPECT_EQ(args.takeFirst(), QStringLiteral("--fullscreen"));
  return args;
}

// What the v0.1.26 launcher stored for this fork's settings when none was
// changed.
const QVariantMap &EarlierDefaults() {
  static const QVariantMap values{{"bc_storage_shadow", "false"},
                                  {"emulate_wave64", "false"},
                                  {"game_thread_readbacks", "true"},
                                  {"gpu_thread_priority", "false"},
                                  {"in_place_readbacks", "Auto"},
                                  {"lazy_bda_sync", "true"},
                                  {"log_pipeline_executables", "false"},
                                  {"maximal_reconvergence", "Auto"},
                                  {"mesh_layer_windows", "Auto"},
                                  {"no_async_pipelines", "false"},
                                  {"no_mesh_layer_block", "false"},
                                  {"no_mesh_outputs_at_entry", "false"},
                                  {"no_native_half_rte", "false"},
                                  {"no_quad_helper_reads", "false"},
                                  {"no_required_lane_widths", "false"},
                                  {"no_selection_feedback", "false"},
                                  {"no_shader_simplification", "false"},
                                  {"no_subgroup_scope_fences", "false"},
                                  {"no_wave32_lane_groups", "false"},
                                  {"occlusion_queries", "true"},
                                  {"recording_thread", "true"},
                                  {"shader_simplification", "Full"},
                                  {"skip_overwritten_textures", "false"}};
  return values;
}

// The settings added since v0.1.26, with their defaults. A settings file of an
// earlier launcher lacks them and gets the defaults.
const QVariantMap &AddedDefaults() {
  static const QVariantMap values{{"skip_pending_draws", "true"}};
  return values;
}

const QVariantMap &CurrentDefaults() {
  static const QVariantMap values = [] {
    auto all = EarlierDefaults();
    all.insert(AddedDefaults());
    return all;
  }();
  return values;
}

// EarlierArgs plus those of the added settings.
QStringList ExpectedArgs(const QVariantMap &values) {
  auto args = EarlierArgs(values);
  if (values.value("skip_pending_draws").toString() != QStringLiteral("true")) {
    args << QStringLiteral("--no-skip-pending-draws");
  }
  return args;
}

} // namespace

TEST(ForkSettingsTest, KeysAndDefaultsAreThoseOfEarlierLaunchers) {
  EXPECT_EQ(ToValues(ForkSettings()), CurrentDefaults());
}

TEST(ForkSettingsTest, ArgumentsAreThoseOfEarlierLaunchers) {
  EXPECT_EQ(CurrentArgs(CurrentDefaults()), ExpectedArgs(CurrentDefaults()));

  const auto others = OtherValues();
  ASSERT_GE(others.size(), 24u);
  for (const auto &[key, value] : others) {
    auto values = CurrentDefaults();
    values.insert(key, value);
    EXPECT_NE(CurrentArgs(values), ExpectedArgs(CurrentDefaults()))
        << key.toStdString() << " passes nothing";
    EXPECT_EQ(CurrentArgs(values), ExpectedArgs(values))
        << key.toStdString() << "=" << value.toStdString();
  }

  std::mt19937 random(1);
  for (int i = 0; i < 500; i++) {
    auto values = CurrentDefaults();
    for (const auto &[key, value] : others) {
      if (random() % 2 != 0) {
        values.insert(key, value);
      }
    }
    ASSERT_EQ(ToValues(FromValues(values)), values);
    ASSERT_EQ(CurrentArgs(values), ExpectedArgs(values)) << i;
  }
}

// Upstream options this fork's emulator refuses or this fork replaces never
// reach the command line, whatever an old settings file holds.
TEST(ForkSettingsTest, ReplacedUpstreamOptionsAreTakenOut) {
  QStringList args{"--occlusion-queries", "--fullscreen", "--shader-cache",
                   "--redzone", "--rd"};
  ForkSettings::AddArgs(args, Configuration());
  EXPECT_EQ(args, (QStringList{"--fullscreen", "--rd"} +
                   ExpectedArgs(CurrentDefaults())));
}

TEST(ForkSettingsTest, AnUnknownChoiceReadsAsTheDefault) {
  const auto values = ToValues(FromValues({{"maximal_reconvergence", "Maybe"},
                                           {"in_place_readbacks", 7},
                                           {"shader_simplification", ""},
                                           {"mesh_layer_windows", "x"}}));
  EXPECT_EQ(values, CurrentDefaults());
}

// Settings from before the three-way choice stored a checkbox.
TEST(ForkSettingsTest, TheEarlierReconvergenceBoxReadsAsOff) {
  using MaximalReconvergence = ForkSettings::MaximalReconvergence;
  EXPECT_EQ(
      FromValues({{"no_maximal_reconvergence", "true"}}).maximal_reconvergence,
      MaximalReconvergence::Off);
  EXPECT_EQ(
      FromValues({{"no_maximal_reconvergence", "false"}}).maximal_reconvergence,
      MaximalReconvergence::Auto);
  EXPECT_EQ(FromValues({{"no_maximal_reconvergence", "true"},
                        {"maximal_reconvergence", "On"}})
                .maximal_reconvergence,
            MaximalReconvergence::On);
}

// Every key of earlier launchers that is no longer used: not read, not written
// back, and accepted in exported settings.
TEST_F(LauncherConfigurationTests, KeysNoLongerUsedAreIgnored) {
  for (const char *key :
       {"occlusion_queries_enabled", "vulkan_recording_thread",
        "narrow_readbacks", "guest_thread_readbacks", "shader_cache_enabled",
        "red_zone_protection_enabled"}) {
    const auto expected = Configuration().GameSettings();
    for (const char *value : {"false", "true"}) {
      const auto read = ReadSection({{QLatin1String(key), value}});
      EXPECT_EQ(read, expected) << key;
      EXPECT_FALSE(read.contains(QLatin1String(key))) << key;

      Configuration imported;
      QString error;
      EXPECT_TRUE(imported.SetGameSettings(
          QJsonObject{{QLatin1String(key), QLatin1String(value)}}, error))
          << key << ": " << error.toStdString();
      EXPECT_EQ(imported.GameSettings(), expected) << key;
    }
  }
}

TEST_F(LauncherConfigurationTests, ExportedSettingsLoadAgain) {
  Configuration exported;
  auto values = CurrentDefaults();
  for (const auto &[key, value] : OtherValues()) {
    values.insert(key, value);
  }
  exported.fork = FromValues(values);
  exported.flush_draws = 4;

  Configuration imported;
  QString error;
  ASSERT_TRUE(imported.SetGameSettings(
      QJsonObject::fromVariantMap(exported.GameSettings()), error))
      << error.toStdString();
  EXPECT_EQ(imported.GameSettings(), exported.GameSettings());
  EXPECT_EQ(ToValues(imported.fork), values);

  EXPECT_FALSE(Configuration().SetGameSettings(
      QJsonObject{{"shader_simplification", "Some"}}, error));
  EXPECT_FALSE(Configuration().SetGameSettings(
      QJsonObject{{"no_such_setting", "true"}}, error));
}

// A settings file written by the v0.1.26 launcher, with every choice of this
// fork changed in the global settings and a few in a game's own: loading and
// saving it changes nothing.
TEST(ForkSettingsTest, ASettingsFileOfV0126StaysAsItIs) {
  QTemporaryDir dir;
  ASSERT_TRUE(dir.isValid());
  const QString ini = dir.filePath(QStringLiteral("Kyty.ini"));
  ASSERT_TRUE(QFile::copy(QStringLiteral(KYTY_LAUNCHER_TEST_INI), ini));
  QFile::setPermissions(ini, QFile::ReadOwner | QFile::WriteOwner);

  // The file itself: section and line, in any order.
  const auto contents = [&ini] {
    QVariantMap all;
    QFile file(ini);
    EXPECT_TRUE(file.open(QIODevice::ReadOnly | QIODevice::Text));
    QString section;
    for (const auto &line : QString::fromUtf8(file.readAll()).split('\n')) {
      if (line.startsWith('[')) {
        section = line.mid(1, line.size() - 2) + '/';
      } else if (!line.isEmpty()) {
        all.insert(section + line.section('=', 0, 0), line.section('=', 1));
      }
    }
    return all;
  };
  const auto before = contents();
  int changed = 0;
  for (auto it = EarlierDefaults().constBegin();
       it != EarlierDefaults().constEnd(); ++it) {
    const auto key = QStringLiteral("GlobalConfiguration/") + it.key();
    ASSERT_TRUE(before.contains(key)) << key.toStdString();
    changed += before.value(key).toString() != it.value().toString() ? 1 : 0;
  }
  ASSERT_EQ(changed, EarlierDefaults().size());

  Configuration global;
  Configuration game;
  {
    // The launcher's own steps: read both, wipe the sections, write them.
    QSettings s(ini, QSettings::IniFormat);
    s.beginGroup("GlobalConfiguration");
    global.ReadSettings(&s);
    global.controller.ReadSettings(&s);
    s.endGroup();
    ASSERT_EQ(s.beginReadArray("GameConfigurations"), 1);
    s.setArrayIndex(0);
    game.ReadSettings(&s);
    s.endArray();

    s.remove("GlobalConfiguration");
    s.beginGroup("GlobalConfiguration");
    global.WriteSettings(&s);
    global.controller.WriteSettings(&s);
    s.endGroup();
    s.remove("GameConfigurations");
    s.beginWriteArray("GameConfigurations");
    s.setArrayIndex(0);
    game.WriteSettings(&s);
    s.endArray();
  }
  auto after = contents();
  for (auto it = AddedDefaults().constBegin(); it != AddedDefaults().constEnd();
       ++it) {
    for (const auto *section :
         {"GlobalConfiguration/", "GameConfigurations/1\\"}) {
      const auto key = QLatin1String(section) + it.key();
      EXPECT_FALSE(before.contains(key));
      EXPECT_EQ(after.take(key).toString(), it.value().toString())
          << key.toStdString();
    }
  }
  EXPECT_EQ(after.keys(), before.keys());
  for (auto it = before.constBegin(); it != before.constEnd(); ++it) {
    EXPECT_EQ(after.value(it.key()).toString(), it.value().toString())
        << it.key().toStdString();
  }

  // The copies the launcher starts a game with.
  Configuration started;
  started.CopyEmulatorSettingsFrom(game);
  EXPECT_EQ(ToValues(started.fork), ToValues(game.fork));
  EXPECT_NE(ToValues(started.fork), CurrentDefaults());
}

namespace {

// The boxes of upstream's dialog that the page replaces, and one it must leave.
struct DialogTabs {
  QTabWidget tabs;
  std::vector<QCheckBox *> replaced;
  QCheckBox *kept = nullptr;

  DialogTabs() {
    auto *general = new QWidget;
    tabs.addTab(general, "General");
    tabs.addTab(new QWidget, "Debug");
    for (const char *name :
         {"checkBox_occlusion_queries", "checkBox_shader_cache",
          "checkBox_red_zone_protection"}) {
      auto *box = new QCheckBox(general);
      box->setObjectName(QLatin1String(name));
      replaced.push_back(box);
    }
    kept = new QCheckBox(general);
    kept->setObjectName("checkBox_native_rt");
  }
};

} // namespace

TEST(ForkSettingsPageTest, ThePageHoldsEverySetting) {
  DialogTabs dialog;
  ForkSettingsPage page(&dialog.tabs);

  page.Load(ForkSettings());
  ForkSettings stored = FromValues({{"lazy_bda_sync", "false"}});
  page.Store(stored);
  EXPECT_EQ(ToValues(stored), CurrentDefaults());

  for (const auto &[key, value] : OtherValues()) {
    auto values = CurrentDefaults();
    values.insert(key, value);
    page.Load(FromValues(values));
    ForkSettings read;
    page.Store(read);
    EXPECT_EQ(ToValues(read), values) << key.toStdString();
  }

  // Each control changes the setting it is named after.
  for (const auto &[key, value] : OtherValues()) {
    page.Load(ForkSettings());
    if (auto *box = page.findChild<QCheckBox *>("checkBox_" + key)) {
      box->toggle();
    } else {
      auto *combo = page.findChild<QComboBox *>("comboBox_" + key);
      ASSERT_NE(combo, nullptr) << key.toStdString();
      EXPECT_GE(combo->findText(value), 0);
      combo->setCurrentText(value);
    }
    ForkSettings read;
    page.Store(read);
    auto values = CurrentDefaults();
    values.insert(key, value);
    EXPECT_EQ(ToValues(read), values) << key.toStdString();
  }
}

TEST(ForkSettingsPageTest, ReplacedUpstreamBoxesAreHidden) {
  DialogTabs dialog;
  auto *page = new ForkSettingsPage(&dialog.tabs);
  EXPECT_EQ(dialog.tabs.count(), 3);
  EXPECT_EQ(dialog.tabs.indexOf(page), 1);
  EXPECT_EQ(dialog.tabs.currentIndex(), 0);
  for (const auto *box : dialog.replaced) {
    EXPECT_TRUE(box->isHidden()) << box->objectName().toStdString();
  }
  EXPECT_FALSE(dialog.kept->isHidden());
}

// Where the settings live: the launcher uses a Kyty.ini in its directory, which
// the marker asks for.
TEST(ForkSettingsLocationTest, WithoutTheMarkerNothingIsCreated) {
  QTemporaryDir dir;
  ASSERT_TRUE(dir.isValid());
  ForkSettingsLocation::Prepare(QDir(dir.path()));
  EXPECT_TRUE(
      QDir(dir.path()).isEmpty(QDir::AllEntries | QDir::NoDotAndDotDot));
}

TEST(ForkSettingsLocationTest, TheMarkerCreatesAnEmptySettingsFile) {
  QTemporaryDir dir;
  ASSERT_TRUE(dir.isValid());
  const QDir d(dir.path());
  WriteFile(d.filePath(QStringLiteral("portable.txt")), "portable\n");
  ForkSettingsLocation::Prepare(d);
  const QFileInfo ini(d.filePath(QStringLiteral("Kyty.ini")));
  ASSERT_TRUE(ini.exists());
  EXPECT_EQ(ini.size(), 0);
}

TEST(ForkSettingsLocationTest, AnExistingFileStaysAsItIs) {
  for (const bool marker : {false, true}) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QDir d(dir.path());
    const QString ini = d.filePath(QStringLiteral("Kyty.ini"));
    WriteFile(ini, "[GlobalConfiguration]\r\nprintf_direction=File\r\n");
    if (marker) {
      WriteFile(d.filePath(QStringLiteral("portable.txt")), "x\n");
    }
    const QByteArray before = FileHash(ini);
    ForkSettingsLocation::Prepare(d);
    EXPECT_EQ(FileHash(ini), before) << marker;
  }
}

// A dump's "decrypted" subfolder holds an eboot.bin but is not a game: the game
// folder above it is. Other folders with an eboot.bin stay games.
TEST(LauncherGameFolders, ASubfolderOfAGameIsNotAGame) {
  QTemporaryDir dir;
  ASSERT_TRUE(dir.isValid());
  QDir root(dir.path());
  ASSERT_TRUE(root.mkpath(QStringLiteral("game/sce_sys")));
  ASSERT_TRUE(root.mkpath(QStringLiteral("game/decrypted")));
  ASSERT_TRUE(root.mkpath(QStringLiteral("homebrew")));
  ASSERT_TRUE(root.mkpath(QStringLiteral("game/update/sce_sys")));
  WriteFile(root.filePath(QStringLiteral("game/eboot.bin")), "elf");
  WriteFile(root.filePath(QStringLiteral("game/sce_sys/param.json")), "{}");
  WriteFile(root.filePath(QStringLiteral("game/decrypted/eboot.bin")), "elf");
  WriteFile(root.filePath(QStringLiteral("homebrew/eboot.bin")), "elf");
  WriteFile(root.filePath(QStringLiteral("game/update/eboot.bin")), "elf");
  WriteFile(root.filePath(QStringLiteral("game/update/sce_sys/param.json")),
            "{}");

  EXPECT_TRUE(ForkGameFolders::IsSubfolderOfGame(
      root.filePath(QStringLiteral("game/decrypted"))));
  EXPECT_FALSE(ForkGameFolders::IsSubfolderOfGame(
      root.filePath(QStringLiteral("game"))));
  EXPECT_FALSE(ForkGameFolders::IsSubfolderOfGame(
      root.filePath(QStringLiteral("homebrew"))));
  EXPECT_FALSE(ForkGameFolders::IsSubfolderOfGame(
      root.filePath(QStringLiteral("game/update"))));

  // Without the game's eboot.bin the folder above is no game either.
  ASSERT_TRUE(QFile::remove(root.filePath(QStringLiteral("game/eboot.bin"))));
  EXPECT_FALSE(ForkGameFolders::IsSubfolderOfGame(
      root.filePath(QStringLiteral("game/decrypted"))));
}

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  // Widgets without a display.
  qputenv("QT_QPA_PLATFORM", "offscreen");
  QCoreApplication::addLibraryPath(QStringLiteral(KYTY_QT_PLUGINS));
  const QApplication application(argc, argv);
  return RUN_ALL_TESTS();
}
