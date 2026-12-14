// Reading launcher settings: keys a section does not hold take their defaults.
#include "configuration.h"
#include "gameContent.h"
#include "settingsLocation.h"

#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonObject>
#include <QSettings>
#include <QTemporaryDir>

#include <gtest/gtest.h>

#include <memory>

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
  EXPECT_TRUE(configuration.game_thread_readbacks);
  EXPECT_EQ(configuration.flush_draws, 8);

  EXPECT_TRUE(configuration.SetGameSettings(
      QJsonObject{
          {QStringLiteral("game_thread_readbacks"), QStringLiteral("false")}},
      error))
      << error.toStdString();
  EXPECT_FALSE(configuration.game_thread_readbacks);
}

TEST_F(LauncherConfigurationTests, StoredValuesReadBackUnchanged) {
  Configuration written;
  written.present_mode = Configuration::PresentMode::Immediate;
  written.printf_direction = Configuration::LogDirection::File;
  written.printf_output_file = QStringLiteral("game.log");
  written.shader_log_folder = QStringLiteral("shaders");
  written.pssr_upscaler = Configuration::PssrUpscaler::FSR;
  written.in_place_readbacks = Configuration::InPlaceReadbacks::Off;
  written.maximal_reconvergence = Configuration::MaximalReconvergence::On;
  written.flush_draws = 16;
  written.trophy_duration_seconds = 9;
  written.occlusion_queries = false;
  written.recording_thread = false;
  written.game_thread_readbacks = false;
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

// Where the settings live: a Kyty.ini in the directory, else a portable one
// created there when the marker asks for it, else the shared file.
TEST(LauncherSettingsLocation, ChoiceFollowsTheFilesInTheDirectory) {
  using SettingsLocation::Choice;
  EXPECT_EQ(SettingsLocation::Choose(false, false), Choice::Shared);
  EXPECT_EQ(SettingsLocation::Choose(false, true), Choice::Portable);
  EXPECT_EQ(SettingsLocation::Choose(true, false), Choice::Portable);
  EXPECT_EQ(SettingsLocation::Choose(true, true), Choice::Portable);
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

} // namespace

TEST(LauncherSettingsLocation, NeitherFileMeansTheSharedFile) {
  QTemporaryDir dir;
  ASSERT_TRUE(dir.isValid());
  EXPECT_TRUE(SettingsLocation::PortableFile(QDir(dir.path())).isEmpty());
}

TEST(LauncherSettingsLocation, TheMarkerCreatesAPortableFileOnTheFirstSave) {
  QTemporaryDir dir;
  ASSERT_TRUE(dir.isValid());
  const QDir d(dir.path());
  const QString ini = d.absoluteFilePath(QStringLiteral("Kyty.ini"));
  WriteFile(d.absoluteFilePath(QStringLiteral("portable.txt")), "portable\n");

  // Asserted first: a wrong choice must not write the shared settings file.
  ASSERT_EQ(SettingsLocation::PortableFile(d), ini);
  {
    auto s = SettingsLocation::Open(d);
    ASSERT_EQ(QFileInfo(s->fileName()), QFileInfo(ini));
    EXPECT_FALSE(QFileInfo::exists(ini));
    s->setValue(QStringLiteral("Launcher/grid_view"), true);
  }
  ASSERT_TRUE(QFileInfo::exists(ini));
  auto s = SettingsLocation::Open(d);
  EXPECT_TRUE(s->value(QStringLiteral("Launcher/grid_view")).toBool());
}

TEST(LauncherSettingsLocation, AnExistingFileIsUsedAndOnlyReadOnOpen) {
  for (const bool marker : {false, true}) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QDir d(dir.path());
    const QString ini = d.absoluteFilePath(QStringLiteral("Kyty.ini"));
    WriteFile(ini, "[GlobalConfiguration]\r\nprintf_direction=File\r\n");
    if (marker) {
      WriteFile(d.absoluteFilePath(QStringLiteral("portable.txt")), "x\n");
    }
    const QByteArray before = FileHash(ini);

    EXPECT_EQ(SettingsLocation::PortableFile(d), ini) << marker;
    {
      auto s = SettingsLocation::Open(d);
      EXPECT_EQ(s->value(QStringLiteral("GlobalConfiguration/printf_direction"))
                    .toString(),
                QStringLiteral("File"))
          << marker;
    }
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

  EXPECT_TRUE(GameContent::IsSubfolderOfGame(
      root.filePath(QStringLiteral("game/decrypted"))));
  EXPECT_FALSE(
      GameContent::IsSubfolderOfGame(root.filePath(QStringLiteral("game"))));
  EXPECT_FALSE(GameContent::IsSubfolderOfGame(
      root.filePath(QStringLiteral("homebrew"))));
  EXPECT_FALSE(GameContent::IsSubfolderOfGame(
      root.filePath(QStringLiteral("game/update"))));

  // Without the game's eboot.bin the folder above is no game either.
  ASSERT_TRUE(QFile::remove(root.filePath(QStringLiteral("game/eboot.bin"))));
  EXPECT_FALSE(GameContent::IsSubfolderOfGame(
      root.filePath(QStringLiteral("game/decrypted"))));
}

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
