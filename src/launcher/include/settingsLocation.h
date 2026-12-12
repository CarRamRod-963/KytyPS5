#ifndef LAUNCHER_INCLUDE_SETTINGSLOCATION_H_
#define LAUNCHER_INCLUDE_SETTINGSLOCATION_H_

#include <QDir>
#include <QSettings>
#include <QString>

#include <memory>

// Where the launcher keeps its settings.
//
// A Kyty.ini in the launcher's directory holds them (portable). Without one, a
// marker file there asks for a portable Kyty.ini, which is created on the first
// save; packages ship the marker instead of an empty Kyty.ini, so unpacking a
// newer package over an older one leaves the settings in place. Without either
// file the settings live in the shared per-user (Linux) or per-machine file.
namespace SettingsLocation {

inline constexpr char FileName[]   = "Kyty.ini";
inline constexpr char MarkerName[] = "portable.txt";

enum class Choice { Portable, Shared };

[[nodiscard]] constexpr Choice Choose(bool settings_file_exists, bool marker_exists) {
	return (settings_file_exists || marker_exists) ? Choice::Portable : Choice::Shared;
}

// The portable settings file of the directory, or an empty string when the
// settings belong in the shared file.
[[nodiscard]] QString PortableFile(const QDir& dir);

// Opens the settings the launcher uses when it runs in the directory.
[[nodiscard]] std::unique_ptr<QSettings> Open(const QDir& dir);

} // namespace SettingsLocation

#endif /* LAUNCHER_INCLUDE_SETTINGSLOCATION_H_ */
