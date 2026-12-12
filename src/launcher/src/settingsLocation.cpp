#include "settingsLocation.h"

#include <QFileInfo>

namespace SettingsLocation {

constexpr char OrgName[] = "Kyty";
constexpr char AppName[] = "Kyty";

QString PortableFile(const QDir& dir) {
	const QString file   = dir.absoluteFilePath(QLatin1String(FileName));
	const QString marker = dir.absoluteFilePath(QLatin1String(MarkerName));
	if (Choose(QFileInfo::exists(file), QFileInfo::exists(marker)) == Choice::Portable) {
		return file;
	}
	return {};
}

std::unique_ptr<QSettings> Open(const QDir& dir) {
	const QString file = PortableFile(dir);
	if (!file.isEmpty()) {
		return std::make_unique<QSettings>(file, QSettings::IniFormat);
	}
#ifdef __linux__
	return std::make_unique<QSettings>(QSettings::IniFormat, QSettings::UserScope, OrgName,
	                                   AppName);
#else
	return std::make_unique<QSettings>(QSettings::IniFormat, QSettings::SystemScope, OrgName,
	                                   AppName);
#endif
}

} // namespace SettingsLocation
