#include "forkSettingsLocation.h"

#include <QFile>
#include <QIODevice>

namespace ForkSettingsLocation {

void Prepare(const QDir& dir) {
	if (dir.exists(QLatin1String(MarkerName))) {
		// NewOnly fails on an existing file, which keeps its settings.
		QFile(dir.filePath(QLatin1String(FileName)))
		    .open(QIODevice::WriteOnly | QIODevice::NewOnly);
	}
}

} // namespace ForkSettingsLocation
