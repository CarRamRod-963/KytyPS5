#ifndef LAUNCHER_INCLUDE_FORKGAMEFOLDERS_H_
#define LAUNCHER_INCLUDE_FORKGAMEFOLDERS_H_

#include <QDir>
#include <QString>

namespace ForkGameFolders {

// A folder with an eboot.bin but no sce_sys/param.json inside a folder that is a game (a dump's
// "decrypted" subfolder): not a game of its own, since the game files beside it are missing.
[[nodiscard]] inline bool IsSubfolderOfGame(const QDir& directory) {
	const auto param = QStringLiteral("sce_sys/param.json");
	if (directory.exists(param)) {
		return false;
	}
	QDir parent(directory.absolutePath());
	return parent.cdUp() && parent.exists(param) && parent.exists(QStringLiteral("eboot.bin"));
}

} // namespace ForkGameFolders

#endif /* LAUNCHER_INCLUDE_FORKGAMEFOLDERS_H_ */
