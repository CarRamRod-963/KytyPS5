#ifndef GAME_CONTENT_H
#define GAME_CONTENT_H

#include <QByteArray>
#include <QDir>
#include <QFileInfo>
#include <QString>
#include <QStringList>

#include <cstdint>
#include <filesystem>

namespace GameContent {

inline constexpr uint64_t MaxMetadataSize      = uint64_t {1} << 20u;
inline constexpr uint64_t MaxImageSize         = uint64_t {32} << 20u;

[[nodiscard]] std::filesystem::path ToPath(const QString& path);
[[nodiscard]] QString               FromPath(const std::filesystem::path& path);
[[nodiscard]] bool                  IsArchive(const QString& base);
[[nodiscard]] std::filesystem::path Resolve(const QString& base, const QString& relative);
[[nodiscard]] bool                  FileExists(const QString& base, const QString& relative);
[[nodiscard]] QByteArray            ReadPath(const std::filesystem::path& path, uint64_t max_size);
[[nodiscard]] QByteArray  ReadFile(const QString& base, const QString& relative, uint64_t max_size);
[[nodiscard]] QStringList ListFiles(const QString& base, const QString& relative);

// A folder with an eboot.bin but no sce_sys/param.json inside a folder that is a game (a dump's
// "decrypted" subfolder): not a game of its own, since the game files beside it are missing.
[[nodiscard]] inline bool IsSubfolderOfGame(const QString& directory) {
	const auto param = QStringLiteral("sce_sys/param.json");
	if (QFileInfo::exists(QDir(directory).filePath(param))) {
		return false;
	}
	QDir parent(directory);
	return parent.cdUp() && QFileInfo::exists(parent.filePath(param)) &&
	       QFileInfo::exists(parent.filePath(QStringLiteral("eboot.bin")));
}

} // namespace GameContent

#endif // GAME_CONTENT_H
