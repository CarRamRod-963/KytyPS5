#ifndef LAUNCHER_INCLUDE_FORKSETTINGSLOCATION_H_
#define LAUNCHER_INCLUDE_FORKSETTINGSLOCATION_H_

#include <QDir>

// Portable settings by marker file.
//
// The launcher keeps its settings in a Kyty.ini in its directory where one
// exists, else in the shared file. Packages ship a marker file instead of an
// empty Kyty.ini, so unpacking a newer package over an older one leaves the
// settings in place.
namespace ForkSettingsLocation {

inline constexpr char FileName[]   = "Kyty.ini";
inline constexpr char MarkerName[] = "portable.txt";

// Creates an empty Kyty.ini in a directory that holds the marker and no
// Kyty.ini. Call before the launcher reads its settings.
void Prepare(const QDir& dir);

} // namespace ForkSettingsLocation

#endif /* LAUNCHER_INCLUDE_FORKSETTINGSLOCATION_H_ */
