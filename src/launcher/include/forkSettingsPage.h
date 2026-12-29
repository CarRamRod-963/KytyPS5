#ifndef LAUNCHER_INCLUDE_FORKSETTINGSPAGE_H_
#define LAUNCHER_INCLUDE_FORKSETTINGSPAGE_H_

#include "forkSettings.h"

#include <QObject>
#include <QString>
#include <QWidget>

#include <functional>
#include <vector>

class QFormLayout;
class QTabWidget;
class QVBoxLayout;

// The page of the settings dialog with this fork's settings (ForkSettings), in global settings and
// in a game's own.
class ForkSettingsPage: public QWidget {
	Q_OBJECT

public:
	// Adds the page to the dialog's tabs and hides the upstream boxes it replaces.
	explicit ForkSettingsPage(QTabWidget* tabs);

	void Load(const ForkSettings& settings);
	void Store(ForkSettings& settings) const;

private:
	void AddRows(QVBoxLayout* left, QVBoxLayout* right);
	void AddBox(QFormLayout* rows, bool ForkSettings::* setting, const char* name,
	            const QString& text, const QString& tool_tip);
	template <class T>
	void AddChoice(QFormLayout* rows, T ForkSettings::* setting, const char* name,
	               const QString& text, const QString& tool_tip);

	struct Control {
		std::function<void(const ForkSettings&)> load;
		std::function<void(ForkSettings&)>       store;
	};
	std::vector<Control> m_controls;
};

#endif /* LAUNCHER_INCLUDE_FORKSETTINGSPAGE_H_ */
