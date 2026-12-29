#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_

#include "common/abi.h"
#include "common/common.h"

#include <filesystem>

namespace Libs::Graphics {

class Presenter;

[[nodiscard]] Presenter& WindowInit(uint32_t width, uint32_t height);
void                     WindowRun();
// Returns once the pipelines the renderer started to build at the boot are ready, or the player
// starts the game early; the builds then go on in the background. For the thread that starts the
// guest, while WindowRun serves the window. --no-shader-build-wait turns it off.
void WindowWaitForShaders();
// --precompile-only: builds the recorded pipelines into the driver cache and saves it. Returns
// the process exit code: 0 done, 1 the driver cache was not written, 2 the window was closed.
[[nodiscard]] int WindowPrecompilePipelines();
// --export-pipeline-list: whether the list was written.
[[nodiscard]] bool WindowExportPipelineList(const std::filesystem::path& path);
void               WindowShutdown();

// Nits of the display showing the game window; the defaults apply when the host reports none.
struct DisplayLuminance {
	float max_full_frame = 80.0f;
	float max            = 1000.0f;
	float min            = 0.0f;
};

[[nodiscard]] DisplayLuminance WindowGetDisplayLuminance();

} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_WINDOW_H_ */
