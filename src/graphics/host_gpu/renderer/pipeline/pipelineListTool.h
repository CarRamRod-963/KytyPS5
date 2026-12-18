#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELISTTOOL_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELISTTOOL_H_

#include <span>
#include <string>

namespace Libs::Graphics {

// The emulator's --merge-pipeline-lists mode, which needs no game: merges pipeline lists (files)
// and the manifests of pipeline cache folders into one list.
//
//   --merge-pipeline-lists <out> [--title <id>] [--min-sources <n>] <input>...
//
// An input is a list file, a pipeline cache folder (_PipelineCache) or a folder that holds one.
// Every input is untrusted: a refused list or folder is reported and left out. Entries are kept
// once, with the number of inputs that held them; --min-sources drops the entries fewer inputs
// held. Prints a summary; returns the process exit code (0 when a list was written).
int MergePipelineLists(std::span<const std::string> args);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELISTTOOL_H_
