#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_CREATEDSHADERBUILDS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_CREATEDSHADERBUILDS_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineManifest.h"
#include "graphics/shader/shaderProgramSize.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

// Which queued builds the guest is about to need. A title creates its shaders moments before it
// uses them (Saros: about 0.3 s), so a build whose shaders all exist goes before the builds that
// were only recorded. Vulkan-free; the caller serializes access.
class CreatedShaderBuilds {
public:
	struct Build {
		uint64_t key      = 0;
		uint64_t position = 0;

		bool operator==(const Build&) const = default;
	};

	// Registers a queued build and the shaders it needs, by whole binary or by program words.
	// Returns whether the guest created all of them already.
	bool Add(const Build& build, std::span<const ShaderCodeId> shaders) {
		std::vector<ShaderCodeId> missing;
		for (const auto& id: shaders) {
			if (!m_created.contains(id) && std::ranges::find(missing, id) == missing.end()) {
				missing.push_back(id);
			}
		}
		if (missing.empty()) {
			return true;
		}
		const auto index = m_builds.size();
		m_builds.push_back({.build = build, .missing = missing.size()});
		for (const auto& id: missing)
			m_waiting[id].push_back(index);
		return false;
	}

	// The guest created a shader. Returns the builds that waited for nothing else.
	std::vector<Build> OnCreated(std::span<const uint32_t> code) {
		std::vector<Build> ready;
		const auto         program = ShaderProgramWords(code);
		Create(ShaderCodeId::Of(code), ready);
		if (program.size() != code.size()) {
			Create(ShaderCodeId::Of(program), ready);
		}
		return ready;
	}

private:
	struct Waiting {
		Build  build;
		size_t missing = 0;
	};

	void Create(const ShaderCodeId& id, std::vector<Build>& ready) {
		if (!m_created.insert(id).second) {
			return;
		}
		const auto waiting = m_waiting.find(id);
		if (waiting == m_waiting.end()) {
			return;
		}
		for (const auto index: waiting->second) {
			if (--m_builds[index].missing == 0) ready.push_back(m_builds[index].build);
		}
		m_waiting.erase(waiting);
	}

	std::unordered_set<ShaderCodeId, ShaderCodeIdHash>                      m_created;
	std::vector<Waiting>                                                    m_builds;
	std::unordered_map<ShaderCodeId, std::vector<size_t>, ShaderCodeIdHash> m_waiting;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_CREATEDSHADERBUILDS_H_
