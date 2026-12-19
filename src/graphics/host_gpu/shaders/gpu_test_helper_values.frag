#version 450
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_quad : require

// Hand-written GPU test shader (not emitted by the recompiler): what a covered pixel reads from
// the other pixels of its 2x2 quad through a subgroup shuffle (the form the recompiler emits for
// guest DPP quad_perm in pixel shaders) and through a quad broadcast (helper invocations take part
// in quad operations by the Vulkan spec).
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 result;

void main() {
	const float value = color.x;
	const uint  quad  = gl_SubgroupInvocationID & ~3u;
	result = vec4(subgroupShuffle(value, quad | 1u), subgroupQuadBroadcast(value, 1u),
	              subgroupShuffle(value, quad | 2u), subgroupQuadBroadcast(value, 2u));
}
