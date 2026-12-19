#version 450
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_quad : require

// Hand-written GPU test shader (not emitted by the recompiler): which pixels of a covered pixel's
// 2x2 quad a subgroup ballot counts (the recompiler's live-lane and EXEC words are ballots), what
// gl_HelperInvocation reads through a shuffle and through a quad broadcast, and dFdxFine for
// reference.
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 result;

void main() {
	const uvec4 ballot = subgroupBallot(true);
	const uint  quad   = gl_SubgroupInvocationID & ~3u;
	uint        lanes  = 0u;
	for (uint lane = 0u; lane < 4u; lane++) {
		lanes |= subgroupBallotBitExtract(ballot, quad | lane) ? 1u << lane : 0u;
	}
	const uint helper = gl_HelperInvocation ? 1u : 0u;
	result = vec4(float(lanes), float(subgroupShuffle(helper, quad | 1u)),
	              float(subgroupQuadBroadcast(helper, 1u)), dFdxFine(color.x));
}
