#[compute]
#version 450

// =============================================================================
// adaptive.glsl - adaptive sampling ("noise threshold", as in Blender Cycles).
// Marks which pixels still need samples: a pixel keeps sampling until it has
// at least `min_samples` AND the relative standard error of its estimate
// (sqrt(variance of the mean) / mean luminance, from the accumulated moments)
// is below `threshold` for the WHOLE 3x3 neighbourhood. Using the
// neighbourhood maximum guards against pixels that look converged only
// because a rare bright path has not been sampled yet.
// =============================================================================

#include "include/common.glslinc"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 1, rgba32f) uniform restrict readonly image2D accum; // rgb sum, a = sum lum^2
layout(set = 0, binding = 2, r32f) uniform restrict readonly image2D count;
layout(set = 0, binding = 3, r32f) uniform restrict writeonly image2D active_mask;

layout(push_constant, std430) uniform PushConstants {
	float threshold; // 0 = adaptive sampling disabled (every pixel active)
	float min_samples;
	uint pad0;
	uint pad1;
}
pc;

float relative_error(ivec2 p) {
	vec4 a = imageLoad(accum, p);
	float n = imageLoad(count, p).r;
	if (n < pc.min_samples) {
		return 1e30;
	}
	float mean = luminance(a.rgb / n);
	float var_mean = max(0.0, a.a / n - mean * mean) / n;
	return sqrt(var_mean) / max(mean, 1e-3);
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	ivec2 size = ivec2(fp.resolution.xy);
	if (px.x >= size.x || px.y >= size.y) {
		return;
	}
	float is_active = 1.0;
	if (pc.threshold > 0.0) {
		float worst = 0.0;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				worst = max(worst, relative_error(clamp(px + ivec2(x, y), ivec2(0), size - 1)));
			}
		}
		is_active = worst > pc.threshold ? 1.0 : 0.0;
	}
	imageStore(active_mask, px, vec4(is_active, 0.0, 0.0, 0.0));
}
