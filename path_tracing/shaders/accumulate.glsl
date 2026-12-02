#[compute]
#version 450

// =============================================================================
// accumulate.glsl - merges the samples of the current frame into the history.
//   mode 0 (reset):        history = frame
//   mode 1 (progressive):  history += frame (static camera; exact running sum,
//                          converges to the true per-pixel expectation)
//   mode 2 (temporal):     history is reprojected from the previous frame
//                          using the previous view-projection matrix and
//                          validated with depth/normal tests (SVGF-style
//                          temporal accumulation, Schied et al. 2017); the
//                          history length is clamped to filter_params.w.
// Also writes normalized guide buffers (normal+depth, albedo) for denoising
// and for the next frame's reprojection.
// =============================================================================

#include "include/common.glslinc"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 1, rgba32f) uniform restrict readonly image2D frame_color;
layout(set = 0, binding = 2, rgba32f) uniform restrict readonly image2D frame_nd;
layout(set = 0, binding = 3, rgba16f) uniform restrict readonly image2D frame_albedo;
layout(set = 0, binding = 4, rgba32f) uniform restrict readonly image2D prev_nd; //     normalized, previous frame
layout(set = 0, binding = 5, rgba32f) uniform restrict readonly image2D prev_accum; //  rgb sum, a = sum lum^2
layout(set = 0, binding = 6, r32f) uniform restrict readonly image2D prev_count;
layout(set = 0, binding = 7, rgba32f) uniform restrict writeonly image2D out_nd;
layout(set = 0, binding = 8, rgba16f) uniform restrict writeonly image2D out_albedo; // left untouched for converged pixels
layout(set = 0, binding = 9, rgba32f) uniform restrict writeonly image2D out_accum;
layout(set = 0, binding = 10, r32f) uniform restrict writeonly image2D out_count;

layout(push_constant, std430) uniform PushConstants {
	float frame_samples; // samples traced this frame (per pixel)
	uint mode;
	uint pad0;
	uint pad1;
}
pc;

bool tap_valid(ivec2 q, ivec2 size, bool sky, float expected_depth, vec3 n) {
	if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) {
		return false;
	}
	if (imageLoad(prev_count, q).r <= 0.0) {
		return false;
	}
	vec4 pnd = imageLoad(prev_nd, q);
	if (sky) {
		return pnd.w <= 0.0;
	}
	if (pnd.w <= 0.0) {
		return false;
	}
	if (abs(pnd.w - expected_depth) > 0.1 * expected_depth) {
		return false;
	}
	return dot(pnd.xyz, n) > 0.9;
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	ivec2 size = ivec2(fp.resolution.xy);
	if (px.x >= size.x || px.y >= size.y) {
		return;
	}
	// Samples actually traced for this pixel this frame (frame_albedo.a counts
	// them): 0 for pixels skipped by adaptive sampling.
	vec4 fal_raw = imageLoad(frame_albedo, px);
	float frame_n = fal_raw.a;
	float inv_spp = 1.0 / max(frame_n, 1.0);
	vec4 fc = imageLoad(frame_color, px);
	vec4 fnd = imageLoad(frame_nd, px) * inv_spp;
	vec4 fal = fal_raw * inv_spp;
	vec3 n = dot(fnd.xyz, fnd.xyz) > 1e-12 ? normalize(fnd.xyz) : vec3(0.0);
	float depth = fnd.w;
	if (frame_n > 0.0) {
		imageStore(out_nd, px, vec4(n, depth));
		imageStore(out_albedo, px, vec4(fal.rgb, 1.0));
	} else {
		imageStore(out_nd, px, imageLoad(prev_nd, px)); // keep the guide buffers of a converged pixel
	}

	vec4 acc = fc;
	float cnt = frame_n;

	if (pc.mode == 1u) {
		acc += imageLoad(prev_accum, px);
		cnt += imageLoad(prev_count, px).r;
	} else if (pc.mode == 2u) {
		vec3 p_near;
		vec3 p_far;
		vec2 center = vec2(px) + 0.5;
		camera_ray_points(center, p_near, p_far);
		bool ortho = (fp.frame_info.z & FLAG_ORTHOGONAL) != 0u;
		vec3 origin = ortho ? p_near : fp.cam_pos.xyz;
		vec3 dir = normalize(p_far - origin);
		bool sky = depth <= 0.0;
		vec4 clip;
		vec3 wp = origin + dir * depth;
		if (sky) {
			clip = fp.prev_view_proj * vec4(dir, 0.0);
		} else {
			clip = fp.prev_view_proj * vec4(wp, 1.0);
		}
		float expected = sky ? 0.0 : distance(wp, fp.prev_cam_pos.xyz);
		if (clip.w > 0.0) {
			vec2 ndc = clip.xy / clip.w;
			vec2 ppos = vec2((ndc.x * 0.5 + 0.5) * fp.resolution.x, (0.5 - ndc.y * 0.5) * fp.resolution.y) - 0.5;
			ivec2 base = ivec2(floor(ppos));
			vec2 f = ppos - vec2(base);
			vec4 hist = vec4(0.0);
			float hist_cnt = 0.0;
			float wsum = 0.0;
			for (int j = 0; j < 2; j++) {
				for (int i = 0; i < 2; i++) {
					ivec2 q = base + ivec2(i, j);
					float w = (i == 0 ? 1.0 - f.x : f.x) * (j == 0 ? 1.0 - f.y : f.y);
					if (w > 0.0 && tap_valid(q, size, sky, expected, n)) {
						float c = imageLoad(prev_count, q).r;
						hist += w * imageLoad(prev_accum, q) / c; // per-sample means
						hist_cnt += w * c;
						wsum += w;
					}
				}
			}
			if (wsum > 1e-3) {
				hist /= wsum;
				hist_cnt = min(hist_cnt / wsum, fp.filter_params.w);
				acc += hist * hist_cnt;
				cnt += hist_cnt;
			}
		}
	}
	imageStore(out_accum, px, acc);
	imageStore(out_count, px, vec4(cnt, 0.0, 0.0, 0.0));
}
