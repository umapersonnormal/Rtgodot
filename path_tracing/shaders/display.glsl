#[compute]
#version 450

// =============================================================================
// display.glsl - exposure, tone mapping, sRGB encoding and debug views.
// Writes an RGBA8 storage image that Godot displays through a Texture2DRD.
// Also computes convergence statistics (mean relative standard error of the
// per-pixel estimate) with a workgroup reduction + atomics.
// =============================================================================

#include "include/common.glslinc"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 1, rgba32f) uniform restrict readonly image2D accum;
layout(set = 0, binding = 2, r32f) uniform restrict readonly image2D count;
layout(set = 0, binding = 3, rgba32f) uniform restrict readonly image2D denoised; // demodulated rgb
layout(set = 0, binding = 4, rgba32f) uniform restrict readonly image2D guide_nd;
layout(set = 0, binding = 5, rgba16f) uniform restrict readonly image2D guide_albedo;
layout(set = 0, binding = 6, rgba8) uniform restrict writeonly image2D out_image;
layout(set = 0, binding = 7, std430) restrict buffer StatsBuffer {
	uint stats[]; // 0: sum over workgroups of (mean relative error * 1000), 1: converged pixels, 2: active workgroups
};

layout(push_constant, std430) uniform PushConstants {
	uint use_denoised;
	uint compute_stats;
	float converged_threshold; // relative standard error considered converged
	float denoise_blend; //       0 = raw estimate, 1 = fully denoised
}
pc;

// Stephen Hill's ACES fit (BakingLab, MIT license), sRGB -> ACES -> RRT+ODT -> sRGB.
vec3 aces_fitted(vec3 v) {
	const mat3 aces_in = mat3(0.59719, 0.35458, 0.04823, 0.07600, 0.90834, 0.01566, 0.02840, 0.13383, 0.83777);
	const mat3 aces_out = mat3(1.60475, -0.53108, -0.07367, -0.10208, 1.10813, -0.00605, -0.00327, -0.07276, 1.07602);
	v = v * aces_in; // matrices written row-major as in the reference, hence v * M
	vec3 a = v * (v + 0.0245786) - 0.000090537;
	vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
	v = a / b;
	return clamp(v * aces_out, 0.0, 1.0);
}

vec3 tonemap(vec3 c) {
	uint mode = fp.view_params.y;
	if (mode == 1u) {
		return c / (1.0 + luminance(c)); // luminance Reinhard
	}
	if (mode == 2u) {
		return aces_fitted(c);
	}
	return clamp(c, 0.0, 1.0); // linear (clipped)
}

vec3 heat(float t) {
	t = clamp(t, 0.0, 1.0);
	return clamp(vec3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), 0.0, 1.0);
}

shared float s_err[64];
shared uint s_conv[64];
shared uint s_valid[64];

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	ivec2 size = ivec2(fp.resolution.xy);
	uint lid = gl_LocalInvocationIndex;
	bool inside = px.x < size.x && px.y < size.y;
	float rel_err = 0.0;
	uint converged = 0u;
	if (inside) {
		vec4 a = imageLoad(accum, px);
		float n = max(imageLoad(count, px).r, 1.0);
		vec3 mean = a.rgb / n;
		float lum = luminance(mean);
		float var = max(0.0, a.a / n - lum * lum) / n;
		rel_err = sqrt(var) / max(lum, 1e-3);
		rel_err = min(rel_err, 10.0);
		converged = rel_err < pc.converged_threshold ? 1u : 0u;

		vec3 color = mean;
		vec3 albedo = imageLoad(guide_albedo, px).rgb;
		if (pc.use_denoised != 0u) {
			vec3 dn = imageLoad(denoised, px).rgb * max(albedo, vec3(0.01));
			color = mix(mean, dn, clamp(pc.denoise_blend, 0.0, 1.0));
		}
		vec3 outc;
		uint view = fp.view_params.x;
		vec4 nd = imageLoad(guide_nd, px);
		if (view == 1u) {
			outc = linear_to_srgb(albedo);
		} else if (view == 2u) {
			outc = nd.xyz * 0.5 + 0.5;
		} else if (view == 3u) {
			outc = vec3(nd.w > 0.0 ? 1.0 / (1.0 + 0.1 * nd.w) : 0.0);
		} else if (view == 4u) {
			outc = heat(rel_err * 5.0); // relative standard error, red = 20 %
		} else if (view == 5u) {
			outc = heat(log2(n) / 12.0); // samples per pixel (log scale, red = 4096)
		} else {
			outc = linear_to_srgb(tonemap(color * fp.light_params.w));
		}
		imageStore(out_image, px, vec4(outc, 1.0));
	}

	if (pc.compute_stats != 0u) {
		s_err[lid] = inside ? rel_err : 0.0;
		s_conv[lid] = converged;
		s_valid[lid] = inside ? 1u : 0u;
		barrier();
		for (uint s = 32u; s > 0u; s >>= 1u) {
			if (lid < s) {
				s_err[lid] += s_err[lid + s];
				s_conv[lid] += s_conv[lid + s];
				s_valid[lid] += s_valid[lid + s];
			}
			barrier();
		}
		if (lid == 0u && s_valid[0] > 0u) {
			atomicAdd(stats[0], uint(1000.0 * s_err[0] / float(s_valid[0])));
			atomicAdd(stats[1], s_conv[0]);
			atomicAdd(stats[2], 1u);
		}
	}
}
