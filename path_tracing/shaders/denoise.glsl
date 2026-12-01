#[compute]
#version 450

// =============================================================================
// denoise.glsl - edge-avoiding A-Trous wavelet filter guided by variance.
//   Dammertz et al. 2010, "Edge-Avoiding A-Trous Wavelet Transform for fast
//   Global Illumination Filtering" (HPG) and Schied et al. 2017,
//   "Spatiotemporal Variance-Guided Filtering" (SVGF, HPG).
// The filter operates on DEMODULATED radiance (radiance / guide albedo) so that
// texture and albedo detail are preserved; display.glsl re-modulates.
// The luminance edge-stopping function uses the per-pixel variance of the
// Monte Carlo estimate (sample variance / sample count), so the filter
// automatically weakens as the image converges: denoising never replaces the
// light transport solution, it only reduces the residual noise.
//   mode 0: prepare (accumulated history -> demodulated color + variance)
//   mode 1: one A-Trous iteration with step size `step`
// =============================================================================

#include "include/common.glslinc"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 1, rgba32f) uniform restrict readonly image2D accum; // rgb sum, a = sum lum^2
layout(set = 0, binding = 2, r32f) uniform restrict readonly image2D count;
layout(set = 0, binding = 3, rgba32f) uniform restrict readonly image2D guide_nd; // normal, depth
layout(set = 0, binding = 4, rgba16f) uniform restrict readonly image2D guide_albedo;
layout(set = 0, binding = 5, rgba32f) uniform restrict readonly image2D src; //   demodulated rgb, a = variance
layout(set = 0, binding = 6, rgba32f) uniform restrict writeonly image2D dst;

layout(push_constant, std430) uniform PushConstants {
	uint mode;
	int step;
	uint pad0;
	uint pad1;
}
pc;

vec3 demod_albedo(ivec2 p) {
	return max(imageLoad(guide_albedo, p).rgb, vec3(0.01));
}

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	ivec2 size = ivec2(fp.resolution.xy);
	if (px.x >= size.x || px.y >= size.y) {
		return;
	}

	if (pc.mode == 0u) {
		vec4 a = imageLoad(accum, px);
		float n = max(imageLoad(count, px).r, 1.0);
		vec3 mean = a.rgb / n;
		float lum_mean = luminance(mean);
		float m2 = a.a / n;
		// Variance of the mean estimator = sample variance / N.
		float var = max(0.0, m2 - lum_mean * lum_mean) / n;
		vec3 alb = demod_albedo(px);
		float la = max(luminance(alb), 0.01);
		imageStore(dst, px, vec4(mean / alb, var / (la * la)));
		return;
	}

	const float kernel[3] = float[3](3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0);
	vec4 center = imageLoad(src, px);
	vec4 cnd = imageLoad(guide_nd, px);
	float c_lum = luminance(center.rgb);

	// 3x3 Gaussian prefilter of the variance (SVGF section 4.4).
	float var_blur = 0.0;
	{
		const float g[2] = float[2](1.0 / 4.0, 1.0 / 8.0);
		float gw = 0.0;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				ivec2 q = clamp(px + ivec2(x, y), ivec2(0), size - 1);
				float k = g[abs(x)] * g[abs(y)];
				var_blur += k * imageLoad(src, q).a;
				gw += k;
			}
		}
		var_blur /= gw;
	}

	float sigma_l = max(fp.filter_params.x, 1e-4);
	float sigma_n = fp.filter_params.y;
	float sigma_z = fp.filter_params.z;
	float l_denom = sigma_l * sqrt(max(var_blur, 0.0)) + 1e-6;

	// Screen-space depth gradient for the depth edge-stopping function.
	float zx = imageLoad(guide_nd, clamp(px + ivec2(1, 0), ivec2(0), size - 1)).w - cnd.w;
	float zy = imageLoad(guide_nd, clamp(px + ivec2(0, 1), ivec2(0), size - 1)).w - cnd.w;
	float zgrad = max(abs(zx), abs(zy));
	bool c_sky = cnd.w <= 0.0;

	vec3 sum = vec3(0.0);
	float var_sum = 0.0;
	float wsum = 0.0;
	for (int y = -2; y <= 2; y++) {
		for (int x = -2; x <= 2; x++) {
			ivec2 q = px + ivec2(x, y) * pc.step;
			if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) {
				continue;
			}
			vec4 s = imageLoad(src, q);
			vec4 qnd = imageLoad(guide_nd, q);
			float h = kernel[abs(x)] * kernel[abs(y)];
			float w;
			if (x == 0 && y == 0) {
				w = 1.0;
			} else {
				bool q_sky = qnd.w <= 0.0;
				if (q_sky != c_sky) {
					continue;
				}
				float wn = c_sky ? 1.0 : pow(max(0.0, dot(cnd.xyz, qnd.xyz)), sigma_n);
				float dist = length(vec2(x, y)) * float(pc.step);
				float wz = c_sky ? 1.0 : exp(-abs(cnd.w - qnd.w) / (sigma_z * zgrad * dist + 1e-3 * max(cnd.w, 1e-3)));
				float wl = exp(-abs(c_lum - luminance(s.rgb)) / l_denom);
				w = wn * wz * wl;
			}
			float k = h * w;
			sum += k * s.rgb;
			var_sum += k * k * s.a;
			wsum += k;
		}
	}
	vec3 outc = sum / max(wsum, 1e-12);
	float outv = var_sum / max(wsum * wsum, 1e-12);
	imageStore(dst, px, vec4(outc, outv));
}
