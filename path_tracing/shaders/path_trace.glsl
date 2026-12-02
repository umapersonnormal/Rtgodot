#[compute]
#version 450

// =============================================================================
// path_trace.glsl - ray generation + Monte Carlo path tracing.
// One dispatch traces ONE sample per pixel; the CPU issues several dispatches
// per frame (samples per frame) separated by compute_list_add_barrier().
// Results of this frame are summed into the frame_* images; accumulate.glsl
// then merges them into the progressive / temporal history.
// =============================================================================

#include "include/common.glslinc"
#include "include/scene_data.glslinc"
#include "include/sampling.glslinc"
#include "include/intersection.glslinc"
#include "include/bsdf.glslinc"
#include "include/lights.glslinc"
#include "include/integrator.glslinc"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 1, binding = 0, rgba32f) uniform restrict image2D frame_color; //  rgb = sum of radiance, a = sum of luminance^2
layout(set = 1, binding = 1, rgba32f) uniform restrict image2D frame_nd; //     xyz = sum of normals, w = sum of depths
layout(set = 1, binding = 2, rgba16f) uniform restrict image2D frame_albedo; // rgb = sum of guide albedo, a = samples traced this frame
layout(set = 1, binding = 3, r32f) uniform restrict readonly image2D active_mask; // adaptive sampling: 0 = converged, skip

layout(push_constant, std430) uniform PushConstants {
	uint sample_index; //  index of this dispatch inside the frame
	uint sample_count; //  dispatches per frame
	uint pad0;
	uint pad1;
}
pc;

void main() {
	ivec2 px = ivec2(gl_GlobalInvocationID.xy);
	if (px.x >= int(fp.resolution.x) || px.y >= int(fp.resolution.y)) {
		return;
	}
	if (imageLoad(active_mask, px).r < 0.5) {
		// Converged pixel (noise threshold reached): no new sample this frame.
		if (pc.sample_index == 0u) {
			imageStore(frame_color, px, vec4(0.0));
			imageStore(frame_nd, px, vec4(0.0));
			imageStore(frame_albedo, px, vec4(0.0));
		}
		return;
	}
	uint seed = pcg_hash(uint(px.x) ^ pcg_hash(uint(px.y) ^ pcg_hash(fp.frame_info.x * 1024u + pc.sample_index)));
	uint rng = seed;
	sampler_begin(fp.sampler_params.x + pc.sample_index, pcg_hash(uint(px.x) ^ pcg_hash(uint(px.y) ^ pcg_hash(fp.sampler_params.y))));

	// Sub-pixel jitter: box-filtered anti-aliasing through random sampling.
	vec2 pixel_pos = vec2(px) + rnd2(rng);
	vec3 p_near;
	vec3 p_far;
	camera_ray_points(pixel_pos, p_near, p_far);
	vec3 ro;
	vec3 rd;
	if ((fp.frame_info.z & FLAG_ORTHOGONAL) != 0u) {
		ro = p_near;
		rd = normalize(p_far - p_near);
	} else {
		ro = fp.cam_pos.xyz;
		rd = normalize(p_far - ro);
		if ((fp.frame_info.z & FLAG_DOF) != 0u && fp.cam_pos.w > 0.0) {
			// Thin lens model: aperture radius cam_pos.w, focus plane at
			// prev_cam_pos.w along the camera's forward axis.
			vec3 fwd = -normalize(fp.cam_to_world[2].xyz);
			vec3 right = normalize(fp.cam_to_world[0].xyz);
			vec3 up = normalize(fp.cam_to_world[1].xyz);
			float t_focus = fp.prev_cam_pos.w / max(dot(rd, fwd), 1e-4);
			vec3 focus = ro + rd * t_focus;
			vec2 lens = sample_concentric_disk(rnd2(rng)) * fp.cam_pos.w;
			ro = ro + right * lens.x + up * lens.y;
			rd = normalize(focus - ro);
		}
	}

	PathAov aov;
	vec3 L = trace_path(ro, rd, rng, aov);
	if (any(isnan(L)) || any(isinf(L))) {
		L = vec3(0.0); // numerical failure guard (should not happen)
	}
	float lum = luminance(L);

	vec4 c = vec4(L, lum * lum);
	vec4 nd = vec4(aov.normal, aov.depth);
	vec4 al = vec4(aov.albedo, 1.0);
	if (pc.sample_index > 0u) {
		c += imageLoad(frame_color, px);
		nd += imageLoad(frame_nd, px);
		al += imageLoad(frame_albedo, px);
	}
	imageStore(frame_color, px, c);
	imageStore(frame_nd, px, nd);
	imageStore(frame_albedo, px, al);
}
