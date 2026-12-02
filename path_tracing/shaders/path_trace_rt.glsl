// =============================================================================
// path_trace_rt.glsl - the same path tracer as path_trace.glsl, but rays are
// traced with the hardware ray tracing pipeline (VK_KHR_ray_tracing_pipeline
// through Godot's experimental RenderingDevice raytracing API), so GPUs with
// ray tracing units (NVIDIA RTX, AMD RDNA2+, Intel Arc) use them.
// Every stage declares the same bindings (rt_layout.glslinc).
// =============================================================================

#[raygen]
#version 460
#extension GL_EXT_ray_tracing : require
#define PT_HW_RT

#include "include/common.glslinc"
#include "include/scene_data.glslinc"
#include "include/rt_layout.glslinc"
#include "include/sampling.glslinc"
#include "include/intersection.glslinc"
layout(location = 0) rayPayloadEXT RtPayload rt_payload;
#include "include/rt_trace.glslinc"
#include "include/bsdf.glslinc"
#include "include/lights.glslinc"
#include "include/integrator.glslinc"

// All samples of the frame are traced inside ONE trace_rays dispatch and
// written once: consecutive raytracing lists that read-modify-write the same
// image were not ordered on Godot 4.7.2 (measured: with 16 lists per frame
// only one sample survived), so no cross-dispatch accumulation is done here.
void main() {
	ivec2 px = ivec2(gl_LaunchIDEXT.xy);
	if (px.x >= int(fp.resolution.x) || px.y >= int(fp.resolution.y)) {
		return;
	}
	vec4 c = vec4(0.0);
	vec4 nd = vec4(0.0);
	vec4 al = vec4(0.0);
	uint spp = imageLoad(active_mask, px).r < 0.5 ? 0u : max(fp.view_params.z, 1u); // 0: converged pixel
	uint pixel_seed = pcg_hash(uint(px.x) ^ pcg_hash(uint(px.y) ^ pcg_hash(fp.sampler_params.y)));
	for (uint si = 0u; si < spp; si++) { // spp via UBO: push constants did not reach raygen on 4.7.2
		uint rng = pcg_hash(uint(px.x) ^ pcg_hash(uint(px.y) ^ pcg_hash(fp.frame_info.x * 1024u + si)));
		sampler_begin(fp.sampler_params.x + si, pixel_seed);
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
			L = vec3(0.0);
		}
		float lum = luminance(L);
		c += vec4(L, lum * lum);
		nd += vec4(aov.normal, aov.depth);
		al += vec4(aov.albedo, 1.0);
	}
	imageStore(frame_color, px, c);
	imageStore(frame_nd, px, nd);
	imageStore(frame_albedo, px, al);
}

#[miss]
#version 460
#extension GL_EXT_ray_tracing : require
#define PT_HW_RT

#include "include/common.glslinc"
#include "include/scene_data.glslinc"
#include "include/rt_layout.glslinc"
layout(location = 0) rayPayloadInEXT RtPayload rt_payload;

void main() {
	rt_payload.t = -1.0;
}

#[closest_hit]
#version 460
#extension GL_EXT_ray_tracing : require
#define PT_HW_RT

#include "include/common.glslinc"
#include "include/scene_data.glslinc"
#include "include/rt_layout.glslinc"
layout(location = 0) rayPayloadInEXT RtPayload rt_payload;
hitAttributeEXT vec2 rt_bc;

void main() {
	rt_payload.t = gl_HitTEXT;
	rt_payload.inst = uint(gl_InstanceCustomIndexEXT);
	rt_payload.prim = uint(gl_PrimitiveID);
	rt_payload.bc = rt_bc;
}

#[any_hit]
#version 460
#extension GL_EXT_ray_tracing : require
#define PT_HW_RT

#include "include/common.glslinc"
#include "include/scene_data.glslinc"
#include "include/rt_layout.glslinc"
#include "include/intersection.glslinc"
hitAttributeEXT vec2 rt_bc;

// Alpha cutout (ALPHA_SCISSOR / ALPHA_HASH): same test as the software path.
void main() {
	uvec4 info = instances[gl_InstanceCustomIndexEXT].info;
	uvec4 tri = triangles[info.z + uint(gl_PrimitiveID)];
	if (alpha_rejected(info.y + tri.w, tri.xyz + uvec3(info.w), rt_bc)) {
		ignoreIntersectionEXT;
	}
}
