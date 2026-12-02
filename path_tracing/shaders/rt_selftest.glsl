// =============================================================================
// rt_selftest.glsl - startup self-test of the hardware ray tracing path.
// A unit quad is instanced 2 m in front of the origin (instance id 7) using
// the same configuration as path_trace_rt.glsl (non-opaque geometry with an
// any-hit stage, instance transform, custom index). Four rays are traced and
// their results written to a buffer that the CPU checks. If the driver does
// not return the expected hits/misses, the renderer falls back to the
// compute BVH instead of showing a black image.
// =============================================================================

#[raygen]
#version 460
#extension GL_EXT_ray_tracing : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) restrict buffer Results {
	vec4 results[];
};
struct Payload {
	float t;
	uint inst;
	uint prim;
	float pad;
};
layout(location = 0) rayPayloadEXT Payload payload;

void main() {
	uint i = gl_LaunchIDEXT.x;
	vec3 dirs[4] = vec3[4](vec3(0.0, 0.0, -1.0), normalize(vec3(0.2, 0.2, -1.0)), vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0));
	payload.t = -1.0;
	payload.inst = 0xFFFFFFFFu;
	payload.prim = 0xFFFFFFFFu;
	traceRayEXT(tlas, gl_RayFlagsNoneEXT, 0xFF, 0, 1, 0, vec3(0.0), 0.0, dirs[i], 100.0, 0);
	results[i] = vec4(payload.t, float(payload.inst), float(payload.prim), 1.0);
}

#[miss]
#version 460
#extension GL_EXT_ray_tracing : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) restrict buffer Results {
	vec4 results[];
};
struct Payload {
	float t;
	uint inst;
	uint prim;
	float pad;
};
layout(location = 0) rayPayloadInEXT Payload payload;

void main() {
	payload.t = -1.0;
}

#[closest_hit]
#version 460
#extension GL_EXT_ray_tracing : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) restrict buffer Results {
	vec4 results[];
};
struct Payload {
	float t;
	uint inst;
	uint prim;
	float pad;
};
layout(location = 0) rayPayloadInEXT Payload payload;

void main() {
	payload.t = gl_HitTEXT;
	payload.inst = uint(gl_InstanceCustomIndexEXT);
	payload.prim = uint(gl_PrimitiveID);
}

#[any_hit]
#version 460
#extension GL_EXT_ray_tracing : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1, std430) restrict buffer Results {
	vec4 results[];
};

void main() {
	// Accept every candidate (same role as the alpha test in the real shader).
}
