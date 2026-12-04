// =============================================================================
// scene.wgsl - GPU scene data (group 0, bindings 1..8), ray/primitive tests and
// the two-level BVH traversal. Structs mirror src/gpu_scene.rs, src/bvh.rs,
// src/material.rs and src/light.rs byte for byte.
//
// One BLAS per mesh (object space, binned SAH, built once on the CPU) and one
// TLAS over the instances (rebuilt when transforms change). BLAS indices are
// mesh-local; each instance carries its bases: info.x = BLAS root node,
// info.y = material, info.z = first triangle, info.w = first vertex.
// =============================================================================

struct Vertex {
    p: vec4f, // xyz position, w = u
    n: vec4f, // xyz normal, w = v
}

struct Node {
    bmin: vec3f,
    left_or_first: u32, // interior: left child (right = left + 1); leaf: first item
    bmax: vec3f,
    count: u32,         // > 0 marks a leaf
}

struct Instance {
    w2o: array<vec4f, 3>, // rows of world -> object
    o2w: array<vec4f, 3>, // rows of object -> world
    info: vec4u,
}

struct Material {
    base_color: vec4f,   // rgb albedo, w = luminance of the emission
    emission: vec4f,     // rgb emitted radiance
    pbr: vec4f,          // metallic, roughness, ior, transmission
    coat: vec4f,         // clearcoat, clearcoat roughness, checker scale
    absorption: vec4f,   // rgb absorption coefficient (1/m)
    translucency: vec4f, // rgb thin diffuse transmission fraction
    checker: vec4f,      // rgb checker colour, w = flags (u32 bits)
}

// Analytic light:  v0 = (position, type), v1 = (direction, radius), v2 = (colour, pmf),
//                  v3 = (-, -, cone cos / sun 1-cos, spot exponent), v4 = (half u, area), v5 = (half v, -)
// Emissive triangle: v0 = (p0, material), v1 = p1, v2 = p2, v3 = (normal, area), v4.x = emitting sides
struct LightRec {
    v0: vec4f,
    v1: vec4f,
    v2: vec4f,
    v3: vec4f,
    v4: vec4f,
    v5: vec4f,
}

struct LightEntry {
    kind: u32, // 0 analytic light, 1 emissive triangle, 2 environment
    index: u32,
    pmf: f32,
    cdf: f32, // inclusive
}

const MAT_FLAG_TWO_SIDED_EMISSION: u32 = 1u;
const MAT_FLAG_HAS_MEDIUM: u32 = 2u;
const MAT_FLAG_CHECKER: u32 = 4u;
const MAT_FLAG_FACADE: u32 = 8u;
const MAT_FLAG_WET: u32 = 16u;

@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> triangles: array<vec4u>; // mesh-local vertex indices, w = material slot
@group(0) @binding(3) var<storage, read> nodes: array<Node>;      // all BLAS nodes, then the TLAS (root at fp.counts.w)
@group(0) @binding(4) var<storage, read> instances: array<Instance>;
@group(0) @binding(5) var<storage, read> materials: array<Material>;
@group(0) @binding(6) var<storage, read> lights: array<LightRec>; // analytic lights, then emissive triangles
@group(0) @binding(7) var<storage, read> light_entries: array<LightEntry>;
@group(0) @binding(8) var<storage, read> env_map: array<vec4f>;  // texels (rgb, row CDF), then marginal CDF rows

fn material_flags(m: Material) -> u32 {
    return bitcast<u32>(m.checker.w);
}

// ------------------------------------------------------------ primitives ---

struct Hit {
    t: f32,
    inst: u32,
    prim: u32, // absolute triangle index
    bc: vec2f, // barycentrics of vertices 1 and 2
}

const NO_HIT: u32 = 0xffffffffu;

fn safe_inverse(d: vec3f) -> vec3f {
    let eps = 1e-12;
    let s = select(vec3f(-eps), vec3f(eps), d >= vec3f(0.0));
    return 1.0 / select(s, d, abs(d) > vec3f(eps));
}

// Slab test (Kay & Kajiya 1986); exit distance enlarged as in Ize 2013.
// Returns the entry distance, or RAY_TMAX when missed.
fn intersect_aabb(o: vec3f, inv_d: vec3f, bmin: vec3f, bmax: vec3f, tmax: f32) -> f32 {
    let t0 = (bmin - o) * inv_d;
    let t1 = (bmax - o) * inv_d;
    let ts = min(t0, t1);
    let tb = max(t0, t1);
    let tnear = max(max(ts.x, ts.y), max(ts.z, 0.0));
    let tfar = min(min(min(tb.x, tb.y), tb.z) * 1.00000036, tmax);
    return select(RAY_TMAX, tnear, tnear <= tfar);
}

struct TriHit {
    ok: bool,
    t: f32,
    bc: vec2f,
}

// Möller & Trumbore 1997. `d` need not be normalized (t in units of |d|).
fn intersect_triangle(o: vec3f, d: vec3f, p0: vec3f, p1: vec3f, p2: vec3f, tmax: f32) -> TriHit {
    var r = TriHit(false, 0.0, vec2f(0.0));
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pvec = cross(d, e2);
    let det = dot(e1, pvec);
    if (abs(det) < 1e-20) {
        return r;
    }
    let inv_det = 1.0 / det;
    let tvec = o - p0;
    let u = dot(tvec, pvec) * inv_det;
    if (u < 0.0 || u > 1.0) {
        return r;
    }
    let qvec = cross(tvec, e1);
    let v = dot(d, qvec) * inv_det;
    if (v < 0.0 || u + v > 1.0) {
        return r;
    }
    let t = dot(e2, qvec) * inv_det;
    if (t <= 0.0 || t >= tmax) {
        return r;
    }
    r.ok = true;
    r.t = t;
    r.bc = vec2f(u, v);
    return r;
}

fn xform_point(rows: array<vec4f, 3>, p: vec3f) -> vec3f {
    return vec3f(dot(rows[0].xyz, p) + rows[0].w, dot(rows[1].xyz, p) + rows[1].w, dot(rows[2].xyz, p) + rows[2].w);
}

fn xform_dir(rows: array<vec4f, 3>, v: vec3f) -> vec3f {
    return vec3f(dot(rows[0].xyz, v), dot(rows[1].xyz, v), dot(rows[2].xyz, v));
}

// Normal transform: inverse transpose of object->world = transpose of the
// stored world->object 3x3 block.
fn xform_normal(w2o: array<vec4f, 3>, n: vec3f) -> vec3f {
    return w2o[0].xyz * n.x + w2o[1].xyz * n.y + w2o[2].xyz * n.z;
}

// Wächter & Binder, "A Fast and Robust Method for Avoiding Self-Intersection",
// Ray Tracing Gems 2019: moves the origin off the surface by a few ULPs.
fn offset_ray(p: vec3f, n: vec3f) -> vec3f {
    let of_i = vec3i(256.0 * n);
    let p_i = bitcast<vec3f>(bitcast<vec3i>(p) + select(of_i, -of_i, p < vec3f(0.0)));
    return select(p_i, p + (1.0 / 65536.0) * n, abs(p) < vec3f(1.0 / 32.0));
}

// --------------------------------------------------------------- traversal --
// Near-first traversal; the stack also stores entry distances so that subtrees
// farther than the current closest hit are skipped (pure speed: same image).

const STACK_SIZE: u32 = 64u;

// Searches one instance's BLAS. Returns true on a hit (any_hit mode) or when
// the closest hit was improved.
fn traverse_blas(o_world: vec3f, d_world: vec3f, ii: u32, any_hit: bool, hit: ptr<function, Hit>) -> bool {
    let inst = instances[ii];
    let o = xform_point(inst.w2o, o_world);
    let d = xform_dir(inst.w2o, d_world); // not renormalized: t stays in world units
    let inv_d = safe_inverse(d);
    let nb = inst.info.x;
    let tb = inst.info.z;
    let vb = inst.info.w;
    var found = false;
    if (intersect_aabb(o, inv_d, nodes[nb].bmin, nodes[nb].bmax, (*hit).t) >= RAY_TMAX) {
        return false;
    }
    var stack: array<u32, 64>;
    var tstack: array<f32, 64>;
    var sp = 0u;
    var node = 0u;
    loop {
        let n = nodes[nb + node];
        if (n.count > 0u) {
            for (var i = n.left_or_first; i < n.left_or_first + n.count; i++) {
                let tri = triangles[tb + i];
                let r = intersect_triangle(o, d, vertices[vb + tri.x].p.xyz, vertices[vb + tri.y].p.xyz, vertices[vb + tri.z].p.xyz, (*hit).t);
                if (r.ok) {
                    (*hit).t = r.t;
                    (*hit).inst = ii;
                    (*hit).prim = tb + i;
                    (*hit).bc = r.bc;
                    found = true;
                    if (any_hit) {
                        return true;
                    }
                }
            }
        } else {
            let l = n.left_or_first;
            let a = nodes[nb + l];
            let b = nodes[nb + l + 1u];
            let ta = intersect_aabb(o, inv_d, a.bmin, a.bmax, (*hit).t);
            let tbb = intersect_aabb(o, inv_d, b.bmin, b.bmax, (*hit).t);
            if (ta < RAY_TMAX && tbb < RAY_TMAX && sp < STACK_SIZE) {
                if (ta <= tbb) {
                    stack[sp] = l + 1u;
                    tstack[sp] = tbb;
                    node = l;
                } else {
                    stack[sp] = l;
                    tstack[sp] = ta;
                    node = l + 1u;
                }
                sp += 1u;
                continue;
            }
            if (ta < RAY_TMAX) {
                node = l;
                continue;
            }
            if (tbb < RAY_TMAX) {
                node = l + 1u;
                continue;
            }
        }
        // Pop the next subtree that can still contain a closer hit.
        var next = false;
        loop {
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            if (tstack[sp] <= (*hit).t) {
                node = stack[sp];
                next = true;
                break;
            }
        }
        if (!next) {
            break;
        }
    }
    return found;
}

fn trace_scene(o: vec3f, d: vec3f, tmax: f32, any_hit: bool) -> Hit {
    var hit = Hit(tmax, NO_HIT, 0u, vec2f(0.0));
    if (fp.counts.z == 0u) {
        return hit;
    }
    let base = fp.counts.w;
    let inv_d = safe_inverse(d);
    if (intersect_aabb(o, inv_d, nodes[base].bmin, nodes[base].bmax, hit.t) >= RAY_TMAX) {
        return hit;
    }
    var stack: array<u32, 64>;
    var tstack: array<f32, 64>;
    var sp = 0u;
    var node = 0u;
    loop {
        let n = nodes[base + node];
        if (n.count > 0u) {
            for (var i = n.left_or_first; i < n.left_or_first + n.count; i++) {
                if (traverse_blas(o, d, i, any_hit, &hit) && any_hit) {
                    return hit;
                }
            }
        } else {
            let l = n.left_or_first;
            let a = nodes[base + l];
            let b = nodes[base + l + 1u];
            let ta = intersect_aabb(o, inv_d, a.bmin, a.bmax, hit.t);
            let tbb = intersect_aabb(o, inv_d, b.bmin, b.bmax, hit.t);
            if (ta < RAY_TMAX && tbb < RAY_TMAX && sp < STACK_SIZE) {
                if (ta <= tbb) {
                    stack[sp] = l + 1u;
                    tstack[sp] = tbb;
                    node = l;
                } else {
                    stack[sp] = l;
                    tstack[sp] = ta;
                    node = l + 1u;
                }
                sp += 1u;
                continue;
            }
            if (ta < RAY_TMAX) {
                node = l;
                continue;
            }
            if (tbb < RAY_TMAX) {
                node = l + 1u;
                continue;
            }
        }
        var next = false;
        loop {
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            if (tstack[sp] <= hit.t) {
                node = stack[sp];
                next = true;
                break;
            }
        }
        if (!next) {
            break;
        }
    }
    return hit;
}

fn trace_closest(o: vec3f, d: vec3f, tmax: f32) -> Hit {
    // The ocean (analytic, ocean.wgsl) first: it bounds the BVH search.
    let t_ocean = ocean_intersect(o, d, tmax);
    var hit = trace_scene(o, d, select(tmax, t_ocean, t_ocean > 0.0), false);
    if (hit.inst == NO_HIT && t_ocean > 0.0) {
        hit = Hit(t_ocean, OCEAN_INST, 0u, (o + d * t_ocean).xz);
    }
    return hit;
}

fn trace_occluded(o: vec3f, d: vec3f, tmax: f32) -> bool {
    return trace_scene(o, d, tmax, true).inst != NO_HIT;
}

// ----------------------------------------------------------------- surface --

struct SurfaceInfo {
    p: vec3f,  // world position
    ng: vec3f, // geometric normal, oriented to agree with the vertex normals
    ns: vec3f, // shading normal
    uv: vec2f,
    material: u32,
    front: bool, // ray arrives from the side the normals point to
    is_ocean: bool,
}

fn surface_from_hit(rd: vec3f, hit: Hit) -> SurfaceInfo {
    if (hit.inst == OCEAN_INST) {
        return ocean_surface(rd, hit);
    }
    let inst = instances[hit.inst];
    let tri = triangles[hit.prim];
    let vi = tri.xyz + vec3u(inst.info.w);
    let v0 = vertices[vi.x];
    let v1 = vertices[vi.y];
    let v2 = vertices[vi.z];
    let b1 = hit.bc.x;
    let b2 = hit.bc.y;
    let b0 = 1.0 - b1 - b2;
    let p_obj = b0 * v0.p.xyz + b1 * v1.p.xyz + b2 * v2.p.xyz;
    var s: SurfaceInfo;
    s.p = xform_point(inst.o2w, p_obj);
    var ng = normalize(xform_normal(inst.w2o, cross(v1.p.xyz - v0.p.xyz, v2.p.xyz - v0.p.xyz)));
    let ns_obj = b0 * v0.n.xyz + b1 * v1.n.xyz + b2 * v2.n.xyz;
    let ns = select(ng, normalize(xform_normal(inst.w2o, ns_obj)), dot(ns_obj, ns_obj) > 1e-12);
    // Winding independent: the geometric normal follows the authored normals.
    if (dot(ng, ns) < 0.0) {
        ng = -ng;
    }
    s.ng = ng;
    s.ns = ns;
    s.uv = vec2f(b0 * v0.p.w + b1 * v1.p.w + b2 * v2.p.w, b0 * v0.n.w + b1 * v1.n.w + b2 * v2.n.w);
    s.material = inst.info.y + tri.w;
    s.front = dot(rd, ng) < 0.0;
    return s;
}
