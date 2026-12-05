// =============================================================================
// ocean.wgsl - animated ocean height field (see src/ocean.rs) and procedural
// surface detail (building facades with lit windows, wet sand, sea foam).
//
// The ocean is not a mesh: rays are marched against the analytic height
// h(x, z, t) inside the slab |y - level| <= max amplitude, then the crossing
// is refined by bisection. Normals come from the analytic derivatives.
// =============================================================================

struct OceanParams {
    a: vec4f, // level, time, enabled (> 0), material index
    b: vec4f, // shore z, shore curvature, beach slope, foam amount
    c: vec4f, // swell amplitude, swell wavelength, chop amplitude, wind direction
    d: vec4f, // max amplitude, shore dz/dx
}

@group(0) @binding(10) var<uniform> ocean: OceanParams;

const OCEAN_INST: u32 = 0xfffffffeu;
const OCEAN_STEPS: u32 = 40u;
const OCEAN_REFINE: u32 = 7u;
const OCEAN_CHOP_WAVES: u32 = 8u;
const GRAVITY: f32 = 9.81;

struct OceanSample {
    h: f32,       // height above the mean level
    grad: vec2f,  // dh/dx, dh/dz
    foam: f32,
    slope_var: f32, // slope variance of the ripples too small to be resolved here
}

fn ocean_on() -> bool {
    return ocean.a.z > 0.0;
}

// Distance from the shoreline toward the sea (negative on land), and its
// gradient (the direction the swell travels against).
fn ocean_shore(xz: vec2f) -> vec3f {
    let d = xz.y - (ocean.b.x + ocean.d.y * xz.x + ocean.b.y * xz.x * xz.x);
    return vec3f(d, -(ocean.d.y + 2.0 * ocean.b.y * xz.x), 1.0);
}

fn hash21(p: vec2f) -> f32 {
    let q = vec2u(vec2i(floor(p)) + vec2i(100000));
    return f32(pcg_hash(q.x ^ pcg_hash(q.y)) & 0xffffu) / 65535.0;
}

fn value_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn ocean_eval(xz: vec2f, with_foam: bool) -> OceanSample {
    var o: OceanSample;
    let t = ocean.a.y;
    let shore = ocean_shore(xz);
    let d = shore.x;
    let dgrad = shore.yz;
    let depth = max(d * ocean.b.z, 0.0);
    let near = 1.0 - smoothstep(0.8, 5.0, depth); // 1 in the surf zone

    // ---- swell 1: travels toward the shore, shoals, peaks and breaks ---------
    let k1 = TWO_PI / max(ocean.c.y, 1.0);
    let w1 = sqrt(GRAVITY * k1);
    let theta1 = k1 * d + w1 * t + 0.6 * sin(xz.x * 0.011) + 0.3 * sin(xz.x * 0.037 + 1.3);
    var a1 = ocean.c.x * (1.0 + 0.7 * near);
    a1 = min(a1, 0.42 * depth + 0.015);
    let lean = 0.65 * near;
    let th = theta1 - lean * cos(theta1);
    let sharp = mix(1.0, 3.5, near);
    let u = 0.5 + 0.5 * sin(th);
    let pu = pow(u, sharp);
    o.h = a1 * (2.0 * pu - 1.0);
    let dpu = sharp * pow(max(u, 1e-5), sharp - 1.0) * 0.5 * cos(th) * (1.0 + lean * sin(theta1));
    o.grad = a1 * 2.0 * dpu * k1 * dgrad;

    // ---- swell 2: shorter, oblique ----------------------------------------------
    let k2 = k1 * 1.63;
    let w2 = sqrt(GRAVITY * k2);
    let dir2 = normalize(vec2f(0.38, 0.92));
    let s2 = dot(vec2f(xz.x, d), dir2);
    let a2 = min(ocean.c.x * 0.45 * (1.0 + 0.5 * near), 0.25 * depth + 0.01);
    // Wave groups: the amplitude of this train varies slowly along the coast
    // and toward it, so the sea is not a regular grid of crests.
    let group = 0.55 + 0.45 * sin(xz.x * 0.021 + d * 0.017 + 0.3 * t);
    let theta2 = k2 * s2 + w2 * t + 2.1;
    o.h += a2 * group * sin(theta2);
    o.grad += a2 * group * cos(theta2) * k2 * (dir2.x * vec2f(1.0, 0.0) + dir2.y * dgrad);

    // ---- swash: the sheet of water running up and down the beach ----------------
    let swash = (0.18 + 0.22 * (0.5 + 0.5 * sin(w1 * t + 0.6 * sin(xz.x * 0.011) + 0.3 * sin(xz.x * 0.037 + 1.3) - 0.8)))
        * (1.0 - smoothstep(0.0, 25.0, d));
    o.h += swash;

    // ---- wind chop (many small facets: long light streaks) --------------------------
    // Pixel footprint on the water seen from the camera: at grazing angles a
    // pixel covers metres of sea along the view, so short waves there are
    // averaged into roughness instead of traced as sparse glints.
    let cam = fp.cam_pos.xyz;
    let dist3 = max(length(vec3f(xz.x, ocean.a.x, xz.y) - cam), 1e-3);
    let sin_g = max(abs(cam.y - ocean.a.x) / dist3, 0.01);
    let footprint = dist3 * (2.0 * fp.cam_up.w / fp.resolution.y) / sin_g;
    let calm = mix(1.0, 0.35, near) * smoothstep(-2.0, 2.0, d);
    var lambda = 4.0;
    for (var i = 0u; i < OCEAN_CHOP_WAVES; i++) {
        let fi = f32(i);
        let ang = ocean.c.w + 0.9 * sin(fi * 2.399 + 0.5);
        let dir = vec2f(sin(ang), -cos(ang));
        let k = TWO_PI / lambda;
        let w = sqrt(GRAVITY * k);
        let lod = 1.0 - smoothstep(lambda * 1.0, lambda * 3.0, footprint);
        let full = ocean.c.z * lambda * 0.25 * calm;
        let amp = full * lod;
        // Faded waves still tilt the facets: their slope variance becomes
        // roughness (LEAN / Toksvig style), so far away the many unresolved
        // ripples turn each light into a continuous streak, as in reality.
        o.slope_var += 0.5 * (full * k) * (full * k) * (1.0 - lod * lod);
        if (amp > 0.0) {
            let ph = k * dot(dir, xz) - w * t + fi * 1.7;
            o.h += amp * sin(ph);
            o.grad += amp * k * cos(ph) * dir;
        }
        lambda *= 0.63;
    }

    // ---- foam -----------------------------------------------------------------------
    if (with_foam && ocean.b.w > 0.0) {
        // Breaking crests: on the front face and trailing behind (seaward).
        let psi = fract((theta1 - 0.5 * PI) / TWO_PI + 1.0);
        let crest = exp(-psi * 7.0) + smoothstep(0.93, 1.0, psi);
        var f = crest * near;
        // The thin moving edge of the water on the sand.
        let sand = -ocean.b.z * d;
        let thickness = o.h - sand;
        f = max(f, (1.0 - smoothstep(0.0, 0.12, thickness)) * (1.0 - smoothstep(0.0, 30.0, d)));
        // Patchy texture.
        let n = value_noise(xz * 0.9 + vec2f(t * 0.15, 0.0)) * 0.6 + value_noise(xz * 3.1 - vec2f(0.0, t * 0.3)) * 0.4;
        o.foam = clamp(f * smoothstep(0.25, 0.75, n) * 1.6, 0.0, 1.0) * ocean.b.w;
    }
    return o;
}

fn ocean_height(xz: vec2f) -> f32 {
    return ocean.a.x + ocean_eval(xz, false).h;
}

// Ray against the ocean surface: hit distance or a negative value.
fn ocean_intersect(o: vec3f, d: vec3f, tmax_in: f32) -> f32 {
    if (!ocean_on()) {
        return -1.0;
    }
    let level = ocean.a.x;
    let amp = ocean.d.x;
    let top = level + amp;
    let bot = level - amp;
    var t0 = 0.0;
    var t1 = min(tmax_in, 2.0e4);
    if (abs(d.y) < 1e-7) {
        if (o.y > top || o.y < bot) {
            return -1.0;
        }
    } else {
        let ta = (top - o.y) / d.y;
        let tb = (bot - o.y) / d.y;
        t0 = max(t0, min(ta, tb));
        t1 = min(t1, max(ta, tb));
    }
    if (t1 <= t0) {
        return -1.0;
    }
    // The surface is only seen from above.
    var p = o + d * t0;
    var f_prev = p.y - ocean_height(p.xz);
    if (f_prev < 0.0) {
        return -1.0;
    }
    var t_prev = t0;
    // Steps grow with the distance (finer close to the origin).
    for (var i = 1u; i <= OCEAN_STEPS; i++) {
        let s = f32(i) / f32(OCEAN_STEPS);
        let t = t0 + (t1 - t0) * s * s;
        p = o + d * t;
        let f = p.y - ocean_height(p.xz);
        if (f < 0.0) {
            var lo = t_prev;
            var hi = t;
            for (var j = 0u; j < OCEAN_REFINE; j++) {
                let m = 0.5 * (lo + hi);
                let q = o + d * m;
                if (q.y - ocean_height(q.xz) < 0.0) {
                    hi = m;
                } else {
                    lo = m;
                }
            }
            return 0.5 * (lo + hi);
        }
        t_prev = t;
        f_prev = f;
    }
    return -1.0;
}

fn ocean_surface(rd: vec3f, hit: Hit) -> SurfaceInfo {
    var s: SurfaceInfo;
    let xz = hit.bc;
    let e = ocean_eval(xz, false);
    s.p = vec3f(xz.x, ocean.a.x + e.h, xz.y);
    let n = normalize(vec3f(-e.grad.x, 1.0, -e.grad.y));
    s.ng = vec3f(0.0, 1.0, 0.0);
    s.ns = n;
    s.uv = xz;
    s.material = u32(ocean.a.w);
    s.front = rd.y < 0.0;
    s.is_ocean = true;
    return s;
}

// ------------------------------------------------- procedural surface detail --

// Material at a surface point: facades with windows, wet sand, sea foam.
fn shade_material(si: SurfaceInfo, m_in: Material) -> Material {
    var m = m_in;
    let flags = material_flags(m);
    if (si.is_ocean) {
        let e = ocean_eval(si.p.xz, true);
        // GGX alpha from the material roughness plus the unresolved ripples
        // (and ripples shorter than the modelled ones, a constant).
        let a0 = m.pbr.y * m.pbr.y;
        m.pbr.y = sqrt(sqrt(a0 * a0 + 2.0 * (e.slope_var + 0.002)));
        if (e.foam > 0.0) {
            m.base_color = vec4f(mix(m.base_color.rgb, vec3f(0.85, 0.88, 0.9), e.foam), m.base_color.w);
            m.pbr.y = mix(m.pbr.y, 0.85, e.foam);
        }
    }
    if ((flags & MAT_FLAG_WET) != 0u) {
        let wet = 1.0 - smoothstep(m.coat.w - 0.1, m.coat.w + 0.5, si.p.y);
        m.base_color = vec4f(m.base_color.rgb * mix(1.0, 0.45, wet), m.base_color.w);
        m.pbr.y = mix(m.pbr.y, 0.12, wet);
        m.pbr.z = mix(m.pbr.z, 1.33, wet);
    }
    if ((flags & MAT_FLAG_FACADE) != 0u && abs(si.ng.y) < 0.5) {
        let n = si.ng;
        let tdir = normalize(vec3f(-n.z, 0.0, n.x));
        let col = max(m.coat.z, 0.5);
        let flr = max(m.coat.w, 1.0);
        let uv = vec2f(dot(si.p, tdir) / col, si.p.y / flr);
        let cell = floor(uv);
        let f = fract(uv);
        let style = u32(m.absorption.w + 0.5);
        var win_x = vec2f(0.24, 0.76);
        var win_y = vec2f(0.34, 0.82);
        if (style == 1u) {
            win_x = vec2f(0.03, 0.97); // continuous balcony glazing
            win_y = vec2f(0.34, 0.9);
        } else if (style == 2u) {
            win_x = vec2f(0.3, 0.7); // tall narrow strips
            win_y = vec2f(0.08, 0.95);
        }
        let face = pcg_hash(bitcast<u32>(i32(round(n.x * 8.0))) * 31u + bitcast<u32>(i32(round(n.z * 8.0))) + si.material * 977u);
        let h = pcg_hash(bitcast<u32>(i32(cell.x)) ^ pcg_hash(bitcast<u32>(i32(cell.y)) ^ face));
        let ground = si.p.y < 4.0;
        let in_window = f.x > win_x.x && f.x < win_x.y && f.y > win_y.x && f.y < win_y.y && !ground;
        if (in_window) {
            let r1 = f32(h & 0xffffu) / 65535.0;
            let r2 = f32((h >> 16u) & 0xffu) / 255.0;
            let r3 = f32(h >> 24u) / 255.0;
            if (r1 < m.translucency.w) {
                // Lit window: warm (most) or cool white, varying brightness.
                let tint = select(vec3f(1.0, 0.78, 0.5), vec3f(0.85, 0.92, 1.0), r3 < 0.22);
                m.emission = vec4f(m.checker.rgb * tint * (0.35 + 1.3 * r2), 0.0);
                m.base_color = vec4f(vec3f(0.05), m.base_color.w);
                m.pbr.y = 0.35;
            } else {
                // Dark glass.
                m.base_color = vec4f(vec3f(0.015, 0.018, 0.022), m.base_color.w);
                m.pbr.y = 0.06;
            }
        } else {
            // Wall: a slightly different shade per floor slab.
            let slab = select(1.0, 1.12, f.y < 0.12);
            m.base_color = vec4f(m.base_color.rgb * slab, m.base_color.w);
        }
    }
    return m;
}
