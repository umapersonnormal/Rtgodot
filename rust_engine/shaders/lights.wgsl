// =============================================================================
// lights.wgsl - environment map, analytic lights, emissive triangles and light
// selection for next event estimation (port of lights.glslinc).
//
// One discrete distribution over "light entries" (analytic lights, emissive
// triangles, environment) proportional to estimated power, built on the CPU.
// For emissive triangles pmf = power / total power, so a BSDF ray that hits an
// emissive triangle can recompute the light pdf locally (needed for MIS).
// =============================================================================

const LIGHT_DIRECTIONAL: u32 = 0u;
const LIGHT_POINT: u32 = 1u;
const LIGHT_SPOT: u32 = 2u;
const LIGHT_RECT: u32 = 3u;
const ENTRY_LIGHT: u32 = 0u;
const ENTRY_TRI: u32 = 1u;

// ---------------------------------------------------------- environment ----
// Equirectangular mapping identical to Godot's sky shader:
//   u = atan2(x, -z) / 2pi (wrapped to [0, 1)), v = acos(y) / pi.

fn env_dir_to_uv(d: vec3f) -> vec2f {
    var u = atan2(d.x, -d.z) * INV_TWO_PI;
    if (u < 0.0) {
        u += 1.0;
    }
    return vec2f(u, acos(clamp(d.y, -1.0, 1.0)) * INV_PI);
}

fn env_uv_to_dir(uv: vec2f) -> vec3f {
    let phi = uv.x * TWO_PI;
    let theta = uv.y * PI;
    return vec3f(sin(phi) * sin(theta), cos(theta), -cos(phi) * sin(theta));
}

fn env_texel(uv: vec2f) -> vec2u {
    let w = u32(fp.env.x);
    let h = u32(fp.env.y);
    return vec2u(min(u32(uv.x * f32(w)), w - 1u), min(u32(uv.y * f32(h)), h - 1u));
}

fn env_eval(dir: vec3f) -> vec3f {
    let t = env_texel(env_dir_to_uv(dir));
    return env_map[t.y * u32(fp.env.x) + t.x].rgb * fp.env.z;
}

// Sampling density f of a texel: luminance * sin(theta at the row centre).
fn env_texel_f(t: vec2u) -> f32 {
    let sin_c = sin((f32(t.y) + 0.5) / fp.env.y * PI);
    return luminance(env_map[t.y * u32(fp.env.x) + t.x].rgb) * sin_c;
}

// Solid angle pdf of env_sample() (PBRT 13.6.7).
fn env_pdf(dir: vec3f) -> f32 {
    if (fp.env.w <= 0.0) {
        return 0.0;
    }
    let uv = env_dir_to_uv(dir);
    let sin_t = sin(uv.y * PI);
    if (sin_t <= 0.0) {
        return 0.0;
    }
    return (env_texel_f(env_texel(uv)) / fp.env.w) / (2.0 * PI * PI * sin_t);
}

struct EnvSample {
    dir: vec3f,
    pdf: f32,
}

fn env_sample(u: vec2f) -> EnvSample {
    let w = u32(fp.env.x);
    let h = u32(fp.env.y);
    let marg = w * h;
    // Row from the marginal CDF.
    var lo = 0u;
    var hi = h;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if (env_map[marg + mid].x <= u.y) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let y = min(lo, h - 1u);
    let c0 = select(0.0, env_map[marg + max(y, 1u) - 1u].x, y > 0u);
    let c1 = env_map[marg + y].x;
    let dv = select(0.5, clamp((u.y - c0) / (c1 - c0), 0.0, 1.0), c1 > c0);
    // Column from the row's conditional CDF.
    lo = 0u;
    hi = w;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if (env_map[y * w + mid].w <= u.x) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let x = min(lo, w - 1u);
    let r0 = select(0.0, env_map[y * w + max(x, 1u) - 1u].w, x > 0u);
    let r1 = env_map[y * w + x].w;
    let du = select(0.5, clamp((u.x - r0) / (r1 - r0), 0.0, 1.0), r1 > r0);
    let uv = clamp(vec2f((f32(x) + du) / f32(w), (f32(y) + dv) / f32(h)), vec2f(1e-6), vec2f(1.0 - 1e-6));
    let dir = env_uv_to_dir(uv);
    return EnvSample(dir, env_pdf(dir));
}

// ------------------------------------------------------- analytic lights ---

fn light_type(l: LightRec) -> u32 {
    return u32(l.v0.w);
}

// Spot cone profile (same shape as Godot's light_process_spot).
fn spot_factor(l: LightRec, light_to_point: vec3f) -> f32 {
    if (light_type(l) != LIGHT_SPOT) {
        return 1.0;
    }
    let cone_cos = l.v3.z;
    let scos = max(dot(light_to_point, l.v1.xyz), cone_cos);
    let rim = max(1e-4, (1.0 - scos) / max(1.0 - cone_cos, 1e-6));
    return max(0.0, 1.0 - pow(rim, l.v3.w));
}

struct LightSample {
    ok: bool,
    wi: vec3f,
    dist: f32, // distance to the sampled point (RAY_TMAX: infinitely far)
    li: vec3f, // incident radiance (intensity / d^2 for delta lights)
    pdf: f32,  // solid angle pdf including selection (delta: selection pmf)
    is_delta: bool,
}

fn no_light() -> LightSample {
    return LightSample(false, vec3f(0.0, 0.0, 1.0), 0.0, vec3f(0.0), 0.0, false);
}

// Ray / sphere: nearest positive t or -1.
fn intersect_sphere(o: vec3f, d: vec3f, c: vec3f, r: f32) -> f32 {
    let oc = o - c;
    let b = dot(oc, d);
    let cc = dot(oc, oc) - r * r;
    let disc = b * b - cc;
    if (disc < 0.0) {
        return -1.0;
    }
    let s = sqrt(disc);
    let t0 = -b - s;
    if (t0 > 0.0) {
        return t0;
    }
    let t1 = -b + s;
    return select(-1.0, t1, t1 > 0.0);
}

// A sphere of radiance L has intensity I = L pi r^2: L = I / (pi r^2)
// reproduces the point light I / d^2 in the far field.
fn sphere_light_radiance(l: LightRec, light_to_point: vec3f) -> vec3f {
    let r = l.v1.w;
    return l.v2.rgb / (PI * r * r) * spot_factor(l, light_to_point);
}

fn sample_analytic_light(l: LightRec, p: vec3f, u: vec2f) -> LightSample {
    var ls = no_light();
    let ty = light_type(l);
    if (ty == LIGHT_DIRECTIONAL) {
        let to_light = -l.v1.xyz;
        let omc = l.v3.z;
        if (omc <= 0.0) {
            ls.wi = to_light;
            ls.li = l.v2.rgb;
            ls.pdf = 1.0;
            ls.is_delta = true;
        } else {
            let f = make_frame(to_light);
            ls.wi = normalize(to_world(f, sample_uniform_cone(u, omc)));
            let solid_angle = TWO_PI * omc;
            ls.li = l.v2.rgb / solid_angle; // irradiance spread over the disk
            ls.pdf = 1.0 / solid_angle;
        }
        ls.dist = RAY_TMAX;
        ls.ok = true;
        return ls;
    }
    if (ty == LIGHT_POINT || ty == LIGHT_SPOT) {
        let c = l.v0.xyz;
        let dvec = c - p;
        let dc2 = dot(dvec, dvec);
        let dc = sqrt(dc2);
        if (dc <= 1e-6) {
            return ls;
        }
        let wc = dvec / dc;
        let r = l.v1.w;
        if (r <= 0.0) {
            ls.wi = wc;
            ls.dist = dc;
            ls.li = l.v2.rgb / max(dc2, 1e-8) * spot_factor(l, -wc);
            ls.pdf = 1.0;
            ls.is_delta = true;
            ls.ok = true;
            return ls;
        }
        if (dc <= r) {
            return ls; // receiver inside the light
        }
        let sin2_max = (r * r) / dc2;
        let cos_max = sqrt(max(0.0, 1.0 - sin2_max));
        let omc = sin2_max / (1.0 + cos_max);
        let f = make_frame(wc);
        ls.wi = normalize(to_world(f, sample_uniform_cone(u, omc)));
        let th = intersect_sphere(p, ls.wi, c, r);
        ls.dist = select(dc - r, th, th > 0.0);
        ls.li = sphere_light_radiance(l, -wc);
        ls.pdf = 1.0 / (TWO_PI * omc);
        ls.ok = true;
        return ls;
    }
    if (ty == LIGHT_RECT) {
        let q = l.v0.xyz + (2.0 * u.x - 1.0) * l.v4.xyz + (2.0 * u.y - 1.0) * l.v5.xyz;
        let dvec = q - p;
        let d2 = dot(dvec, dvec);
        let dist = sqrt(d2);
        if (dist <= 1e-6) {
            return ls;
        }
        ls.wi = dvec / dist;
        let cos_l = dot(-ls.wi, l.v1.xyz);
        if (cos_l <= 0.0) {
            return ls; // one-sided
        }
        ls.dist = dist;
        ls.li = l.v2.rgb;
        ls.pdf = d2 / (cos_l * l.v4.w);
        ls.ok = true;
        return ls;
    }
    return ls;
}

struct EmitterHit {
    index: i32,
    t: f32,
}

// BSDF rays can hit sphere and rectangle lights (they are not in the BVH).
fn intersect_emitters(o: vec3f, d: vec3f, tmax: f32) -> EmitterHit {
    var best = EmitterHit(-1, tmax);
    for (var i = 0u; i < fp.counts.y; i++) {
        let l = lights[i];
        let ty = light_type(l);
        if ((ty == LIGHT_POINT || ty == LIGHT_SPOT) && l.v1.w > 0.0) {
            // A spot sphere emits nothing outside its cone: treat it as
            // transparent there (shadow rays ignore analytic emitters too).
            if (ty == LIGHT_SPOT && spot_factor(l, normalize(o - l.v0.xyz)) <= 0.0) {
                continue;
            }
            let t = intersect_sphere(o, d, l.v0.xyz, l.v1.w);
            if (t > 0.0 && t < best.t) {
                best = EmitterHit(i32(i), t);
            }
        } else if (ty == LIGHT_RECT) {
            let n = l.v1.xyz;
            let denom = dot(d, n);
            if (denom < -1e-8) {
                let t = dot(l.v0.xyz - o, n) / denom;
                if (t > 0.0 && t < best.t) {
                    let q = o + d * t - l.v0.xyz;
                    let a = dot(q, l.v4.xyz) / dot(l.v4.xyz, l.v4.xyz);
                    let b = dot(q, l.v5.xyz) / dot(l.v5.xyz, l.v5.xyz);
                    if (abs(a) <= 1.0 && abs(b) <= 1.0) {
                        best = EmitterHit(i32(i), t);
                    }
                }
            }
        }
    }
    return best;
}

struct EmitterRadiance {
    le: vec3f,
    light_pdf: f32,
}

// Radiance and light sampling pdf (solid angle, with selection) of an emitter
// reached by a BSDF ray leaving o in direction d, at distance t.
fn emitter_hit_radiance(idx: u32, o: vec3f, d: vec3f, t: f32) -> EmitterRadiance {
    let l = lights[idx];
    let pmf = l.v2.w;
    if (light_type(l) == LIGHT_RECT) {
        let cos_l = max(dot(-d, l.v1.xyz), 1e-8);
        return EmitterRadiance(l.v2.rgb, pmf * (t * t) / (cos_l * l.v4.w));
    }
    let c = l.v0.xyz;
    let dc = length(c - o);
    let r = l.v1.w;
    let sin2_max = min(1.0, (r * r) / (dc * dc));
    let cos_max = sqrt(max(0.0, 1.0 - sin2_max));
    let omc = sin2_max / (1.0 + cos_max);
    return EmitterRadiance(sphere_light_radiance(l, normalize(o - c)), pmf / (TWO_PI * max(omc, 1e-12)));
}

// MIS weight of an emitter reached by BSDF sampling. full_weight: the previous
// vertex was the camera or a delta interaction (no light sample could produce
// this path). Without NEE every emitter counts fully; with NEE but without MIS
// only emitters that NEE cannot sample.
fn emitter_mis_weight(full_weight: bool, bsdf_pdf: f32, light_pdf: f32) -> f32 {
    let use_nee = (fp.frame.z & FLAG_NEE) != 0u;
    let use_mis = (fp.frame.z & FLAG_MIS) != 0u;
    if (full_weight || !use_nee || light_pdf <= 0.0) {
        return 1.0;
    }
    // With resampled light selection (many lights) every light is reached by
    // NEE only: its pdf is not known in closed form, so no MIS.
    if ((fp.frame.z & FLAG_RIS) != 0u) {
        return 0.0;
    }
    return select(0.0, power_heuristic(bsdf_pdf, light_pdf), use_mis);
}

// Radiance along an escaping ray: environment + sun disks, MIS weighted.
fn escaped_radiance(d: vec3f, full_weight: bool, bsdf_pdf: f32) -> vec3f {
    var radiance = vec3f(0.0);
    let le = env_eval(d);
    if (max3(le) > 0.0) {
        let lp = select(fp.lighting.x * env_pdf(d), 0.0, full_weight);
        radiance += le * emitter_mis_weight(full_weight, bsdf_pdf, lp);
    }
    for (var i = 0u; i < fp.counts.y; i++) {
        let l = lights[i];
        if (light_type(l) != LIGHT_DIRECTIONAL) {
            continue;
        }
        let omc = l.v3.z;
        if (omc <= 0.0) {
            continue; // delta light: reachable through NEE only
        }
        if (1.0 - dot(d, -l.v1.xyz) <= omc) {
            let solid_angle = TWO_PI * omc;
            radiance += l.v2.rgb / solid_angle * emitter_mis_weight(full_weight, bsdf_pdf, l.v2.w / solid_angle);
        }
    }
    return radiance;
}

// ---------------------------------------------------- emissive triangles ---

// Light sampling pdf (solid angle) of an emissive triangle hit at distance t:
// pmf = pi * Lpow * area * sides / total ; pdf = pmf * t^2 / (cos * area).
fn emissive_tri_light_pdf(m: Material, sides: f32, t: f32, cos_l: f32) -> f32 {
    let total = fp.lighting.y;
    if (total <= 0.0 || m.base_color.w <= 0.0) {
        return 0.0;
    }
    return PI * m.base_color.w * sides * t * t / (max(cos_l, 1e-8) * total);
}

// ------------------------------------------------------------------- NEE ----

fn sample_light(p: vec3f) -> LightSample {
    let count = fp.counts.x;
    if (count == 0u) {
        return no_light();
    }
    let u = rnd();
    let u2 = rnd2();
    var lo = 0u;
    var hi = count;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) >> 1u;
        if (light_entries[mid].cdf <= u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let e = light_entries[min(lo, count - 1u)];
    if (e.pmf <= 0.0) {
        return no_light();
    }
    if (e.kind == ENTRY_LIGHT) {
        var ls = sample_analytic_light(lights[e.index], p, u2);
        ls.pdf *= e.pmf;
        return ls;
    }
    if (e.kind == ENTRY_TRI) {
        var ls = no_light();
        let et = lights[e.index];
        let bb = sample_triangle_bary(u2);
        let b2 = 1.0 - bb.x - bb.y;
        let q = bb.x * et.v0.xyz + bb.y * et.v1.xyz + b2 * et.v2.xyz;
        let dvec = q - p;
        let d2 = dot(dvec, dvec);
        let dist = sqrt(d2);
        if (dist <= 1e-6) {
            return ls;
        }
        ls.wi = dvec / dist;
        var cos_l = dot(-ls.wi, et.v3.xyz);
        if (et.v4.x < 1.5 && cos_l <= 0.0) {
            return ls;
        }
        cos_l = abs(cos_l);
        if (cos_l <= 1e-8) {
            return ls;
        }
        ls.li = materials[u32(et.v0.w)].emission.rgb;
        ls.dist = dist;
        ls.pdf = e.pmf * d2 / (cos_l * et.v3.w);
        ls.ok = true;
        return ls;
    }
    // Environment.
    var ls = no_light();
    let es = env_sample(u2);
    if (es.pdf <= 0.0) {
        return ls;
    }
    ls.wi = es.dir;
    ls.li = env_eval(es.dir);
    ls.dist = RAY_TMAX;
    ls.pdf = es.pdf * e.pmf;
    ls.ok = true;
    return ls;
}
