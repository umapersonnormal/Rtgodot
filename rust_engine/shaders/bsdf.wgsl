// =============================================================================
// bsdf.wgsl - physically based material model (port of bsdf.glslinc).
//
// Lobes, in a local shading frame (z = shading normal):
//   * Lambertian diffuse weighted by (1 - metallic)(1 - transmission) and by
//     (1 - Fd(wo))(1 - Fd(wi)) so that diffuse + specular never exceed 1.
//   * GGX / Trowbridge-Reitz microfacet reflection. Fresnel = mix(exact
//     dielectric Fresnel(ior), Schlick(F0 = base_color), metallic).
//   * Dielectric BSDF (reflection + refraction, exact Fresnel, Snell, total
//     internal reflection), smooth or rough, from PBRT-v4 DielectricBxDF.
//   * Thin-surface diffuse transmission (leaves, paper).
//   * Clearcoat: GGX layer (ior 1.5) attenuating the layers below.
// Masking-shadowing: Smith height-correlated G2 (Heitz 2014).
// Sampling: visible normal distribution (Heitz 2018, JCGT 7(4)).
// Roughness convention: alpha = roughness^2.
// =============================================================================

const DELTA_ALPHA: f32 = 1e-3; // PBRT-v4 "EffectivelySmooth"

struct BsdfParams {
    base: vec3f,
    metallic: f32,
    alpha: f32,
    ior: f32,
    transmission: f32,
    clearcoat: f32,
    cc_alpha: f32,
    emission: vec3f,
    trn: vec3f,
    f0: vec3f,
    f0_diel: f32,
    w_diff: f32,
    w_spec: f32,
    w_trans: f32,
    spec_delta: bool,
    trans_delta: bool,
    cc_delta: bool,
    two_sided_frame: bool, // false for transmissive materials (frame keeps the outward normal)
}

// ---------------------------------------------------------------- Fresnel ---

fn schlick_weight(cos_t: f32) -> f32 {
    let m = clamp(1.0 - cos_t, 0.0, 1.0);
    let m2 = m * m;
    return m2 * m2 * m;
}

fn fresnel_schlick(f0: vec3f, cos_t: f32) -> vec3f {
    return f0 + (1.0 - f0) * schlick_weight(cos_t);
}

// Exact unpolarized Fresnel reflectance (PBRT-v4 FrDielectric).
// eta = n_inside / n_outside, cos_i against the outward normal.
fn fresnel_dielectric(cos_in: f32, eta_in: f32) -> f32 {
    var cos_i = clamp(cos_in, -1.0, 1.0);
    var eta = eta_in;
    if (cos_i < 0.0) {
        eta = 1.0 / eta;
        cos_i = -cos_i;
    }
    let sin2_i = 1.0 - cos_i * cos_i;
    let sin2_t = sin2_i / (eta * eta);
    if (sin2_t >= 1.0) {
        return 1.0; // total internal reflection
    }
    let cos_t = sqrt(max(0.0, 1.0 - sin2_t));
    let r_parl = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let r_perp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    return 0.5 * (r_parl * r_parl + r_perp * r_perp);
}

struct Refraction {
    ok: bool,
    etap: f32,
    wt: vec3f,
}

// Snell's law (PBRT-v4 Refract). wi points away from the surface.
fn refract_dir(wi: vec3f, n_in: vec3f, eta_in: f32) -> Refraction {
    var n = n_in;
    var eta = eta_in;
    var cos_i = dot(n, wi);
    if (cos_i < 0.0) {
        eta = 1.0 / eta;
        cos_i = -cos_i;
        n = -n;
    }
    let sin2_i = max(0.0, 1.0 - cos_i * cos_i);
    let sin2_t = sin2_i / (eta * eta);
    if (sin2_t >= 1.0) {
        return Refraction(false, eta, vec3f(0.0));
    }
    let cos_t = sqrt(max(0.0, 1.0 - sin2_t));
    return Refraction(true, eta, -wi / eta + (cos_i / eta - cos_t) * n);
}

fn fresnel_mixed(f_ior: f32, base: vec3f, metallic: f32, cos_t: f32) -> vec3f {
    return mix(vec3f(f_ior), fresnel_schlick(base, cos_t), metallic);
}

// -------------------------------------------------------------------- GGX ---

fn ggx_d(wm: vec3f, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let c2 = wm.z * wm.z;
    let d = c2 * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn ggx_lambda(w: vec3f, alpha: f32) -> f32 {
    let c2 = w.z * w.z;
    if (c2 <= 0.0) {
        return 1e30;
    }
    let tan2 = max(0.0, 1.0 - c2) / c2;
    return 0.5 * (sqrt(1.0 + alpha * alpha * tan2) - 1.0);
}

fn ggx_g1(w: vec3f, alpha: f32) -> f32 {
    return 1.0 / (1.0 + ggx_lambda(w, alpha));
}

fn ggx_g2(wo: vec3f, wi: vec3f, alpha: f32) -> f32 {
    return 1.0 / (1.0 + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha));
}

// Distribution of visible normals D_w(wm) (Heitz 2018 eq. 3).
fn ggx_pdf_visible(w: vec3f, wm: vec3f, alpha: f32) -> f32 {
    return ggx_g1(w, alpha) / max(abs(w.z), 1e-8) * ggx_d(wm, alpha) * abs(dot(w, wm));
}

// Heitz 2018, isotropic; w may be in either hemisphere (mirrored up first).
fn ggx_sample_visible(w: vec3f, alpha: f32, u: vec2f) -> vec3f {
    var vh = normalize(vec3f(alpha * w.x, alpha * w.y, w.z));
    if (vh.z < 0.0) {
        vh = -vh;
    }
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-vh.y, vh.x, 0.0) * inverseSqrt(max(lensq, 1e-30)), lensq > 1e-12);
    let t2 = cross(vh, t1);
    let r = sqrt(u.x);
    let phi = TWO_PI * u.y;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
    let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(vec3f(alpha * nh.x, alpha * nh.y, max(1e-6, nh.z)));
}

// ------------------------------------------------------------------ set up --

fn material_base_color(m: Material, uv: vec2f) -> vec3f {
    var base = m.base_color.rgb;
    if ((material_flags(m) & MAT_FLAG_CHECKER) != 0u) {
        let c = floor(uv * m.coat.z);
        if ((i32(c.x) + i32(c.y)) % 2 != 0) {
            base = m.checker.rgb;
        }
    }
    return base;
}

fn make_bsdf(m: Material, uv: vec2f) -> BsdfParams {
    var b: BsdfParams;
    b.base = clamp(material_base_color(m, uv), vec3f(0.0), vec3f(1.0));
    b.metallic = clamp(m.pbr.x, 0.0, 1.0);
    let rough = clamp(m.pbr.y, 0.0, 1.0);
    b.alpha = rough * rough;
    b.ior = max(m.pbr.z, 1.0001);
    b.transmission = clamp(m.pbr.w, 0.0, 1.0);
    b.clearcoat = clamp(m.coat.x, 0.0, 1.0);
    let ccr = clamp(m.coat.y, 0.0, 1.0);
    b.cc_alpha = ccr * ccr;
    b.emission = m.emission.rgb;
    b.trn = clamp(m.translucency.rgb, vec3f(0.0), vec3f(1.0));
    let r0 = (b.ior - 1.0) / (b.ior + 1.0);
    b.f0_diel = r0 * r0;
    b.f0 = mix(vec3f(b.f0_diel), b.base, b.metallic);
    b.w_trans = b.transmission * (1.0 - b.metallic);
    b.w_spec = 1.0 - b.w_trans;
    b.w_diff = (1.0 - b.metallic) * (1.0 - b.transmission);
    b.spec_delta = b.alpha < DELTA_ALPHA;
    b.trans_delta = b.alpha < DELTA_ALPHA;
    b.cc_delta = b.cc_alpha < DELTA_ALPHA;
    b.two_sided_frame = b.w_trans <= 0.0;
    return b;
}

fn diffuse_transmit_prob(b: BsdfParams) -> f32 {
    let lt = luminance(b.base * b.trn);
    let lr = luminance(b.base * (1.0 - b.trn));
    return select(0.0, lt / (lt + lr), (lt + lr) > 0.0);
}

fn bsdf_has_non_delta(b: BsdfParams) -> bool {
    return (b.w_diff > 0.0 && max3(b.base) > 0.0) || (b.w_spec > 0.0 && !b.spec_delta) || (b.w_trans > 0.0 && !b.trans_delta) || (b.clearcoat > 0.0 && !b.cc_delta);
}

// Lobe selection probabilities (diffuse, specular, transmission, clearcoat):
// functions of wo only so that sampling and evaluation agree.
fn lobe_probabilities(b: BsdfParams, wo: vec3f) -> vec4f {
    if (wo.z <= 0.0) {
        // Only possible inside a dielectric.
        return select(vec4f(0.0), vec4f(0.0, 0.0, 1.0, 0.0), b.w_trans > 0.0);
    }
    let fcc = fresnel_dielectric(wo.z, 1.5);
    let cc_att = 1.0 - b.clearcoat * fcc;
    let fd = fresnel_dielectric(wo.z, b.ior);
    let e_diff = b.w_diff * luminance(b.base) * (1.0 - fd) * cc_att;
    let e_spec = b.w_spec * luminance(fresnel_mixed(fd, b.base, b.metallic, wo.z)) * cc_att;
    let e_trans = b.w_trans * cc_att;
    let e_cc = b.clearcoat * fcc;
    let e = max(vec4f(e_diff, e_spec, e_trans, e_cc), vec4f(0.0));
    let s = e.x + e.y + e.z + e.w;
    return select(vec4f(0.0), e / s, s > 0.0);
}

fn clearcoat_attenuation(b: BsdfParams, wo: vec3f, wi: vec3f) -> f32 {
    if (b.clearcoat <= 0.0) {
        return 1.0;
    }
    return (1.0 - b.clearcoat * fresnel_dielectric(abs(wo.z), 1.5)) * (1.0 - b.clearcoat * fresnel_dielectric(abs(wi.z), 1.5));
}

struct Eval {
    f: vec3f,
    pdf: f32,
}

// Rough dielectric (PBRT-v4 DielectricBxDF::f / PDF), radiance transport.
fn dielectric_rough_eval(b: BsdfParams, wo: vec3f, wi: vec3f) -> Eval {
    var r = Eval(vec3f(0.0), 0.0);
    let eta = b.ior;
    let cos_o = wo.z;
    let cos_i = wi.z;
    let is_reflect = cos_i * cos_o > 0.0;
    var etap = 1.0;
    if (!is_reflect) {
        etap = select(1.0 / eta, eta, cos_o > 0.0);
    }
    var wm = wi * etap + wo;
    if (cos_i == 0.0 || cos_o == 0.0 || dot(wm, wm) == 0.0) {
        return r;
    }
    wm = normalize(wm);
    if (wm.z < 0.0) {
        wm = -wm;
    }
    if (dot(wm, wi) * cos_i < 0.0 || dot(wm, wo) * cos_o < 0.0) {
        return r; // back-facing microfacet
    }
    let fr = fresnel_dielectric(dot(wo, wm), eta);
    let tr = 1.0 - fr;
    if (is_reflect) {
        r.pdf = ggx_pdf_visible(wo, wm, b.alpha) / (4.0 * abs(dot(wo, wm))) * fr;
        r.f = vec3f(ggx_d(wm, b.alpha) * ggx_g2(wo, wi, b.alpha) * fr / abs(4.0 * cos_i * cos_o));
        return r;
    }
    let s = dot(wi, wm) + dot(wo, wm) / etap;
    let denom = s * s * cos_i * cos_o;
    let dwm_dwi = abs(dot(wi, wm)) / (s * s);
    r.pdf = ggx_pdf_visible(wo, wm, b.alpha) * dwm_dwi * tr;
    var ft = tr * ggx_d(wm, b.alpha) * ggx_g2(wo, wi, b.alpha) * abs(dot(wi, wm) * dot(wo, wm) / denom);
    ft /= etap * etap; // radiance scaling across the interface
    r.f = vec3f(ft) * b.base;
    return r;
}

fn microfacet_reflection_eval(ior: f32, base: vec3f, metallic: f32, alpha: f32, wo: vec3f, wi: vec3f) -> Eval {
    let wm = normalize(wo + wi);
    let d = ggx_d(wm, alpha);
    let c = dot(wo, wm);
    let pdf = ggx_pdf_visible(wo, wm, alpha) / (4.0 * max(c, 1e-8));
    let f = fresnel_mixed(fresnel_dielectric(c, ior), base, metallic, c);
    return Eval(f * (d * ggx_g2(wo, wi, alpha) / (4.0 * wo.z * wi.z)), pdf);
}

// Sum of all NON-delta lobes and their mixture pdf (includes the lobe
// selection probabilities). Local frame; f excludes the cosine.
fn bsdf_eval(b: BsdfParams, wo: vec3f, wi: vec3f) -> Eval {
    var out = Eval(vec3f(0.0), 0.0);
    let p = lobe_probabilities(b, wo);
    let cc_att = clearcoat_attenuation(b, wo, wi);
    let both_up = wo.z > 0.0 && wi.z > 0.0;
    if (wo.z > 0.0 && b.w_diff > 0.0 && wi.z != 0.0) {
        let fd = (1.0 - fresnel_dielectric(wo.z, b.ior)) * (1.0 - fresnel_dielectric(abs(wi.z), b.ior));
        let qt = diffuse_transmit_prob(b);
        if (wi.z > 0.0) {
            out.f += cc_att * b.w_diff * fd * b.base * (1.0 - b.trn) * INV_PI;
            out.pdf += p.x * (1.0 - qt) * wi.z * INV_PI;
        } else if (qt > 0.0) {
            out.f += cc_att * b.w_diff * fd * b.base * b.trn * INV_PI;
            out.pdf += p.x * qt * (-wi.z) * INV_PI;
        }
    }
    if (both_up) {
        if (b.w_spec > 0.0 && !b.spec_delta) {
            let e = microfacet_reflection_eval(b.ior, b.base, b.metallic, b.alpha, wo, wi);
            out.f += cc_att * b.w_spec * e.f;
            out.pdf += p.y * e.pdf;
        }
        if (b.clearcoat > 0.0 && !b.cc_delta) {
            let e = microfacet_reflection_eval(1.5, vec3f(0.0), 0.0, b.cc_alpha, wo, wi);
            out.f += b.clearcoat * e.f;
            out.pdf += p.w * e.pdf;
        }
    }
    if (b.w_trans > 0.0 && !b.trans_delta) {
        let e = dielectric_rough_eval(b, wo, wi);
        out.f += cc_att * b.w_trans * e.f;
        out.pdf += p.z * e.pdf;
    }
    return out;
}

struct BsdfSample {
    ok: bool,
    wi: vec3f,     // local frame
    weight: vec3f, // f |cos| / pdf (includes lobe selection)
    pdf: f32,      // mixture pdf of the non-delta lobes, or selection pdf of a delta event
    is_delta: bool,
    is_transmission: bool,
    etap: f32,     // relative IOR crossed (1 for reflection)
}

fn bsdf_sample(b: BsdfParams, wo: vec3f) -> BsdfSample {
    var s = BsdfSample(false, vec3f(0.0, 0.0, 1.0), vec3f(0.0), 0.0, false, false, 1.0);
    let p = lobe_probabilities(b, wo);
    let u = rnd();
    let u2 = rnd2();
    let uc = rnd();
    var lobe: i32;
    if (u < p.x) {
        lobe = 0;
    } else if (u < p.x + p.y) {
        lobe = 1;
    } else if (u < p.x + p.y + p.z) {
        lobe = 2;
    } else if (p.w > 0.0) {
        lobe = 3;
    } else {
        return s;
    }

    if (lobe == 0) {
        s.wi = sample_cosine_hemisphere(u2);
        if (uc < diffuse_transmit_prob(b)) {
            s.wi.z = -s.wi.z; // thin sheet transmission
        }
    } else if (lobe == 1) {
        if (b.spec_delta) {
            s.wi = vec3f(-wo.x, -wo.y, wo.z);
            s.ok = true;
            s.is_delta = true;
            s.pdf = p.y;
            s.weight = clearcoat_attenuation(b, wo, s.wi) * b.w_spec * fresnel_mixed(fresnel_dielectric(wo.z, b.ior), b.base, b.metallic, wo.z) / p.y;
            return s;
        }
        let wm = ggx_sample_visible(wo, b.alpha, u2);
        s.wi = reflect(-wo, wm);
    } else if (lobe == 3) {
        if (b.cc_delta) {
            s.wi = vec3f(-wo.x, -wo.y, wo.z);
            s.ok = true;
            s.is_delta = true;
            s.pdf = p.w;
            s.weight = vec3f(b.clearcoat * fresnel_dielectric(wo.z, 1.5) / p.w);
            return s;
        }
        let wm = ggx_sample_visible(wo, b.cc_alpha, u2);
        s.wi = reflect(-wo, wm);
    } else {
        let eta = b.ior;
        if (b.trans_delta) {
            let fr = fresnel_dielectric(wo.z, eta);
            let tr = 1.0 - fr;
            if (uc < fr / (fr + tr)) {
                s.wi = vec3f(-wo.x, -wo.y, wo.z);
                s.ok = true;
                s.is_delta = true;
                s.pdf = p.z * fr / (fr + tr);
                s.weight = vec3f(clearcoat_attenuation(b, wo, s.wi) * b.w_trans / p.z);
                return s;
            }
            let rf = refract_dir(wo, vec3f(0.0, 0.0, 1.0), eta);
            if (!rf.ok) {
                return s;
            }
            s.wi = rf.wt;
            s.ok = true;
            s.is_delta = true;
            s.is_transmission = true;
            s.etap = rf.etap;
            s.pdf = p.z * tr / (fr + tr);
            s.weight = clearcoat_attenuation(b, wo, s.wi) * b.w_trans * b.base / (rf.etap * rf.etap * p.z);
            return s;
        }
        let wm = ggx_sample_visible(wo, b.alpha, u2);
        let fr = fresnel_dielectric(dot(wo, wm), eta);
        if (uc < fr) {
            s.wi = reflect(-wo, wm);
            if (s.wi.z * wo.z <= 0.0) {
                return s;
            }
        } else {
            let rf = refract_dir(wo, wm, eta);
            if (!rf.ok || rf.wt.z * wo.z >= 0.0 || rf.wt.z == 0.0) {
                return s;
            }
            s.wi = rf.wt;
            s.is_transmission = true;
            s.etap = rf.etap;
        }
    }
    if (lobe != 0 && lobe != 2 && (s.wi.z <= 0.0 || wo.z <= 0.0)) {
        return s;
    }
    let e = bsdf_eval(b, wo, s.wi);
    if (e.pdf <= 0.0) {
        return s;
    }
    s.ok = true;
    s.pdf = e.pdf;
    s.weight = e.f * abs(s.wi.z) / e.pdf;
    return s;
}

// Albedo used as denoiser guide / demodulation (approximate directional albedo).
fn bsdf_guide_albedo(b: BsdfParams) -> vec3f {
    let a = b.base * b.w_diff + b.f0 * b.metallic + vec3f(b.w_trans);
    return clamp(a + vec3f(b.f0_diel) * (1.0 - b.metallic) * (1.0 - b.w_trans), vec3f(0.0), vec3f(1.0));
}
