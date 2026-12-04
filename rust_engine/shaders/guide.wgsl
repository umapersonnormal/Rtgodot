// =============================================================================
// guide.wgsl - denoiser / reprojection guides from a deterministic ray through
// the pixel centre: normal (facing the viewer) + distance, and albedo of the
// first non-delta surface (following up to 4 mirror/glass bounces along the
// dominant direction). Recomputed only when the camera or scene changes, and
// stable while samples accumulate (no jitter flicker).
// =============================================================================

@group(1) @binding(0) var out_nd: texture_storage_2d<rgba16float, write>;
@group(1) @binding(1) var out_albedo: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let px = vec2i(gid.xy);
    if (px.x >= i32(fp.resolution.x) || px.y >= i32(fp.resolution.y)) {
        return;
    }
    var ro = fp.cam_pos.xyz;
    var rd = camera_dir(vec2f(px) + 0.5);
    var nd = vec4f(0.0); // depth 0 marks the sky
    var albedo = vec3f(1.0);
    var weight = vec3f(1.0);
    for (var bounce = 0u; bounce < 5u; bounce++) {
        let hit = trace_closest(ro, rd, RAY_TMAX);
        let em = intersect_emitters(ro, rd, select(RAY_TMAX, hit.t, hit.inst != NO_HIT));
        if (em.index >= 0 || hit.inst == NO_HIT) {
            if (bounce == 0u && em.index >= 0) {
                nd = vec4f(-rd, em.t);
            }
            albedo = weight;
            break;
        }
        let si = surface_from_hit(rd, hit);
        let mat = materials[si.material];
        let b = make_bsdf(shade_material(si, mat), si.uv);
        if (bounce == 0u) {
            nd = vec4f(select(-si.ns, si.ns, si.front), hit.t);
        }
        if (max3(b.emission) > 0.0) {
            albedo = weight;
            break;
        }
        if (bsdf_has_non_delta(b) || bounce == 4u) {
            albedo = weight * bsdf_guide_albedo(b);
            break;
        }
        // Delta surface: follow the dominant direction (refraction or reflection).
        let n = select(-si.ns, si.ns, si.front);
        let cos_o = dot(-rd, n);
        let fr = fresnel_dielectric(cos_o, select(1.0 / b.ior, b.ior, si.front));
        if (b.w_trans > 0.5 && fr < 0.5) {
            let eta = select(1.0 / b.ior, b.ior, si.front);
            let r2 = refract_dir(-rd, n, eta);
            if (r2.ok) {
                rd = normalize(r2.wt);
                ro = offset_ray(si.p, -n);
                weight *= b.base;
                continue;
            }
        }
        rd = reflect(rd, n);
        ro = offset_ray(si.p, n);
        weight *= fresnel_schlick(b.f0, max(cos_o, 0.0));
    }
    textureStore(out_nd, px, nd);
    textureStore(out_albedo, px, vec4f(albedo, 1.0));
}
