// =============================================================================
// bake.wgsl - fills the pre-computed lighting cache (cache.wgsl).
//
// Every thread shoots one ray from a uniformly random point of the scene
// bounds in a uniformly random direction, so every surface that can be seen
// from anywhere in the scene (not only from the camera) receives samples.
// At the first front-facing diffuse hit it estimates E / pi with a full path:
// next event estimation + one cosine sampled path traced to the end (MIS
// between the two, as in the integrator), and adds it to the cell.
// =============================================================================

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let thread = gid.x;
    if (thread >= cache_params.info.z) {
        return;
    }
    let pixel_seed = pcg_hash(thread ^ pcg_hash(cache_params.info.y));
    sampler_begin(cache_params.info.x, pixel_seed, pcg_hash(pixel_seed ^ pcg_hash(cache_params.info.x)));

    let u = vec3f(rnd(), rnd(), rnd());
    let ro = mix(cache_params.bmin.xyz, cache_params.bmax.xyz, u);
    let v = rnd2();
    let z = 1.0 - 2.0 * v.x;
    let r = sqrt(max(0.0, 1.0 - z * z));
    let rd = vec3f(r * cos(TWO_PI * v.y), r * sin(TWO_PI * v.y), z);

    let hit = trace_closest(ro, rd, RAY_TMAX);
    if (hit.inst == NO_HIT) {
        return;
    }
    let si = surface_from_hit(rd, hit);
    if (!si.front) {
        return;
    }
    let mat = materials[si.material];
    let bsdf = make_bsdf(shade_material(si, mat), si.uv);
    if (!cache_material_ok(bsdf)) {
        return;
    }
    // Analytic emitters closer than the surface hide it.
    if (fp.counts.y > 0u && intersect_emitters(ro, rd, hit.t).index >= 0) {
        return;
    }
    let n = si.ng;
    let frame = make_frame(n);
    let use_nee = (fp.frame.z & FLAG_NEE) != 0u;
    let use_mis = use_nee && (fp.frame.z & FLAG_MIS) != 0u;
    var e = vec3f(0.0);
    if (use_nee) {
        let ls = sample_light(si.p);
        let cos_l = dot(ls.wi, n);
        if (ls.ok && ls.pdf > 0.0 && max3(ls.li) > 0.0 && cos_l > 0.0) {
            let tmax = select(ls.dist * (1.0 - 1e-4), RAY_TMAX, ls.dist >= RAY_TMAX);
            if (!trace_occluded(offset_ray(si.p, n), ls.wi, tmax)) {
                let w = select(power_heuristic(ls.pdf, cos_l * INV_PI), 1.0, ls.is_delta || !use_mis || (fp.frame.z & FLAG_RIS) != 0u);
                e += ls.li * (cos_l * INV_PI * w / ls.pdf);
            }
        }
    }
    let wl = sample_cosine_hemisphere(rnd2());
    let wi = normalize(to_world(frame, wl));
    if (wl.z > 0.0) {
        e += trace_path_ex(offset_ray(si.p, n), wi, 1u, false, wl.z * INV_PI, false);
    }
    if (is_valid_radiance(e)) {
        cache_insert(si.p, n, e);
    }
}
