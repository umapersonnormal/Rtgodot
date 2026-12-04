// =============================================================================
// integrator.wgsl - unidirectional Monte Carlo path tracer (port of
// integrator.glslinc). Estimates the rendering equation (Kajiya 1986)
//   L(x, wo) = Le(x, wo) + Integral f(x, wi, wo) L(x', -wi) |cos theta_i| dwi
// with BSDF importance sampling, next event estimation with shadow rays,
// multiple importance sampling (power heuristic, Veach 1997), Russian roulette
// (Arvo & Kirk 1990) with eta scaling (PBRT-v4) and Beer-Lambert absorption
// inside transmissive objects.
// =============================================================================

const RIS_CANDIDATES: u32 = 8u;

fn add_contribution(radiance: ptr<function, vec3f>, c_in: vec3f, depth: u32) {
    var c = c_in;
    let clamp_lum = fp.lighting.z;
    if (clamp_lum > 0.0 && depth > 0u) {
        // Optional firefly suppression (biased, off by default).
        let lum = luminance(c);
        if (lum > clamp_lum) {
            c *= clamp_lum / lum;
        }
    }
    *radiance += max(c, vec3f(0.0));
}

fn trace_path(ro: vec3f, rd: vec3f) -> vec3f {
    return trace_path_ex(ro, rd, 0u, true, 0.0, (fp.frame.z & FLAG_CACHE) != 0u);
}

// depth0 / full_weight0 / prev_pdf0: state of a path continued from an
// existing vertex (the bake); use_cache: stop at diffuse vertices and read
// the pre-computed lighting (cache.wgsl).
fn trace_path_ex(ro_in: vec3f, rd_in: vec3f, depth0: u32, full_weight0: bool, prev_pdf0: f32, use_cache: bool) -> vec3f {
    var ro = ro_in;
    var rd = rd_in;
    let use_nee = (fp.frame.z & FLAG_NEE) != 0u;
    let use_mis = use_nee && (fp.frame.z & FLAG_MIS) != 0u;
    let use_rr = (fp.frame.z & FLAG_RR) != 0u;
    let max_bounces = fp.frame.y;

    var radiance = vec3f(0.0);
    var beta = vec3f(1.0);
    var eta_scale = 1.0;
    // After camera and delta vertices emitters found by the path count fully.
    var full_weight = full_weight0;
    var prev_pdf = prev_pdf0;
    var medium = -1; // material index of the absorbing medium we are in
    var depth = depth0;

    loop {
        let hit = trace_closest(ro, rd, RAY_TMAX);
        let found = hit.inst != NO_HIT;
        let t_scene = select(RAY_TMAX, hit.t, found);
        var em = EmitterHit(-1, t_scene);
        // With resampled light selection, emitters reached by BSDF rays have
        // MIS weight 0: only camera / mirror paths need to see them (this
        // skips a loop over every street light for most rays).
        if (fp.counts.y > 0u && (full_weight || (fp.frame.z & FLAG_RIS) == 0u)) {
            em = intersect_emitters(ro, rd, t_scene);
        }
        let t_surf = select(t_scene, em.t, em.index >= 0);

        // ---- absorbing medium (inside a dielectric) ---------------------------
        if (medium >= 0) {
            let sa = materials[u32(medium)].absorption.rgb;
            beta *= exp(-sa * min(t_surf, 1.0e30));
            if (max3(beta) <= 0.0) {
                break;
            }
        }

        // ---- analytic emitter (sphere / rectangle light) -----------------------
        if (em.index >= 0) {
            let er = emitter_hit_radiance(u32(em.index), ro, rd, em.t);
            add_contribution(&radiance, beta * er.le * emitter_mis_weight(full_weight, prev_pdf, er.light_pdf), depth);
            break;
        }

        // ---- escaped ---------------------------------------------------------------
        if (!found) {
            if (depth > 0u || (fp.frame.z & FLAG_ENV_VISIBLE) != 0u) {
                add_contribution(&radiance, beta * escaped_radiance(rd, full_weight, prev_pdf), depth);
            }
            break;
        }

        let si = surface_from_hit(rd, hit);
        let mat = materials[si.material];
        let bsdf = make_bsdf(shade_material(si, mat), si.uv);
        let wo_w = -rd;

        // ---- emission ---------------------------------------------------------------
        if (max3(bsdf.emission) > 0.0) {
            let two_sided = (material_flags(mat) & MAT_FLAG_TWO_SIDED_EMISSION) != 0u;
            if (si.front || two_sided) {
                var lp = 0.0;
                if (!full_weight) {
                    lp = emissive_tri_light_pdf(mat, select(1.0, 2.0, two_sided), hit.t, abs(dot(si.ng, wo_w)));
                }
                add_contribution(&radiance, beta * bsdf.emission * emitter_mis_weight(full_weight, prev_pdf, lp), depth);
            }
        }

        if (depth >= max_bounces) {
            break;
        }

        // ---- pre-computed lighting ----------------------------------------------------
        // Only after a rough bounce (never seen directly or in a mirror) and
        // farther than two cells (contact shadows and corners stay traced).
        if (use_cache && !full_weight && prev_pdf <= CACHE_MAX_PDF && si.front && medium < 0 && hit.t > 2.0 * cache_cell_size()
            && cache_material_ok(bsdf)) {
            let cached = cache_lookup(si.p, si.ng);
            if (cached.w > 0.0) {
                add_contribution(&radiance, beta * bsdf_guide_albedo(bsdf) * cached.rgb, depth + 1u);
                break;
            }
        }

        // ---- shading frame --------------------------------------------------------
        var n = si.ns;
        var ng = si.ng;
        if (bsdf.two_sided_frame && !si.front) {
            n = -n;
            ng = -ng;
        }
        var frame = make_frame(n);
        var wo = to_local(frame, wo_w);
        if (bsdf.two_sided_frame && wo.z <= 0.0) {
            // Interpolated normal facing away from the viewer: use the geometric one.
            n = ng;
            frame = make_frame(n);
            wo = to_local(frame, wo_w);
        }

        // ---- next event estimation ------------------------------------------------
        if (use_nee && bsdf_has_non_delta(bsdf) && (fp.frame.z & FLAG_RIS) != 0u) {
            // Resampled importance sampling (Talbot et al. 2005): draw
            // RIS_CANDIDATES lights from the power based distribution, keep one
            // with probability proportional to its unshadowed contribution
            // f * cos * Li / pdf. With hundreds of street lights this finds the
            // one in the reflection direction of a glossy surface.
            var w_sum = 0.0;
            var pick = no_light();
            var pick_target = 0.0;
            var pick_contrib = vec3f(0.0);
            for (var c = 0u; c < RIS_CANDIDATES; c++) {
                let cand = sample_light(si.p);
                if (!cand.ok || cand.pdf <= 0.0 || max3(cand.li) <= 0.0) {
                    continue;
                }
                let wi = to_local(frame, cand.wi);
                if (dot(cand.wi, ng) * wi.z <= 0.0) {
                    continue;
                }
                let e = bsdf_eval(bsdf, wo, wi);
                let contrib = e.f * abs(wi.z) * cand.li;
                let target_p = luminance(contrib);
                if (target_p <= 0.0) {
                    continue;
                }
                let w = target_p / cand.pdf;
                w_sum += w;
                if (rnd_pcg() * w_sum < w) {
                    pick = cand;
                    pick_target = target_p;
                    pick_contrib = contrib;
                }
            }
            if (pick_target > 0.0) {
                let side_g = dot(pick.wi, ng);
                let origin = offset_ray(si.p, select(-ng, ng, side_g > 0.0));
                let tmax = select(pick.dist * (1.0 - 1e-4), RAY_TMAX, pick.dist >= RAY_TMAX);
                if (!trace_occluded(origin, pick.wi, tmax)) {
                    add_contribution(&radiance, beta * pick_contrib * (w_sum / (f32(RIS_CANDIDATES) * pick_target)), depth + 1u);
                }
            }
        } else if (use_nee && bsdf_has_non_delta(bsdf)) {
            let ls = sample_light(si.p);
            if (ls.ok && ls.pdf > 0.0 && max3(ls.li) > 0.0) {
                let wi = to_local(frame, ls.wi);
                let e = bsdf_eval(bsdf, wo, wi);
                let side_g = dot(ls.wi, ng);
                if (max3(e.f) > 0.0 && side_g * wi.z > 0.0) {
                    let origin = offset_ray(si.p, select(-ng, ng, side_g > 0.0));
                    let tmax = select(ls.dist * (1.0 - 1e-4), RAY_TMAX, ls.dist >= RAY_TMAX);
                    if (!trace_occluded(origin, ls.wi, tmax)) {
                        let w = select(power_heuristic(ls.pdf, e.pdf), 1.0, ls.is_delta || !use_mis);
                        add_contribution(&radiance, beta * e.f * abs(wi.z) * ls.li * (w / ls.pdf), depth + 1u);
                    }
                }
            }
        }

        // ---- BSDF sampling ------------------------------------------------------------
        let bs = bsdf_sample(bsdf, wo);
        if (!bs.ok) {
            break;
        }
        let wi_w = normalize(to_world(frame, bs.wi));
        let side_g = dot(wi_w, ng);
        if (side_g * bs.wi.z <= 0.0) {
            break; // sampled direction leaks through the geometric surface
        }
        beta *= bs.weight;
        if (max3(beta) <= 0.0) {
            break;
        }
        full_weight = bs.is_delta;
        prev_pdf = bs.pdf;
        if (bs.is_transmission) {
            eta_scale *= bs.etap * bs.etap;
            let entering = dot(wi_w, si.ng) < 0.0;
            medium = select(-1, i32(si.material), entering && (material_flags(mat) & MAT_FLAG_HAS_MEDIUM) != 0u);
        }
        ro = offset_ray(si.p, select(-ng, ng, side_g > 0.0));
        rd = wi_w;

        // ---- Russian roulette ---------------------------------------------------------
        if (use_rr && depth >= fp.frame.w) {
            let q = clamp(max3(beta) * eta_scale, 0.05, 1.0);
            if (rnd() > q) {
                break;
            }
            beta /= q;
        }
        depth += 1u;
    }
    return radiance;
}
