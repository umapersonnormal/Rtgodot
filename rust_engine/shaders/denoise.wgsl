// =============================================================================
// denoise.wgsl - variance-guided edge-avoiding À-Trous wavelet filter
// (Dammertz et al. 2010; SVGF, Schied et al. 2017) on demodulated radiance.
//   mode 0 (prepare): dst = (radiance / albedo, variance of its luminance)
//   mode 1 (iteration with step 2^i): 5x5 B3-spline kernel, weights from
//          normals, depth (relative to the local depth gradient) and luminance
//          (normalized by the pre-filtered standard deviation).
// Because the variance of the estimate falls as 1/N, the luminance weights
// close down as the image converges: the filter switches itself off and the
// converged image is the unfiltered, unbiased Monte Carlo result.
// =============================================================================

@group(1) @binding(0) var history: texture_2d_array<f32>;
@group(1) @binding(1) var hold: texture_2d_array<f32>;
@group(1) @binding(2) var nd_tex: texture_2d<f32>;
@group(1) @binding(3) var albedo_tex: texture_2d<f32>;
@group(1) @binding(4) var src: texture_2d<f32>;
@group(1) @binding(5) var dst: texture_storage_2d<rgba16float, write>;

fn kernel_weight(i: i32) -> f32 {
    let a = abs(i);
    return select(select(1.0 / 16.0, 1.0 / 4.0, a == 1), 3.0 / 8.0, a == 0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let px = vec2i(gid.xy);
    let size = vec2i(fp.resolution.xy);
    if (px.x >= size.x || px.y >= size.y) {
        return;
    }
    if (pass_params.mode == 0u) {
        let e = pixel_estimate(px, (fp.frame.z & FLAG_HOLD_VALID) != 0u);
        let a = demod_albedo(textureLoad(albedo_tex, px, 0).rgb);
        let la = max(luminance(a), 1e-3);
        textureStore(dst, px, vec4f(e.mean / a, e.var_mean / (la * la)));
        return;
    }
    let step = i32(pass_params.step);
    let c = textureLoad(src, px, 0);
    let ndp = textureLoad(nd_tex, px, 0);
    // Pre-filtered (3x3 Gaussian) variance for a more robust luminance sigma.
    var var_f = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(px + vec2i(x, y), vec2i(0), size - 1);
            let g = select(0.5, 0.25, x != 0) * select(0.5, 0.25, y != 0);
            var_f += g * textureLoad(src, q, 0).w;
        }
    }
    let sigma_l = fp.filt.x * sqrt(max(var_f, 0.0)) + 1e-6;
    // Local depth gradient (per pixel) for the depth edge-stopping function.
    let zx = textureLoad(nd_tex, clamp(px + vec2i(1, 0), vec2i(0), size - 1), 0).w;
    let zy = textureLoad(nd_tex, clamp(px + vec2i(0, 1), vec2i(0), size - 1), 0).w;
    let dz = max(abs(zx - ndp.w), abs(zy - ndp.w));
    let lc = luminance(c.rgb);
    var sum = vec3f(0.0);
    var var_sum = 0.0;
    var wsum = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let q = px + vec2i(x, y) * step;
            if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) {
                continue;
            }
            let s = textureLoad(src, q, 0);
            var w = kernel_weight(x) * kernel_weight(y);
            if (x != 0 || y != 0) {
                let ndq = textureLoad(nd_tex, q, 0);
                let sky_p = ndp.w <= 0.0;
                let sky_q = ndq.w <= 0.0;
                if (sky_p != sky_q) {
                    continue;
                }
                if (!sky_p) {
                    w *= pow(max(0.0, dot(ndp.xyz, ndq.xyz)), fp.filt.y);
                    let dist = length(vec2f(f32(x * step), f32(y * step)));
                    w *= exp(-abs(ndp.w - ndq.w) / (fp.filt.z * dz * dist + 1e-3 * ndp.w + 1e-6));
                }
                w *= exp(-abs(luminance(s.rgb) - lc) / sigma_l);
            }
            sum += w * s.rgb;
            var_sum += w * w * s.w;
            wsum += w;
        }
    }
    textureStore(dst, px, vec4f(sum / wsum, var_sum / (wsum * wsum)));
}
