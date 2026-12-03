// =============================================================================
// estimate.wgsl - per-pixel Monte Carlo estimate from the accumulated moments.
// Expects `history` and `hold` (texture_2d_array<f32>) to be declared.
//
// `hold` keeps the temporally reprojected image while the camera was moving.
// When the camera stops, accumulation restarts from zero in `history` (so the
// final image contains no reprojected - possibly biased - samples) and each
// pixel shows whichever of the two has more samples: no visible noise jump,
// and after max-history samples the result is purely the unbiased estimate.
// =============================================================================

struct Estimate {
    mean: vec3f,
    var_mean: f32, // variance of the mean of the luminance
    count: f32,
}

fn load_estimate(tex: texture_2d_array<f32>, p: vec2i) -> Estimate {
    let n = textureLoad(tex, p, 4, 0).r;
    if (n <= 0.0) {
        return Estimate(vec3f(0.0), 0.0, 0.0);
    }
    let mean = vec3f(textureLoad(tex, p, 0, 0).r, textureLoad(tex, p, 1, 0).r, textureLoad(tex, p, 2, 0).r) / n;
    let l = luminance(mean);
    let var_mean = max(0.0, textureLoad(tex, p, 3, 0).r / n - l * l) / n;
    return Estimate(mean, var_mean, n);
}

fn pixel_estimate(p: vec2i, hold_valid: bool) -> Estimate {
    let e = load_estimate(history, p);
    if (hold_valid) {
        let h = load_estimate(hold, p);
        if (h.count > e.count) {
            return h;
        }
    }
    return e;
}

// Albedo used for demodulation, clamped so that division stays stable; the
// display multiplies by the same value, so the result is exact when unfiltered.
fn demod_albedo(a: vec3f) -> vec3f {
    return max(a, vec3f(0.02));
}
