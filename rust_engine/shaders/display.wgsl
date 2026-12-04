// =============================================================================
// display.wgsl - full screen pass: estimate (+ optional denoised blend),
// exposure, tonemapping (Linear / Reinhard / ACES Hill fit), sRGB, debug views,
// box down-sampling when the internal resolution exceeds the window (e.g. a 4K
// render shown in a smaller window) and the touch controls overlay.
// =============================================================================

struct DisplayParams {
    sizes: vec4f,    // internal width, height, target width, height
    tone: vec4f,     // x = exposure multiplier, y = tonemapper, z = debug view, w = denoise blend
    flags: vec4u,    // x = hold valid, y = encode sRGB in the shader, z = denoised image valid, w = spp heatmap scale
    joystick: vec4f, // xy = centre (target px), z = radius, w = visible
    knob: vec4f,     // xy = knob position, z = progress (0..1), w = show progress bar
    buttons: vec4f,  // xy = "up" button centre, zw = "down" button centre
    button_r: vec4f, // x = radius, y = up pressed, z = down pressed, w = buttons visible
    denoise_fade: vec4f, // x = display noise (8-bit levels) with no filtering, y = with full filtering, z = min samples, w = clamp (standard errors)
    bloom: vec4f,        // x = glare strength (0 = off), y = block size of the bloom image
}

@group(0) @binding(0) var<uniform> dp: DisplayParams;
@group(0) @binding(1) var history: texture_2d_array<f32>;
@group(0) @binding(2) var hold: texture_2d_array<f32>;
@group(0) @binding(3) var dn_tex: texture_2d<f32>;
@group(0) @binding(4) var nd_tex: texture_2d<f32>;
@group(0) @binding(5) var albedo_tex: texture_2d<f32>;
@group(0) @binding(6) var mask_tex: texture_2d<f32>;
@group(0) @binding(7) var bloom_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    // Full screen triangle.
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return VsOut(vec4f(uv * 2.0 - 1.0, 0.0, 1.0));
}

fn aces_hill(c: vec3f) -> vec3f {
    // Stephen Hill's ACES fit (BakingLab, MIT): sRGB -> ACES, RRT+ODT, back.
    let v = vec3f(dot(vec3f(0.59719, 0.35458, 0.04823), c), dot(vec3f(0.07600, 0.90834, 0.01566), c), dot(vec3f(0.02840, 0.13383, 0.83777), c));
    let r = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
    let o = vec3f(dot(vec3f(1.60475, -0.53108, -0.07367), r), dot(vec3f(-0.10208, 1.10813, -0.00605), r), dot(vec3f(-0.00327, -0.07276, 1.07602), r));
    return clamp(o, vec3f(0.0), vec3f(1.0));
}

fn heat(t: f32) -> vec3f {
    let x = clamp(t, 0.0, 1.0);
    return clamp(vec3f(1.5 - abs(4.0 * x - 3.0), 1.5 - abs(4.0 * x - 2.0), 1.5 - abs(4.0 * x - 1.0)), vec3f(0.0), vec3f(1.0));
}

fn pixel_color(q: vec2i) -> vec3f {
    let view = u32(dp.tone.z);
    let e = pixel_estimate(q, dp.flags.x != 0u);
    if (view == 1u) {
        return textureLoad(albedo_tex, q, 0).rgb;
    }
    if (view == 2u) {
        return textureLoad(nd_tex, q, 0).xyz * 0.5 + 0.5;
    }
    if (view == 3u) {
        let d = textureLoad(nd_tex, q, 0).w;
        return vec3f(select(0.0, 1.0 / (1.0 + 0.1 * d), d > 0.0));
    }
    if (view == 4u) {
        // Relative standard error of the estimate (green < 1 %, red >= 10 %).
        let rel = sqrt(e.var_mean) / max(luminance(e.mean), 1e-3);
        return heat(log(max(rel, 1e-4) * 1000.0) / log(1000.0));
    }
    if (view == 5u) {
        return heat(e.count / max(f32(dp.flags.w), 1.0));
    }
    if (view == 6u) {
        return select(vec3f(0.1, 0.6, 0.1), vec3f(0.8, 0.2, 0.1), textureLoad(mask_tex, q, 0).r > 0.5);
    }
    var c = e.mean;
    if (dp.flags.z != 0u && dp.tone.w > 0.0) {
        // The denoiser only acts where the noise is visible on screen. The
        // pixel's standard error is carried through exposure, tonemapping and
        // sRGB encoding and measured in 8-bit levels: below ~1 level the
        // unbiased estimate is shown as is (filtering could only add bias),
        // so a converged image loses no detail.
        let rel = sqrt(e.var_mean) / max(luminance(e.mean), 1e-4);
        let shown = linear_to_srgb(tonemap(e.mean));
        let noisy = linear_to_srgb(tonemap(e.mean * (1.0 + rel)));
        let levels = 255.0 * max3(abs(noisy - shown));
        var fade = smoothstep(dp.denoise_fade.x, dp.denoise_fade.y, levels);
        if (e.count < dp.denoise_fade.z) {
            fade = 1.0;
        }
        let a = demod_albedo(textureLoad(albedo_tex, q, 0).rgb);
        var dn = textureLoad(dn_tex, q, 0).rgb * a;
        if (dp.denoise_fade.w > 0.0) {
            // Confidence clamp: the filtered value must stay within k standard
            // errors of the pixel's own estimate. With few samples this leaves
            // the filter free; as samples accumulate it pins the result to the
            // unbiased estimate (e.g. anti-aliased light edges are not blurred).
            // The variance estimate itself is unreliable with few samples, so
            // the interval widens there: k(n) = k * (1 + 32 / n).
            let k = dp.denoise_fade.w * (1.0 + 32.0 / max(e.count, 1.0)) * rel;
            dn = clamp(dn, e.mean * max(1.0 - k, 0.0), e.mean * (1.0 + k));
        }
        c = mix(c, dn, dp.tone.w * fade);
    }
    return c;
}

fn tonemap(c_in: vec3f) -> vec3f {
    let c = max(c_in, vec3f(0.0)) * dp.tone.x;
    let op = u32(dp.tone.y);
    if (op == 1u) {
        return c / (1.0 + luminance(c));
    }
    if (op == 2u) {
        return aces_hill(c);
    }
    return clamp(c, vec3f(0.0), vec3f(1.0));
}

fn ring(p: vec2f, c: vec2f, r: f32, width: f32) -> f32 {
    return 1.0 - smoothstep(width * 0.5, width * 0.5 + 1.5, abs(length(p - c) - r));
}

fn disk(p: vec2f, c: vec2f, r: f32) -> f32 {
    return 1.0 - smoothstep(r - 1.5, r, length(p - c));
}

// Lens glare at internal pixel q (bilinear in the down-sampled image).
fn bloom_at(q: vec2i) -> vec3f {
    let size = vec2i(textureDimensions(bloom_tex));
    let f = (vec2f(q) + 0.5) / dp.bloom.y - 0.5;
    let b = vec2i(floor(f));
    let w = f - floor(f);
    let l = size - 1;
    let c00 = textureLoad(bloom_tex, clamp(b, vec2i(0), l), 0).rgb;
    let c10 = textureLoad(bloom_tex, clamp(b + vec2i(1, 0), vec2i(0), l), 0).rgb;
    let c01 = textureLoad(bloom_tex, clamp(b + vec2i(0, 1), vec2i(0), l), 0).rgb;
    let c11 = textureLoad(bloom_tex, clamp(b + vec2i(1, 1), vec2i(0), l), 0).rgb;
    return mix(mix(c00, c10, w.x), mix(c01, c11, w.x), w.y);
}

// Display colour of one internal pixel (tonemapped unless a debug view).
fn shaded(q: vec2i) -> vec3f {
    var pc = pixel_color(q);
    if (u32(dp.tone.z) != 0u) {
        return pc;
    }
    if (dp.bloom.x > 0.0) {
        pc = mix(pc, bloom_at(q), dp.bloom.x);
    }
    return tonemap(pc);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let target_px = in.pos.xy;
    let internal = dp.sizes.xy;
    let ratio = internal / dp.sizes.zw;
    var c = vec3f(0.0);
    if (ratio.x < 0.999 && ratio.y < 0.999) {
        // Up-sampling (e.g. a phone at 50 % internal resolution): bilinear
        // filter between the 4 nearest internal pixels, after tonemapping,
        // instead of blocky nearest neighbour.
        let f = target_px * ratio - 0.5;
        let b = vec2i(floor(f));
        let w = f - floor(f);
        let lim = vec2i(internal) - 1;
        let c00 = shaded(clamp(b, vec2i(0), lim));
        let c10 = shaded(clamp(b + vec2i(1, 0), vec2i(0), lim));
        let c01 = shaded(clamp(b + vec2i(0, 1), vec2i(0), lim));
        let c11 = shaded(clamp(b + vec2i(1, 1), vec2i(0), lim));
        c = mix(mix(c00, c10, w.x), mix(c01, c11, w.x), w.y);
    } else {
        // Box filter over the footprint of this window pixel (down-sampling,
        // e.g. a 4K render in a smaller window).
        let start = target_px * ratio - 0.5 * ratio;
        let taps = vec2i(clamp(ceil(ratio), vec2f(1.0), vec2f(4.0)));
        for (var j = 0; j < taps.y; j++) {
            for (var i = 0; i < taps.x; i++) {
                let f = start + (vec2f(f32(i), f32(j)) + 0.5) * ratio / vec2f(taps);
                c += shaded(clamp(vec2i(floor(f)), vec2i(0), vec2i(internal) - 1));
            }
        }
        c /= f32(taps.x * taps.y);
    }

    // Touch controls overlay (mobile).
    if (dp.joystick.w > 0.5) {
        let r = dp.joystick.z;
        c = mix(c, vec3f(1.0), 0.35 * ring(target_px, dp.joystick.xy, r, 3.0));
        c = mix(c, vec3f(1.0), 0.45 * disk(target_px, dp.knob.xy, r * 0.38));
    }
    if (dp.button_r.w > 0.5) {
        let br = dp.button_r.x;
        c = mix(c, vec3f(1.0), select(0.25, 0.55, dp.button_r.y > 0.5) * disk(target_px, dp.buttons.xy, br));
        c = mix(c, vec3f(1.0), select(0.25, 0.55, dp.button_r.z > 0.5) * disk(target_px, dp.buttons.zw, br));
        // Arrow glyphs: a small triangle in each button.
        let pu = (target_px - dp.buttons.xy) / br;
        let pd = (target_px - dp.buttons.zw) / br;
        let tri_up = select(0.0, 1.0, pu.y > -0.35 && pu.y < 0.3 && abs(pu.x) < (pu.y + 0.35) * 0.7);
        let tri_dn = select(0.0, 1.0, pd.y < 0.35 && pd.y > -0.3 && abs(pd.x) < (0.35 - pd.y) * 0.7);
        c = mix(c, vec3f(0.1), 0.8 * max(tri_up, tri_dn));
    }
    if (dp.knob.w > 0.5) {
        // Progress bar (samples or converged pixels) along the bottom edge.
        if (target_px.y > dp.sizes.w - 4.0) {
            let filled = target_px.x < dp.knob.z * dp.sizes.z;
            c = mix(c, select(vec3f(0.2), vec3f(0.3, 0.8, 1.0), filled), 0.8);
        }
    }
    if (dp.flags.y != 0u) {
        c = linear_to_srgb(c);
    }
    return vec4f(c, 1.0);
}
