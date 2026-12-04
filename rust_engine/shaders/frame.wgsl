// =============================================================================
// frame.wgsl - per-frame parameters, per-dispatch parameters, random numbers
// and Monte Carlo sampling routines. Layout mirrored in src/renderer/params.rs.
// =============================================================================

// Flags in fp.frame.z
const FLAG_NEE: u32 = 1u;
const FLAG_MIS: u32 = 2u;
const FLAG_RR: u32 = 4u;
const FLAG_DOF: u32 = 8u;
const FLAG_ENV_VISIBLE: u32 = 16u;
const FLAG_HOLD_VALID: u32 = 32u;
const FLAG_CACHE: u32 = 64u; // read the pre-computed lighting (cache.wgsl)
const FLAG_RIS: u32 = 128u;  // resampled importance sampling of the lights (many lights)

struct FrameParams {
    cam_pos: vec4f,    // xyz eye, w = lens (aperture) radius
    cam_right: vec4f,  // xyz, w = tan(fov_x / 2)
    cam_up: vec4f,     // xyz, w = tan(fov_y / 2)
    cam_fwd: vec4f,    // xyz, w = focus distance
    prev_pos: vec4f,   // previous frame camera (temporal reprojection)
    prev_right: vec4f,
    prev_up: vec4f,
    prev_fwd: vec4f,
    resolution: vec4f, // width, height, 1/width, 1/height
    env: vec4f,        // x = env width, y = env height, z = intensity, w = average f (pdf normalization)
    lighting: vec4f,   // x = environment selection pmf, y = total light power, z = firefly clamp (0 = off)
    filt: vec4f,       // x = denoise luminance sigma, y = normal power, z = depth sigma, w = max temporal history
    adaptive: vec4f,   // x = noise threshold (0 = off), y = minimum samples
    frame: vec4u,      // x = frame seed, y = max bounces, z = flags, w = Russian roulette start depth
    counts: vec4u,     // x = light entries, y = analytic lights, z = instances, w = TLAS root node
    sampling: vec4u,   // x = samples accumulated before this frame (Sobol index base), y = seed salt
}

struct PassParams {
    index: u32, // sample index inside the frame / denoise iteration
    step: u32,  // À-Trous step size
    mode: u32,  // pass specific
    pad: u32,
}

@group(0) @binding(0) var<uniform> fp: FrameParams;
@group(0) @binding(9) var<uniform> sobol_dirs: array<vec4u, 32>; // Joe & Kuo direction numbers, dims 0-3
@group(2) @binding(0) var<uniform> pass_params: PassParams;

// ----------------------------------------------------------------- hashing --

// PCG hash, Jarzynski & Olano 2020, "Hash Functions for GPU Rendering", JCGT 9(3).
fn pcg_hash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// --------------------------------------------------------- sample streams --
// The first SOBOL_DIMS random numbers of every path (pixel jitter, lens, first
// light sample, first BSDF sample) come from an Owen-scrambled, shuffled Sobol
// sequence (Burley 2020, "Practical Hash-based Owen Scrambling", JCGT 9(4)),
// padded in independent 4D groups; later dimensions use PCG. Every pixel's
// estimator stays unbiased while successive samples stay stratified: less
// noise for the same number of samples (an optimization with no quality cost).

const SOBOL_DIMS: u32 = 12u;

var<private> rng_state: u32;
var<private> s_index: u32;
var<private> s_seed: u32;
var<private> s_dim: u32;
var<private> s_group: u32;
var<private> s_vals: vec4f;

fn sobol4(index: u32) -> vec4u {
    var x = vec4u(0u);
    var i = index;
    var b = 0u;
    loop {
        if (i == 0u) {
            break;
        }
        if ((i & 1u) != 0u) {
            x ^= sobol_dirs[b];
        }
        i = i >> 1u;
        b += 1u;
    }
    return x;
}

// Laine-Karras style hash: even multipliers, so each output bit depends only on
// itself and lower bits -> on bit-reversed values a nested uniform (Owen) scramble.
fn lk_permutation(x_in: u32, seed: u32) -> u32 {
    var x = x_in + seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

fn nested_uniform_scramble(x: u32, seed: u32) -> u32 {
    return reverseBits(lk_permutation(reverseBits(x), seed));
}

fn hash_combine(seed: u32, v: u32) -> u32 {
    return seed ^ (v + 0x9e3779b9u + (seed << 6u) + (seed >> 2u));
}

fn shuffled_scrambled_sobol4(index: u32, seed: u32) -> vec4f {
    let i = nested_uniform_scramble(index, seed);
    var x = sobol4(i);
    x.x = nested_uniform_scramble(x.x, hash_combine(seed, 0u));
    x.y = nested_uniform_scramble(x.y, hash_combine(seed, 1u));
    x.z = nested_uniform_scramble(x.z, hash_combine(seed, 2u));
    x.w = nested_uniform_scramble(x.w, hash_combine(seed, 3u));
    return vec4f(x >> vec4u(8u)) * (1.0 / 16777216.0); // 24 bits: strictly < 1
}

fn sampler_begin(sample_number: u32, pixel_seed: u32, path_seed: u32) {
    s_index = sample_number;
    s_seed = pixel_seed;
    s_dim = 0u;
    s_group = 0xffffffffu;
    rng_state = path_seed;
}

fn rnd_pcg() -> f32 {
    rng_state = rng_state * 747796405u + 2891336453u;
    let word = ((rng_state >> ((rng_state >> 28u) + 4u)) ^ rng_state) * 277803737u;
    let w = (word >> 22u) ^ word;
    return f32(w >> 8u) * (1.0 / 16777216.0);
}

fn rnd() -> f32 {
    if (s_dim < SOBOL_DIMS) {
        let g = s_dim >> 2u;
        if (g != s_group) {
            s_group = g;
            s_vals = shuffled_scrambled_sobol4(s_index, hash_combine(s_seed, g));
        }
        let v = s_vals[s_dim & 3u];
        s_dim += 1u;
        return v;
    }
    return rnd_pcg();
}

fn rnd2() -> vec2f {
    let a = rnd();
    let b = rnd();
    return vec2f(a, b);
}

// --------------------------------------------------------------- sampling --

// Shirley & Chiu 1997 concentric square -> disk mapping.
fn sample_concentric_disk(u: vec2f) -> vec2f {
    let o = 2.0 * u - 1.0;
    if (o.x == 0.0 && o.y == 0.0) {
        return vec2f(0.0);
    }
    var r: f32;
    var theta: f32;
    if (abs(o.x) > abs(o.y)) {
        r = o.x;
        theta = (PI / 4.0) * (o.y / o.x);
    } else {
        r = o.y;
        theta = (PI / 2.0) - (PI / 4.0) * (o.x / o.y);
    }
    return r * vec2f(cos(theta), sin(theta));
}

// Malley's method: cosine-weighted hemisphere around +Z, pdf = cos(theta) / pi.
fn sample_cosine_hemisphere(u: vec2f) -> vec3f {
    let d = sample_concentric_disk(u);
    let z = sqrt(max(0.0, 1.0 - dot(d, d)));
    return vec3f(d, z);
}

// Uniform direction in a cone around +Z with 1 - cos(theta_max) = omc;
// pdf = 1 / (2 pi omc). Written with (1 - cos) to stay exact for the sun.
fn sample_uniform_cone(u: vec2f, omc: f32) -> vec3f {
    let o = u.x * omc;
    let cos_t = 1.0 - o;
    let sin_t = sqrt(max(0.0, o * (2.0 - o)));
    let phi = TWO_PI * u.y;
    return vec3f(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
}

// Uniform barycentric sample of a triangle (b0, b1); b2 = 1 - b0 - b1.
fn sample_triangle_bary(u: vec2f) -> vec2f {
    let su = sqrt(u.x);
    return vec2f(1.0 - su, u.y * su);
}

// ----------------------------------------------------------------- camera --

// Primary ray direction through a pixel position (in pixels, +y down).
fn camera_dir(pixel: vec2f) -> vec3f {
    let ndc = vec2f(pixel.x * fp.resolution.z * 2.0 - 1.0, 1.0 - pixel.y * fp.resolution.w * 2.0);
    return normalize(fp.cam_fwd.xyz + fp.cam_right.xyz * (ndc.x * fp.cam_right.w) + fp.cam_up.xyz * (ndc.y * fp.cam_up.w));
}
