// =============================================================================
// math.wgsl - constants and small helpers shared by every shader.
// WGSL has no #include: the renderer concatenates the files each pipeline
// needs (see src/renderer/shaders.rs), like Godot's one-level .glslinc files.
// =============================================================================

const PI: f32 = 3.14159265358979323846;
const INV_PI: f32 = 0.31830988618379067154;
const TWO_PI: f32 = 6.28318530717958647692;
const INV_TWO_PI: f32 = 0.15915494309189533577;
const INV_FOUR_PI: f32 = 0.07957747154594766788;
const RAY_TMAX: f32 = 1.0e30;

fn luminance(c: vec3f) -> f32 {
    // Rec. 709 / sRGB primaries.
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn max3(v: vec3f) -> f32 {
    return max(v.x, max(v.y, v.z));
}

fn sqr(x: f32) -> f32 {
    return x * x;
}

struct Frame {
    t: vec3f,
    b: vec3f,
    n: vec3f,
}

// Duff et al. 2017, "Building an Orthonormal Basis, Revisited", JCGT 6(1).
fn make_frame(n: vec3f) -> Frame {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let c = n.x * n.y * a;
    return Frame(vec3f(1.0 + s * n.x * n.x * a, s * c, -s * n.x), vec3f(c, s + n.y * n.y * a, -n.y), n);
}

fn to_local(f: Frame, v: vec3f) -> vec3f {
    return vec3f(dot(v, f.t), dot(v, f.b), dot(v, f.n));
}

fn to_world(f: Frame, v: vec3f) -> vec3f {
    return f.t * v.x + f.b * v.y + f.n * v.z;
}

// Veach 1997, power heuristic with beta = 2.
fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    return select(0.0, a2 / (a2 + b2), (a2 + b2) > 0.0);
}

fn linear_to_srgb(c_in: vec3f) -> vec3f {
    let c = max(c_in, vec3f(0.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3f(0.0031308));
}

// True for finite, non-negative radiance (false for NaN and infinities).
fn is_valid_radiance(c: vec3f) -> bool {
    return all(c >= vec3f(0.0)) && all(c < vec3f(1.0e30));
}
