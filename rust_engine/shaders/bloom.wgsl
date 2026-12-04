// =============================================================================
// bloom.wgsl - lens glare (bloom) of the displayed image.
//
// A camera lens spreads a little of every point's light over its
// surroundings; around very bright lights (street lamps at night) this is
// the glow seen in photos. Modelled as a convolution of the whole image (no
// threshold, energy conserving: the display shows (1 - s) * image +
// s * blurred): mode 0 averages 8 x 8 pixel blocks, modes 1 / 2 blur that
// small image with a separable Gaussian.
// =============================================================================

struct BloomParams {
    mode: u32,
    factor: u32,     // block size of the down-sampled image
    hold_valid: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> bp: BloomParams;
@group(0) @binding(1) var history: texture_2d_array<f32>;
@group(0) @binding(2) var hold: texture_2d_array<f32>;
@group(0) @binding(3) var src: texture_2d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;

const BLOOM_TAPS: i32 = 7;
const BLOOM_SIGMA: f32 = 2.5;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let size = vec2i(textureDimensions(dst));
    let px = vec2i(gid.xy);
    if (px.x >= size.x || px.y >= size.y) {
        return;
    }
    if (bp.mode == 0u) {
        let full = vec2i(textureDimensions(history).xy);
        let f = i32(bp.factor);
        var sum = vec3f(0.0);
        var n = 0.0;
        for (var j = 0; j < f; j++) {
            for (var i = 0; i < f; i++) {
                let q = px * f + vec2i(i, j);
                if (q.x < full.x && q.y < full.y) {
                    // Half precision storage: clamp extreme values.
                    sum += min(pixel_estimate(q, bp.hold_valid != 0u).mean, vec3f(6.0e4));
                    n += 1.0;
                }
            }
        }
        textureStore(dst, px, vec4f(sum / max(n, 1.0), 1.0));
        return;
    }
    let axis = select(vec2i(0, 1), vec2i(1, 0), bp.mode == 1u);
    var sum = vec3f(0.0);
    var wsum = 0.0;
    for (var k = -BLOOM_TAPS; k <= BLOOM_TAPS; k++) {
        let q = clamp(px + axis * k, vec2i(0), size - 1);
        let w = exp(-f32(k * k) / (2.0 * BLOOM_SIGMA * BLOOM_SIGMA));
        sum += w * textureLoad(src, q, 0).rgb;
        wsum += w;
    }
    textureStore(dst, px, vec4f(sum / wsum, 1.0));
}
