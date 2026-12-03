// =============================================================================
// reproject.wgsl - starts a new history.
//   mode 0: clear (camera/scene change without temporal accumulation)
//   mode 1: temporal reprojection (camera moved): the previous history is
//           fetched at the position the pixel's surface had in the previous
//           frame (bilinear, taps validated by depth and normal, SVGF-style,
//           Schied et al. 2017) and its length clamped to fp.filt.w samples.
// =============================================================================

@group(1) @binding(0) var history: texture_storage_2d_array<r32float, read_write>;
@group(1) @binding(1) var prev_history: texture_2d_array<f32>;
@group(1) @binding(2) var prev_nd: texture_2d<f32>;
@group(1) @binding(3) var cur_nd: texture_2d<f32>;

fn store_history(px: vec2i, sum: vec3f, lum2: f32, count: f32) {
    textureStore(history, px, 0, vec4f(sum.r, 0.0, 0.0, 0.0));
    textureStore(history, px, 1, vec4f(sum.g, 0.0, 0.0, 0.0));
    textureStore(history, px, 2, vec4f(sum.b, 0.0, 0.0, 0.0));
    textureStore(history, px, 3, vec4f(lum2, 0.0, 0.0, 0.0));
    textureStore(history, px, 4, vec4f(count, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let px = vec2i(gid.xy);
    let size = vec2i(fp.resolution.xy);
    if (px.x >= size.x || px.y >= size.y) {
        return;
    }
    if (pass_params.mode == 0u) {
        store_history(px, vec3f(0.0), 0.0, 0.0);
        return;
    }
    let nd = textureLoad(cur_nd, px, 0);
    let dir = camera_dir(vec2f(px) + 0.5);
    let sky = nd.w <= 0.0;
    // Position of the surface (or direction of the sky) in the previous camera.
    var v: vec3f;
    var expected_depth = 0.0;
    if (sky) {
        v = dir;
    } else {
        let p = fp.cam_pos.xyz + dir * nd.w;
        v = p - fp.prev_pos.xyz;
        expected_depth = length(v);
    }
    let z = dot(v, fp.prev_fwd.xyz);
    if (z <= 1e-6) {
        store_history(px, vec3f(0.0), 0.0, 0.0);
        return;
    }
    let ndc = vec2f(dot(v, fp.prev_right.xyz) / (z * fp.prev_right.w), dot(v, fp.prev_up.xyz) / (z * fp.prev_up.w));
    let prev_px = vec2f((ndc.x + 1.0) * 0.5 * fp.resolution.x, (1.0 - ndc.y) * 0.5 * fp.resolution.y) - 0.5;
    let base = vec2i(floor(prev_px));
    let f = prev_px - vec2f(base);
    var mean = vec3f(0.0);
    var mean_l2 = 0.0;
    var count = 0.0;
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1u);
        let q = base + o;
        if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) {
            continue;
        }
        let n = textureLoad(prev_history, q, 4, 0).r;
        if (n <= 0.0) {
            continue;
        }
        let pnd = textureLoad(prev_nd, q, 0);
        if (sky) {
            if (pnd.w > 0.0) {
                continue;
            }
        } else {
            if (pnd.w <= 0.0 || abs(pnd.w - expected_depth) > 0.1 * expected_depth || dot(pnd.xyz, nd.xyz) < 0.9) {
                continue;
            }
        }
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        if (w <= 0.0) {
            continue;
        }
        let sum = vec3f(textureLoad(prev_history, q, 0, 0).r, textureLoad(prev_history, q, 1, 0).r, textureLoad(prev_history, q, 2, 0).r);
        mean += w * sum / n;
        mean_l2 += w * textureLoad(prev_history, q, 3, 0).r / n;
        count += w * n;
        wsum += w;
    }
    if (wsum <= 1e-4) {
        store_history(px, vec3f(0.0), 0.0, 0.0);
        return;
    }
    let n = min(count / wsum, fp.filt.w);
    store_history(px, mean / wsum * n, mean_l2 / wsum * n, n);
}
