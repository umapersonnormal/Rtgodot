// =============================================================================
// adaptive.wgsl - adaptive sampling ("noise threshold", as in Blender Cycles
// and the Godot version). A pixel keeps receiving samples until it has at
// least `min samples` AND the relative standard error of the mean
// (sqrt(Var[mean]) / mean luminance) is below the threshold for its WHOLE 3x3
// neighbourhood. The neighbourhood maximum guards against pixels that only
// look converged because a rare bright path has not been sampled yet.
// Also gathers statistics (mean relative error, finished pixels) with one
// global atomic per workgroup (no contention at 4K).
//
// Stream compaction: the pixels that still need samples are appended to a
// list (one global atomic per 8x8 tile keeps each tile's pixels together) and
// the path tracing pass is dispatched indirectly over that list only. Without
// it, converged pixels would sit idle next to active ones in the same GPU
// workgroup / SIMD wave and adaptive sampling would save samples but no time.
// =============================================================================

@group(1) @binding(0) var history: texture_2d_array<f32>;
@group(1) @binding(1) var out_mask: texture_storage_2d<r32float, write>;
// [0] sum of tile mean errors * 1000, [1] finished pixels, [2] pixels with an
// error estimate, [3] tiles in [0], [4] active pixels (list length).
@group(1) @binding(2) var<storage, read_write> stats: array<atomic<u32>, 8>;
@group(1) @binding(3) var active_list: texture_storage_2d<r32uint, write>;

var<workgroup> wg_err: atomic<u32>;
var<workgroup> wg_done: atomic<u32>;
var<workgroup> wg_count: atomic<u32>;
var<workgroup> wg_active: atomic<u32>;
var<workgroup> wg_base: u32;

fn relative_error(p: vec2i) -> f32 {
    let n = textureLoad(history, p, 4, 0).r;
    if (n < max(fp.adaptive.y, 2.0)) {
        return 1e30;
    }
    let mean = luminance(vec3f(textureLoad(history, p, 0, 0).r, textureLoad(history, p, 1, 0).r, textureLoad(history, p, 2, 0).r) / n);
    let var_mean = max(0.0, textureLoad(history, p, 3, 0).r / n - mean * mean) / n;
    return sqrt(var_mean) / max(mean, 1e-3);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
    if (lid == 0u) {
        atomicStore(&wg_err, 0u);
        atomicStore(&wg_done, 0u);
        atomicStore(&wg_count, 0u);
        atomicStore(&wg_active, 0u);
    }
    workgroupBarrier();
    let px = vec2i(gid.xy);
    let size = vec2i(fp.resolution.xy);
    let inside = px.x < size.x && px.y < size.y;
    var slot = 0xffffffffu;
    if (inside) {
        var is_active = 1.0;
        let own = relative_error(px);
        if (fp.adaptive.x > 0.0) {
            var worst = 0.0;
            for (var y = -1; y <= 1; y++) {
                for (var x = -1; x <= 1; x++) {
                    worst = max(worst, relative_error(clamp(px + vec2i(x, y), vec2i(0), size - 1)));
                }
            }
            is_active = select(0.0, 1.0, worst > fp.adaptive.x);
        }
        textureStore(out_mask, px, vec4f(is_active, 0.0, 0.0, 0.0));
        if (own < 1e29) {
            atomicAdd(&wg_err, u32(min(own, 10.0) * 1000.0));
            atomicAdd(&wg_count, 1u);
        }
        if (is_active < 0.5) {
            atomicAdd(&wg_done, 1u);
        } else {
            slot = atomicAdd(&wg_active, 1u);
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        wg_base = atomicAdd(&stats[4], atomicLoad(&wg_active));
    }
    workgroupBarrier();
    if (slot != 0xffffffffu) {
        let i = wg_base + slot;
        let w = u32(size.x);
        textureStore(active_list, vec2u(i % w, i / w), vec4u(gid.x | (gid.y << 16u), 0u, 0u, 0u));
    }
    if (lid == 0u) {
        // stats: [0] sum over workgroups of (mean relative error * 1000),
        // [1] finished pixels, [2] pixels with an error estimate, [3] workgroups in [0].
        let c = atomicLoad(&wg_count);
        if (c > 0u) {
            atomicAdd(&stats[0], atomicLoad(&wg_err) / c);
            atomicAdd(&stats[3], 1u);
        }
        atomicAdd(&stats[1], atomicLoad(&wg_done));
        atomicAdd(&stats[2], c);
    }
}
