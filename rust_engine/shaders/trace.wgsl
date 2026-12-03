// =============================================================================
// trace.wgsl - one path per pixel per dispatch, added in place to the history.
// The CPU issues `samples per frame` dispatches; wgpu inserts the barriers
// between them (read-write storage is an exclusive usage). Several short
// dispatches instead of one long one avoid GPU watchdog resets (TDR) at 4K.
//
// History: r32float array, layer 0..2 = sum of radiance, 3 = sum of
// luminance^2, 4 = sample count. In place (no ping-pong copy): 20 bytes/pixel.
// =============================================================================

@group(1) @binding(0) var history: texture_storage_2d_array<r32float, read_write>;
// Pixels that still need samples (packed x | y << 16), built by adaptive.wgsl;
// the list length is stored at (0, height).
@group(1) @binding(1) var active_list: texture_2d<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) lid: u32) {
    let w = u32(fp.resolution.x);
    let count = textureLoad(active_list, vec2u(0u, u32(fp.resolution.y)), 0).r;
    let i = (wid.y * nwg.x + wid.x) * 64u + lid;
    if (i >= count) {
        return;
    }
    let packed = textureLoad(active_list, vec2u(i % w, i / w), 0).r;
    let px = vec2i(i32(packed & 0xffffu), i32(packed >> 16u));
    let s = pass_params.index;
    let pixel_seed = pcg_hash(u32(px.x) ^ pcg_hash(u32(px.y) ^ pcg_hash(fp.sampling.y)));
    let path_seed = pcg_hash(u32(px.x) ^ pcg_hash(u32(px.y) ^ pcg_hash(fp.frame.x * 1024u + s)));
    sampler_begin(fp.sampling.x + s, pixel_seed, path_seed);

    // Sub-pixel jitter: box filtered anti-aliasing.
    let pixel_pos = vec2f(px) + rnd2();
    var ro = fp.cam_pos.xyz;
    var rd = camera_dir(pixel_pos);
    let lens_u = rnd2();
    if ((fp.frame.z & FLAG_DOF) != 0u && fp.cam_pos.w > 0.0) {
        // Thin lens: aperture radius cam_pos.w, focus plane at cam_fwd.w.
        let t_focus = fp.cam_fwd.w / max(dot(rd, fp.cam_fwd.xyz), 1e-4);
        let focus = ro + rd * t_focus;
        let lens = sample_concentric_disk(lens_u) * fp.cam_pos.w;
        ro = ro + fp.cam_right.xyz * lens.x + fp.cam_up.xyz * lens.y;
        rd = normalize(focus - ro);
    }

    var radiance = trace_path(ro, rd);
    if (!is_valid_radiance(radiance)) {
        radiance = vec3f(0.0); // numerical failure guard
    }
    let lum = luminance(radiance);
    textureStore(history, px, 0, textureLoad(history, px, 0) + vec4f(radiance.r, 0.0, 0.0, 0.0));
    textureStore(history, px, 1, textureLoad(history, px, 1) + vec4f(radiance.g, 0.0, 0.0, 0.0));
    textureStore(history, px, 2, textureLoad(history, px, 2) + vec4f(radiance.b, 0.0, 0.0, 0.0));
    textureStore(history, px, 3, textureLoad(history, px, 3) + vec4f(lum * lum, 0.0, 0.0, 0.0));
    textureStore(history, px, 4, textureLoad(history, px, 4) + vec4f(1.0, 0.0, 0.0, 0.0));
}
