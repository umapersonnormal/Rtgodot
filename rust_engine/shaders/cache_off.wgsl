// =============================================================================
// cache_off.wgsl - stand-in for cache.wgsl on GPUs with only 8 storage buffers
// per shader stage: no pre-computed lighting, every path is traced in full.
// =============================================================================

const CACHE_MAX_PDF: f32 = 1.0;

fn cache_lookup(p: vec3f, n: vec3f) -> vec4f {
    return vec4f(0.0);
}

fn cache_cell_size() -> f32 {
    return 0.0;
}

fn cache_material_ok(b: BsdfParams) -> bool {
    return false;
}
