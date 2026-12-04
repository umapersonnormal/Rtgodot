// =============================================================================
// cache.wgsl - pre-computed lighting ("Iluminação pré-calculada").
//
// A world-space hash grid over every surface of the scene, visible from the
// camera or not. Each cell holds the average incident light of a diffuse
// surface, E / pi (irradiance over pi), for one of 6 normal directions. The
// bake (bake.wgsl) fills it with full path traced estimates from rays shot
// from random points of the whole scene volume; the path tracer then stops a
// path at a diffuse vertex and uses albedo * cell value instead of tracing
// the rest of the path.
//
// What stays exact per pixel: the first hit (texture, normal map, sharp direct
// shadows by NEE), mirror / glass chains and glossy reflections. The cache is
// only read after a rough (diffuse-like) bounce, at a distance larger than two
// cells, so its spatial blur is never seen directly.
//
// Layout (one atomic u32 array, N = power of two entries): keys [0, N),
// red [N, 2N), green [2N, 3N), blue [3N, 4N), sample count [4N, 5N). Colours
// are fixed point (CACHE_SCALE) with stochastic rounding (unbiased).
// =============================================================================

struct CacheParams {
    bmin: vec4f, // xyz scene bounds minimum, w = cell size (world units)
    bmax: vec4f, // xyz scene bounds maximum
    info: vec4u, // x = bake batch, y = seed, z = threads per batch
}

@group(3) @binding(0) var<storage, read_write> cache: array<atomic<u32>>;
@group(3) @binding(1) var<uniform> cache_params: CacheParams;

const CACHE_SCALE: f32 = 1024.0;
const CACHE_MAX_VALUE: f32 = 63.0;   // per sample, keeps the u32 sums from overflowing
const CACHE_MAX_COUNT: u32 = 16384u; // samples per cell
const CACHE_MIN_COUNT: u32 = 8u;     // fewer samples: the path is traced instead
const CACHE_PROBES: u32 = 8u;
const CACHE_MAX_PDF: f32 = 1.0;      // only after bounces this rough (Lambert pdf <= 1/pi)

struct CacheKey {
    slot: u32,
    tag: u32,
}

fn cache_key(p: vec3f, n: vec3f) -> CacheKey {
    let c = vec3i(floor(p / cache_params.bmin.w));
    let a = abs(n);
    var axis = 2u;
    if (a.x >= a.y && a.x >= a.z) {
        axis = 0u;
    } else if (a.y >= a.z) {
        axis = 1u;
    }
    let bucket = axis * 2u + select(0u, 1u, n[axis] < 0.0);
    let x = bitcast<u32>(c.x);
    let y = bitcast<u32>(c.y);
    let z = bitcast<u32>(c.z);
    var k: CacheKey;
    k.slot = pcg_hash(x ^ pcg_hash(y ^ pcg_hash(z ^ pcg_hash(bucket))));
    k.tag = pcg_hash(z + pcg_hash(y + pcg_hash(x + pcg_hash(bucket + 0x9e3779b9u)))) | 1u;
    return k;
}

fn cache_entries() -> u32 {
    return arrayLength(&cache) / 5u;
}

// Average E / pi of the cell (rgb) and whether it holds enough samples (w).
fn cache_lookup(p: vec3f, n: vec3f) -> vec4f {
    let k = cache_key(p, n);
    let count_n = cache_entries();
    let mask = count_n - 1u;
    for (var i = 0u; i < CACHE_PROBES; i++) {
        let s = (k.slot + i) & mask;
        let tag = atomicLoad(&cache[s]);
        if (tag == 0u) {
            break;
        }
        if (tag == k.tag) {
            let samples = atomicLoad(&cache[4u * count_n + s]);
            if (samples < CACHE_MIN_COUNT) {
                break;
            }
            let sum = vec3f(f32(atomicLoad(&cache[count_n + s])), f32(atomicLoad(&cache[2u * count_n + s])), f32(atomicLoad(&cache[3u * count_n + s])));
            return vec4f(sum / (CACHE_SCALE * f32(samples)), 1.0);
        }
    }
    return vec4f(0.0);
}

fn cache_insert(p: vec3f, n: vec3f, value: vec3f) {
    let k = cache_key(p, n);
    let count_n = cache_entries();
    let mask = count_n - 1u;
    let v = clamp(value, vec3f(0.0), vec3f(CACHE_MAX_VALUE)) * CACHE_SCALE + vec3f(rnd_pcg(), rnd_pcg(), rnd_pcg());
    for (var i = 0u; i < CACHE_PROBES; i++) {
        let s = (k.slot + i) & mask;
        var tag = atomicLoad(&cache[s]);
        for (var attempt = 0u; attempt < 4u && tag == 0u; attempt++) {
            let r = atomicCompareExchangeWeak(&cache[s], 0u, k.tag);
            tag = select(r.old_value, k.tag, r.exchanged);
        }
        if (tag == k.tag) {
            if (atomicLoad(&cache[4u * count_n + s]) < CACHE_MAX_COUNT) {
                atomicAdd(&cache[count_n + s], u32(v.r));
                atomicAdd(&cache[2u * count_n + s], u32(v.g));
                atomicAdd(&cache[3u * count_n + s], u32(v.b));
                atomicAdd(&cache[4u * count_n + s], 1u);
            }
            return;
        }
    }
}

// Materials whose reflection the cache can stand for: opaque, not metallic,
// no clear coat, no translucency (the diffuse lobe dominates).
fn cache_material_ok(b: BsdfParams) -> bool {
    return b.metallic < 0.01 && b.w_trans <= 0.0 && b.clearcoat < 0.01 && max3(b.trn) <= 0.0;
}

fn cache_cell_size() -> f32 {
    return cache_params.bmin.w;
}
