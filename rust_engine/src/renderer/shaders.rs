//! WGSL sources. WGSL has no `#include`: each pipeline's module is the
//! concatenation of the shared files it needs (like Godot's one-level
//! `.glslinc` includes). The files are embedded in the binary.

const MATH: &str = include_str!("../../shaders/math.wgsl");
const FRAME: &str = include_str!("../../shaders/frame.wgsl");
const SCENE: &str = include_str!("../../shaders/scene.wgsl");
const OCEAN: &str = include_str!("../../shaders/ocean.wgsl");
const BSDF: &str = include_str!("../../shaders/bsdf.wgsl");
const LIGHTS: &str = include_str!("../../shaders/lights.wgsl");
const INTEGRATOR: &str = include_str!("../../shaders/integrator.wgsl");
const ESTIMATE: &str = include_str!("../../shaders/estimate.wgsl");
const CACHE: &str = include_str!("../../shaders/cache.wgsl");
const CACHE_OFF: &str = include_str!("../../shaders/cache_off.wgsl");
const BAKE: &str = include_str!("../../shaders/bake.wgsl");
const TRACE: &str = include_str!("../../shaders/trace.wgsl");
const GUIDE: &str = include_str!("../../shaders/guide.wgsl");
const REPROJECT: &str = include_str!("../../shaders/reproject.wgsl");
const ADAPTIVE: &str = include_str!("../../shaders/adaptive.wgsl");
const ARGS: &str = include_str!("../../shaders/args.wgsl");
const DENOISE: &str = include_str!("../../shaders/denoise.wgsl");
const BLOOM: &str = include_str!("../../shaders/bloom.wgsl");
const DISPLAY: &str = include_str!("../../shaders/display.wgsl");

/// Path tracing pass; `cache`: with the pre-computed lighting cache (needs a
/// 9th storage buffer per shader stage).
#[must_use]
pub fn trace(cache: bool) -> String {
    [MATH, FRAME, SCENE, OCEAN, BSDF, LIGHTS, if cache { CACHE } else { CACHE_OFF }, INTEGRATOR, TRACE].concat()
}

/// Pre-computed lighting bake pass.
#[must_use]
pub fn bake() -> String {
    [MATH, FRAME, SCENE, OCEAN, BSDF, LIGHTS, CACHE, INTEGRATOR, BAKE].concat()
}

/// Denoiser guide pass.
#[must_use]
pub fn guide() -> String {
    [MATH, FRAME, SCENE, OCEAN, BSDF, LIGHTS, GUIDE].concat()
}

/// History clear / temporal reprojection pass.
#[must_use]
pub fn reproject() -> String {
    [MATH, FRAME, REPROJECT].concat()
}

/// Adaptive sampling mask pass.
#[must_use]
pub fn adaptive() -> String {
    [MATH, FRAME, ADAPTIVE].concat()
}

/// Indirect dispatch arguments for the compacted path tracing pass.
#[must_use]
pub fn args() -> String {
    [MATH, FRAME, ARGS].concat()
}

/// Denoiser passes.
#[must_use]
pub fn denoise() -> String {
    [MATH, FRAME, DENOISE, ESTIMATE].concat()
}

/// Lens glare (bloom) passes.
#[must_use]
pub fn bloom() -> String {
    [MATH, BLOOM, ESTIMATE].concat()
}

/// Display (full screen) pass.
#[must_use]
pub fn display() -> String {
    [MATH, DISPLAY, ESTIMATE].concat()
}

#[cfg(test)]
mod tests {
    /// Every module parses and validates with naga (no GPU needed).
    #[test]
    fn shaders_validate() {
        for (name, src) in [
            ("trace", super::trace(true)),
            ("trace without cache", super::trace(false)),
            ("bake", super::bake()),
            ("guide", super::guide()),
            ("reproject", super::reproject()),
            ("adaptive", super::adaptive()),
            ("args", super::args()),
            ("denoise", super::denoise()),
            ("display", super::display()),
            ("bloom", super::bloom()),
        ] {
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
        }
    }
}
