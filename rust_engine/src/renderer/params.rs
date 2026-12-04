//! Uniform blocks, mirrored byte for byte in the WGSL sources
//! (`FrameParams` in `frame.wgsl`, `DisplayParams` in `display.wgsl`).

/// Flags in `FrameParams::frame[2]`.
pub const FLAG_NEE: u32 = 1;
/// Multiple importance sampling.
pub const FLAG_MIS: u32 = 2;
/// Russian roulette.
pub const FLAG_RR: u32 = 4;
/// Thin-lens depth of field.
pub const FLAG_DOF: u32 = 8;
/// Environment visible to camera rays.
pub const FLAG_ENV_VISIBLE: u32 = 16;
/// The hold history (reprojected image kept after the camera stopped) is valid.
pub const FLAG_HOLD_VALID: u32 = 32;
/// Read the pre-computed lighting cache.
pub const FLAG_CACHE: u32 = 64;
/// Resampled importance sampling of the lights.
pub const FLAG_RIS: u32 = 128;

/// Per-frame parameters (256 bytes, std140 compatible: only vec4s).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameParams {
    /// xyz eye, w aperture radius.
    pub cam_pos: [f32; 4],
    /// xyz right, w tan(fov x / 2).
    pub cam_right: [f32; 4],
    /// xyz up, w tan(fov y / 2).
    pub cam_up: [f32; 4],
    /// xyz forward, w focus distance.
    pub cam_fwd: [f32; 4],
    /// Previous camera position.
    pub prev_pos: [f32; 4],
    /// Previous camera right / tan.
    pub prev_right: [f32; 4],
    /// Previous camera up / tan.
    pub prev_up: [f32; 4],
    /// Previous camera forward.
    pub prev_fwd: [f32; 4],
    /// width, height, 1/width, 1/height.
    pub resolution: [f32; 4],
    /// env width, env height, intensity, average f.
    pub env: [f32; 4],
    /// env pmf, total power, firefly clamp, unused.
    pub lighting: [f32; 4],
    /// denoiser sigmas (luminance, normal, depth), max temporal history.
    pub filt: [f32; 4],
    /// noise threshold, min samples.
    pub adaptive: [f32; 4],
    /// frame seed, max bounces, flags, Russian roulette start.
    pub frame: [u32; 4],
    /// light entries, analytic lights, instances, TLAS root node.
    pub counts: [u32; 4],
    /// Sobol index base, seed salt.
    pub sampling: [u32; 4],
}

/// Pre-computed lighting cache parameters (`CacheParams` in `cache.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CacheParams {
    /// Scene bounds minimum, w = cell size.
    pub bmin: [f32; 4],
    /// Scene bounds maximum.
    pub bmax: [f32; 4],
    /// Bake batch, seed, threads per batch, unused.
    pub info: [u32; 4],
}

/// Bloom pass parameters (`BloomParams` in `bloom.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BloomParams {
    /// 0 = down-sample, 1 = horizontal blur, 2 = vertical blur.
    pub mode: u32,
    /// Block size of the down-sampled image.
    pub factor: u32,
    /// Read the hold history where it has more samples.
    pub hold_valid: u32,
    /// Unused.
    pub pad: u32,
}

/// Display pass parameters (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DisplayParams {
    /// internal width, height, target width, height.
    pub sizes: [f32; 4],
    /// exposure multiplier, tonemapper, debug view, denoise blend.
    pub tone: [f32; 4],
    /// hold valid, encode sRGB, denoised valid, spp heat map scale.
    pub flags: [u32; 4],
    /// joystick centre xy, radius, visible.
    pub joystick: [f32; 4],
    /// knob xy, progress, show progress.
    pub knob: [f32; 4],
    /// up button centre, down button centre.
    pub buttons: [f32; 4],
    /// radius, up pressed, down pressed, visible.
    pub button_r: [f32; 4],
    /// Denoiser fade: screen noise in 8-bit levels below which the unbiased
    /// estimate is shown as is (x), above which the denoiser applies fully (y),
    /// minimum samples (z), confidence clamp in standard errors (w).
    pub denoise_fade: [f32; 4],
    /// Lens glare strength, block size of the bloom image.
    pub bloom: [f32; 4],
}

/// Per-dispatch parameters, one slot per 256 bytes (dynamic uniform offset).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PassParams {
    /// Sample index in the frame / iteration.
    pub index: u32,
    /// À-Trous step.
    pub step: u32,
    /// Pass mode.
    pub mode: u32,
    /// Padding.
    pub pad: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_wgsl() {
        assert_eq!(std::mem::size_of::<FrameParams>(), 256);
        assert_eq!(std::mem::size_of::<DisplayParams>(), 144);
        assert_eq!(std::mem::size_of::<PassParams>(), 16);
    }
}
