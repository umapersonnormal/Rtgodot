//! User-facing render settings.

/// Tonemapping operator of the display pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tonemapper {
    /// Clamp to [0, 1].
    Linear,
    /// `c / (1 + L)`.
    Reinhard,
    /// Stephen Hill's ACES fit.
    #[default]
    Aces,
}

/// What the display shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugView {
    /// The rendered image.
    #[default]
    Final,
    /// Denoiser albedo guide.
    Albedo,
    /// Normals.
    Normal,
    /// Distance.
    Depth,
    /// Relative standard error of every pixel (heat map).
    RelativeError,
    /// Samples per pixel (heat map).
    SamplesPerPixel,
    /// Adaptive sampling mask (red = still sampling, green = finished).
    AdaptiveMask,
}

impl DebugView {
    /// All views, in cycling order.
    pub const ALL: [Self; 7] =
        [Self::Final, Self::Albedo, Self::Normal, Self::Depth, Self::RelativeError, Self::SamplesPerPixel, Self::AdaptiveMask];

    /// Index used by the display shader.
    #[must_use]
    pub fn index(self) -> u32 {
        Self::ALL.iter().position(|v| *v == self).unwrap_or(0) as u32
    }

    /// The next view.
    #[must_use]
    pub fn next(self) -> Self {
        Self::ALL[(self.index() as usize + 1) % Self::ALL.len()]
    }
}

/// Everything that controls the path tracer.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct RenderSettings {
    /// Internal render width in pixels (3840 for 4K UHD).
    pub width: u32,
    /// Internal render height in pixels (2160 for 4K UHD).
    pub height: u32,
    /// Maximum scattering events per path.
    pub max_bounces: u32,
    /// Russian roulette path termination (unbiased).
    pub russian_roulette: bool,
    /// First bounce at which Russian roulette may stop paths.
    pub russian_roulette_start: u32,
    /// Next event estimation (shadow rays towards lights).
    pub next_event_estimation: bool,
    /// Multiple importance sampling between light and BSDF sampling.
    pub multiple_importance_sampling: bool,
    /// Luminance clamp of indirect light (0 = off). Biased: loses energy.
    pub firefly_clamp: f32,
    /// Stop after this many samples per pixel (0 = never).
    pub target_samples: u32,
    /// Samples per pixel per frame when `target_fps` is 0.
    pub samples_per_frame: u32,
    /// Keep the frame rate near this value by choosing the samples per frame
    /// (never the resolution or the bounces). 0 = fixed `samples_per_frame`.
    pub target_fps: f32,
    /// Adaptive sampling: a pixel stops once the relative standard error of
    /// its whole 3×3 neighbourhood is below this value (0 = off).
    pub noise_threshold: f32,
    /// Samples every pixel receives before adaptive sampling may stop it.
    pub adaptive_min_samples: u32,
    /// Reproject the history while the camera moves (SVGF style).
    pub temporal: bool,
    /// Longest reprojected history, in samples.
    pub temporal_max_history: f32,
    /// Variance-guided À-Trous denoiser.
    pub denoiser: bool,
    /// Blend between the raw estimate (0) and the denoised one (1).
    pub denoiser_strength: f32,
    /// À-Trous iterations (step sizes 1, 2, 4, ...).
    pub denoiser_iterations: u32,
    /// Luminance edge-stopping, in standard deviations of the estimate.
    pub denoiser_sigma_luminance: f32,
    /// Normal edge-stopping exponent.
    pub denoiser_sigma_normal: f32,
    /// Depth edge-stopping, relative to the local depth gradient.
    pub denoiser_sigma_depth: f32,
    /// Noise of a pixel on screen (standard error after exposure, tonemapping
    /// and sRGB, in 8-bit levels) below which it is shown unfiltered: the
    /// noise is invisible, so filtering could only add bias.
    pub denoiser_fade_start: f32,
    /// Screen noise (8-bit levels) above which the denoiser applies fully.
    pub denoiser_fade_end: f32,
    /// Confidence clamp: the denoised value is kept within `k · (1 + 32 / n)`
    /// standard errors of the pixel's unbiased estimate, `n` being its sample
    /// count (0 = no clamp).
    pub denoiser_clamp_sigmas: f32,
    /// Exposure in stops.
    pub exposure_ev: f32,
    /// Tonemapping operator.
    pub tonemapper: Tonemapper,
    /// Debug output.
    pub debug_view: DebugView,
    /// Seed of the random sequences (different seeds give independent images).
    pub seed: u32,
    /// Thin-lens depth of field (uses the camera's aperture and focus).
    pub depth_of_field: bool,
    /// Width of the baked environment map.
    pub env_resolution: u32,
    /// Resampled light selection for scenes with many lights (street lights):
    /// far less noise in glossy reflections of them; lights are then reached
    /// by light sampling only (no MIS with BSDF sampling).
    pub many_lights: bool,
    /// Lens glare (bloom) strength: fraction of the light spread around
    /// (0 = off; night scenes look like a photo with ~0.03).
    pub bloom: f32,
    /// Use the pre-computed lighting once it has been baked
    /// ([`crate::renderer::Renderer::start_bake`]).
    pub use_cache: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            max_bounces: 8,
            russian_roulette: true,
            russian_roulette_start: 3,
            next_event_estimation: true,
            multiple_importance_sampling: true,
            firefly_clamp: 0.0,
            target_samples: 4096,
            samples_per_frame: 1,
            target_fps: 30.0,
            noise_threshold: 0.005,
            adaptive_min_samples: 32,
            temporal: true,
            temporal_max_history: 32.0,
            denoiser: true,
            denoiser_strength: 1.0,
            denoiser_iterations: 4,
            denoiser_sigma_luminance: 4.0,
            denoiser_sigma_normal: 128.0,
            denoiser_sigma_depth: 1.0,
            denoiser_fade_start: 1.0,
            denoiser_fade_end: 3.0,
            denoiser_clamp_sigmas: 1.0,
            exposure_ev: 0.0,
            tonemapper: Tonemapper::Aces,
            debug_view: DebugView::Final,
            seed: 0,
            depth_of_field: false,
            env_resolution: 1024,
            use_cache: true,
            bloom: 0.0,
            many_lights: false,
        }
    }
}

impl RenderSettings {
    /// 4K UHD internal resolution (3840 × 2160).
    #[must_use]
    pub fn uhd_4k(mut self) -> Self {
        self.width = 3840;
        self.height = 2160;
        self
    }

    /// Settings for an unbiased reference image: no denoiser, no firefly
    /// clamp, no temporal reuse.
    #[must_use]
    pub fn reference(mut self) -> Self {
        self.denoiser = false;
        self.firefly_clamp = 0.0;
        self.temporal = false;
        self
    }

    /// Bytes of GPU memory used by the render targets at the current size.
    #[must_use]
    pub fn target_memory_bytes(&self) -> u64 {
        let px = u64::from(self.width) * u64::from(self.height);
        // history 5×r32f + nd rgba16f + albedo rgba16f + mask r32f + active list r32u
        // + 2 × rgba16f denoise
        let base = 20 + 8 + 8 + 4 + 4 + 16;
        // hold history + previous normals/depth when temporal reuse is on
        let temporal = if self.temporal { 20 + 8 } else { 0 };
        px * (base + temporal)
    }

    /// Fields that change the image (a change restarts the accumulation).
    pub(crate) fn image_key(&self) -> [u32; 14] {
        [
            self.width,
            self.height,
            self.max_bounces,
            u32::from(self.russian_roulette),
            self.russian_roulette_start,
            u32::from(self.next_event_estimation),
            u32::from(self.multiple_importance_sampling),
            self.firefly_clamp.to_bits(),
            self.seed,
            u32::from(self.depth_of_field),
            self.noise_threshold.to_bits(),
            self.adaptive_min_samples,
            u32::from(self.temporal),
            u32::from(self.many_lights),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_at_4k_is_reasonable() {
        let s = RenderSettings::default().uhd_4k();
        let mb = s.target_memory_bytes() / (1024 * 1024);
        // The Godot version used 156 bytes/pixel (~1.2 GB at 4K); this one 88.
        assert!(mb < 700, "{mb} MiB");
    }

    #[test]
    fn debug_views_cycle() {
        let mut v = DebugView::Final;
        for _ in 0..DebugView::ALL.len() {
            v = v.next();
        }
        assert_eq!(v, DebugView::Final);
    }
}

/// Quality of the pre-computed lighting (bake).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BakeQuality {
    /// About 150 000 cells, 16 M rays.
    Fast,
    /// About 400 000 cells, 64 M rays.
    #[default]
    High,
    /// About 1 000 000 cells, 256 M rays.
    Max,
}

impl BakeQuality {
    /// All presets, fastest first.
    pub const ALL: [Self; 3] = [Self::Fast, Self::High, Self::Max];

    /// Rays shot by the bake.
    #[must_use]
    pub fn rays(self) -> u64 {
        match self {
            Self::Fast => 16 << 20,
            Self::High => 64 << 20,
            Self::Max => 256 << 20,
        }
    }

    /// Target number of cells over the whole scene surface.
    #[must_use]
    pub fn cells(self) -> f32 {
        match self {
            Self::Fast => 150_000.0,
            Self::High => 400_000.0,
            Self::Max => 1_000_000.0,
        }
    }

    /// Hash table entries (power of two, about 2.5 × the cells).
    #[must_use]
    pub fn entries(self) -> u32 {
        match self {
            Self::Fast => 1 << 19,
            Self::High => 1 << 20,
            Self::Max => 1 << 21,
        }
    }

    /// Name shown in the menu (Portuguese).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "Rápida",
            Self::High => "Alta",
            Self::Max => "Máxima",
        }
    }

    /// Parses `fast`, `high` or `max`.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "fast" => Some(Self::Fast),
            "high" => Some(Self::High),
            "max" => Some(Self::Max),
            _ => None,
        }
    }
}
