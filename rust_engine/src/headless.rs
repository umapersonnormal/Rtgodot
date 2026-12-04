//! Offline (windowless) rendering: renders a scene to a PNG (and optionally a
//! Radiance `.hdr` with the unclamped estimate), e.g. a converged 4K image.

use std::path::Path;
use std::time::{Duration, Instant};

use crate::renderer::{RenderStats, Renderer, RendererError};
use crate::scene::Scene;
use crate::settings::RenderSettings;

/// Options of an offline render.
#[derive(Clone, Debug, PartialEq)]
pub struct OfflineOptions {
    /// Stop after this much time even if not converged (`None` = no limit).
    pub time_limit: Option<Duration>,
    /// Samples per pixel per submitted batch.
    pub batch: u32,
    /// Print progress to stderr.
    pub verbose: bool,
}

impl Default for OfflineOptions {
    fn default() -> Self {
        Self { time_limit: None, batch: 4, verbose: true }
    }
}

/// Result of an offline render.
pub struct OfflineRender {
    /// The renderer (for further readbacks).
    pub renderer: Renderer,
    /// Final statistics.
    pub stats: RenderStats,
    /// Wall time.
    pub elapsed: Duration,
}

/// Creates a renderer without a window.
///
/// # Errors
/// Fails when no GPU (or software Vulkan driver) is available.
pub fn create_renderer() -> Result<Renderer, RendererError> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let (_adapter, device, queue) = pollster::block_on(Renderer::request_device(&instance, None))?;
    Ok(Renderer::new(device, queue, wgpu::TextureFormat::Rgba8UnormSrgb))
}

/// Renders `scene` until the target sample count is reached, every pixel met
/// the noise threshold, or the time limit expired.
///
/// # Errors
/// Fails on GPU errors or an unsupported resolution.
pub fn render(
    scene: &Scene,
    settings: &RenderSettings,
    options: &OfflineOptions,
    renderer: Option<Renderer>,
) -> Result<OfflineRender, RendererError> {
    let mut renderer = match renderer {
        Some(r) => r,
        None => create_renderer()?,
    };
    renderer.reset(); // a reused renderer starts a fresh image (its lighting cache is kept)
    let mut s = settings.clone();
    s.target_fps = 0.0; // fixed batches
    s.samples_per_frame = options.batch.max(1);
    s.temporal = false; // the camera does not move: no history reuse needed
    let start = Instant::now();
    let mut last_print = Instant::now();
    let mut stats;
    loop {
        stats = renderer.render_frame(scene, &s, 0.0)?;
        // Wait for the batch: keeps the queue short and the statistics fresh.
        renderer.wait_stats();
        if stats.done {
            break;
        }
        if options.time_limit.is_some_and(|t| start.elapsed() >= t) {
            break;
        }
        if options.verbose && last_print.elapsed() > Duration::from_secs(2) {
            last_print = Instant::now();
            let st = renderer.stats();
            eprintln!(
                "  {} spp | {:.1}% pixels converged | mean rel. error {:.4} | {:.1}s",
                st.samples,
                st.converged_fraction * 100.0,
                st.mean_relative_error,
                start.elapsed().as_secs_f32()
            );
        }
    }
    // One more frame so that the denoiser runs on the final history.
    stats = renderer.render_frame(scene, &s, 0.0)?;
    renderer.wait_stats();
    Ok(OfflineRender { renderer, stats, elapsed: start.elapsed() })
}

/// Pre-computes the lighting of the whole scene (see
/// [`Renderer::start_bake`]) and waits for it. Returns the bake time, or
/// `None` when the GPU does not support the cache.
///
/// # Errors
/// Fails when the scene cannot be uploaded.
pub fn bake(
    renderer: &mut Renderer,
    scene: &Scene,
    settings: &RenderSettings,
    quality: crate::settings::BakeQuality,
) -> Result<Option<Duration>, RendererError> {
    let start = Instant::now();
    let mut s = settings.clone();
    s.target_fps = 0.0;
    // Upload the scene first, so that the bake does not see it as a change.
    renderer.sync_scene(scene, s.env_resolution);
    renderer.start_bake(scene, quality);
    if !renderer.is_baking() {
        return Ok(None);
    }
    while renderer.is_baking() {
        renderer.render_frame(scene, &s, 0.0)?;
        renderer.wait_idle();
    }
    Ok(Some(start.elapsed()))
}

/// Saves the tonemapped image (PNG, sRGB).
///
/// # Errors
/// Fails on readback or file errors.
pub fn save_png(renderer: &Renderer, settings: &RenderSettings, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    renderer.capture(settings)?.save(path)?;
    Ok(())
}

/// Saves the raw linear radiance estimate (Radiance `.hdr`).
///
/// # Errors
/// Fails on readback or file errors.
pub fn save_hdr(renderer: &Renderer, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let (w, h, px) = renderer.read_hdr()?;
    let img = image::Rgb32FImage::from_raw(w, h, px.into_iter().flatten().collect()).ok_or("bad image size")?;
    image::DynamicImage::ImageRgb32F(img).save(path)?;
    Ok(())
}
