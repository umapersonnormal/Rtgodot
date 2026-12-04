//! The wgpu path tracer.
//!
//! Per frame (port of `gpu_renderer.gd` / `path_tracer.gd`):
//! 1. Scene changes are packed and uploaded (only what changed).
//! 2. The accumulation mode is chosen: clear (scene/settings change),
//!    temporal reprojection (camera moved, temporal on), hold (camera just
//!    stopped: the reprojected image is kept for display while a fresh,
//!    unbiased accumulation starts) or progressive.
//! 3. Compute passes: guides (on change) → clear / reproject → adaptive mask
//!    → one path tracing dispatch per sample → denoiser.
//! 4. A render pass tonemaps the result into the window (or an offscreen
//!    texture for screenshots).
//!
//! Memory: 88 bytes per pixel with temporal reuse (60 without), versus 156 in
//! the Godot version: a 4K (3840 × 2160) render needs ~700 MiB.

pub mod params;
pub mod shaders;
pub mod sobol;

use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use glam::Vec2;

use crate::camera::CameraFrame;
use crate::gpu_scene::{Changes, PackedScene};
use crate::scene::Scene;
use crate::settings::{BakeQuality, RenderSettings, Tonemapper};
use params::{BloomParams, CacheParams, DisplayParams, FrameParams, PassParams};

/// Errors of the renderer.
#[derive(Debug)]
pub enum RendererError {
    /// No suitable GPU adapter.
    NoAdapter(String),
    /// Device creation failed.
    Device(String),
    /// The requested resolution exceeds the device limits.
    Resolution(String),
    /// Reading back from the GPU failed.
    Readback(String),
}

impl std::fmt::Display for RendererError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAdapter(e) => write!(f, "no GPU adapter: {e}"),
            Self::Device(e) => write!(f, "cannot create the GPU device: {e}"),
            Self::Resolution(e) => write!(f, "unsupported resolution: {e}"),
            Self::Readback(e) => write!(f, "GPU readback failed: {e}"),
        }
    }
}

impl std::error::Error for RendererError {}

/// Touch controls drawn over the image (see [`crate::input::TouchControls`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Overlay {
    /// Joystick centre and knob, in window pixels, and radius.
    pub joystick: Option<(Vec2, Vec2, f32)>,
    /// Up / down button centres, radius and pressed states.
    pub buttons: Option<(Vec2, Vec2, f32, bool, bool)>,
    /// Draw a progress bar along the bottom edge.
    pub progress_bar: bool,
}

/// Statistics of the accumulation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderStats {
    /// Samples per pixel accumulated in the current (fresh) history.
    pub samples: u32,
    /// Samples traced per pixel in the last frame.
    pub samples_per_frame: u32,
    /// Mean relative standard error of the pixels (from the GPU).
    pub mean_relative_error: f32,
    /// Fraction of pixels finished by adaptive sampling.
    pub converged_fraction: f32,
    /// True when tracing stopped (target samples reached or every pixel converged).
    pub done: bool,
    /// Accumulation mode of the last frame.
    pub mode: &'static str,
    /// Triangles in the scene.
    pub triangles: usize,
    /// Emissive triangles used for light sampling.
    pub emissive_triangles: u32,
    /// Internal resolution.
    pub width: u32,
    /// Internal resolution.
    pub height: u32,
}

/// State of the pre-computed lighting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CacheStatus {
    /// The GPU has fewer than 9 storage buffers per shader stage.
    Unsupported,
    /// Nothing baked yet.
    Empty,
    /// Baking: fraction done.
    Baking(f32),
    /// Baked and in use (when [`RenderSettings::use_cache`] is on).
    Ready {
        /// Cell size in world units.
        cell_size: f32,
        /// GPU memory of the table in bytes.
        bytes: u64,
    },
    /// The scene changed after the bake: not used until baked again.
    Stale,
}

/// GPU side of the pre-computed lighting cache.
struct CacheGpu {
    buffer: wgpu::Buffer,
    ubo: wgpu::Buffer,
    bg: wgpu::BindGroup,
    params: CacheParams,
}

/// A bake in progress.
struct BakeJob {
    done: u64,
    total: u64,
    batch: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Clear,
    Reproject,
    Hold,
    Progressive,
}

const PASS_SLOT: u64 = 256;
const SLOT_REPROJECT_CLEAR: u32 = 64;
const SLOT_REPROJECT: u32 = 65;
const SLOT_DENOISE_PREPARE: u32 = 66;
const SLOT_DENOISE_ITER: u32 = 67; // + iteration (max 8)
const PASS_SLOTS: u32 = 76;
/// Upper bound of samples per pixel per frame.
pub const MAX_SAMPLES_PER_FRAME: u32 = 64;
const GROUP: u32 = 8;

const SCENE_BUFFERS: usize = 8;

struct GrowBuffer {
    buffer: wgpu::Buffer,
    capacity: u64,
}

struct Targets {
    width: u32,
    height: u32,
    temporal: bool,
    history: wgpu::Texture,
    hold: wgpu::Texture,
    nd: wgpu::Texture,
    prev_nd: wgpu::Texture,
    _albedo: wgpu::Texture,
    _mask: wgpu::Texture,
    trace_bg: wgpu::BindGroup,
    guide_bg: wgpu::BindGroup,
    reproject_bg: wgpu::BindGroup,
    adaptive_bg: wgpu::BindGroup,
    args_bg: wgpu::BindGroup,
    denoise_bg: [wgpu::BindGroup; 2], // [0]: src dn1 -> dst dn0, [1]: src dn0 -> dst dn1
    display_bg: [wgpu::BindGroup; 2], // shows dn0 / dn1
    bloom_bg: [wgpu::BindGroup; 3],   // down-sample, blur x, blur y
    bloom_size: (u32, u32),
}

struct Pipelines {
    trace: wgpu::ComputePipeline,
    guide: wgpu::ComputePipeline,
    reproject: wgpu::ComputePipeline,
    adaptive: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    denoise: wgpu::ComputePipeline,
    display: wgpu::RenderPipeline,
    /// Pre-computed lighting bake (only when the cache is supported).
    bake: Option<wgpu::ComputePipeline>,
    bloom: wgpu::ComputePipeline,
}

struct Layouts {
    scene: wgpu::BindGroupLayout,
    frame: wgpu::BindGroupLayout,
    args: wgpu::BindGroupLayout,
    trace: wgpu::BindGroupLayout,
    guide: wgpu::BindGroupLayout,
    reproject: wgpu::BindGroupLayout,
    adaptive: wgpu::BindGroupLayout,
    denoise: wgpu::BindGroupLayout,
    pass: wgpu::BindGroupLayout,
    display: wgpu::BindGroupLayout,
    cache: wgpu::BindGroupLayout,
    bloom: wgpu::BindGroupLayout,
}

/// The path tracer.
#[allow(clippy::struct_excessive_bools)] // independent accumulation flags
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    output_format: wgpu::TextureFormat,
    layouts: Layouts,
    pipelines: Pipelines,
    frame_ubo: wgpu::Buffer,
    display_ubo: wgpu::Buffer,
    sobol_ubo: wgpu::Buffer,
    ocean_ubo: wgpu::Buffer,
    bloom_ubos: [wgpu::Buffer; 3],
    _pass_ubo: wgpu::Buffer,
    pass_bg: wgpu::BindGroup,
    stats_buffer: wgpu::Buffer,
    args_buffer: wgpu::Buffer,
    frame_bg: wgpu::BindGroup,
    stats_staging: wgpu::Buffer,
    stats_ready: Arc<AtomicBool>,
    stats_pending: bool,
    scene_buffers: Vec<GrowBuffer>,
    scene_bg: wgpu::BindGroup,
    targets: Option<Targets>,
    packed: PackedScene,
    // accumulation state
    last_camera: Option<CameraFrame>,
    prev_camera: Option<CameraFrame>,
    image_key: Option<[u32; 14]>,
    was_moving: bool,
    history_valid: bool,
    hold_valid: bool,
    accumulated: u32,
    sobol_base: u32,
    frame_index: u32,
    adaptive_done: bool,
    denoised_valid: Option<(u32, bool, [u32; 4])>,
    final_dn: usize,
    auto_spp: f32,
    /// Samples per frame while the camera moves (own controller, so the first
    /// moving frame is not as long as a still one: no hitch when walking starts).
    auto_spp_moving: f32,
    /// Whether the previous frame was a moving (reprojected) one.
    last_frame_moving: bool,
    stats: RenderStats,
    frames_since_stats: u32,
    max_texture_dimension: u32,
    // pre-computed lighting
    cache_supported: bool,
    cache: Option<CacheGpu>,
    bake: Option<BakeJob>,
    /// Baked and up to date with the scene.
    cache_ready: bool,
    /// Baked, but the scene changed since.
    cache_stale: bool,
    /// Whether the last frame read the cache (a change restarts the image).
    cache_active_last: bool,
    /// Bake rays per frame (adjusted to the frame time).
    auto_bake: f32,
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: if dynamic { NonZeroU64::new(16) } else { None },
        },
        count: None,
    }
}

fn texture_entry(binding: u32, visibility: wgpu::ShaderStages, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    }
}

fn uint_texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: D2, multisampled: false },
        count: None,
    }
}

fn rw_storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_texture_entry(
    binding: u32,
    access: wgpu::StorageTextureAccess,
    format: wgpu::TextureFormat,
    dim: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture { access, format, view_dimension: dim },
        count: None,
    }
}

const D2: wgpu::TextureViewDimension = wgpu::TextureViewDimension::D2;
const D2A: wgpu::TextureViewDimension = wgpu::TextureViewDimension::D2Array;
const HISTORY_LAYERS: u32 = 5;
/// History length (frames) while only the ocean moves.
const ANIMATED_HISTORY: f32 = 8.0;
/// Block size of the lens glare image: the glare keeps the same size
/// relative to the image at any resolution (about 1 % of the width).
fn bloom_factor(width: u32) -> u32 {
    (width / 200).clamp(2, 32)
}

impl Renderer {
    /// Creates a GPU device suitable for the path tracer.
    ///
    /// # Errors
    /// Fails when no adapter or device is available.
    pub async fn request_device(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), RendererError> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: surface,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| RendererError::NoAdapter(e.to_string()))?;
        let limits = adapter.limits();
        if limits.max_storage_buffers_per_shader_stage < SCENE_BUFFERS as u32 {
            return Err(RendererError::Device(format!(
                "the GPU allows {} storage buffers per shader stage, the path tracer needs {SCENE_BUFFERS}",
                limits.max_storage_buffers_per_shader_stage
            )));
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("luz"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| RendererError::Device(e.to_string()))?;
        Ok((adapter, device, queue))
    }

    /// Builds pipelines and resources. `output_format` is the format of the
    /// textures the display pass draws into.
    #[must_use]
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, output_format: wgpu::TextureFormat) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let mut scene_entries = vec![uniform_entry(0, cs, false)];
        scene_entries.extend((1..=SCENE_BUFFERS as u32).map(storage_entry));
        scene_entries.push(uniform_entry(9, cs, false));
        scene_entries.push(uniform_entry(10, cs, false));
        let bgl = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let rw = wgpu::StorageTextureAccess::ReadWrite;
        let wo = wgpu::StorageTextureAccess::WriteOnly;
        let r32 = wgpu::TextureFormat::R32Float;
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let u32f = wgpu::TextureFormat::R32Uint;
        let layouts = Layouts {
            scene: bgl("scene", &scene_entries),
            // Passes that do not trace rays only see the frame parameters: this
            // keeps them within 8 storage buffers per stage (WebGPU minimum).
            frame: bgl("frame", &[uniform_entry(0, cs, false)]),
            args: bgl("args", &[rw_storage_entry(0, true), rw_storage_entry(1, false), storage_texture_entry(2, wo, u32f, D2)]),
            trace: bgl("trace", &[storage_texture_entry(0, rw, r32, D2A), uint_texture_entry(1)]),
            guide: bgl("guide", &[storage_texture_entry(0, wo, f16, D2), storage_texture_entry(1, wo, f16, D2)]),
            reproject: bgl(
                "reproject",
                &[storage_texture_entry(0, rw, r32, D2A), texture_entry(1, cs, D2A), texture_entry(2, cs, D2), texture_entry(3, cs, D2)],
            ),
            adaptive: bgl(
                "adaptive",
                &[
                    texture_entry(0, cs, D2A),
                    storage_texture_entry(1, wo, r32, D2),
                    rw_storage_entry(2, false),
                    storage_texture_entry(3, wo, u32f, D2),
                ],
            ),
            denoise: bgl(
                "denoise",
                &[
                    texture_entry(0, cs, D2A),
                    texture_entry(1, cs, D2A),
                    texture_entry(2, cs, D2),
                    texture_entry(3, cs, D2),
                    texture_entry(4, cs, D2),
                    storage_texture_entry(5, wo, f16, D2),
                ],
            ),
            pass: bgl("pass", &[uniform_entry(0, cs, true)]),
            display: bgl(
                "display",
                &[
                    uniform_entry(0, fs, false),
                    texture_entry(1, fs, D2A),
                    texture_entry(2, fs, D2A),
                    texture_entry(3, fs, D2),
                    texture_entry(4, fs, D2),
                    texture_entry(5, fs, D2),
                    texture_entry(6, fs, D2),
                    texture_entry(7, fs, D2),
                ],
            ),
            bloom: bgl(
                "bloom",
                &[
                    uniform_entry(0, cs, false),
                    texture_entry(1, cs, D2A),
                    texture_entry(2, cs, D2A),
                    texture_entry(3, cs, D2),
                    storage_texture_entry(4, wo, f16, D2),
                ],
            ),
            cache: bgl("cache", &[rw_storage_entry(0, false), uniform_entry(1, cs, false)]),
        };
        // The cache is a 9th storage buffer for the path tracing pass.
        let cache_supported = device.limits().max_storage_buffers_per_shader_stage > SCENE_BUFFERS as u32;
        let pipelines = Self::create_pipelines(&device, &layouts, output_format, cache_supported);

        let frame_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame params"),
            size: std::mem::size_of::<FrameParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let display_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display params"),
            size: std::mem::size_of::<DisplayParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sobol_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sobol"),
            size: 512,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&sobol_ubo, 0, bytemuck::cast_slice(&sobol::SOBOL_DIRECTIONS));
        let bloom_ubos: [wgpu::Buffer; 3] = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bloom params"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        // Ocean parameters (all zero = no ocean).
        let ocean_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ocean"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pass_ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pass params"),
            size: PASS_SLOT * u64::from(PASS_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut slots = vec![0_u8; (PASS_SLOT * u64::from(PASS_SLOTS)) as usize];
        let mut put = |slot: u32, p: PassParams| {
            let o = (u64::from(slot) * PASS_SLOT) as usize;
            slots[o..o + 16].copy_from_slice(bytemuck::bytes_of(&p));
        };
        for s in 0..MAX_SAMPLES_PER_FRAME {
            put(s, PassParams { index: s, ..PassParams::default() });
        }
        put(SLOT_REPROJECT_CLEAR, PassParams { mode: 0, ..PassParams::default() });
        put(SLOT_REPROJECT, PassParams { mode: 1, ..PassParams::default() });
        put(SLOT_DENOISE_PREPARE, PassParams { mode: 0, ..PassParams::default() });
        for i in 0..8 {
            put(SLOT_DENOISE_ITER + i, PassParams { index: i, step: 1 << i, mode: 1, pad: 0 });
        }
        queue.write_buffer(&pass_ubo, 0, &slots);
        let pass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pass"),
            layout: &layouts.pass,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &pass_ubo, offset: 0, size: NonZeroU64::new(16) }),
            }],
        });
        let stats_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let args_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trace dispatch args"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let frame_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("frame"),
            layout: &layouts.frame,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: frame_ubo.as_entire_binding() }],
        });
        let stats_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scene_buffers: Vec<GrowBuffer> = (0..SCENE_BUFFERS)
            .map(|i| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("scene"),
                    size: 256,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let _ = i;
                GrowBuffer { buffer, capacity: 256 }
            })
            .collect();
        let scene_bg = Self::create_scene_bind_group(&device, &layouts.scene, &frame_ubo, &sobol_ubo, &ocean_ubo, &scene_buffers);
        let max_texture_dimension = device.limits().max_texture_dimension_2d;
        // An empty one-entry table until the first bake (every lookup misses).
        let cache = cache_supported.then(|| Self::create_cache(&device, &layouts.cache, 1, CacheParams::default()));
        Self {
            device,
            queue,
            output_format,
            layouts,
            pipelines,
            frame_ubo,
            display_ubo,
            sobol_ubo,
            ocean_ubo,
            bloom_ubos,
            _pass_ubo: pass_ubo,
            pass_bg,
            stats_buffer,
            args_buffer,
            frame_bg,
            stats_staging,
            stats_ready: Arc::new(AtomicBool::new(false)),
            stats_pending: false,
            scene_buffers,
            scene_bg,
            targets: None,
            packed: PackedScene::default(),
            last_camera: None,
            prev_camera: None,
            image_key: None,
            was_moving: false,
            history_valid: false,
            hold_valid: false,
            accumulated: 0,
            sobol_base: 0,
            frame_index: 0,
            adaptive_done: false,
            denoised_valid: None,
            final_dn: 0,
            auto_spp: 1.0,
            auto_spp_moving: 1.0,
            last_frame_moving: false,
            stats: RenderStats::default(),
            frames_since_stats: 0,
            max_texture_dimension,
            cache_supported,
            cache,
            bake: None,
            cache_ready: false,
            cache_stale: false,
            cache_active_last: false,
            auto_bake: 65_536.0,
        }
    }

    fn create_cache(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, entries: u32, params: CacheParams) -> CacheGpu {
        // New buffers are zero filled: an empty table.
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lighting cache"),
            size: u64::from(entries) * 20,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let ubo = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cache params"),
            size: std::mem::size_of::<CacheParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cache"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ubo.as_entire_binding() },
            ],
        });
        CacheGpu { buffer, ubo, bg, params }
    }

    /// Starts pre-computing the lighting of the whole scene (every surface,
    /// seen by the camera or not). The work is spread over the next calls to
    /// [`Self::render_frame`], which show the previous image meanwhile; the
    /// path tracer then reads the result (see `shaders/cache.wgsl`).
    /// Does nothing when the cache is not supported or the scene is empty.
    pub fn start_bake(&mut self, scene: &Scene, quality: BakeQuality) {
        if !self.cache_supported {
            return;
        }
        let bounds = scene.bounds();
        let area = scene.surface_area();
        if bounds.is_empty() || area <= 0.0 {
            return;
        }
        let cell = (area / quality.cells()).sqrt().max(1e-4);
        let limits = self.device.limits();
        let max_bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let mut entries = quality.entries();
        while u64::from(entries) * 20 > max_bytes && entries > 1 << 12 {
            entries /= 2;
        }
        // A small margin so that rays start outside the outermost surfaces too.
        let margin = (bounds.max - bounds.min) * 0.01 + glam::Vec3::splat(cell);
        let (lo, hi) = (bounds.min - margin, bounds.max + margin);
        let params = CacheParams { bmin: [lo.x, lo.y, lo.z, cell], bmax: [hi.x, hi.y, hi.z, 0.0], info: [0, 0x5eed, 0, 0] };
        self.cache = Some(Self::create_cache(&self.device, &self.layouts.cache, entries, params));
        self.bake = Some(BakeJob { done: 0, total: quality.rays(), batch: 0 });
        self.cache_ready = false;
        self.cache_stale = false;
    }

    /// Stops a bake in progress (the partial result is discarded).
    pub fn cancel_bake(&mut self) {
        if self.bake.take().is_some() {
            self.cache = self.cache_supported.then(|| Self::create_cache(&self.device, &self.layouts.cache, 1, CacheParams::default()));
        }
    }

    /// Whether a bake is in progress.
    #[must_use]
    pub fn is_baking(&self) -> bool {
        self.bake.is_some()
    }

    /// State of the pre-computed lighting.
    #[must_use]
    pub fn cache_status(&self) -> CacheStatus {
        if !self.cache_supported {
            CacheStatus::Unsupported
        } else if let Some(job) = &self.bake {
            CacheStatus::Baking(job.done as f32 / job.total as f32)
        } else if self.cache_stale {
            CacheStatus::Stale
        } else if self.cache_ready {
            let c = self.cache.as_ref().expect("cache");
            CacheStatus::Ready { cell_size: c.params.bmin[3], bytes: c.buffer.size() }
        } else {
            CacheStatus::Empty
        }
    }

    /// Waits until the GPU has finished all submitted work.
    pub fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }

    /// Runs one slice of the bake (`frame_ms` tunes the slice to the frame
    /// budget; 0 = offline, large slices).
    fn bake_step(&mut self, settings: &RenderSettings, frame_ms: f32) {
        const MAX_THREADS: f32 = 65_535.0 * 64.0;
        if settings.target_fps > 0.0 && frame_ms > 0.0 {
            let budget = 1000.0 / settings.target_fps;
            if frame_ms < budget * 0.8 {
                self.auto_bake = (self.auto_bake * 1.25).min(MAX_THREADS);
            } else if frame_ms > budget * 1.1 {
                self.auto_bake = (self.auto_bake * 0.75).max(4096.0);
            }
        }
        let (Some(job), Some(cache), Some(pipeline)) = (&mut self.bake, &mut self.cache, &self.pipelines.bake) else { return };
        let want = if settings.target_fps > 0.0 { self.auto_bake } else { MAX_THREADS / 4.0 };
        let threads = (want as u64).min(job.total - job.done).max(1) as u32;
        cache.params.info = [job.batch, 0x5eed, threads, 0];
        self.queue.write_buffer(&cache.ubo, 0, bytemuck::bytes_of(&cache.params));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bake") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("bake"), timestamp_writes: None });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.scene_bg, &[]);
            pass.set_bind_group(3, &cache.bg, &[]);
            pass.dispatch_workgroups(threads.div_ceil(64), 1, 1);
        }
        self.queue.submit([enc.finish()]);
        job.done += u64::from(threads);
        job.batch += 1;
        if job.done >= job.total {
            self.bake = None;
            self.cache_ready = true;
        }
    }

    fn create_pipelines(device: &wgpu::Device, l: &Layouts, output_format: wgpu::TextureFormat, cache: bool) -> Pipelines {
        let compute_with = |label: &str, src: String, groups: &[Option<&wgpu::BindGroupLayout>]| {
            let module = device
                .create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let compute = |label: &str, src: String, group0: &wgpu::BindGroupLayout, group1: &wgpu::BindGroupLayout| {
            compute_with(label, src, &[Some(group0), Some(group1), Some(&l.pass)])
        };
        let display_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("display"),
            source: wgpu::ShaderSource::Wgsl(shaders::display().into()),
        });
        let display_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("display"),
            bind_group_layouts: &[Some(&l.display)],
            immediate_size: 0,
        });
        let display = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("display"),
            layout: Some(&display_layout),
            vertex: wgpu::VertexState {
                module: &display_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &display_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState { format: output_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Pipelines {
            trace: if cache {
                compute_with("trace", shaders::trace(true), &[Some(&l.scene), Some(&l.trace), Some(&l.pass), Some(&l.cache)])
            } else {
                compute("trace", shaders::trace(false), &l.scene, &l.trace)
            },
            bake: cache.then(|| compute_with("bake", shaders::bake(), &[Some(&l.scene), None, None, Some(&l.cache)])),
            bloom: compute_with("bloom", shaders::bloom(), &[Some(&l.bloom)]),
            guide: compute("guide", shaders::guide(), &l.scene, &l.guide),
            reproject: compute("reproject", shaders::reproject(), &l.frame, &l.reproject),
            adaptive: compute("adaptive", shaders::adaptive(), &l.frame, &l.adaptive),
            args: compute("args", shaders::args(), &l.frame, &l.args),
            denoise: compute("denoise", shaders::denoise(), &l.frame, &l.denoise),
            display,
        }
    }

    fn create_scene_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        frame: &wgpu::Buffer,
        sobol: &wgpu::Buffer,
        ocean: &wgpu::Buffer,
        buffers: &[GrowBuffer],
    ) -> wgpu::BindGroup {
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: frame.as_entire_binding() }];
        for (i, b) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.buffer.as_entire_binding() });
        }
        entries.push(wgpu::BindGroupEntry { binding: 9, resource: sobol.as_entire_binding() });
        entries.push(wgpu::BindGroupEntry { binding: 10, resource: ocean.as_entire_binding() });
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("scene"), layout, entries: &entries })
    }

    /// The device.
    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The queue.
    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Format the display pass renders to.
    #[must_use]
    pub fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }

    /// The packed scene (also usable as a [`crate::camera::Collider`]).
    #[must_use]
    pub fn packed_scene(&self) -> &PackedScene {
        &self.packed
    }

    /// Statistics of the last frame.
    #[must_use]
    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    /// Largest supported internal width/height.
    #[must_use]
    pub fn max_resolution(&self) -> u32 {
        self.max_texture_dimension
    }

    /// Restarts the accumulation.
    pub fn reset(&mut self) {
        self.history_valid = false;
        self.hold_valid = false;
    }

    fn upload(&mut self, index: usize, data: &[u8]) -> bool {
        let size = (data.len() as u64).max(16).next_multiple_of(4);
        let b = &mut self.scene_buffers[index];
        let mut recreated = false;
        if size > b.capacity {
            let cap = size.max(b.capacity * 3 / 2).next_multiple_of(256);
            b.buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scene"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            b.capacity = cap;
            recreated = true;
        }
        if !data.is_empty() {
            let mut padded;
            let bytes = if data.len().is_multiple_of(4) {
                data
            } else {
                padded = data.to_vec();
                padded.resize(data.len().next_multiple_of(4), 0);
                &padded[..]
            };
            self.queue.write_buffer(&self.scene_buffers[index].buffer, 0, bytes);
        }
        recreated
    }

    /// Packs and uploads scene changes. Called by [`Self::render_frame`].
    pub fn sync_scene(&mut self, scene: &Scene, env_resolution: u32) -> Changes {
        if self.packed.env_resolution != env_resolution {
            self.packed.env_resolution = env_resolution;
            self.packed.invalidate();
        }
        let ch = self.packed.update(scene);
        let mut recreated = false;
        if ch.geometry {
            recreated |= self.upload(0, bytemuck::cast_slice(&self.packed.vertices.clone()));
            recreated |= self.upload(1, bytemuck::cast_slice(&self.packed.triangles.clone()));
        }
        if ch.geometry || ch.instances {
            let mut nodes = self.packed.blas_nodes.clone();
            nodes.extend_from_slice(&self.packed.tlas_nodes);
            recreated |= self.upload(2, bytemuck::cast_slice(&nodes));
            let inst = if self.packed.instances.is_empty() {
                vec![crate::gpu_scene::GpuInstance::default()]
            } else {
                self.packed.instances.clone()
            };
            recreated |= self.upload(3, bytemuck::cast_slice(&inst));
        }
        if ch.materials {
            recreated |= self.upload(4, bytemuck::cast_slice(&self.packed.materials.clone()));
        }
        if ch.lights {
            recreated |= self.upload(5, bytemuck::cast_slice(&self.packed.lights.clone()));
            recreated |= self.upload(6, bytemuck::cast_slice(&self.packed.light_entries.clone()));
        }
        if ch.environment {
            recreated |= self.upload(7, bytemuck::cast_slice(self.packed.env_data().to_vec().as_slice()));
        }
        if ch.ocean {
            let params = scene.ocean().map_or([[0.0_f32; 4]; 4], crate::ocean::Ocean::to_gpu);
            self.queue.write_buffer(&self.ocean_ubo, 0, bytemuck::cast_slice(&params));
        }
        if recreated {
            self.scene_bg = Self::create_scene_bind_group(
                &self.device,
                &self.layouts.scene,
                &self.frame_ubo,
                &self.sobol_ubo,
                &self.ocean_ubo,
                &self.scene_buffers,
            );
        }
        ch
    }

    fn make_texture(&self, label: &str, w: u32, h: u32, layers: u32, format: wgpu::TextureFormat, storage: bool) -> wgpu::Texture {
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        if storage {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    fn ensure_targets(&mut self, width: u32, height: u32, temporal: bool) -> Result<bool, RendererError> {
        if let Some(t) = &self.targets {
            if t.width == width && t.height == height && t.temporal == temporal {
                return Ok(false);
            }
        }
        if width == 0 || height == 0 || width > self.max_texture_dimension || height > self.max_texture_dimension {
            return Err(RendererError::Resolution(format!("{width}x{height} (device maximum {})", self.max_texture_dimension)));
        }
        self.targets = None; // free the old targets first (4K targets are large)
        let r32 = wgpu::TextureFormat::R32Float;
        let f16 = wgpu::TextureFormat::Rgba16Float;
        let history = self.make_texture("history", width, height, HISTORY_LAYERS, r32, true);
        // Hold / previous history and previous normals only exist with temporal reuse.
        let (hw, hh) = if temporal { (width, height) } else { (1, 1) };
        let hold = self.make_texture("hold", hw, hh, HISTORY_LAYERS, r32, true);
        let prev_nd = self.make_texture("prev nd", hw, hh, 1, f16, true);
        let nd = self.make_texture("nd", width, height, 1, f16, true);
        let albedo = self.make_texture("albedo", width, height, 1, f16, true);
        let mask = self.make_texture("mask", width, height, 1, r32, true);
        // Active pixel list (+ one row holding its length).
        let list = self.make_texture("active list", width, height + 1, 1, wgpu::TextureFormat::R32Uint, true);
        let dn = [self.make_texture("dn0", width, height, 1, f16, true), self.make_texture("dn1", width, height, 1, f16, true)];
        let bloom_factor = bloom_factor(width);
        let bloom_size = (width.div_ceil(bloom_factor), height.div_ceil(bloom_factor));
        let bloom = [
            self.make_texture("bloom a", bloom_size.0, bloom_size.1, 1, f16, true),
            self.make_texture("bloom b", bloom_size.0, bloom_size.1, 1, f16, true),
        ];
        let array_view = |t: &wgpu::Texture| {
            t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(D2A), ..wgpu::TextureViewDescriptor::default() })
        };
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let history_v = array_view(&history);
        let hold_v = array_view(&hold);
        let nd_v = view(&nd);
        let prev_nd_v = view(&prev_nd);
        let albedo_v = view(&albedo);
        let mask_v = view(&mask);
        let list_v = view(&list);
        let dn_v = [view(&dn[0]), view(&dn[1])];
        let bloom_v = [view(&bloom[0]), view(&bloom[1])];
        let tv = wgpu::BindingResource::TextureView;
        let bg = |label: &str, layout: &wgpu::BindGroupLayout, res: Vec<wgpu::BindingResource>| {
            let entries: Vec<wgpu::BindGroupEntry> =
                res.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let l = &self.layouts;
        let targets = Targets {
            width,
            height,
            temporal,
            trace_bg: bg("trace", &l.trace, vec![tv(&history_v), tv(&list_v)]),
            guide_bg: bg("guide", &l.guide, vec![tv(&nd_v), tv(&albedo_v)]),
            reproject_bg: bg("reproject", &l.reproject, vec![tv(&history_v), tv(&hold_v), tv(&prev_nd_v), tv(&nd_v)]),
            adaptive_bg: bg("adaptive", &l.adaptive, vec![tv(&history_v), tv(&mask_v), self.stats_buffer.as_entire_binding(), tv(&list_v)]),
            args_bg: bg("args", &l.args, vec![self.stats_buffer.as_entire_binding(), self.args_buffer.as_entire_binding(), tv(&list_v)]),
            denoise_bg: [
                bg("denoise a", &l.denoise, vec![tv(&history_v), tv(&hold_v), tv(&nd_v), tv(&albedo_v), tv(&dn_v[1]), tv(&dn_v[0])]),
                bg("denoise b", &l.denoise, vec![tv(&history_v), tv(&hold_v), tv(&nd_v), tv(&albedo_v), tv(&dn_v[0]), tv(&dn_v[1])]),
            ],
            display_bg: [
                bg(
                    "display 0",
                    &l.display,
                    vec![
                        self.display_ubo.as_entire_binding(),
                        tv(&history_v),
                        tv(&hold_v),
                        tv(&dn_v[0]),
                        tv(&nd_v),
                        tv(&albedo_v),
                        tv(&mask_v),
                        tv(&bloom_v[0]),
                    ],
                ),
                bg(
                    "display 1",
                    &l.display,
                    vec![
                        self.display_ubo.as_entire_binding(),
                        tv(&history_v),
                        tv(&hold_v),
                        tv(&dn_v[1]),
                        tv(&nd_v),
                        tv(&albedo_v),
                        tv(&mask_v),
                        tv(&bloom_v[0]),
                    ],
                ),
            ],
            bloom_bg: [
                bg(
                    "bloom down",
                    &l.bloom,
                    vec![self.bloom_ubos[0].as_entire_binding(), tv(&history_v), tv(&hold_v), tv(&bloom_v[1]), tv(&bloom_v[0])],
                ),
                bg(
                    "bloom x",
                    &l.bloom,
                    vec![self.bloom_ubos[1].as_entire_binding(), tv(&history_v), tv(&hold_v), tv(&bloom_v[0]), tv(&bloom_v[1])],
                ),
                bg(
                    "bloom y",
                    &l.bloom,
                    vec![self.bloom_ubos[2].as_entire_binding(), tv(&history_v), tv(&hold_v), tv(&bloom_v[1]), tv(&bloom_v[0])],
                ),
            ],
            bloom_size,
            history,
            hold,
            nd,
            prev_nd,
            _albedo: albedo,
            _mask: mask,
        };
        self.targets = Some(targets);
        Ok(true)
    }

    fn poll_stats(&mut self) {
        if !self.stats_pending {
            return;
        }
        let _ = self.device.poll(wgpu::PollType::Poll);
        if !self.stats_ready.load(Ordering::Acquire) {
            return;
        }
        {
            let slice = self.stats_staging.slice(..);
            if let Ok(view) = slice.get_mapped_range() {
                let v: &[u32] = bytemuck::cast_slice(&view);
                let pixels = (self.stats.width * self.stats.height).max(1);
                self.stats.mean_relative_error = v[0] as f32 / 1000.0 / v[3].max(1) as f32;
                self.stats.converged_fraction = v[1] as f32 / pixels as f32;
            }
        }
        self.stats_staging.unmap();
        self.stats_ready.store(false, Ordering::Release);
        self.stats_pending = false;
    }

    /// Waits for the pending statistics readback (used by offline rendering).
    pub fn wait_stats(&mut self) {
        if self.stats_pending {
            let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            self.poll_stats();
        }
    }

    /// Records and submits the compute work of one frame.
    ///
    /// `frame_ms` is the duration of the previous frame (drives `target_fps`).
    ///
    /// # Errors
    /// Fails when the resolution is not supported by the device.
    pub fn render_frame(&mut self, scene: &Scene, settings: &RenderSettings, frame_ms: f32) -> Result<RenderStats, RendererError> {
        self.poll_stats();
        let changes = self.sync_scene(scene, settings.env_resolution);
        if changes.any() {
            // The cache describes the scene as it was baked.
            if self.bake.as_ref().is_some_and(|j| j.done > 0) {
                self.cancel_bake();
            } else if self.cache_ready {
                self.cache_stale = true;
            }
        }
        let cache_active = self.cache_ready && !self.cache_stale && self.bake.is_none() && settings.use_cache;
        let cache_switched = cache_active != self.cache_active_last;
        self.cache_active_last = cache_active;
        let resized = self.ensure_targets(settings.width, settings.height, settings.temporal)?;
        let key = settings.image_key();
        let aspect = settings.width as f32 / settings.height as f32;
        let cam = scene.camera.frame(aspect);
        // Only the ocean moved: keep the image and reproject it like a camera
        // move (a short history follows the waves without ghosting).
        let ocean_moved = changes.ocean && !Changes { ocean: false, ..changes }.any();
        let reset = (changes.any() && !ocean_moved) || resized || cache_switched || self.image_key != Some(key) || !self.history_valid;
        let camera_moved = self.last_camera.is_some_and(|c| c != cam) || ocean_moved;
        self.image_key = Some(key);
        let mode = if reset {
            Mode::Clear
        } else if camera_moved {
            if settings.temporal { Mode::Reproject } else { Mode::Clear }
        } else if self.was_moving && settings.temporal {
            Mode::Hold
        } else {
            Mode::Progressive
        };
        let guides_needed = reset || camera_moved;
        match mode {
            Mode::Clear | Mode::Reproject => self.hold_valid = false,
            Mode::Hold => self.hold_valid = true,
            Mode::Progressive => {}
        }
        if mode != Mode::Progressive {
            self.accumulated = 0;
            self.sobol_base = 0;
            self.adaptive_done = false;
            self.stats.converged_fraction = 0.0;
            self.denoised_valid = None;
        }
        self.was_moving = camera_moved;
        let prev_cam = if mode == Mode::Reproject { self.last_camera.unwrap_or(cam) } else { cam };
        self.last_camera = Some(cam);
        self.prev_camera = Some(prev_cam);

        // Adaptive stop: every pixel reached the noise threshold.
        if mode == Mode::Progressive
            && settings.noise_threshold > 0.0
            && self.accumulated >= settings.adaptive_min_samples
            && self.stats.converged_fraction >= 1.0
        {
            self.adaptive_done = true;
        }
        let done = mode == Mode::Progressive
            && (self.adaptive_done || (settings.target_samples > 0 && self.accumulated >= settings.target_samples));

        // Samples this frame: FPS target adjusts the count (never the resolution).
        // Moving and still frames have separate controllers, and a controller
        // only learns from a previous frame of its own kind.
        let moving = mode == Mode::Reproject;
        let same_kind = moving == self.last_frame_moving;
        self.last_frame_moving = moving;
        let auto = if moving { &mut self.auto_spp_moving } else { &mut self.auto_spp };
        if settings.target_fps > 0.0 && frame_ms > 0.0 && same_kind && !done {
            let budget = 1000.0 / settings.target_fps;
            if frame_ms < budget * 0.8 {
                *auto = (*auto * 1.25 + 0.25).min(MAX_SAMPLES_PER_FRAME as f32);
            } else if frame_ms > budget * 1.1 {
                *auto = (*auto * 0.75).max(1.0);
            }
        }
        let mut spp = if settings.target_fps > 0.0 { *auto as u32 } else { settings.samples_per_frame };
        spp = spp.clamp(1, MAX_SAMPLES_PER_FRAME);
        if settings.target_samples > 0 && !done {
            spp = spp.min(settings.target_samples.saturating_sub(self.accumulated).max(1));
        }

        let mut flags = 0;
        if settings.next_event_estimation {
            flags |= params::FLAG_NEE;
            if settings.multiple_importance_sampling {
                flags |= params::FLAG_MIS;
            }
        }
        if settings.russian_roulette {
            flags |= params::FLAG_RR;
        }
        if settings.depth_of_field && scene.camera.aperture_radius > 0.0 {
            flags |= params::FLAG_DOF;
        }
        if scene.sky().visible {
            flags |= params::FLAG_ENV_VISIBLE;
        }
        if self.hold_valid {
            flags |= params::FLAG_HOLD_VALID;
        }
        if cache_active {
            flags |= params::FLAG_CACHE;
        }
        if settings.many_lights {
            flags |= params::FLAG_RIS;
        }
        let v4 = |v: glam::Vec3, w: f32| [v.x, v.y, v.z, w];
        let p = &self.packed;
        let fp = FrameParams {
            cam_pos: v4(cam.position, scene.camera.aperture_radius),
            cam_right: v4(cam.right, cam.tan_half_x),
            cam_up: v4(cam.up, cam.tan_half_y),
            cam_fwd: v4(cam.forward, scene.camera.focus_distance),
            prev_pos: v4(prev_cam.position, 0.0),
            prev_right: v4(prev_cam.right, prev_cam.tan_half_x),
            prev_up: v4(prev_cam.up, prev_cam.tan_half_y),
            prev_fwd: v4(prev_cam.forward, 0.0),
            resolution: [settings.width as f32, settings.height as f32, 1.0 / settings.width as f32, 1.0 / settings.height as f32],
            env: [p.env.width as f32, p.env.height as f32, scene.sky().intensity, p.env.average_f],
            lighting: [p.env_pmf, p.total_power, settings.firefly_clamp, 0.0],
            filt: [
                settings.denoiser_sigma_luminance,
                settings.denoiser_sigma_normal,
                settings.denoiser_sigma_depth,
                if ocean_moved { settings.temporal_max_history.min(ANIMATED_HISTORY) } else { settings.temporal_max_history },
            ],
            adaptive: [settings.noise_threshold, settings.adaptive_min_samples as f32, 0.0, 0.0],
            frame: [
                (self.frame_index.wrapping_add(settings.seed.wrapping_mul(1_000_003))) & 0x003F_FFFF,
                settings.max_bounces,
                flags,
                settings.russian_roulette_start,
            ],
            counts: [p.light_entry_count(), p.analytic_count, p.instances.len() as u32, p.blas_nodes.len() as u32],
            sampling: [self.sobol_base & 0x7FFF_FFFF, settings.seed, 0, 0],
        };
        self.queue.write_buffer(&self.frame_ubo, 0, bytemuck::bytes_of(&fp));
        if self.bake.is_some() {
            // Baking: the GPU time goes to the bake, the image is kept as is.
            self.bake_step(settings, frame_ms);
            self.history_valid = false;
            self.stats.mode = "bake";
            self.stats.samples_per_frame = 0;
            self.stats.done = false;
            return Ok(self.stats);
        }

        let want_stats = !done && !self.stats_pending && {
            self.frames_since_stats += 1;
            self.frames_since_stats >= 8 || settings.target_fps == 0.0
        };
        let denoise_key = (
            settings.denoiser_iterations,
            settings.denoiser,
            [
                settings.denoiser_sigma_luminance.to_bits(),
                settings.denoiser_sigma_normal.to_bits(),
                settings.denoiser_sigma_depth.to_bits(),
                u32::from(self.hold_valid),
            ],
        );
        let denoise = settings.denoiser && settings.denoiser_iterations > 0 && (!done || self.denoised_valid != Some(denoise_key));

        let t = self.targets.as_ref().expect("targets");
        let (gx, gy) = (settings.width.div_ceil(GROUP), settings.height.div_ceil(GROUP));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        if mode == Mode::Reproject || mode == Mode::Hold {
            let extent = |layers: u32| wgpu::Extent3d { width: settings.width, height: settings.height, depth_or_array_layers: layers };
            enc.copy_texture_to_texture(t.history.as_image_copy(), t.hold.as_image_copy(), extent(HISTORY_LAYERS));
            if mode == Mode::Reproject {
                enc.copy_texture_to_texture(t.nd.as_image_copy(), t.prev_nd.as_image_copy(), extent(1));
            }
        }
        if !done {
            enc.clear_buffer(&self.stats_buffer, 0, None);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("path tracing"), timestamp_writes: None });
            let slot = |s: u32| (u64::from(s) * PASS_SLOT) as u32;
            if guides_needed {
                pass.set_pipeline(&self.pipelines.guide);
                pass.set_bind_group(0, &self.scene_bg, &[]);
                pass.set_bind_group(1, &t.guide_bg, &[]);
                pass.set_bind_group(2, &self.pass_bg, &[0]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            if mode != Mode::Progressive {
                pass.set_pipeline(&self.pipelines.reproject);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, &t.reproject_bg, &[]);
                let s = if mode == Mode::Reproject { SLOT_REPROJECT } else { SLOT_REPROJECT_CLEAR };
                pass.set_bind_group(2, &self.pass_bg, &[slot(s)]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
            if !done {
                // Adaptive mask + list of the pixels that still need samples,
                // then the indirect arguments for the compacted dispatch.
                pass.set_pipeline(&self.pipelines.adaptive);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, &t.adaptive_bg, &[]);
                pass.set_bind_group(2, &self.pass_bg, &[0]);
                pass.dispatch_workgroups(gx, gy, 1);
                pass.set_pipeline(&self.pipelines.args);
                pass.set_bind_group(1, &t.args_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&self.pipelines.trace);
                pass.set_bind_group(0, &self.scene_bg, &[]);
                pass.set_bind_group(1, &t.trace_bg, &[]);
                if let Some(cache) = &self.cache {
                    pass.set_bind_group(3, &cache.bg, &[]);
                }
                for s in 0..spp {
                    pass.set_bind_group(2, &self.pass_bg, &[slot(s)]);
                    pass.dispatch_workgroups_indirect(&self.args_buffer, 0);
                }
            }
            if denoise {
                pass.set_pipeline(&self.pipelines.denoise);
                pass.set_bind_group(0, &self.frame_bg, &[]);
                pass.set_bind_group(1, &t.denoise_bg[0], &[]);
                pass.set_bind_group(2, &self.pass_bg, &[slot(SLOT_DENOISE_PREPARE)]);
                pass.dispatch_workgroups(gx, gy, 1);
                let iters = settings.denoiser_iterations.min(8);
                let mut cur = 0; // dn index holding the latest result
                for i in 0..iters {
                    let bgi = usize::from(cur == 0); // read cur, write the other
                    pass.set_bind_group(1, &t.denoise_bg[bgi], &[]);
                    pass.set_bind_group(2, &self.pass_bg, &[slot(SLOT_DENOISE_ITER + i)]);
                    pass.dispatch_workgroups(gx, gy, 1);
                    cur = 1 - cur;
                }
                self.final_dn = cur;
            }
        }
        if want_stats {
            enc.copy_buffer_to_buffer(&self.stats_buffer, 0, &self.stats_staging, 0, 16);
        }
        self.queue.submit([enc.finish()]);
        if want_stats {
            let ready = self.stats_ready.clone();
            self.stats_staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                if r.is_ok() {
                    ready.store(true, Ordering::Release);
                }
            });
            self.stats_pending = true;
            self.frames_since_stats = 0;
        }
        if denoise {
            self.denoised_valid = Some(denoise_key);
        }
        if !done {
            self.accumulated += spp;
            self.sobol_base = self.sobol_base.wrapping_add(spp);
        }
        self.frame_index = self.frame_index.wrapping_add(1);
        self.history_valid = true;
        self.stats.samples = self.accumulated;
        self.stats.samples_per_frame = if done { 0 } else { spp };
        self.stats.done = done;
        self.stats.mode = match mode {
            Mode::Clear => "reset",
            Mode::Reproject => "temporal",
            Mode::Hold => "hold",
            Mode::Progressive => "progressive",
        };
        self.stats.triangles = scene.triangle_count();
        self.stats.emissive_triangles = self.packed.emissive_count;
        self.stats.width = settings.width;
        self.stats.height = settings.height;
        Ok(self.stats)
    }

    /// Records the display pass into `encoder`, drawing into `view`
    /// (`target_size` pixels, format [`Self::output_format`]).
    pub fn encode_display(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        target_size: (u32, u32),
        settings: &RenderSettings,
        overlay: &Overlay,
    ) {
        let Some(t) = &self.targets else { return };
        let progress = if settings.target_samples > 0 {
            (self.accumulated as f32 / settings.target_samples as f32).max(self.stats.converged_fraction)
        } else {
            self.stats.converged_fraction
        };
        let (joy, knob, jr, jv) = overlay.joystick.map_or((Vec2::ZERO, Vec2::ZERO, 0.0, 0.0), |(c, k, r)| (c, k, r, 1.0));
        let (bu, bd, br, pu, pd, bv) =
            overlay.buttons.map_or((Vec2::ZERO, Vec2::ZERO, 0.0, false, false, 0.0), |(u, d, r, a, b)| (u, d, r, a, b, 1.0));
        let srgb_manual = !self.output_format.is_srgb();
        let denoised = settings.denoiser && settings.denoiser_iterations > 0 && self.denoised_valid.is_some();
        let dp = DisplayParams {
            sizes: [t.width as f32, t.height as f32, target_size.0 as f32, target_size.1 as f32],
            tone: [
                2.0_f32.powf(settings.exposure_ev),
                match settings.tonemapper {
                    Tonemapper::Linear => 0.0,
                    Tonemapper::Reinhard => 1.0,
                    Tonemapper::Aces => 2.0,
                },
                settings.debug_view.index() as f32,
                if denoised { settings.denoiser_strength } else { 0.0 },
            ],
            flags: [
                u32::from(self.hold_valid),
                u32::from(srgb_manual),
                u32::from(denoised),
                settings.target_samples.max(1).min(self.accumulated.max(1)),
            ],
            joystick: [joy.x, joy.y, jr, jv],
            knob: [knob.x, knob.y, progress.clamp(0.0, 1.0), if overlay.progress_bar { 1.0 } else { 0.0 }],
            buttons: [bu.x, bu.y, bd.x, bd.y],
            button_r: [br, f32::from(u8::from(pu)), f32::from(u8::from(pd)), bv],
            denoise_fade: [
                settings.denoiser_fade_start,
                settings.denoiser_fade_end.max(settings.denoiser_fade_start + 1e-6),
                settings.adaptive_min_samples.min(16) as f32,
                settings.denoiser_clamp_sigmas.max(0.0),
            ],
            bloom: [settings.bloom.clamp(0.0, 1.0), bloom_factor(t.width) as f32, 0.0, 0.0],
        };
        self.queue.write_buffer(&self.display_ubo, 0, bytemuck::bytes_of(&dp));
        if settings.bloom > 0.0 {
            for (mode, ubo) in self.bloom_ubos.iter().enumerate() {
                let p = BloomParams { mode: mode as u32, factor: bloom_factor(t.width), hold_valid: u32::from(self.hold_valid), pad: 0 };
                self.queue.write_buffer(ubo, 0, bytemuck::bytes_of(&p));
            }
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("bloom"), timestamp_writes: None });
            pass.set_pipeline(&self.pipelines.bloom);
            for bg in &t.bloom_bg {
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(t.bloom_size.0.div_ceil(8), t.bloom_size.1.div_ceil(8), 1);
            }
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("display"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipelines.display);
        pass.set_bind_group(0, &t.display_bg[self.final_dn], &[]);
        pass.draw(0..3, 0..1);
    }

    fn read_texture(&self, texture: &wgpu::Texture, layer: u32, bytes_per_pixel: u32) -> Result<Vec<u8>, RendererError> {
        let (w, h) = (texture.width(), texture.height());
        let row = (w * bytes_per_pixel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let ok = Arc::new(AtomicBool::new(false));
        let flag = ok.clone();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| flag.store(r.is_ok(), Ordering::Release));
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map_err(|e| RendererError::Readback(e.to_string()))?;
        if !ok.load(Ordering::Acquire) {
            return Err(RendererError::Readback("map failed".into()));
        }
        let data = buffer.slice(..).get_mapped_range().map_err(|e| RendererError::Readback(e.to_string()))?;
        let mut out = Vec::with_capacity((w * h * bytes_per_pixel) as usize);
        for y in 0..h {
            let o = (y * row) as usize;
            out.extend_from_slice(&data[o..o + (w * bytes_per_pixel) as usize]);
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }

    /// Blocking readback of the HDR estimate (mean radiance per pixel, RGB,
    /// row-major) of the fresh history, for tests and offline export.
    ///
    /// # Errors
    /// Fails when nothing was rendered yet or the readback fails.
    pub fn read_hdr(&self) -> Result<(u32, u32, Vec<[f32; 3]>), RendererError> {
        let t = self.targets.as_ref().ok_or_else(|| RendererError::Readback("nothing rendered".into()))?;
        let mut layers = Vec::new();
        for l in [0, 1, 2, 4] {
            let bytes = self.read_texture(&t.history, l, 4)?;
            layers.push(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec());
        }
        let n = (t.width * t.height) as usize;
        let out = (0..n)
            .map(|i| {
                let c = layers[3][i].max(1.0);
                [layers[0][i] / c, layers[1][i] / c, layers[2][i] / c]
            })
            .collect();
        Ok((t.width, t.height, out))
    }

    /// Per-pixel sample counts of the fresh history.
    ///
    /// # Errors
    /// Fails when nothing was rendered yet or the readback fails.
    pub fn read_sample_counts(&self) -> Result<Vec<f32>, RendererError> {
        let t = self.targets.as_ref().ok_or_else(|| RendererError::Readback("nothing rendered".into()))?;
        let bytes = self.read_texture(&t.history, 4, 4)?;
        Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
    }

    /// Renders the display pass at the internal resolution into an offscreen
    /// texture and returns RGBA8 sRGB pixels (screenshots, offline renders).
    ///
    /// # Errors
    /// Fails when nothing was rendered yet or the readback fails.
    pub fn capture(&self, settings: &RenderSettings) -> Result<image::RgbaImage, RendererError> {
        let t = self.targets.as_ref().ok_or_else(|| RendererError::Readback("nothing rendered".into()))?;
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture"),
            size: wgpu::Extent3d { width: t.width, height: t.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.output_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("capture") });
        self.encode_display(&mut enc, &view, (t.width, t.height), settings, &Overlay::default());
        self.queue.submit([enc.finish()]);
        let mut bytes = self.read_texture(&tex, 0, 4)?;
        if matches!(self.output_format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb) {
            for px in bytes.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
        }
        image::RgbaImage::from_raw(t.width, t.height, bytes).ok_or_else(|| RendererError::Readback("bad image size".into()))
    }
}
