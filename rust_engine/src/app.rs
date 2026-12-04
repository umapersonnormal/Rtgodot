//! Interactive application: window, surface, input and the frame loop.
//!
//! Desktop controls
//! * click: capture the mouse (Esc releases it), or hold the right button and drag
//! * W A S D / arrows: move · Space / E: up · Q / Ctrl: down (fly) · Shift: run
//! * F: walk ↔ fly · M: animations · R: restart accumulation
//! * N: denoiser · T: temporal reuse · V: debug view · Tab: tonemapper
//! * + / -: exposure · K: 4K internal resolution · F11: fullscreen
//! * P: screenshot (PNG at the internal resolution) · H: HDR screenshot
//! * F1 or the "Menu" button: menu (pre-computed lighting, image options)
//!
//! Touch controls: see [`crate::input::TouchControls`].

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec2;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalPosition};
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

use crate::camera::{FlyController, MoveIntent};
use crate::input::{DesktopInput, MoveKey, TouchControls};
use crate::renderer::{Overlay, Renderer};
use crate::scene::Scene;
use crate::scenes::SceneKind;
use crate::settings::{RenderSettings, Tonemapper};
use crate::sky::Sky;
use crate::ui::{Menu, MenuAction, MenuModel};

/// Configuration of the interactive application.
#[derive(Clone, Debug)]
pub struct AppConfig {
    /// Scene to load.
    pub scene: SceneKind,
    /// Optional equirectangular HDRI replacing the scene's sky.
    pub hdri: Option<PathBuf>,
    /// Render settings (`width`/`height` are ignored unless `fixed_resolution`).
    pub settings: RenderSettings,
    /// Render at a fixed internal resolution (e.g. 3840 × 2160) whatever the window size.
    pub fixed_resolution: Option<(u32, u32)>,
    /// Internal resolution relative to the window when not fixed.
    pub render_scale: f32,
    /// Phone / tablet defaults: touch controls always visible.
    pub mobile: bool,
    /// Play the scene animations (restarts the accumulation every frame).
    pub animations: bool,
    /// Start walking (`true`) or flying (`false`); `None` = scene default.
    pub walk: Option<bool>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            scene: SceneKind::NightBeach,
            hdri: None,
            settings: RenderSettings::default(),
            fixed_resolution: None,
            render_scale: 1.0,
            mobile: false,
            animations: false,
            walk: None,
        }
    }
}

impl AppConfig {
    /// Defaults for phones: half resolution, touch controls shown.
    #[must_use]
    pub fn mobile() -> Self {
        Self { render_scale: 0.5, mobile: true, ..Self::default() }
    }
}

/// Builds the configured scene (with the optional HDRI).
///
/// # Errors
/// Fails when the HDRI cannot be loaded.
pub fn build_scene(kind: SceneKind, hdri: Option<&std::path::Path>) -> Result<Scene, Box<dyn std::error::Error>> {
    let mut scene = kind.build()?;
    if let Some(path) = hdri {
        scene.set_sky(Sky::from_hdri_file(path, 1.0)?);
    }
    Ok(scene)
}

struct Gpu {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

#[allow(clippy::struct_excessive_bools)]
struct App {
    config: AppConfig,
    settings: RenderSettings,
    scene: Scene,
    controller: FlyController,
    desktop: DesktopInput,
    touch: TouchControls,
    instance: wgpu::Instance,
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    renderer: Option<Renderer>,
    adapter: Option<wgpu::Adapter>,
    captured: bool,
    right_drag: Option<PhysicalPosition<f64>>,
    last_frame: Instant,
    frame_ms: f32,
    title_timer: Instant,
    fps_frames: u32,
    four_k: bool,
    animations: bool,
    /// The image is converged and nothing moves: no rendering until the next
    /// input event (no GPU work, so the phone does not heat up and throttle).
    idle: bool,
    /// First frame after idling: its frame time is not a measurement.
    woke: bool,
    shots: u32,
    menu: Option<Menu>,
    fps: f32,
    error: Option<Box<dyn std::error::Error>>,
}

/// Opens a window and runs until it is closed.
///
/// # Errors
/// Fails when the event loop, the GPU or the scene cannot be created.
pub fn run(config: AppConfig) -> Result<(), Box<dyn std::error::Error>> {
    run_with_event_loop(EventLoop::new()?, config)
}

/// Runs the application on an existing event loop (used on Android).
///
/// # Errors
/// Fails when the GPU or the scene cannot be created.
pub fn run_with_event_loop(event_loop: EventLoop<()>, config: AppConfig) -> Result<(), Box<dyn std::error::Error>> {
    event_loop.set_control_flow(ControlFlow::Poll);
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(event_loop.owned_display_handle())));
    let scene = build_scene(config.scene, config.hdri.as_deref())?;
    let mut controller = FlyController::default();
    controller.walk = config.walk.unwrap_or(config.scene.walkable());
    let mut touch = TouchControls::new(Vec2::new(1280.0, 720.0), 1.0);
    touch.always_visible = config.mobile;
    touch.show_vertical_buttons = !controller.walk;
    let mut app = App {
        settings: {
            let mut s = config.settings.clone();
            config.scene.tune(&mut s);
            s
        },
        four_k: config.fixed_resolution.is_some(),
        animations: config.animations || scene.ocean().is_some(),
        idle: false,
        woke: false,
        config,
        scene,
        controller,
        desktop: DesktopInput::new(),
        touch,
        instance,
        window: None,
        gpu: None,
        renderer: None,
        adapter: None,
        captured: false,
        right_drag: None,
        last_frame: Instant::now(),
        frame_ms: 0.0,
        title_timer: Instant::now(),
        fps_frames: 0,
        shots: 0,
        menu: None,
        fps: 0.0,
        error: None,
    };
    event_loop.run_app(&mut app)?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn move_key(code: KeyCode) -> Option<MoveKey> {
    Some(match code {
        KeyCode::KeyW | KeyCode::ArrowUp => MoveKey::Forward,
        KeyCode::KeyS | KeyCode::ArrowDown => MoveKey::Back,
        KeyCode::KeyA | KeyCode::ArrowLeft => MoveKey::Left,
        KeyCode::KeyD | KeyCode::ArrowRight => MoveKey::Right,
        KeyCode::Space | KeyCode::KeyE => MoveKey::Up,
        KeyCode::KeyQ | KeyCode::ControlLeft | KeyCode::ControlRight => MoveKey::Down,
        KeyCode::ShiftLeft | KeyCode::ShiftRight => MoveKey::Run,
        _ => return None,
    })
}

fn combine(a: MoveIntent, b: MoveIntent) -> MoveIntent {
    MoveIntent {
        right: (a.right + b.right).clamp(-1.0, 1.0),
        up: (a.up + b.up).clamp(-1.0, 1.0),
        forward: (a.forward + b.forward).clamp(-1.0, 1.0),
        run: a.run || b.run,
    }
}

impl App {
    fn fail(&mut self, event_loop: &ActiveEventLoop, e: Box<dyn std::error::Error>) {
        log::error!("{e}");
        self.error = Some(e);
        event_loop.exit();
    }

    fn update_resolution(&mut self) {
        if self.four_k {
            let (w, h) = self.config.fixed_resolution.unwrap_or((3840, 2160));
            self.settings.width = w;
            self.settings.height = h;
        } else if let Some(gpu) = &self.gpu {
            let s = self.config.render_scale.clamp(0.1, 4.0);
            self.settings.width = ((gpu.config.width as f32 * s).round() as u32).max(1);
            self.settings.height = ((gpu.config.height as f32 * s).round() as u32).max(1);
        }
        if let Some(r) = &self.renderer {
            let max = r.max_resolution();
            if self.settings.width > max || self.settings.height > max {
                let k = max as f32 / self.settings.width.max(self.settings.height) as f32;
                self.settings.width = ((self.settings.width as f32 * k) as u32).max(1);
                self.settings.height = ((self.settings.height as f32 * k) as u32).max(1);
                log::warn!("resolution limited to {}x{} by the GPU", self.settings.width, self.settings.height);
            }
        }
    }

    fn create_surface(&mut self, window: &Arc<Window>) -> Result<(), Box<dyn std::error::Error>> {
        let surface = self.instance.create_surface(window.clone())?;
        if self.renderer.is_none() {
            let (adapter, device, queue) = pollster::block_on(Renderer::request_device(&self.instance, Some(&surface)))?;
            let info = adapter.get_info();
            log::info!("GPU: {} ({:?})", info.name, info.backend);
            let caps = surface.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(wgpu::TextureFormat::is_srgb)
                .or_else(|| caps.formats.first().copied())
                .ok_or("the surface has no formats")?;
            let renderer = Renderer::new(device, queue, format);
            self.renderer = Some(renderer);
            self.adapter = Some(adapter);
        }
        let renderer = self.renderer.as_ref().ok_or("no renderer")?;
        let size = window.inner_size();
        let caps = surface.get_capabilities(self.adapter.as_ref().ok_or("no adapter")?);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: renderer.output_format(),
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            color_space: wgpu::SurfaceColorSpace::default(),
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: vec![],
        };
        surface.configure(renderer.device(), &config);
        if self.menu.is_none() {
            self.menu = Some(Menu::new(window, renderer.device(), renderer.output_format(), self.config.mobile));
        }
        self.gpu = Some(Gpu { surface, config });
        self.touch.resize(Vec2::new(size.width as f32, size.height as f32), window.scale_factor() as f32);
        self.update_resolution();
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) {
        if let (Some(gpu), Some(r)) = (&mut self.gpu, &self.renderer) {
            gpu.config.width = width.max(1);
            gpu.config.height = height.max(1);
            gpu.surface.configure(r.device(), &gpu.config);
        }
        if let Some(w) = &self.window {
            self.touch.resize(Vec2::new(width as f32, height as f32), w.scale_factor() as f32);
        }
        self.update_resolution();
    }

    fn set_capture(&mut self, on: bool) {
        let Some(w) = &self.window else { return };
        if on {
            let ok = w.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| w.set_cursor_grab(CursorGrabMode::Confined)).is_ok();
            if ok {
                w.set_cursor_visible(false);
                self.captured = true;
            }
        } else {
            let _ = w.set_cursor_grab(CursorGrabMode::None);
            w.set_cursor_visible(true);
            self.captured = false;
        }
    }

    fn screenshot(&mut self, hdr: bool) {
        let Some(r) = &self.renderer else { return };
        self.shots += 1;
        let path = PathBuf::from(format!("luz_{}_{:03}.{}", self.config.scene.name(), self.shots, if hdr { "hdr" } else { "png" }));
        let result = if hdr { crate::headless::save_hdr(r, &path) } else { crate::headless::save_png(r, &self.settings, &path) };
        match result {
            Ok(()) => log::info!("saved {}", path.display()),
            Err(e) => log::error!("screenshot failed: {e}"),
        }
    }

    fn key(&mut self, event_loop: &ActiveEventLoop, code: KeyCode, down: bool) {
        if let Some(k) = move_key(code) {
            self.desktop.set_key(k, down);
            return;
        }
        if !down {
            return;
        }
        let s = &mut self.settings;
        match code {
            KeyCode::Escape => {
                if self.captured {
                    self.set_capture(false);
                } else {
                    event_loop.exit();
                }
            }
            KeyCode::KeyF => {
                self.controller.walk = !self.controller.walk;
                self.touch.show_vertical_buttons = !self.controller.walk;
            }
            KeyCode::KeyM => self.animations = !self.animations,
            KeyCode::KeyR => {
                if let Some(r) = &mut self.renderer {
                    r.reset();
                }
            }
            KeyCode::KeyN => s.denoiser = !s.denoiser,
            KeyCode::KeyT => s.temporal = !s.temporal,
            KeyCode::KeyV => s.debug_view = s.debug_view.next(),
            KeyCode::Tab => {
                s.tonemapper = match s.tonemapper {
                    Tonemapper::Linear => Tonemapper::Reinhard,
                    Tonemapper::Reinhard => Tonemapper::Aces,
                    Tonemapper::Aces => Tonemapper::Linear,
                }
            }
            KeyCode::Equal | KeyCode::NumpadAdd => s.exposure_ev += 0.25,
            KeyCode::Minus | KeyCode::NumpadSubtract => s.exposure_ev -= 0.25,
            KeyCode::KeyK => {
                self.four_k = !self.four_k;
                self.update_resolution();
            }
            KeyCode::F1 => {
                if let Some(m) = &mut self.menu {
                    m.toggle();
                }
            }
            KeyCode::KeyP => self.screenshot(false),
            KeyCode::KeyH => self.screenshot(true),
            KeyCode::F11 => {
                if let Some(w) = &self.window {
                    w.set_fullscreen(if w.fullscreen().is_some() { None } else { Some(Fullscreen::Borderless(None)) });
                }
            }
            _ => {}
        }
    }

    /// Leaves the idle state (any input event).
    fn wake(&mut self) {
        if self.idle {
            self.idle = false;
            self.woke = true;
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
    }

    /// Replaces the scene (menu); keeps the user's image options.
    fn load_scene(&mut self, kind: SceneKind) {
        match build_scene(kind, None) {
            Ok(scene) => {
                let (w, h) = (self.settings.width, self.settings.height);
                let mut s = self.config.settings.clone();
                kind.tune(&mut s);
                s.width = w;
                s.height = h;
                s.denoiser = self.settings.denoiser;
                s.temporal = self.settings.temporal;
                s.target_fps = self.settings.target_fps;
                self.settings = s;
                self.animations = scene.ocean().is_some();
                self.controller.walk = kind.walkable();
                self.touch.show_vertical_buttons = !self.controller.walk;
                self.scene = scene;
                self.config.scene = kind;
                if let Some(r) = &mut self.renderer {
                    r.cancel_bake();
                    r.reset();
                }
            }
            Err(e) => log::error!("cannot build the scene: {e}"),
        }
    }

    fn frame(&mut self) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.frame_ms = if self.woke { 0.0 } else { dt * 1000.0 };
        self.woke = false;
        self.fps_frames += 1;

        let look = self.desktop.take_look() + self.touch.take_look();
        self.controller.look(&mut self.scene.camera, look);
        let intent = combine(self.desktop.intent(), self.touch.intent());
        let world = self.renderer.as_ref().map(|r| r.packed_scene() as &dyn crate::camera::Collider);
        self.controller.update(&mut self.scene.camera, intent, dt, world);
        if self.animations {
            self.scene.update_animations(dt);
        }

        let (Some(renderer), Some(gpu)) = (&mut self.renderer, &mut self.gpu) else { return };
        let stats = match renderer.render_frame(&self.scene, &self.settings, self.frame_ms) {
            Ok(s) => s,
            Err(e) => {
                log::error!("{e}");
                return;
            }
        };
        let frame = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gpu.surface.configure(renderer.device(), &gpu.config);
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut overlay: Overlay = self.touch.overlay();
        overlay.progress_bar = !stats.done;
        self.idle = stats.done
            && !self.animations
            && !self.touch.active()
            && !self.desktop.intent().is_moving()
            && !self.menu.as_ref().is_some_and(Menu::wants_repaint);
        let mut enc = renderer.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("present") });
        let size = (gpu.config.width, gpu.config.height);
        renderer.encode_display(&mut enc, &view, size, &self.settings, &overlay);
        let mut new_scale = None;
        let mut new_scene = None;
        if let (Some(menu), Some(window)) = (&mut self.menu, &self.window) {
            let mut model = MenuModel {
                settings: self.settings.clone(),
                render_scale: self.config.render_scale,
                animations: self.animations,
                walk: self.controller.walk,
                cache: renderer.cache_status(),
                stats,
                fps: self.fps,
                scene: self.config.scene,
            };
            let actions = menu.run(window, &mut model);
            menu.paint(renderer.device(), renderer.queue(), &mut enc, &view, size);
            self.settings = model.settings;
            self.animations = model.animations;
            self.controller.walk = model.walk;
            self.touch.show_vertical_buttons = !model.walk;
            if (model.render_scale - self.config.render_scale).abs() > 1e-4 {
                new_scale = Some(model.render_scale);
            }
            for a in actions {
                match a {
                    MenuAction::Bake(q) => {
                        // The cache describes a still scene.
                        self.animations = false;
                        renderer.start_bake(&self.scene, q);
                    }
                    MenuAction::CancelBake => renderer.cancel_bake(),
                    MenuAction::Restart => renderer.reset(),
                    MenuAction::Scene(k) => new_scene = Some(k),
                }
            }
        }
        renderer.queue().submit([enc.finish()]);
        renderer.queue().present(frame);
        if let Some(scale) = new_scale {
            self.config.render_scale = scale;
            self.update_resolution();
        }
        if let Some(kind) = new_scene {
            self.load_scene(kind);
        }

        let elapsed = self.title_timer.elapsed().as_secs_f32();
        if elapsed >= 0.5 {
            let fps = self.fps_frames as f32 / elapsed;
            self.fps = fps;
            self.fps_frames = 0;
            self.title_timer = Instant::now();
            let title = format!(
                "luz · {} · {}x{} · {} spp ({}/frame) · {:.0} fps · {} · {:.0}% converged · {} · {} tris",
                self.config.scene.name(),
                stats.width,
                stats.height,
                stats.samples,
                stats.samples_per_frame,
                fps,
                stats.mode,
                stats.converged_fraction * 100.0,
                if self.controller.walk { "walk" } else { "fly" },
                stats.triangles
            );
            if let Some(w) = &self.window {
                w.set_title(&title);
            }
            if self.config.mobile {
                log::info!("{title}");
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let window = if let Some(w) = &self.window {
            w.clone()
        } else {
            let attrs = Window::default_attributes().with_title("luz").with_inner_size(LogicalSize::new(1280.0, 720.0));
            match event_loop.create_window(attrs) {
                Ok(w) => {
                    let w = Arc::new(w);
                    self.window = Some(w.clone());
                    w
                }
                Err(e) => return self.fail(event_loop, Box::new(e)),
            }
        };
        if self.gpu.is_none() {
            if let Err(e) = self.create_surface(&window) {
                self.fail(event_loop, e);
            }
        }
        self.last_frame = Instant::now();
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android destroys the native window: drop the surface (the renderer
        // and the accumulated image survive).
        self.gpu = None;
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if !matches!(event, WindowEvent::RedrawRequested) {
            self.wake();
        }
        if let (Some(menu), Some(window)) = (&mut self.menu, &self.window) {
            if menu.on_event(window, &event) {
                return; // the menu used it
            }
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => self.resize(size.width, size.height),
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(w) = self.window.clone() {
                    let s = w.inner_size();
                    self.resize(s.width, s.height);
                }
            }
            WindowEvent::Focused(false) => {
                self.desktop.release_all();
                self.set_capture(false);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if !(event.repeat && move_key(code).is_none()) {
                        self.key(event_loop, code, event.state == ElementState::Pressed);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match (button, state) {
                (MouseButton::Left, ElementState::Pressed) if !self.captured && !self.touch.in_use() => self.set_capture(true),
                (MouseButton::Right, ElementState::Pressed) => self.right_drag = Some(PhysicalPosition::new(f64::NAN, f64::NAN)),
                (MouseButton::Right, ElementState::Released) => self.right_drag = None,
                _ => {}
            },
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(last) = self.right_drag {
                    if !self.captured && last.x.is_finite() {
                        self.desktop.mouse_motion(Vec2::new((position.x - last.x) as f32, (position.y - last.y) as f32));
                    }
                    self.right_drag = Some(position);
                }
            }
            WindowEvent::Touch(t) => {
                let pos = Vec2::new(t.location.x as f32, t.location.y as f32);
                match t.phase {
                    TouchPhase::Started => self.touch.touch_start(t.id, pos),
                    TouchPhase::Moved => self.touch.touch_move(t.id, pos),
                    TouchPhase::Ended | TouchPhase::Cancelled => self.touch.touch_end(t.id),
                }
            }
            WindowEvent::RedrawRequested => self.frame(),
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.captured {
                self.wake();
                self.desktop.mouse_motion(Vec2::new(delta.0 as f32, delta.1 as f32));
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.idle {
            event_loop.set_control_flow(ControlFlow::Wait);
        } else {
            event_loop.set_control_flow(ControlFlow::Poll);
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        }
    }
}
