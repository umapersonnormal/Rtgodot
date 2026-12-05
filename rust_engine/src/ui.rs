//! In-app menu (egui): pre-computed lighting and image options.
//!
//! A "Menu" button stays in the top left corner (mouse or touch). The menu
//! holds the "Pré-calcular iluminação" option: when clicked, the renderer
//! computes the lighting of every surface of the scene, seen by the camera or
//! not, and the path tracer then reads it after the first bounce (see
//! `shaders/cache.wgsl`).

use std::sync::Arc;

use winit::event::WindowEvent;
use winit::window::Window;

use crate::renderer::{CacheStatus, RenderStats};
use crate::scenes::SceneKind;
use crate::settings::{BakeQuality, RenderSettings};

/// What the menu shows and edits. The app copies its state in before
/// [`Menu::run`] and applies the changes afterwards.
#[derive(Clone, Debug)]
pub struct MenuModel {
    /// Render settings (edited in place).
    pub settings: RenderSettings,
    /// Internal resolution relative to the window.
    pub render_scale: f32,
    /// Scene animations.
    pub animations: bool,
    /// Walking (true) or flying.
    pub walk: bool,
    /// State of the pre-computed lighting.
    pub cache: CacheStatus,
    /// Last frame statistics.
    pub stats: RenderStats,
    /// Frames per second.
    pub fps: f32,
    /// Current scene.
    pub scene: SceneKind,
}

/// Something the app must do after the menu ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuAction {
    /// Start pre-computing the lighting.
    Bake(BakeQuality),
    /// Stop the bake in progress.
    CancelBake,
    /// Restart the accumulation.
    Restart,
    /// Load another scene.
    Scene(SceneKind),
}

/// The menu and its egui integration (input, tessellation, wgpu painting).
pub struct Menu {
    ctx: egui::Context,
    state: egui_winit::State,
    painter: egui_wgpu::Renderer,
    open: bool,
    quality: BakeQuality,
    output: Option<(Vec<egui::ClippedPrimitive>, egui::TexturesDelta, f32)>,
}

impl Menu {
    /// Creates the menu for `window`, drawing into `format` targets.
    #[must_use]
    pub fn new(window: &Arc<Window>, device: &wgpu::Device, format: wgpu::TextureFormat, mobile: bool) -> Self {
        let ctx = egui::Context::default();
        // Larger widgets on phones (finger sized).
        ctx.set_zoom_factor(if mobile { 1.25 } else { 1.0 });
        ctx.set_visuals(egui::Visuals::dark());
        let max_side = device.limits().max_texture_dimension_2d as usize;
        let state = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            Some(max_side),
        );
        let painter = egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default());
        Self { ctx, state, painter, open: false, quality: BakeQuality::default(), output: None }
    }

    /// Feeds a window event; `true` when the menu used it (the camera
    /// controls must then ignore it).
    pub fn on_event(&mut self, window: &Window, event: &WindowEvent) -> bool {
        let r = self.state.on_window_event(window, event);
        let over_ui = self.ctx.is_pointer_over_egui() || self.ctx.egui_is_using_pointer();
        match event {
            WindowEvent::Touch(t) if t.phase == winit::event::TouchPhase::Started => over_ui,
            WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. } => over_ui,
            WindowEvent::KeyboardInput { .. } => self.ctx.egui_wants_keyboard_input(),
            _ => r.consumed && over_ui,
        }
    }

    /// Whether egui wants another frame soon (animations, hover).
    #[must_use]
    pub fn wants_repaint(&self) -> bool {
        self.open || self.ctx.has_requested_repaint()
    }

    /// Opens or closes the menu.
    pub fn toggle(&mut self) {
        self.open = !self.open;
    }

    /// Builds the menu for this frame; returns the requested actions.
    pub fn run(&mut self, window: &Window, model: &mut MenuModel) -> Vec<MenuAction> {
        let raw = self.state.take_egui_input(window);
        let mut actions = Vec::new();
        let open = &mut self.open;
        let quality = &mut self.quality;
        let out = self.ctx.run_ui(raw, |ui| {
            let ctx = ui.ctx().clone();
            egui::Area::new(egui::Id::unique("menu button")).fixed_pos(egui::pos2(8.0, 8.0)).show(&ctx, |ui| {
                let label = if *open { "Fechar menu" } else { "Menu" };
                if ui.add(egui::Button::new(label).wrap_mode(egui::TextWrapMode::Extend).min_size(egui::vec2(72.0, 30.0))).clicked() {
                    *open = !*open;
                }
            });
            if *open {
                egui::Window::new("luz")
                    .default_pos(egui::pos2(8.0, 46.0))
                    .max_height(ctx.content_rect().height() - 56.0)
                    .resizable(false)
                    .collapsible(false)
                    .show(&ctx, |ui| {
                        egui::ScrollArea::vertical().max_height(ctx.content_rect().height() - 100.0).show(ui, |ui| {
                            menu_contents(ui, model, quality, &mut actions);
                        });
                    });
            }
        });
        self.state.handle_platform_output(window, out.platform_output);
        let prims = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        self.output = Some((prims, out.textures_delta, out.pixels_per_point));
        actions
    }

    /// Draws the menu over `view` (after the image).
    pub fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: (u32, u32),
    ) {
        let Some((prims, textures, ppp)) = self.output.take() else { return };
        for (id, deltas) in &textures.set {
            for delta in deltas {
                self.painter.update_texture(device, queue, *id, delta);
            }
        }
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: ppp };
        let extra = self.painter.update_buffers(device, queue, encoder, &prims, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("menu"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.painter.render(&mut pass.forget_lifetime(), &prims, &screen);
        }
        if !extra.is_empty() {
            queue.submit(extra);
        }
        for id in &textures.free {
            self.painter.free_texture(id);
        }
    }
}

fn scene_label(k: SceneKind) -> &'static str {
    match k {
        SceneKind::NightBeach => "Cidade e mar",
        SceneKind::Gallery => "Cenário de teste",
        SceneKind::CornellBox => "Cornell box",
        SceneKind::Materials => "Materiais",
    }
}

fn menu_contents(ui: &mut egui::Ui, m: &mut MenuModel, quality: &mut BakeQuality, actions: &mut Vec<MenuAction>) {
    // Scene switch: the city and sea replica or the test scene, side by side.
    ui.heading("Cenário");
    ui.horizontal(|ui| {
        for (kind, label) in [(SceneKind::NightBeach, "Cidade e mar"), (SceneKind::Gallery, "Cenário de teste")] {
            let button = egui::Button::selectable(m.scene == kind, label).min_size(egui::vec2(150.0, 40.0));
            if ui.add(button).clicked() && m.scene != kind {
                actions.push(MenuAction::Scene(kind));
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label("Outros testes:");
        let others = [SceneKind::CornellBox, SceneKind::Materials];
        let current = if others.contains(&m.scene) { scene_label(m.scene) } else { "—" };
        egui::ComboBox::from_id_salt("scene").selected_text(current).show_ui(ui, |ui| {
            for k in others {
                if ui.selectable_label(k == m.scene, scene_label(k)).clicked() && k != m.scene {
                    actions.push(MenuAction::Scene(k));
                }
            }
        });
    });
    ui.separator();
    let s = &mut m.settings;
    ui.heading("Iluminação pré-calculada");
    ui.label(
        "Calcula antes a luz de todas as superfícies da cena, visíveis ou não. \
         Depois, o path tracing usa esse resultado a partir do 2º rebote: \
         a imagem fica limpa com bem menos amostras.",
    );
    match m.cache {
        CacheStatus::Unsupported => {
            ui.colored_label(egui::Color32::LIGHT_RED, "Esta GPU não suporta (precisa de 9 buffers por shader).");
        }
        CacheStatus::Baking(f) => {
            ui.add(egui::ProgressBar::new(f).show_percentage().text(format!("Pré-calculando… {:.0}%", f * 100.0)));
            if ui.button("Cancelar").clicked() {
                actions.push(MenuAction::CancelBake);
            }
        }
        status => {
            match status {
                CacheStatus::Ready { cell_size, bytes } => {
                    ui.colored_label(
                        egui::Color32::LIGHT_GREEN,
                        format!("Pronta: células de {:.0} cm, {:.0} MB", cell_size * 100.0, bytes as f64 / 1e6),
                    );
                    ui.checkbox(&mut s.use_cache, "Usar iluminação pré-calculada");
                }
                CacheStatus::Stale => {
                    ui.colored_label(egui::Color32::YELLOW, "A cena mudou: pré-calcule de novo.");
                }
                _ => {
                    ui.label("Ainda não calculada.");
                }
            }
            ui.horizontal(|ui| {
                ui.label("Qualidade:");
                egui::ComboBox::from_id_salt("bake quality").selected_text(quality.label()).show_ui(ui, |ui| {
                    for q in BakeQuality::ALL {
                        ui.selectable_value(quality, q, q.label());
                    }
                });
            });
            let label = if matches!(status, CacheStatus::Ready { .. } | CacheStatus::Stale) {
                "Pré-calcular de novo"
            } else {
                "Pré-calcular iluminação"
            };
            if ui.add(egui::Button::new(label).min_size(egui::vec2(220.0, 36.0))).clicked() {
                actions.push(MenuAction::Bake(*quality));
            }
            if m.animations {
                ui.small("As animações serão pausadas.");
            }
        }
    }

    ui.separator();
    ui.heading("Imagem");
    ui.checkbox(&mut s.denoiser, "Redutor de ruído");
    ui.checkbox(&mut s.temporal, "Reaproveitar quadros ao andar");
    ui.add(
        egui::Slider::new(&mut m.render_scale, 0.25..=1.0).text("resolução interna").custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
    );
    ui.add(egui::Slider::new(&mut s.target_fps, 15.0..=60.0).text("FPS alvo").step_by(5.0));
    let mut threshold = s.noise_threshold * 100.0;
    if ui.add(egui::Slider::new(&mut threshold, 0.0..=2.0).text("limiar de ruído (%)").step_by(0.1)).changed() {
        s.noise_threshold = threshold / 100.0;
    }
    ui.add(egui::Slider::new(&mut s.max_bounces, 1..=16).text("rebotes máximos"));
    ui.add(egui::Slider::new(&mut s.exposure_ev, -3.0..=3.0).text("exposição (EV)").step_by(0.25));
    ui.horizontal(|ui| {
        ui.checkbox(&mut m.animations, "Animações (ondas)");
        ui.checkbox(&mut m.walk, "Andar (gravidade)");
    });
    if ui.button("Reiniciar imagem").clicked() {
        actions.push(MenuAction::Restart);
    }

    ui.separator();
    let st = &m.stats;
    ui.small(format!(
        "{}×{} · {} amostras/pixel · {:.0} fps · {:.0}% convergido · {}",
        st.width,
        st.height,
        st.samples,
        m.fps,
        st.converged_fraction * 100.0,
        st.mode
    ));
}
