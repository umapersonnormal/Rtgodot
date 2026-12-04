//! Renders the night beach (`src/beach.rs`) from any viewpoint and time.
//! `cargo run --release --example beach_shot -- out.png x y z yaw pitch time spp`
use glam::Vec3;
use luz::headless::{self, OfflineOptions};
use luz::settings::RenderSettings;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let f = |i: usize, d: f32| a.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let mut scene = luz::beach::night_beach().expect("scene");
    scene.camera.position = Vec3::new(f(1, 60.0), f(2, 5.0), f(3, 8.0));
    scene.camera.yaw = f(4, 0.0);
    scene.camera.pitch = f(5, -0.07);
    scene.update_animations(f(6, 0.0));
    let mut s =
        RenderSettings { width: 800, height: 450, target_samples: f(7, 32.0) as u32, noise_threshold: 0.0, ..RenderSettings::default() };
    luz::scenes::SceneKind::NightBeach.tune(&mut s);
    let out =
        headless::render(&scene, &s, &OfflineOptions { batch: 8, verbose: false, ..OfflineOptions::default() }, None).expect("render");
    headless::save_png(&out.renderer, &s, std::path::Path::new(&a[0])).expect("png");
}
