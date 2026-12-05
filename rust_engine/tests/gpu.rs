//! GPU tests with analytic answers. They need a Vulkan / Metal / DX12 device
//! (a software one such as lavapipe works) and are skipped when none exists.

use glam::{Affine3A, Vec3};
use luz::camera::Camera;
use luz::headless::{self, OfflineOptions};
use luz::light::Light;
use luz::material::Material;
use luz::mesh::Mesh;
use luz::renderer::Renderer;
use luz::scene::Scene;
use luz::settings::RenderSettings;
use luz::sky::{Sky, SkySource};

fn renderer() -> Option<Renderer> {
    match headless::create_renderer() {
        Ok(r) => Some(r),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

fn settings(size: u32, spp: u32) -> RenderSettings {
    RenderSettings {
        width: size,
        height: size,
        target_samples: spp,
        noise_threshold: 0.0,
        denoiser: false,
        temporal: false,
        max_bounces: 64,
        ..RenderSettings::default()
    }
}

/// Mean radiance of the central `n`×`n` pixels.
fn centre_mean(scene: &Scene, s: &RenderSettings, n: u32) -> Option<Vec3> {
    let r = renderer()?;
    let out = headless::render(scene, s, &OfflineOptions { batch: 16, verbose: false, ..OfflineOptions::default() }, Some(r)).unwrap();
    let (w, h, px) = out.renderer.read_hdr().unwrap();
    let mut sum = Vec3::ZERO;
    for y in (h - n) / 2..u32::midpoint(h, n) {
        for x in (w - n) / 2..u32::midpoint(w, n) {
            sum += Vec3::from(px[(y * w + x) as usize]);
        }
    }
    Some(sum / (n * n) as f32)
}

fn assert_close(got: Vec3, want: Vec3, rel: f32) {
    let err = ((got - want).abs() / want.max(Vec3::splat(1e-6))).max_element();
    eprintln!("measured {got}, expected {want}, relative error {err:.5}");
    assert!(err <= rel, "got {got}, expected {want} (relative error {err:.4} > {rel})");
}

#[test]
fn white_furnace_convex() {
    // A convex Lambertian object under a uniform environment reflects exactly
    // albedo × environment radiance.
    let mut scene = Scene::new();
    scene.add_object(Mesh::uv_sphere(1.0, 128, 64), Material::diffuse(Vec3::splat(0.8)), Affine3A::IDENTITY).unwrap();
    scene.set_sky(Sky { source: SkySource::Uniform(Vec3::ONE), intensity: 1.0, visible: true });
    scene.camera = Camera { position: Vec3::new(0.0, 0.0, 4.0), fov_y_deg: 20.0, ..Camera::default() };
    let Some(c) = centre_mean(&scene, &settings(48, 256), 16) else { return };
    assert_close(c, Vec3::splat(0.8), 0.005);
}

#[test]
fn closed_emissive_box() {
    // Inside a closed box whose walls emit Le and reflect with albedo a the
    // radiance is Le / (1 - a) everywhere (all bounces, NEE + MIS + RR).
    let mut scene = Scene::new();
    let m = Material { base_color: Vec3::splat(0.5), emission: Vec3::ONE, two_sided_emission: true, ..Material::diffuse(Vec3::splat(0.5)) };
    scene.add_object(Mesh::cuboid(Vec3::splat(2.0)), m, Affine3A::IDENTITY).unwrap();
    scene.set_sky(Sky { source: SkySource::Black, intensity: 0.0, visible: true });
    scene.camera = Camera { position: Vec3::new(0.3, -0.2, 0.5), yaw: 0.4, pitch: 0.2, fov_y_deg: 60.0, ..Camera::default() };
    let Some(c) = centre_mean(&scene, &settings(48, 512), 24) else { return };
    assert_close(c, Vec3::splat(2.0), 0.005);
}

#[test]
fn lossless_materials_furnace() {
    // Smooth clear glass and a perfect mirror neither absorb nor emit: under a
    // uniform environment they must be invisible (radiance 1 everywhere).
    for (name, m) in [("glass", Material::glass(0.0, 1.5)), ("mirror", Material::metal(Vec3::ONE, 0.0))] {
        let mut scene = Scene::new();
        scene.add_object(Mesh::uv_sphere(1.0, 128, 64), m, Affine3A::IDENTITY).unwrap();
        scene.set_sky(Sky { source: SkySource::Uniform(Vec3::ONE), intensity: 1.0, visible: true });
        scene.camera = Camera { position: Vec3::new(0.0, 0.0, 4.0), fov_y_deg: 20.0, ..Camera::default() };
        eprintln!("{name}");
        let Some(c) = centre_mean(&scene, &settings(32, 256), 12) else { return };
        assert_close(c, Vec3::ONE, 0.005);
    }
}

fn lit_plane(light: Light) -> Scene {
    let mut scene = Scene::new();
    scene.add_object(Mesh::plane(20.0, 20.0, 1, 1.0), Material::diffuse(Vec3::splat(0.5)), Affine3A::IDENTITY).unwrap();
    scene.add_light(light);
    scene.set_sky(Sky { source: SkySource::Black, intensity: 0.0, visible: true });
    scene.camera =
        Camera { position: Vec3::new(0.0, 1.0, 0.0), pitch: -std::f32::consts::FRAC_PI_2 + 1e-4, fov_y_deg: 2.0, ..Camera::default() };
    scene
}

#[test]
fn point_light_irradiance() {
    // Lambertian plane under a point light at height h: L = a/π · I / h².
    let scene = lit_plane(Light::Point { position: Vec3::new(0.0, 2.0, 0.0), intensity: Vec3::splat(4.0), radius: 0.0 });
    let Some(c) = centre_mean(&scene, &settings(16, 16), 8) else { return };
    assert_close(c, Vec3::splat(0.5 / std::f32::consts::PI), 0.002);
}

#[test]
fn sun_irradiance() {
    // Directional light hitting the plane at 60°: L = a/π · E · cos θ.
    let dir = Vec3::new(0.0, -0.5, -(0.75_f32).sqrt());
    let scene = lit_plane(Light::Directional { direction: dir, irradiance: Vec3::splat(2.0), angular_diameter_deg: 0.0 });
    let Some(c) = centre_mean(&scene, &settings(16, 16), 8) else { return };
    assert_close(c, Vec3::splat(0.5 / std::f32::consts::PI * 2.0 * 0.5), 0.002);
}

#[test]
fn sphere_light_matches_point_light_far_away() {
    // A small spherical light far away behaves like a point light
    // (exercises sphere light sampling and its pdf).
    let scene = lit_plane(Light::Point { position: Vec3::new(0.0, 4.0, 0.0), intensity: Vec3::splat(16.0), radius: 0.2 });
    let Some(c) = centre_mean(&scene, &settings(16, 256), 8) else { return };
    assert_close(c, Vec3::splat(0.5 / std::f32::consts::PI), 0.005);
}

#[test]
fn temporal_reuse_leaves_no_reprojected_samples() {
    // While the camera moves the history is reprojected (fast feedback); once
    // it stops, accumulation restarts so the converged image holds exactly the
    // target number of fresh samples in every pixel.
    let Some(mut r) = renderer() else { return };
    let mut scene = luz::scenes::cornell_box().unwrap();
    let s = RenderSettings { target_samples: 24, samples_per_frame: 4, target_fps: 0.0, temporal: true, ..settings(32, 24) };
    for i in 0..6 {
        scene.camera.position.x = 0.02 * i as f32; // moving
        let st = r.render_frame(&scene, &s, 0.0).unwrap();
        if i > 0 {
            assert_eq!(st.mode, "temporal");
        }
    }
    let mut modes = Vec::new();
    for _ in 0..12 {
        let st = r.render_frame(&scene, &s, 0.0).unwrap(); // stopped
        modes.push(st.mode);
        r.wait_stats();
    }
    assert_eq!(modes[0], "hold");
    assert!(r.stats().done);
    let counts = r.read_sample_counts().unwrap();
    assert!(counts.iter().all(|&c| c == 24.0), "sample counts {:?}", &counts[..8]);
}

#[test]
fn compacted_dispatch_samples_every_active_pixel_once() {
    // The path tracer only runs over the list of pixels that still need
    // samples: without a threshold every pixel must get exactly the target
    // count; with an enormous threshold every pixel stops at the minimum.
    let scene = luz::scenes::cornell_box().unwrap();
    for (threshold, expected) in [(0.0, 40.0), (1e9, 32.0)] {
        let Some(r) = renderer() else { return };
        // Odd size: partial tiles and a list that does not fill whole workgroups.
        let s = RenderSettings { width: 37, height: 29, noise_threshold: threshold, adaptive_min_samples: 32, ..settings(37, 40) };
        let out = headless::render(&scene, &s, &OfflineOptions { batch: 8, verbose: false, ..OfflineOptions::default() }, Some(r)).unwrap();
        let counts = out.renderer.read_sample_counts().unwrap();
        assert!(counts.iter().all(|&c| c == expected), "threshold {threshold}: {:?}", &counts[..10]);
        assert!(out.stats.done);
    }
}

/// Scene with sky, sun, point light and an emissive quad; `on` switches them.
fn mixed_lights(on: [bool; 4]) -> Scene {
    let [sky, sun, point, quad] = on;
    let mut scene = Scene::new();
    scene.add_object(Mesh::plane(12.0, 12.0, 1, 1.0), Material::diffuse(Vec3::splat(0.5)), Affine3A::IDENTITY).unwrap();
    scene
        .add_object(
            Mesh::uv_sphere(0.5, 48, 24),
            Material::plastic(Vec3::new(0.7, 0.3, 0.2), 0.3),
            Affine3A::from_translation(Vec3::new(0.4, 0.5, -0.3)),
        )
        .unwrap();
    let emission = if quad { 4.0 } else { 0.0 };
    scene
        .add_object(
            Mesh::quad(Vec3::new(-0.8, 2.0, 0.0), Vec3::X * 0.4, Vec3::Z * 0.4, Vec3::NEG_Y),
            Material { emission: Vec3::new(1.0, 0.9, 0.7) * emission, ..Material::diffuse(Vec3::ZERO) },
            Affine3A::IDENTITY,
        )
        .unwrap();
    let k = |on: bool| if on { 1.0 } else { 0.0 };
    scene.add_light(Light::Point { position: Vec3::new(1.2, 1.5, 0.8), intensity: Vec3::splat(3.0 * k(point)), radius: 0.0 });
    scene.add_light(Light::Directional {
        direction: Vec3::new(-0.3, -1.0, -0.4).normalize(),
        irradiance: Vec3::splat(2.0 * k(sun)),
        angular_diameter_deg: 0.53,
    });
    scene.set_sky(Sky { source: SkySource::Uniform(Vec3::new(0.4, 0.5, 0.7)), intensity: k(sky), visible: false });
    scene.camera = Camera { position: Vec3::new(0.0, 3.0, 3.0), fov_y_deg: 50.0, ..Camera::default() };
    scene.camera.look_at(Vec3::ZERO);
    scene
}

#[test]
fn light_selection_is_unbiased_with_mixed_lights() {
    // Radiance is linear in the emitters: the image with every light on must
    // equal the sum of the images with one light on, whatever probability the
    // light selection gives each one (infinite and local light groups).
    let s = settings(48, 512);
    let Some(all) = centre_mean(&mixed_lights([true; 4]), &s, 32) else { return };
    let mut sum = Vec3::ZERO;
    for i in 0..4 {
        let on = [0, 1, 2, 3].map(|j| i == j);
        sum += centre_mean(&mixed_lights(on), &s, 32).unwrap();
    }
    assert_close(all, sum, 0.01);
}

#[test]
fn precomputed_lighting_matches_closed_box() {
    // Same closed emissive box as above, but with inward facing walls so that
    // the pre-computed lighting cache is filled and read: E / π = 2 everywhere,
    // so the cached path must give exactly Le / (1 - a) = 2 as well.
    let mut scene = Scene::new();
    let m = Material { base_color: Vec3::splat(0.5), emission: Vec3::ONE, two_sided_emission: true, ..Material::diffuse(Vec3::splat(0.5)) };
    let h = 2.0;
    for axis in 0..3 {
        for sign in [-1.0_f32, 1.0] {
            let mut n = Vec3::ZERO;
            n[axis] = -sign; // inward
            let mut u = Vec3::ZERO;
            u[(axis + 1) % 3] = h;
            let mut v = Vec3::ZERO;
            v[(axis + 2) % 3] = h;
            scene.add_object(Mesh::quad(-n * h, u, v, n), m, Affine3A::IDENTITY).unwrap();
        }
    }
    scene.set_sky(Sky { source: SkySource::Black, intensity: 0.0, visible: true });
    scene.camera = Camera { position: Vec3::new(0.3, -0.2, 0.5), yaw: 0.4, pitch: 0.2, fov_y_deg: 60.0, ..Camera::default() };
    let s = settings(48, 512);
    let Some(mut r) = renderer() else { return };
    let Some(t) = headless::bake(&mut r, &scene, &s, luz::settings::BakeQuality::Fast).unwrap() else {
        eprintln!("skipping: no lighting cache on this GPU");
        return;
    };
    eprintln!("baked in {t:?}");
    assert!(matches!(r.cache_status(), luz::renderer::CacheStatus::Ready { .. }));
    let out = headless::render(&scene, &s, &OfflineOptions { batch: 16, verbose: false, ..OfflineOptions::default() }, Some(r)).unwrap();
    let (w, hgt, px) = out.renderer.read_hdr().unwrap();
    let n = 24;
    let mut sum = Vec3::ZERO;
    for y in (hgt - n) / 2..u32::midpoint(hgt, n) {
        for x in (w - n) / 2..u32::midpoint(w, n) {
            sum += Vec3::from(px[(y * w + x) as usize]);
        }
    }
    assert_close(sum / (n * n) as f32, Vec3::splat(2.0), 0.005);
}

#[test]
fn calm_ocean_is_traced_at_sea_level() {
    // A calm analytic ocean (no waves, no foam) with a Lambertian albedo of
    // 0.5 under a uniform white sky: an infinite plane, so L = 0.5 exactly.
    // Checks the ray march, the surface normal and its shading.
    let mut scene = Scene::new();
    let water = scene.add_material(Material::diffuse(Vec3::splat(0.5)));
    scene.set_ocean(Some(luz::ocean::Ocean {
        level: 0.0,
        material: water,
        shore_z: -1.0e5,
        shore_slope_x: 0.0,
        shore_curve: 0.0,
        beach_slope: 0.05,
        swell_height: 0.0,
        swell_length: 30.0,
        chop_height: 0.0,
        wind_direction: 0.0,
        foam: 0.0,
        time: 0.0,
    }));
    scene.set_sky(Sky { source: SkySource::Uniform(Vec3::ONE), intensity: 1.0, visible: true });
    scene.camera = Camera { position: Vec3::new(0.0, 3.0, 0.0), pitch: -0.6, fov_y_deg: 20.0, ..Camera::default() };
    let Some(c) = centre_mean(&scene, &settings(32, 256), 12) else { return };
    assert_close(c, Vec3::splat(0.5), 0.005);
}

#[test]
fn switching_scenes_rebuilds_everything() {
    // The menu swaps scenes on the same renderer: the second scene must not
    // reuse the first one's meshes (here it has fewer of them).
    use luz::scenes::SceneKind;
    let Some(r) = renderer() else { return };
    let s = settings(32, 2);
    let opts = OfflineOptions { batch: 2, verbose: false, ..OfflineOptions::default() };
    let mut r = Some(r);
    for kind in [SceneKind::Gallery, SceneKind::CornellBox, SceneKind::NightBeach, SceneKind::Gallery] {
        let scene = kind.build().unwrap();
        let out = headless::render(&scene, &s, &opts, r.take()).unwrap();
        assert_eq!(out.stats.triangles, scene.triangle_count(), "{}", kind.name());
        let (_, _, px) = out.renderer.read_hdr().unwrap();
        assert!(px.iter().flatten().all(|v| v.is_finite()), "{}", kind.name());
        r = Some(out.renderer);
    }
}
