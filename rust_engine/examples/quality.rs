//! Measures what the optimizations cost in image quality.
//!
//! Renders a scene three ways and compares each against a high sample count
//! reference (same scene, no adaptive stop, no denoiser):
//! * `uniform`: every pixel gets the same number of samples,
//! * `adaptive`: noise threshold on (pixels stop once their relative
//!   standard error is below the threshold),
//! * `adaptive + denoiser`: the default interactive configuration.
//!
//! It also compares the denoiser (plain vs. the default noise-faded, clamped
//! one) at several sample counts.
//!
//! With a 6th argument `cache` it measures the pre-computed lighting instead
//! (bake once per quality, then the same sample counts with and without it).
//!
//! `cargo run --release --example quality -- [scene] [size] [ref_spp] [spp] [threshold] [cache]`

use std::time::Instant;

use luz::headless::{self, OfflineOptions};
use luz::renderer::Renderer;
use luz::scenes::SceneKind;
use luz::settings::{BakeQuality, RenderSettings};

struct Result {
    hdr: Vec<[f32; 3]>,
    ldr: Vec<u8>,
    mean_spp: f32,
    seconds: f32,
}

fn render(scene: &luz::scene::Scene, s: &RenderSettings) -> Result {
    render_with(scene, s, None).0
}

fn render_with(scene: &luz::scene::Scene, s: &RenderSettings, renderer: Option<Renderer>) -> (Result, Renderer) {
    let t = Instant::now();
    let out =
        headless::render(scene, s, &OfflineOptions { batch: 16, verbose: false, ..OfflineOptions::default() }, renderer).expect("render");
    let seconds = t.elapsed().as_secs_f32();
    let (_, _, hdr) = out.renderer.read_hdr().expect("hdr");
    let counts = out.renderer.read_sample_counts().expect("counts");
    let ldr = out.renderer.capture(s).expect("capture").into_raw();
    (Result { hdr, ldr, mean_spp: counts.iter().sum::<f32>() / counts.len() as f32, seconds }, out.renderer)
}

fn lum(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// (relative RMSE of the HDR luminance, 99th percentile of the per-pixel
/// relative error, PSNR of the 8-bit sRGB image in dB).
fn compare(a: &Result, reference: &Result) -> (f32, f32, f32) {
    let mut se = 0.0_f64;
    let mut ref2 = 0.0_f64;
    let mut rel: Vec<f32> = Vec::with_capacity(a.hdr.len());
    for (x, r) in a.hdr.iter().zip(&reference.hdr) {
        let (lx, lr) = (lum(*x), lum(*r));
        se += f64::from((lx - lr) * (lx - lr));
        ref2 += f64::from(lr * lr);
        rel.push((lx - lr).abs() / lr.max(0.01));
    }
    rel.sort_by(f32::total_cmp);
    let p99 = rel[(rel.len() as f32 * 0.99) as usize];
    let mut se8 = 0.0_f64;
    let mut n = 0.0_f64;
    for (i, (x, r)) in a.ldr.iter().zip(&reference.ldr).enumerate() {
        if i % 4 != 3 {
            se8 += (f64::from(*x) - f64::from(*r)).powi(2);
            n += 1.0;
        }
    }
    let mse8 = se8 / n;
    let psnr = if mse8 > 0.0 { 10.0 * (255.0_f64 * 255.0 / mse8).log10() } else { f64::INFINITY };
    ((se / ref2).sqrt() as f32, p99, psnr as f32)
}

fn row(name: &str, r: &Result, reference: &Result) {
    let (rmse, p99, psnr) = compare(r, reference);
    println!("{name:<34} {:>9.1} {:>8.1} {:>10.5} {:>10.5} {:>9.2}", r.mean_spp, r.seconds, rmse, p99, psnr);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kind = args.first().and_then(|n| SceneKind::from_name(n)).unwrap_or(SceneKind::CornellBox);
    let size: u32 = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(160);
    let ref_spp: u32 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(8192);
    let spp: u32 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1024);
    let threshold: f32 = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(0.005);
    let scene = kind.build().expect("scene");
    let base = RenderSettings { width: size, height: size, temporal: false, ..RenderSettings::default() };

    println!("scene {} at {size}x{size}", kind.name());
    let reference =
        render(&scene, &RenderSettings { target_samples: ref_spp, noise_threshold: 0.0, denoiser: false, seed: 1, ..base.clone() });
    println!("reference: {ref_spp} spp, {:.1}s", reference.seconds);
    println!("{:<34} {:>9} {:>8} {:>10} {:>10} {:>9}", "mode", "mean spp", "time s", "rel. RMSE", "p99 error", "PSNR dB");

    if args.get(5).is_some_and(|a| a == "cache") {
        cache_rows(&scene, &base, &reference);
        return;
    }

    // Denoiser: raw vs always-on vs noise-faded, at several sample counts.
    for n in [16, 64, 256, 1024] {
        let raw = RenderSettings { target_samples: n, noise_threshold: 0.0, denoiser: false, ..base.clone() };
        row(&format!("{n} spp raw"), &render(&scene, &raw), &reference);
        // The plain filter (as in the Godot version): always on, no clamp.
        let plain =
            RenderSettings { denoiser: true, denoiser_fade_start: 0.0, denoiser_fade_end: 1e-6, denoiser_clamp_sigmas: 0.0, ..raw.clone() };
        row(&format!("{n} spp plain denoiser"), &render(&scene, &plain), &reference);
        let default = RenderSettings { denoiser: true, ..raw.clone() };
        row(&format!("{n} spp denoiser (default)"), &render(&scene, &default), &reference);
    }

    // Adaptive sampling against uniform sampling.
    let uniform = render(&scene, &RenderSettings { target_samples: spp, noise_threshold: 0.0, denoiser: false, ..base.clone() });
    row(&format!("uniform {spp} spp"), &uniform, &reference);
    let adaptive = render(&scene, &RenderSettings { target_samples: spp, noise_threshold: threshold, denoiser: false, ..base.clone() });
    row(&format!("adaptive (threshold {threshold})"), &adaptive, &reference);
    let same = render(
        &scene,
        &RenderSettings {
            target_samples: adaptive.mean_spp.round().max(1.0) as u32,
            noise_threshold: 0.0,
            denoiser: false,
            ..base.clone()
        },
    );
    row("uniform, same total samples", &same, &reference);
    let dn = render(&scene, &RenderSettings { target_samples: spp, noise_threshold: threshold, ..base.clone() });
    row("adaptive + denoiser (default)", &dn, &reference);
}

/// Pre-computed lighting: same sample counts with and without the cache.
fn cache_rows(scene: &luz::scene::Scene, base: &RenderSettings, reference: &Result) {
    for n in [16, 64, 256, 1024] {
        let raw = RenderSettings { target_samples: n, noise_threshold: 0.0, denoiser: false, ..base.clone() };
        row(&format!("{n} spp raw"), &render(scene, &raw), reference);
        row(&format!("{n} spp denoiser"), &render(scene, &RenderSettings { denoiser: true, ..raw.clone() }), reference);
    }
    for q in BakeQuality::ALL {
        let mut renderer = headless::create_renderer().expect("renderer");
        let t = headless::bake(&mut renderer, scene, base, q).expect("bake").expect("cache supported");
        println!("bake {}: {:.1}s", q.label(), t.as_secs_f32());
        let mut r = Some(renderer);
        for n in [16, 64, 256, 1024] {
            let raw = RenderSettings { target_samples: n, noise_threshold: 0.0, denoiser: false, ..base.clone() };
            let (res, back) = render_with(scene, &raw, r.take());
            row(&format!("{n} spp cache {}", q.label()), &res, reference);
            let (res, back) = render_with(scene, &RenderSettings { denoiser: true, ..raw.clone() }, Some(back));
            row(&format!("{n} spp cache {} + denoiser", q.label()), &res, reference);
            r = Some(back);
        }
    }
}
