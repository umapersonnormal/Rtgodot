//! `luz` command line: interactive window or offline render.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use luz::app::{self, AppConfig};
use luz::headless::{self, OfflineOptions};
use luz::scenes::SceneKind;
use luz::settings::RenderSettings;

const HELP: &str = "\
luz - real-time path tracer (Rust + wgpu)

USAGE:
    luz [OPTIONS]                      open a window and explore the scene
    luz --render out.png [OPTIONS]     render offline (no window) and save a PNG

OPTIONS:
    --scene NAME        beach (default), gallery, cornell, materials
    --hdri FILE         equirectangular .hdr / .png environment
    --4k                internal resolution 3840x2160 (UHD)
    --8k                internal resolution 7680x4320
    --size WxH          internal resolution (offline default 1920x1080)
    --scale S           window mode: internal resolution = window size x S
    --spp N             target samples per pixel (default 4096; 0 = unlimited)
    --threshold X       adaptive sampling noise threshold (relative error,
                        default 0.005, 0 = off)
    --min-spp N         minimum samples before a pixel may stop (default 32)
    --bounces N         maximum path depth (default 8)
    --fps N             window mode: target frame rate driving samples/frame
    --time SECONDS      offline: time limit
    --batch N           offline: samples per pixel per GPU submission (default 4)
    --hdr FILE          offline: also save the linear radiance (.hdr)
    --no-denoise        disable the A-Trous denoiser
    --no-temporal       disable temporal reprojection
    --bake Q            offline: pre-compute the lighting first (fast, high, max)
    --exposure EV       exposure compensation
    --seed N            random seed
    --fly               start in fly mode instead of walking
    --animate           play scene animations
    --mobile            touch controls always visible
    -h, --help          this text
";

fn parse<T: std::str::FromStr>(name: &str, v: Option<String>) -> Result<T, String> {
    let v = v.ok_or_else(|| format!("{name} needs a value"))?;
    v.parse().map_err(|_| format!("invalid value for {name}: {v}"))
}

#[allow(clippy::too_many_lines)]
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut settings = RenderSettings::default();
    let mut scene = SceneKind::NightBeach;
    let mut hdri = None;
    let mut fixed: Option<(u32, u32)> = None;
    let mut scale = 1.0_f32;
    let mut render_out: Option<PathBuf> = None;
    let mut hdr_out: Option<PathBuf> = None;
    let mut time_limit = None;
    let mut batch = 4;
    let mut fly = false;
    let mut animate = false;
    let mut mobile = false;
    let mut bake = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(());
            }
            "--scene" => {
                let n: String = parse(&a, args.next())?;
                scene = SceneKind::from_name(&n).ok_or_else(|| format!("unknown scene {n}"))?;
            }
            "--hdri" => hdri = Some(PathBuf::from(parse::<String>(&a, args.next())?)),
            "--4k" => fixed = Some((3840, 2160)),
            "--8k" => fixed = Some((7680, 4320)),
            "--size" => {
                let v: String = parse(&a, args.next())?;
                let (w, h) = v.split_once('x').ok_or("--size expects WxH")?;
                fixed = Some((w.parse()?, h.parse()?));
            }
            "--scale" => scale = parse(&a, args.next())?,
            "--spp" => settings.target_samples = parse(&a, args.next())?,
            "--threshold" => settings.noise_threshold = parse(&a, args.next())?,
            "--min-spp" => settings.adaptive_min_samples = parse(&a, args.next())?,
            "--bounces" => settings.max_bounces = parse(&a, args.next())?,
            "--fps" => settings.target_fps = parse(&a, args.next())?,
            "--time" => time_limit = Some(Duration::from_secs_f32(parse(&a, args.next())?)),
            "--batch" => batch = parse(&a, args.next())?,
            "--render" => render_out = Some(PathBuf::from(parse::<String>(&a, args.next())?)),
            "--hdr" => hdr_out = Some(PathBuf::from(parse::<String>(&a, args.next())?)),
            "--no-denoise" => settings.denoiser = false,
            "--no-temporal" => settings.temporal = false,
            "--bake" => {
                let q: String = parse(&a, args.next())?;
                bake = Some(luz::settings::BakeQuality::from_name(&q).ok_or_else(|| format!("unknown bake quality {q}"))?);
            }
            "--exposure" => settings.exposure_ev = parse(&a, args.next())?,
            "--seed" => settings.seed = parse(&a, args.next())?,
            "--fly" => fly = true,
            "--animate" => animate = true,
            "--mobile" => mobile = true,
            other => return Err(format!("unknown option {other} (see --help)").into()),
        }
    }

    if let Some(out) = render_out {
        let (w, h) = fixed.unwrap_or((1920, 1080));
        settings.width = w;
        settings.height = h;
        let scene_data = app::build_scene(scene, hdri.as_deref())?;
        scene.tune(&mut settings);
        eprintln!(
            "rendering '{}' at {w}x{h}: {} triangles, up to {} spp, noise threshold {} ({:.0} MiB of render targets)",
            scene.name(),
            scene_data.triangle_count(),
            settings.target_samples,
            settings.noise_threshold,
            settings.target_memory_bytes() as f64 / (1024.0 * 1024.0)
        );
        let options = OfflineOptions { time_limit, batch, verbose: true };
        let mut renderer = None;
        if let Some(q) = bake {
            let mut r = headless::create_renderer()?;
            match headless::bake(&mut r, &scene_data, &settings, q)? {
                Some(t) => eprintln!("lighting pre-computed in {:.1}s", t.as_secs_f32()),
                None => eprintln!("this GPU cannot use the lighting cache (fewer than 9 storage buffers per stage)"),
            }
            renderer = Some(r);
        }
        let result = headless::render(&scene_data, &settings, &options, renderer)?;
        headless::save_png(&result.renderer, &settings, &out)?;
        if let Some(hdr) = hdr_out {
            headless::save_hdr(&result.renderer, &hdr)?;
        }
        eprintln!(
            "done: {} spp max, {:.1}% pixels converged, mean relative error {:.4}, {:.1}s -> {}",
            result.stats.samples,
            result.stats.converged_fraction * 100.0,
            result.stats.mean_relative_error,
            result.elapsed.as_secs_f32(),
            out.display()
        );
        return Ok(());
    }

    let config = AppConfig {
        scene,
        hdri,
        settings,
        fixed_resolution: fixed,
        render_scale: scale,
        mobile,
        animations: animate,
        walk: fly.then_some(false),
    };
    app::run(config)
}

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn")).init();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
