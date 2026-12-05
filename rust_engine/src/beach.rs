//! "Orla à noite": a replica of a night photo of a beach front taken from a
//! pier (2000 × 1125 pixels, phone camera, ~70° horizontal field of view).
//!
//! The photo was measured pixel by pixel and every element is placed from
//! those measurements: the camera of the scene is the camera of the photo,
//! and each building, the bright street lights, the two floodlights, the lit
//! trees and the palms are put where the ray through their pixel meets the
//! coast (at a chosen distance behind the waterline), with the height that
//! makes their top land on the measured pixel. What the photo shows:
//! * an oblique view along a curved bay: the coast is close on the right and
//!   recedes far to the left, where only a long line of small lights remains;
//! * towers 20 to 35 floors tall, mostly light coloured, a few with
//!   continuous balconies lit in warm bands, one with a lit vertical stair
//!   strip, white towers with lit crowns, a low white building with a pink
//!   vertical sign, and a big wide tower on the right full of warm windows;
//! * warm yellow street lights on tall poles along the promenade (a brighter
//!   group in the centre), two huge white floodlights on the right, bright
//!   green trees lit from below in the centre, palm silhouettes on the right;
//! * dark brownish clouds lit by the city; a dark choppy sea with long broken
//!   reflections under each light and small waves breaking on the sand.
//!
//! Units: metres. Sea level 0, the camera 4 m above it.

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::camera::Camera;
use crate::light::Light;
use crate::material::{Facade, Material};
use crate::mesh::{Mesh, MeshError};
use crate::ocean::Ocean;
use crate::scene::{MeshId, Scene};
use crate::sky::{Sky, SkySource};

/// Beach crest above sea level (m).
const BERM: f32 = 2.2;
/// Dry beach width (m).
const BEACH: f32 = 36.0;

/// Small deterministic random generator (PCG-like LCG).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as u32) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

/// A grid mesh `(nx + 1) × (nz + 1)` vertices placed by `pos(i, j)`, with
/// normals from the neighbours (oriented toward +y).
fn grid(nx: u32, nz: u32, pos: impl Fn(u32, u32) -> Vec3) -> Mesh {
    let mut m = Mesh::default();
    let w = nx + 1;
    for j in 0..=nz {
        for i in 0..=nx {
            m.positions.push(pos(i, j));
            m.uvs.push(Vec2::new(i as f32, j as f32));
        }
    }
    for j in 0..=nz {
        for i in 0..=nx {
            let p = |a: u32, b: u32| m.positions[(b * w + a) as usize];
            let dx = p((i + 1).min(nx), j) - p(i.saturating_sub(1), j);
            let dz = p(i, (j + 1).min(nz)) - p(i, j.saturating_sub(1));
            let mut n = dz.cross(dx).normalize_or(Vec3::Y);
            if n.y < 0.0 {
                n = -n;
            }
            m.normals.push(n);
        }
    }
    for j in 0..nz {
        for i in 0..nx {
            let a = j * w + i;
            let (b, c, d) = (a + 1, a + w, a + w + 1);
            m.indices.push([a, c, b]);
            m.indices.push([b, c, d]);
        }
    }
    m
}

/// A ribbon following the shoreline: x in `[x0, x1]`, seaward distance in
/// `[d0, d1]`, height `y(d)`.
fn ribbon(ocean: &Ocean, x0: f32, x1: f32, nx: u32, ds: &[f32], y: impl Fn(f32) -> f32) -> Mesh {
    grid(nx, ds.len() as u32 - 1, |i, j| {
        let x = x0 + (x1 - x0) * i as f32 / nx as f32;
        let d = ds[j as usize];
        Vec3::new(x, y(d), ocean.shore_z(x) + d)
    })
}

/// A palm tree: slightly curved trunk and drooping fronds (base at the origin).
fn palm(height: f32, lean: f32, fronds: u32, seed: u64) -> (Mesh, Mesh) {
    let mut rng = Rng(seed);
    // Trunk: stacked rings along a gentle curve.
    let rings = 8;
    let sides = 7;
    let mut trunk = Mesh::default();
    let centre = |t: f32| Vec3::new(lean * t * t * height * 0.25, t * height, 0.0);
    for r in 0..=rings {
        let t = r as f32 / rings as f32;
        let radius = 0.2 * (1.0 - 0.35 * t);
        for s in 0..=sides {
            let a = s as f32 / sides as f32 * std::f32::consts::TAU;
            let n = Vec3::new(a.cos(), 0.0, a.sin());
            trunk.positions.push(centre(t) + n * radius);
            trunk.normals.push(n);
            trunk.uvs.push(Vec2::new(s as f32 / sides as f32, t));
        }
    }
    for r in 0..rings {
        for s in 0..sides {
            let a = r * (sides + 1) + s;
            let b = a + sides + 1;
            trunk.indices.push([a, b, a + 1]);
            trunk.indices.push([a + 1, b, b + 1]);
        }
    }
    // Fronds: arched strips around the top.
    let top = centre(1.0);
    let mut leaves = Mesh::default();
    let segs = 5;
    for f in 0..fronds {
        let yaw = f as f32 / fronds as f32 * std::f32::consts::TAU + rng.range(-0.25, 0.25);
        let len = rng.range(3.2, 4.4);
        let rise = rng.range(0.6, 1.3);
        let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let side = Vec3::new(-yaw.sin(), 0.0, yaw.cos());
        let base = leaves.positions.len() as u32;
        for k in 0..=segs {
            let t = k as f32 / segs as f32;
            // Up first, then drooping (a parabola).
            let p = top + dir * (len * t) + Vec3::Y * (rise * 4.0 * t * (1.0 - t) - 1.8 * t * t);
            let width = 0.55 * (1.0 - t) + 0.05;
            let tangent = (dir * len + Vec3::Y * (rise * 4.0 * (1.0 - 2.0 * t) - 3.6 * t)).normalize();
            let n = side.cross(tangent).normalize();
            let n = if n.y < 0.0 { -n } else { n };
            for sgn in [-1.0, 1.0] {
                leaves.positions.push(p + side * (width * sgn) - n * (0.12 * width));
                leaves.normals.push(n);
                leaves.uvs.push(Vec2::new(0.5 + 0.5 * sgn, t));
            }
        }
        for k in 0..segs {
            let a = base + 2 * k;
            leaves.indices.push([a, a + 2, a + 1]);
            leaves.indices.push([a + 1, a + 2, a + 3]);
        }
    }
    (trunk, leaves)
}

fn rot_y(angle: f32, p: Vec3, scale: Vec3) -> Affine3A {
    Affine3A::from_scale_rotation_translation(scale, Quat::from_rotation_y(angle), p)
}

/// Orientation of the shoreline at `x` (rotation about +y that maps +x along it).
fn shore_angle(ocean: &Ocean, x: f32) -> f32 {
    let slope = ocean.shore_slope_x + 2.0 * ocean.shore_curve * x;
    -slope.atan()
}

/// Point at shore coordinate `(x, d)` and height `y`.
fn shore_point(ocean: &Ocean, x: f32, d: f32, y: f32) -> Vec3 {
    Vec3::new(x, y, ocean.shore_z(x) + d)
}

/// Width and height of the photo in pixels.
const PHOTO: Vec2 = Vec2::new(2000.0, 1125.0);

/// The camera of the photo.
fn photo_camera() -> Camera {
    Camera { position: Vec3::new(0.0, 4.0, 0.0), yaw: 1.138, pitch: -0.082, fov_y_deg: 43.0, ..Camera::default() }
}

/// Ray direction through photo pixel `(px, py)`.
fn photo_ray(cam: &Camera, px: f32, py: f32) -> Vec3 {
    let f = cam.frame(PHOTO.x / PHOTO.y);
    f.ray_dir(Vec2::new(px / (PHOTO.x * 0.5) - 1.0, 1.0 - py / (PHOTO.y * 0.5))).normalize()
}

/// Where the horizontal ray through pixel column `px` reaches `setback` metres
/// behind the waterline (point on the ground, at height 0).
fn photo_ground(ocean: &Ocean, cam: &Camera, px: f32, setback: f32) -> Vec3 {
    let d = photo_ray(cam, px, PHOTO.y * 0.5);
    let h = Vec2::new(d.x, d.z).normalize();
    let at = |t: f32| Vec2::new(cam.position.x, cam.position.z) + h * t;
    let behind = |t: f32| {
        let p = at(t);
        ocean.seaward_distance(p.x, p.y) + setback
    };
    // March to the first crossing, then bisect.
    let (mut lo, mut hi) = (1.0_f32, 1.0_f32);
    while hi < 20_000.0 {
        if behind(hi) < 0.0 {
            break;
        }
        lo = hi;
        hi += 10.0;
    }
    for _ in 0..40 {
        let m = 0.5 * (lo + hi);
        if behind(m) < 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
    let p = at(hi);
    Vec3::new(p.x, 0.0, p.y)
}

/// Height (y) seen at photo row `py` at the horizontal position `p`.
fn photo_height(cam: &Camera, px: f32, py: f32, p: Vec3) -> f32 {
    let d = photo_ray(cam, px, py);
    let range = Vec2::new(p.x - cam.position.x, p.z - cam.position.z).length();
    cam.position.y + range * d.y / Vec2::new(d.x, d.z).length()
}

/// Facade look of a measured building.
#[derive(Clone, Copy)]
enum Look {
    /// Light walls, scattered warm windows.
    Plain,
    /// Continuous balconies lit in warm bands.
    Bands,
    /// Dimmer, farther back.
    Dim,
    /// The big wide tower on the right: many lit windows.
    Busy,
}

/// A building measured on the photo.
struct Tower {
    /// Left and right pixel columns, top pixel row.
    px: (f32, f32),
    top: f32,
    /// Metres behind the waterline.
    setback: f32,
    look: Look,
    wall: Vec3,
    /// Lit crown (top floor band).
    crown: bool,
    /// Lit vertical strip (stairwell) at this fraction of the width.
    strip: Option<f32>,
    /// Vertical sign of this colour.
    sign: Option<Vec3>,
}

const fn t(l: f32, r: f32, top: f32, setback: f32, look: Look) -> Tower {
    Tower { px: (l, r), top, setback, look, wall: Vec3::new(0.30, 0.29, 0.28), crown: false, strip: None, sign: None }
}

/// The towers of the photo, left to right (pixel measurements).
fn photo_towers() -> Vec<Tower> {
    let cream = Vec3::new(0.34, 0.30, 0.26);
    let white = Vec3::new(0.40, 0.39, 0.37);
    let grey = Vec3::new(0.20, 0.20, 0.20);
    vec![
        Tower { wall: grey, ..t(432.0, 472.0, 296.0, 190.0, Look::Dim) },
        Tower { wall: grey, ..t(474.0, 528.0, 288.0, 150.0, Look::Plain) },
        Tower { crown: true, strip: Some(0.45), ..t(530.0, 572.0, 232.0, 150.0, Look::Plain) },
        Tower { wall: grey, ..t(568.0, 618.0, 304.0, 120.0, Look::Dim) },
        Tower { wall: cream, ..t(620.0, 720.0, 240.0, 105.0, Look::Bands) },
        Tower { wall: cream, crown: true, ..t(728.0, 792.0, 248.0, 112.0, Look::Bands) },
        Tower { wall: cream, ..t(790.0, 838.0, 245.0, 128.0, Look::Bands) },
        Tower { wall: white, ..t(838.0, 893.0, 280.0, 108.0, Look::Plain) },
        Tower { wall: grey, ..t(895.0, 975.0, 300.0, 200.0, Look::Dim) },
        Tower { wall: white, crown: true, ..t(978.0, 1066.0, 214.0, 98.0, Look::Plain) },
        Tower { wall: grey, ..t(1066.0, 1118.0, 300.0, 190.0, Look::Dim) },
        Tower { wall: white, ..t(1118.0, 1212.0, 245.0, 100.0, Look::Bands) },
        Tower { wall: grey, ..t(1210.0, 1262.0, 255.0, 150.0, Look::Dim) },
        Tower { wall: cream, ..t(1258.0, 1328.0, 250.0, 118.0, Look::Plain) },
        Tower { wall: grey, ..t(1322.0, 1396.0, 195.0, 165.0, Look::Dim) },
        Tower { wall: white, ..t(1366.0, 1442.0, 336.0, 78.0, Look::Plain) },
        Tower { wall: grey, ..t(1440.0, 1512.0, 300.0, 175.0, Look::Dim) },
        Tower { wall: grey, ..t(1525.0, 1602.0, 245.0, 185.0, Look::Dim) },
        Tower { wall: white, sign: Some(Vec3::new(3.0, 0.5, 0.9)), ..t(1508.0, 1624.0, 305.0, 82.0, Look::Plain) },
        Tower { wall: Vec3::new(0.5, 0.48, 0.46), crown: true, ..t(1625.0, 1852.0, 125.0, 95.0, Look::Busy) },
        Tower { wall: grey, sign: Some(Vec3::new(2.5, 2.4, 2.2)), ..t(1852.0, 2000.0, 205.0, 160.0, Look::Dim) },
        Tower { wall: white, ..t(1862.0, 2010.0, 300.0, 88.0, Look::Plain) },
    ]
}

/// Builds the scene.
///
/// # Errors
/// Fails only if a generated mesh is invalid (a bug).
#[allow(clippy::too_many_lines)]
pub fn night_beach() -> Result<Scene, MeshError> {
    let mut s = Scene::new();
    let mut rng = Rng(0x0b1a_2026);
    let cam = photo_camera();

    // ---- materials ----------------------------------------------------------------
    let water = s.add_material(Material { ior: 1.33, ..Material::plastic(Vec3::new(0.004, 0.007, 0.008), 0.04) });
    let sand = s.add_material(Material { wet_below: Some(0.5), ..Material::diffuse(Vec3::new(0.50, 0.44, 0.34)) });
    let paving = s.add_material(Material::diffuse(Vec3::new(0.40, 0.38, 0.35)));
    let asphalt = s.add_material(Material::plastic(Vec3::new(0.035, 0.035, 0.038), 0.6));
    let ground = s.add_material(Material::diffuse(Vec3::new(0.12, 0.13, 0.11)));
    let rock = s.add_material(Material::diffuse(Vec3::new(0.10, 0.095, 0.09)));
    let metal = s.add_material(Material::metal(Vec3::new(0.5, 0.5, 0.52), 0.5));
    let bark = s.add_material(Material::diffuse(Vec3::new(0.16, 0.13, 0.10)));
    let frond = s.add_material(Material { translucency: Vec3::new(0.3, 0.4, 0.18), ..Material::diffuse(Vec3::new(0.07, 0.16, 0.05)) });
    // The bright, saturated green of the trees lit by the lamps.
    let foliage = s.add_material(Material { translucency: Vec3::new(0.3, 0.5, 0.2), ..Material::diffuse(Vec3::new(0.10, 0.42, 0.10)) });
    let roof = s.add_material(Material::diffuse(Vec3::new(0.2, 0.2, 0.2)));
    let warm_glow = s.add_material(Material::emissive(Vec3::new(1.0, 0.75, 0.45), 2.2));

    // ---- ocean and coast: a bay, close on the right, receding to the left ----------------
    let ocean = Ocean {
        level: 0.0,
        material: water,
        shore_z: -146.8,
        shore_slope_x: 0.0,
        shore_curve: 0.000_187,
        beach_slope: 0.045,
        swell_height: 0.08,
        swell_length: 12.0,
        chop_height: 0.022,
        wind_direction: 0.5,
        foam: 1.0,
        time: 0.0,
    };
    s.set_ocean(Some(ocean));
    let (x0, x1) = (-4500.0, 1500.0);
    let beach_d = [
        -BEACH, -30.0, -24.0, -18.0, -13.0, -9.0, -6.0, -4.0, -2.5, -1.2, 0.0, 1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 26.0, 40.0, 70.0, 130.0,
        280.0,
    ];
    let beach_y = move |d: f32| if d < 0.0 { (-d / BEACH * BERM).min(BERM) } else { (-ocean.beach_slope * d).max(-12.0) };
    let mesh = s.add_mesh(ribbon(&ocean, x0, x1, 900, &beach_d, beach_y))?;
    s.add_instance(mesh, sand, Affine3A::IDENTITY);
    let strips = [
        (-BEACH - 14.0, -BEACH, BERM + 0.15, paving),
        (-BEACH - 34.0, -BEACH - 14.0, BERM + 0.05, asphalt),
        (-BEACH - 2600.0, -BEACH - 34.0, BERM + 0.1, ground),
    ];
    for (d0, d1, y, mat) in strips {
        let mesh = s.add_mesh(ribbon(&ocean, x0, x1, 400, &[d0, d1], move |_| y))?;
        s.add_instance(mesh, mat, Affine3A::IDENTITY);
    }
    let wall = s.add_mesh(grid(400, 1, |i, j| {
        let x = x0 + (x1 - x0) * i as f32 / 400.0;
        shore_point(&ocean, x, -BEACH + 0.01, if j == 0 { BERM - 0.4 } else { BERM + 0.15 })
    }))?;
    s.add_instance(wall, paving, Affine3A::IDENTITY);

    // ---- the pier: straight to the shore, to the right of the view ----------------------
    let pier = s.add_mesh(Mesh::cuboid(Vec3::splat(0.5)))?;
    let top = cam.position.y - 1.7;
    let (pz0, pz1) = (ocean.shore_z(0.0) + 10.0, 5.0);
    s.add_instance(pier, rock, rot_y(0.0, Vec3::new(2.0, top - 3.0, 0.5 * (pz0 + pz1)), Vec3::new(6.0, 6.0, pz1 - pz0)));

    // ---- towers measured on the photo -----------------------------------------------------
    let block = s.add_mesh(Mesh::cuboid(Vec3::splat(0.5)))?;
    let base_y = BERM + 0.1;
    for (k, tw) in photo_towers().iter().enumerate() {
        let cx = 0.5 * (tw.px.0 + tw.px.1);
        let b = photo_ground(&ocean, &cam, cx, tw.setback);
        let height = (photo_height(&cam, cx, tw.top, b) - base_y).max(6.0);
        // Apparent width: the two edge rays at the same range.
        let range = Vec2::new(b.x - cam.position.x, b.z - cam.position.z).length();
        let edge = |px: f32| {
            let d = photo_ray(&cam, px, PHOTO.y * 0.5);
            let h = Vec2::new(d.x, d.z).normalize() * range;
            Vec2::new(cam.position.x + h.x, cam.position.z + h.y)
        };
        let apparent = (edge(tw.px.1) - edge(tw.px.0)).length();
        let angle = shore_angle(&ocean, b.x);
        let tangent = Vec2::new(angle.cos(), -angle.sin());
        let normal = Vec2::new(-tangent.y, tangent.x);
        let view = Vec2::new(b.x - cam.position.x, b.z - cam.position.z).normalize();
        let across = Vec2::new(-view.y, view.x);
        let depth_ratio = 0.75;
        let along = apparent / (tangent.dot(across).abs() + depth_ratio * normal.dot(across).abs()).max(0.3);
        let (wall_w, wall_d) = (along, along * depth_ratio);
        let (column, floor, lit, style, light) = match tw.look {
            Look::Plain => (3.2, 3.0, 0.3, 0, Vec3::new(3.0, 2.2, 1.3)),
            Look::Bands => (3.0, 2.9, 0.6, 1, Vec3::new(3.2, 2.3, 1.2)),
            Look::Dim => (3.4, 3.0, 0.16, 0, Vec3::new(2.2, 1.7, 1.1)),
            Look::Busy => (2.8, 3.0, 0.55, 0, Vec3::new(3.4, 2.5, 1.4)),
        };
        let facade = s.add_material(Material {
            facade: Some(Facade { window_light: light, column, floor, lit_fraction: lit, style }),
            ..Material::diffuse(tw.wall)
        });
        let centre = Vec3::new(b.x, base_y + height * 0.5, b.z);
        s.add_instance(block, facade, rot_y(angle, centre, Vec3::new(wall_w, height, wall_d)));
        s.add_instance(block, roof, rot_y(angle, centre + Vec3::Y * (height * 0.5 + 1.2), Vec3::new(wall_w * 0.45, 2.4, wall_d * 0.45)));
        let sea_face = Vec3::new(normal.x, 0.0, normal.y) * (wall_d * 0.5 + 0.3);
        if tw.crown {
            s.add_instance(
                block,
                warm_glow,
                rot_y(angle, centre + Vec3::Y * (height * 0.5 - 2.0), Vec3::new(wall_w + 0.4, 1.2, wall_d + 0.4)),
            );
        }
        if let Some(f) = tw.strip {
            let side = Vec3::new(tangent.x, 0.0, tangent.y) * ((f - 0.5) * wall_w);
            s.add_instance(
                block,
                warm_glow,
                rot_y(angle, centre + sea_face + side - Vec3::Y * (height * 0.08), Vec3::new(1.6, height * 0.84, 0.4)),
            );
        }
        if let Some(c) = tw.sign {
            let m = s.add_material(Material::emissive(c.normalize(), c.length()));
            let side = Vec3::new(tangent.x, 0.0, tangent.y) * (wall_w * if k % 2 == 0 { -0.15 } else { 0.35 });
            let (h, y) = if height > 60.0 { (3.0, height * 0.5 - 4.0) } else { (height * 0.7, -height * 0.05) };
            s.add_instance(block, m, rot_y(angle, centre + sea_face + side + Vec3::Y * y, Vec3::new(1.2, h, 0.4)));
        }
    }

    // ---- the far left of the bay: low, distant buildings ---------------------------------
    let mut x = -4300.0;
    while x < -700.0 {
        let width = rng.range(15.0, 35.0);
        if rng.next() < 0.55 {
            let height = rng.range(8.0, 30.0);
            let d = -BEACH - 50.0 - rng.range(0.0, 120.0);
            let base = shore_point(&ocean, x, d, base_y);
            let facade = s.add_material(Material {
                facade: Some(Facade { window_light: Vec3::new(2.0, 1.6, 1.0), column: 3.2, floor: 3.0, lit_fraction: 0.2, style: 0 }),
                ..Material::diffuse(Vec3::new(0.5, 0.48, 0.45))
            });
            s.add_instance(
                block,
                facade,
                rot_y(shore_angle(&ocean, x), base + Vec3::Y * (height * 0.5), Vec3::new(width, height, width * 0.8)),
            );
        }
        x += width + rng.range(10.0, 60.0);
    }

    // ---- street lights ------------------------------------------------------------------------
    let pole = s.add_mesh(Mesh::cylinder(0.12, 1.0, 8))?;
    let sodium = Vec3::new(1.0, 0.8, 0.46);
    let white_led = Vec3::new(1.0, 0.95, 0.85);
    let add_lamp = |s: &mut Scene, base: Vec3, h: f32, colour: Vec3, power: f32| {
        s.add_instance(pole, metal, Affine3A::from_scale_rotation_translation(Vec3::new(1.0, h, 1.0), Quat::IDENTITY, base));
        s.add_light(Light::Point { position: base + Vec3::Y * (h + 0.3), intensity: colour * power, radius: 0.2 });
    };
    // Promenade and avenue lights all along the bay.
    let mut x = x0 + 20.0;
    let mut i = 0;
    while x < x1 - 20.0 {
        i += 1;
        let far = if x < -600.0 { 0.55 } else { 1.0 };
        add_lamp(&mut s, shore_point(&ocean, x, -BEACH - 2.0, BERM + 0.15), 10.0, sodium, 2200.0 * far);
        if i % 2 == 0 {
            add_lamp(&mut s, shore_point(&ocean, x + 15.0, -BEACH - 36.0, base_y), 11.0, sodium, 1600.0 * far);
        }
        // Sparser toward the far end of the bay (as seen in the photo).
        x += if x < -600.0 { 75.0 } else { 42.0 };
    }
    // The brighter group in the centre of the photo (pixel positions of the lamp heads).
    for (px, py, colour) in [
        (955.0, 392.0, white_led),
        (1003.0, 404.0, sodium),
        (1050.0, 412.0, sodium),
        (1092.0, 410.0, white_led),
        (1142.0, 386.0, white_led),
        (1186.0, 386.0, sodium),
        (1272.0, 407.0, sodium),
        (1474.0, 372.0, white_led),
    ] {
        let b = photo_ground(&ocean, &cam, px, BEACH + 3.0);
        let h = (photo_height(&cam, px, py, b) - BERM).max(6.0);
        add_lamp(&mut s, Vec3::new(b.x, BERM + 0.15, b.z), h, colour, 9000.0);
    }
    // The two floodlights on the right (huge white glare in the photo).
    for (px, py) in [(1738.0, 348.0), (1788.0, 340.0)] {
        let b = photo_ground(&ocean, &cam, px, BEACH - 6.0);
        let h = photo_height(&cam, px, py, b) - BERM;
        s.add_instance(
            pole,
            metal,
            Affine3A::from_scale_rotation_translation(Vec3::new(2.5, h, 2.5), Quat::IDENTITY, Vec3::new(b.x, BERM, b.z)),
        );
        let to_sea = Vec3::new(cam.position.x - b.x, 0.0, cam.position.z - b.z).normalize();
        s.add_light(Light::Spot {
            position: Vec3::new(b.x, BERM + h + 0.4, b.z),
            direction: (to_sea * 0.8 - Vec3::Y * 0.6).normalize(),
            intensity: Vec3::new(1.0, 0.97, 0.92) * 8_000.0,
            radius: 0.35,
            angle_deg: 60.0,
            attenuation: 2.0,
        });
    }

    // ---- trees ----------------------------------------------------------------------------------
    let palms: Vec<(MeshId, MeshId)> = (0..4)
        .map(|k| {
            let (t, l) = palm(rng.range(7.0, 11.0), rng.range(-0.6, 0.6), 9 + k % 3, 17 + k as u64);
            Ok((s.add_mesh(t)?, s.add_mesh(l)?))
        })
        .collect::<Result<_, MeshError>>()?;
    let canopy = s.add_mesh(Mesh::uv_sphere(1.0, 12, 8))?;
    // Small palms along the whole promenade.
    let mut x = x0 + 10.0;
    while x < x1 - 10.0 {
        let base = shore_point(&ocean, x, -BEACH - rng.range(5.0, 12.0), BERM + 0.15);
        let (t, l) = palms[(rng.next() * palms.len() as f32) as usize % palms.len()];
        let tr = rot_y(rng.range(0.0, std::f32::consts::TAU), base, Vec3::splat(rng.range(0.85, 1.15)));
        s.add_instance(t, bark, tr);
        s.add_instance(l, frond, tr);
        x += rng.range(14.0, 30.0);
    }
    // Tall palm silhouettes on the right of the photo (crowns up to row ~320).
    let mut px = 1560.0;
    while px < 2040.0 {
        let b = photo_ground(&ocean, &cam, px, BEACH + rng.range(4.0, 14.0));
        let top = rng.range(318.0, 380.0);
        let h = (photo_height(&cam, px, top, b) - BERM).max(8.0);
        let (t, l) = palms[(rng.next() * palms.len() as f32) as usize % palms.len()];
        let tr = rot_y(rng.range(0.0, std::f32::consts::TAU), Vec3::new(b.x, BERM + 0.15, b.z), Vec3::splat(h / 9.0));
        s.add_instance(t, bark, tr);
        s.add_instance(l, frond, tr);
        px += rng.range(28.0, 60.0);
    }
    // The bright green trees under the central lights.
    for (px, w) in [(1112.0, 26.0), (1150.0, 34.0), (1196.0, 30.0), (1236.0, 24.0), (960.0, 18.0), (1290.0, 18.0)] {
        let b = photo_ground(&ocean, &cam, px, BEACH + 8.0);
        let range = Vec2::new(b.x, b.z).length();
        let r = range * w / PHOTO.x * 0.7 * 1.6;
        s.add_instance(canopy, foliage, rot_y(0.0, Vec3::new(b.x, BERM + r * 0.9, b.z), Vec3::new(r * 1.3, r * 0.75, r * 1.3)));
    }

    // ---- sky: dark clouds lit brown by the city ---------------------------------------------
    s.set_sky(cloudy_night_sky(&cam));
    s.camera = cam;
    Ok(s)
}

fn hash2(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 16;
    (h & 0xffff) as f32 / 65535.0
}

fn value_noise(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let (x, y) = (i.x as i32, i.y as i32);
    let a = hash2(x, y);
    let b = hash2(x + 1, y);
    let c = hash2(x, y + 1);
    let d = hash2(x + 1, y + 1);
    (a + (b - a) * u.x) + ((c + (d - c) * u.x) - (a + (b - a) * u.x)) * u.y
}

/// Equirectangular night sky: a cloud deck lit from below by the city
/// (brighter toward the city and the horizon), black under the horizon.
fn cloudy_night_sky(cam: &Camera) -> Sky {
    let (w, h) = (1024_u32, 512_u32);
    let city = Vec2::new(cam.forward().x, cam.forward().z).normalize();
    let mut texels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let phi = (x as f32 + 0.5) / w as f32 * std::f32::consts::TAU;
            let theta = (y as f32 + 0.5) / h as f32 * std::f32::consts::PI;
            let d = Vec3::new(phi.sin() * theta.sin(), theta.cos(), -phi.cos() * theta.sin());
            if d.y <= 0.0 {
                texels.push(Vec3::splat(0.0002));
                continue;
            }
            // Point on a cloud deck 1 km up.
            let p = Vec2::new(d.x, d.z) / d.y.max(0.03) * 1.0;
            let mut n = 0.0;
            let mut amp = 0.5;
            let mut q = p * 1.6;
            for _ in 0..5 {
                n += amp * value_noise(q);
                q *= 2.07;
                amp *= 0.5;
            }
            let cover = ((n - 0.38) * 2.6).clamp(0.0, 1.0);
            let toward_city = Vec2::new(d.x, d.z).normalize_or_zero().dot(city).max(0.0);
            let glow = (0.25 + 0.75 * toward_city) * (1.0 - d.y).powf(2.5);
            let clouds = Vec3::new(0.06, 0.04, 0.024) * cover * glow;
            let base = Vec3::new(0.0007, 0.0007, 0.0009) + Vec3::new(0.006, 0.004, 0.0025) * glow * 0.3;
            texels.push(base + clouds);
        }
    }
    Sky { source: SkySource::Image { width: w, height: h, texels }, intensity: 1.0, visible: true }
}

#[cfg(test)]
mod tests {
    #[test]
    fn builds() {
        let s = super::night_beach().unwrap();
        assert!(s.ocean().is_some());
        assert!(s.triangle_count() > 10_000);
        assert!(s.lights().len() > 50);
    }

    #[test]
    fn photo_rays_reach_the_coast() {
        let cam = super::photo_camera();
        let s = super::night_beach().unwrap();
        let ocean = s.ocean().unwrap();
        // Every column of the photo meets the coast in front of the camera.
        for px in [0.0, 500.0, 1000.0, 1500.0, 2000.0] {
            let p = super::photo_ground(ocean, &cam, px, 50.0);
            assert!((ocean.seaward_distance(p.x, p.z) + 50.0).abs() < 0.5, "column {px}");
            assert!(p.length() < 3000.0);
        }
    }
}
