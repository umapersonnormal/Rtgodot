//! "Orla à noite": a night beach front recreated from a photo taken from a
//! pier — a curved bay, the lit beach and promenade lined with street lights
//! and palm trees, rows of residential towers with lit windows behind the
//! avenue, and the animated ocean (`src/ocean.rs`) reflecting every light as
//! a long streak and breaking on the sand.
//!
//! Everything is procedural (a fixed seed, so the city is the same on every
//! run). Units: metres; the camera looks toward −z, the shore.

use glam::{Affine3A, Quat, Vec2, Vec3};

use crate::camera::Camera;
use crate::light::Light;
use crate::material::{Facade, Material};
use crate::mesh::{Mesh, MeshError};
use crate::ocean::Ocean;
use crate::scene::{MaterialId, MeshId, Scene};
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

/// Builds the scene.
///
/// # Errors
/// Fails only if a generated mesh is invalid (a bug).
#[allow(clippy::too_many_lines)]
pub fn night_beach() -> Result<Scene, MeshError> {
    let mut s = Scene::new();
    let mut rng = Rng(0x0b1a_2026);

    // ---- materials ----------------------------------------------------------------
    let water = s.add_material(Material { ior: 1.33, ..Material::plastic(Vec3::new(0.004, 0.008, 0.009), 0.04) });
    let sand = s.add_material(Material { wet_below: Some(0.55), ..Material::diffuse(Vec3::new(0.52, 0.45, 0.34)) });
    let paving = s.add_material(Material::diffuse(Vec3::new(0.42, 0.40, 0.37)));
    let asphalt = s.add_material(Material::plastic(Vec3::new(0.035, 0.035, 0.038), 0.6));
    let ground = s.add_material(Material::diffuse(Vec3::new(0.12, 0.13, 0.11)));
    let rock = s.add_material(Material::diffuse(Vec3::new(0.10, 0.095, 0.09)));
    let metal = s.add_material(Material::metal(Vec3::new(0.55, 0.56, 0.58), 0.45));
    let bark = s.add_material(Material::diffuse(Vec3::new(0.20, 0.16, 0.12)));
    let frond = s.add_material(Material { translucency: Vec3::new(0.35, 0.45, 0.2), ..Material::diffuse(Vec3::new(0.10, 0.22, 0.06)) });
    let foliage = s.add_material(Material { translucency: Vec3::new(0.3, 0.4, 0.2), ..Material::diffuse(Vec3::new(0.12, 0.30, 0.08)) });
    let roof = s.add_material(Material::diffuse(Vec3::new(0.25, 0.25, 0.25)));
    let facades: Vec<MaterialId> = [
        (Vec3::new(0.66, 0.63, 0.57), 3.4, 3.0, 0.12, 0, Vec3::new(2.0, 1.6, 1.1)),
        (Vec3::new(0.72, 0.71, 0.68), 3.0, 2.9, 0.09, 1, Vec3::new(2.2, 1.8, 1.25)),
        (Vec3::new(0.60, 0.56, 0.50), 2.6, 3.0, 0.15, 0, Vec3::new(2.4, 1.7, 1.0)),
        (Vec3::new(0.70, 0.70, 0.67), 4.2, 3.1, 0.08, 2, Vec3::new(1.8, 1.7, 1.45)),
        (Vec3::new(0.64, 0.62, 0.56), 3.2, 2.9, 0.18, 1, Vec3::new(2.5, 1.9, 1.2)),
        (Vec3::new(0.55, 0.54, 0.52), 3.6, 3.0, 0.11, 0, Vec3::new(2.1, 1.8, 1.35)),
    ]
    .iter()
    .map(|&(wall, column, floor, lit_fraction, style, light)| {
        s.add_material(Material {
            facade: Some(Facade { window_light: light, column, floor, lit_fraction, style }),
            ..Material::diffuse(wall)
        })
    })
    .collect();

    // ---- ocean and coast --------------------------------------------------------------
    let ocean = Ocean {
        level: 0.0,
        material: water,
        shore_z: -320.0,
        shore_slope_x: 0.42,
        shore_curve: -0.000_04,
        beach_slope: 0.045,
        swell_height: 0.22,
        swell_length: 26.0,
        chop_height: 0.028,
        wind_direction: 0.35,
        foam: 1.0,
        time: 0.0,
    };
    s.set_ocean(Some(ocean));
    let (x0, x1) = (-4200.0, 1400.0);
    // Beach and seabed: from the promenade wall down to 12 m deep.
    let beach_d: Vec<f32> = [
        -BEACH, -30.0, -24.0, -18.0, -13.0, -9.0, -6.0, -4.0, -2.5, -1.2, 0.0, 1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 26.0, 40.0, 70.0, 130.0,
        280.0,
    ]
    .to_vec();
    let beach_y = move |d: f32| if d < 0.0 { (-d / BEACH * BERM).min(BERM) } else { (-ocean.beach_slope * d).max(-12.0) };
    let mesh = s.add_mesh(ribbon(&ocean, x0, x1, 700, &beach_d, beach_y))?;
    s.add_instance(mesh, sand, Affine3A::IDENTITY);
    // Promenade (calçadão), avenue, the city ground.
    let strips = [
        (-BEACH - 14.0, -BEACH, BERM + 0.15, paving),
        (-BEACH - 34.0, -BEACH - 14.0, BERM + 0.05, asphalt),
        (-BEACH - 2600.0, -BEACH - 34.0, BERM + 0.1, ground),
    ];
    for (d0, d1, y, mat) in strips {
        let mesh = s.add_mesh(ribbon(&ocean, x0, x1, 280, &[d0, d1], move |_| y))?;
        s.add_instance(mesh, mat, Affine3A::IDENTITY);
    }
    // Promenade sea wall face.
    let wall = s.add_mesh(grid(280, 1, |i, j| {
        let x = x0 + (x1 - x0) * i as f32 / 280.0;
        shore_point(&ocean, x, -BEACH + 0.01, if j == 0 { BERM - 0.4 } else { BERM + 0.15 })
    }))?;
    s.add_instance(wall, paving, Affine3A::IDENTITY);

    // ---- the pier (espigão) the photo was taken from ----------------------------------
    // The photo shows no pier: a T-shaped one whose head ends just in front of
    // the camera's feet and whose stem runs to the shore far to the left,
    // both outside the view.
    let cam_pos = Vec3::new(60.0, 3.4, 8.0);
    let head_min = Vec3::new(cam_pos.x - 22.0, cam_pos.y - 4.0, cam_pos.z - 0.6);
    let head_max = Vec3::new(cam_pos.x + 3.0, cam_pos.y, cam_pos.z + 6.0);
    let pier = s.add_mesh(Mesh::cuboid(Vec3::splat(0.5)))?;
    s.add_instance(pier, rock, rot_y(0.0, (head_min + head_max) * 0.5, head_max - head_min));
    let stem_start = Vec3::new(head_min.x + 3.0, 0.0, head_max.z - 3.0);
    let stem_root = shore_point(&ocean, -650.0, -BEACH + 6.0, 0.0);
    let along = stem_start - stem_root;
    let len = along.length();
    let yaw = along.x.atan2(along.z);
    s.add_instance(pier, rock, rot_y(yaw, stem_root + along * 0.5 + Vec3::Y * (cam_pos.y - 2.0), Vec3::new(6.0, 4.0, len)));

    // ---- street lights along the promenade and the avenue ---------------------------------
    let pole = s.add_mesh(Mesh::cylinder(0.11, 1.0, 8))?;
    let warm = Vec3::new(1.0, 0.78, 0.45);
    let led = Vec3::new(0.95, 0.97, 1.0);
    let mut x = x0 + 20.0;
    let mut lamp_index = 0;
    while x < x1 - 20.0 {
        lamp_index += 1;
        // Promenade lamps (sea side).
        let h = 9.0;
        let base = shore_point(&ocean, x, -BEACH - 2.0, BERM + 0.15);
        s.add_instance(pole, metal, Affine3A::from_scale_rotation_translation(Vec3::new(1.0, h, 1.0), Quat::IDENTITY, base));
        let tint = if lamp_index % 5 == 0 { led } else { warm };
        s.add_light(Light::Point { position: base + Vec3::Y * (h + 0.35), intensity: tint * 7000.0, radius: 0.18 });
        // Avenue lamps (city side), every other one.
        if lamp_index % 2 == 0 {
            let base = shore_point(&ocean, x + 8.0, -BEACH - 36.0, BERM + 0.1);
            s.add_instance(pole, metal, Affine3A::from_scale_rotation_translation(Vec3::new(1.0, 10.0, 1.0), Quat::IDENTITY, base));
            s.add_light(Light::Point { position: base + Vec3::Y * 10.3, intensity: warm * 5000.0, radius: 0.16 });
        }
        x += if x < -900.0 { 45.0 } else { 34.0 };
    }
    // Stadium-like floodlights at the right end of the beach.
    for (fx, dir_x) in [(215.0, -0.35), (238.0, -0.1)] {
        let base = shore_point(&ocean, fx, -BEACH - 4.0, BERM + 0.15);
        s.add_instance(pole, metal, Affine3A::from_scale_rotation_translation(Vec3::new(2.0, 16.0, 2.0), Quat::IDENTITY, base));
        s.add_light(Light::Spot {
            position: base + Vec3::Y * 16.5,
            direction: Vec3::new(dir_x, -0.55, 0.75).normalize(),
            intensity: Vec3::new(1.0, 0.97, 0.9) * 22_000.0,
            radius: 0.35,
            angle_deg: 55.0,
            attenuation: 2.0,
        });
    }

    // ---- palm trees and trees ---------------------------------------------------------------
    let palms: Vec<(MeshId, MeshId)> = (0..4)
        .map(|k| {
            let (t, l) = palm(rng.range(7.0, 11.0), rng.range(-0.6, 0.6), 9 + k % 3, 17 + k as u64);
            Ok((s.add_mesh(t)?, s.add_mesh(l)?))
        })
        .collect::<Result<_, MeshError>>()?;
    let canopy = s.add_mesh(Mesh::uv_sphere(1.0, 12, 8))?;
    let mut x = x0 + 10.0;
    while x < x1 - 10.0 {
        let d = -BEACH - rng.range(5.0, 12.0);
        let base = shore_point(&ocean, x, d, BERM + 0.15);
        let centre_trees = (-120.0..160.0).contains(&x);
        if rng.next() < if centre_trees { 0.45 } else { 0.75 } {
            let (t, l) = palms[(rng.next() * palms.len() as f32) as usize % palms.len()];
            let tr = rot_y(rng.range(0.0, std::f32::consts::TAU), base, Vec3::splat(rng.range(0.85, 1.15)));
            s.add_instance(t, bark, tr);
            s.add_instance(l, frond, tr);
        } else {
            let r = if centre_trees { rng.range(4.0, 6.0) } else { rng.range(2.5, 4.5) };
            s.add_instance(canopy, foliage, rot_y(0.0, base + Vec3::Y * (r * 0.9), Vec3::new(r * 1.3, r * 0.8, r * 1.3)));
            s.add_instance(pole, bark, Affine3A::from_scale_rotation_translation(Vec3::new(1.5, r, 1.5), Quat::IDENTITY, base));
        }
        x += if x < -900.0 { rng.range(18.0, 40.0) } else { rng.range(9.0, 20.0) };
    }

    // ---- buildings: rows of towers behind the avenue ---------------------------------------
    let block = s.add_mesh(Mesh::cuboid(Vec3::splat(0.5)))?;
    for row in 0..3 {
        let mut x = x0 + rng.range(0.0, 40.0);
        while x < x1 {
            let width = rng.range(20.0, 34.0);
            let depth = rng.range(16.0, 28.0);
            let near_centre = (-700.0..500.0).contains(&x);
            if row < 2 || near_centre || rng.next() < 0.6 {
                let floors = if row == 0 { rng.range(8.0, 22.0) } else { rng.range(11.0, 28.0) };
                let floor_h = 3.0;
                let height = (floors * floor_h).round();
                let d = -BEACH - 34.0 - 12.0 - depth * 0.5 - row as f32 * 58.0 - rng.range(0.0, 14.0);
                let base = shore_point(&ocean, x, d, BERM + 0.1);
                let angle = shore_angle(&ocean, x) + rng.range(-0.05, 0.05);
                let mat = facades[(rng.next() * facades.len() as f32) as usize % facades.len()];
                s.add_instance(block, mat, rot_y(angle, base + Vec3::Y * (height * 0.5), Vec3::new(width, height, depth)));
                // Roof plant room.
                s.add_instance(block, roof, rot_y(angle, base + Vec3::Y * (height + 1.5), Vec3::new(width * 0.4, 3.0, depth * 0.4)));
                if height > 80.0 && rng.next() < 0.5 {
                    // Aviation warning light.
                    s.add_light(Light::Point {
                        position: base + Vec3::Y * (height + 3.4),
                        intensity: Vec3::new(1.0, 0.05, 0.02) * 30.0,
                        radius: 0.25,
                    });
                }
            }
            x += width + if (-700.0..500.0).contains(&x) { rng.range(8.0, 30.0) } else { rng.range(20.0, 70.0) };
        }
    }

    // ---- sky: overcast night, warm glow of the city near the horizon ------------------------
    s.set_sky(Sky {
        source: SkySource::Gradient {
            zenith: Vec3::new(0.0022, 0.0019, 0.0017),
            horizon: Vec3::new(0.036, 0.025, 0.016),
            ground: Vec3::new(0.0003, 0.0003, 0.0003),
        },
        intensity: 1.0,
        visible: true,
    });

    // ---- camera: standing at the end of the pier, looking at the city -------------------------
    s.camera = Camera { position: cam_pos + Vec3::Y * 1.7, yaw: -0.03, pitch: -0.075, fov_y_deg: 43.0, ..Camera::default() };
    Ok(s)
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
}
