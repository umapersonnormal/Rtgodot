//! Built-in demo scenes.

use std::f32::consts::PI;

use glam::{Affine3A, Quat, Vec3};

use crate::camera::Camera;
use crate::light::Light;
use crate::material::Material;
use crate::mesh::{Mesh, MeshError};
use crate::scene::{Animation, InstanceId, MaterialId, Scene};
use crate::sky::{Sky, SkySource};

/// The demo scenes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneKind {
    /// An outdoor gallery to walk through: terrain, pavilion, stairs,
    /// glass, metals, area and analytic lights, animated objects.
    Gallery,
    /// The Cornell box (a reference scene lit by an emissive quad).
    CornellBox,
    /// Material test: rows of spheres (roughness × material type).
    Materials,
    /// Night beach front with an animated ocean (`src/beach.rs`).
    NightBeach,
}

impl SceneKind {
    /// Every scene.
    pub const ALL: [Self; 4] = [Self::NightBeach, Self::Gallery, Self::CornellBox, Self::Materials];

    /// Name used on the command line.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Gallery => "gallery",
            Self::CornellBox => "cornell",
            Self::Materials => "materials",
            Self::NightBeach => "beach",
        }
    }

    /// Parses a command line name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }

    /// True when the scene is meant to be explored on foot (walk mode by default).
    #[must_use]
    pub fn walkable(self) -> bool {
        matches!(self, Self::Gallery | Self::NightBeach)
    }

    /// Adjusts render settings to the scene (e.g. lens glare at night).
    pub fn tune(self, settings: &mut crate::settings::RenderSettings) {
        if self == Self::NightBeach {
            settings.bloom = 0.06;
            settings.many_lights = true;
            settings.exposure_ev = -1.0;
            settings.max_bounces = settings.max_bounces.min(6);
        }
    }

    /// Builds the scene.
    ///
    /// # Errors
    /// Only fails on invalid generated geometry (a bug).
    pub fn build(self) -> Result<Scene, MeshError> {
        match self {
            Self::Gallery => gallery(),
            Self::CornellBox => cornell_box(),
            Self::Materials => materials(),
            Self::NightBeach => crate::beach::night_beach(),
        }
    }
}

fn at(p: Vec3) -> Affine3A {
    Affine3A::from_translation(p)
}

/// Adds a mesh with an already registered material.
fn add(s: &mut Scene, mesh: Mesh, material: MaterialId, transform: Affine3A) -> Result<InstanceId, MeshError> {
    let id = s.add_mesh(mesh)?;
    Ok(s.add_instance(id, material, transform))
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The Cornell box, 2 m wide, with an emissive ceiling patch.
///
/// # Errors
/// Only fails on invalid generated geometry.
pub fn cornell_box() -> Result<Scene, MeshError> {
    let mut s = Scene::new();
    let white = s.add_material(Material::diffuse(Vec3::splat(0.73)));
    let red = s.add_material(Material::diffuse(Vec3::new(0.65, 0.05, 0.05)));
    let green = s.add_material(Material::diffuse(Vec3::new(0.12, 0.45, 0.15)));
    let light = s.add_material(Material::emissive(Vec3::new(1.0, 0.78, 0.48), 17.0));
    let walls = [
        (Mesh::quad(Vec3::ZERO, Vec3::X, Vec3::Z, Vec3::Y), white),                // floor
        (Mesh::quad(Vec3::new(0.0, 2.0, 0.0), Vec3::X, Vec3::Z, -Vec3::Y), white), // ceiling
        (Mesh::quad(Vec3::new(0.0, 1.0, -1.0), Vec3::X, Vec3::Y, Vec3::Z), white), // back
        (Mesh::quad(Vec3::new(-1.0, 1.0, 0.0), Vec3::Z, Vec3::Y, Vec3::X), red),   // left
        (Mesh::quad(Vec3::new(1.0, 1.0, 0.0), Vec3::Z, Vec3::Y, -Vec3::X), green), // right
    ];
    for (mesh, mat) in walls {
        let id = s.add_mesh(mesh)?;
        s.add_instance(id, mat, Affine3A::IDENTITY);
    }
    let lamp = s.add_mesh(Mesh::quad(Vec3::new(0.0, 1.998, 0.0), Vec3::X * 0.24, Vec3::Z * 0.19, -Vec3::Y))?;
    s.add_instance(lamp, light, Affine3A::IDENTITY);
    let tall = s.add_mesh(Mesh::cuboid(Vec3::new(0.3, 0.6, 0.3)))?;
    s.add_instance(tall, white, Affine3A::from_rotation_translation(Quat::from_rotation_y(0.29), Vec3::new(-0.34, 0.6, -0.28)));
    let short = s.add_mesh(Mesh::cuboid(Vec3::splat(0.3)))?;
    s.add_instance(short, white, Affine3A::from_rotation_translation(Quat::from_rotation_y(-0.31), Vec3::new(0.36, 0.3, 0.32)));
    s.set_sky(Sky { source: SkySource::Black, intensity: 0.0, visible: true });
    s.camera = Camera { position: Vec3::new(0.0, 1.0, 3.85), fov_y_deg: 39.3, ..Camera::default() };
    s.camera.look_at(Vec3::new(0.0, 1.0, 0.0));
    Ok(s)
}

/// A walkable outdoor gallery.
///
/// # Errors
/// Only fails on invalid generated geometry.
pub fn gallery() -> Result<Scene, MeshError> {
    let mut s = Scene::new();

    // Terrain: a flat plaza of radius ~18 m surrounded by rolling hills.
    let terrain = Mesh::height_field(160.0, 160, 40.0, |x, z| {
        let r = (x * x + z * z).sqrt();
        let hills = 2.2 * (x * 0.07).sin() * (z * 0.06).cos() + 1.2 * (x * 0.13 + z * 0.11).sin() + 1.5;
        hills * smoothstep(18.0, 40.0, r)
    });
    let grass = s.add_material(Material::diffuse(Vec3::new(0.18, 0.32, 0.1)).with_checker(Vec3::new(0.22, 0.36, 0.12), 1.0));
    add(&mut s, terrain, grass, Affine3A::IDENTITY)?;

    // Stone plaza with a checkerboard.
    let plaza = s.add_material(Material::plastic(Vec3::splat(0.55), 0.45).with_checker(Vec3::splat(0.12), 1.0));
    add(&mut s, Mesh::plane(30.0, 30.0, 1, 15.0), plaza, at(Vec3::new(0.0, 0.004, 0.0)))?;

    // Pavilion: columns, roof and a warm light panel under the roof.
    let marble = s.add_material(Material::plastic(Vec3::new(0.85, 0.83, 0.8), 0.25).with_clearcoat(0.5, 0.05));
    let column = s.add_mesh(Mesh::cylinder(0.25, 3.0, 32))?;
    for (x, z) in [(-3.0, -11.0), (3.0, -11.0), (-3.0, -5.0), (3.0, -5.0)] {
        s.add_instance(column, marble, at(Vec3::new(x, 1.5, z)));
    }
    let roof = s.add_mesh(Mesh::cuboid(Vec3::new(3.8, 0.15, 3.8)))?;
    s.add_instance(roof, marble, at(Vec3::new(0.0, 3.15, -8.0)));
    let panel = s.add_material(Material::emissive(Vec3::new(1.0, 0.8, 0.55), 6.0));
    add(&mut s, Mesh::quad(Vec3::new(0.0, 2.99, -8.0), Vec3::X * 1.5, Vec3::Z * 1.5, -Vec3::Y), panel, Affine3A::IDENTITY)?;

    // Spinning copper torus under the pavilion on a plinth.
    let plinth = s.add_mesh(Mesh::cylinder(0.6, 0.8, 48))?;
    s.add_instance(plinth, marble, at(Vec3::new(0.0, 0.4, -8.0)));
    let copper = s.add_material(Material::metal(Vec3::new(0.95, 0.64, 0.54), 0.18));
    let torus = add(&mut s, Mesh::torus(0.55, 0.18, 96, 32), copper, at(Vec3::new(0.0, 1.6, -8.0)))?;
    s.set_animation(torus, Some(Animation::Spin { axis: Vec3::new(0.3, 1.0, 0.2), speed: 0.6 }));

    // Spheres along the path.
    let sphere = s.add_mesh(Mesh::uv_sphere(1.0, 96, 48))?;
    let gold = s.add_material(Material::metal(Vec3::new(1.0, 0.78, 0.34), 0.08));
    let glass = s.add_material(Material::tinted_glass(Vec3::new(0.55, 0.85, 0.95), 1.5, 0.0));
    let frosted = s.add_material(Material::glass(0.25, 1.5));
    let red_coat = s.add_material(Material::plastic(Vec3::new(0.7, 0.05, 0.04), 0.5).with_clearcoat(1.0, 0.03));
    s.add_instance(sphere, gold, at(Vec3::new(-5.0, 1.0, -1.0)));
    s.add_instance(sphere, glass, at(Vec3::new(-1.6, 1.0, 1.0)));
    s.add_instance(sphere, red_coat, at(Vec3::new(5.0, 1.0, -1.0)));
    let bob = s.add_instance(
        sphere,
        frosted,
        Affine3A::from_scale_rotation_translation(Vec3::splat(0.6), Quat::IDENTITY, Vec3::new(2.0, 1.4, 1.5)),
    );
    s.set_animation(bob, Some(Animation::Bob { axis: Vec3::Y, amplitude: 0.4, frequency: 1.3 }));

    // Stairs up to a terrace (each step below the controller's step height).
    let stone = s.add_material(Material::plastic(Vec3::new(0.55, 0.52, 0.48), 0.7));
    let step = s.add_mesh(Mesh::cuboid(Vec3::new(1.5, 0.1, 0.25)))?;
    for i in 0..8 {
        let y = 0.1 + 0.2 * i as f32;
        s.add_instance(step, stone, at(Vec3::new(9.0, y, -2.0 - 0.5 * i as f32)));
        // Fill below each step so the stairs are solid.
        if i > 0 {
            let fill = Affine3A::from_scale_rotation_translation(
                Vec3::new(1.0, y / 0.2, 1.0),
                Quat::IDENTITY,
                Vec3::new(9.0, y * 0.5, -2.0 - 0.5 * i as f32),
            );
            s.add_instance(step, stone, fill);
        }
    }
    let terrace = s.add_mesh(Mesh::cuboid(Vec3::new(3.0, 0.8, 3.0)))?;
    s.add_instance(terrace, stone, at(Vec3::new(9.0, 0.8, -8.0)));
    let spot_statue = s.add_material(Material::metal(Vec3::splat(0.9), 0.35));
    let statue = add(
        &mut s,
        Mesh::torus(0.5, 0.12, 64, 24),
        spot_statue,
        Affine3A::from_rotation_translation(Quat::from_rotation_x(PI / 2.0), Vec3::new(9.0, 2.3, -8.0)),
    )?;
    s.set_animation(statue, Some(Animation::Spin { axis: Vec3::Y, speed: 0.8 }));
    s.add_light(Light::Spot {
        position: Vec3::new(9.0, 5.5, -5.0),
        direction: Vec3::new(0.0, -3.2, -3.0).normalize(),
        intensity: Vec3::new(40.0, 36.0, 30.0),
        radius: 0.08,
        angle_deg: 22.0,
        attenuation: 1.5,
    });

    // Walls of a small courtyard to walk around and behind.
    let plaster = s.add_material(Material::diffuse(Vec3::new(0.8, 0.76, 0.68)));
    let wall = s.add_mesh(Mesh::cuboid(Vec3::new(4.0, 1.5, 0.2)))?;
    s.add_instance(wall, plaster, at(Vec3::new(-9.0, 1.5, -6.0)));
    s.add_instance(wall, plaster, Affine3A::from_rotation_translation(Quat::from_rotation_y(PI / 2.0), Vec3::new(-13.0, 1.5, -2.2)));
    s.add_instance(wall, plaster, at(Vec3::new(-9.0, 1.5, 1.6)));
    // A blue sphere light inside the courtyard.
    s.add_light(Light::Point { position: Vec3::new(-10.0, 2.2, -2.2), intensity: Vec3::new(4.0, 7.0, 16.0), radius: 0.15 });
    let lamp_glass = s.add_material(Material::emissive(Vec3::new(0.25, 0.45, 1.0), 4.0));
    add(&mut s, Mesh::uv_sphere(0.15, 24, 12), lamp_glass, at(Vec3::new(-10.0, 2.2, -2.2)))?;

    s.add_light(Light::Directional {
        direction: Vec3::new(-0.45, -0.75, -0.48).normalize(),
        irradiance: Vec3::new(2.4, 2.25, 2.0),
        angular_diameter_deg: 0.53,
    });
    s.set_sky(Sky { intensity: 0.55, ..Sky::daylight() });
    s.camera = Camera { position: Vec3::new(0.0, 1.7, 9.0), ..Camera::default() };
    s.camera.look_at(Vec3::new(0.0, 1.4, -4.0));
    Ok(s)
}

/// A grid of spheres: rows are diffuse, plastic, metal and glass, columns go
/// from smooth to rough.
///
/// # Errors
/// Only fails on invalid generated geometry.
pub fn materials() -> Result<Scene, MeshError> {
    let mut s = Scene::new();
    let floor = s.add_material(Material::diffuse(Vec3::splat(0.6)).with_checker(Vec3::splat(0.3), 2.0));
    add(&mut s, Mesh::plane(40.0, 40.0, 1, 20.0), floor, Affine3A::IDENTITY)?;
    let sphere = s.add_mesh(Mesh::uv_sphere(0.4, 64, 32))?;
    let colors = [Vec3::new(0.8, 0.2, 0.2), Vec3::new(0.2, 0.6, 0.9), Vec3::new(0.95, 0.75, 0.35), Vec3::ONE];
    for row in 0..4 {
        for col in 0..6 {
            let r = col as f32 / 5.0;
            let m = match row {
                0 => Material::diffuse(colors[0]),
                1 => Material::plastic(colors[1], r.max(0.02)),
                2 => Material::metal(colors[2], r.max(0.02)),
                _ => Material::glass(r, 1.5),
            };
            let id = s.add_material(m);
            s.add_instance(sphere, id, at(Vec3::new(col as f32 - 2.5, 0.4, -(row as f32) * 1.1)));
        }
    }
    s.add_light(Light::Rect {
        center: Vec3::new(0.0, 4.0, 1.5),
        half_u: Vec3::X * 2.0,
        half_v: Vec3::new(0.0, -0.6, 0.8),
        radiance: Vec3::splat(6.0),
    });
    s.set_sky(Sky { source: SkySource::Uniform(Vec3::new(0.5, 0.55, 0.6)), intensity: 0.6, visible: true });
    s.camera = Camera { position: Vec3::new(0.0, 4.2, 4.2), ..Camera::default() };
    s.camera.look_at(Vec3::new(0.0, 0.3, -1.6));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scenes_build() {
        for k in SceneKind::ALL {
            let s = k.build().unwrap();
            assert!(s.triangle_count() > 0, "{}", k.name());
            assert_eq!(SceneKind::from_name(k.name()), Some(k));
        }
    }
}
