//! Scene graph of the engine: meshes, materials, instances, lights, sky and
//! camera, with change tracking so the renderer only re-uploads what changed
//! (the same strategy as `scene_collector.gd`).

use glam::{Affine3A, Quat, Vec3};

use crate::bvh::Aabb;
use crate::camera::Camera;
use crate::light::Light;
use crate::material::Material;
use crate::mesh::{Mesh, MeshError};
use crate::sky::Sky;

/// Handle of a mesh in a [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshId(pub usize);
/// Handle of a material in a [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MaterialId(pub usize);
/// Handle of an instance in a [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstanceId(pub usize);
/// Handle of a light in a [`Scene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LightId(pub usize);

/// A simple animation component.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Animation {
    /// Rotates around `axis` (through the instance origin) at `speed` rad/s.
    Spin {
        /// Rotation axis.
        axis: Vec3,
        /// Angular speed in radians per second.
        speed: f32,
    },
    /// Moves up and down: `offset = axis · amplitude · sin(time · frequency)`.
    Bob {
        /// Direction of the motion.
        axis: Vec3,
        /// Amplitude in metres.
        amplitude: f32,
        /// Angular frequency in rad/s.
        frequency: f32,
    },
}

/// One placed copy of a mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct Instance {
    /// Geometry.
    pub mesh: MeshId,
    /// Surface.
    pub material: MaterialId,
    /// Object → world transform.
    pub transform: Affine3A,
    /// Hidden instances are not traced.
    pub visible: bool,
    /// Optional animation.
    pub animation: Option<Animation>,
    base_transform: Affine3A,
}

/// Version counters, bumped on every change of the corresponding category.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneVersions {
    /// Meshes added.
    pub geometry: u64,
    /// Instances added, moved, shown or hidden.
    pub instances: u64,
    /// Materials changed.
    pub materials: u64,
    /// Lights changed.
    pub lights: u64,
    /// Sky changed.
    pub sky: u64,
    /// Ocean parameters or time changed.
    pub ocean: u64,
}

/// A complete scene.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    meshes: Vec<Mesh>,
    materials: Vec<Material>,
    instances: Vec<Instance>,
    lights: Vec<Light>,
    sky: Sky,
    /// The camera (the renderer detects its changes by comparison).
    pub camera: Camera,
    versions: SceneVersions,
    time: f32,
    ocean: Option<crate::ocean::Ocean>,
    /// Identity of this scene (the renderer rebuilds everything for another one).
    uid: u64,
}

impl Scene {
    /// Empty scene.
    #[must_use]
    pub fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self { uid: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed), ..Self::default() }
    }

    /// Identity of the scene: different for every [`Scene::new`] (clones share it).
    #[must_use]
    pub fn uid(&self) -> u64 {
        self.uid
    }

    /// Adds a mesh.
    ///
    /// # Errors
    /// Returns an error when the mesh is malformed.
    pub fn add_mesh(&mut self, mesh: Mesh) -> Result<MeshId, MeshError> {
        mesh.validate()?;
        self.meshes.push(mesh);
        self.versions.geometry += 1;
        Ok(MeshId(self.meshes.len() - 1))
    }

    /// Adds a material.
    pub fn add_material(&mut self, material: Material) -> MaterialId {
        self.materials.push(material);
        self.versions.materials += 1;
        MaterialId(self.materials.len() - 1)
    }

    /// Adds an instance of `mesh` with `material` at `transform`.
    pub fn add_instance(&mut self, mesh: MeshId, material: MaterialId, transform: Affine3A) -> InstanceId {
        assert!(mesh.0 < self.meshes.len(), "unknown mesh");
        assert!(material.0 < self.materials.len(), "unknown material");
        self.instances.push(Instance { mesh, material, transform, visible: true, animation: None, base_transform: transform });
        self.versions.instances += 1;
        InstanceId(self.instances.len() - 1)
    }

    /// Convenience: adds a mesh, a material and one instance of them.
    ///
    /// # Errors
    /// Returns an error when the mesh is malformed.
    pub fn add_object(&mut self, mesh: Mesh, material: Material, transform: Affine3A) -> Result<InstanceId, MeshError> {
        let m = self.add_mesh(mesh)?;
        let mat = self.add_material(material);
        Ok(self.add_instance(m, mat, transform))
    }

    /// Adds a light.
    pub fn add_light(&mut self, light: Light) -> LightId {
        self.lights.push(light);
        self.versions.lights += 1;
        LightId(self.lights.len() - 1)
    }

    /// Replaces the sky.
    pub fn set_sky(&mut self, sky: Sky) {
        self.sky = sky;
        self.versions.sky += 1;
    }

    /// Mutable access to an instance (marks the instances as changed).
    pub fn instance_mut(&mut self, id: InstanceId) -> &mut Instance {
        self.versions.instances += 1;
        &mut self.instances[id.0]
    }

    /// Sets an instance transform (also the base transform of its animation).
    pub fn set_transform(&mut self, id: InstanceId, transform: Affine3A) {
        let inst = self.instance_mut(id);
        inst.transform = transform;
        inst.base_transform = transform;
    }

    /// Attaches an animation to an instance.
    pub fn set_animation(&mut self, id: InstanceId, animation: Option<Animation>) {
        let inst = self.instance_mut(id);
        inst.animation = animation;
        inst.base_transform = inst.transform;
    }

    /// Mutable access to a material (marks the materials as changed).
    pub fn material_mut(&mut self, id: MaterialId) -> &mut Material {
        self.versions.materials += 1;
        &mut self.materials[id.0]
    }

    /// Mutable access to a light (marks the lights as changed).
    pub fn light_mut(&mut self, id: LightId) -> &mut Light {
        self.versions.lights += 1;
        &mut self.lights[id.0]
    }

    /// The animated ocean, if any.
    #[must_use]
    pub fn ocean(&self) -> Option<&crate::ocean::Ocean> {
        self.ocean.as_ref()
    }

    /// Adds, changes or removes the ocean.
    pub fn set_ocean(&mut self, ocean: Option<crate::ocean::Ocean>) {
        self.ocean = ocean;
        self.versions.ocean += 1;
    }

    /// Advances animations by `dt` seconds. Returns true when something moved.
    pub fn update_animations(&mut self, dt: f32) -> bool {
        self.time += dt;
        let t = self.time;
        let mut moved = false;
        if let Some(o) = &mut self.ocean {
            o.time += dt;
            self.versions.ocean += 1;
            moved = true;
        }
        for inst in &mut self.instances {
            let Some(anim) = inst.animation else { continue };
            let local = match anim {
                Animation::Spin { axis, speed } => Affine3A::from_quat(Quat::from_axis_angle(axis.normalize_or(Vec3::Y), speed * t)),
                Animation::Bob { axis, amplitude, frequency } => Affine3A::from_translation(axis * amplitude * (t * frequency).sin()),
            };
            inst.transform = inst.base_transform * local;
            moved = true;
        }
        if self.instances.iter().any(|i| i.animation.is_some()) {
            self.versions.instances += 1;
        }
        moved
    }

    /// True when at least one instance is animated.
    #[must_use]
    pub fn has_animations(&self) -> bool {
        self.ocean.is_some() || self.instances.iter().any(|i| i.animation.is_some())
    }

    /// Meshes.
    #[must_use]
    pub fn meshes(&self) -> &[Mesh] {
        &self.meshes
    }

    /// Materials.
    #[must_use]
    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    /// Instances.
    #[must_use]
    pub fn instances(&self) -> &[Instance] {
        &self.instances
    }

    /// Lights.
    #[must_use]
    pub fn lights(&self) -> &[Light] {
        &self.lights
    }

    /// Sky.
    #[must_use]
    pub fn sky(&self) -> &Sky {
        &self.sky
    }

    /// Change counters.
    #[must_use]
    pub fn versions(&self) -> SceneVersions {
        self.versions
    }

    /// World bounds of the visible instances.
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for inst in self.instances.iter().filter(|i| i.visible) {
            let mb = self.meshes[inst.mesh.0].bounds();
            if mb.is_empty() {
                continue;
            }
            for k in 0..8 {
                let c = Vec3::new(
                    if k & 1 == 0 { mb.min.x } else { mb.max.x },
                    if k & 2 == 0 { mb.min.y } else { mb.max.y },
                    if k & 4 == 0 { mb.min.z } else { mb.max.z },
                );
                b.grow_point(inst.transform.transform_point3(c));
            }
        }
        b
    }

    /// Total surface area of the visible instances (world units²).
    #[must_use]
    pub fn surface_area(&self) -> f32 {
        let mut area = 0.0;
        for inst in self.instances.iter().filter(|i| i.visible) {
            let m = &self.meshes[inst.mesh.0];
            for [a, b, c] in &m.indices {
                let p = |i: u32| inst.transform.transform_point3(m.positions[i as usize]);
                let (a, b, c) = (p(*a), p(*b), p(*c));
                area += 0.5 * (b - a).cross(c - a).length();
            }
        }
        area
    }

    /// Total number of triangles of the visible instances.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.instances.iter().filter(|i| i.visible).map(|i| self.meshes[i.mesh.0].triangle_count()).sum()
    }
}
