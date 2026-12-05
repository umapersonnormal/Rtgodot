//! Converts a [`Scene`] into the GPU buffers read by the shaders
//! (`scene.wgsl`) and keeps them up to date incrementally.
//!
//! Acceleration structure (as in the Godot version): one BLAS per mesh, built
//! once in object space and cached, plus one TLAS over the instances that is
//! rebuilt when transforms change. BLAS indices are local to their mesh; every
//! instance carries the base offsets (node, triangle, vertex) of its mesh, so
//! meshes are appended to the shared buffers without re-indexing.

use glam::{Affine3A, Vec3};

use crate::bvh::{Aabb, Bvh, BvhNode, intersect_triangle, safe_inverse};
use crate::camera::Collider;
use crate::light::GpuLight;
use crate::material::{GpuMaterial, luminance};
use crate::scene::{Scene, SceneVersions};
use crate::sky::EnvMap;

/// Vertex record: `(position, u)`, `(normal, v)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuVertex {
    /// Position xyz and texture u.
    pub p: [f32; 4],
    /// Normal xyz and texture v.
    pub n: [f32; 4],
}

/// Instance record (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuInstance {
    /// Rows of the world → object 3×4 matrix.
    pub w2o: [[f32; 4]; 3],
    /// Rows of the object → world 3×4 matrix.
    pub o2w: [[f32; 4]; 3],
    /// x = BLAS root node, y = material, z = triangle base, w = vertex base.
    pub info: [u32; 4],
}

/// Entry of the light selection distribution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLightEntry {
    /// 0 = analytic light, 1 = emissive triangle, 2 = environment.
    pub kind: u32,
    /// Index into the light records.
    pub index: u32,
    /// Selection probability.
    pub pmf: f32,
    /// Inclusive cumulative probability.
    pub cdf: f32,
}

/// Entry kinds.
pub const ENTRY_LIGHT: u32 = 0;
/// Emissive triangle entry.
pub const ENTRY_TRI: u32 = 1;
/// Environment entry.
pub const ENTRY_ENV: u32 = 2;

#[derive(Clone, Debug)]
struct MeshRange {
    node_base: u32,
    tri_base: u32,
    vtx_base: u32,
    bounds: Aabb,
}

/// What changed in the last [`PackedScene::update`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct Changes {
    /// Vertices, triangles and BLAS nodes.
    pub geometry: bool,
    /// Instances and TLAS nodes.
    pub instances: bool,
    /// Materials.
    pub materials: bool,
    /// Lights, emissive triangles and light entries.
    pub lights: bool,
    /// Environment map.
    pub environment: bool,
    /// Ocean parameters / time.
    pub ocean: bool,
}

impl Changes {
    /// True when anything changed.
    #[must_use]
    pub fn any(&self) -> bool {
        self.geometry || self.instances || self.materials || self.lights || self.environment || self.ocean
    }
}

/// GPU representation of a scene.
#[derive(Clone, Debug)]
pub struct PackedScene {
    /// Vertices of all meshes.
    pub vertices: Vec<GpuVertex>,
    /// Triangles `(i0, i1, i2, material slot)`, mesh-local vertex indices, BLAS leaf order.
    pub triangles: Vec<[u32; 4]>,
    /// BLAS nodes of all meshes (mesh-local child / item indices).
    pub blas_nodes: Vec<BvhNode>,
    /// TLAS nodes (child indices local to the TLAS, leaves index `instances`).
    pub tlas_nodes: Vec<BvhNode>,
    /// Visible instances in TLAS leaf order.
    pub instances: Vec<GpuInstance>,
    /// Materials.
    pub materials: Vec<GpuMaterial>,
    /// Analytic lights followed by emissive triangles.
    pub lights: Vec<GpuLight>,
    /// Number of analytic lights at the start of `lights`.
    pub analytic_count: u32,
    /// Light selection distribution.
    pub light_entries: Vec<GpuLightEntry>,
    /// Selection probability of the environment.
    pub env_pmf: f32,
    /// Normalization of the emissive triangle selection pmf:
    /// `pmf = π · L · area · sides / total_power` (recomputed by the shader for MIS).
    pub total_power: f32,
    /// True when the light distribution has at least one entry.
    pub has_lights: bool,
    /// Baked environment.
    pub env: EnvMap,
    /// Number of emissive triangles.
    pub emissive_count: u32,
    /// World bounds.
    pub bounds: Aabb,
    /// Environment map width used when baking.
    pub env_resolution: u32,
    meshes: Vec<MeshRange>,
    instance_source: Vec<usize>,
    versions: Option<SceneVersions>,
    scene_uid: u64,
}

impl Default for PackedScene {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            triangles: Vec::new(),
            blas_nodes: Vec::new(),
            tlas_nodes: Vec::new(),
            instances: Vec::new(),
            materials: Vec::new(),
            lights: Vec::new(),
            analytic_count: 0,
            light_entries: Vec::new(),
            env_pmf: 0.0,
            total_power: 0.0,
            has_lights: false,
            env: EnvMap::from_texels(1, 1, &[Vec3::ZERO]),
            emissive_count: 0,
            bounds: Aabb::EMPTY,
            env_resolution: 1024,
            meshes: Vec::new(),
            instance_source: Vec::new(),
            versions: None,
            scene_uid: 0,
        }
    }
}

fn rows(m: &Affine3A) -> [[f32; 4]; 3] {
    let a = m.matrix3;
    let t = m.translation;
    [[a.x_axis.x, a.y_axis.x, a.z_axis.x, t.x], [a.x_axis.y, a.y_axis.y, a.z_axis.y, t.y], [a.x_axis.z, a.y_axis.z, a.z_axis.z, t.z]]
}

fn xform_rows(r: &[[f32; 4]; 3], p: Vec3, w: f32) -> Vec3 {
    Vec3::new(
        r[0][0] * p.x + r[0][1] * p.y + r[0][2] * p.z + r[0][3] * w,
        r[1][0] * p.x + r[1][1] * p.y + r[1][2] * p.z + r[1][3] * w,
        r[2][0] * p.x + r[2][1] * p.y + r[2][2] * p.z + r[2][3] * w,
    )
}

impl PackedScene {
    /// Number of triangles over all instances.
    #[must_use]
    pub fn instanced_triangle_count(&self, scene: &Scene) -> usize {
        scene.triangle_count()
    }

    /// Brings the packed data up to date with `scene` and reports what changed.
    pub fn update(&mut self, scene: &Scene) -> Changes {
        if self.scene_uid != scene.uid() {
            // Another scene: nothing packed so far can be reused.
            *self = Self { env_resolution: self.env_resolution, scene_uid: scene.uid(), ..Self::default() };
        }
        let v = scene.versions();
        let old = self.versions;
        let mut ch = Changes::default();
        let changed = |f: fn(&SceneVersions) -> u64| old.is_none_or(|o| f(&o) != f(&v));
        if changed(|s| s.geometry) {
            self.pack_geometry(scene);
            ch.geometry = true;
        }
        if ch.geometry || changed(|s| s.instances) {
            self.pack_instances(scene);
            ch.instances = true;
        }
        if changed(|s| s.materials) {
            self.materials = scene.materials().iter().map(crate::material::Material::to_gpu).collect();
            if self.materials.is_empty() {
                self.materials.push(GpuMaterial::default());
            }
            ch.materials = true;
        }
        if changed(|s| s.sky) {
            self.env = scene.sky().bake(self.env_resolution);
            ch.environment = true;
        }
        if ch.instances || ch.materials || ch.environment || changed(|s| s.lights) {
            self.pack_lights(scene);
            ch.lights = true;
        }
        if changed(|s| s.ocean) {
            ch.ocean = true;
        }
        self.versions = Some(v);
        ch
    }

    /// Forces a full re-pack on the next update (e.g. after changing
    /// `env_resolution`).
    pub fn invalidate(&mut self) {
        self.versions = None;
    }

    fn pack_geometry(&mut self, scene: &Scene) {
        // Meshes are append-only: build the BLAS of new meshes only.
        for mesh in &scene.meshes()[self.meshes.len()..] {
            let bounds: Vec<Aabb> = mesh
                .indices
                .iter()
                .map(|t| {
                    let mut b = Aabb::EMPTY;
                    for &i in t {
                        b.grow_point(mesh.positions[i as usize]);
                    }
                    b
                })
                .collect();
            let bvh = Bvh::build(&bounds, 4);
            let range = MeshRange {
                node_base: self.blas_nodes.len() as u32,
                tri_base: self.triangles.len() as u32,
                vtx_base: self.vertices.len() as u32,
                bounds: mesh.bounds(),
            };
            self.vertices.extend(
                mesh.positions
                    .iter()
                    .zip(&mesh.normals)
                    .zip(&mesh.uvs)
                    .map(|((p, n), uv)| GpuVertex { p: [p.x, p.y, p.z, uv.x], n: [n.x, n.y, n.z, uv.y] }),
            );
            self.triangles.extend(bvh.item_order.iter().map(|&i| {
                let t = mesh.indices[i as usize];
                [t[0], t[1], t[2], 0]
            }));
            self.blas_nodes.extend_from_slice(&bvh.nodes);
            self.meshes.push(range);
        }
        if self.vertices.is_empty() {
            // Keep buffers non-empty (wgpu does not allow zero sized bindings).
            self.vertices.push(GpuVertex::default());
            self.triangles.push([0; 4]);
            self.blas_nodes.push(BvhNode::default());
        }
    }

    fn pack_instances(&mut self, scene: &Scene) {
        let visible: Vec<usize> = scene.instances().iter().enumerate().filter(|(_, i)| i.visible).map(|(k, _)| k).collect();
        let world_bounds: Vec<Aabb> = visible
            .iter()
            .map(|&k| {
                let inst = &scene.instances()[k];
                let mb = &self.meshes[inst.mesh.0].bounds;
                let mut b = Aabb::EMPTY;
                if !mb.is_empty() {
                    for c in 0..8 {
                        let p = Vec3::new(
                            if c & 1 == 0 { mb.min.x } else { mb.max.x },
                            if c & 2 == 0 { mb.min.y } else { mb.max.y },
                            if c & 4 == 0 { mb.min.z } else { mb.max.z },
                        );
                        b.grow_point(inst.transform.transform_point3(p));
                    }
                }
                b
            })
            .collect();
        let tlas = Bvh::build(&world_bounds, 1);
        self.bounds = Aabb::EMPTY;
        for b in &world_bounds {
            self.bounds.grow(b);
        }
        self.instance_source = tlas.item_order.iter().map(|&i| visible[i as usize]).collect();
        self.instances = self
            .instance_source
            .iter()
            .map(|&k| {
                let inst = &scene.instances()[k];
                let r = &self.meshes[inst.mesh.0];
                GpuInstance {
                    w2o: rows(&inst.transform.inverse()),
                    o2w: rows(&inst.transform),
                    info: [r.node_base, inst.material.0 as u32, r.tri_base, r.vtx_base],
                }
            })
            .collect();
        self.tlas_nodes = tlas.nodes;
    }

    /// Radius of a sphere bounding the scene (at least 1 m).
    #[must_use]
    pub fn scene_radius(&self) -> f32 {
        if self.bounds.is_empty() { 1.0 } else { (0.5 * (self.bounds.max - self.bounds.min).length()).max(1.0) }
    }

    /// Builds the light selection distribution.
    ///
    /// Lights form two groups, each chosen with a fixed probability (½ each
    /// when both exist), like the infinite-light split of PBRT-v4's light
    /// sampler: infinite lights (sky, sun) weighted by the irradiance they
    /// give, local lights (point, spot, rectangles, emissive triangles) by
    /// emitted power. Weighting everything by power alone needs a "power" for
    /// infinite lights that grows with the scene size (π R² E), and in large
    /// outdoor scenes local lights were then almost never sampled (0.2 % for
    /// the pavilion panel of the gallery), leaving dark speckles under it.
    /// Any distribution keeps the estimator unbiased; this one only lowers
    /// the variance.
    fn pack_lights(&mut self, scene: &Scene) {
        let mut infinite: Vec<(u32, u32, f32)> = Vec::new(); // (kind, index, weight)
        let mut local: Vec<(u32, u32, f32)> = Vec::new();
        self.lights.clear();
        for l in scene.lights() {
            let entry = (ENTRY_LIGHT, self.lights.len() as u32, l.power().max(0.0));
            if l.is_infinite() {
                infinite.push(entry);
            } else {
                local.push(entry);
            }
            self.lights.push(l.to_gpu(0.0));
        }
        self.analytic_count = self.lights.len() as u32;
        // Emissive triangles, in world space.
        let mut emissive = 0_u32;
        for &k in &self.instance_source {
            let inst = &scene.instances()[k];
            let mat = &scene.materials()[inst.material.0];
            if !mat.is_emissive() {
                continue;
            }
            let lpow = luminance(mat.emission);
            let sides = if mat.two_sided_emission { 2.0 } else { 1.0 };
            let mesh = &scene.meshes()[inst.mesh.0];
            let nmat = inst.transform.matrix3.inverse().transpose();
            for t in &mesh.indices {
                let p: Vec<Vec3> = t.iter().map(|&i| inst.transform.transform_point3(mesh.positions[i as usize])).collect();
                let c = (p[1] - p[0]).cross(p[2] - p[0]);
                let area = 0.5 * c.length();
                if area <= 1e-12 {
                    continue;
                }
                let mut n = c.normalize();
                let avg: Vec3 = t.iter().map(|&i| nmat * mesh.normals[i as usize]).sum();
                if n.dot(avg) < 0.0 {
                    n = -n;
                }
                let power = std::f32::consts::PI * lpow * area * sides;
                local.push((ENTRY_TRI, self.lights.len() as u32, power));
                self.lights.push(GpuLight {
                    v: [
                        [p[0].x, p[0].y, p[0].z, inst.material.0 as f32],
                        [p[1].x, p[1].y, p[1].z, 0.0],
                        [p[2].x, p[2].y, p[2].z, 0.0],
                        [n.x, n.y, n.z, area],
                        [sides, 0.0, 0.0, 0.0],
                        [0.0; 4],
                    ],
                });
                emissive += 1;
            }
        }
        self.emissive_count = emissive;
        // Irradiance of the sky on an upward facing surface: π · average radiance.
        let env_weight =
            if self.env.average_f > 0.0 { self.env.average_luminance * scene.sky().intensity * std::f32::consts::PI } else { 0.0 };
        if env_weight > 0.0 {
            infinite.push((ENTRY_ENV, 0, env_weight));
        }
        let sum = |g: &[(u32, u32, f32)]| g.iter().map(|p| f64::from(p.2.max(0.0))).sum::<f64>();
        let (infinite_total, local_total) = (sum(&infinite), sum(&local));
        let (infinite_share, local_share) = match (infinite_total > 0.0, local_total > 0.0) {
            (true, true) => (0.5, 0.5),
            (true, false) => (1.0, 0.0),
            (false, true) => (0.0, 1.0),
            (false, false) => (0.0, 0.0),
        };
        self.total_power = if local_share > 0.0 { (local_total / local_share) as f32 } else { 0.0 };
        self.has_lights = infinite_share + local_share > 0.0;
        self.light_entries.clear();
        self.env_pmf = 0.0;
        let mut acc = 0.0_f64;
        let weighted = infinite
            .iter()
            .map(|&(k, i, w)| (k, i, f64::from(w.max(0.0)) * infinite_share / infinite_total.max(1e-300)))
            .chain(local.iter().map(|&(k, i, w)| (k, i, f64::from(w.max(0.0)) * local_share / local_total.max(1e-300))));
        for (kind, index, pmf) in weighted {
            if pmf <= 0.0 {
                continue;
            }
            acc += pmf;
            self.light_entries.push(GpuLightEntry { kind, index, pmf: pmf as f32, cdf: acc as f32 });
            match kind {
                ENTRY_LIGHT => self.lights[index as usize].v[2][3] = pmf as f32,
                ENTRY_ENV => self.env_pmf = pmf as f32,
                _ => {}
            }
        }
        if let Some(last) = self.light_entries.last_mut() {
            last.cdf = 1.0;
        }
        if self.lights.is_empty() {
            self.lights.push(GpuLight::default());
        }
        if self.light_entries.is_empty() {
            self.light_entries.push(GpuLightEntry::default());
        }
    }

    /// Number of usable light entries (the buffer always holds at least one).
    #[must_use]
    pub fn light_entry_count(&self) -> u32 {
        if self.has_lights { self.light_entries.len() as u32 } else { 0 }
    }

    /// Environment buffer contents (at least one element).
    #[must_use]
    pub fn env_data(&self) -> &[[f32; 4]] {
        &self.env.data
    }

    fn node_aabb_hit(n: &BvhNode, o: Vec3, inv: Vec3, tmax: f32) -> Option<f32> {
        n.aabb().intersect(o, inv, tmax)
    }

    /// Generic near-first traversal over a node array where node `k` (local)
    /// lives at `nodes[base + k]`. `leaf(first, count, tmax)` returns a closer
    /// hit distance if any.
    fn traverse(
        nodes: &[BvhNode],
        base: u32,
        o: Vec3,
        d: Vec3,
        mut tmax: f32,
        mut leaf: impl FnMut(u32, u32, f32) -> Option<f32>,
    ) -> Option<f32> {
        let inv = safe_inverse(d);
        let mut best = None;
        let mut stack = [0_u32; 64];
        let mut sp = 0;
        let mut node = 0_u32;
        loop {
            let n = &nodes[(base + node) as usize];
            if n.count > 0 {
                if let Some(t) = leaf(n.left_or_first, n.count, tmax) {
                    tmax = t;
                    best = Some(t);
                }
            } else {
                let l = n.left_or_first;
                let a = Self::node_aabb_hit(&nodes[(base + l) as usize], o, inv, tmax);
                let b = Self::node_aabb_hit(&nodes[(base + l + 1) as usize], o, inv, tmax);
                match (a, b) {
                    (Some(ta), Some(tb)) => {
                        let (near, far) = if ta <= tb { (l, l + 1) } else { (l + 1, l) };
                        stack[sp] = far;
                        sp += 1;
                        node = near;
                        continue;
                    }
                    (Some(_), None) => {
                        node = l;
                        continue;
                    }
                    (None, Some(_)) => {
                        node = l + 1;
                        continue;
                    }
                    (None, None) => {}
                }
            }
            if sp == 0 {
                return best;
            }
            sp -= 1;
            node = stack[sp];
        }
    }

    /// Closest hit against the packed buffers, mirroring the GPU traversal
    /// (`trace_closest` in `scene.wgsl`). Returns `(t, gpu instance index,
    /// absolute triangle index)`.
    #[must_use]
    pub fn trace_closest(&self, o: Vec3, d: Vec3, tmax: f32) -> Option<(f32, u32, u32)> {
        if self.instances.is_empty() {
            return None;
        }
        let root = &self.tlas_nodes[0];
        root.aabb().intersect(o, safe_inverse(d), tmax)?;
        let mut hit: Option<(f32, u32, u32)> = None;
        Self::traverse(&self.tlas_nodes, 0, o, d, tmax, |first, count, tmax_inst| {
            let mut best: Option<f32> = None;
            let mut tcur = tmax_inst;
            for k in first..first + count {
                let inst = &self.instances[k as usize];
                let oo = xform_rows(&inst.w2o, o, 1.0);
                let dd = xform_rows(&inst.w2o, d, 0.0);
                let [node_base, _, tri_base, vtx_base] = inst.info;
                if self.blas_nodes[node_base as usize].aabb().intersect(oo, safe_inverse(dd), tcur).is_none() {
                    continue;
                }
                let r = Self::traverse(&self.blas_nodes, node_base, oo, dd, tcur, |f, c, tm| {
                    let mut b: Option<f32> = None;
                    let mut tt = tm;
                    for i in f..f + c {
                        let tri = self.triangles[(tri_base + i) as usize];
                        let p = |j: usize| Vec3::from_slice(&self.vertices[(vtx_base + tri[j]) as usize].p[..3]);
                        if let Some((t, _, _)) = intersect_triangle(oo, dd, p(0), p(1), p(2), tt) {
                            tt = t;
                            b = Some(t);
                            hit = Some((t, k, tri_base + i));
                        }
                    }
                    b
                });
                if let Some(t) = r {
                    tcur = t;
                    best = Some(t);
                }
            }
            best
        });
        hit
    }
}

impl Collider for PackedScene {
    fn raycast(&self, origin: Vec3, dir: Vec3, tmax: f32) -> Option<f32> {
        self.trace_closest(origin, dir, tmax).map(|h| h.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;
    use crate::mesh::Mesh;
    use glam::Quat;

    #[test]
    fn layouts() {
        assert_eq!(std::mem::size_of::<GpuVertex>(), 32);
        assert_eq!(std::mem::size_of::<GpuInstance>(), 112);
        assert_eq!(std::mem::size_of::<GpuLight>(), 96);
        assert_eq!(std::mem::size_of::<GpuLightEntry>(), 16);
        assert_eq!(std::mem::size_of::<BvhNode>(), 32);
    }

    /// The packed two-level traversal (same layout as the GPU) agrees with a
    /// brute-force test of every world-space triangle.
    #[test]
    fn packed_traversal_matches_brute_force() {
        let mut scene = Scene::new();
        let sphere = scene.add_mesh(Mesh::uv_sphere(1.0, 24, 12)).unwrap();
        let torus = scene.add_mesh(Mesh::torus(1.0, 0.3, 24, 12)).unwrap();
        let mat = scene.add_material(Material::default());
        let mut world: Vec<[Vec3; 3]> = Vec::new();
        for k in 0..40 {
            let f = k as f32;
            let xf = Affine3A::from_scale_rotation_translation(
                Vec3::splat(0.5 + (f * 0.37).fract()),
                Quat::from_rotation_y(f * 0.7) * Quat::from_rotation_x(f * 0.3),
                Vec3::new((f * 1.3).sin() * 8.0, (f * 0.7).cos() * 4.0, (f * 2.1).sin() * 8.0),
            );
            let m = if k % 2 == 0 { sphere } else { torus };
            scene.add_instance(m, mat, xf);
            let mesh = &scene.meshes()[m.0];
            for t in &mesh.indices {
                world.push(t.map(|i| xf.transform_point3(mesh.positions[i as usize])));
            }
        }
        let mut packed = PackedScene::default();
        let ch = packed.update(&scene);
        assert!(ch.geometry && ch.instances && ch.materials);
        let mut s = 12345_u32;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32
        };
        for _ in 0..400 {
            let o = Vec3::new(rnd() * 24.0 - 12.0, rnd() * 12.0 - 6.0, rnd() * 24.0 - 12.0);
            let d = Vec3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
            let brute =
                world.iter().filter_map(|t| intersect_triangle(o, d, t[0], t[1], t[2], f32::MAX).map(|h| h.0)).fold(f32::MAX, f32::min);
            let fast = packed.trace_closest(o, d, f32::MAX).map_or(f32::MAX, |h| h.0);
            if brute == f32::MAX {
                assert_eq!(fast, f32::MAX);
            } else {
                assert!((brute - fast).abs() < 1e-3 * brute.max(1.0), "brute {brute} fast {fast}");
            }
        }
        // No change -> nothing re-packed.
        assert!(!packed.update(&scene).any());
    }

    #[test]
    fn light_distribution_sums_to_one() {
        let mut scene = Scene::new();
        scene
            .add_object(Mesh::quad(Vec3::ZERO, Vec3::X, Vec3::Z, Vec3::NEG_Y), Material::emissive(Vec3::ONE, 5.0), Affine3A::IDENTITY)
            .unwrap();
        scene.add_light(crate::light::Light::Point { position: Vec3::Y, intensity: Vec3::splat(10.0), radius: 0.1 });
        scene.set_sky(crate::sky::Sky::daylight());
        let mut packed = PackedScene::default();
        packed.update(&scene);
        let s: f32 = packed.light_entries.iter().map(|e| e.pmf).sum();
        assert!((s - 1.0).abs() < 1e-5);
        assert_eq!(packed.emissive_count, 2);
        assert_eq!(packed.light_entry_count(), 4);
        assert!(packed.env_pmf > 0.0);
        // Emissive triangle pmf can be recomputed from material power and area (as the shader does).
        let e = packed.light_entries.iter().find(|e| e.kind == ENTRY_TRI).unwrap();
        let rec = packed.lights[e.index as usize];
        let recomputed = std::f32::consts::PI * 5.0 * rec.v[3][3] / packed.total_power;
        assert!((recomputed - e.pmf).abs() < 1e-5);
        // The emitting normal follows the vertex normals (down).
        assert!(rec.v[3][1] < -0.99);
    }
}
