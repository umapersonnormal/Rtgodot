//! Triangle meshes and procedural mesh generators.

use glam::{Vec2, Vec3};

use crate::bvh::Aabb;

/// An indexed triangle mesh in object space.
///
/// Every vertex has a position, a (shading) normal and a texture coordinate.
/// Triangles reference vertices by index; the winding order does not matter
/// for the path tracer (the geometric normal is oriented to agree with the
/// vertex normals, as in the Godot version).
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    /// Vertex positions.
    pub positions: Vec<Vec3>,
    /// Vertex normals (unit length).
    pub normals: Vec<Vec3>,
    /// Vertex texture coordinates.
    pub uvs: Vec<Vec2>,
    /// Triangle vertex indices.
    pub indices: Vec<[u32; 3]>,
}

/// Errors found by [`Mesh::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeshError {
    /// Attribute arrays have different lengths.
    AttributeCountMismatch,
    /// A triangle references a vertex that does not exist.
    IndexOutOfRange {
        /// Index of the offending triangle.
        triangle: usize,
    },
    /// A position or normal is NaN or infinite.
    NonFinite,
    /// The mesh has no triangles.
    Empty,
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AttributeCountMismatch => write!(f, "positions, normals and uvs have different lengths"),
            Self::IndexOutOfRange { triangle } => write!(f, "triangle {triangle} references a missing vertex"),
            Self::NonFinite => write!(f, "mesh contains NaN or infinite values"),
            Self::Empty => write!(f, "mesh has no triangles"),
        }
    }
}

impl std::error::Error for MeshError {}

impl Mesh {
    /// Number of triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }

    /// Checks that the mesh is well formed.
    ///
    /// # Errors
    /// Returns the first problem found.
    pub fn validate(&self) -> Result<(), MeshError> {
        let n = self.positions.len();
        if self.indices.is_empty() {
            return Err(MeshError::Empty);
        }
        if self.normals.len() != n || self.uvs.len() != n {
            return Err(MeshError::AttributeCountMismatch);
        }
        if !self.positions.iter().chain(&self.normals).all(|v| v.is_finite()) {
            return Err(MeshError::NonFinite);
        }
        for (triangle, t) in self.indices.iter().enumerate() {
            if t.iter().any(|&i| i as usize >= n) {
                return Err(MeshError::IndexOutOfRange { triangle });
            }
        }
        Ok(())
    }

    /// Object space bounding box.
    #[must_use]
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for p in &self.positions {
            b.grow_point(*p);
        }
        b
    }

    /// Area of triangle `i` in object space.
    #[must_use]
    pub fn triangle_area(&self, i: usize) -> f32 {
        let [a, b, c] = self.indices[i];
        let (a, b, c) = (self.positions[a as usize], self.positions[b as usize], self.positions[c as usize]);
        0.5 * (b - a).cross(c - a).length()
    }

    fn push_vertex(&mut self, p: Vec3, n: Vec3, uv: Vec2) -> u32 {
        let i = self.positions.len() as u32;
        self.positions.push(p);
        self.normals.push(n);
        self.uvs.push(uv);
        i
    }

    /// Appends another mesh (indices are rebased).
    pub fn append(&mut self, other: &Mesh) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.normals.extend_from_slice(&other.normals);
        self.uvs.extend_from_slice(&other.uvs);
        self.indices.extend(other.indices.iter().map(|t| [t[0] + base, t[1] + base, t[2] + base]));
    }

    /// A flat rectangle in the XZ plane, centred on the origin, facing +Y,
    /// subdivided into `subdivisions`² quads. UVs span `[0, uv_scale]`.
    #[must_use]
    pub fn plane(size_x: f32, size_z: f32, subdivisions: u32, uv_scale: f32) -> Self {
        let n = subdivisions.max(1);
        let mut m = Self::default();
        for j in 0..=n {
            for i in 0..=n {
                let u = i as f32 / n as f32;
                let v = j as f32 / n as f32;
                m.push_vertex(Vec3::new((u - 0.5) * size_x, 0.0, (v - 0.5) * size_z), Vec3::Y, Vec2::new(u, v) * uv_scale);
            }
        }
        let row = n + 1;
        for j in 0..n {
            for i in 0..n {
                let a = j * row + i;
                m.indices.push([a, a + row, a + 1]);
                m.indices.push([a + 1, a + row, a + row + 1]);
            }
        }
        m
    }

    /// A single quad with corners `center ± u ± v` and the given normal.
    #[must_use]
    pub fn quad(center: Vec3, u: Vec3, v: Vec3, normal: Vec3) -> Self {
        let mut m = Self::default();
        let n = normal.normalize();
        let a = m.push_vertex(center - u - v, n, Vec2::new(0.0, 0.0));
        let b = m.push_vertex(center + u - v, n, Vec2::new(1.0, 0.0));
        let c = m.push_vertex(center + u + v, n, Vec2::new(1.0, 1.0));
        let d = m.push_vertex(center - u + v, n, Vec2::new(0.0, 1.0));
        m.indices.push([a, b, c]);
        m.indices.push([a, c, d]);
        m
    }

    /// An axis aligned box with half extents `half`, flat shaded (24 vertices).
    #[must_use]
    pub fn cuboid(half: Vec3) -> Self {
        let mut m = Self::default();
        let faces = [
            (Vec3::X, Vec3::Z, Vec3::Y),
            (-Vec3::X, -Vec3::Z, Vec3::Y),
            (Vec3::Y, Vec3::X, Vec3::Z),
            (-Vec3::Y, Vec3::X, -Vec3::Z),
            (Vec3::Z, -Vec3::X, Vec3::Y),
            (-Vec3::Z, Vec3::X, Vec3::Y),
        ];
        for (n, u, v) in faces {
            let c = n * half;
            let uu = u * half;
            let vv = v * half;
            m.append(&Self::quad(c, uu, vv, n));
        }
        m
    }

    /// A UV sphere centred on the origin with smooth normals.
    #[must_use]
    pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> Self {
        let segments = segments.max(3);
        let rings = rings.max(2);
        let mut m = Self::default();
        for r in 0..=rings {
            let v = r as f32 / rings as f32;
            let theta = v * std::f32::consts::PI;
            for s in 0..=segments {
                let u = s as f32 / segments as f32;
                let phi = u * std::f32::consts::TAU;
                let n = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
                m.push_vertex(n * radius, n, Vec2::new(u, v));
            }
        }
        let row = segments + 1;
        for r in 0..rings {
            for s in 0..segments {
                let a = r * row + s;
                let b = a + row;
                if r != 0 {
                    m.indices.push([a, a + 1, b]);
                }
                if r != rings - 1 {
                    m.indices.push([a + 1, b + 1, b]);
                }
            }
        }
        m
    }

    /// A closed cylinder along +Y, base at y = 0, with smooth sides and flat caps.
    #[must_use]
    pub fn cylinder(radius: f32, height: f32, segments: u32) -> Self {
        let segments = segments.max(3);
        let mut m = Self::default();
        for s in 0..=segments {
            let u = s as f32 / segments as f32;
            let phi = u * std::f32::consts::TAU;
            let n = Vec3::new(phi.cos(), 0.0, phi.sin());
            m.push_vertex(n * radius, n, Vec2::new(u, 0.0));
            m.push_vertex(n * radius + Vec3::Y * height, n, Vec2::new(u, 1.0));
        }
        for s in 0..segments {
            let a = 2 * s;
            m.indices.push([a, a + 1, a + 2]);
            m.indices.push([a + 2, a + 1, a + 3]);
        }
        for (y, n) in [(0.0, -Vec3::Y), (height, Vec3::Y)] {
            let c = m.push_vertex(Vec3::new(0.0, y, 0.0), n, Vec2::splat(0.5));
            let first = m.positions.len() as u32;
            for s in 0..=segments {
                let phi = s as f32 / segments as f32 * std::f32::consts::TAU;
                let d = Vec3::new(phi.cos(), 0.0, phi.sin());
                m.push_vertex(d * radius + Vec3::Y * y, n, Vec2::new(0.5 + 0.5 * d.x, 0.5 + 0.5 * d.z));
            }
            for s in 0..segments {
                m.indices.push([c, first + s, first + s + 1]);
            }
        }
        m
    }

    /// A torus in the XZ plane with major radius `major` and tube radius `minor`.
    #[must_use]
    pub fn torus(major: f32, minor: f32, segments: u32, sides: u32) -> Self {
        let segments = segments.max(3);
        let sides = sides.max(3);
        let mut m = Self::default();
        for s in 0..=segments {
            let u = s as f32 / segments as f32;
            let phi = u * std::f32::consts::TAU;
            let dir = Vec3::new(phi.cos(), 0.0, phi.sin());
            for k in 0..=sides {
                let v = k as f32 / sides as f32;
                let theta = v * std::f32::consts::TAU;
                let n = dir * theta.cos() + Vec3::Y * theta.sin();
                m.push_vertex(dir * major + n * minor, n, Vec2::new(u, v));
            }
        }
        let row = sides + 1;
        for s in 0..segments {
            for k in 0..sides {
                let a = s * row + k;
                let b = a + row;
                m.indices.push([a, b, a + 1]);
                m.indices.push([a + 1, b, b + 1]);
            }
        }
        m
    }

    /// A height field over the XZ plane: `height(x, z)` gives the surface
    /// height. Normals come from central differences.
    #[must_use]
    pub fn height_field(size: f32, cells: u32, uv_scale: f32, height: impl Fn(f32, f32) -> f32) -> Self {
        let n = cells.max(1);
        let mut m = Self::default();
        let step = size / n as f32;
        for j in 0..=n {
            for i in 0..=n {
                let x = (i as f32 / n as f32 - 0.5) * size;
                let z = (j as f32 / n as f32 - 0.5) * size;
                let h = height(x, z);
                let dx = height(x + step * 0.5, z) - height(x - step * 0.5, z);
                let dz = height(x, z + step * 0.5) - height(x, z - step * 0.5);
                let normal = Vec3::new(-dx, step, -dz).normalize();
                m.push_vertex(Vec3::new(x, h, z), normal, Vec2::new(i as f32 / n as f32, j as f32 / n as f32) * uv_scale);
            }
        }
        let row = n + 1;
        for j in 0..n {
            for i in 0..n {
                let a = j * row + i;
                m.indices.push([a, a + row, a + 1]);
                m.indices.push([a + 1, a + row, a + row + 1]);
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generators_are_valid() {
        for m in [
            Mesh::plane(2.0, 2.0, 4, 1.0),
            Mesh::cuboid(Vec3::ONE),
            Mesh::uv_sphere(1.0, 16, 8),
            Mesh::cylinder(0.5, 2.0, 12),
            Mesh::torus(1.0, 0.3, 16, 8),
            Mesh::height_field(10.0, 8, 1.0, |x, z| (x * 0.3).sin() + z * 0.1),
        ] {
            m.validate().unwrap();
            assert!(m.triangle_count() > 0);
        }
    }

    #[test]
    fn cuboid_area() {
        let m = Mesh::cuboid(Vec3::new(1.0, 2.0, 3.0));
        let area: f32 = (0..m.triangle_count()).map(|i| m.triangle_area(i)).sum();
        // 2 * (2*4 + 4*6 + 2*6) = 88
        assert!((area - 88.0).abs() < 1e-3);
    }

    #[test]
    fn sphere_area_converges() {
        let m = Mesh::uv_sphere(1.0, 128, 64);
        let area: f32 = (0..m.triangle_count()).map(|i| m.triangle_area(i)).sum();
        assert!((area - 4.0 * std::f32::consts::PI).abs() < 0.01);
    }
}
