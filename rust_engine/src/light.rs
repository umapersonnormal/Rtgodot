//! Analytic lights.
//!
//! Units follow the radiometric meaning of each quantity (no Godot "energy"
//! factors): a white Lambertian plane facing a directional light of
//! irradiance `E` has radiance `E / π`; a point light of intensity `I` gives
//! irradiance `I / d²`.

use glam::Vec3;

/// A light source that is not part of the geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Light {
    /// Infinitely distant light (the sun). `angular_diameter_deg > 0` gives a
    /// sun disk (soft shadows) that BSDF rays can also hit.
    Directional {
        /// Direction the light travels (from the sun towards the scene).
        direction: Vec3,
        /// Irradiance on a surface facing the light.
        irradiance: Vec3,
        /// Angular diameter of the disk in degrees (the real sun is ~0.53).
        angular_diameter_deg: f32,
    },
    /// Point light, or a spherical light when `radius > 0`.
    Point {
        /// Centre.
        position: Vec3,
        /// Radiant intensity.
        intensity: Vec3,
        /// Sphere radius (0 = ideal point light, hard shadows).
        radius: f32,
    },
    /// Spot light: a point/sphere light restricted to a cone.
    Spot {
        /// Centre.
        position: Vec3,
        /// Direction of the cone axis.
        direction: Vec3,
        /// Radiant intensity on the axis.
        intensity: Vec3,
        /// Sphere radius (0 = ideal point light).
        radius: f32,
        /// Half angle of the cone in degrees.
        angle_deg: f32,
        /// Edge softness exponent (1 = linear falloff towards the rim).
        attenuation: f32,
    },
    /// One-sided rectangular area light with corners `center ± half_u ± half_v`,
    /// emitting towards `half_u × half_v`.
    Rect {
        /// Centre.
        center: Vec3,
        /// Half extent vector along the width.
        half_u: Vec3,
        /// Half extent vector along the height.
        half_v: Vec3,
        /// Emitted radiance.
        radiance: Vec3,
    },
}

/// GPU type codes (`LIGHT_*` in `lights.wgsl`).
pub const LIGHT_DIRECTIONAL: f32 = 0.0;
/// Point / sphere light.
pub const LIGHT_POINT: f32 = 1.0;
/// Spot light.
pub const LIGHT_SPOT: f32 = 2.0;
/// Rectangle light.
pub const LIGHT_RECT: f32 = 3.0;

/// Six vec4 record shared by analytic lights and emissive triangles (96 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuLight {
    /// Fields, see `lights.wgsl` for their meaning per record kind.
    pub v: [[f32; 4]; 6],
}

impl Light {
    /// Weight of the light in the light selection distribution: emitted power
    /// for local lights, irradiance for the (infinitely distant) sun, which is
    /// only compared with other infinite lights (see [`Self::is_infinite`]).
    /// Only the ratios matter; any positive value keeps the estimator unbiased.
    #[must_use]
    pub fn power(&self) -> f32 {
        let lum = crate::material::luminance;
        match *self {
            Self::Directional { irradiance, .. } => lum(irradiance),
            Self::Point { intensity, .. } => 4.0 * std::f32::consts::PI * lum(intensity),
            Self::Spot { intensity, angle_deg, .. } => {
                let omc = 1.0 - angle_deg.to_radians().cos();
                std::f32::consts::TAU * omc.max(1e-4) * lum(intensity)
            }
            Self::Rect { half_u, half_v, radiance, .. } => 4.0 * half_u.cross(half_v).length() * std::f32::consts::PI * lum(radiance),
        }
    }

    /// True for infinitely distant lights (the sun).
    #[must_use]
    pub fn is_infinite(&self) -> bool {
        matches!(self, Self::Directional { .. })
    }

    /// Packs the light (selection pmf in `color.w`).
    #[must_use]
    pub fn to_gpu(&self, pmf: f32) -> GpuLight {
        let mut v = [[0.0_f32; 4]; 6];
        match *self {
            Self::Directional { direction, irradiance, angular_diameter_deg } => {
                let d = direction.normalize_or(Vec3::NEG_Y);
                let half = (angular_diameter_deg * 0.5).to_radians();
                // 1 - cos(half) written as 2 sin²(half/2) to stay exact for tiny disks.
                let omc = 2.0 * (half * 0.5).sin().powi(2);
                v[0] = [0.0, 0.0, 0.0, LIGHT_DIRECTIONAL];
                v[1] = [d.x, d.y, d.z, 0.0];
                v[2] = [irradiance.x, irradiance.y, irradiance.z, pmf];
                v[3] = [0.0, 0.0, omc, 0.0];
            }
            Self::Point { position, intensity, radius } => {
                v[0] = [position.x, position.y, position.z, LIGHT_POINT];
                v[1] = [0.0, -1.0, 0.0, radius.max(0.0)];
                v[2] = [intensity.x, intensity.y, intensity.z, pmf];
            }
            Self::Spot { position, direction, intensity, radius, angle_deg, attenuation } => {
                let d = direction.normalize_or(Vec3::NEG_Y);
                v[0] = [position.x, position.y, position.z, LIGHT_SPOT];
                v[1] = [d.x, d.y, d.z, radius.max(0.0)];
                v[2] = [intensity.x, intensity.y, intensity.z, pmf];
                v[3] = [0.0, 0.0, angle_deg.clamp(0.1, 89.9).to_radians().cos(), attenuation.max(1e-3)];
            }
            Self::Rect { center, half_u, half_v, radiance } => {
                let n = half_u.cross(half_v).normalize_or(Vec3::NEG_Y);
                let area = 4.0 * half_u.cross(half_v).length();
                v[0] = [center.x, center.y, center.z, LIGHT_RECT];
                v[1] = [n.x, n.y, n.z, 0.0];
                v[2] = [radiance.x, radiance.y, radiance.z, pmf];
                v[4] = [half_u.x, half_u.y, half_u.z, area];
                v[5] = [half_v.x, half_v.y, half_v.z, 0.0];
            }
        }
        GpuLight { v }
    }

    /// True for lights that BSDF-sampled rays can hit (spheres and rectangles).
    #[must_use]
    pub fn is_hittable(&self) -> bool {
        match *self {
            Self::Point { radius, .. } | Self::Spot { radius, .. } => radius > 0.0,
            Self::Rect { .. } => true,
            Self::Directional { .. } => false,
        }
    }
}
