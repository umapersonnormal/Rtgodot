//! Physically based materials.
//!
//! The model is the one of the Godot version (`bsdf.glslinc`): Lambertian
//! diffuse + GGX specular (Smith height-correlated G2, VNDF sampling), metals
//! with a Schlick Fresnel of `F0 = base_color`, smooth or rough dielectrics
//! (exact Fresnel, Snell refraction, total internal reflection), a clearcoat
//! layer, thin diffuse translucency, emission and Beer–Lambert absorption
//! inside transmissive objects.

use glam::Vec3;

/// A procedural two-colour checkerboard applied to the base colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Checker {
    /// Colour of the odd squares (the even ones use `base_color`).
    pub color: Vec3,
    /// Squares per UV unit.
    pub scale: f32,
}

/// Procedural building facade: a grid of windows on vertical faces, some lit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facade {
    /// Radiance of a lit window (each window varies around it).
    pub window_light: Vec3,
    /// Window column width (m).
    pub column: f32,
    /// Floor height (m).
    pub floor: f32,
    /// Fraction of lit windows.
    pub lit_fraction: f32,
    /// 0: punched windows, 1: continuous balcony bands, 2: tall glass strips.
    pub style: u32,
}

/// Surface description used by the path tracer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Linear albedo (diffuse colour, or F0 for metals, or transmission tint).
    pub base_color: Vec3,
    /// 0 = dielectric, 1 = metal.
    pub metallic: f32,
    /// Perceptual roughness, `alpha = roughness²`.
    pub roughness: f32,
    /// Index of refraction (1 disables the dielectric specular reflection).
    pub ior: f32,
    /// 0 = opaque, 1 = fully transmissive dielectric (glass, water).
    pub transmission: f32,
    /// Clearcoat layer weight (fixed IOR 1.5).
    pub clearcoat: f32,
    /// Clearcoat roughness.
    pub clearcoat_roughness: f32,
    /// Fraction of the diffuse albedo transmitted through thin sheets (leaves).
    pub translucency: Vec3,
    /// Emitted radiance (linear).
    pub emission: Vec3,
    /// Emit from both faces instead of only the front face.
    pub two_sided_emission: bool,
    /// Absorption coefficient σa (1/m) of the interior of transmissive objects.
    pub absorption: Vec3,
    /// Optional procedural checkerboard.
    pub checker: Option<Checker>,
    /// Procedural windows (emission only seen by BSDF sampling, never by NEE).
    pub facade: Option<Facade>,
    /// Darker and glossier below this height (wet sand).
    pub wet_below: Option<f32>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            base_color: Vec3::splat(0.8),
            metallic: 0.0,
            roughness: 0.5,
            ior: 1.5,
            transmission: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.03,
            translucency: Vec3::ZERO,
            emission: Vec3::ZERO,
            two_sided_emission: false,
            absorption: Vec3::ZERO,
            checker: None,
            facade: None,
            wet_below: None,
        }
    }
}

impl Material {
    /// Pure Lambertian surface (no specular reflection: `ior = 1`).
    #[must_use]
    pub fn diffuse(color: Vec3) -> Self {
        Self { base_color: color, roughness: 1.0, ior: 1.0, ..Self::default() }
    }

    /// Dielectric "plastic": diffuse base under a GGX specular layer.
    #[must_use]
    pub fn plastic(color: Vec3, roughness: f32) -> Self {
        Self { base_color: color, roughness, ior: 1.5, ..Self::default() }
    }

    /// Metal with reflectance `color` at normal incidence.
    #[must_use]
    pub fn metal(color: Vec3, roughness: f32) -> Self {
        Self { base_color: color, metallic: 1.0, roughness, ..Self::default() }
    }

    /// Clear glass (or a rough, frosted glass when `roughness > 0`).
    #[must_use]
    pub fn glass(roughness: f32, ior: f32) -> Self {
        Self { base_color: Vec3::ONE, transmission: 1.0, roughness, ior, ..Self::default() }
    }

    /// Glass whose interior absorbs light: after `distance` metres light keeps
    /// the fraction `color` (Beer–Lambert, `σa = -ln(color) / distance`).
    #[must_use]
    pub fn tinted_glass(color: Vec3, distance: f32, roughness: f32) -> Self {
        let d = distance.max(1e-4);
        let sigma = Vec3::new(-color.x.clamp(1e-4, 1.0).ln() / d, -color.y.clamp(1e-4, 1.0).ln() / d, -color.z.clamp(1e-4, 1.0).ln() / d);
        Self { absorption: sigma, ..Self::glass(roughness, 1.5) }
    }

    /// Emitter with radiance `color * strength` and a black body.
    #[must_use]
    pub fn emissive(color: Vec3, strength: f32) -> Self {
        Self { base_color: Vec3::ZERO, emission: color * strength, roughness: 1.0, ior: 1.0, ..Self::default() }
    }

    /// Adds a checkerboard.
    #[must_use]
    pub fn with_checker(mut self, color: Vec3, scale: f32) -> Self {
        self.checker = Some(Checker { color, scale });
        self
    }

    /// Adds a clearcoat layer.
    #[must_use]
    pub fn with_clearcoat(mut self, amount: f32, roughness: f32) -> Self {
        self.clearcoat = amount;
        self.clearcoat_roughness = roughness;
        self
    }

    /// True when the surface emits light.
    #[must_use]
    pub fn is_emissive(&self) -> bool {
        self.emission.max_element() > 0.0
    }

    /// Packs the material into the GPU layout (`Material` in `scene.wgsl`).
    #[must_use]
    pub fn to_gpu(&self) -> GpuMaterial {
        let mut flags = 0_u32;
        if self.two_sided_emission {
            flags |= MAT_FLAG_TWO_SIDED_EMISSION;
        }
        if self.transmission > 0.0 && self.absorption.max_element() > 0.0 {
            flags |= MAT_FLAG_HAS_MEDIUM;
        }
        let (checker_color, checker_scale) = match self.checker {
            Some(c) => {
                flags |= MAT_FLAG_CHECKER;
                (c.color, c.scale)
            }
            None => (Vec3::ZERO, 0.0),
        };
        // Facade and wet sand reuse fields unused by those materials.
        let mut coat_w = 0.0;
        let mut translucency_w = 0.0;
        let mut absorption_w = 0.0;
        let (mut checker_color, mut checker_scale) = (checker_color, checker_scale);
        if let Some(f) = self.facade {
            flags |= MAT_FLAG_FACADE;
            checker_color = f.window_light;
            checker_scale = f.column;
            coat_w = f.floor;
            translucency_w = f.lit_fraction;
            absorption_w = f.style as f32;
        }
        if let Some(h) = self.wet_below {
            flags |= MAT_FLAG_WET;
            coat_w = h;
        }
        let emission_lum = luminance(self.emission);
        GpuMaterial {
            base_color: [self.base_color.x, self.base_color.y, self.base_color.z, emission_lum],
            emission: [self.emission.x, self.emission.y, self.emission.z, 0.0],
            pbr: [self.metallic, self.roughness, self.ior, self.transmission],
            coat: [self.clearcoat, self.clearcoat_roughness, checker_scale, coat_w],
            absorption: [self.absorption.x, self.absorption.y, self.absorption.z, absorption_w],
            translucency: [self.translucency.x, self.translucency.y, self.translucency.z, translucency_w],
            checker: [checker_color.x, checker_color.y, checker_color.z, f32::from_bits(flags)],
        }
    }
}

/// Emit from both faces.
pub const MAT_FLAG_TWO_SIDED_EMISSION: u32 = 1;
/// Transmissive object with an absorbing interior.
pub const MAT_FLAG_HAS_MEDIUM: u32 = 2;
/// Procedural checkerboard enabled.
pub const MAT_FLAG_CHECKER: u32 = 4;
/// Procedural building facade ([`Facade`]).
pub const MAT_FLAG_FACADE: u32 = 8;
/// Wet below a height ([`Material::wet_below`]).
pub const MAT_FLAG_WET: u32 = 16;

/// Rec. 709 luminance.
#[must_use]
pub fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// GPU material record, 112 bytes (std430, mirrored in `scene.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMaterial {
    /// rgb albedo, w = luminance of the emission (light power proxy).
    pub base_color: [f32; 4],
    /// rgb emitted radiance.
    pub emission: [f32; 4],
    /// metallic, roughness, ior, transmission.
    pub pbr: [f32; 4],
    /// clearcoat, clearcoat roughness, checker scale, unused.
    pub coat: [f32; 4],
    /// rgb absorption coefficient.
    pub absorption: [f32; 4],
    /// rgb thin diffuse transmission fraction.
    pub translucency: [f32; 4],
    /// rgb checker colour, w = flags (u32 bits).
    pub checker: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_layout_size() {
        assert_eq!(std::mem::size_of::<GpuMaterial>(), 112);
    }

    #[test]
    fn tinted_glass_absorption() {
        let m = Material::tinted_glass(Vec3::new(0.5, 1.0, 0.25), 2.0, 0.0);
        // exp(-sigma * 2) must give back the colour.
        assert!(((-m.absorption.x * 2.0).exp() - 0.5).abs() < 1e-5);
        assert!(((-m.absorption.z * 2.0).exp() - 0.25).abs() < 1e-5);
        assert!(m.to_gpu().checker[3].to_bits() & MAT_FLAG_HAS_MEDIUM != 0);
    }
}
