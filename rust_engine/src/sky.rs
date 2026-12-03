//! Environment lighting: an equirectangular radiance map with importance
//! sampling tables.
//!
//! As in the Godot version (`environment_map.gd`), the sampling density is a
//! piecewise-constant 2D distribution `f(u, v) = luminance(L) · sin θ`
//! (marginal CDF over rows, conditional CDF per row; PBRT 3rd ed. 13.6.7),
//! which makes the solid-angle pdf proportional to the radiance. Mapping
//! (identical to Godot's sky shader): `u = atan2(x, -z) / 2π`, `v = acos(y) / π`.

use std::path::Path;

use glam::Vec3;

use crate::material::luminance;

/// Where the environment radiance comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum SkySource {
    /// No environment light.
    Black,
    /// Constant radiance in every direction.
    Uniform(Vec3),
    /// Analytic gradient sky: ground → horizon → zenith.
    Gradient {
        /// Radiance straight up.
        zenith: Vec3,
        /// Radiance at the horizon.
        horizon: Vec3,
        /// Radiance straight down.
        ground: Vec3,
    },
    /// An equirectangular HDR image (linear radiance), row-major RGB.
    Image {
        /// Width in texels.
        width: u32,
        /// Height in texels.
        height: u32,
        /// Linear RGB texels.
        texels: Vec<Vec3>,
    },
}

/// Environment description of a scene.
#[derive(Clone, Debug, PartialEq)]
pub struct Sky {
    /// Radiance source.
    pub source: SkySource,
    /// Multiplier applied to the radiance.
    pub intensity: f32,
    /// Show the environment to camera rays (false = black background, the
    /// environment still lights the scene).
    pub visible: bool,
}

impl Default for Sky {
    fn default() -> Self {
        Self { source: SkySource::Black, intensity: 1.0, visible: true }
    }
}

/// Errors from [`Sky::from_hdri_file`].
#[derive(Debug)]
pub struct HdriError(pub String);

impl std::fmt::Display for HdriError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cannot load HDRI: {}", self.0)
    }
}

impl std::error::Error for HdriError {}

impl Sky {
    /// A pleasant daylight gradient.
    #[must_use]
    pub fn daylight() -> Self {
        Self {
            source: SkySource::Gradient {
                zenith: Vec3::new(0.25, 0.45, 0.95),
                horizon: Vec3::new(0.85, 0.9, 1.0),
                ground: Vec3::new(0.25, 0.22, 0.2),
            },
            intensity: 1.0,
            visible: true,
        }
    }

    /// Loads an equirectangular image (Radiance `.hdr` or PNG).
    ///
    /// # Errors
    /// Fails when the file cannot be read or decoded.
    pub fn from_hdri_file(path: &Path, intensity: f32) -> Result<Self, HdriError> {
        let img = image::open(path).map_err(|e| HdriError(e.to_string()))?.to_rgb32f();
        let (width, height) = img.dimensions();
        let texels = img.pixels().map(|p| Vec3::new(p[0], p[1], p[2])).collect();
        Ok(Self { source: SkySource::Image { width, height, texels }, intensity, visible: true })
    }

    /// Radiance (before `intensity`) in world direction `d` for analytic skies.
    #[must_use]
    pub fn analytic_radiance(&self, d: Vec3) -> Vec3 {
        match &self.source {
            SkySource::Black | SkySource::Image { .. } => Vec3::ZERO,
            SkySource::Uniform(c) => *c,
            SkySource::Gradient { zenith, horizon, ground } => {
                let y = d.y.clamp(-1.0, 1.0);
                if y >= 0.0 { horizon.lerp(*zenith, y.powf(0.5)) } else { horizon.lerp(*ground, (-y).powf(0.35)) }
            }
        }
    }

    /// Bakes the sky into an importance-sampled map of at most `max_width`
    /// texels in width.
    #[must_use]
    pub fn bake(&self, max_width: u32) -> EnvMap {
        match &self.source {
            SkySource::Black => EnvMap::from_texels(1, 1, &[Vec3::ZERO]),
            SkySource::Uniform(c) => EnvMap::from_texels(8, 4, &[*c; 32]),
            SkySource::Gradient { .. } => {
                let w = max_width.clamp(16, 1024);
                let h = w / 2;
                let mut texels = Vec::with_capacity((w * h) as usize);
                for y in 0..h {
                    for x in 0..w {
                        let u = (x as f32 + 0.5) / w as f32;
                        let v = (y as f32 + 0.5) / h as f32;
                        texels.push(self.analytic_radiance(uv_to_dir(u, v)));
                    }
                }
                EnvMap::from_texels(w, h, &texels)
            }
            SkySource::Image { width, height, texels } => {
                let factor = width.div_ceil(max_width.max(16)).max(1);
                if factor == 1 {
                    EnvMap::from_texels(*width, *height, texels)
                } else {
                    // Box filter down-sampling (keeps the average radiance).
                    let w = width / factor;
                    let h = (height / factor).max(1);
                    let mut out = Vec::with_capacity((w * h) as usize);
                    for y in 0..h {
                        for x in 0..w {
                            let mut s = Vec3::ZERO;
                            for j in 0..factor {
                                for i in 0..factor {
                                    let sx = (x * factor + i).min(width - 1);
                                    let sy = (y * factor + j).min(height - 1);
                                    s += texels[(sy * width + sx) as usize];
                                }
                            }
                            out.push(s / (factor * factor) as f32);
                        }
                    }
                    EnvMap::from_texels(w, h, &out)
                }
            }
        }
    }
}

/// Direction for equirectangular coordinates (Godot's sky mapping).
#[must_use]
pub fn uv_to_dir(u: f32, v: f32) -> Vec3 {
    let phi = u * std::f32::consts::TAU;
    let theta = v * std::f32::consts::PI;
    Vec3::new(phi.sin() * theta.sin(), theta.cos(), -phi.cos() * theta.sin())
}

/// Equirectangular coordinates of a direction.
#[must_use]
pub fn dir_to_uv(d: Vec3) -> (f32, f32) {
    let mut u = d.x.atan2(-d.z) / std::f32::consts::TAU;
    if u < 0.0 {
        u += 1.0;
    }
    (u, d.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI)
}

/// A baked environment map with its sampling tables, ready for the GPU.
#[derive(Clone, Debug)]
pub struct EnvMap {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// `width·height` entries `(r, g, b, conditional CDF within the row)`,
    /// followed by `height` entries `(marginal CDF, 0, 0, 0)`.
    pub data: Vec<[f32; 4]>,
    /// Average of `f = luminance · sin θ` over the texels (pdf normalization;
    /// 0 means the map is black and must not be sampled).
    pub average_f: f32,
    /// Average luminance over the sphere (solid-angle weighted).
    pub average_luminance: f32,
}

impl EnvMap {
    /// Builds the sampling tables of a map.
    #[must_use]
    pub fn from_texels(width: u32, height: u32, texels: &[Vec3]) -> Self {
        let (w, h) = (width as usize, height as usize);
        let mut data = vec![[0.0_f32; 4]; w * h + h];
        let mut row_sums = vec![0.0_f64; h];
        let mut weighted_lum = 0.0_f64;
        let mut weight = 0.0_f64;
        for y in 0..h {
            let sin_t = (((y as f32 + 0.5) / height as f32) * std::f32::consts::PI).sin();
            let mut acc = 0.0_f64;
            for x in 0..w {
                let c = texels[y * w + x].max(Vec3::ZERO);
                let lum = luminance(c);
                let f = f64::from(lum * sin_t);
                acc += f;
                data[y * w + x] = [c.x, c.y, c.z, acc as f32];
                weighted_lum += f;
                weight += f64::from(sin_t);
            }
            row_sums[y] = acc;
            for x in 0..w {
                data[y * w + x][3] = if acc > 0.0 { (f64::from(data[y * w + x][3]) / acc) as f32 } else { (x + 1) as f32 / w as f32 };
            }
            data[y * w + w - 1][3] = 1.0;
        }
        let total: f64 = row_sums.iter().sum();
        let mut acc = 0.0_f64;
        for y in 0..h {
            acc += row_sums[y];
            data[w * h + y][0] = if total > 0.0 { (acc / total) as f32 } else { (y + 1) as f32 / h as f32 };
        }
        data[w * h + h - 1][0] = 1.0;
        Self {
            width,
            height,
            data,
            average_f: (total / (w * h) as f64) as f32,
            average_luminance: if weight > 0.0 { (weighted_lum / weight) as f32 } else { 0.0 },
        }
    }

    /// Radiance of the texel containing direction `d`.
    #[must_use]
    pub fn lookup(&self, d: Vec3) -> Vec3 {
        let (u, v) = dir_to_uv(d);
        let x = ((u * self.width as f32) as u32).min(self.width - 1);
        let y = ((v * self.height as f32) as u32).min(self.height - 1);
        let t = self.data[(y * self.width + x) as usize];
        Vec3::new(t[0], t[1], t[2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_round_trip() {
        for d in [Vec3::new(0.3, 0.5, -0.8), Vec3::new(-0.7, -0.2, 0.4), Vec3::new(0.0, 0.1, 1.0)] {
            let d = d.normalize();
            let (u, v) = dir_to_uv(d);
            assert!((uv_to_dir(u, v) - d).length() < 1e-5);
        }
    }

    #[test]
    fn uniform_sky_average() {
        let m = Sky { source: SkySource::Uniform(Vec3::splat(2.0)), ..Sky::default() }.bake(64);
        assert!((m.average_luminance - 2.0).abs() < 1e-4);
        assert!(m.average_f > 0.0);
        let last_row = m.data[(m.width * m.height + m.height - 1) as usize][0];
        assert_eq!(last_row, 1.0);
    }

    #[test]
    fn black_sky_is_not_sampled() {
        let m = Sky::default().bake(64);
        assert_eq!(m.average_f, 0.0);
    }
}
