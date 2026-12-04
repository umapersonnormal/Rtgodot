//! Animated ocean: an analytic height field traced directly by the path tracer
//! (`shaders/ocean.wgsl`), not a mesh, so it costs no BVH rebuild per frame.
//!
//! Model (all in metres and seconds, sea level `level`):
//! * the shoreline is the curve `z = shore_z + shore_slope_x · x + shore_curve · x²`;
//!   the sea is on the `+z` side and the seabed rises toward it with
//!   `beach_slope` (depth = `beach_slope` × distance to the shoreline);
//! * swell: two long waves travelling toward the shore. Near the shore they
//!   grow (shoaling), get peaked and lean forward, and their height is capped
//!   at ~0.4 × depth (depth-limited breaking); white foam appears on and behind
//!   the breaking crests and along the moving waterline (swash);
//! * wind chop: 8 short wave trains (deep water dispersion ω² = g k) that
//!   make the many small facets which turn each street light into a long
//!   reflected streak, faded out with distance (no aliasing far away).

use crate::scene::MaterialId;

/// Gravity (m/s²).
pub const GRAVITY: f32 = 9.81;

/// Parameters of the ocean surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ocean {
    /// Mean sea level (y).
    pub level: f32,
    /// Material of the water (a smooth dielectric; foam is added on top).
    pub material: MaterialId,
    /// Shoreline z at x = 0.
    pub shore_z: f32,
    /// Shoreline dz/dx (an oblique coast).
    pub shore_slope_x: f32,
    /// Shoreline curvature (a bay).
    pub shore_curve: f32,
    /// Seabed rise per metre toward the shore.
    pub beach_slope: f32,
    /// Swell amplitude in deep water (m).
    pub swell_height: f32,
    /// Swell wavelength (m).
    pub swell_length: f32,
    /// Wind chop amplitude scale (m, of the longest chop wave).
    pub chop_height: f32,
    /// Wind direction (radians, 0 = toward −z, the shore).
    pub wind_direction: f32,
    /// Foam amount (0 = none).
    pub foam: f32,
    /// Animation time (s).
    pub time: f32,
}

impl Ocean {
    /// Shoreline z at `x`.
    #[must_use]
    pub fn shore_z(&self, x: f32) -> f32 {
        self.shore_z + self.shore_slope_x * x + self.shore_curve * x * x
    }

    /// Distance toward the sea from the shoreline (negative on land), measured along z.
    #[must_use]
    pub fn seaward_distance(&self, x: f32, z: f32) -> f32 {
        z - self.shore_z(x)
    }

    /// Height of the beach / seabed at `(x, z)`: rises with `beach_slope`
    /// from the sea, `berm` metres above sea level at most.
    #[must_use]
    pub fn ground_height(&self, x: f32, z: f32, berm: f32, max_depth: f32) -> f32 {
        let d = self.seaward_distance(x, z);
        (self.level - self.beach_slope * d).clamp(self.level - max_depth, self.level + berm)
    }

    /// Largest distance of the surface from `level` (bounds the ray march).
    #[must_use]
    pub fn max_amplitude(&self) -> f32 {
        // Swell (peaked, shoaled ×1.7, second train 0.45), swash, chop.
        self.swell_height * 1.7 * 1.45 + 0.5 + self.chop_height * 3.0 + 0.05
    }

    /// GPU layout (`OceanParams` in `ocean.wgsl`).
    #[must_use]
    pub fn to_gpu(&self) -> [[f32; 4]; 4] {
        [
            [self.level, self.time, 1.0, self.material.0 as f32],
            [self.shore_z, self.shore_curve, self.beach_slope, self.foam],
            [self.swell_height, self.swell_length, self.chop_height, self.wind_direction],
            [self.max_amplitude(), self.shore_slope_x, 0.0, 0.0],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shoreline_and_ground() {
        let o = Ocean {
            level: 0.0,
            material: MaterialId(0),
            shore_z: -100.0,
            shore_slope_x: 0.1,
            shore_curve: 0.0,
            beach_slope: 0.05,
            swell_height: 0.4,
            swell_length: 30.0,
            chop_height: 0.05,
            wind_direction: 0.0,
            foam: 1.0,
            time: 0.0,
        };
        assert!((o.shore_z(10.0) + 99.0).abs() < 1e-5);
        assert!(o.ground_height(0.0, -100.0, 3.0, 10.0).abs() < 1e-5);
        assert!((o.ground_height(0.0, -120.0, 3.0, 10.0) - 1.0).abs() < 1e-5);
        assert!((o.ground_height(0.0, 1000.0, 3.0, 10.0) + 10.0).abs() < 1e-5);
        assert!(o.max_amplitude() > o.swell_height);
    }
}
