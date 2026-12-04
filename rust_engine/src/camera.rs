//! Camera and first-person controller.

use glam::{Vec2, Vec3};

/// Perspective camera with an optional thin lens (depth of field).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Eye position.
    pub position: Vec3,
    /// Rotation around +Y in radians (0 looks towards -Z).
    pub yaw: f32,
    /// Rotation above the horizon in radians.
    pub pitch: f32,
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    /// Lens radius in metres (0 = pinhole, everything in focus).
    pub aperture_radius: f32,
    /// Distance of the plane in focus, along the view axis.
    pub focus_distance: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { position: Vec3::new(0.0, 1.0, 5.0), yaw: 0.0, pitch: 0.0, fov_y_deg: 60.0, aperture_radius: 0.0, focus_distance: 5.0 }
    }
}

/// Orthonormal camera frame plus the frustum tangents, as sent to the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraFrame {
    /// Eye position.
    pub position: Vec3,
    /// Right vector.
    pub right: Vec3,
    /// Up vector.
    pub up: Vec3,
    /// Forward (view) vector.
    pub forward: Vec3,
    /// `tan(fov_x / 2)`.
    pub tan_half_x: f32,
    /// `tan(fov_y / 2)`.
    pub tan_half_y: f32,
}

impl CameraFrame {
    /// Primary ray direction (unnormalized) through normalized device
    /// coordinates `ndc ∈ [-1, 1]²` (+y up).
    #[must_use]
    pub fn ray_dir(&self, ndc: Vec2) -> Vec3 {
        self.forward + self.right * (ndc.x * self.tan_half_x) + self.up * (ndc.y * self.tan_half_y)
    }

    /// Projects a world point; returns ndc or `None` behind the camera.
    #[must_use]
    pub fn project(&self, p: Vec3) -> Option<Vec2> {
        let v = p - self.position;
        let z = v.dot(self.forward);
        (z > 1e-6).then(|| Vec2::new(v.dot(self.right) / (z * self.tan_half_x), v.dot(self.up) / (z * self.tan_half_y)))
    }
}

impl Camera {
    /// View direction.
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin() * self.pitch.cos(), self.pitch.sin(), -self.yaw.cos() * self.pitch.cos())
    }

    /// Horizontal right vector.
    #[must_use]
    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }

    /// Points the camera at `target`.
    pub fn look_at(&mut self, target: Vec3) {
        let d = (target - self.position).normalize_or(Vec3::NEG_Z);
        self.pitch = d.y.clamp(-1.0, 1.0).asin();
        self.yaw = (-d.x).atan2(-d.z);
    }

    /// Frame for an image of the given aspect ratio (width / height).
    #[must_use]
    pub fn frame(&self, aspect: f32) -> CameraFrame {
        let forward = self.forward();
        let right = self.right();
        let up = right.cross(forward).normalize();
        let tan_half_y = (self.fov_y_deg.clamp(1.0, 170.0).to_radians() * 0.5).tan();
        CameraFrame { position: self.position, right, up, forward, tan_half_x: tan_half_y * aspect, tan_half_y }
    }
}

/// Anything the controller can collide with.
pub trait Collider {
    /// Distance to the closest surface along a ray (`dir` normalized), if any
    /// closer than `tmax`.
    fn raycast(&self, origin: Vec3, dir: Vec3, tmax: f32) -> Option<f32>;
}

/// Movement request for one frame, in the camera's local axes, each in [-1, 1].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoveIntent {
    /// Strafe (+ right).
    pub right: f32,
    /// Vertical (+ up); ignored while walking.
    pub up: f32,
    /// Forward (+ forward).
    pub forward: f32,
    /// Run modifier.
    pub run: bool,
}

impl MoveIntent {
    /// Whether any movement is requested.
    #[must_use]
    pub fn is_moving(&self) -> bool {
        self.right != 0.0 || self.up != 0.0 || self.forward != 0.0
    }
}

/// First-person controller: free flight, or walking on the ground with a
/// simple collision against the scene (rays against the same BVH the GPU uses).
#[derive(Clone, Debug, PartialEq)]
pub struct FlyController {
    /// Base speed in m/s.
    pub speed: f32,
    /// Speed multiplier while running.
    pub run_multiplier: f32,
    /// Walk on the ground (true) or fly freely (false).
    pub walk: bool,
    /// Eye height above the ground while walking.
    pub eye_height: f32,
    /// Collision radius of the player.
    pub radius: f32,
    /// Highest step that can be climbed.
    pub step_height: f32,
    vertical_velocity: f32,
}

impl Default for FlyController {
    fn default() -> Self {
        Self { speed: 3.0, run_multiplier: 3.0, walk: false, eye_height: 1.7, radius: 0.3, step_height: 0.45, vertical_velocity: 0.0 }
    }
}

const GRAVITY: f32 = 9.81;

impl FlyController {
    /// Applies a look delta in radians (x = yaw, y = pitch).
    pub fn look(&self, camera: &mut Camera, delta: Vec2) {
        camera.yaw -= delta.x;
        camera.pitch = (camera.pitch - delta.y).clamp(-1.55, 1.55);
    }

    /// Moves the camera. Returns true when the camera position changed.
    pub fn update(&mut self, camera: &mut Camera, intent: MoveIntent, dt: f32, world: Option<&dyn Collider>) -> bool {
        let dt = dt.clamp(0.0, 0.25);
        let speed = self.speed * if intent.run { self.run_multiplier } else { 1.0 };
        let before = camera.position;
        if self.walk {
            let fwd = Vec3::new(-camera.yaw.sin(), 0.0, -camera.yaw.cos());
            let mut wish = camera.right() * intent.right + fwd * intent.forward;
            if wish.length_squared() > 1.0 {
                wish = wish.normalize();
            }
            let step = wish * speed * dt;
            // Rays at eye height and just above the highest climbable step.
            let knee = Vec3::Y * (self.step_height - self.eye_height);
            let a = self.slide(camera.position, step, world);
            let b = self.slide(camera.position + knee, step, world);
            camera.position += if a.length_squared() < b.length_squared() { a } else { b };
            // Gravity and ground snapping.
            if let Some(world) = world {
                let probe = camera.position;
                let ground = world.raycast(probe, Vec3::NEG_Y, self.eye_height + self.step_height + 50.0);
                match ground {
                    Some(t) => {
                        let ground_y = probe.y - t;
                        let target = ground_y + self.eye_height;
                        if camera.position.y <= target + 1e-3 {
                            camera.position.y = target;
                            self.vertical_velocity = 0.0;
                        } else {
                            self.vertical_velocity -= GRAVITY * dt;
                            camera.position.y = (camera.position.y + self.vertical_velocity * dt).max(target);
                        }
                    }
                    None => {
                        self.vertical_velocity = 0.0; // nothing below: hover
                    }
                }
            }
        } else {
            let mut wish = camera.right() * intent.right + camera.forward() * intent.forward + Vec3::Y * intent.up;
            if wish.length_squared() > 1.0 {
                wish = wish.normalize();
            }
            camera.position += self.slide(camera.position, wish * speed * dt, world);
        }
        camera.position != before
    }

    /// Clips a displacement against the world so that the player keeps
    /// `radius` metres away from surfaces (one slide along the hit plane).
    fn slide(&self, from: Vec3, step: Vec3, world: Option<&dyn Collider>) -> Vec3 {
        let Some(world) = world else { return step };
        let len = step.length();
        if len < 1e-7 {
            return step;
        }
        let dir = step / len;
        match world.raycast(from, dir, len + self.radius) {
            Some(t) => dir * (t - self.radius).max(0.0),
            None => step,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Floor;
    impl Collider for Floor {
        fn raycast(&self, o: Vec3, d: Vec3, tmax: f32) -> Option<f32> {
            if d.y >= 0.0 {
                return None;
            }
            let t = -o.y / d.y;
            (t > 0.0 && t < tmax).then_some(t)
        }
    }

    #[test]
    fn frame_is_orthonormal_and_projects_back() {
        let mut cam = Camera { yaw: 0.7, pitch: -0.3, ..Camera::default() };
        cam.look_at(Vec3::new(1.0, 0.0, -3.0));
        let f = cam.frame(16.0 / 9.0);
        assert!(f.right.dot(f.up).abs() < 1e-5 && f.up.dot(f.forward).abs() < 1e-5);
        let ndc = Vec2::new(0.25, -0.5);
        let p = f.position + f.ray_dir(ndc) * 3.0;
        assert!((f.project(p).unwrap() - ndc).length() < 1e-4);
        assert!((cam.forward() - (Vec3::new(1.0, 0.0, -3.0) - cam.position).normalize()).length() < 1e-5);
    }

    #[test]
    fn walking_stays_on_floor() {
        let mut cam = Camera { position: Vec3::new(0.0, 3.0, 0.0), ..Camera::default() };
        let mut c = FlyController { walk: true, ..FlyController::default() };
        for _ in 0..200 {
            c.update(&mut cam, MoveIntent { forward: 1.0, ..MoveIntent::default() }, 1.0 / 60.0, Some(&Floor));
        }
        assert!((cam.position.y - c.eye_height).abs() < 1e-3);
        assert!(cam.position.z < -5.0, "walked forward: {}", cam.position);
    }
}
