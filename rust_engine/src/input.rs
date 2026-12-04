//! Platform independent input: keyboard + mouse for desktops and touch
//! controls (virtual joystick, look area and up/down buttons) for phones and
//! tablets. The window layer ([`crate::app`]) translates platform events into
//! the calls below, which keeps this logic testable without a window.

use glam::Vec2;

use crate::camera::MoveIntent;
use crate::renderer::Overlay;

/// Logical movement keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKey {
    /// W / ↑
    Forward,
    /// S / ↓
    Back,
    /// A / ←
    Left,
    /// D / →
    Right,
    /// Space / E
    Up,
    /// Q / Ctrl
    Down,
    /// Shift
    Run,
}

/// Keyboard and mouse state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DesktopInput {
    pressed: [bool; 7],
    look: Vec2,
    /// Radians per mouse count.
    pub mouse_sensitivity: f32,
}

impl DesktopInput {
    /// Creates the state with the default sensitivity.
    #[must_use]
    pub fn new() -> Self {
        Self { mouse_sensitivity: 0.0022, ..Self::default() }
    }

    /// Key press / release.
    pub fn set_key(&mut self, key: MoveKey, down: bool) {
        self.pressed[key as usize] = down;
    }

    /// Releases every key (focus lost).
    pub fn release_all(&mut self) {
        self.pressed = [false; 7];
    }

    /// Raw mouse motion (counts) while the cursor is captured.
    pub fn mouse_motion(&mut self, delta: Vec2) {
        self.look += delta * self.mouse_sensitivity;
    }

    fn axis(&self, pos: MoveKey, neg: MoveKey) -> f32 {
        f32::from(u8::from(self.pressed[pos as usize])) - f32::from(u8::from(self.pressed[neg as usize]))
    }

    /// Movement requested by the keys.
    #[must_use]
    pub fn intent(&self) -> MoveIntent {
        MoveIntent {
            right: self.axis(MoveKey::Right, MoveKey::Left),
            up: self.axis(MoveKey::Up, MoveKey::Down),
            forward: self.axis(MoveKey::Forward, MoveKey::Back),
            run: self.pressed[MoveKey::Run as usize],
        }
    }

    /// Look rotation accumulated since the last call (radians).
    pub fn take_look(&mut self) -> Vec2 {
        std::mem::take(&mut self.look)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Role {
    Joystick { origin: Vec2 },
    Look { last: Vec2 },
    Up,
    Down,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Finger {
    id: u64,
    role: Role,
    pos: Vec2,
}

/// Touch screen controls.
///
/// * Left side: a floating virtual joystick appears where the finger lands;
///   pushing it to the rim makes the player run.
/// * Right side: dragging turns the camera.
/// * Two round buttons (bottom right) move up / down while flying.
#[derive(Clone, Debug, PartialEq)]
pub struct TouchControls {
    size: Vec2,
    scale: f32,
    fingers: Vec<Finger>,
    look: Vec2,
    /// Radians per pixel of drag (scaled with the screen density).
    pub look_sensitivity: f32,
    /// Show the controls even before the first touch (phones).
    pub always_visible: bool,
    /// Show the up / down buttons (fly mode).
    pub show_vertical_buttons: bool,
    used: bool,
}

/// Push beyond this fraction of the joystick radius to run.
const RUN_THRESHOLD: f32 = 0.92;

impl TouchControls {
    /// Whether a finger is on the screen.
    #[must_use]
    pub fn active(&self) -> bool {
        !self.fingers.is_empty()
    }

    /// Creates the controls for a window of `size` physical pixels and a
    /// display `scale_factor` (physical pixels per logical pixel).
    #[must_use]
    pub fn new(size: Vec2, scale_factor: f32) -> Self {
        Self {
            size,
            scale: scale_factor.max(0.5),
            fingers: Vec::new(),
            look: Vec2::ZERO,
            look_sensitivity: 0.006,
            always_visible: false,
            show_vertical_buttons: true,
            used: false,
        }
    }

    /// Window resized.
    pub fn resize(&mut self, size: Vec2, scale_factor: f32) {
        self.size = size;
        self.scale = scale_factor.max(0.5);
    }

    fn joystick_radius(&self) -> f32 {
        (60.0 * self.scale).min(self.size.min_element() * 0.18)
    }

    fn joystick_rest(&self) -> Vec2 {
        let r = self.joystick_radius();
        Vec2::new(r * 1.8, self.size.y - r * 1.8)
    }

    fn button_radius(&self) -> f32 {
        (32.0 * self.scale).min(self.size.min_element() * 0.09)
    }

    fn button_centres(&self) -> (Vec2, Vec2) {
        let r = self.button_radius();
        let x = self.size.x - r * 2.0;
        (Vec2::new(x, self.size.y - r * 5.0), Vec2::new(x, self.size.y - r * 2.0))
    }

    /// True once the user touched the screen.
    #[must_use]
    pub fn in_use(&self) -> bool {
        self.used || self.always_visible
    }

    /// A finger touched the screen at `pos` (physical pixels, +y down).
    pub fn touch_start(&mut self, id: u64, pos: Vec2) {
        self.used = true;
        self.fingers.retain(|f| f.id != id);
        let (up, down) = self.button_centres();
        let br = self.button_radius() * 1.2;
        let role = if self.show_vertical_buttons && pos.distance(up) <= br {
            Role::Up
        } else if self.show_vertical_buttons && pos.distance(down) <= br {
            Role::Down
        } else if pos.x < self.size.x * 0.45 && !self.fingers.iter().any(|f| matches!(f.role, Role::Joystick { .. })) {
            // Keep the whole joystick on screen.
            let r = self.joystick_radius();
            let origin = pos.clamp(Vec2::splat(r), (self.size - r).max(Vec2::splat(r)));
            Role::Joystick { origin }
        } else {
            Role::Look { last: pos }
        };
        self.fingers.push(Finger { id, role, pos });
    }

    /// A finger moved.
    pub fn touch_move(&mut self, id: u64, pos: Vec2) {
        let sens = self.look_sensitivity / self.scale;
        if let Some(f) = self.fingers.iter_mut().find(|f| f.id == id) {
            f.pos = pos;
            if let Role::Look { last } = &mut f.role {
                self.look += (pos - *last) * sens;
                *last = pos;
            }
        }
    }

    /// A finger left the screen (or the touch was cancelled).
    pub fn touch_end(&mut self, id: u64) {
        self.fingers.retain(|f| f.id != id);
    }

    /// Movement requested by the joystick and buttons.
    #[must_use]
    pub fn intent(&self) -> MoveIntent {
        let mut m = MoveIntent::default();
        let r = self.joystick_radius();
        for f in &self.fingers {
            match f.role {
                Role::Joystick { origin } => {
                    let v = (f.pos - origin) / r;
                    let len = v.length();
                    let v = if len > 1.0 { v / len } else { v };
                    // Small dead zone against jitter.
                    if len > 0.08 {
                        m.right = v.x;
                        m.forward = -v.y;
                    }
                    m.run = len >= RUN_THRESHOLD;
                }
                Role::Up => m.up += 1.0,
                Role::Down => m.up -= 1.0,
                Role::Look { .. } => {}
            }
        }
        m
    }

    /// Look rotation accumulated since the last call (radians).
    pub fn take_look(&mut self) -> Vec2 {
        std::mem::take(&mut self.look)
    }

    /// What the renderer should draw.
    #[must_use]
    pub fn overlay(&self) -> Overlay {
        if !self.in_use() {
            return Overlay::default();
        }
        let r = self.joystick_radius();
        let (centre, knob) = self
            .fingers
            .iter()
            .find_map(|f| match f.role {
                Role::Joystick { origin } => {
                    let d = f.pos - origin;
                    Some((origin, origin + d.clamp_length_max(r)))
                }
                _ => None,
            })
            .unwrap_or((self.joystick_rest(), self.joystick_rest()));
        let buttons = self.show_vertical_buttons.then(|| {
            let (u, d) = self.button_centres();
            let pressed = |role: Role| self.fingers.iter().any(|f| f.role == role);
            (u, d, self.button_radius(), pressed(Role::Up), pressed(Role::Down))
        });
        Overlay { joystick: Some((centre, knob, r)), buttons, progress_bar: false }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_axes() {
        let mut k = DesktopInput::new();
        k.set_key(MoveKey::Forward, true);
        k.set_key(MoveKey::Left, true);
        let i = k.intent();
        assert_eq!((i.forward, i.right, i.up, i.run), (1.0, -1.0, 0.0, false));
        k.set_key(MoveKey::Back, true);
        assert_eq!(k.intent().forward, 0.0);
        k.mouse_motion(Vec2::new(10.0, 0.0));
        assert!(k.take_look().x > 0.0);
        assert_eq!(k.take_look(), Vec2::ZERO);
    }

    #[test]
    fn joystick_and_look_fingers() {
        let mut t = TouchControls::new(Vec2::new(1000.0, 500.0), 1.0);
        t.show_vertical_buttons = false;
        // Left finger: joystick pushed up (forward) to the rim -> run.
        t.touch_start(1, Vec2::new(200.0, 300.0));
        t.touch_move(1, Vec2::new(200.0, 200.0));
        // Right finger: look drag.
        t.touch_start(2, Vec2::new(700.0, 250.0));
        t.touch_move(2, Vec2::new(750.0, 250.0));
        let i = t.intent();
        assert!((i.forward - 1.0).abs() < 1e-5 && i.right.abs() < 1e-5 && i.run);
        assert!(t.take_look().x > 0.0);
        let o = t.overlay();
        let (c, k, r) = o.joystick.unwrap();
        assert!((k - c).length() <= r + 1e-3);
        t.touch_end(1);
        assert_eq!(t.intent(), MoveIntent::default());
    }

    #[test]
    fn vertical_buttons() {
        let mut t = TouchControls::new(Vec2::new(1000.0, 500.0), 1.0);
        let (up, _) = t.button_centres();
        t.touch_start(7, up);
        assert_eq!(t.intent().up, 1.0);
        assert!(t.overlay().buttons.unwrap().3);
    }
}
