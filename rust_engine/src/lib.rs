//! # Luz
//!
//! A small game engine built around a real-time, physically based GPU path
//! tracer. It is a Rust + [`wgpu`] port of the Godot 4.7 `path_tracing`
//! project: same light transport (unidirectional path tracing with next event
//! estimation, multiple importance sampling and Russian roulette), same
//! material model (GGX, dielectrics, clearcoat, Beer–Lambert media), same
//! two-level BVH (binned SAH BLAS per mesh + TLAS over instances), the same
//! variance-guided À-Trous denoiser and adaptive sampling ("noise threshold").
//!
//! Modules:
//! - [`scene`], [`mesh`], [`material`], [`light`], [`sky`], [`camera`]: the
//!   engine's scene description and first-person controller.
//! - [`bvh`], [`gpu_scene`]: acceleration structures and GPU packing.
//! - [`renderer`]: the wgpu path tracer (compute shaders written in WGSL).
//! - [`input`]: keyboard/mouse and touch (virtual joystick) input.
//! - [`app`]: the windowed application (desktop and Android).
//! - [`headless`]: offline rendering to PNG (e.g. 4K stills) without a window.

pub mod app;
pub mod beach;
pub mod bvh;
pub mod camera;
pub mod gpu_scene;
pub mod headless;
pub mod input;
pub mod light;
pub mod material;
pub mod mesh;
pub mod ocean;
pub mod renderer;
pub mod scene;
pub mod scenes;
pub mod settings;
pub mod sky;
pub mod ui;

#[cfg(target_os = "android")]
mod android;
