@tool
class_name PathTracingMaterial
extends StandardMaterial3D
## A StandardMaterial3D with extra physically based parameters used only by
## the path tracer. Because it IS a StandardMaterial3D, Godot's rasterizer
## still renders it (as a preview); the path tracer reads both the standard
## PBR fields (albedo_color, albedo_texture, metallic, roughness, emission,
## clearcoat, ...) and the extra fields below.
##
## Godot's BaseMaterial3D has no index of refraction or physical transmission
## (its "refraction" feature is a screen-space distortion effect), therefore
## these properties are added here instead of being guessed from other fields.

## Fraction of light transmitted through the surface (0 = opaque, 1 = clear
## dielectric such as glass or water). Only affects non-metallic materials.
@export_range(0.0, 1.0, 0.001) var pt_transmission: float = 0.0
## Index of refraction. Glass ~1.5, water 1.333, diamond 2.42. For opaque
## dielectrics it controls the specular reflectance at normal incidence
## (F0 = ((ior - 1) / (ior + 1))^2). Set to 0 to derive it from
## metallic_specular like Godot does (F0 = 0.16 * specular^2).
@export_range(0.0, 3.0, 0.001) var pt_ior: float = 1.5
## Color that white light reaches after travelling `pt_absorption_distance`
## meters inside a transmissive object (Beer-Lambert law). White = no absorption.
@export var pt_absorption_color: Color = Color(1, 1, 1)
## Distance (meters) used with `pt_absorption_color`.
@export_range(0.001, 100.0, 0.001, "or_greater") var pt_absorption_distance: float = 1.0
## Scattering coefficient color of the medium inside a transmissive object
## (subsurface / volumetric look such as milk or jade). Black = no scattering.
@export var pt_scattering_color: Color = Color(0, 0, 0)
## Scattering density multiplier (1/m) applied to `pt_scattering_color`.
@export_range(0.0, 1000.0, 0.01, "or_greater") var pt_scattering_density: float = 0.0
## Henyey-Greenstein anisotropy of the medium (-1 back, 0 isotropic, 1 forward).
@export_range(-0.99, 0.99, 0.01) var pt_scattering_anisotropy: float = 0.0
## Emit light from both faces of the surface.
@export var pt_two_sided_emission: bool = false
