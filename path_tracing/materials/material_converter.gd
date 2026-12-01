class_name PTMaterialConverter
extends RefCounted
## Converts Godot materials into the GPU `Material` struct
## (see shaders/include/scene_data.glslinc, 160 bytes, std430).
##
## Supported sources:
##   - BaseMaterial3D (StandardMaterial3D / ORMMaterial3D): albedo_color,
##     albedo_texture, metallic (+texture/channel), roughness (+texture/channel),
##     metallic_specular, emission (+texture, operator, energy multiplier),
##     clearcoat, clearcoat_roughness, uv1_scale / uv1_offset, cull_mode
##     (CULL_DISABLED => two-sided emission), transparency ALPHA_SCISSOR
##     (alpha_scissor_threshold) and ALPHA_HASH (threshold 0.5) as an alpha
##     cutout of albedo_color.a * albedo_texture.a, backlight (thin-surface
##     diffuse transmission fraction, see bsdf.glslinc).
##   - PathTracingMaterial (extends StandardMaterial3D): all of the above plus
##     transmission, ior, absorption and scattering of the interior medium.
##   - Any material with metadata "path_tracing_material" holding a
##     BaseMaterial3D: that material is used instead (useful for ShaderMaterial,
##     whose arbitrary shader code cannot be evaluated by the path tracer).
## Anything else falls back to a neutral grey Lambertian material.

const STRIDE := 160
const FLAG_TWO_SIDED_EMISSION := 1
const FLAG_HAS_MEDIUM := 2
const FLAG_ALPHA_CUTOUT := 4

const DEFAULT_ALBEDO := Color(0.8, 0.8, 0.8)


static func resolve(mat: Material) -> Material:
	if mat == null:
		return null
	if mat.has_meta(&"path_tracing_material"):
		var m: Variant = mat.get_meta(&"path_tracing_material")
		if m is BaseMaterial3D:
			return m
	return mat


## Returns { "bytes": PackedByteArray(144), "emission_power": float,
## "emissive": bool, "two_sided": bool }.
static func pack(source: Material, textures: PTTextureRegistry, use_textures: bool) -> Dictionary:
	var mat := resolve(source)
	var base := DEFAULT_ALBEDO.srgb_to_linear()
	var metallic := 0.0
	var roughness := 1.0
	var ior := 1.5
	var transmission := 0.0
	var emission := Color(0, 0, 0)
	var emission_energy := 0.0
	var emission_op := 0
	var clearcoat := 0.0
	var clearcoat_roughness := 0.0
	var anisotropy := 0.0
	var sigma_a := Vector3.ZERO
	var sigma_s := Vector3.ZERO
	var tex := [-1, -1, -1, -1]
	var rough_ch := 0
	var metal_ch := 0
	var flags := 0
	var uv_scale := Vector2.ONE
	var uv_offset := Vector2.ZERO
	var emission_tex_avg := 0.0
	var alpha := 1.0
	var alpha_cutoff := 0.0
	var translucency := Color(0, 0, 0)

	if mat is BaseMaterial3D:
		var bm := mat as BaseMaterial3D
		base = bm.albedo_color.srgb_to_linear()
		alpha = bm.albedo_color.a
		if bm.transparency == BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR:
			flags |= FLAG_ALPHA_CUTOUT
			alpha_cutoff = bm.alpha_scissor_threshold
		elif bm.transparency == BaseMaterial3D.TRANSPARENCY_ALPHA_HASH:
			flags |= FLAG_ALPHA_CUTOUT
			alpha_cutoff = 0.5
		if bm.backlight_enabled:
			translucency = bm.backlight.srgb_to_linear()
		metallic = bm.metallic
		roughness = bm.roughness
		# Godot: F0 = 0.16 * specular^2 for dielectrics (Filament convention).
		var f0 := 0.16 * bm.metallic_specular * bm.metallic_specular
		var r0 := sqrt(clampf(f0, 0.0, 0.99))
		ior = (1.0 + r0) / (1.0 - r0)
		if bm.emission_enabled:
			var e := bm.emission.srgb_to_linear()
			emission_energy = bm.emission_energy_multiplier
			emission = Color(e.r * emission_energy, e.g * emission_energy, e.b * emission_energy)
			emission_op = int(bm.emission_operator)
		if bm.clearcoat_enabled:
			clearcoat = bm.clearcoat
			clearcoat_roughness = bm.clearcoat_roughness
		if bm.cull_mode == BaseMaterial3D.CULL_DISABLED:
			flags |= FLAG_TWO_SIDED_EMISSION
		uv_scale = Vector2(bm.uv1_scale.x, bm.uv1_scale.y)
		uv_offset = Vector2(bm.uv1_offset.x, bm.uv1_offset.y)
		if use_textures and textures != null:
			if bm.albedo_texture != null:
				tex[0] = textures.register(bm.albedo_texture)
			if bm.roughness_texture != null:
				tex[1] = textures.register(bm.roughness_texture)
				rough_ch = int(bm.roughness_texture_channel)
			if bm.metallic_texture != null:
				tex[2] = textures.register(bm.metallic_texture)
				metal_ch = int(bm.metallic_texture_channel)
			if bm.emission_enabled and bm.emission_texture != null:
				tex[3] = textures.register(bm.emission_texture)
				if tex[3] >= 0:
					emission_tex_avg = textures.average_luminance(tex[3])

	if mat is PathTracingMaterial:
		var pm := mat as PathTracingMaterial
		transmission = pm.pt_transmission
		if pm.pt_ior > 0.0:
			ior = pm.pt_ior
		if pm.pt_two_sided_emission:
			flags |= FLAG_TWO_SIDED_EMISSION
		anisotropy = pm.pt_scattering_anisotropy
		var ac := pm.pt_absorption_color
		var d := maxf(pm.pt_absorption_distance, 1e-4)
		sigma_a = Vector3(-log(clampf(ac.r, 1e-4, 1.0)) / d, -log(clampf(ac.g, 1e-4, 1.0)) / d, -log(clampf(ac.b, 1e-4, 1.0)) / d)
		var sc := pm.pt_scattering_color
		sigma_s = Vector3(sc.r, sc.g, sc.b) * pm.pt_scattering_density
		if transmission > 0.0 and (sigma_a.length_squared() > 0.0 or sigma_s.length_squared() > 0.0):
			flags |= FLAG_HAS_MEDIUM

	# Emitted power estimate per unit area and per side (without pi), used for
	# light selection on the CPU and for the MIS light pdf on the GPU.
	var e_lum := _lum(emission)
	var power := e_lum
	if tex[3] >= 0:
		power = e_lum * emission_tex_avg if emission_op == 1 else e_lum + emission_tex_avg * emission_energy

	var b := PackedByteArray()
	b.resize(STRIDE)
	_put4(b, 0, base.r, base.g, base.b, alpha)
	_put4(b, 16, emission.r, emission.g, emission.b, emission_energy)
	_put4(b, 32, metallic, roughness, ior, transmission)
	_put4(b, 48, clearcoat, clearcoat_roughness, anisotropy, power)
	_put4(b, 64, sigma_a.x, sigma_a.y, sigma_a.z, 0.0)
	_put4(b, 80, sigma_s.x, sigma_s.y, sigma_s.z, 0.0)
	b.encode_s32(96, tex[0])
	b.encode_s32(100, tex[1])
	b.encode_s32(104, tex[2])
	b.encode_s32(108, tex[3])
	b.encode_s32(112, rough_ch)
	b.encode_s32(116, metal_ch)
	b.encode_s32(120, emission_op)
	b.encode_s32(124, flags)
	_put4(b, 128, uv_scale.x, uv_scale.y, uv_offset.x, uv_offset.y)
	_put4(b, 144, translucency.r, translucency.g, translucency.b, alpha_cutoff)
	return {
		"bytes": b,
		"emission_power": power,
		"emissive": power > 0.0,
		"two_sided": (flags & FLAG_TWO_SIDED_EMISSION) != 0,
	}


static func _put4(b: PackedByteArray, o: int, x: float, y: float, z: float, w: float) -> void:
	b.encode_float(o, x)
	b.encode_float(o + 4, y)
	b.encode_float(o + 8, z)
	b.encode_float(o + 12, w)


static func _lum(c: Color) -> float:
	return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b
