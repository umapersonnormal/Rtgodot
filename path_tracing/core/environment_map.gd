class_name PTEnvironmentMap
extends RefCounted
## Equirectangular environment radiance + importance sampling tables
## (piecewise-constant 2D distribution: marginal CDF over rows, conditional
## CDF per row; Pharr, Jakob & Humphreys, PBRT 3rd ed., section 13.6.7 and
## 14.2.4). The sampling function is f(x, y) = luminance(L) * sin(theta),
## which makes the solid-angle pdf proportional to the radiance.
##
## Direction mapping matches Godot's sky shader (see lights.glslinc).

enum Source { SCENE, COLOR, HDRI_FILE }

const MIN_W := 64
const MIN_H := 32

var width: int = MIN_W
var height: int = MIN_H
var radiance := PackedFloat32Array() # 4 floats per texel: r, g, b, f
var cdf := PackedFloat32Array() # H*W conditional + H marginal
var f_average: float = 0.0
var mirror_u: bool = false
var rotation: Basis = Basis.IDENTITY # world direction -> map direction
var average_luminance: float = 0.0
var description: String = ""
## True when a sky bake returned an all-black image (sky not rendered yet).
var pending_bake: bool = false


## Builds the map. `env` may be null. Returns true when the map is non-black.
func build(source: int, env: Environment, color: Color, hdri_path: String, intensity: float, max_width: int) -> bool:
	mirror_u = false
	pending_bake = false
	rotation = Basis.IDENTITY
	var baked := false
	var img: Image = null
	var scale := intensity
	match source:
		Source.COLOR:
			_build_constant(color.srgb_to_linear() * scale)
			description = "constant color"
			return _finish()
		Source.HDRI_FILE:
			img = Image.load_from_file(hdri_path) if hdri_path != "" else null
			if img == null or img.is_empty():
				push_warning("PathTracer: cannot load HDRI '%s'; using black environment." % hdri_path)
				_build_constant(Color(0, 0, 0))
				description = "HDRI load failed"
				return _finish()
			description = "HDRI file " + hdri_path
		_:
			if env == null:
				_build_constant(Color(0, 0, 0))
				description = "no Environment (black)"
				return _finish()
			rotation = Basis.from_euler(env.sky_rotation).inverse()
			var bg := env.background_energy_multiplier
			match env.background_mode:
				Environment.BG_COLOR:
					_build_constant(env.background_color.srgb_to_linear() * bg * scale)
					description = "Environment.background_color"
					return _finish()
				Environment.BG_CLEAR_COLOR:
					_build_constant(RenderingServer.get_default_clear_color().srgb_to_linear() * bg * scale)
					description = "default clear color"
					return _finish()
				Environment.BG_SKY:
					if env.sky == null:
						_build_constant(Color(0, 0, 0))
						description = "BG_SKY without Sky"
						return _finish()
					var sm := env.sky.sky_material
					if sm is PanoramaSkyMaterial and (sm as PanoramaSkyMaterial).panorama != null:
						img = (sm as PanoramaSkyMaterial).panorama.get_image()
						scale *= (sm as PanoramaSkyMaterial).energy_multiplier * bg
						description = "PanoramaSkyMaterial"
					else:
						# Any other sky (ProceduralSkyMaterial, PhysicalSkyMaterial,
						# custom sky shaders): read back the radiance map Godot
						# rendered for this sky. Measured on 4.7.2 with a constant
						# sky of value c and background_energy_multiplier E:
						#   rasterized background      = c * E
						#   sky_bake_panorama(sky, 1)  = c * E   (used here)
						#   environment_bake_panorama  = c * E^2 (E applied twice)
						# The radiance map only exists once the sky has been
						# rendered at least once; until then the bake is black
						# and `pending_bake` asks the caller to retry.
						var w := maxi(max_width, MIN_W)
						img = RenderingServer.sky_bake_panorama(env.sky.get_rid(), 1.0, false, Vector2i(w, w / 2))
						mirror_u = true # copy.glsl writes the panorama with x negated
						baked = true
						description = "baked sky (%s)" % sm.get_class() if sm != null else "baked sky"
				_:
					_build_constant(Color(0, 0, 0))
					description = "unsupported background mode (black)"
					return _finish()
	if img == null or img.is_empty():
		_build_constant(Color(0, 0, 0))
		description += " (image unavailable)"
		return _finish()
	img = img.duplicate() as Image
	if img.is_compressed():
		img.decompress()
	img.clear_mipmaps()
	img.convert(Image.FORMAT_RGBAF)
	if img.get_width() > max_width:
		img.resize(max_width, maxi(max_width / 2, 1), Image.INTERPOLATE_BILINEAR)
	_build_from_image(img, scale)
	var non_black := _finish()
	if baked and not non_black:
		pending_bake = true
	return non_black


func _build_constant(c: Color) -> void:
	width = MIN_W
	height = MIN_H
	radiance.resize(width * height * 4)
	for y in height:
		for x in width:
			var o := (y * width + x) * 4
			radiance[o] = maxf(c.r, 0.0)
			radiance[o + 1] = maxf(c.g, 0.0)
			radiance[o + 2] = maxf(c.b, 0.0)


func _build_from_image(img: Image, scale: float) -> void:
	width = img.get_width()
	height = img.get_height()
	var data := img.get_data().to_float32_array()
	radiance.resize(width * height * 4)
	var n := width * height
	for i in n:
		var o := i * 4
		radiance[o] = maxf(data[o] * scale, 0.0)
		radiance[o + 1] = maxf(data[o + 1] * scale, 0.0)
		radiance[o + 2] = maxf(data[o + 2] * scale, 0.0)


func _finish() -> bool:
	var w := width
	var h := height
	cdf.resize(w * h + h)
	var row_sums := PackedFloat32Array()
	row_sums.resize(h)
	var total := 0.0
	var lum_total := 0.0
	for y in h:
		var sin_t := sin(PI * (y + 0.5) / h)
		var acc := 0.0
		for x in w:
			var o := (y * w + x) * 4
			var lum := 0.2126 * radiance[o] + 0.7152 * radiance[o + 1] + 0.0722 * radiance[o + 2]
			lum_total += lum * sin_t
			var f := lum * sin_t
			radiance[o + 3] = f
			acc += f
			cdf[y * w + x] = acc
		row_sums[y] = acc
		total += acc
		# Normalize the conditional CDF of this row.
		for x in w:
			cdf[y * w + x] = cdf[y * w + x] / acc if acc > 0.0 else float(x + 1) / w
		cdf[y * w + w - 1] = 1.0
	var macc := 0.0
	for y in h:
		macc += row_sums[y]
		cdf[w * h + y] = macc / total if total > 0.0 else float(y + 1) / h
	cdf[w * h + h - 1] = 1.0
	f_average = total / float(w * h)
	# Average radiance luminance over the sphere (solid-angle weighted).
	var sin_sum := 0.0
	for y in h:
		sin_sum += sin(PI * (y + 0.5) / h) * w
	average_luminance = lum_total / maxf(sin_sum, 1e-12)
	return total > 0.0


func radiance_bytes() -> PackedByteArray:
	return radiance.to_byte_array()


func cdf_bytes() -> PackedByteArray:
	return cdf.to_byte_array()
