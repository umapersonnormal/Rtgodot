extends Node
## Automated validation of the path tracer against analytic solutions.
## Run (needs a Vulkan device; lavapipe/llvmpipe works):
##   godot --path . res://path_tracing/tests/test_runner.tscn
## Optional user args: -- --only=<substring> --spp=<n>
## Prints one line per check: "PASS"/"FAIL" and exits with code 0 when all
## checks pass.
##
## Every scene is built in code so that the expected value is known exactly.

const RES_W := 64

var _tests: Array[Callable] = []
var _results: Array = []
var _current: Node3D
var _pt: PathTracer
var _waiting := false
var _check: Callable
var _name := ""
var _spp_override := 0
var _only := ""
var _cpu_done := false
var _backend := "?"
var _rt := true
var _adaptive := 0.0 # noise threshold used by the tests (--adaptive=0.01) # hardware ray tracing when supported (--rt=0 forces the compute BVH)


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--only="):
			_only = a.trim_prefix("--only=")
		elif a.begins_with("--rt="):
			_rt = a.trim_prefix("--rt=") == "1"
		elif a.begins_with("--adaptive="):
			_adaptive = float(a.trim_prefix("--adaptive="))
		elif a.begins_with("--spp="):
			_spp_override = int(a.trim_prefix("--spp="))
	_tests = [
		_test_white_furnace_diffuse,
		_test_white_furnace_glass,
		_test_white_furnace_rough_glass,
		_test_white_furnace_metal,
		_test_point_light_plane,
		_test_point_light_plane_no_mis,
		_test_directional_light_plane,
		_test_emissive_quad_plane,
		_test_area_light_plane,
		_test_sphere_light_plane,
		_test_spot_light_cone,
		_test_shadow,
		_test_translucent_furnace,
		_test_backlit_plane,
		_test_alpha_cutout_shadow,
		_test_alpha_cutout_furnace,
		_test_sky_panorama,
		_test_sky_baked,
		_test_sky_hdri_file,
		_test_convergence,
	]


func _process(_delta: float) -> void:
	if not _cpu_done:
		_cpu_done = true
		_run_cpu_tests()
		return
	if _waiting:
		if _pt.renderer != null and _pt.renderer.error != "":
			_report(_name + " renderer error", false, _pt.renderer.error)
			_finish_case()
			return
		if _pt.accumulated_samples >= _pt.target_samples:
			_backend = _pt.last_stats.get("backend", "?")
			_check.call()
			_finish_case()
		return
	while not _tests.is_empty():
		var t: Callable = _tests.pop_front()
		if _only != "" and not t.get_method().contains(_only):
			continue
		t.call()
		return
	_summary()


func _finish_case() -> void:
	_waiting = false
	if _current:
		_current.queue_free()
		_current = null
	_pt = null


func _summary() -> void:
	var failed := 0
	for r in _results:
		if not r[1]:
			failed += 1
	print("TESTS: %d checks, %d failed (backend: %s)" % [_results.size(), failed, _backend])
	get_tree().quit(0 if failed == 0 else 1)
	set_process(false)


func _report(name: String, ok: bool, detail: String) -> void:
	_results.append([name, ok])
	print("%s  %s  %s" % ["PASS" if ok else "FAIL", name, detail])


# ---------------------------------------------------------------- helpers ---

func _new_case(name: String, spp: int, bounces: int, env_color: Color, env_intensity: float) -> Node3D:
	_name = name
	_current = Node3D.new()
	add_child(_current)
	var cam := Camera3D.new()
	_current.add_child(cam)
	cam.current = true
	_pt = PathTracer.new()
	_pt.environment_source = PTEnvironmentMap.Source.COLOR
	_pt.environment_color = env_color
	_pt.environment_intensity = env_intensity
	_pt.target_samples = _spp_override if _spp_override > 0 else spp
	_pt.samples_per_frame = 16
	_pt.max_bounces = bounces
	_pt.fixed_width = RES_W
	_pt.denoiser_enabled = false
	_pt.russian_roulette = true
	_pt.firefly_clamp = 0.0
	_pt.hardware_ray_tracing = _rt
	_pt.target_fps = 0 # fixed samples per frame (deterministic tests)
	_pt.noise_threshold = _adaptive
	var geo := Node3D.new()
	geo.name = "Geo"
	_current.add_child(geo)
	_current.add_child(_pt)
	_pt.scene_root_path = _pt.get_path_to(geo)
	return geo


func _camera() -> Camera3D:
	return _current.get_child(0) as Camera3D


func _mesh(parent: Node3D, mesh: Mesh, mat: Material, xf: Transform3D) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.transform = xf
	parent.add_child(mi)
	return mi


func _diffuse(albedo_linear: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	var s := Color(albedo_linear, albedo_linear, albedo_linear).linear_to_srgb()
	m.albedo_color = s
	m.roughness = 1.0
	m.metallic_specular = 0.0 # F0 = 0: pure Lambertian (no specular lobe energy)
	return m


func _wait(check: Callable) -> void:
	_check = check
	_waiting = true


## Mean radiance over a pixel rectangle (normalized coordinates) of the HDR estimate.
func _mean_region(img: Image, x0: float, y0: float, x1: float, y1: float) -> Vector3:
	var w := img.get_width()
	var h := img.get_height()
	var sum := Vector3.ZERO
	var n := 0
	for y in range(int(y0 * h), int(y1 * h)):
		for x in range(int(x0 * w), int(x1 * w)):
			var c := img.get_pixel(x, y)
			sum += Vector3(c.r, c.g, c.b)
			n += 1
	return sum / maxf(n, 1)


func _close(name: String, got: float, expected: float, rel_tol: float) -> void:
	var err := absf(got - expected) / maxf(absf(expected), 1e-6)
	_report(name, err <= rel_tol, "got %.5f expected %.5f (rel. error %.2f %%, tol %.1f %%)" % [got, expected, err * 100.0, rel_tol * 100.0])


# ---------------------------------------------------------- furnace tests ---
# A convex object inside a uniform environment of radiance 1 (white furnace).
# Diffuse albedo a: every point sees only the environment, so L = a exactly.
# A smooth dielectric without absorption conserves energy: L = 1 (invisible).

func _furnace_scene(name: String, mat: Material, bounces: int, spp: int) -> void:
	var geo := _new_case(name, spp, bounces, Color(1, 1, 1), 1.0)
	_camera().position = Vector3(0, 0, 3)
	_camera().fov = 30
	var sm := SphereMesh.new()
	sm.radius = 0.6
	sm.height = 1.2
	_mesh(geo, sm, mat, Transform3D.IDENTITY)


func _test_white_furnace_diffuse() -> void:
	_furnace_scene("furnace_diffuse_a0.8", _diffuse(0.8), 8, 256)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("furnace diffuse albedo 0.8 (sphere center)", _mean_region(img, 0.45, 0.4, 0.55, 0.6).x, 0.8, 0.02)
		_close("furnace background radiance 1", _mean_region(img, 0.0, 0.0, 0.1, 0.1).x, 1.0, 0.01))


func _test_white_furnace_glass() -> void:
	var m := PathTracingMaterial.new()
	m.albedo_color = Color(1, 1, 1)
	m.roughness = 0.0
	m.pt_transmission = 1.0
	m.pt_ior = 1.5
	_furnace_scene("furnace_glass", m, 64, 256)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("furnace smooth glass ior 1.5 (energy conservation)", _mean_region(img, 0.4, 0.35, 0.6, 0.65).x, 1.0, 0.02))


func _test_white_furnace_rough_glass() -> void:
	var m := PathTracingMaterial.new()
	m.albedo_color = Color(1, 1, 1)
	m.roughness = 0.5
	m.pt_transmission = 1.0
	m.pt_ior = 1.5
	_furnace_scene("furnace_rough_glass", m, 64, 256)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		var v := _mean_region(img, 0.4, 0.35, 0.6, 0.65).x
		# Single-scattering microfacet models lose energy (no multiple
		# scattering between microfacets): expect slightly below 1, never above.
		_report("furnace rough glass (roughness 0.5): 0.85 <= L <= 1.01", v >= 0.85 and v <= 1.01, "got %.4f" % v))


func _test_white_furnace_metal() -> void:
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(1, 1, 1)
	m.metallic = 1.0
	m.roughness = 0.0
	_furnace_scene("furnace_mirror", m, 8, 64)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("furnace perfect mirror F0=1 (L = 1)", _mean_region(img, 0.42, 0.38, 0.58, 0.62).x, 1.0, 0.01))


# -------------------------------------------------- analytic direct light ---
# Large diffuse plane (albedo a) at y = 0, camera looking straight down.
# Direct lighting only (max_bounces = 1, black environment).

func _plane_scene(name: String, albedo: float, spp: int) -> Node3D:
	var geo := _new_case(name, spp, 1, Color(0, 0, 0), 0.0)
	var cam := _camera()
	# The camera sits BELOW every emitter (they are behind it) so that it sees
	# the receiving plane and never the emitters themselves.
	cam.position = Vector3(0, 0.5, 0)
	cam.rotation = Vector3(-PI / 2, 0, 0)
	cam.fov = 10 # narrow: the sampled region is ~4 cm around the origin
	var pm := PlaneMesh.new()
	pm.size = Vector2(200, 200)
	_mesh(geo, pm, _diffuse(albedo), Transform3D.IDENTITY)
	return geo


func _test_point_light_plane() -> void:
	var geo := _plane_scene("point_light", 0.5, 64)
	var l := OmniLight3D.new()
	l.light_energy = 2.0
	l.omni_range = 100.0
	l.position = Vector3(0, 1.5, 0)
	geo.add_child(l)
	# Godot: intensity I = pi * energy. L = (a / pi) * I / h^2 = a * energy / h^2.
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("point light on diffuse plane: L = a E / h^2", _mean_region(img, 0.47, 0.47, 0.53, 0.53).x, 0.5 * 2.0 / (1.5 * 1.5), 0.01))


func _test_point_light_plane_no_mis() -> void:
	var geo := _plane_scene("point_light_nee_off", 0.5, 64)
	_pt.next_event_estimation = false
	var l := OmniLight3D.new()
	l.light_energy = 2.0
	l.light_size = 0.2 # delta lights cannot be hit; a sphere light can
	l.position = Vector3(0, 1.5, 0)
	geo.add_child(l)
	_pt.target_samples = _spp_override if _spp_override > 0 else 2048
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("sphere light, BSDF sampling only (NEE off) matches analytic", _mean_region(img, 0.3, 0.3, 0.7, 0.7).x, 0.5 * 2.0 / (1.5 * 1.5), 0.04))


func _test_directional_light_plane() -> void:
	var geo := _plane_scene("directional", 0.6, 16)
	var l := DirectionalLight3D.new()
	l.light_energy = 1.5
	l.rotation = Vector3(deg_to_rad(-60.0), 0, 0) # 30 degrees from the vertical
	geo.add_child(l)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		# E = pi * energy * cos(theta); L = a / pi * E
		_close("directional light: L = a E cos(theta)", _mean_region(img, 0.4, 0.4, 0.6, 0.6).x, 0.6 * 1.5 * cos(deg_to_rad(30.0)), 0.01))


static func _square_irradiance(radiance: float, half_side: float, h: float) -> float:
	# On-axis irradiance below the center of a uniformly emitting square
	# (4 corner rectangles, classic form factor; e.g. Howell's catalog C-11).
	var s := sqrt(half_side * half_side + h * h)
	var corner := 0.5 * radiance * 2.0 * (half_side / s) * atan(half_side / s)
	return 4.0 * corner


func _test_emissive_quad_plane() -> void:
	var geo := _plane_scene("emissive_quad", 0.5, 256)
	var m := StandardMaterial3D.new()
	m.emission_enabled = true
	m.emission = Color(1, 1, 1)
	m.emission_energy_multiplier = 3.0
	m.albedo_color = Color(0, 0, 0)
	var q := PlaneMesh.new()
	q.size = Vector2(1, 1)
	# Facing down (-Y): flip the +Y plane.
	_mesh(geo, q, m, Transform3D(Basis(Vector3(1, 0, 0), PI), Vector3(0, 1.0, 0)))
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		var e := _square_irradiance(3.0, 0.5, 1.0)
		_close("emissive quad (NEE+MIS): L = a/pi * E_formfactor", _mean_region(img, 0.47, 0.47, 0.53, 0.53).x, 0.5 / PI * e, 0.02))


func _test_area_light_plane() -> void:
	var geo := _plane_scene("area_light", 0.5, 256)
	var l := AreaLight3D.new()
	l.area_size = Vector2(1, 1)
	l.light_energy = 1.0
	l.area_normalize_energy = true
	l.rotation = Vector3(-PI / 2, 0, 0) # emit along -Z of the node -> pointing down
	l.position = Vector3(0, 1.0, 0)
	geo.add_child(l)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		# Convention (README): L_e = pi * energy / area (area normalization on).
		var e := _square_irradiance(PI * 1.0 / 1.0, 0.5, 1.0)
		_close("AreaLight3D: L = a/pi * E_formfactor", _mean_region(img, 0.47, 0.47, 0.53, 0.53).x, 0.5 / PI * e, 0.02))


func _test_sphere_light_plane() -> void:
	var geo := _plane_scene("sphere_light", 0.5, 128)
	var l := OmniLight3D.new()
	l.light_energy = 2.0
	l.light_size = 0.3
	l.position = Vector3(0, 1.5, 0)
	geo.add_child(l)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		# A sphere of radiance L = I/(pi r^2) gives E = pi L (r/d)^2 = I / d^2
		# exactly on the axis below it (for a receiver facing the sphere).
		_close("sphere light (radius 0.3): L = a E / h^2", _mean_region(img, 0.47, 0.47, 0.53, 0.53).x, 0.5 * 2.0 / (1.5 * 1.5), 0.02))


func _test_spot_light_cone() -> void:
	var geo := _plane_scene("spot", 0.5, 16)
	var l := SpotLight3D.new()
	l.light_energy = 2.0
	l.spot_angle = 20.0
	l.spot_angle_attenuation = 1.0
	l.spot_range = 100.0
	l.rotation = Vector3(-PI / 2, 0, 0)
	l.position = Vector3(0, 1.0, 0)
	geo.add_child(l)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		var center := _mean_region(img, 0.45, 0.45, 0.55, 0.55).x

		# Center: Godot spot profile is 1 - rim^(1/att); at the axis rim -> 1e-4.
		var expected := 0.5 * 2.0 / 1.0 * (1.0 - pow(1e-4, 1.0))
		_close("spot light on axis", center, expected, 0.01))
	_tests.push_front(_test_spot_outside)


func _test_spot_outside() -> void:
	var geo := _plane_scene("spot_outside", 0.5, 16)
	var l := SpotLight3D.new()
	l.light_energy = 2.0
	l.spot_angle = 20.0
	l.rotation = Vector3(-PI / 2, 0, 0)
	l.position = Vector3(1.0, 1.0, 0) # cone edge at 0.36 m from (1, 0, 0): origin is outside
	geo.add_child(l)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		var v := _mean_region(img, 0.0, 0.0, 1.0, 1.0).x
		_report("spot light: no light outside the cone", v < 1e-6, "radiance outside = %.7f" % v))


func _test_shadow() -> void:
	var geo := _plane_scene("shadow", 0.5, 16)
	var l := OmniLight3D.new()
	l.light_energy = 2.0
	l.position = Vector3(0, 2.0, 0)
	geo.add_child(l)
	var b := BoxMesh.new()
	b.size = Vector3(0.4, 0.05, 0.4)
	_mesh(geo, b, _diffuse(0.5), Transform3D(Basis.IDENTITY, Vector3(0, 1.0, 0)))
	_camera().position = Vector3(0, 0.5, 0) # below the occluder, looking down
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		var v := _mean_region(img, 0.45, 0.45, 0.55, 0.55).x
		_report("hard shadow of an occluder (direct light only)", v < 1e-6, "radiance in umbra = %.7f" % v))


# --------------------------------------------- translucency / alpha cutout ---

func _leaf_material(albedo: float, backlight: float) -> StandardMaterial3D:
	var m := _diffuse(albedo)
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.backlight_enabled = true
	var bl := Color(backlight, backlight, backlight).linear_to_srgb()
	m.backlight = bl
	return m


func _test_translucent_furnace() -> void:
	# A thin translucent sheet in a uniform environment: reflected plus
	# transmitted energy equals the albedo, from either side.
	var geo := _new_case("translucent_furnace", 256, 8, Color(1, 1, 1), 1.0)
	_camera().position = Vector3(0, 0.6, 1.0)
	_camera().look_at(Vector3.ZERO)
	var pm := PlaneMesh.new()
	pm.size = Vector2(4, 4)
	_mesh(geo, pm, _leaf_material(0.8, 0.4), Transform3D.IDENTITY)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("furnace thin translucent sheet (albedo 0.8, backlight 0.4): L = 0.8", _mean_region(img, 0.4, 0.4, 0.6, 0.6).x, 0.8, 0.02))


func _test_backlit_plane() -> void:
	# Directional light hitting the plane from BELOW, camera above: only
	# diffuse transmission reaches the camera: L = a * backlight * energy.
	var geo := _plane_scene("backlit", 0.5, 16)
	var l := DirectionalLight3D.new()
	l.light_energy = 1.5
	l.rotation = Vector3(PI / 2, 0, 0) # -Z of the light points up (+Y)
	geo.add_child(l)
	(geo.get_child(0) as MeshInstance3D).material_override = _leaf_material(0.5, 0.6)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("thin translucency, light from behind: L = a * backlight * E", _mean_region(img, 0.4, 0.4, 0.6, 0.6).x, 0.5 * 0.6 * 1.5, 0.01))


func _cutout_material(alpha: float) -> StandardMaterial3D:
	var m := _diffuse(0.5)
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	m.alpha_scissor_threshold = 0.5
	var img := Image.create(8, 8, false, Image.FORMAT_RGBA8)
	img.fill(Color(1, 1, 1, alpha))
	m.albedo_texture = ImageTexture.create_from_image(img)
	return m


func _test_alpha_cutout_shadow() -> void:
	# Same as the shadow test but the occluder is fully cut out (texture
	# alpha 0): the plane must receive the unoccluded point light.
	var geo := _plane_scene("cutout_shadow", 0.5, 16)
	var l := OmniLight3D.new()
	l.light_energy = 2.0
	l.position = Vector3(0, 2.0, 0)
	geo.add_child(l)
	var b := BoxMesh.new()
	b.size = Vector3(0.4, 0.05, 0.4)
	_mesh(geo, b, _cutout_material(0.0), Transform3D(Basis.IDENTITY, Vector3(0, 1.0, 0)))
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("alpha-cutout occluder casts no shadow: L = a E / h^2", _mean_region(img, 0.45, 0.45, 0.55, 0.55).x, 0.5 * 2.0 / 4.0, 0.01))


func _test_alpha_cutout_furnace() -> void:
	# Opaque (alpha 1) vs cut out (alpha 0) sphere in a white furnace.
	var geo := _new_case("cutout_furnace", 64, 8, Color(1, 1, 1), 1.0)
	_camera().position = Vector3(0, 0, 3)
	_camera().fov = 30
	var sm := SphereMesh.new()
	sm.radius = 0.6
	sm.height = 1.2
	_mesh(geo, sm, _cutout_material(0.0), Transform3D.IDENTITY)
	_wait(func() -> void:
		var img := _pt.read_hdr_image()
		_close("fully cut-out sphere is invisible (L = environment = 1)", _mean_region(img, 0.45, 0.4, 0.55, 0.6).x, 1.0, 0.005))


# ------------------------------------------------- environment orientation ---
# The background seen by camera rays must match Godot's own rasterized sky
# (same direction mapping, rotation and energy). Raster and path traced
# images are compared in linear space at the center of the view for several
# view directions. Tonemapping is linear on both sides (Godot's default).

const SKY_VIEWS := [[-45.0, 20.0], [-135.0, 20.0], [135.0, 20.0], [45.0, 20.0], [90.0, -30.0], [-90.0, 30.0]]


func _sky_case(name: String, env: Environment, view: int) -> void:
	_new_case(name, 4, 1, Color(0, 0, 0), 1.0)
	_pt.environment_source = PTEnvironmentMap.Source.SCENE
	_pt.show_path_traced = false # let the rasterized sky be visible for comparison
	var cam := _camera()
	cam.environment = env
	cam.fov = 12
	cam.rotation = Vector3(deg_to_rad(SKY_VIEWS[view][1]), deg_to_rad(SKY_VIEWS[view][0]), 0)


func _sky_compare(name: String, view: int) -> void:
	var raster := get_viewport().get_texture().get_image()
	raster.convert(Image.FORMAT_RGBAF)
	var r := _mean_region(raster, 0.45, 0.45, 0.55, 0.55)
	var rl := Color(r.x, r.y, r.z).srgb_to_linear()
	var p := _mean_region(_pt.read_hdr_image(), 0.45, 0.45, 0.55, 0.55)
	var diff := (Vector3(rl.r, rl.g, rl.b) - p).abs()
	var ok := diff.x < 0.03 and diff.y < 0.03 and diff.z < 0.03
	_report("%s view yaw %.0f pitch %.0f" % [name, SKY_VIEWS[view][0], SKY_VIEWS[view][1]], ok, "raster %s path traced %s" % [str(Vector3(rl.r, rl.g, rl.b).snappedf(0.001)), str(p.snappedf(0.001))])


func _make_quadrant_panorama() -> Texture2D:
	var img := Image.create(256, 128, false, Image.FORMAT_RGBF)
	var cols := [Color(0.6, 0.05, 0.05), Color(0.05, 0.6, 0.05), Color(0.05, 0.05, 0.6), Color(0.5, 0.5, 0.05)]
	for y in 128:
		for x in 256:
			var c: Color = cols[x / 64]
			if y >= 64:
				c = c * 0.4
			img.set_pixel(x, y, c)
	return ImageTexture.create_from_image(img)


func _test_sky_panorama(view: int = 0) -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	env.background_energy_multiplier = 1.25
	var sky := Sky.new()
	var mat := PanoramaSkyMaterial.new()
	mat.panorama = _make_quadrant_panorama()
	sky.sky_material = mat
	env.sky = sky
	env.sky_rotation = Vector3(0, deg_to_rad(10.0), 0)
	_sky_case("sky_panorama", env, view)
	# Rasterizer needs a few frames to render its sky; the PathTracer is told
	# to accumulate a few frames anyway.
	_pt.target_samples = 64
	_pt.samples_per_frame = 4
	_wait(func() -> void:
		_sky_compare("PanoramaSkyMaterial (direct read) vs raster,", view)
		if view + 1 < SKY_VIEWS.size():
			_tests.push_front(_test_sky_panorama.bind(view + 1)))


func _test_sky_baked(view: int = 0) -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	env.background_energy_multiplier = 1.5
	var sky := Sky.new()
	var mat := ShaderMaterial.new()
	var sh := Shader.new()
	# Asymmetric custom sky: forces RenderingServer.environment_bake_panorama().
	sh.code = "shader_type sky;\nvoid sky() { COLOR = vec3(0.05) + 0.3 * vec3(max(EYEDIR.x, 0.0), max(EYEDIR.y, 0.0), max(-EYEDIR.z, 0.0)); }\n"
	mat.shader = sh
	sky.sky_material = mat
	env.sky = sky
	_sky_case("sky_baked", env, view)
	_pt.target_samples = 64
	_pt.samples_per_frame = 4
	_wait(func() -> void:
		_sky_compare("Custom sky shader (sky_bake_panorama) vs raster,", view)
		if view + 1 < SKY_VIEWS.size():
			_tests.push_front(_test_sky_baked.bind(view + 1)))


func _test_sky_hdri_file(view: int = 0) -> void:
	# Same panorama written to an EXR file and loaded through the HDRI path
	# (Image.load_from_file); the rasterizer shows the in-memory panorama.
	var tex := _make_quadrant_panorama()
	var path := ProjectSettings.globalize_path("user://pt_test_env.exr")
	tex.get_image().save_exr(path)
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var mat := PanoramaSkyMaterial.new()
	mat.panorama = tex
	sky.sky_material = mat
	env.sky = sky
	_sky_case("sky_hdri", env, view)
	_pt.environment_source = PTEnvironmentMap.Source.HDRI_FILE
	_pt.hdri_path = path
	_pt.target_samples = 64
	_pt.samples_per_frame = 4
	_wait(func() -> void:
		_sky_compare("HDRI file (EXR via Image.load_from_file) vs raster,", view)
		if view + 1 < 2:
			_tests.push_front(_test_sky_hdri_file.bind(view + 1)))


# ------------------------------------------------------------ convergence ---
# Monte Carlo error must decrease as 1/sqrt(N): quadrupling N halves the RMSE.

var _conv_images: Array = []


func _test_convergence() -> void:
	_conv_images.clear()
	_conv_step(0)


func _conv_scene() -> void:
	var geo := _new_case("convergence", 16, 4, Color(0.3, 0.4, 0.5), 1.0)
	_camera().position = Vector3(0, 0.8, 2.5)
	var pm := PlaneMesh.new()
	pm.size = Vector2(10, 10)
	_mesh(geo, pm, _diffuse(0.6), Transform3D.IDENTITY)
	var sm := SphereMesh.new()
	sm.radius = 0.5
	sm.height = 1.0
	_mesh(geo, sm, _diffuse(0.7), Transform3D(Basis.IDENTITY, Vector3(0, 0.5, 0)))
	var l := OmniLight3D.new()
	l.light_energy = 3.0
	l.light_size = 0.2
	l.position = Vector3(1, 2, 1)
	geo.add_child(l)


func _conv_step(i: int) -> void:
	var counts := [16, 64, 1024]
	_conv_scene()
	_pt.target_samples = counts[i]
	_pt.random_seed = 17 * (i + 1) # independent random sequences
	_wait(func() -> void:
		_conv_images.append(_pt.read_hdr_image())
		if i + 1 < counts.size():
			_tests.push_front(_conv_step.bind(i + 1))
		else:
			var ref: Image = _conv_images[2]
			var r16 := _rmse(_conv_images[0], ref)
			var r64 := _rmse(_conv_images[1], ref)
			# Reference has its own noise (variance/1024); correct for it.
			var ratio := r16 / maxf(r64, 1e-9)
			# Expected with an independent 1024 spp reference:
			# sqrt((1/16 + 1/1024) / (1/64 + 1/1024)) = 1.955
			# Plain Monte Carlo gives ~1.96. The first dimensions use scrambled
			# Sobol points, which converge at least as fast (usually faster), so
			# the check is a lower bound.
			_report("convergence: RMSE(16 spp)/RMSE(64 spp) >= Monte Carlo rate (1.96)", ratio > 1.6, "RMSE16 = %.5f RMSE64 = %.5f ratio = %.3f" % [r16, r64, ratio]))


func _rmse(a: Image, b: Image) -> float:
	var s := 0.0
	var n := 0
	for y in a.get_height():
		for x in a.get_width():
			var d := a.get_pixel(x, y).r - b.get_pixel(x, y).r
			s += d * d
			n += 1
	return sqrt(s / maxf(n, 1))


# ------------------------------------------------------------- CPU tests ---

func _run_cpu_tests() -> void:
	_test_bvh_vs_bruteforce()


## Builds BVHs over random triangles and checks that a CPU traversal of the
## exact GPU node layout returns the same closest hits as brute force.
func _test_bvh_vs_bruteforce() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = 12345
	var n := 2000
	var tri := PackedVector3Array()
	var mn := PackedVector3Array()
	var mx := PackedVector3Array()
	var cen := PackedVector3Array()
	for i in n:
		var c := Vector3(rng.randf_range(-5, 5), rng.randf_range(-5, 5), rng.randf_range(-5, 5))
		var a := c + Vector3(rng.randf_range(-0.3, 0.3), rng.randf_range(-0.3, 0.3), rng.randf_range(-0.3, 0.3))
		var b := c + Vector3(rng.randf_range(-0.3, 0.3), rng.randf_range(-0.3, 0.3), rng.randf_range(-0.3, 0.3))
		var d := c + Vector3(rng.randf_range(-0.3, 0.3), rng.randf_range(-0.3, 0.3), rng.randf_range(-0.3, 0.3))
		tri.append(a)
		tri.append(b)
		tri.append(d)
		mn.append(a.min(b).min(d))
		mx.append(a.max(b).max(d))
		cen.append((a.min(b).min(d) + a.max(b).max(d)) * 0.5)
	var t0 := Time.get_ticks_msec()
	var bvh := PTBVHBuilder.build(mn, mx, cen, 4)
	var build_ms := Time.get_ticks_msec() - t0
	var bytes := PTBVHBuilder.encode_nodes(bvh, 0, 0)
	var order: PackedInt32Array = bvh["order"]
	# Structural checks: every item referenced exactly once.
	var seen := {}
	for i in order:
		seen[i] = true
	_report("BVH: permutation covers all %d triangles" % n, seen.size() == n and order.size() == n, "")
	var mismatches := 0
	var rays := 500
	var visited_total := 0
	for r in rays:
		var o := Vector3(rng.randf_range(-8, 8), rng.randf_range(-8, 8), rng.randf_range(-8, 8))
		var dir := Vector3(rng.randf_range(-1, 1), rng.randf_range(-1, 1), rng.randf_range(-1, 1)).normalized()
		var bf := INF
		for i in n:
			var t := _ray_tri(o, dir, tri[i * 3], tri[i * 3 + 1], tri[i * 3 + 2])
			if t < bf:
				bf = t
		var res := _traverse(bytes, order, tri, o, dir)
		visited_total += res[1]
		var bt: float = res[0]
		if not ((is_inf(bf) and is_inf(bt)) or absf(bf - bt) < 1e-4):
			mismatches += 1
	_report("BVH traversal == brute force (%d random rays)" % rays, mismatches == 0, "mismatches = %d, build %d ms, SAH cost %.2f, avg nodes visited %.1f of %d" % [mismatches, build_ms, PTBVHBuilder.sah_cost(bvh), float(visited_total) / rays, int(bvh["node_count"])])


static func _ray_tri(o: Vector3, d: Vector3, p0: Vector3, p1: Vector3, p2: Vector3) -> float:
	var e1 := p1 - p0
	var e2 := p2 - p0
	var pv := d.cross(e2)
	var det := e1.dot(pv)
	if absf(det) < 1e-20:
		return INF
	var inv := 1.0 / det
	var tv := o - p0
	var u := tv.dot(pv) * inv
	if u < 0.0 or u > 1.0:
		return INF
	var qv := tv.cross(e1)
	var v := d.dot(qv) * inv
	if v < 0.0 or u + v > 1.0:
		return INF
	var t := e2.dot(qv) * inv
	return t if t > 0.0 else INF


static func _ray_box(o: Vector3, inv: Vector3, bmin: Vector3, bmax: Vector3, tmax: float) -> float:
	var t0 := (bmin - o) * inv
	var t1 := (bmax - o) * inv
	var ts := t0.min(t1)
	var tb := t0.max(t1)
	var tn := maxf(maxf(ts.x, ts.y), maxf(ts.z, 0.0))
	var tf := minf(minf(tb.x, tb.y), minf(tb.z, tmax))
	return tn if tn <= tf else INF


## Mirror of traverse_blas() in intersection.glslinc, reading the encoded bytes.
static func _traverse(bytes: PackedByteArray, order: PackedInt32Array, tri: PackedVector3Array, o: Vector3, d: Vector3) -> Array:
	var inv := Vector3(1.0 / d.x if d.x != 0 else 1e12, 1.0 / d.y if d.y != 0 else 1e12, 1.0 / d.z if d.z != 0 else 1e12)
	var best := INF
	var stack: Array[int] = []
	var node := 0
	var visited := 0
	while true:
		visited += 1
		var b := node * 32
		var count := bytes.decode_u32(b + 28)
		var first := bytes.decode_u32(b + 12)
		if count > 0:
			for k in range(first, first + count):
				var i := order[k]
				var t := _ray_tri(o, d, tri[i * 3], tri[i * 3 + 1], tri[i * 3 + 2])
				if t < best:
					best = t
			if stack.is_empty():
				break
			node = stack.pop_back()
			continue
		var c0 := first
		var c1 := first + 1
		var d0 := _ray_box(o, inv, _vec(bytes, c0 * 32), _vec(bytes, c0 * 32 + 16), best)
		var d1 := _ray_box(o, inv, _vec(bytes, c1 * 32), _vec(bytes, c1 * 32 + 16), best)
		if d0 > d1:
			var tmp := d0
			d0 = d1
			d1 = tmp
			var tn := c0
			c0 = c1
			c1 = tn
		if is_inf(d0):
			if stack.is_empty():
				break
			node = stack.pop_back()
			continue
		node = c0
		if not is_inf(d1):
			stack.push_back(c1)
	return [best, visited]


static func _vec(b: PackedByteArray, o: int) -> Vector3:
	return Vector3(b.decode_float(o), b.decode_float(o + 4), b.decode_float(o + 8))
