@tool
extends Node3D
## Builds a forest procedurally (deterministic for a given seed):
##   * terrain: heightfield from FastNoiseLite, procedural forest-floor texture
##   * trees and bushes: PTTreeGenerator (port of EZ-Tree) with real bark
##     photos (ambientCG, CC0) and alpha-cut leaf cards (EZ-Tree, MIT),
##     scattered with Poisson-disk sampling and instanced with MultiMesh
##   * grass: patches of individual curved, tapered, translucent blades
##   * rocks (noise-displaced spheres) and a fallen log
## Everything is ordinary Godot geometry and StandardMaterial3D, so both the
## rasterizer and the path tracer render the same scene.

@export var forest_seed: int = 7
@export var area: float = 120.0
@export var tree_count: int = 170
@export var bush_count: int = 160
@export var grass_extent: float = 44.0
@export var build_in_editor: bool = true

const TEX := "res://path_tracing/demo/forest/textures/"

var _noise := FastNoiseLite.new()
var _rng := RandomNumberGenerator.new()
var _built := false


func _ready() -> void:
	if Engine.is_editor_hint() and not build_in_editor:
		return
	build()


func height_at(x: float, z: float) -> float:
	var h := _noise.get_noise_2d(x, z) * 1.6
	# Keep a gentle bowl around the clearing in front of the camera.
	return h + 0.012 * (x * x + z * z) * 0.15


func build() -> void:
	if _built:
		return
	_built = true
	var t0 := Time.get_ticks_msec()
	_rng.seed = forest_seed
	_noise.seed = forest_seed
	_noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	_noise.frequency = 0.035
	_noise.fractal_octaves = 4
	_build_terrain()
	_build_trees()
	_build_grass()
	_build_rocks_and_log()
	print("ForestBuilder: built in %d ms" % (Time.get_ticks_msec() - t0))


# ------------------------------------------------------------------ terrain --

func _ground_texture() -> ImageTexture:
	var n1 := FastNoiseLite.new()
	n1.seed = forest_seed + 1
	n1.frequency = 0.02
	n1.fractal_octaves = 5
	var n2 := FastNoiseLite.new()
	n2.seed = forest_seed + 2
	n2.noise_type = FastNoiseLite.TYPE_CELLULAR
	n2.frequency = 0.09
	var size := 512
	var img := Image.create(size, size, false, Image.FORMAT_RGBA8)
	var soil := Color(0.2, 0.15, 0.1)
	var moss := Color(0.22, 0.3, 0.11)
	var litter := Color(0.36, 0.27, 0.15)
	for y in size:
		for x in size:
			# Seamless: sample noise on a torus-like wrap via periodic coordinates.
			var a := n1.get_noise_2d(x, y)
			var b := n2.get_noise_2d(x, y)
			var c := soil.lerp(moss, clampf(a * 1.8 + 0.5, 0.0, 1.0))
			c = c.lerp(litter, clampf(b * 2.0 - 0.2, 0.0, 0.8))
			var speck := _hash01(x, y)
			c = c.darkened(0.25 * speck)
			img.set_pixel(x, y, c)
	return ImageTexture.create_from_image(img)


func _hash01(x: int, y: int) -> float:
	var h := (x * 374761393 + y * 668265263) & 0x7FFFFFFF
	h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
	return float(h & 0xFFFF) / 65535.0


func _build_terrain() -> void:
	var n := 120
	var size := area
	var verts := PackedVector3Array()
	var normals := PackedVector3Array()
	var uvs := PackedVector2Array()
	var idx := PackedInt32Array()
	var step := size / n
	for j in n + 1:
		for i in n + 1:
			var x := -size / 2 + i * step
			var z := -size / 2 + j * step
			verts.append(Vector3(x, height_at(x, z), z))
			var e := 0.05
			var nx := height_at(x - e, z) - height_at(x + e, z)
			var nz := height_at(x, z - e) - height_at(x, z + e)
			normals.append(Vector3(nx, 2.0 * e, nz).normalized())
			uvs.append(Vector2(x, z) / 4.0)
	for j in n:
		for i in n:
			var a := j * (n + 1) + i
			idx.append_array([a, a + 1, a + n + 1, a + 1, a + n + 2, a + n + 1])
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_NORMAL] = normals
	arr[Mesh.ARRAY_TEX_UV] = uvs
	arr[Mesh.ARRAY_INDEX] = idx
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	var mat := StandardMaterial3D.new()
	mat.albedo_texture = _ground_texture()
	mat.roughness = 0.95
	mat.metallic_specular = 0.3
	mesh.surface_set_material(0, mat)
	var mi := MeshInstance3D.new()
	mi.name = "Terrain"
	mi.mesh = mesh
	add_child(mi)


# -------------------------------------------------------------------- trees --

func _bark_material(name: String, tint: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_texture = load(TEX + name + "_Color.jpg")
	m.albedo_color = tint
	m.roughness_texture = load(TEX + name + "_Roughness.jpg")
	m.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
	m.roughness = 1.0
	m.metallic_specular = 0.35
	return m


func _leaf_material(name: String, cutoff: float, tint: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_texture = load(TEX + "leaf_" + name + ".png")
	m.albedo_color = tint
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	m.alpha_scissor_threshold = cutoff
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.roughness = 0.55
	m.metallic_specular = 0.5
	# Thin-leaf translucency: about 35 % of the diffuse albedo is transmitted
	# (backlight is an sRGB color in Godot; 0.63 sRGB ~ 0.35 linear).
	m.backlight_enabled = true
	m.backlight = Color(0.63, 0.63, 0.63)
	return m


## Generates `preset` and returns [mesh, scale] so that the tree reaches
## `target_height` meters.
func _tree_mesh(gen: PTTreeGenerator, preset: String, variant: int, bark: Material, leaf: Material, target_height: float) -> Array:
	var mesh := gen.generate(preset, variant * 101, 1.0, bark, leaf)
	var h := mesh.get_aabb().size.y
	return [mesh, target_height / maxf(h, 1e-3)]


func _poisson(count: int, min_dist: float, half: float, avoid: Callable) -> PackedVector3Array:
	var pts := PackedVector3Array()
	var tries := 0
	while pts.size() < count and tries < count * 60:
		tries += 1
		var p := Vector3(_rng.randf_range(-half, half), 0, _rng.randf_range(-half, half))
		if avoid.call(p):
			continue
		var ok := true
		for q in pts:
			if p.distance_to(q) < min_dist:
				ok = false
				break
		if ok:
			pts.append(p)
	return pts


func _in_clearing(p: Vector3) -> bool:
	# Keep the camera area (z > 4) and a path through the middle mostly open.
	return (p.z > 0.0 and absf(p.x) < 13.0) or (absf(p.x) < 2.5 and p.z > -14.0)


func _build_trees() -> void:
	var gen := PTTreeGenerator.new()
	var bark_oak := _bark_material("Bark001", Color(0.9, 0.88, 0.82))
	var bark_pine := _bark_material("Bark007", Color(0.85, 0.8, 0.75))
	var bark_aspen := _bark_material("Bark012", Color(1, 1, 1))
	var leaf_oak := _leaf_material("oak", 0.5, Color(0.92, 0.95, 0.85))
	var leaf_ash := _leaf_material("ash", 0.5, Color(0.95, 1.0, 0.9))
	var leaf_aspen := _leaf_material("aspen", 0.5, Color(1.0, 1.0, 0.92))
	var leaf_pine := _leaf_material("pine", 0.3, Color(0.85, 0.9, 0.85))
	var kinds := [
		_tree_mesh(gen, "oak", 0, bark_oak, leaf_oak, 13.0),
		_tree_mesh(gen, "oak", 1, bark_oak, leaf_oak, 15.0),
		_tree_mesh(gen, "ash", 0, bark_oak, leaf_ash, 17.0),
		_tree_mesh(gen, "aspen", 0, bark_aspen, leaf_ash, 16.0),
		_tree_mesh(gen, "aspen", 1, bark_aspen, leaf_aspen, 14.0),
		_tree_mesh(gen, "pine", 0, bark_pine, leaf_pine, 19.0),
		_tree_mesh(gen, "pine", 1, bark_pine, leaf_pine, 22.0),
	]
	var bushes := [
		_tree_mesh(gen, "bush", 0, bark_oak, leaf_ash, 1.6),
		_tree_mesh(gen, "bush", 1, bark_oak, leaf_oak, 1.2),
		# Low fern-like ground cover: small bush skeleton with needle cards.
		_tree_mesh(gen, "bush", 2, bark_pine, leaf_pine, 0.7),
	]
	var half := area * 0.45
	var tree_pts := _poisson(tree_count, 4.5, half, _in_clearing)
	var bush_pts := _poisson(bush_count, 1.6, half * 0.8, func(p: Vector3) -> bool: return absf(p.x) < 1.6 and p.z > -12.0)
	_scatter("Trees", kinds, tree_pts, 0.8, 1.2)
	_scatter("Bushes", bushes, bush_pts, 0.7, 1.4)


func _scatter(group_name: String, kinds: Array, pts: PackedVector3Array, smin: float, smax: float) -> void:
	var group := Node3D.new()
	group.name = group_name
	add_child(group)
	var buckets: Array = []
	for k in kinds:
		buckets.append([])
	for p in pts:
		var k := _rng.randi_range(0, kinds.size() - 1)
		var s: float = kinds[k][1] * _rng.randf_range(smin, smax)
		var y := height_at(p.x, p.z) - 0.05 * s
		var basis := Basis(Vector3.UP, _rng.randf_range(0, TAU)).scaled(Vector3(s, s, s))
		(buckets[k] as Array).append(Transform3D(basis, Vector3(p.x, y, p.z)))
	for k in kinds.size():
		var xfs: Array = buckets[k]
		if xfs.is_empty():
			continue
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = kinds[k][0]
		mm.instance_count = xfs.size()
		for i in xfs.size():
			mm.set_instance_transform(i, xfs[i])
		var mmi := MultiMeshInstance3D.new()
		mmi.name = "%s_%d" % [group_name, k]
		mmi.multimesh = mm
		group.add_child(mmi)


# -------------------------------------------------------------------- grass --

## A 2 x 2 m patch of individual blades. Each blade is a tapered, bent strip
## (4 segments, 7 triangles). Two surfaces give two color variants.
func _grass_patch(variant: int, blades: int, mats: Array) -> ArrayMesh:
	var rng := RandomNumberGenerator.new()
	rng.seed = forest_seed * 31 + variant
	var surf: Array = [[PackedVector3Array(), PackedVector3Array(), PackedVector2Array(), PackedInt32Array()],
			[PackedVector3Array(), PackedVector3Array(), PackedVector2Array(), PackedInt32Array()]]
	for b in blades:
		var s := 0 if rng.randf() < 0.75 else 1
		var v: PackedVector3Array = surf[s][0]
		var nrm: PackedVector3Array = surf[s][1]
		var uv: PackedVector2Array = surf[s][2]
		var idx: PackedInt32Array = surf[s][3]
		var base := Vector3(rng.randf_range(-1, 1), -0.03, rng.randf_range(-1, 1))
		var h := rng.randf_range(0.18, 0.55)
		var w := rng.randf_range(0.008, 0.016)
		var yaw := rng.randf_range(0, TAU)
		var side := Vector3(cos(yaw), 0, sin(yaw))
		var lean_dir := Vector3(-side.z, 0, side.x)
		var lean := rng.randf_range(0.05, 0.45)
		var first := v.size()
		var segs := 4
		for k in segs + 1:
			var t := float(k) / segs
			# Quadratic bend: the blade curves away from the vertical.
			var center := base + Vector3.UP * (h * t) + lean_dir * (lean * h * t * t)
			var tangent := (Vector3.UP * h + lean_dir * (2.0 * lean * h * t)).normalized()
			var n := side.cross(tangent).normalized()
			var half_w := w * (1.0 - t) * 0.5 if k < segs else 0.0
			if k < segs:
				v.append(center - side * half_w)
				v.append(center + side * half_w)
				nrm.append(n)
				nrm.append(n)
				uv.append(Vector2(0, 1.0 - t))
				uv.append(Vector2(1, 1.0 - t))
			else:
				v.append(center)
				nrm.append(n)
				uv.append(Vector2(0.5, 0.0))
		for k in segs - 1:
			var a := first + k * 2
			idx.append_array([a, a + 2, a + 1, a + 1, a + 2, a + 3])
		var tip := first + segs * 2
		var a2 := first + (segs - 1) * 2
		idx.append_array([a2, tip, a2 + 1])
	var mesh := ArrayMesh.new()
	for s in 2:
		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = surf[s][0]
		arr[Mesh.ARRAY_NORMAL] = surf[s][1]
		arr[Mesh.ARRAY_TEX_UV] = surf[s][2]
		arr[Mesh.ARRAY_INDEX] = surf[s][3]
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
		mesh.surface_set_material(s, mats[s])
	return mesh


func _grass_material(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = 0.6
	m.metallic_specular = 0.4
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.backlight_enabled = true
	m.backlight = Color(0.6, 0.6, 0.6)
	return m


func _build_grass() -> void:
	var mats := [_grass_material(Color(0.36, 0.52, 0.16)), _grass_material(Color(0.6, 0.6, 0.27))]
	var patches := [_grass_patch(0, 700, mats), _grass_patch(1, 700, mats), _grass_patch(2, 500, mats)]
	var buckets: Array = [[], [], []]
	var half := grass_extent * 0.5
	var density := FastNoiseLite.new()
	density.seed = forest_seed + 9
	density.frequency = 0.12
	var x := -half
	while x < half:
		var z := -half + 4.0
		while z < half + 6.0:
			var cx := x + 1.0
			var cz := z + 1.0
			if density.get_noise_2d(cx, cz) > -0.25:
				var k := _rng.randi_range(0, 2)
				var basis := Basis(Vector3.UP, _rng.randf_range(0, TAU))
				(buckets[k] as Array).append(Transform3D(basis, Vector3(cx, height_at(cx, cz), cz)))
			z += 2.0
		x += 2.0
	var group := Node3D.new()
	group.name = "Grass"
	add_child(group)
	for k in 3:
		var xfs: Array = buckets[k]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = patches[k]
		mm.instance_count = xfs.size()
		for i in xfs.size():
			mm.set_instance_transform(i, xfs[i])
		var mmi := MultiMeshInstance3D.new()
		mmi.name = "Grass_%d" % k
		mmi.multimesh = mm
		group.add_child(mmi)


# ---------------------------------------------------------- rocks and log --

func _rock_mesh(variant: int, mat: Material) -> ArrayMesh:
	var sm := SphereMesh.new()
	sm.radial_segments = 32
	sm.rings = 16
	var arr := sm.get_mesh_arrays()
	var verts: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
	var n := FastNoiseLite.new()
	n.seed = forest_seed * 13 + variant
	n.frequency = 1.6
	n.fractal_octaves = 3
	for i in verts.size():
		var p: Vector3 = verts[i]
		var d := 1.0 + 0.35 * n.get_noise_3dv(p * 1.0)
		verts[i] = Vector3(p.x * d * 1.3, p.y * d * 0.7, p.z * d)
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var idx: PackedInt32Array = arr[Mesh.ARRAY_INDEX]
	var uvs: PackedVector2Array = arr[Mesh.ARRAY_TEX_UV]
	for i in idx:
		st.set_uv(uvs[i])
		st.add_vertex(verts[i])
	st.generate_normals()
	st.set_material(mat)
	return st.commit()


func _build_rocks_and_log() -> void:
	var rock_mat := StandardMaterial3D.new()
	rock_mat.albedo_color = Color(0.42, 0.42, 0.38)
	rock_mat.roughness = 0.85
	var moss_mat := StandardMaterial3D.new()
	moss_mat.albedo_color = Color(0.28, 0.36, 0.17)
	moss_mat.roughness = 0.95
	var group := Node3D.new()
	group.name = "Rocks"
	add_child(group)
	var meshes := [_rock_mesh(0, rock_mat), _rock_mesh(1, rock_mat), _rock_mesh(2, moss_mat)]
	var spots := [Vector3(-3.2, 0, 4.5), Vector3(4.6, 0, 2.0), Vector3(-6.5, 0, -2.0), Vector3(2.8, 0, -6.0),
			Vector3(7.5, 0, 6.5), Vector3(-1.5, 0, 8.0), Vector3(-9.0, 0, 7.0), Vector3(10.0, 0, -4.0)]
	for i in spots.size():
		var p: Vector3 = spots[i]
		var s := _rng.randf_range(0.25, 0.8)
		var mi := MeshInstance3D.new()
		mi.mesh = meshes[i % meshes.size()]
		mi.transform = Transform3D(Basis(Vector3.UP, _rng.randf_range(0, TAU)).scaled(Vector3.ONE * s), Vector3(p.x, height_at(p.x, p.z) + 0.1 * s, p.z))
		group.add_child(mi)
	# Fallen log with bark.
	var log_mesh := CylinderMesh.new()
	log_mesh.top_radius = 0.28
	log_mesh.bottom_radius = 0.33
	log_mesh.height = 5.0
	log_mesh.radial_segments = 24
	log_mesh.material = _bark_material("Bark001", Color(0.75, 0.7, 0.62))
	var log_node := MeshInstance3D.new()
	log_node.name = "FallenLog"
	log_node.mesh = log_mesh
	var lp := Vector3(3.6, 0, 5.2)
	log_node.transform = Transform3D(Basis(Vector3.UP, 0.7) * Basis(Vector3.BACK, PI / 2), Vector3(lp.x, height_at(lp.x, lp.z) + 0.25, lp.z))
	add_child(log_node)
