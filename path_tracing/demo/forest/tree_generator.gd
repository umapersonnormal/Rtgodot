@tool
class_name PTTreeGenerator
extends RefCounted
## Procedural tree generator (recursive branching + leaf cards).
##
## This is a GDScript port of the growth algorithm of EZ-Tree by Daniel
## Greenheck (https://github.com/dgreenheck/ez-tree, MIT license, commit
## dcf309b, src/lib/tree.js): a trunk is grown section by section with random
## "gnarliness", twist and a growth force; child branches are spawned with
## stratified height/angle sampling; terminal branches carry leaf cards (two
## crossed quads textured with an alpha-cut leaf photo). The presets below are
## the EZ-Tree presets oak_medium, ash_medium, aspen_medium, pine_medium and
## bush_1 (values copied from src/lib/presets/*.json; `seed_offset` varies them). Differences from the original: orientations use quaternions
## (small local rotations instead of Euler increments), the bark V coordinate
## runs continuously along the branch, leaf normals are flat (no "rounded"
## normals, which are a rasterization trick), and the result is scaled to
## meters.
##
## Output: ArrayMesh with surface 0 = bark (tubes), surface 1 = leaf cards.

const PRESETS := {
	"oak": {
		"seed": 35729, "type": "deciduous", "levels": 3,
		"angle": [0, 54, 58, 32], "children": [6, 4, 3],
		"force": 0.02, "gnarliness": [0, -0.1, -0.15, 0.09],
		"length": [37.24, 11.08, 12.39, 7.16], "radius": [1.41, 0.9, 0.69, 1.19],
		"sections": [8, 6, 3, 1], "segments": [7, 5, 3, 3],
		"start": [0, 0.49, 0.06, 0.12], "taper": [0.73, 0.42, 0.69, 0.75],
		"twist": [-0.23, 0.42, 0, 0],
		"leaf_angle": 42, "leaf_count": 18, "leaf_start": 0.16, "leaf_size": 2.5, "leaf_size_var": 0.7,
		"bark_wraps": 1.0,
	},
	"ash": {
		"seed": 36330, "type": "deciduous", "levels": 3,
		"angle": [0, 48, 75, 60], "children": [7, 4, 3],
		"force": 0.01, "gnarliness": [0.03, 0.25, 0.2, 0.09],
		"length": [43.47, 27.14, 9.51, 4.6], "radius": [2.0, 0.63, 0.76, 0.7],
		"sections": [12, 8, 6, 4], "segments": [12, 6, 4, 3],
		"start": [0, 0.23, 0.33, 0], "taper": [0.7, 0.7, 0.7, 0.7],
		"twist": [0.09, -0.07, 0, 0],
		"leaf_angle": 55, "leaf_count": 16, "leaf_start": 0.0, "leaf_size": 2.67, "leaf_size_var": 0.72,
		"bark_wraps": 0.5,
	},
	"aspen": {
		"seed": 18020, "type": "deciduous", "levels": 2,
		"angle": [0, 75, 32, 7], "children": [10, 3, 3],
		"force": 0.0148, "gnarliness": [0.05, 0.12, 0.12, 0.02],
		"length": [50, 6.07, 11.19, 1], "radius": [0.72, 0.41, 0.7, 0.7],
		"sections": [12, 10, 8, 6], "segments": [8, 6, 4, 3],
		"start": [0, 0.59, 0.35, 0], "taper": [0.37, 0.13, 0.7, 0.7],
		"twist": [0, 0, 0, 0],
		"leaf_angle": 30, "leaf_count": 11, "leaf_start": 0.124, "leaf_size": 2.5, "leaf_size_var": 0.7,
		"bark_wraps": 1.0,
	},
	"pine": {
		"seed": 13977, "type": "evergreen", "levels": 1,
		"angle": [0, 110, 16, 60], "children": [82, 3, 5],
		"force": -0.003, "gnarliness": [0.05, 0.08, 0, 0],
		"length": [50, 23.87, 14.08, 1], "radius": [1.05, 0.36, 0.7, 0.7],
		"sections": [12, 10, 8, 6], "segments": [8, 6, 4, 3],
		"start": [0, 0.27, 0.14, 0.3], "taper": [0.7, 0.7, 0.7, 0.7],
		"twist": [0, 0, 0, 0],
		"leaf_angle": 39, "leaf_count": 30, "leaf_start": 0.09, "leaf_size": 1.435, "leaf_size_var": 0.201,
		"bark_wraps": 1.0,
	},
	"bush": {
		"seed": 45590, "type": "deciduous", "levels": 3,
		"angle": [0, 21.52, 62.61, 60], "children": [7, 3, 2],
		"force": 0.0, "gnarliness": [0.11, 0.09, 0.05, 0.09],
		"length": [0.1, 15.30, 5.59, 4.6], "radius": [0.579, 0.952, 0.76, 0.7],
		"sections": [6, 6, 10, 10], "segments": [4, 4, 4, 3],
		"start": [0, 0.53, 0.33, 0], "taper": [0.7, 0.7, 0.7, 0.7],
		"twist": [0.3, -0.07, 0, 0],
		"leaf_angle": 55, "leaf_count": 12, "leaf_start": 0.0, "leaf_size": 2.446, "leaf_size_var": 0.717,
		"bark_wraps": 0.5,
	},
}

# Multiply-with-carry generator after EZ-Tree's rng.js (unsigned 32-bit version;
# the stream is not bit-identical to the JavaScript one).
var _mw: int
var _mz: int


func _seed(s: int) -> void:
	_mw = (123456789 + s) & 0xFFFFFFFF
	_mz = (987654321 - s) & 0xFFFFFFFF


func _rand(mx: float = 1.0, mn: float = 0.0) -> float:
	_mz = (36969 * (_mz & 65535) + (_mz >> 16)) & 0xFFFFFFFF
	_mw = (18000 * (_mw & 65535) + (_mw >> 16)) & 0xFFFFFFFF
	var r: int = ((_mz << 16) + (_mw & 65535)) & 0xFFFFFFFF
	return (mx - mn) * (float(r) / 4294967296.0) + mn


func _shuffled(n: int) -> PackedInt32Array:
	var a := PackedInt32Array()
	a.resize(n)
	for i in n:
		a[i] = i
	for i in range(n - 1, 0, -1):
		var j := int(floor(_rand() * (i + 1)))
		var t := a[i]
		a[i] = a[j]
		a[j] = t
	return a


var _o: Dictionary
var _skel_branches: Array = [] # [{sections: [[origin, quat, radius]], segments, base_radius}]
var _skel_leaves: Array = [] # [[origin, quat, size]]


## Generates the mesh of a preset. `meters_per_unit` scales EZ-Tree units.
func generate(preset: String, seed_offset: int, meters_per_unit: float, bark_mat: Material, leaf_mat: Material) -> ArrayMesh:
	_o = PRESETS[preset]
	_seed(int(_o["seed"]) + seed_offset)
	_skel_branches.clear()
	_skel_leaves.clear()
	var queue: Array = [[Vector3.ZERO, Quaternion.IDENTITY, float(_o["length"][0]), float(_o["radius"][0]), 0, int(_o["sections"][0]), int(_o["segments"][0])]]
	while not queue.is_empty():
		_grow(queue.pop_front(), queue)
	return _mesh(meters_per_unit, bark_mat, leaf_mat)


func _grow(br: Array, queue: Array) -> void:
	var origin: Vector3 = br[0]
	var orient: Quaternion = br[1]
	var length: float = br[2]
	var radius: float = br[3]
	var level: int = br[4]
	var section_count: int = br[5]
	var segments: int = br[6]
	var levels: int = _o["levels"]
	var deciduous: bool = _o["type"] == "deciduous"
	var section_len := length / section_count / (float(levels - 1) if deciduous and levels > 1 else 1.0)
	var sections: Array = []
	for i in section_count + 1:
		var r := radius
		if i == section_count and level == levels:
			r = 0.001
		elif deciduous:
			r *= 1.0 - float(_o["taper"][level]) * (float(i) / section_count)
		else:
			r *= 1.0 - float(i) / section_count
		sections.append([origin, orient, r])
		origin += orient * Vector3(0, section_len, 0)
		var g := maxf(1.0, 1.0 / sqrt(maxf(r, 1e-4))) * float(_o["gnarliness"][level])
		orient = orient * Quaternion(Vector3.RIGHT, _rand(g, -g)) * Quaternion(Vector3.BACK, _rand(g, -g))
		orient = orient * Quaternion(Vector3.UP, float(_o["twist"][level]))
		# Growth force (towards +Y when positive, away when negative).
		var up := orient * Vector3.UP
		var axis := up.cross(Vector3.UP)
		var s := axis.length()
		if s > 1e-6:
			axis /= s
			var full := atan2(s, up.dot(Vector3.UP))
			var step := float(_o["force"]) / maxf(r, 1e-4)
			orient = (Quaternion(axis, clampf(step, -full, full)) * orient).normalized()
	_skel_branches.append({"sections": sections, "segments": segments, "base_radius": radius})
	if deciduous:
		var last: Array = sections[sections.size() - 1]
		if level < levels:
			queue.append([last[0], last[1], float(_o["length"][level + 1]), last[2], level + 1, section_count, segments])
		else:
			_record_leaf(last[0], last[1])
	if level == levels:
		_leaves(sections)
	elif level < levels:
		_children(int(_o["children"][level]), level + 1, sections, queue)


func _interp(sections: Array, t: float) -> Array:
	var idx := int(floor(t * (sections.size() - 1)))
	var a: Array = sections[idx]
	var b: Array = sections[mini(idx + 1, sections.size() - 1)]
	var alpha := (t - float(idx) / (sections.size() - 1)) * (sections.size() - 1)
	var qa: Quaternion = a[1]
	var qb: Quaternion = b[1]
	return [(a[0] as Vector3).lerp(b[0], alpha), qb.slerp(qa, alpha), lerpf(a[2], b[2], alpha)]


func _children(count: int, level: int, sections: Array, queue: Array) -> void:
	var radial_offset := _rand()
	var start_min: float = _o["start"][level]
	var step := (1.0 - start_min) / count
	var slots := _shuffled(count)
	for i in count:
		var t := start_min + (i + _rand()) * step
		var p := _interp(sections, minf(t, 0.9999))
		var child_r := float(_o["radius"][level]) * float(p[2])
		var jitter := _rand(0.5, -0.5)
		var ang := TAU * (radial_offset + (slots[i] + jitter) / count)
		var q := (p[1] as Quaternion) * (Quaternion(Vector3.UP, ang) * Quaternion(Vector3.RIGHT, deg_to_rad(float(_o["angle"][level]))))
		var length := float(_o["length"][level]) * ((1.0 - t) if _o["type"] == "evergreen" else 1.0)
		queue.append([p[0], q, length, child_r, level, int(_o["sections"][level]), int(_o["segments"][level])])


func _leaves(sections: Array) -> void:
	var radial_offset := _rand()
	var count: int = _o["leaf_count"]
	var start_min: float = _o["leaf_start"]
	var step := (1.0 - start_min) / count
	var slots := _shuffled(count)
	for i in count:
		var t := start_min + (i + _rand()) * step
		var p := _interp(sections, minf(t, 0.9999))
		var jitter := _rand(0.5, -0.5)
		var ang := TAU * (radial_offset + (slots[i] + jitter) / count)
		var q := (p[1] as Quaternion) * (Quaternion(Vector3.UP, ang) * Quaternion(Vector3.RIGHT, deg_to_rad(float(_o["leaf_angle"]))))
		_record_leaf(p[0], q)


func _record_leaf(origin: Vector3, q: Quaternion) -> void:
	var v: float = _o["leaf_size_var"]
	_skel_leaves.append([origin, q, float(_o["leaf_size"]) * (1.0 + _rand(v, -v))])


func _mesh(k: float, bark_mat: Material, leaf_mat: Material) -> ArrayMesh:
	# --- bark tubes -----------------------------------------------------------
	var bv := PackedVector3Array()
	var bn := PackedVector3Array()
	var buv := PackedVector2Array()
	var bi := PackedInt32Array()
	var wraps_scale: float = _o["bark_wraps"]
	for b in _skel_branches:
		var sections: Array = b["sections"]
		var seg: int = b["segments"]
		var wraps := maxf(1.0, round(float(b["base_radius"]) * wraps_scale))
		var base := bv.size()
		var vcoord := 0.0
		for s in sections.size():
			var sec: Array = sections[s]
			if s > 0:
				var prev: Array = sections[s - 1]
				# Advance V by length / circumference so the bark texture keeps its aspect.
				vcoord += ((sec[0] as Vector3) - (prev[0] as Vector3)).length() / maxf(TAU * float(b["base_radius"]) / wraps, 1e-3)
			for j in seg + 1:
				var a := TAU * float(j % seg) / seg
				var dir := (sec[1] as Quaternion) * Vector3(cos(a), 0, sin(a))
				bv.append(((sec[0] as Vector3) + dir * float(sec[2])) * k)
				bn.append(dir)
				buv.append(Vector2(float(j) / seg * wraps, vcoord))
		var ring := seg + 1
		for s in sections.size() - 1:
			for j in seg:
				var v1 := base + s * ring + j
				var v2 := v1 + 1
				var v3 := v1 + ring
				var v4 := v3 + 1
				bi.append_array([v1, v3, v2, v2, v3, v4])
	# --- leaf cards (two crossed quads) ------------------------------------------
	var lv := PackedVector3Array()
	var ln := PackedVector3Array()
	var luv := PackedVector2Array()
	var li := PackedInt32Array()
	for leaf in _skel_leaves:
		var o: Vector3 = leaf[0]
		var q: Quaternion = leaf[1]
		var sz: float = leaf[2]
		for rot in [0.0, PI / 2.0]:
			var qr := q * Quaternion(Vector3.UP, rot)
			var i := lv.size()
			# Godot UV origin is the top-left corner of the image.
			var corners := [Vector3(-sz / 2, sz, 0), Vector3(-sz / 2, 0, 0), Vector3(sz / 2, 0, 0), Vector3(sz / 2, sz, 0)]
			var uvs := [Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0)]
			var n := qr * Vector3.BACK
			for c in 4:
				lv.append((o + qr * (corners[c] as Vector3)) * k)
				ln.append(n)
				luv.append(uvs[c])
			li.append_array([i, i + 1, i + 2, i, i + 2, i + 3])
	var mesh := ArrayMesh.new()
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = bv
	arr[Mesh.ARRAY_NORMAL] = bn
	arr[Mesh.ARRAY_TEX_UV] = buv
	arr[Mesh.ARRAY_INDEX] = bi
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	mesh.surface_set_material(0, bark_mat)
	var arr2 := []
	arr2.resize(Mesh.ARRAY_MAX)
	arr2[Mesh.ARRAY_VERTEX] = lv
	arr2[Mesh.ARRAY_NORMAL] = ln
	arr2[Mesh.ARRAY_TEX_UV] = luv
	arr2[Mesh.ARRAY_INDEX] = li
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr2)
	mesh.surface_set_material(1, leaf_mat)
	return mesh
