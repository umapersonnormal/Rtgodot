class_name PTSceneCollector
extends RefCounted
## Extracts geometry, materials and lights from a Godot scene tree and packs
## them into the GPU layouts of shaders/include/scene_data.glslinc.
##
## Update strategy (only what changed is rebuilt / re-uploaded):
##   * BLAS: built once per unique Mesh resource (object space) and cached.
##     Invalidated when the Mesh emits `changed` (ArrayMesh surface edits,
##     PrimitiveMesh parameter edits).
##   * Geometry buffers (vertices, triangles, BLAS nodes): rebuilt only when the
##     set of meshes in use changes.
##   * Instances + TLAS: rebuilt when any instance transform/visibility changes.
##   * Materials, lights, emissive triangles: repacked every frame (cheap) and
##     uploaded only when their bytes differ from the previous upload.
## The node list itself is only re-scanned when the SceneTree reports added or
## removed nodes.

const INSTANCE_STRIDE := 112
const LIGHT_STRIDE := 96
const EMISSIVE_STRIDE := 96
const ENTRY_STRIDE := 16

const LIGHT_DIRECTIONAL := 0
const LIGHT_POINT := 1
const LIGHT_SPOT := 2
const LIGHT_AREA := 3

const ENTRY_LIGHT := 0
const ENTRY_TRI := 1
const ENTRY_ENV := 2

var use_textures := true
var texture_layer_size := 512

# --- cached scene state ------------------------------------------------------
var _root: Node
var _nodes_dirty := true
var _mesh_nodes: Array[Node] = [] # MeshInstance3D and MultiMeshInstance3D
var _light_nodes: Array[Light3D] = []
var _blas_cache: Dictionary = {} # Mesh instance id -> blas entry
var _connected_meshes: Dictionary = {}

# --- results of the last update -------------------------------------------------
var geometry_bytes: Dictionary = {} # "vertices", "triangles", "blas_nodes"
var instance_bytes := PackedByteArray()
var tlas_bytes := PackedByteArray()
var material_bytes := PackedByteArray()
var light_bytes := PackedByteArray()
var emissive_bytes := PackedByteArray()
var entry_bytes := PackedByteArray()
var textures: PTTextureRegistry
var light_count := 0
var entry_count := 0
var env_pmf := 0.0
var total_power := 0.0
var scene_center := Vector3.ZERO
var scene_radius := 1.0
var triangle_count := 0
var instance_count := 0
var warnings: PackedStringArray = []

var _geometry_key: Array = []
var _instance_key: Array = []
var _texture_key: Array = []
var _blas_layout: Dictionary = {} # mesh id -> {node_base, tri_base, vert_base}
var _instances: Array = [] # per instance: {xform, blas, mat_base, emissive surfaces...}
var _material_sources: Array = [] # Material per material slot
var _env_power_lum := 0.0


func set_root(root: Node) -> void:
	if _root == root:
		return
	if _root != null and _root.is_inside_tree():
		var t := _root.get_tree()
		if t.node_added.is_connected(_on_tree_changed):
			t.node_added.disconnect(_on_tree_changed)
			t.node_removed.disconnect(_on_tree_changed)
	_root = root
	_nodes_dirty = true
	if _root != null and _root.is_inside_tree():
		_root.get_tree().node_added.connect(_on_tree_changed)
		_root.get_tree().node_removed.connect(_on_tree_changed)


func _on_tree_changed(_node: Node) -> void:
	_nodes_dirty = true


func _on_mesh_changed(mesh_id: int) -> void:
	_blas_cache.erase(mesh_id)
	_geometry_key = [] # force geometry rebuild


func _scan_nodes() -> void:
	_mesh_nodes.clear()
	_light_nodes.clear()
	if _root == null:
		return
	var stack: Array[Node] = [_root]
	while not stack.is_empty():
		var n: Node = stack.pop_back()
		if n.has_meta(&"path_tracing_exclude") and n.get_meta(&"path_tracing_exclude"):
			continue
		if n is MeshInstance3D or n is MultiMeshInstance3D:
			_mesh_nodes.append(n)
		elif n is Light3D:
			_light_nodes.append(n as Light3D)
		for c in n.get_children():
			stack.push_back(c)
	_nodes_dirty = false


# =============================================================================
# BLAS construction
# =============================================================================

func _get_blas(mesh: Mesh) -> Dictionary:
	var id := mesh.get_instance_id()
	if _blas_cache.has(id):
		return _blas_cache[id]
	if not _connected_meshes.has(id):
		mesh.changed.connect(_on_mesh_changed.bind(id))
		_connected_meshes[id] = true
	var t0 := Time.get_ticks_usec()
	var verts := PackedFloat32Array()
	var tris := PackedInt32Array() # 4 per triangle: i0, i1, i2, surface
	var positions := PackedVector3Array()
	var surface_count := mesh.get_surface_count()
	for s in surface_count:
		if mesh is ArrayMesh and (mesh as ArrayMesh).surface_get_primitive_type(s) != Mesh.PRIMITIVE_TRIANGLES:
			warnings.append("Mesh %s surface %d is not made of triangles; skipped." % [mesh.resource_path, s])
			continue
		var arrays := mesh.surface_get_arrays(s)
		if arrays.is_empty():
			continue
		var pv: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
		var nv: PackedVector3Array = arrays[Mesh.ARRAY_NORMAL] if arrays[Mesh.ARRAY_NORMAL] != null else PackedVector3Array()
		var uv: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV] if arrays[Mesh.ARRAY_TEX_UV] != null else PackedVector2Array()
		var idx: PackedInt32Array = arrays[Mesh.ARRAY_INDEX] if arrays[Mesh.ARRAY_INDEX] != null else PackedInt32Array()
		var base := positions.size()
		var nvc := pv.size()
		var has_n := nv.size() == nvc
		var has_uv := uv.size() == nvc
		var vo := verts.size()
		verts.resize(vo + nvc * 8)
		for i in nvc:
			var p: Vector3 = pv[i]
			var nn: Vector3 = nv[i] if has_n else Vector3.ZERO
			var t: Vector2 = uv[i] if has_uv else Vector2.ZERO
			var o := vo + i * 8
			verts[o] = p.x
			verts[o + 1] = p.y
			verts[o + 2] = p.z
			verts[o + 3] = t.x
			verts[o + 4] = nn.x
			verts[o + 5] = nn.y
			verts[o + 6] = nn.z
			verts[o + 7] = t.y
		positions.append_array(pv)
		var tri_n := (idx.size() / 3) if idx.size() > 0 else (nvc / 3)
		for t in tri_n:
			var i0 := idx[t * 3] if idx.size() > 0 else t * 3
			var i1 := idx[t * 3 + 1] if idx.size() > 0 else t * 3 + 1
			var i2 := idx[t * 3 + 2] if idx.size() > 0 else t * 3 + 2
			var a: Vector3 = pv[i0]
			var b: Vector3 = pv[i1]
			var c: Vector3 = pv[i2]
			if (b - a).cross(c - a).length_squared() <= 1e-24:
				continue # degenerate triangle: zero area, can never be hit meaningfully
			tris.append(base + i0)
			tris.append(base + i1)
			tris.append(base + i2)
			tris.append(s)
	var n_tris := tris.size() / 4
	if n_tris == 0:
		_blas_cache[id] = {}
		return {}
	var tmin := PackedVector3Array()
	var tmax := PackedVector3Array()
	var cen := PackedVector3Array()
	tmin.resize(n_tris)
	tmax.resize(n_tris)
	cen.resize(n_tris)
	for t in n_tris:
		var a: Vector3 = positions[tris[t * 4]]
		var b: Vector3 = positions[tris[t * 4 + 1]]
		var c: Vector3 = positions[tris[t * 4 + 2]]
		var mn := a.min(b).min(c)
		var mx := a.max(b).max(c)
		tmin[t] = mn
		tmax[t] = mx
		cen[t] = (mn + mx) * 0.5
	var bvh := PTBVHBuilder.build(tmin, tmax, cen, 4)
	var order: PackedInt32Array = bvh["order"]
	var sorted := PackedInt32Array()
	sorted.resize(n_tris * 4)
	for k in n_tris:
		var src: int = order[k] * 4
		sorted[k * 4] = tris[src]
		sorted[k * 4 + 1] = tris[src + 1]
		sorted[k * 4 + 2] = tris[src + 2]
		sorted[k * 4 + 3] = tris[src + 3]
	var bounds: PackedFloat32Array = bvh["bounds"]
	var entry := {
		"vertices": verts.to_byte_array(),
		"triangles": sorted.to_byte_array(),
		"tri_indices": sorted,
		"positions": positions,
		"vertex_data": verts,
		"nodes": PTBVHBuilder.encode_nodes(bvh, 0, 0),
		"node_count": bvh["node_count"],
		"tri_count": n_tris,
		"vertex_count": positions.size(),
		"aabb_min": Vector3(bounds[0], bounds[1], bounds[2]),
		"aabb_max": Vector3(bounds[4], bounds[5], bounds[6]),
		"build_ms": (Time.get_ticks_usec() - t0) / 1000.0,
		"sah": PTBVHBuilder.sah_cost(bvh),
	}
	_blas_cache[id] = entry
	return entry


# =============================================================================
# Per-frame update
# =============================================================================

## Gathers the scene. Returns a dictionary of booleans telling what changed:
## geometry, instances, materials, lights, textures. Any change means the
## accumulated image is no longer valid.
func update() -> Dictionary:
	warnings.clear()
	if _nodes_dirty:
		_scan_nodes()

	# ---- instances ----------------------------------------------------------
	var inst_list: Array = [] # [mesh, xform, material sources(Array), owner id]
	for n in _mesh_nodes:
		if not is_instance_valid(n) or not n.is_inside_tree():
			_nodes_dirty = true
			continue
		if not (n as Node3D).is_visible_in_tree():
			continue
		if n is MeshInstance3D:
			var mi := n as MeshInstance3D
			if mi.mesh == null:
				continue
			var mats: Array = []
			var node_override: Variant = mi.get_meta(&"path_tracing_material") if mi.has_meta(&"path_tracing_material") else null
			for s in mi.mesh.get_surface_count():
				mats.append(node_override if node_override is Material else mi.get_active_material(s))
			inst_list.append([mi.mesh, mi.global_transform, mats, mi.get_instance_id()])
		else:
			var mmi := n as MultiMeshInstance3D
			var mm := mmi.multimesh
			if mm == null or mm.mesh == null or mm.transform_format != MultiMesh.TRANSFORM_3D:
				continue
			var mats2: Array = []
			for s in mm.mesh.get_surface_count():
				mats2.append(mmi.material_override if mmi.material_override != null else mm.mesh.surface_get_material(s))
			var count := mm.visible_instance_count if mm.visible_instance_count >= 0 else mm.instance_count
			var gx := mmi.global_transform
			for i in count:
				inst_list.append([mm.mesh, gx * mm.get_instance_transform(i), mats2, mmi.get_instance_id()])

	# ---- geometry (set of meshes) ---------------------------------------------
	var geometry_changed := false
	var mesh_ids: Array = []
	var seen := {}
	for e in inst_list:
		var mesh: Mesh = e[0]
		var id := mesh.get_instance_id()
		if not seen.has(id):
			seen[id] = true
			mesh_ids.append(id)
			_get_blas(mesh)
	if mesh_ids != _geometry_key:
		_geometry_key = mesh_ids.duplicate()
		_rebuild_geometry(mesh_ids)
		geometry_changed = true

	# ---- instances / material slots ----------------------------------------------
	var instance_key: Array = []
	var slot_key: Array = []
	_instances.clear()
	_material_sources.clear()
	var slot_of_owner := {}
	for e in inst_list:
		var mesh: Mesh = e[0]
		var mid := mesh.get_instance_id()
		var blas: Dictionary = _blas_cache.get(mid, {})
		if blas.is_empty():
			continue
		var xf: Transform3D = e[1]
		if absf(xf.basis.determinant()) < 1e-20:
			continue
		var mats: Array = e[2]
		var owner_key := str(e[3]) + ":" + str(mid)
		var mat_base: int
		if slot_of_owner.has(owner_key):
			mat_base = slot_of_owner[owner_key]
		else:
			mat_base = _material_sources.size()
			slot_of_owner[owner_key] = mat_base
			for m in mats:
				_material_sources.append(m)
				slot_key.append(m.get_instance_id() if m != null else 0)
		_instances.append({"mesh_id": mid, "xform": xf, "mat_base": mat_base, "mats": mats})
		instance_key.append(mid)
		instance_key.append(xf)
		instance_key.append(mat_base)
	var instances_changed := instance_key != _instance_key or geometry_changed
	if instances_changed:
		_instance_key = instance_key
		_rebuild_instances()

	# ---- materials (repacked each frame; cheap) -------------------------------
	if textures == null or textures.layer_size != texture_layer_size:
		textures = PTTextureRegistry.new(texture_layer_size)
	var tex := textures
	var layers_before := tex.layer_count()
	var mat_bytes := PackedByteArray()
	var mat_power := PackedFloat32Array()
	var mat_two_sided: Array[bool] = []
	for m in _material_sources:
		var packed := PTMaterialConverter.pack(m, tex, use_textures)
		mat_bytes.append_array(packed["bytes"])
		mat_power.append(packed["emission_power"])
		mat_two_sided.append(packed["two_sided"])
	if mat_bytes.is_empty():
		mat_bytes = PTMaterialConverter.pack(null, null, false)["bytes"]
	var materials_changed := mat_bytes != material_bytes
	material_bytes = mat_bytes
	# Textures are cached by Texture2D instance id; the array only grows.
	var textures_changed := tex.layer_count() != layers_before or _texture_key.is_empty()
	if textures_changed:
		_texture_key = [tex.layer_count()]

	# ---- emissive triangles -------------------------------------------------------
	var emissive_power := PackedFloat32Array()
	var em_bytes := PackedByteArray()
	if instances_changed or materials_changed or geometry_changed or _last_emissive_power.is_empty() and emissive_bytes.is_empty():
		em_bytes = _build_emissive(mat_power, mat_two_sided, emissive_power)
	else:
		em_bytes = emissive_bytes
		emissive_power = _last_emissive_power
	_last_emissive_power = emissive_power

	# ---- lights ---------------------------------------------------------------------
	var lights_packed := _pack_lights()
	var l_bytes: PackedByteArray = lights_packed["bytes"]
	var l_power: PackedFloat32Array = lights_packed["power"]

	# ---- light selection distribution ----------------------------------------------------
	var env_power := PI * PI * scene_radius * scene_radius * _env_power_lum
	var total := env_power
	for p in l_power:
		total += p
	for p in emissive_power:
		total += p
	var entries := PackedByteArray()
	var count := l_power.size() + emissive_power.size() + (1 if env_power > 0.0 else 0)
	entries.resize(maxi(count, 1) * ENTRY_STRIDE)
	var acc := 0.0
	var k := 0
	# Store pmf in the light records too (lights.glslinc reads lights[i].color.w).
	for i in l_power.size():
		var pmf: float = l_power[i] / total if total > 0.0 else 0.0
		l_bytes.encode_float(i * LIGHT_STRIDE + 44, pmf)
		acc += pmf
		_put_entry(entries, k, ENTRY_LIGHT, i, pmf, acc)
		k += 1
	for i in emissive_power.size():
		var pmf2: float = emissive_power[i] / total if total > 0.0 else 0.0
		acc += pmf2
		_put_entry(entries, k, ENTRY_TRI, i, pmf2, acc)
		k += 1
	env_pmf = 0.0
	if env_power > 0.0:
		env_pmf = env_power / total
		acc += env_pmf
		_put_entry(entries, k, ENTRY_ENV, 0, env_pmf, acc)
		k += 1
	if k > 0:
		entries.encode_float((k - 1) * ENTRY_STRIDE + 12, 1.0) # guard against rounding
	total_power = total
	entry_count = k
	light_count = l_power.size()
	if l_bytes.is_empty():
		l_bytes = _zero_bytes(LIGHT_STRIDE)
	if em_bytes.is_empty():
		em_bytes = _zero_bytes(EMISSIVE_STRIDE)
	var lights_changed := l_bytes != light_bytes or entries != entry_bytes or em_bytes != emissive_bytes
	light_bytes = l_bytes
	emissive_bytes = em_bytes
	entry_bytes = entries

	return {
		"geometry": geometry_changed,
		"instances": instances_changed,
		"materials": materials_changed,
		"textures": textures_changed,
		"lights": lights_changed,
	}


var _last_emissive_power := PackedFloat32Array()


## Must be called by the owner when the environment map changes so that the
## light selection distribution accounts for it.
func set_environment_luminance(avg_lum: float) -> void:
	_env_power_lum = maxf(avg_lum, 0.0)


func _zero_bytes(n: int) -> PackedByteArray:
	var b := PackedByteArray()
	b.resize(n)
	return b


func _put_entry(b: PackedByteArray, k: int, kind: int, index: int, pmf: float, cdf: float) -> void:
	var o := k * ENTRY_STRIDE
	b.encode_u32(o, kind)
	b.encode_u32(o + 4, index)
	b.encode_float(o + 8, pmf)
	b.encode_float(o + 12, cdf)


## Inputs for a hardware BLAS of a cached mesh: positions (12 bytes/vertex)
## and uint32 local indices in the SAME triangle order as the software BLAS,
## so gl_PrimitiveID indexes `triangles[]` directly.
func rt_mesh_data(mesh_id: int) -> Dictionary:
	var e: Dictionary = _blas_cache.get(mesh_id, {})
	if e.is_empty():
		return {}
	if not e.has("rt"):
		var tris: PackedInt32Array = e["tri_indices"]
		var n: int = e["tri_count"]
		var idx := PackedInt32Array()
		idx.resize(n * 3)
		for t in n:
			idx[t * 3] = tris[t * 4]
			idx[t * 3 + 1] = tris[t * 4 + 1]
			idx[t * 3 + 2] = tris[t * 4 + 2]
		var pos: PackedVector3Array = e["positions"]
		e["rt"] = {"positions": pos.to_byte_array(), "indices": idx.to_byte_array(), "vertex_count": pos.size(), "index_count": n * 3}
	return e["rt"]


## Instances in GPU order (= instance custom index):
## [[mesh_id, Transform3D, has_alpha_cutout_material], ...]
func rt_instances() -> Array:
	var out: Array = []
	for inst in _instances:
		var cutout := false
		var base: int = inst["mat_base"]
		for k in (inst["mats"] as Array).size():
			var o: int = (base + k) * PTMaterialConverter.STRIDE + 124 # flags field
			if o + 4 <= material_bytes.size() and (material_bytes.decode_s32(o) & PTMaterialConverter.FLAG_ALPHA_CUTOUT) != 0:
				cutout = true
		out.append([inst["mesh_id"], inst["xform"], cutout])
	return out


func geometry_mesh_ids() -> Array:
	return _geometry_key


func _rebuild_geometry(mesh_ids: Array) -> void:
	var v := PackedByteArray()
	var t := PackedByteArray()
	var nodes := PackedByteArray()
	_blas_layout.clear()
	var vbase := 0
	var tbase := 0
	var nbase := 0
	triangle_count = 0
	for id in mesh_ids:
		var e: Dictionary = _blas_cache.get(id, {})
		if e.is_empty():
			continue
		_blas_layout[id] = {"node_base": nbase, "tri_base": tbase, "vert_base": vbase}
		v.append_array(e["vertices"])
		t.append_array(e["triangles"])
		nodes.append_array(e["nodes"])
		vbase += int(e["vertex_count"])
		tbase += int(e["tri_count"])
		nbase += int(e["node_count"])
		triangle_count += int(e["tri_count"])
	if v.is_empty():
		v = _zero_bytes(32)
	if t.is_empty():
		t = _zero_bytes(16)
	if nodes.is_empty():
		nodes = _zero_bytes(32)
	geometry_bytes = {"vertices": v, "triangles": t, "blas_nodes": nodes}


func _rebuild_instances() -> void:
	var n := _instances.size()
	instance_count = n
	var wmin := PackedVector3Array()
	var wmax := PackedVector3Array()
	var cen := PackedVector3Array()
	wmin.resize(n)
	wmax.resize(n)
	cen.resize(n)
	var smin := Vector3(INF, INF, INF)
	var smax := Vector3(-INF, -INF, -INF)
	for i in n:
		var inst: Dictionary = _instances[i]
		var e: Dictionary = _blas_cache[inst["mesh_id"]]
		var xf: Transform3D = inst["xform"]
		var aabb := xf * AABB(e["aabb_min"], (e["aabb_max"] as Vector3) - (e["aabb_min"] as Vector3))
		wmin[i] = aabb.position
		wmax[i] = aabb.end
		cen[i] = aabb.get_center()
		smin = smin.min(aabb.position)
		smax = smax.max(aabb.end)
	if n > 0:
		scene_center = (smin + smax) * 0.5
		scene_radius = maxf((smax - smin).length() * 0.5, 1e-3)
	var tlas := PTBVHBuilder.build(wmin, wmax, cen, 1)
	var order: PackedInt32Array = tlas["order"]
	var b := PackedByteArray()
	b.resize(maxi(n, 1) * INSTANCE_STRIDE)
	var ordered: Array = []
	for k in n:
		var inst: Dictionary = _instances[order[k]]
		ordered.append(inst)
		var xf: Transform3D = inst["xform"]
		var inv := xf.affine_inverse()
		var o := k * INSTANCE_STRIDE
		_put_rows(b, o, inv)
		_put_rows(b, o + 48, xf)
		var lay: Dictionary = _blas_layout[inst["mesh_id"]]
		b.encode_u32(o + 96, lay["node_base"])
		b.encode_u32(o + 100, inst["mat_base"])
		b.encode_u32(o + 104, lay["tri_base"])
		b.encode_u32(o + 108, lay["vert_base"])
	_instances = ordered
	instance_bytes = b
	tlas_bytes = PTBVHBuilder.encode_nodes(tlas, 0, 0)


func _put_rows(b: PackedByteArray, o: int, xf: Transform3D) -> void:
	var bs := xf.basis
	for r in 3:
		b.encode_float(o + r * 16, bs.x[r])
		b.encode_float(o + r * 16 + 4, bs.y[r])
		b.encode_float(o + r * 16 + 8, bs.z[r])
		b.encode_float(o + r * 16 + 12, xf.origin[r])


func _build_emissive(mat_power: PackedFloat32Array, mat_two_sided: Array[bool], out_power: PackedFloat32Array) -> PackedByteArray:
	var out := PackedByteArray()
	for inst in _instances:
		var mat_base: int = inst["mat_base"]
		var e: Dictionary = _blas_cache[inst["mesh_id"]]
		var tris: PackedInt32Array = e["tri_indices"]
		var vd: PackedFloat32Array = e["vertex_data"]
		var xf: Transform3D = inst["xform"]
		var nbasis := xf.basis.inverse().transposed()
		var surfaces: int = (inst["mats"] as Array).size()
		var any := false
		for s in surfaces:
			if mat_base + s < mat_power.size() and mat_power[mat_base + s] > 0.0:
				any = true
		if not any:
			continue
		for t in int(e["tri_count"]):
			var s2 := tris[t * 4 + 3]
			var mi := mat_base + s2
			if mi >= mat_power.size() or mat_power[mi] <= 0.0:
				continue
			var ia := tris[t * 4] * 8
			var ib := tris[t * 4 + 1] * 8
			var ic := tris[t * 4 + 2] * 8
			var p0 := xf * Vector3(vd[ia], vd[ia + 1], vd[ia + 2])
			var p1 := xf * Vector3(vd[ib], vd[ib + 1], vd[ib + 2])
			var p2 := xf * Vector3(vd[ic], vd[ic + 1], vd[ic + 2])
			var cr := (p1 - p0).cross(p2 - p0)
			var area := cr.length() * 0.5
			if area <= 1e-12:
				continue
			var ng := cr.normalized()
			var ns := nbasis * (Vector3(vd[ia + 4], vd[ia + 5], vd[ia + 6]) + Vector3(vd[ib + 4], vd[ib + 5], vd[ib + 6]) + Vector3(vd[ic + 4], vd[ic + 5], vd[ic + 6]))
			if ns.dot(ng) < 0.0:
				ng = -ng
			var sides := 2.0 if mat_two_sided[mi] else 1.0
			var rec := PackedFloat32Array([
				p0.x, p0.y, p0.z, 0.0,
				p1.x, p1.y, p1.z, 0.0,
				p2.x, p2.y, p2.z, 0.0,
				ng.x, ng.y, ng.z, area,
				vd[ia + 3], vd[ia + 7], vd[ib + 3], vd[ib + 7],
				vd[ic + 3], vd[ic + 7], float(mi), sides,
			])
			out.append_array(rec.to_byte_array())
			out_power.append(PI * mat_power[mi] * area * sides)
	return out


func _pack_lights() -> Dictionary:
	var b := PackedByteArray()
	var power := PackedFloat32Array()
	var physical_units: bool = ProjectSettings.get_setting("rendering/lights_and_shadows/use_physical_light_units", false)
	if physical_units:
		warnings.append("Physical light units are enabled; the path tracer uses the non-physical light_energy convention (see README).")
	for l in _light_nodes:
		if not is_instance_valid(l) or not l.is_inside_tree() or not l.is_visible_in_tree():
			continue
		if l.editor_only or l.light_negative:
			continue
		var c := l.light_color.srgb_to_linear()
		# Godot (non-physical units): light_data.energy = light_energy * PI.
		var e := l.light_energy * PI
		var rgb := Vector3(c.r, c.g, c.b) * e
		var lum := 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z
		if lum <= 0.0:
			continue
		var xf := l.global_transform
		var dir := (-xf.basis.z).normalized()
		var rec := PackedFloat32Array()
		rec.resize(24)
		var p := 0.0
		if l is DirectionalLight3D:
			var half := deg_to_rad(l.light_angular_distance) * 0.5
			var omc := 1.0 - cos(half)
			rec[3] = LIGHT_DIRECTIONAL
			rec[4] = dir.x
			rec[5] = dir.y
			rec[6] = dir.z
			rec[14] = omc
			p = lum * PI * scene_radius * scene_radius
		elif l is OmniLight3D or l is SpotLight3D:
			var o := xf.origin
			rec[0] = o.x
			rec[1] = o.y
			rec[2] = o.z
			rec[4] = dir.x
			rec[5] = dir.y
			rec[6] = dir.z
			rec[7] = maxf(l.light_size, 0.0)
			if l is OmniLight3D:
				rec[3] = LIGHT_POINT
				rec[12] = (l as OmniLight3D).omni_range
				rec[13] = (l as OmniLight3D).omni_attenuation
			else:
				var sl := l as SpotLight3D
				rec[3] = LIGHT_SPOT
				rec[12] = sl.spot_range
				rec[13] = sl.spot_attenuation
				rec[14] = cos(deg_to_rad(sl.spot_angle))
				# Godot uploads 1 / spot_angle_attenuation as the cone exponent.
				rec[15] = 1.0 / maxf(sl.spot_angle_attenuation, 1e-4)
			p = lum * 4.0 * PI
		elif l is AreaLight3D:
			var al := l as AreaLight3D
			var size: Vector2 = al.area_size
			if size.x <= 0.0 or size.y <= 0.0:
				continue
			var hu := xf.basis.x.normalized() * (size.x * 0.5)
			var hv := xf.basis.y.normalized() * (size.y * 0.5)
			var area := size.x * size.y
			if al.area_normalize_energy:
				rgb /= area
				lum /= area
			var o2 := xf.origin
			rec[0] = o2.x
			rec[1] = o2.y
			rec[2] = o2.z
			rec[3] = LIGHT_AREA
			rec[4] = dir.x
			rec[5] = dir.y
			rec[6] = dir.z
			rec[12] = al.area_range
			rec[13] = al.area_attenuation
			rec[16] = hu.x
			rec[17] = hu.y
			rec[18] = hu.z
			rec[19] = area
			rec[20] = hv.x
			rec[21] = hv.y
			rec[22] = hv.z
			p = lum * PI * area
		else:
			continue
		rec[8] = rgb.x
		rec[9] = rgb.y
		rec[10] = rgb.z
		b.append_array(rec.to_byte_array())
		power.append(p)
	return {"bytes": b, "power": power}
