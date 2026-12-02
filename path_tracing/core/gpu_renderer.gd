class_name PTGpuRenderer
extends RefCounted
## Owns every RenderingDevice resource of the path tracer and records the
## per-frame compute work. All methods of this class MUST run on the render
## thread (they are invoked through RenderingServer.call_on_render_thread),
## and use the main RenderingDevice (RenderingServer.get_rendering_device()),
## exactly like Godot's official "compute texture" demo. On the main device,
## submission happens automatically with the frame and barriers between
## dependent commands are inserted automatically by the render graph
## (RenderingDevice.barrier() is deprecated and does nothing in 4.7);
## compute_list_add_barrier() is used between dependent dispatches that live
## in the same compute list.

const SHADER_PATHS := {
	"path_trace": "res://path_tracing/shaders/path_trace.glsl",
	"accumulate": "res://path_tracing/shaders/accumulate.glsl",
	"denoise": "res://path_tracing/shaders/denoise.glsl",
	"display": "res://path_tracing/shaders/display.glsl",
	"adaptive": "res://path_tracing/shaders/adaptive.glsl",
}

const UBO_SIZE := 416
const GROUP := 8

var rd: RenderingDevice
var ok := false
var error := ""

var _shaders: Dictionary = {}
var _pipelines: Dictionary = {}
var _ubo: RID
var _stats: RID
var _sampler: RID
var _buffers: Dictionary = {} # name -> {"rid": RID, "size": int}
var _tex_array: RID
var _tex_layers := 0
var _scene_set: RID
var _scene_set_dirty := true

# Render targets
var width := 0
var height := 0
var _img: Dictionary = {}
var _frame_set: RID
var _accum_sets: Array[RID] = [RID(), RID()]
var _adaptive_sets: Array[RID] = [RID(), RID()] # [history index]
var _denoise_sets: Array[RID] = [RID(), RID(), RID(), RID()] # [cur * 2 + direction]
var _display_sets: Array[RID] = [RID(), RID(), RID(), RID()] # [cur * 2 + final dn index]
var _cur := 0 # index of the history written this frame
var display_texture: RID
var device_name := ""

var stats_callback: Callable

# Hardware ray tracing (RT cores) through the experimental RenderingDevice API.
const RT_SHADER_PATH := "res://path_tracing/shaders/path_trace_rt.glsl"
var rt_ok := false
var rt_error := ""
var _rt_shader: RID
var _rt_pipeline: RID
var _rt_sbt: RID
var _rt_range := 0
var _rt_meshes: Dictionary = {} # mesh id -> {"vb", "ib", "blas"}
var _tlas: RID
var _tlas_cap := 0
var _rt_scene_set: RID
var _rt_frame_set: RID
var _rt_scene_dirty := true

const SCENE_BUFFERS := ["vertices", "triangles", "blas_nodes", "tlas_nodes", "instances", "materials", "lights", "emissive", "entries", "env_radiance", "env_cdf"]


func initialize() -> bool:
	rd = RenderingServer.get_rendering_device()
	if rd == null:
		error = "RenderingDevice not available. Use the Forward+ or Mobile renderer (Compatibility/OpenGL has no compute shaders)."
		return false
	device_name = rd.get_device_name()
	for key in SHADER_PATHS:
		var file := load(SHADER_PATHS[key]) as RDShaderFile
		if file == null:
			error = "Cannot load shader " + SHADER_PATHS[key] + " (was the project imported?)"
			return false
		if file.get_base_error() != "":
			error = "Shader %s: %s" % [key, file.get_base_error()]
			return false
		var spirv := file.get_spirv()
		var compile_error := spirv.get_stage_compile_error(RenderingDevice.SHADER_STAGE_COMPUTE)
		if compile_error != "":
			error = "Shader %s failed to compile:\n%s" % [key, compile_error.left(4000)]
			return false
		var sh := rd.shader_create_from_spirv(spirv, "PathTracer_" + key)
		if not sh.is_valid():
			error = "shader_create_from_spirv failed for " + key
			return false
		_shaders[key] = sh
		_pipelines[key] = rd.compute_pipeline_create(sh)
	var zero := PackedByteArray()
	zero.resize(UBO_SIZE)
	_ubo = rd.uniform_buffer_create(UBO_SIZE, zero)
	var z16 := PackedByteArray()
	z16.resize(16)
	_stats = rd.storage_buffer_create(16, z16)
	var ss := RDSamplerState.new()
	ss.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	ss.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	ss.repeat_u = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
	ss.repeat_v = RenderingDevice.SAMPLER_REPEAT_MODE_REPEAT
	_sampler = rd.sampler_create(ss)
	for name in SCENE_BUFFERS:
		upload_buffer(name, z16)
	var white := PackedByteArray([255, 255, 255, 255])
	upload_textures([white], 1)
	_init_rt()
	ok = true
	return true


func _init_rt() -> void:
	rt_ok = false
	if not rd.has_feature(RenderingDevice.SUPPORTS_RAYTRACING_PIPELINE):
		rt_error = "GPU/driver without ray tracing pipeline support"
		return
	var file := load(RT_SHADER_PATH) as RDShaderFile
	if file == null or file.get_base_error() != "":
		rt_error = "cannot load %s %s" % [RT_SHADER_PATH, file.get_base_error() if file else ""]
		return
	var spirv := file.get_spirv()
	for st in [RenderingDevice.SHADER_STAGE_RAYGEN, RenderingDevice.SHADER_STAGE_MISS, RenderingDevice.SHADER_STAGE_CLOSEST_HIT, RenderingDevice.SHADER_STAGE_ANY_HIT]:
		var err := spirv.get_stage_compile_error(st)
		if err != "":
			rt_error = "RT shader stage %d failed to compile:\n%s" % [st, err.left(3000)]
			return
	_rt_shader = rd.shader_create_from_spirv(spirv, "PathTracer_rt")
	if not _rt_shader.is_valid():
		rt_error = "shader_create_from_spirv failed for the RT shader"
		return
	var ps := RDPipelineShader.new()
	ps.shader = _rt_shader
	var hg := RDHitGroup.new()
	hg.closest_hit_shader = ps
	hg.any_hit_shader = ps
	_rt_pipeline = rd.raytracing_pipeline_create([ps], [ps], [hg], 1)
	if not _rt_pipeline.is_valid():
		rt_error = "raytracing_pipeline_create failed"
		return
	_rt_sbt = rd.hit_sbt_create(_rt_pipeline, 1)
	# One geometry per BLAS and SBT stride 1: every instance uses hit group 0.
	_rt_range = rd.hit_sbt_range_alloc(_rt_sbt, 1)
	rd.hit_sbt_range_update(_rt_sbt, _rt_range, 0, PackedInt32Array([0]))
	var test_error := _rt_selftest()
	if test_error != "":
		rt_error = "RT self-test failed (" + test_error + "); using the compute BVH"
		push_warning("PathTracer: " + rt_error)
		return
	rt_ok = true


## Traces 4 rays against a quad instanced 2 m in front of the origin and checks
## the results on the CPU (blocking readback, once at startup). Returns "" on
## success or a short description of what the driver got wrong.
func _rt_selftest() -> String:
	var file := load("res://path_tracing/shaders/rt_selftest.glsl") as RDShaderFile
	if file == null or file.get_base_error() != "":
		return "self-test shader missing"
	var sh := rd.shader_create_from_spirv(file.get_spirv(), "PathTracer_rt_selftest")
	if not sh.is_valid():
		return "self-test shader creation failed"
	var res: Array[RID] = [sh]
	var result := ""
	var ps := RDPipelineShader.new()
	ps.shader = sh
	var hg := RDHitGroup.new()
	hg.closest_hit_shader = ps
	hg.any_hit_shader = ps
	var pipe := rd.raytracing_pipeline_create([ps], [ps], [hg], 1)
	if not pipe.is_valid():
		rd.free_rid(sh)
		return "self-test pipeline creation failed"
	var sbt := rd.hit_sbt_create(pipe, 1)
	var rng := rd.hit_sbt_range_alloc(sbt, 1)
	rd.hit_sbt_range_update(sbt, rng, 0, PackedInt32Array([0]))
	var as_input := RenderingDevice.BUFFER_CREATION_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT
	var verts := PackedVector3Array([Vector3(-1, -1, 0), Vector3(1, -1, 0), Vector3(1, 1, 0), Vector3(-1, 1, 0)]).to_byte_array()
	var idx := PackedInt32Array([0, 1, 2, 0, 2, 3]).to_byte_array()
	var vb := rd.vertex_buffer_create(verts.size(), verts, as_input)
	var ib := rd.index_buffer_create(6, RenderingDevice.INDEX_BUFFER_FORMAT_UINT32, idx, false, as_input)
	res.append_array([vb, ib])
	var g := RDAccelerationStructureGeometry.new()
	g.vertex_buffer = vb
	g.vertex_format = RenderingDevice.DATA_FORMAT_R32G32B32_SFLOAT
	g.vertex_stride = 12
	g.vertex_count = 4
	g.index_buffer = ib
	g.index_count = 6
	g.flags = 0 # non-opaque, like the real path (any-hit runs)
	var blas := rd.blas_create([g], 0)
	if not blas.is_valid():
		result = "BLAS creation failed"
	else:
		res.append(blas)
		rd.blas_build(blas)
		var tlas := rd.tlas_create(1, 0)
		res.append(tlas)
		var inst := RDAccelerationStructureInstance.new()
		inst.blas = blas
		inst.transform = Transform3D(Basis.IDENTITY, Vector3(0, 0, -2))
		inst.id = 7
		inst.mask = 0xFF
		inst.flags = RenderingDevice.ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT
		inst.hit_sbt_range = rng
		rd.tlas_build(tlas, [inst])
		var zero := PackedByteArray()
		zero.resize(64)
		var out := rd.storage_buffer_create(64, zero)
		res.append(out)
		var u_tlas := _uniform(RenderingDevice.UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, [tlas])
		var u_out := _uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 1, [out])
		var uset := rd.uniform_set_create([u_tlas, u_out], sh, 0)
		var rl := rd.raytracing_list_begin()
		rd.raytracing_list_bind_raytracing_pipeline(rl, pipe)
		rd.raytracing_list_bind_uniform_set(rl, uset, 0)
		rd.raytracing_list_trace_rays(rl, 0, sbt, 4, 1, 1)
		rd.raytracing_list_end()
		var f := rd.buffer_get_data(out).to_float32_array() # flushes and waits
		# Expected: ray 0 hits at t = 2, ray 1 hits at t = 2 / 0.9623, rays 2-3 miss.
		var exp_t1 := 2.0 / Vector3(0.2, 0.2, -1.0).normalized().dot(Vector3(0, 0, -1))
		if f.size() < 16:
			result = "no data read back"
		elif absf(f[0] - 2.0) > 1e-3 or absf(f[4] - exp_t1) > 1e-2:
			result = "rays that should hit returned t=%.3f, %.3f (expected 2.000, %.3f)" % [f[0], f[4], exp_t1]
		elif int(round(f[1])) != 7 or int(round(f[5])) != 7:
			result = "wrong instance id %d, %d (expected 7)" % [int(f[1]), int(f[5])]
		elif f[8] >= 0.0 or f[12] >= 0.0:
			result = "rays that should miss returned hits t=%.3f, %.3f" % [f[8], f[12]]
		if OS.has_environment("PT_RT_SELFTEST_FORCE_FAIL"):
			result = "forced failure (PT_RT_SELFTEST_FORCE_FAIL)"
		print("PathTracer RT self-test: ", "OK" if result == "" else result, "  raw=", f)
	res.reverse()
	for r in res:
		if r.is_valid():
			rd.free_rid(r) # freeing the shader also frees its pipeline and SBT
	return result


## Updates hardware acceleration structures. `meshes` (mesh id -> data from
## PTSceneCollector.rt_mesh_data) may be empty when only transforms changed.
func rt_update(meshes: Dictionary, mesh_ids: Array, instances: Array) -> void:
	if not rt_ok:
		return
	var as_input := RenderingDevice.BUFFER_CREATION_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT
	if not meshes.is_empty():
		for id in _rt_meshes.keys():
			if not mesh_ids.has(id):
				_free_rt_mesh(_rt_meshes[id])
				_rt_meshes.erase(id)
		for id in mesh_ids:
			if _rt_meshes.has(id) or not meshes.has(id):
				continue
			var d: Dictionary = meshes[id]
			if d.is_empty():
				continue
			var vb := rd.vertex_buffer_create((d["positions"] as PackedByteArray).size(), d["positions"], as_input)
			var ib := rd.index_buffer_create(d["index_count"], RenderingDevice.INDEX_BUFFER_FORMAT_UINT32, d["indices"], false, as_input)
			var g := RDAccelerationStructureGeometry.new()
			g.vertex_buffer = vb
			g.vertex_format = RenderingDevice.DATA_FORMAT_R32G32B32_SFLOAT
			g.vertex_stride = 12
			g.vertex_count = d["vertex_count"]
			g.index_buffer = ib
			g.index_count = d["index_count"]
			g.flags = 0 # not opaque: the any-hit shader performs the alpha cutout test
			var blas := rd.blas_create([g], RenderingDevice.ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT)
			rd.blas_build(blas)
			_rt_meshes[id] = {"vb": vb, "ib": ib, "blas": blas}
	var n := instances.size()
	if not _tlas.is_valid() or n > _tlas_cap:
		if _tlas.is_valid():
			rd.free_rid(_tlas)
		_tlas_cap = maxi(n, 1)
		_tlas = rd.tlas_create(_tlas_cap, RenderingDevice.ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT)
		_rt_scene_dirty = true
	var list: Array[RDAccelerationStructureInstance] = []
	for i in n:
		var inst := RDAccelerationStructureInstance.new()
		inst.blas = _rt_meshes[instances[i][0]]["blas"]
		inst.transform = instances[i][1]
		inst.id = i # gl_InstanceCustomIndexEXT = index in the instance buffer
		inst.mask = 0xFF
		inst.flags = RenderingDevice.ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT
		if instances[i].size() > 2 and not instances[i][2]:
			# No alpha-cutout material on this instance: skip the any-hit shader.
			inst.flags |= RenderingDevice.ACCELERATION_STRUCTURE_INSTANCE_FORCE_OPAQUE_BIT
		inst.hit_sbt_range = _rt_range
		list.append(inst)
	if list.is_empty():
		list.append(RDAccelerationStructureInstance.new()) # placeholder (null BLAS)
	rd.tlas_build(_tlas, list)


func _free_rt_mesh(m: Dictionary) -> void:
	for k in ["blas", "ib", "vb"]:
		if (m[k] as RID).is_valid():
			rd.free_rid(m[k])


func rt_ready() -> bool:
	return rt_ok and _tlas.is_valid()


## Creates or updates a storage buffer. Buffers grow (never shrink) and a
## re-creation invalidates the scene uniform set.
func upload_buffer(name: String, data: PackedByteArray) -> void:
	if data.size() == 0:
		data = PackedByteArray()
		data.resize(16)
	var size := data.size()
	if size % 4 != 0:
		data.resize(size + 4 - size % 4)
		size = data.size()
	var cur: Dictionary = _buffers.get(name, {})
	if cur.is_empty() or int(cur["size"]) < size:
		if not cur.is_empty():
			rd.free_rid(cur["rid"])
		var cap := maxi(size, 16)
		if not cur.is_empty():
			cap = maxi(cap, int(cur["size"]) * 3 / 2) # amortized growth
		var init := data.duplicate()
		init.resize(cap)
		_buffers[name] = {"rid": rd.storage_buffer_create(cap, init), "size": cap}
		_scene_set_dirty = true
	else:
		rd.buffer_update(cur["rid"], 0, size, data)


func upload_textures(layers: Array, layer_size: int) -> void:
	if _tex_array.is_valid():
		rd.free_rid(_tex_array)
	var fmt := RDTextureFormat.new()
	fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D_ARRAY
	fmt.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
	fmt.width = layer_size
	fmt.height = layer_size
	fmt.depth = 1
	fmt.array_layers = layers.size()
	fmt.mipmaps = 1
	fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT
	var data: Array[PackedByteArray] = []
	for l in layers:
		data.append(l)
	_tex_array = rd.texture_create(fmt, RDTextureView.new(), data)
	_tex_layers = layers.size()
	_scene_set_dirty = true


func _uniform(type: int, binding: int, ids: Array) -> RDUniform:
	var u := RDUniform.new()
	u.uniform_type = type
	u.binding = binding
	for id in ids:
		u.add_id(id)
	return u


func _ubo_uniform() -> RDUniform:
	return _uniform(RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER, 0, [_ubo])


func _image_uniform(binding: int, tex: RID) -> RDUniform:
	return _uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, binding, [tex])


func _rebuild_scene_set() -> void:
	if _scene_set.is_valid() and rd.uniform_set_is_valid(_scene_set):
		rd.free_rid(_scene_set)
	var u: Array[RDUniform] = [_ubo_uniform()]
	var b := 1
	for name in SCENE_BUFFERS:
		u.append(_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, b, [_buffers[name]["rid"]]))
		b += 1
	u.append(_uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 12, [_sampler, _tex_array]))
	_scene_set = rd.uniform_set_create(u, _shaders["path_trace"], 0)
	_scene_set_dirty = false
	_rt_scene_dirty = true


func _rebuild_rt_scene_set() -> void:
	if _rt_scene_set.is_valid() and rd.uniform_set_is_valid(_rt_scene_set):
		rd.free_rid(_rt_scene_set)
	var u: Array[RDUniform] = [_ubo_uniform()]
	var b := 1
	for name in SCENE_BUFFERS:
		u.append(_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, b, [_buffers[name]["rid"]]))
		b += 1
	u.append(_uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 12, [_sampler, _tex_array]))
	u.append(_uniform(RenderingDevice.UNIFORM_TYPE_ACCELERATION_STRUCTURE, 13, [_tlas]))
	_rt_scene_set = rd.uniform_set_create(u, _rt_shader, 0)
	_rt_scene_dirty = false


func _make_image(format: int, w: int, h: int) -> RID:
	var fmt := RDTextureFormat.new()
	fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D
	fmt.format = format
	fmt.width = w
	fmt.height = h
	fmt.depth = 1
	fmt.array_layers = 1
	fmt.mipmaps = 1
	fmt.usage_bits = (RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
			| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT)
	var t := rd.texture_create(fmt, RDTextureView.new(), [])
	rd.texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1)
	return t


func _free_targets() -> void:
	var sets: Array[RID] = [_frame_set, _rt_frame_set]
	sets.append_array(_accum_sets)
	sets.append_array(_adaptive_sets)
	sets.append_array(_denoise_sets)
	sets.append_array(_display_sets)
	for s in sets:
		if s.is_valid() and rd.uniform_set_is_valid(s):
			rd.free_rid(s)
	for k in _img:
		if (_img[k] as RID).is_valid():
			rd.free_rid(_img[k])
	_img.clear()


func width_height() -> Vector2i:
	return Vector2i(width, height)


## (Re)creates the render targets when the internal resolution changes.
## Returns true when targets were recreated (history lost).
func ensure_size(w: int, h: int) -> bool:
	if w == width and h == height and not _img.is_empty():
		return false
	_free_targets()
	width = w
	height = h
	var F32 := RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
	var F16 := RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
	var R32 := RenderingDevice.DATA_FORMAT_R32_SFLOAT
	_img["frame_color"] = _make_image(F32, w, h)
	_img["frame_nd"] = _make_image(F32, w, h)
	_img["frame_albedo"] = _make_image(F16, w, h)
	_img["albedo"] = _make_image(F16, w, h)
	for i in 2:
		_img["nd%d" % i] = _make_image(F32, w, h)
		_img["accum%d" % i] = _make_image(F32, w, h)
		_img["count%d" % i] = _make_image(R32, w, h)
		_img["dn%d" % i] = _make_image(F32, w, h)
	_img["display"] = _make_image(RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM, w, h)
	_img["mask"] = _make_image(R32, w, h)
	display_texture = _img["display"]

	_frame_set = rd.uniform_set_create([
		_image_uniform(0, _img["frame_color"]),
		_image_uniform(1, _img["frame_nd"]),
		_image_uniform(2, _img["frame_albedo"]),
		_image_uniform(3, _img["mask"]),
	], _shaders["path_trace"], 1)
	for hist in 2:
		_adaptive_sets[hist] = rd.uniform_set_create([
			_ubo_uniform(),
			_image_uniform(1, _img["accum%d" % hist]),
			_image_uniform(2, _img["count%d" % hist]),
			_image_uniform(3, _img["mask"]),
		], _shaders["adaptive"], 0)
	if rt_ok:
		_rt_frame_set = rd.uniform_set_create([
			_image_uniform(0, _img["frame_color"]),
			_image_uniform(1, _img["frame_nd"]),
			_image_uniform(2, _img["frame_albedo"]),
			_image_uniform(3, _img["mask"]),
		], _rt_shader, 1)
	for cur in 2:
		var prev := 1 - cur
		_accum_sets[cur] = rd.uniform_set_create([
			_ubo_uniform(),
			_image_uniform(1, _img["frame_color"]),
			_image_uniform(2, _img["frame_nd"]),
			_image_uniform(3, _img["frame_albedo"]),
			_image_uniform(4, _img["nd%d" % prev]),
			_image_uniform(5, _img["accum%d" % prev]),
			_image_uniform(6, _img["count%d" % prev]),
			_image_uniform(7, _img["nd%d" % cur]),
			_image_uniform(8, _img["albedo"]),
			_image_uniform(9, _img["accum%d" % cur]),
			_image_uniform(10, _img["count%d" % cur]),
		], _shaders["accumulate"], 0)
		for direction in 2:
			var src := "dn1" if direction == 0 else "dn0"
			var dst := "dn0" if direction == 0 else "dn1"
			_denoise_sets[cur * 2 + direction] = rd.uniform_set_create([
				_ubo_uniform(),
				_image_uniform(1, _img["accum%d" % cur]),
				_image_uniform(2, _img["count%d" % cur]),
				_image_uniform(3, _img["nd%d" % cur]),
				_image_uniform(4, _img["albedo"]),
				_image_uniform(5, _img[src]),
				_image_uniform(6, _img[dst]),
			], _shaders["denoise"], 0)
		for fin in 2:
			_display_sets[cur * 2 + fin] = rd.uniform_set_create([
				_ubo_uniform(),
				_image_uniform(1, _img["accum%d" % cur]),
				_image_uniform(2, _img["count%d" % cur]),
				_image_uniform(3, _img["dn%d" % fin]),
				_image_uniform(4, _img["nd%d" % cur]),
				_image_uniform(5, _img["albedo"]),
				_image_uniform(6, _img["display"]),
				_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 7, [_stats]),
			], _shaders["display"], 0)
	return true


func _push(values: Array) -> PackedByteArray:
	var b := PackedByteArray()
	b.resize(16)
	for i in 4:
		var v: Variant = values[i]
		if v is float:
			b.encode_float(i * 4, v)
		else:
			b.encode_u32(i * 4, int(v))
	return b


## Records one frame of work.
## params: spp (int), accumulate_mode (0 reset, 1 progressive, 2 temporal),
## trace (bool: false = only redisplay), denoise (bool), denoise_iterations,
## denoise_blend, stats (bool), converged_threshold.
func render(ubo_bytes: PackedByteArray, params: Dictionary) -> void:
	if not ok or _img.is_empty():
		return
	if _scene_set_dirty:
		_rebuild_scene_set()
	rd.buffer_update(_ubo, 0, UBO_SIZE, ubo_bytes)
	var stats: bool = params.get("stats", false)
	if stats:
		rd.buffer_clear(_stats, 0, 16)
	var gx := (width + GROUP - 1) / GROUP
	var gy := (height + GROUP - 1) / GROUP
	var trace: bool = params.get("trace", true)
	var spp: int = params.get("spp", 1)
	var use_rt: bool = trace and params.get("use_rt", false) and rt_ready()
	if trace:
		# Adaptive sampling mask from the current history (before the flip).
		var cl0 := rd.compute_list_begin()
		rd.compute_list_bind_compute_pipeline(cl0, _pipelines["adaptive"])
		rd.compute_list_bind_uniform_set(cl0, _adaptive_sets[_cur], 0)
		var pm := _push([float(params.get("noise_threshold", 0.0)), float(params.get("min_samples", 16)), 0, 0])
		rd.compute_list_set_push_constant(cl0, pm, pm.size())
		rd.compute_list_dispatch(cl0, gx, gy, 1)
		rd.compute_list_end()
	if use_rt:
		if _rt_scene_dirty or not rd.uniform_set_is_valid(_rt_scene_set):
			_rebuild_rt_scene_set()
		# One dispatch traces all `spp` samples (the raygen shader loops):
		# separate raytracing lists that read-modify-write frame_* were
		# observed to race on Godot 4.7.2.
		var rl := rd.raytracing_list_begin()
		rd.raytracing_list_bind_raytracing_pipeline(rl, _rt_pipeline)
		rd.raytracing_list_bind_uniform_set(rl, _rt_scene_set, 0)
		rd.raytracing_list_bind_uniform_set(rl, _rt_frame_set, 1)
		var pc := _push([0, spp, 0, 0])
		rd.raytracing_list_set_push_constant(rl, pc, pc.size())
		rd.raytracing_list_trace_rays(rl, 0, _rt_sbt, width, height, 1)
		rd.raytracing_list_end()
	var cl := rd.compute_list_begin()
	if trace:
		_cur = 1 - _cur # ping-pong: the previous history stays readable
		if not use_rt:
			rd.compute_list_bind_compute_pipeline(cl, _pipelines["path_trace"])
			rd.compute_list_bind_uniform_set(cl, _scene_set, 0)
			rd.compute_list_bind_uniform_set(cl, _frame_set, 1)
			for s in spp:
				var pc := _push([s, spp, 0, 0])
				rd.compute_list_set_push_constant(cl, pc, pc.size())
				rd.compute_list_dispatch(cl, gx, gy, 1)
				rd.compute_list_add_barrier(cl)
		rd.compute_list_bind_compute_pipeline(cl, _pipelines["accumulate"])
		rd.compute_list_bind_uniform_set(cl, _accum_sets[_cur], 0)
		var pa := _push([float(spp), int(params.get("accumulate_mode", 1)), 0, 0])
		rd.compute_list_set_push_constant(cl, pa, pa.size())
		rd.compute_list_dispatch(cl, gx, gy, 1)
		rd.compute_list_add_barrier(cl)
	var final_dn := 0
	var denoise: bool = params.get("denoise", false)
	if denoise:
		rd.compute_list_bind_compute_pipeline(cl, _pipelines["denoise"])
		rd.compute_list_bind_uniform_set(cl, _denoise_sets[_cur * 2 + 0], 0)
		var p0 := _push([0, 0, 0, 0])
		rd.compute_list_set_push_constant(cl, p0, p0.size())
		rd.compute_list_dispatch(cl, gx, gy, 1)
		rd.compute_list_add_barrier(cl)
		var iters: int = params.get("denoise_iterations", 4)
		for i in iters:
			var direction := 1 if i % 2 == 0 else 0
			rd.compute_list_bind_uniform_set(cl, _denoise_sets[_cur * 2 + direction], 0)
			var pi := _push([1, 1 << i, 0, 0])
			rd.compute_list_set_push_constant(cl, pi, pi.size())
			rd.compute_list_dispatch(cl, gx, gy, 1)
			rd.compute_list_add_barrier(cl)
			final_dn = 1 if direction == 1 else 0
	rd.compute_list_bind_compute_pipeline(cl, _pipelines["display"])
	rd.compute_list_bind_uniform_set(cl, _display_sets[_cur * 2 + final_dn], 0)
	var pd := _push([1 if denoise else 0, 1 if stats else 0, float(params.get("converged_threshold", 0.02)), float(params.get("denoise_blend", 1.0))])
	rd.compute_list_set_push_constant(cl, pd, pd.size())
	rd.compute_list_dispatch(cl, gx, gy, 1)
	rd.compute_list_end()
	if stats and stats_callback.is_valid():
		rd.buffer_get_data_async(_stats, stats_callback, 0, 16)


## Blocking readback of the accumulated HDR history (for tests / export).
## Returns { "accum": PackedFloat32Array (rgba), "count": PackedFloat32Array }.
func read_accumulation() -> Dictionary:
	if _img.is_empty():
		return {}
	var a := rd.texture_get_data(_img["accum%d" % _cur], 0)
	var c := rd.texture_get_data(_img["count%d" % _cur], 0)
	return {"accum": a.to_float32_array(), "count": c.to_float32_array(), "width": width, "height": height}


func free_all() -> void:
	if rd == null:
		return
	_free_targets()
	if _scene_set.is_valid() and rd.uniform_set_is_valid(_scene_set):
		rd.free_rid(_scene_set)
	if _rt_scene_set.is_valid() and rd.uniform_set_is_valid(_rt_scene_set):
		rd.free_rid(_rt_scene_set)
	if _tlas.is_valid():
		rd.free_rid(_tlas)
	for id in _rt_meshes:
		_free_rt_mesh(_rt_meshes[id])
	_rt_meshes.clear()
	if _rt_shader.is_valid():
		rd.free_rid(_rt_shader) # also frees the RT pipeline and its hit SBT
	rt_ok = false
	for name in _buffers:
		rd.free_rid(_buffers[name]["rid"])
	_buffers.clear()
	for r in [_tex_array, _sampler, _ubo, _stats]:
		if (r as RID).is_valid():
			rd.free_rid(r)
	for key in _shaders:
		rd.free_rid(_shaders[key]) # pipelines are freed with their shader
	_shaders.clear()
	_pipelines.clear()
	ok = false
