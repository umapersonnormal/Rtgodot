class_name PathTracer
extends Node
## Real-time GPU path tracer for Godot 4.7 (RenderingDevice compute shaders).
##
## Add this node to a 3D scene. It path traces what `camera` sees (default:
## the viewport's current Camera3D), using every visible MeshInstance3D /
## MultiMeshInstance3D and Light3D below `scene_root` (default: the parent
## node), and shows the result in a full-screen TextureRect through a
## Texture2DRD that wraps the GPU image (no CPU readback).
##
## Accumulation is restarted automatically whenever the camera, the scene, the
## materials, the lights, the environment or a setting that changes the image
## is modified (or reprojected when temporal accumulation is enabled).

signal stats_updated(stats: Dictionary)

enum AccumulateMode { RESET = 0, PROGRESSIVE = 1, TEMPORAL = 2 }

@export var camera_path: NodePath
@export var scene_root_path: NodePath

@export_group("Sampling")
## Target samples per pixel. Rendering pauses when reached (0 = never stop).
@export_range(0, 1000000, 1) var target_samples: int = 4096
## Samples (one full path per pixel each) traced every frame.
@export_range(1, 64, 1) var samples_per_frame: int = 1
## Maximum number of scattering events per path.
@export_range(0, 128, 1) var max_bounces: int = 8
@export var russian_roulette: bool = true
## First bounce at which Russian roulette may terminate paths.
@export_range(0, 64, 1) var russian_roulette_start: int = 3
## Next event estimation (explicit light sampling with shadow rays).
@export var next_event_estimation: bool = true
## Multiple importance sampling between light and BSDF sampling.
@export var multiple_importance_sampling: bool = true
## Luminance clamp of indirect contributions (0 = off). Biased: removes
## fireflies at the cost of energy loss.
@export_range(0.0, 1000.0, 0.1, "or_greater") var firefly_clamp: float = 0.0
## Keep a reprojected history while the camera moves (SVGF-style temporal
## accumulation) instead of restarting from zero.
@export var temporal_accumulation: bool = false
@export_range(1, 1024, 1) var temporal_max_history: int = 32

## Offset of the random sequence (different seeds give independent images).
@export var random_seed: int = 0

## Use the GPU's ray tracing hardware (RT cores on NVIDIA RTX, ray
## accelerators on AMD RDNA2+, Intel Arc) through Godot's experimental
## raytracing API when the device supports it. Falls back to the compute
## shader BVH otherwise. Both produce the same image.
@export var hardware_ray_tracing: bool = false # EXPERIMENTAL: not validated yet, see README

## Keeps the frame rate near this value by choosing how many samples are
## traced per frame (resolution and bounces are never touched). 0 = use
## samples_per_frame as a fixed value.
@export_range(0, 240, 1) var target_fps: int = 30
## Adaptive sampling ("noise threshold"): a pixel stops receiving samples once
## the relative standard error of its whole 3x3 neighbourhood is below this
## value (0.005 = 0.5 %). 0 = disabled.
@export_range(0.0, 0.2, 0.0005) var noise_threshold: float = 0.005
## Samples every pixel receives before adaptive sampling may stop it.
@export_range(1, 4096, 1) var adaptive_min_samples: int = 32

@export_group("Resolution")
## Internal render resolution relative to the viewport.
@export_range(0.05, 2.0, 0.05) var resolution_scale: float = 1.0
## Fixed internal width in pixels (0 = viewport width * resolution_scale).
## The height follows the viewport aspect ratio.
@export_range(0, 8192, 1) var fixed_width: int = 0

@export_group("Denoiser")
@export var denoiser_enabled: bool = true
## Blend between the raw estimate (0) and the denoised result (1).
@export_range(0.0, 1.0, 0.01) var denoiser_strength: float = 1.0
@export_range(0, 8, 1) var denoiser_iterations: int = 4
## Luminance edge-stopping sigma (in standard deviations of the estimate).
@export_range(0.1, 64.0, 0.1) var denoiser_sigma_luminance: float = 4.0
@export_range(1.0, 512.0, 1.0) var denoiser_sigma_normal: float = 128.0
@export_range(0.01, 16.0, 0.01) var denoiser_sigma_depth: float = 1.0

@export_group("Display")
## Exposure in stops (EV): the image is multiplied by 2^exposure_ev.
@export_range(-16.0, 16.0, 0.1) var exposure_ev: float = 0.0
@export_enum("Linear", "Reinhard", "ACES (Hill fit)") var tonemapper: int = 2
@export_enum("Final", "Albedo", "Normal", "Depth", "Relative error", "Samples per pixel") var debug_view: int = 0
## Show the path traced image (false = show Godot's rasterizer for comparison).
@export var show_path_traced: bool = true:
	set(v):
		show_path_traced = v
		if _rect:
			_rect.visible = v

@export_group("Environment")
@export var environment_source: PTEnvironmentMap.Source = PTEnvironmentMap.Source.SCENE
@export var environment_color: Color = Color(0.0, 0.0, 0.0)
@export_file("*.hdr", "*.exr") var hdri_path: String = ""
@export_range(0.0, 100.0, 0.01, "or_greater") var environment_intensity: float = 1.0
## Show the environment to camera rays (false = black background; the
## environment still lights the scene).
@export var environment_visible: bool = true
@export_range(64, 4096, 64) var environment_resolution: int = 1024

@export_group("Lights & materials")
## Use Godot's windowed omni/spot attenuation curve (omni_range,
## omni_attenuation) instead of the physical inverse-square law.
@export var godot_light_falloff: bool = false
@export var use_textures: bool = true
@export_range(16, 4096, 16) var texture_size: int = 512

@export_group("Camera")
@export var depth_of_field: bool = false
## Thin-lens aperture radius in meters.
@export_range(0.0, 1.0, 0.001, "or_greater") var aperture_radius: float = 0.02
## Focus distance in meters, measured along the camera forward axis.
@export_range(0.01, 1000.0, 0.01, "or_greater") var focus_distance: float = 5.0

# ---------------------------------------------------------------------------
var renderer: PTGpuRenderer
var collector := PTSceneCollector.new()
var env_map := PTEnvironmentMap.new()

var accumulated_samples: int = 0
var frame_index: int = 0
var last_stats: Dictionary = {}
var render_size := Vector2i.ZERO
var status: String = "initializing"

var _layer: CanvasLayer
var _rect: TextureRect
var _texture: Texture2DRD
var _camera: Camera3D
var _prev_cam_xform := Transform3D()
var _prev_proj := Projection()
var _prev_view_proj := Projection()
var _prev_cam_pos := Vector3.ZERO
var _settings_key: Array = []
var _env_key: Array = []
var _env_retries := 0
var _display_key: Array = []
var _done_frames := 0
var _frame_spp := 1
var _auto_spp := 1.0
var _adaptive_done := false
var _sobol_base := 0
var _history_valid := false
var _init_requested := false
var _stats_pending := false
var _frames_since_stats := 0
var _trace_time_ms := 0.0
var _last_frame_usec := 0


func _ready() -> void:
	if Engine.is_editor_hint():
		return
	collector.set_root(_resolve_root())
	_layer = CanvasLayer.new()
	_layer.layer = 0
	add_child(_layer)
	_rect = TextureRect.new()
	_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
	_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_rect.stretch_mode = TextureRect.STRETCH_SCALE
	_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_texture = Texture2DRD.new()
	_rect.texture = _texture
	_rect.visible = show_path_traced
	_layer.add_child(_rect)
	renderer = PTGpuRenderer.new()
	renderer.stats_callback = _on_stats_from_gpu
	RenderingServer.call_on_render_thread(_rt_initialize)
	_init_requested = true


func _exit_tree() -> void:
	if _texture:
		_texture.texture_rd_rid = RID()
	if renderer:
		RenderingServer.call_on_render_thread(renderer.free_all)


func _resolve_root() -> Node:
	if not scene_root_path.is_empty() and has_node(scene_root_path):
		return get_node(scene_root_path)
	return get_parent() if get_parent() != null else self


func _resolve_camera() -> Camera3D:
	if not camera_path.is_empty() and has_node(camera_path):
		return get_node(camera_path) as Camera3D
	return get_viewport().get_camera_3d()


## Restarts the accumulation from zero.
func reset_accumulation() -> void:
	_history_valid = false
	accumulated_samples = 0


# ---- render thread ------------------------------------------------------------

func _rt_initialize() -> void:
	if not renderer.initialize():
		push_error("PathTracer: " + renderer.error)


func _rt_upload(buffers: Dictionary) -> void:
	for name in buffers:
		if name == "textures":
			var t: Dictionary = buffers[name]
			renderer.upload_textures(t["layers"], t["size"])
		elif name != "rt":
			renderer.upload_buffer(name, buffers[name])
	if buffers.has("rt"):
		# After the buffer uploads: the TLAS refers to the new instance order.
		var r: Dictionary = buffers["rt"]
		renderer.rt_update(r["meshes"], r["mesh_ids"], r["instances"])


func _rt_render(size: Vector2i, ubo: PackedByteArray, params: Dictionary) -> void:
	renderer.ensure_size(size.x, size.y)
	renderer.render(ubo, params)


func _on_stats_from_gpu(data: PackedByteArray) -> void:
	# Called by RenderingDevice (render thread) a few frames after the request.
	_apply_stats.call_deferred(data)


func _apply_stats(data: PackedByteArray) -> void:
	_stats_pending = false
	if data.size() < 12:
		return
	var groups := data.decode_u32(8)
	var pixels: int = maxi(render_size.x * render_size.y, 1)
	last_stats["mean_relative_error"] = (data.decode_u32(0) / 1000.0) / maxf(groups, 1)
	last_stats["converged_fraction"] = data.decode_u32(4) / float(pixels)


# ---- main thread ------------------------------------------------------------

func _compute_render_size() -> Vector2i:
	var vp := get_viewport().get_visible_rect().size
	vp = Vector2(maxf(vp.x, 1.0), maxf(vp.y, 1.0))
	var w: int
	if fixed_width > 0:
		w = fixed_width
	else:
		w = int(round(vp.x * resolution_scale))
	w = maxi(w, 8)
	var h := maxi(int(round(w * vp.y / vp.x)), 8)
	return Vector2i(w, h)


func _settings_signature() -> Array:
	return [max_bounces, russian_roulette, russian_roulette_start, next_event_estimation,
			multiple_importance_sampling, firefly_clamp, godot_light_falloff, use_textures,
			texture_size, depth_of_field, aperture_radius, focus_distance, environment_visible,
			temporal_accumulation, hardware_ray_tracing, noise_threshold, adaptive_min_samples]


func _environment_signature(env: Environment) -> Array:
	var key: Array = [environment_source, environment_color, hdri_path, environment_intensity, environment_resolution]
	if env != null and environment_source == PTEnvironmentMap.Source.SCENE:
		key.append_array([env.get_instance_id(), env.background_mode, env.background_color,
				env.background_energy_multiplier, env.sky_rotation])
		if env.sky != null and env.sky.sky_material != null:
			var sm := env.sky.sky_material
			key.append(sm.get_instance_id())
			if sm is PanoramaSkyMaterial:
				key.append([(sm as PanoramaSkyMaterial).panorama, (sm as PanoramaSkyMaterial).energy_multiplier])
			elif sm is ProceduralSkyMaterial:
				var p := sm as ProceduralSkyMaterial
				key.append([p.sky_top_color, p.sky_horizon_color, p.ground_bottom_color, p.ground_horizon_color,
						p.sky_energy_multiplier, p.ground_energy_multiplier, p.sun_angle_max, p.sun_curve])
	return key


func _current_environment() -> Environment:
	if _camera != null and _camera.environment != null:
		return _camera.environment
	var w := get_viewport().find_world_3d()
	if w == null:
		return null
	return w.environment if w.environment != null else w.fallback_environment


func _process(_delta: float) -> void:
	if Engine.is_editor_hint() or renderer == null:
		return
	if not renderer.ok:
		status = "error: " + renderer.error if renderer.error != "" else "initializing"
		return
	if _texture.texture_rd_rid != renderer.display_texture and renderer.display_texture.is_valid():
		_texture.texture_rd_rid = renderer.display_texture
	_camera = _resolve_camera()
	if _camera == null:
		status = "no camera"
		return

	var reset := false
	var camera_moved := false
	var size := _compute_render_size()
	if size != render_size:
		render_size = size
		reset = true
		_history_valid = false

	# ---- environment ------------------------------------------------------------
	var env := _current_environment()
	var env_key := _environment_signature(env)
	var uploads: Dictionary = {}
	if env_key != _env_key:
		_env_key = env_key
		env_map.build(environment_source, env, environment_color, hdri_path, environment_intensity, environment_resolution)
		if env_map.pending_bake and _env_retries < 120:
			# Godot has not rendered this sky yet: retry on the next frames.
			_env_retries += 1
			_env_key = []
		else:
			_env_retries = 0
		collector.set_environment_luminance(env_map.average_luminance)
		uploads["env_radiance"] = env_map.radiance_bytes()
		uploads["env_cdf"] = env_map.cdf_bytes()
		reset = true

	# ---- scene ----------------------------------------------------------------------
	collector.use_textures = use_textures
	collector.texture_layer_size = texture_size
	var changes := collector.update()
	if changes["geometry"]:
		uploads["vertices"] = collector.geometry_bytes["vertices"]
		uploads["triangles"] = collector.geometry_bytes["triangles"]
		uploads["blas_nodes"] = collector.geometry_bytes["blas_nodes"]
	if changes["instances"]:
		uploads["instances"] = collector.instance_bytes
		uploads["tlas_nodes"] = collector.tlas_bytes
	if changes["materials"]:
		uploads["materials"] = collector.material_bytes
	if changes["textures"] and collector.textures != null and collector.textures.layer_count() > 0:
		uploads["textures"] = {"layers": collector.textures.layers(), "size": collector.textures.layer_size}
	if changes["lights"] or uploads.has("env_radiance"):
		uploads["lights"] = collector.light_bytes
		uploads["emissive"] = collector.emissive_bytes
		uploads["entries"] = collector.entry_bytes
	if renderer.rt_ok and (changes["geometry"] or changes["instances"]):
		var meshes := {}
		if changes["geometry"]:
			for id in collector.geometry_mesh_ids():
				meshes[id] = collector.rt_mesh_data(id)
		uploads["rt"] = {"meshes": meshes, "mesh_ids": collector.geometry_mesh_ids(), "instances": collector.rt_instances()}
	for k in changes:
		if changes[k]:
			reset = true
	if not uploads.is_empty():
		RenderingServer.call_on_render_thread(_rt_upload.bind(uploads))

	# ---- settings / camera -----------------------------------------------------------
	var skey := _settings_signature()
	if skey != _settings_key:
		_settings_key = skey
		reset = true
	var cam_xf := _camera.get_camera_transform()
	var proj := _camera.get_camera_projection()
	if cam_xf != _prev_cam_xform or proj != _prev_proj:
		camera_moved = true

	# Scene/setting changes invalidate the history; pure camera motion can be
	# reprojected when temporal accumulation is enabled.
	if OS.has_environment("PT_DEBUG_RESET") and (reset or camera_moved):
		print("PT reset: ", changes, " cam ", camera_moved, " env ", uploads.has("env_radiance"), " size ", size, " skey ", skey == _settings_key)
	var mode := AccumulateMode.PROGRESSIVE
	if not _history_valid or reset:
		mode = AccumulateMode.RESET
	elif camera_moved:
		mode = AccumulateMode.TEMPORAL if temporal_accumulation else AccumulateMode.RESET
	if mode != AccumulateMode.PROGRESSIVE:
		accumulated_samples = 0

	if mode != AccumulateMode.PROGRESSIVE:
		_adaptive_done = false
		last_stats["converged_fraction"] = 0.0
	elif noise_threshold > 0.0 and accumulated_samples >= adaptive_min_samples and last_stats.get("converged_fraction", 0.0) >= 1.0:
		_adaptive_done = true # every pixel reached the noise threshold
	var done := mode == AccumulateMode.PROGRESSIVE and (_adaptive_done or (target_samples > 0 and accumulated_samples >= target_samples))
	if target_fps > 0 and _trace_time_ms > 0.0 and not done:
		var budget := 1000.0 / target_fps
		if _trace_time_ms < budget * 0.8:
			_auto_spp = minf(_auto_spp * 1.25 + 0.25, 64.0)
		elif _trace_time_ms > budget * 1.1:
			_auto_spp = maxf(_auto_spp * 0.75, 1.0)
	var spp := int(_auto_spp) if target_fps > 0 else samples_per_frame
	if target_samples > 0 and not done:
		spp = mini(spp, target_samples - accumulated_samples) if mode == AccumulateMode.PROGRESSIVE else mini(spp, target_samples)

	var flags := 0
	if next_event_estimation:
		flags |= 1
		if multiple_importance_sampling:
			flags |= 2
	if russian_roulette:
		flags |= 4
	if godot_light_falloff:
		flags |= 8
	if use_textures:
		flags |= 16
	if depth_of_field and aperture_radius > 0.0:
		flags |= 32
	if _camera.projection == Camera3D.PROJECTION_ORTHOGONAL:
		flags |= 64
	if environment_visible:
		flags |= 128

	_frame_spp = spp
	if mode == AccumulateMode.RESET:
		_sobol_base = 0
	var view_proj := proj * Projection(cam_xf.affine_inverse())
	var ubo := _pack_frame_params(proj, cam_xf, _prev_view_proj if mode == AccumulateMode.TEMPORAL else view_proj,
			_prev_cam_pos if mode == AccumulateMode.TEMPORAL else cam_xf.origin, size, flags)

	var want_stats := false
	_frames_since_stats += 1
	if not done and not _stats_pending and _frames_since_stats >= 15:
		want_stats = true
		_stats_pending = true
		_frames_since_stats = 0

	var params := {
		"trace": not done,
		"spp": spp,
		"accumulate_mode": int(mode),
		"denoise": denoiser_enabled and debug_view == 0,
		"denoise_iterations": denoiser_iterations,
		"denoise_blend": denoiser_strength,
		"stats": want_stats,
		"use_rt": hardware_ray_tracing and renderer.rt_ok,
		"converged_threshold": noise_threshold if noise_threshold > 0.0 else 0.02,
		"noise_threshold": noise_threshold if mode == AccumulateMode.PROGRESSIVE else 0.0,
		"min_samples": adaptive_min_samples,
	}
	# Once converged, only re-run the (cheap) denoise/display passes when a
	# display setting changes.
	var display_key := [exposure_ev, tonemapper, debug_view, denoiser_enabled, denoiser_strength,
			denoiser_iterations, denoiser_sigma_luminance, denoiser_sigma_normal, denoiser_sigma_depth]
	if not done or display_key != _display_key or _done_frames < 3:
		RenderingServer.call_on_render_thread(_rt_render.bind(size, ubo, params))
	_display_key = display_key
	_done_frames = _done_frames + 1 if done else 0

	if not done:
		frame_index += 1
		accumulated_samples += spp
		_sobol_base += spp
		_history_valid = true
	_prev_cam_xform = cam_xf
	_prev_proj = proj
	_prev_view_proj = view_proj
	_prev_cam_pos = cam_xf.origin
	status = "converged (target reached)" if done else "rendering"

	var now := Time.get_ticks_usec()
	if _last_frame_usec > 0:
		_trace_time_ms = (now - _last_frame_usec) / 1000.0
	_last_frame_usec = now
	last_stats["samples"] = accumulated_samples
	last_stats["target"] = target_samples
	last_stats["progress"] = clampf(float(accumulated_samples) / target_samples, 0.0, 1.0) if target_samples > 0 else 0.0
	last_stats["resolution"] = size
	last_stats["triangles"] = collector.triangle_count
	last_stats["instances"] = collector.instance_count
	last_stats["lights"] = collector.light_count
	last_stats["light_entries"] = collector.entry_count
	last_stats["frame_ms"] = _trace_time_ms
	last_stats["status"] = status
	last_stats["device"] = renderer.device_name
	last_stats["backend"] = "hardware ray tracing (RT cores)" if hardware_ray_tracing and renderer.rt_ok else ("compute BVH (software)" + ("" if renderer.rt_ok else " - " + renderer.rt_error))
	last_stats["environment"] = env_map.description
	last_stats["mode"] = ["reset", "progressive", "temporal"][int(mode)]
	last_stats["spp_per_frame"] = spp
	last_stats["noise_threshold"] = noise_threshold
	stats_updated.emit(last_stats)


func _put_mat(b: PackedByteArray, o: int, cols: Array) -> void:
	for c in 4:
		var v: Vector4 = cols[c]
		b.encode_float(o + c * 16, v.x)
		b.encode_float(o + c * 16 + 4, v.y)
		b.encode_float(o + c * 16 + 8, v.z)
		b.encode_float(o + c * 16 + 12, v.w)


func _proj_cols(p: Projection) -> Array:
	return [p.x, p.y, p.z, p.w]


func _xform_cols(t: Transform3D) -> Array:
	return [Vector4(t.basis.x.x, t.basis.x.y, t.basis.x.z, 0.0), Vector4(t.basis.y.x, t.basis.y.y, t.basis.y.z, 0.0),
			Vector4(t.basis.z.x, t.basis.z.y, t.basis.z.z, 0.0), Vector4(t.origin.x, t.origin.y, t.origin.z, 1.0)]


func _put4(b: PackedByteArray, o: int, x: float, y: float, z: float, w: float) -> void:
	b.encode_float(o, x)
	b.encode_float(o + 4, y)
	b.encode_float(o + 8, z)
	b.encode_float(o + 12, w)


func _put4u(b: PackedByteArray, o: int, x: int, y: int, z: int, w: int) -> void:
	b.encode_u32(o, x)
	b.encode_u32(o + 4, y)
	b.encode_u32(o + 8, z)
	b.encode_u32(o + 12, w)


## Packs the FrameParamsBlock UBO (see shaders/include/common.glslinc).
func _pack_frame_params(proj: Projection, cam_xf: Transform3D, prev_vp: Projection, prev_pos: Vector3, size: Vector2i, flags: int) -> PackedByteArray:
	var b := PackedByteArray()
	b.resize(PTGpuRenderer.UBO_SIZE)
	_put_mat(b, 0, _proj_cols(proj.inverse()))
	_put_mat(b, 64, _xform_cols(cam_xf))
	_put_mat(b, 128, _proj_cols(prev_vp))
	_put_mat(b, 192, _xform_cols(Transform3D(env_map.rotation, Vector3.ZERO)))
	_put4(b, 256, cam_xf.origin.x, cam_xf.origin.y, cam_xf.origin.z, aperture_radius)
	_put4(b, 272, prev_pos.x, prev_pos.y, prev_pos.z, focus_distance)
	_put4(b, 288, size.x, size.y, 1.0 / size.x, 1.0 / size.y)
	_put4(b, 304, env_map.width, env_map.height, 1.0, env_map.f_average)
	_put4(b, 320, collector.env_pmf, collector.total_power, firefly_clamp, pow(2.0, exposure_ev))
	_put4(b, 336, denoiser_sigma_luminance, denoiser_sigma_normal, denoiser_sigma_depth, float(temporal_max_history))
	_put4u(b, 352, (frame_index + random_seed * 1000003) & 0x3FFFFF, max_bounces, flags, russian_roulette_start)
	_put4u(b, 368, collector.entry_count, collector.light_count, 1 if env_map.mirror_u else 0, collector.instance_count)
	_put4u(b, 384, debug_view, tonemapper, _frame_spp, 0)
	_put4u(b, 400, _sobol_base & 0x7FFFFFFF, random_seed & 0xFFFFFFFF, 0, 0)
	return b


## Blocking readback of the accumulated HDR estimate (mean radiance per pixel).
## Intended for tests and offline export; stalls the GPU.
func read_hdr_image() -> Image:
	var result: Array = []
	RenderingServer.call_on_render_thread(func() -> void: result.append(renderer.read_accumulation()))
	if result.is_empty():
		return null
	var d: Dictionary = result[0]
	if d.is_empty():
		return null
	var w: int = d["width"]
	var h: int = d["height"]
	var acc: PackedFloat32Array = d["accum"]
	var cnt: PackedFloat32Array = d["count"]
	var out := PackedFloat32Array()
	out.resize(w * h * 4)
	for i in w * h:
		var n := maxf(cnt[i], 1.0)
		out[i * 4] = acc[i * 4] / n
		out[i * 4 + 1] = acc[i * 4 + 1] / n
		out[i * 4 + 2] = acc[i * 4 + 2] / n
		out[i * 4 + 3] = 1.0
	return Image.create_from_data(w, h, false, Image.FORMAT_RGBAF, out.to_byte_array())
