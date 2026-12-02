extends Node
## Offline capture harness (used for validation and the README screenshots).
##
## Usage:
##   godot --path . res://path_tracing/tests/capture.tscn -- \
##       --scene=res://path_tracing/demo/cornell_box.tscn --spp=256 \
##       --out=/abs/path/image.png [--width=640] [--denoise=0|1] \
##       [--bounces=8] [--spf=4] [--view=0] [--raster=1] [--hdr=/abs/path.exr]
## It instances the scene, waits until the PathTracer accumulated `spp`
## samples per pixel, saves the displayed (tonemapped) frame and quits.

var _args := {}
var _pt: PathTracer
var _frames := 0
var _done_frames := 0
var _t0 := 0


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=", true, 1)
		_args[kv[0]] = kv[1] if kv.size() > 1 else "1"
	var scene_path: String = _args.get("scene", "res://path_tracing/demo/cornell_box.tscn")
	var scene := (load(scene_path) as PackedScene).instantiate()
	add_child(scene)
	_pt = _find_pt(scene)
	if _pt == null:
		push_error("capture: no PathTracer in scene")
		get_tree().quit(1)
		return
	_pt.target_samples = int(_args.get("spp", "64"))
	_pt.samples_per_frame = int(_args.get("spf", "4"))
	_pt.target_fps = int(_args.get("fps", "0"))
	_pt.noise_threshold = float(_args.get("threshold", "0"))
	_pt.fixed_width = int(_args.get("width", "640"))
	_pt.denoiser_enabled = _args.get("denoise", "0") == "1"
	_pt.max_bounces = int(_args.get("bounces", str(_pt.max_bounces)))
	_pt.debug_view = int(_args.get("view", "0"))
	_pt.show_path_traced = _args.get("raster", "0") != "1"
	if _args.has("temporal"):
		_pt.temporal_accumulation = _args["temporal"] == "1"
	var ui := scene.get_node_or_null("PathTracerUI")
	if ui and _args.get("ui", "0") != "1":
		ui.queue_free()
	_t0 = Time.get_ticks_msec()


func _find_pt(n: Node) -> PathTracer:
	if n is PathTracer:
		return n
	for c in n.get_children():
		var r := _find_pt(c)
		if r:
			return r
	return null


func _process(_delta: float) -> void:
	if _pt == null:
		return
	_frames += 1
	if _args.has("debug"):
		print("frame ", _frames, " acc ", _pt.accumulated_samples, " ok ", _pt.renderer.ok if _pt.renderer else false, " status ", _pt.status)
	if _pt.renderer and _pt.renderer.error != "":
		push_error("capture: renderer error: " + _pt.renderer.error)
		get_tree().quit(2)
		return
	if _frames > int(_args.get("max_frames", "20000")):
		push_error("capture: timeout")
		get_tree().quit(3)
		return
	if _args.has("orbit") and _frames <= int(_args.get("orbit_frames", "30")):
		# Orbit the camera around the Y axis to exercise temporal reprojection.
		var cam := get_viewport().get_camera_3d()
		var pivot := Vector3(0, 1, 0)
		var xf := cam.global_transform
		xf.origin = pivot + (xf.origin - pivot).rotated(Vector3.UP, deg_to_rad(float(_args["orbit"])))
		cam.global_transform = xf.looking_at(pivot, Vector3.UP)
		if _frames == int(_args.get("orbit_frames", "30")):
			var out2: String = _args.get("out", "/tmp/capture.png")
			get_viewport().get_texture().get_image().save_png(out2.replace(".png", "_moving.png"))
			print("CAPTURE_MOVING mode=%s samples=%d" % [_pt.last_stats.get("mode", ""), _pt.accumulated_samples])
		return
	if _pt.accumulated_samples >= _pt.target_samples and _pt.target_samples > 0:
		_done_frames += 1
		# Wait a few frames so the last dispatch is displayed.
		if _done_frames == 4:
			var out: String = _args.get("out", "/tmp/capture.png")
			var img := get_viewport().get_texture().get_image()
			img.save_png(out)
			if _args.has("hdr"):
				var hdr := _pt.read_hdr_image()
				if hdr:
					hdr.save_exr(_args["hdr"])
			var s := _pt.last_stats
			print("CAPTURE_DONE spp=%d frames=%d time_ms=%d res=%s tris=%d inst=%d lights=%d entries=%d env=%s err=%.4f out=%s" % [
				_pt.accumulated_samples, _frames, Time.get_ticks_msec() - _t0, str(s.get("resolution")),
				s.get("triangles", 0), s.get("instances", 0), s.get("lights", 0), s.get("light_entries", 0),
				s.get("environment", ""), s.get("mean_relative_error", -1.0), out])
			get_tree().quit(0)
