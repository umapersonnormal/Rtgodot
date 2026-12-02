extends CanvasLayer
## Control panel for a PathTracer node. Built procedurally so every control is
## bound directly to an exported PathTracer property.
## Keys: Esc = back to the start menu, H = hide/show panel, Tab = path traced /
## rasterizer, R = reset, P = save screenshot.

@export var path_tracer_path: NodePath

var pt: PathTracer
var _panel: PanelContainer
var _stats: Label
var _progress: ProgressBar
var _box: VBoxContainer
var _fov_slider: HSlider


func _ready() -> void:
	layer = 10
	pt = get_node_or_null(path_tracer_path) as PathTracer
	if pt == null:
		push_warning("PathTracerUI: path_tracer_path does not point to a PathTracer.")
		return
	_panel = PanelContainer.new()
	_panel.position = Vector2(8, 8)
	_panel.custom_minimum_size = Vector2(330, 0)
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.05, 0.05, 0.06, 0.82)
	style.set_content_margin_all(8)
	_panel.add_theme_stylebox_override("panel", style)
	add_child(_panel)
	var scroll := ScrollContainer.new()
	scroll.custom_minimum_size = Vector2(330, 680)
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	_panel.add_child(scroll)
	_box = VBoxContainer.new()
	_box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.add_child(_box)

	var title := Label.new()
	title.text = "Path Tracer  (Esc: menu, H: hide, Tab: raster, R: reset, P: PNG)"
	_box.add_child(title)
	_progress = ProgressBar.new()
	_progress.max_value = 1.0
	_progress.step = 0.0001
	_box.add_child(_progress)
	_stats = Label.new()
	_stats.add_theme_font_size_override("font_size", 12)
	_box.add_child(_stats)

	_section("Ray tracing backend")
	_check("Hardware ray tracing (RT cores) if supported", "hardware_ray_tracing")

	_section("Sampling")
	_spin("Samples per pixel (target, 0 = inf)", "target_samples", 0, 1000000, 1)
	_spin("Target FPS (0 = fixed samples per frame)", "target_fps", 0, 240, 1)
	_spin("Samples per frame (when target FPS = 0)", "samples_per_frame", 1, 64, 1)
	_slider("Noise threshold (0 = off)", "noise_threshold", 0.0, 0.05, 0.0005)
	_spin("Maximum bounces", "max_bounces", 0, 128, 1)
	_check("Russian roulette", "russian_roulette")
	_check("Next event estimation", "next_event_estimation")
	_check("Multiple importance sampling", "multiple_importance_sampling")
	_slider("Firefly clamp (0 = off, biased)", "firefly_clamp", 0.0, 100.0, 0.5)
	_check("Temporal reprojection (camera motion)", "temporal_accumulation")

	_section("Resolution")
	_slider("Resolution scale", "resolution_scale", 0.1, 2.0, 0.05)
	_spin("Render width (0 = viewport x scale)", "fixed_width", 0, 8192, 16)

	_section("Denoiser (A-Trous / SVGF-style)")
	_check("Denoiser", "denoiser_enabled")
	_slider("Denoiser strength", "denoiser_strength", 0.0, 1.0, 0.01)
	_spin("Iterations", "denoiser_iterations", 0, 8, 1)
	_slider("Luminance sigma", "denoiser_sigma_luminance", 0.1, 32.0, 0.1)

	_section("Display")
	_slider("Exposure (EV)", "exposure_ev", -8.0, 8.0, 0.1)
	_option("Tonemapper", "tonemapper", ["Linear", "Reinhard", "ACES (Hill fit)"])
	_option("View", "debug_view", ["Final", "Albedo", "Normal", "Depth", "Relative error", "Samples per pixel"])
	_check("Show path traced image", "show_path_traced")

	_section("Camera")
	var cam := pt.get_viewport().get_camera_3d()
	if cam:
		_fov_slider = _slider_obj(cam, "Field of view (deg)", "fov", 10.0, 120.0, 0.5)
	_check("Depth of field (thin lens)", "depth_of_field")
	_slider("Aperture radius (m)", "aperture_radius", 0.0, 0.2, 0.001)
	_slider("Focus distance (m)", "focus_distance", 0.1, 20.0, 0.05)

	_section("Environment / lights")
	_slider("Environment intensity", "environment_intensity", 0.0, 10.0, 0.05)
	_check("Environment visible", "environment_visible")
	_check("Godot light falloff (non-physical)", "godot_light_falloff")
	_check("Textures", "use_textures")

	var reset := Button.new()
	reset.text = "Reset accumulation"
	reset.pressed.connect(pt.reset_accumulation)
	_box.add_child(reset)
	var shot := Button.new()
	shot.text = "Save screenshot (user://)"
	shot.pressed.connect(_save_screenshot)
	_box.add_child(shot)

	pt.stats_updated.connect(_on_stats)


func _section(text: String) -> void:
	var sep := HSeparator.new()
	_box.add_child(sep)
	var l := Label.new()
	l.text = text
	l.add_theme_color_override("font_color", Color(1.0, 0.8, 0.4))
	_box.add_child(l)


func _row(text: String) -> HBoxContainer:
	var h := HBoxContainer.new()
	var l := Label.new()
	l.text = text
	l.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	l.add_theme_font_size_override("font_size", 12)
	h.add_child(l)
	_box.add_child(h)
	return h


func _spin(text: String, prop: String, mn: float, mx: float, step: float) -> void:
	var h := _row(text)
	var s := SpinBox.new()
	s.min_value = mn
	s.max_value = mx
	s.step = step
	s.value = pt.get(prop)
	s.custom_minimum_size.x = 90
	s.value_changed.connect(func(v: float) -> void: pt.set(prop, int(v)))
	h.add_child(s)


func _check(text: String, prop: String) -> void:
	var c := CheckBox.new()
	c.text = text
	c.button_pressed = pt.get(prop)
	c.toggled.connect(func(v: bool) -> void: pt.set(prop, v))
	_box.add_child(c)


func _slider(text: String, prop: String, mn: float, mx: float, step: float) -> HSlider:
	return _slider_obj(pt, text, prop, mn, mx, step)


func _slider_obj(obj: Object, text: String, prop: String, mn: float, mx: float, step: float) -> HSlider:
	var h := _row(text)
	var val := Label.new()
	val.custom_minimum_size.x = 48
	val.add_theme_font_size_override("font_size", 12)
	val.text = str(snappedf(obj.get(prop), step))
	var s := HSlider.new()
	s.min_value = mn
	s.max_value = mx
	s.step = step
	s.value = obj.get(prop)
	s.custom_minimum_size.x = 110
	s.value_changed.connect(func(v: float) -> void:
		obj.set(prop, v)
		val.text = str(snappedf(v, step)))
	h.add_child(s)
	h.add_child(val)
	return s


func _option(text: String, prop: String, items: Array) -> void:
	var h := _row(text)
	var o := OptionButton.new()
	for it in items:
		o.add_item(it)
	o.selected = pt.get(prop)
	o.item_selected.connect(func(i: int) -> void: pt.set(prop, i))
	h.add_child(o)


func _on_stats(s: Dictionary) -> void:
	if _stats == null:
		return
	_progress.value = s.get("progress", 0.0)
	var res: Vector2i = s.get("resolution", Vector2i.ZERO)
	var txt := "Samples: %d / %s   (%s)\n" % [s.get("samples", 0), str(s.get("target", 0)) if s.get("target", 0) > 0 else "inf", s.get("status", "")]
	txt += "Mean relative std. error: %.2f %%\n" % (100.0 * s.get("mean_relative_error", 0.0))
	txt += "Pixels below threshold: %.1f %%   Samples/frame: %d\n" % [100.0 * s.get("converged_fraction", 0.0), s.get("spp_per_frame", 0)]
	txt += "Frame: %.1f ms   Accumulation: %s\n" % [s.get("frame_ms", 0.0), s.get("mode", "")]
	txt += "Resolution: %dx%d\n" % [res.x, res.y]
	txt += "Triangles: %d  Instances: %d  Lights: %d (entries %d)\n" % [s.get("triangles", 0), s.get("instances", 0), s.get("lights", 0), s.get("light_entries", 0)]
	txt += "Environment: %s\nGPU: %s\nBackend: %s" % [s.get("environment", ""), s.get("device", ""), s.get("backend", "")]
	_stats.text = txt


func _save_screenshot() -> void:
	var img := get_viewport().get_texture().get_image()
	var path := "user://path_tracer_%d.png" % Time.get_unix_time_from_system()
	img.save_png(path)
	print("Saved ", ProjectSettings.globalize_path(path))


func _unhandled_key_input(event: InputEvent) -> void:
	if pt == null or not (event is InputEventKey) or not event.pressed or event.echo:
		return
	match (event as InputEventKey).keycode:
		KEY_H:
			_panel.visible = not _panel.visible
		KEY_TAB:
			pt.show_path_traced = not pt.show_path_traced
		KEY_R:
			pt.reset_accumulation()
		KEY_P:
			_save_screenshot()
		KEY_ESCAPE:
			const MENU := "res://path_tracing/menu/main_menu.tscn"
			if ResourceLoader.exists(MENU):
				Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
				get_tree().change_scene_to_file(MENU)
