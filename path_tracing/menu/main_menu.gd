extends Control
## Start menu: choose which path traced scene to open.
## Inside any scene that has the PathTracer UI, Esc returns here.

const SCENES := [
	["Floresta", "res://path_tracing/demo/forest/forest.tscn",
		"Floresta procedural: árvores, grama translúcida, sol e céu. Cena pesada."],
	["Cornell Box", "res://path_tracing/demo/cornell_box.tscn",
		"Cena de teste clássica: color bleeding, vidro, metal, cáusticas. Leve."],
	["Cena complexa", "res://path_tracing/demo/complex_scene.tscn",
		"Vários materiais (ouro, cobre, vidro fosco, jade) e os 4 tipos de luz."],
]


func _ready() -> void:
	var bg := ColorRect.new()
	bg.color = Color(0.06, 0.07, 0.08)
	bg.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(bg)
	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(center)
	var box := VBoxContainer.new()
	box.custom_minimum_size = Vector2(560, 0)
	box.add_theme_constant_override("separation", 14)
	center.add_child(box)
	var title := Label.new()
	title.text = "Path Tracer — Godot 4.7"
	title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	title.add_theme_font_size_override("font_size", 34)
	box.add_child(title)
	var hint := Label.new()
	hint.text = "Escolha uma cena. Dentro dela: Esc volta a este menu, H mostra/esconde o painel."
	hint.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	hint.modulate = Color(0.75, 0.75, 0.75)
	box.add_child(hint)
	var first: Button = null
	for s in SCENES:
		var b := Button.new()
		b.text = s[0]
		b.custom_minimum_size = Vector2(0, 52)
		b.add_theme_font_size_override("font_size", 22)
		b.pressed.connect(_open.bind(s[1]))
		box.add_child(b)
		if first == null:
			first = b
		var d := Label.new()
		d.text = s[2]
		d.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		d.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		d.modulate = Color(0.65, 0.65, 0.65)
		box.add_child(d)
	var quit := Button.new()
	quit.text = "Sair"
	quit.pressed.connect(get_tree().quit)
	box.add_child(quit)
	first.grab_focus()


func _open(path: String) -> void:
	get_tree().change_scene_to_file(path)
