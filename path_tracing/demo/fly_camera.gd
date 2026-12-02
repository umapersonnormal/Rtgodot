extends Camera3D
## Simple fly camera: hold the right mouse button to look around, WASD to
## move, Q/E to go down/up, Shift to move faster.
## Touch screens: drag one finger to look around, drag two fingers to move
## (vertical = forward/back, horizontal = sideways).

@export var speed: float = 1.5
@export var mouse_sensitivity: float = 0.003

var _yaw := 0.0
var _pitch := 0.0
var _looking := false
var _touches: Dictionary = {} # finger index -> position


func _ready() -> void:
	var e := global_transform.basis.get_euler()
	_pitch = e.x
	_yaw = e.y


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventScreenTouch:
		if event.pressed:
			_touches[event.index] = event.position
		else:
			_touches.erase(event.index)
		return
	if event is InputEventScreenDrag:
		_touches[event.index] = event.position
		if _touches.size() == 1:
			_yaw -= event.relative.x * mouse_sensitivity
			_pitch = clampf(_pitch - event.relative.y * mouse_sensitivity, -1.5, 1.5)
			basis = Basis.from_euler(Vector3(_pitch, _yaw, 0.0))
		elif _touches.size() >= 2 and event.index == _touches.keys()[0]:
			var k := speed * 0.01
			position += -basis.z * (-event.relative.y * k) + basis.x * (event.relative.x * k)
		return
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_RIGHT:
		_looking = event.pressed
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED if _looking else Input.MOUSE_MODE_VISIBLE
	elif event is InputEventMouseMotion and _looking:
		_yaw -= event.relative.x * mouse_sensitivity
		_pitch = clampf(_pitch - event.relative.y * mouse_sensitivity, -1.5, 1.5)
		basis = Basis.from_euler(Vector3(_pitch, _yaw, 0.0))


func _process(delta: float) -> void:
	var dir := Vector3.ZERO
	if Input.is_key_pressed(KEY_W):
		dir -= basis.z
	if Input.is_key_pressed(KEY_S):
		dir += basis.z
	if Input.is_key_pressed(KEY_A):
		dir -= basis.x
	if Input.is_key_pressed(KEY_D):
		dir += basis.x
	if Input.is_key_pressed(KEY_E):
		dir += Vector3.UP
	if Input.is_key_pressed(KEY_Q):
		dir -= Vector3.UP
	if dir != Vector3.ZERO:
		var s := speed * (4.0 if Input.is_key_pressed(KEY_SHIFT) else 1.0)
		position += dir.normalized() * s * delta
