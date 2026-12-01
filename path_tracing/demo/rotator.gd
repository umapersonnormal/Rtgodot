extends Node3D
## Rotates the node around its local Y axis (set speed > 0 to see the path
## tracer update the TLAS without rebuilding any BLAS).

@export var speed_deg: float = 0.0


func _process(delta: float) -> void:
	if speed_deg != 0.0:
		rotate_y(deg_to_rad(speed_deg) * delta)
