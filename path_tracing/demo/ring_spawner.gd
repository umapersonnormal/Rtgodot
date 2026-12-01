extends MultiMeshInstance3D
## Fills the MultiMesh with a ring of instances (demonstrates MultiMesh
## support: every instance becomes a TLAS instance sharing one BLAS).

@export var count: int = 24
@export var radius: float = 3.2
@export var instance_mesh: Mesh


func _ready() -> void:
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = instance_mesh
	mm.instance_count = count
	for i in count:
		var a := TAU * i / count
		var s := 0.6 + 0.4 * sin(a * 3.0)
		var xf := Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * s), Vector3(cos(a) * radius, 0.15 * s, sin(a) * radius))
		mm.set_instance_transform(i, xf)
	multimesh = mm
