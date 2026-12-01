class_name PTTextureRegistry
extends RefCounted
## Collects the textures referenced by materials into one RGBA8 texture array
## (all layers resampled to `layer_size` x `layer_size`). Compute shaders get a
## single sampler2DArray instead of an unbounded number of bindings.
##
## Image retrieval uses Texture2D.get_image(); VRAM-compressed images are
## decompressed with Image.decompress() before conversion to RGBA8.

var layer_size: int = 512
var _index_by_id: Dictionary = {} # Texture2D instance id -> layer
var _layers: Array[PackedByteArray] = []
var _avg_lum: PackedFloat32Array = PackedFloat32Array()
var _signature: Array = []


func _init(size: int = 512) -> void:
	layer_size = size


func layer_count() -> int:
	return _layers.size()


func layers() -> Array[PackedByteArray]:
	return _layers


func signature() -> Array:
	return _signature


func average_luminance(layer: int) -> float:
	return _avg_lum[layer] if layer >= 0 and layer < _avg_lum.size() else 0.0


## Returns the array layer of `tex`, or -1 if the image cannot be read.
func register(tex: Texture2D) -> int:
	if tex == null:
		return -1
	var id := tex.get_instance_id()
	if _index_by_id.has(id):
		return _index_by_id[id]
	var img := tex.get_image()
	if img == null or img.is_empty():
		push_warning("PathTracer: cannot read image of texture %s; ignored." % tex.resource_path)
		_index_by_id[id] = -1
		return -1
	img = img.duplicate() as Image
	if img.is_compressed():
		if img.decompress() != OK:
			push_warning("PathTracer: cannot decompress texture %s; ignored." % tex.resource_path)
			_index_by_id[id] = -1
			return -1
	img.clear_mipmaps()
	if img.get_format() != Image.FORMAT_RGBA8:
		img.convert(Image.FORMAT_RGBA8)
	if img.get_width() != layer_size or img.get_height() != layer_size:
		img.resize(layer_size, layer_size, Image.INTERPOLATE_BILINEAR)
	var layer := _layers.size()
	_layers.append(img.get_data())
	_avg_lum.append(_average_linear_luminance(img))
	_index_by_id[id] = layer
	_signature.append(id)
	return layer


static func _average_linear_luminance(img: Image) -> float:
	var small := img.duplicate() as Image
	small.resize(16, 16, Image.INTERPOLATE_BILINEAR)
	var total := 0.0
	for y in 16:
		for x in 16:
			var c := small.get_pixel(x, y).srgb_to_linear()
			total += 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b
	return total / 256.0
