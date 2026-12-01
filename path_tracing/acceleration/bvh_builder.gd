class_name PTBVHBuilder
extends RefCounted
## Binned Surface Area Heuristic BVH builder.
##
## References:
##   - I. Wald, "On fast Construction of SAH-based Bounding Volume Hierarchies",
##     IEEE Symposium on Interactive Ray Tracing 2007 (binned SAH).
##   - J. D. MacDonald, K. S. Booth, "Heuristics for ray tracing using space
##     subdivision", The Visual Computer 1990 (SAH cost model).
##   - J. Bikker, "How to build a BVH" article series, 2022 (flat node layout,
##     sibling children stored consecutively).
##
## Output layout (consumed by shaders/include/intersection.glslinc):
##   node_bounds: PackedFloat32Array, 8 floats per node
##                (min.x, min.y, min.z, 0, max.x, max.y, max.z, 0)
##   node_left_first: PackedInt32Array, child index (interior) or first item (leaf)
##   node_count: PackedInt32Array, 0 for interior nodes, item count for leaves
##   item_order: PackedInt32Array, permutation of the input items in leaf order
##
## Only the axis with the largest centroid extent is binned. This is a common
## simplification of Wald's method that trades a few percent of tree quality
## for a ~3x faster build, which matters because this runs in GDScript.

const BIN_COUNT := 16
const MAX_DEPTH := 60 # traversal stack in the shader holds 64 entries
const TRAVERSAL_COST := 1.0
const INTERSECTION_COST := 1.0


static func _half_area(bmin: Vector3, bmax: Vector3) -> float:
	var e := bmax - bmin
	if e.x < 0.0 or e.y < 0.0 or e.z < 0.0:
		return 0.0
	return e.x * e.y + e.y * e.z + e.z * e.x


## Builds a BVH over items described by their bounding boxes and centroids.
## `max_leaf_items` is the largest leaf allowed (leaves may be bigger only when
## items cannot be separated or the depth limit is reached).
static func build(item_min: PackedVector3Array, item_max: PackedVector3Array, centroids: PackedVector3Array, max_leaf_items: int) -> Dictionary:
	var n := item_min.size()
	var order := PackedInt32Array()
	order.resize(n)
	for i in n:
		order[i] = i

	var node_min := PackedVector3Array()
	var node_max := PackedVector3Array()
	var node_lf := PackedInt32Array()
	var node_cnt := PackedInt32Array()
	var cap: int = maxi(2 * n, 1)
	node_min.resize(cap)
	node_max.resize(cap)
	node_lf.resize(cap)
	node_cnt.resize(cap)

	var inf := Vector3(INF, INF, INF)
	var ninf := Vector3(-INF, -INF, -INF)

	if n == 0:
		# Empty tree: a single dummy node. The shader never traverses it
		# (it checks the instance count first); note that an inverted box
		# would NOT be rejected by the min/max slab test.
		node_min[0] = inf
		node_max[0] = ninf
		node_lf[0] = 0
		node_cnt[0] = 0
		return _pack(node_min, node_max, node_lf, node_cnt, 1, order, true)

	# Root bounds.
	var rmin := inf
	var rmax := ninf
	var cmin := inf
	var cmax := ninf
	for i in n:
		rmin = rmin.min(item_min[i])
		rmax = rmax.max(item_max[i])
		cmin = cmin.min(centroids[i])
		cmax = cmax.max(centroids[i])
	node_min[0] = rmin
	node_max[0] = rmax
	node_lf[0] = 0
	node_cnt[0] = n
	var nodes_used := 1

	# Work stack entries: [node index, centroid min, centroid max, depth].
	var stack: Array = [[0, cmin, cmax, 0]]

	var bin_cnt := PackedInt32Array()
	var bin_min := PackedVector3Array()
	var bin_max := PackedVector3Array()
	var bin_cmin := PackedVector3Array()
	var bin_cmax := PackedVector3Array()
	bin_cnt.resize(BIN_COUNT)
	bin_min.resize(BIN_COUNT)
	bin_max.resize(BIN_COUNT)
	bin_cmin.resize(BIN_COUNT)
	bin_cmax.resize(BIN_COUNT)
	var right_area := PackedFloat32Array()
	var right_cnt := PackedInt32Array()
	right_area.resize(BIN_COUNT)
	right_cnt.resize(BIN_COUNT)

	while not stack.is_empty():
		var entry: Array = stack.pop_back()
		var ni: int = entry[0]
		var c_lo: Vector3 = entry[1]
		var c_hi: Vector3 = entry[2]
		var depth: int = entry[3]
		var first: int = node_lf[ni]
		var count: int = node_cnt[ni]
		if count <= 1 or depth >= MAX_DEPTH:
			continue

		var extent := c_hi - c_lo
		var axis := 0
		if extent.y > extent.x and extent.y >= extent.z:
			axis = 1
		elif extent.z > extent.x and extent.z > extent.y:
			axis = 2
		var ext: float = extent[axis]
		var parent_area := _half_area(node_min[ni], node_max[ni])
		var leaf_cost := INTERSECTION_COST * count

		var best_split := -1
		var best_cost := INF
		var best_lmin := inf
		var best_lmax := ninf
		var best_rmin := inf
		var best_rmax := ninf
		var best_lcmin := inf
		var best_lcmax := ninf
		var best_rcmin := inf
		var best_rcmax := ninf

		if ext > 1e-12:
			for b in BIN_COUNT:
				bin_cnt[b] = 0
				bin_min[b] = inf
				bin_max[b] = ninf
				bin_cmin[b] = inf
				bin_cmax[b] = ninf
			var lo: float = c_lo[axis]
			var scale: float = float(BIN_COUNT) / ext
			for k in range(first, first + count):
				var it: int = order[k]
				var c: Vector3 = centroids[it]
				var b: int = mini(BIN_COUNT - 1, int((c[axis] - lo) * scale))
				bin_cnt[b] += 1
				bin_min[b] = bin_min[b].min(item_min[it])
				bin_max[b] = bin_max[b].max(item_max[it])
				bin_cmin[b] = bin_cmin[b].min(c)
				bin_cmax[b] = bin_cmax[b].max(c)
			# Sweep from the right to get suffix areas.
			var rbmin := inf
			var rbmax := ninf
			var rc := 0
			for b in range(BIN_COUNT - 1, 0, -1):
				rbmin = rbmin.min(bin_min[b])
				rbmax = rbmax.max(bin_max[b])
				rc += bin_cnt[b]
				right_area[b] = _half_area(rbmin, rbmax)
				right_cnt[b] = rc
			# Sweep from the left and evaluate the SAH for every plane.
			var lbmin := inf
			var lbmax := ninf
			var lc := 0
			for b in range(0, BIN_COUNT - 1):
				lbmin = lbmin.min(bin_min[b])
				lbmax = lbmax.max(bin_max[b])
				lc += bin_cnt[b]
				var rcount: int = right_cnt[b + 1]
				if lc == 0 or rcount == 0:
					continue
				var cost := TRAVERSAL_COST + INTERSECTION_COST * (lc * _half_area(lbmin, lbmax) + rcount * right_area[b + 1]) / maxf(parent_area, 1e-30)
				if cost < best_cost:
					best_cost = cost
					best_split = b
			if best_split >= 0:
				for b in BIN_COUNT:
					if b <= best_split:
						best_lmin = best_lmin.min(bin_min[b])
						best_lmax = best_lmax.max(bin_max[b])
						best_lcmin = best_lcmin.min(bin_cmin[b])
						best_lcmax = best_lcmax.max(bin_cmax[b])
					else:
						best_rmin = best_rmin.min(bin_min[b])
						best_rmax = best_rmax.max(bin_max[b])
						best_rcmin = best_rcmin.min(bin_cmin[b])
						best_rcmax = best_rcmax.max(bin_cmax[b])

		var left_count := 0
		if best_split >= 0:
			if best_cost >= leaf_cost and count <= max_leaf_items:
				continue # a leaf is cheaper
			# Partition items in place.
			var lo2: float = c_lo[axis]
			var scale2: float = float(BIN_COUNT) / ext
			var i := first
			var j := first + count - 1
			while i <= j:
				var c2: Vector3 = centroids[order[i]]
				var b2: int = mini(BIN_COUNT - 1, int((c2[axis] - lo2) * scale2))
				if b2 <= best_split:
					i += 1
				else:
					var tmp := order[i]
					order[i] = order[j]
					order[j] = tmp
					j -= 1
			left_count = i - first
		if best_split < 0 or left_count == 0 or left_count == count:
			if count <= max_leaf_items:
				continue
			# Items cannot be separated by centroid (coincident centroids):
			# object-median split to keep leaves small.
			left_count = count / 2
			best_lmin = inf
			best_lmax = ninf
			best_rmin = inf
			best_rmax = ninf
			best_lcmin = inf
			best_lcmax = ninf
			best_rcmin = inf
			best_rcmax = ninf
			for k in range(first, first + count):
				var it2: int = order[k]
				if k < first + left_count:
					best_lmin = best_lmin.min(item_min[it2])
					best_lmax = best_lmax.max(item_max[it2])
					best_lcmin = best_lcmin.min(centroids[it2])
					best_lcmax = best_lcmax.max(centroids[it2])
				else:
					best_rmin = best_rmin.min(item_min[it2])
					best_rmax = best_rmax.max(item_max[it2])
					best_rcmin = best_rcmin.min(centroids[it2])
					best_rcmax = best_rcmax.max(centroids[it2])

		var left := nodes_used
		nodes_used += 2
		node_min[left] = best_lmin
		node_max[left] = best_lmax
		node_lf[left] = first
		node_cnt[left] = left_count
		node_min[left + 1] = best_rmin
		node_max[left + 1] = best_rmax
		node_lf[left + 1] = first + left_count
		node_cnt[left + 1] = count - left_count
		node_lf[ni] = left
		node_cnt[ni] = 0
		stack.push_back([left, best_lcmin, best_lcmax, depth + 1])
		stack.push_back([left + 1, best_rcmin, best_rcmax, depth + 1])

	return _pack(node_min, node_max, node_lf, node_cnt, nodes_used, order, false)


static func _pack(node_min: PackedVector3Array, node_max: PackedVector3Array, node_lf: PackedInt32Array, node_cnt: PackedInt32Array, used: int, order: PackedInt32Array, empty: bool) -> Dictionary:
	var bounds := PackedFloat32Array()
	bounds.resize(used * 8)
	for i in used:
		var mn: Vector3 = node_min[i]
		var mx: Vector3 = node_max[i]
		var o := i * 8
		bounds[o] = mn.x
		bounds[o + 1] = mn.y
		bounds[o + 2] = mn.z
		bounds[o + 3] = 0.0
		bounds[o + 4] = mx.x
		bounds[o + 5] = mx.y
		bounds[o + 6] = mx.z
		bounds[o + 7] = 0.0
	node_lf.resize(used)
	node_cnt.resize(used)
	return {
		"node_count": used,
		"bounds": bounds,
		"left_first": node_lf,
		"count": node_cnt,
		"order": order,
		"empty": empty,
	}


## Encodes nodes into the 32-byte GPU layout. `child_offset` is added to child
## indices of interior nodes, `item_offset` to the first item of leaves.
static func encode_nodes(bvh: Dictionary, child_offset: int, item_offset: int) -> PackedByteArray:
	var used: int = bvh["node_count"]
	var bytes: PackedByteArray = (bvh["bounds"] as PackedFloat32Array).to_byte_array()
	var lf: PackedInt32Array = bvh["left_first"]
	var cnt: PackedInt32Array = bvh["count"]
	for i in used:
		var c: int = cnt[i]
		var o := i * 32
		if c > 0:
			bytes.encode_u32(o + 12, lf[i] + item_offset)
		else:
			bytes.encode_u32(o + 12, lf[i] + child_offset)
		bytes.encode_u32(o + 28, c)
	return bytes


## Surface area heuristic cost of a built tree (for diagnostics / tests).
static func sah_cost(bvh: Dictionary) -> float:
	var b: PackedFloat32Array = bvh["bounds"]
	var cnt: PackedInt32Array = bvh["count"]
	var root_area := _half_area(Vector3(b[0], b[1], b[2]), Vector3(b[4], b[5], b[6]))
	if root_area <= 0.0:
		return 0.0
	var cost := 0.0
	for i in int(bvh["node_count"]):
		var a := _half_area(Vector3(b[i * 8], b[i * 8 + 1], b[i * 8 + 2]), Vector3(b[i * 8 + 4], b[i * 8 + 5], b[i * 8 + 6]))
		if cnt[i] > 0:
			cost += INTERSECTION_COST * cnt[i] * a
		else:
			cost += TRAVERSAL_COST * a
	return cost / root_area
