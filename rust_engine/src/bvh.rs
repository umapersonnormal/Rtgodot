//! Binned SAH bounding volume hierarchy.
//!
//! References:
//! - I. Wald, "On fast Construction of SAH-based Bounding Volume Hierarchies",
//!   IEEE Symposium on Interactive Ray Tracing 2007 (binned SAH).
//! - J. D. `MacDonald`, K. S. Booth, "Heuristics for ray tracing using space
//!   subdivision", The Visual Computer 1990 (SAH cost model).
//! - J. Bikker, "How to build a BVH" (2022): flat node array, the two children
//!   of an interior node are stored next to each other (`left`, `left + 1`).
//!
//! Same node layout as the Godot version (`bvh_builder.gd`), 32 bytes:
//! `(min.xyz, left_or_first)`, `(max.xyz, count)`; `count > 0` marks a leaf.
//! Unlike the `GDScript` builder (which only binned the widest axis to save
//! time), all three axes are binned: Rust is fast enough and the tree is better.

use glam::Vec3;

/// Number of SAH bins per axis.
pub const BIN_COUNT: usize = 16;
/// Maximum tree depth. The GPU traversal stack has 64 entries and near-first
/// traversal pushes at most one entry per level.
pub const MAX_DEPTH: u32 = 60;

/// Axis aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    /// Minimum corner.
    pub min: Vec3,
    /// Maximum corner.
    pub max: Vec3,
}

impl Aabb {
    /// The empty box (inverted, grows to fit the first point).
    pub const EMPTY: Self = Self { min: Vec3::splat(f32::INFINITY), max: Vec3::splat(f32::NEG_INFINITY) };

    /// Creates a box from two corners.
    #[must_use]
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    /// Grows the box to include `p`.
    pub fn grow_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    /// Grows the box to include `b`.
    pub fn grow(&mut self, b: &Aabb) {
        self.min = self.min.min(b.min);
        self.max = self.max.max(b.max);
    }

    /// True when the box contains nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    /// Half of the surface area (the SAH only needs ratios).
    #[must_use]
    pub fn half_area(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let e = self.max - self.min;
        e.x * e.y + e.y * e.z + e.z * e.x
    }

    /// Centre of the box.
    #[must_use]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    /// Slab test: entry distance in `[0, tmax]`, or `None` when missed.
    #[must_use]
    pub fn intersect(&self, origin: Vec3, inv_dir: Vec3, tmax: f32) -> Option<f32> {
        let t0 = (self.min - origin) * inv_dir;
        let t1 = (self.max - origin) * inv_dir;
        let tnear = t0.min(t1).max_element().max(0.0);
        // Ize 2013: enlarge the exit distance by 1 + 2 gamma(3) against rounding.
        let tfar = (t0.max(t1).min_element() * 1.000_000_4).min(tmax);
        (tnear <= tfar).then_some(tnear)
    }
}

/// One BVH node, in the exact layout the GPU reads.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BvhNode {
    /// Minimum corner of the node bounds.
    pub min: [f32; 3],
    /// Interior node: index of the left child (the right child is `left + 1`).
    /// Leaf: index of the first item in [`Bvh::item_order`] order.
    pub left_or_first: u32,
    /// Maximum corner of the node bounds.
    pub max: [f32; 3],
    /// Number of items of a leaf, 0 for interior nodes.
    pub count: u32,
}

impl BvhNode {
    /// Bounds of the node.
    #[must_use]
    pub fn aabb(&self) -> Aabb {
        Aabb::new(Vec3::from(self.min), Vec3::from(self.max))
    }

    /// True for leaves.
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.count > 0
    }
}

/// A built hierarchy: nodes (root at index 0) and the leaf order of the items.
#[derive(Clone, Debug, Default)]
pub struct Bvh {
    /// Flat node array.
    pub nodes: Vec<BvhNode>,
    /// `item_order[k]` is the input index of the k-th item in leaf order.
    pub item_order: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Bin {
    bounds: Aabb,
    count: u32,
}

impl Bvh {
    /// Builds a BVH over items given by their bounding boxes.
    ///
    /// Leaves hold at most `max_leaf_items` items unless the items cannot be
    /// separated (identical centroids) or the depth limit is reached. An empty
    /// input produces a single placeholder node that must never be traversed
    /// (an inverted box passes the min/max slab test; the GPU checks the
    /// instance count first, and empty meshes are rejected by `Mesh::validate`).
    #[must_use]
    pub fn build(item_bounds: &[Aabb], max_leaf_items: usize) -> Self {
        let n = item_bounds.len();
        let max_leaf = max_leaf_items.max(1);
        let mut order: Vec<u32> = (0..n as u32).collect();
        let centroids: Vec<Vec3> = item_bounds.iter().map(Aabb::center).collect();
        let mut nodes: Vec<BvhNode> = Vec::with_capacity(2 * n.max(1));
        nodes.push(BvhNode::default());
        if n == 0 {
            // Empty tree: an inverted box is rejected by the slab test (tnear > tfar).
            nodes[0] = BvhNode { min: [f32::MAX; 3], max: [-f32::MAX; 3], left_or_first: 0, count: 0 };
            return Self { nodes, item_order: order };
        }
        // (node index, first item, item count, depth)
        let mut stack: Vec<(usize, usize, usize, u32)> = vec![(0, 0, n, 0)];
        while let Some((node, first, count, depth)) = stack.pop() {
            let items = &mut order[first..first + count];
            let mut bounds = Aabb::EMPTY;
            let mut cbounds = Aabb::EMPTY;
            for &i in items.iter() {
                bounds.grow(&item_bounds[i as usize]);
                cbounds.grow_point(centroids[i as usize]);
            }
            let make_leaf = |nodes: &mut Vec<BvhNode>| {
                nodes[node] = BvhNode { min: bounds.min.into(), max: bounds.max.into(), left_or_first: first as u32, count: count as u32 };
            };
            if count <= 1 || depth >= MAX_DEPTH {
                make_leaf(&mut nodes);
                continue;
            }
            let split = Self::find_split(items, item_bounds, &centroids, &cbounds);
            let leaf_cost = count as f32;
            let mid = match split {
                Some((axis, pos, cost)) if cost < leaf_cost || count > max_leaf => {
                    let mid = partition(items, |i| centroids[i as usize][axis] < pos);
                    if mid == 0 || mid == count {
                        // Rounding put everything on one side: median split along the axis.
                        items.sort_unstable_by(|&a, &b| centroids[a as usize][axis].total_cmp(&centroids[b as usize][axis]));
                        count / 2
                    } else {
                        mid
                    }
                }
                // Centroids coincide: split arbitrarily (still a valid tree).
                None if count > max_leaf => count / 2,
                _ => {
                    make_leaf(&mut nodes);
                    continue;
                }
            };
            let left = nodes.len();
            nodes.push(BvhNode::default());
            nodes.push(BvhNode::default());
            nodes[node] = BvhNode { min: bounds.min.into(), max: bounds.max.into(), left_or_first: left as u32, count: 0 };
            stack.push((left + 1, first + mid, count - mid, depth + 1));
            stack.push((left, first, mid, depth + 1));
        }
        Self { nodes, item_order: order }
    }

    /// Best binned SAH split: `(axis, split position, cost)` with the cost
    /// expressed in units of the parent's item intersection cost.
    fn find_split(items: &[u32], item_bounds: &[Aabb], centroids: &[Vec3], cbounds: &Aabb) -> Option<(usize, f32, f32)> {
        let mut best: Option<(usize, f32, f32)> = None;
        let parent_area = {
            let mut b = Aabb::EMPTY;
            for &i in items {
                b.grow(&item_bounds[i as usize]);
            }
            b.half_area().max(1e-30)
        };
        #[allow(clippy::needless_range_loop)] // `axis` indexes vectors, not `centroids`
        for axis in 0..3 {
            let lo = cbounds.min[axis];
            let hi = cbounds.max[axis];
            if hi - lo <= 1e-12 * (hi.abs() + lo.abs()).max(1.0) {
                continue;
            }
            let scale = BIN_COUNT as f32 / (hi - lo);
            let mut bins = [Bin { bounds: Aabb::EMPTY, count: 0 }; BIN_COUNT];
            for &i in items {
                let b = (((centroids[i as usize][axis] - lo) * scale) as usize).min(BIN_COUNT - 1);
                bins[b].count += 1;
                bins[b].bounds.grow(&item_bounds[i as usize]);
            }
            // Sweep from the right to get the area and count of every right side.
            let mut right_area = [0.0_f32; BIN_COUNT];
            let mut right_count = [0_u32; BIN_COUNT];
            let mut acc = Aabb::EMPTY;
            let mut cnt = 0;
            for b in (1..BIN_COUNT).rev() {
                acc.grow(&bins[b].bounds);
                cnt += bins[b].count;
                right_area[b] = acc.half_area();
                right_count[b] = cnt;
            }
            let mut left = Aabb::EMPTY;
            let mut left_count = 0;
            for b in 0..BIN_COUNT - 1 {
                left.grow(&bins[b].bounds);
                left_count += bins[b].count;
                let rc = right_count[b + 1];
                if left_count == 0 || rc == 0 {
                    continue;
                }
                let cost = 1.0 + (left.half_area() * left_count as f32 + right_area[b + 1] * rc as f32) / parent_area;
                if best.is_none_or(|(_, _, c)| cost < c) {
                    best = Some((axis, lo + (b + 1) as f32 / scale, cost));
                }
            }
        }
        best
    }

    /// Closest hit of a ray. `hit_item(item, tmax)` tests one item and returns
    /// its hit distance when it is closer than `tmax`. Returns `(t, item)`.
    pub fn closest_hit(&self, origin: Vec3, dir: Vec3, tmax: f32, mut hit_item: impl FnMut(u32, f32) -> Option<f32>) -> Option<(f32, u32)> {
        let inv = safe_inverse(dir);
        let mut best: Option<(f32, u32)> = None;
        let mut tbest = tmax;
        let mut stack = [0_u32; 64];
        let mut sp = 0;
        let mut node = 0_u32;
        loop {
            let n = self.nodes[node as usize];
            if n.is_leaf() {
                for k in n.left_or_first..n.left_or_first + n.count {
                    let item = self.item_order[k as usize];
                    if let Some(t) = hit_item(item, tbest) {
                        if t < tbest {
                            tbest = t;
                            best = Some((t, item));
                        }
                    }
                }
            } else {
                let l = n.left_or_first;
                let tl = self.nodes[l as usize].aabb().intersect(origin, inv, tbest);
                let tr = self.nodes[l as usize + 1].aabb().intersect(origin, inv, tbest);
                match (tl, tr) {
                    (Some(a), Some(b)) => {
                        let (near, far) = if a <= b { (l, l + 1) } else { (l + 1, l) };
                        stack[sp] = far;
                        sp += 1;
                        node = near;
                        continue;
                    }
                    (Some(_), None) => {
                        node = l;
                        continue;
                    }
                    (None, Some(_)) => {
                        node = l + 1;
                        continue;
                    }
                    (None, None) => {}
                }
            }
            if sp == 0 {
                return best;
            }
            sp -= 1;
            node = stack[sp];
        }
    }

    /// Tree depth (number of nodes on the longest root-to-leaf path).
    #[must_use]
    pub fn depth(&self) -> u32 {
        fn rec(nodes: &[BvhNode], i: usize) -> u32 {
            let n = nodes[i];
            if n.is_leaf() || (n.count == 0 && n.left_or_first == 0) {
                1
            } else {
                1 + rec(nodes, n.left_or_first as usize).max(rec(nodes, n.left_or_first as usize + 1))
            }
        }
        rec(&self.nodes, 0)
    }
}

/// Reorders `items` so that every element satisfying `pred` comes first and
/// returns how many do.
fn partition(items: &mut [u32], pred: impl Fn(u32) -> bool) -> usize {
    let mut i = 0;
    for j in 0..items.len() {
        if pred(items[j]) {
            items.swap(i, j);
            i += 1;
        }
    }
    i
}

/// Component-wise `1 / d` that avoids infinities for axis-parallel rays.
#[must_use]
pub fn safe_inverse(d: Vec3) -> Vec3 {
    const EPS: f32 = 1e-12;
    let f = |x: f32| {
        if x.abs() > EPS {
            x
        } else if x >= 0.0 {
            EPS
        } else {
            -EPS
        }
    };
    Vec3::new(1.0 / f(d.x), 1.0 / f(d.y), 1.0 / f(d.z))
}

/// Möller–Trumbore ray/triangle test ("Fast, Minimum Storage Ray/Triangle
/// Intersection", 1997). Returns `(t, b1, b2)`; `dir` need not be normalized.
#[must_use]
pub fn intersect_triangle(origin: Vec3, dir: Vec3, p0: Vec3, p1: Vec3, p2: Vec3, tmax: f32) -> Option<(f32, f32, f32)> {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let pvec = dir.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-20 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - p0;
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = dir.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    (t > 0.0 && t < tmax).then_some((t, u, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic generator (`SplitMix64`) for tests.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
        }
        fn vec(&mut self) -> Vec3 {
            Vec3::new(self.next(), self.next(), self.next())
        }
    }

    fn random_triangles(n: usize, rng: &mut Rng) -> Vec<[Vec3; 3]> {
        (0..n)
            .map(|_| {
                let c = rng.vec() * 20.0 - 10.0;
                [c + rng.vec() - 0.5, c + rng.vec() - 0.5, c + rng.vec() - 0.5]
            })
            .collect()
    }

    #[test]
    fn traversal_matches_brute_force() {
        let mut rng = Rng(7);
        let tris = random_triangles(2000, &mut rng);
        let bounds: Vec<Aabb> = tris
            .iter()
            .map(|t| {
                let mut b = Aabb::EMPTY;
                for p in t {
                    b.grow_point(*p);
                }
                b
            })
            .collect();
        let bvh = Bvh::build(&bounds, 4);
        assert!(bvh.depth() <= MAX_DEPTH + 1);
        // Every item appears exactly once.
        let mut seen = vec![false; tris.len()];
        for &i in &bvh.item_order {
            assert!(!seen[i as usize]);
            seen[i as usize] = true;
        }
        for _ in 0..500 {
            let o = rng.vec() * 30.0 - 15.0;
            let d = (rng.vec() - 0.5).normalize();
            let brute = tris
                .iter()
                .enumerate()
                .filter_map(|(i, t)| intersect_triangle(o, d, t[0], t[1], t[2], f32::MAX).map(|h| (h.0, i as u32)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let fast = bvh.closest_hit(o, d, f32::MAX, |i, tmax| {
                let t = &tris[i as usize];
                intersect_triangle(o, d, t[0], t[1], t[2], tmax).map(|h| h.0)
            });
            assert_eq!(brute.map(|b| b.1), fast.map(|f| f.1));
        }
    }

    #[test]
    fn empty_and_single() {
        let empty = Bvh::build(&[], 4);
        assert_eq!(empty.nodes.len(), 1);
        assert!(empty.item_order.is_empty());
        let one = Bvh::build(&[Aabb::new(Vec3::ZERO, Vec3::ONE)], 4);
        assert_eq!(one.nodes.len(), 1);
        assert_eq!(one.nodes[0].count, 1);
    }

    #[test]
    fn identical_centroids_terminate() {
        let b = vec![Aabb::new(Vec3::ZERO, Vec3::ONE); 1000];
        let bvh = Bvh::build(&b, 4);
        assert!(bvh.depth() <= MAX_DEPTH + 1);
        let leaves: u32 = bvh.nodes.iter().filter(|n| n.is_leaf()).map(|n| n.count).sum();
        assert_eq!(leaves, 1000);
    }
}
