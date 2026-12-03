// =============================================================================
// args.wgsl - turns the active pixel count of the adaptive pass into the
// indirect dispatch arguments of the path tracing pass (64 pixels per
// workgroup, split over x/y to respect the 65535 workgroups per dimension
// limit) and stores the count after the last row of the list for the tracer.
// =============================================================================

@group(1) @binding(0) var<storage, read> stats: array<u32, 8>;
@group(1) @binding(1) var<storage, read_write> dispatch_args: array<u32, 4>;
@group(1) @binding(2) var active_list: texture_storage_2d<r32uint, write>;

const GROUPS_X: u32 = 1024u;

@compute @workgroup_size(1, 1, 1)
fn main() {
    let count = stats[4];
    let groups = (count + 63u) / 64u;
    dispatch_args[0] = min(groups, GROUPS_X);
    dispatch_args[1] = (groups + GROUPS_X - 1u) / GROUPS_X;
    dispatch_args[2] = 1u;
    dispatch_args[3] = count;
    textureStore(active_list, vec2u(0u, u32(fp.resolution.y)), vec4u(count, 0u, 0u, 0u));
}
