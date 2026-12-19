enable subgroups;

struct Params {
    full_grid: u32,
    block_count: u32,
    visible_limit: u32,
    hidden_floor: u32,
    proof_word: u32,
};

@group(0) @binding(0) var<storage, read_write> states: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@group(0) @binding(2) var<storage, read_write> proof: array<atomic<u32>>;
struct ReplayDispatch {
    x: atomic<u32>,
    y: u32,
    z: u32,
};
@group(0) @binding(3) var<storage, read_write> replay_dispatch: ReplayDispatch;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> nonempty: array<u32, 128>;

// The T1 contract supplies one contiguous mask row and one existing tile-state word per block.
// The dispatch arguments are always fully initialized by this workgroup.
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lane: u32,
        @builtin(subgroup_id) subgroup_index: u32,
        @builtin(num_subgroups) subgroup_count: u32) {
    var live = 0u;
    for (var i = lane; i < params.block_count; i += 128u) {
        live += u32(states[i] != 0u);
    }
    let subtotal = subgroupAdd(live);
    if (subgroupElect()) {
        nonempty[subgroup_index] = subtotal;
    }
    workgroupBarrier();
    if (lane == 0u) {
        var live_count = 0u;
        for (var i = 0u; i < subgroup_count; i += 1u) {
            live_count += nonempty[i];
        }
        let input_large_enough = live_count * 32u >= params.visible_limit + params.hidden_floor;
        // The private-output route requires both complete F16 backing ranges.
        let has_proof = (atomicLoad(&proof[params.proof_word]) & 3u) == 0u;
        let use_finite = input_large_enough && has_proof;
        args[0] = select(params.full_grid, 0u, use_finite);
        args[1] = 1u;
        args[2] = 1u;
        args[3] = select(0u, params.full_grid, use_finite);
        args[4] = 1u;
        args[5] = 1u;
        atomicStore(&replay_dispatch.x, args[0]);
        replay_dispatch.y = 1u;
        replay_dispatch.z = 1u;
    }
}
