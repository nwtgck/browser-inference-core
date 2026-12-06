
struct Admission {
    token: u32,
    stamp: u32,
    found: u32,
    ready: u32,
}

@group(0) @binding(8) var<uniform> admission: Admission;

fn following_admitted() -> bool {
    return admission.found == 1u && admission.ready == 1u &&
           (admission.stamp >> 18u) == params.selector_tag &&
           (admission.stamp & 0x3ffffu) == admission.token && admission.token < params.vocab;
}

// The header and params are uniform for the whole dispatch. On a miss these
// entry points return before a storage access or a workgroup barrier.
@compute @workgroup_size(lanes)
fn following_tile_bounds(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if (following_admitted()) { rank_tile_bounds(group, lane); }
}

@compute @workgroup_size(lanes)
fn following_select_cutoff(@builtin(local_invocation_index) lane: u32) {
    if (following_admitted()) { rank_select_cutoff(lane); }
}

@compute @workgroup_size(lanes)
fn following_tiles(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if (following_admitted()) { rank_tiles(group, lane); }
}

@compute @workgroup_size(lanes)
fn following_merge(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if (following_admitted()) { rank_merge(group, lane); }
}

@compute @workgroup_size(64)
fn following_pack(@builtin(local_invocation_index) lane: u32) {
    if (following_admitted()) { rank_pack(lane); }
}
