inline constexpr char retention_shader[] = R"wgsl(
// The producer and consumer run in distinct, ordered WebGPU passes. Bind grid
// as writable storage only outside the copy pass, where it is an indirect arg.
struct Capture {
    transaction: vec2<u32>,
    device_epoch: vec2<u32>,
    prefix_revision: vec2<u32>,
    graph_revision: vec2<u32>,
    model_generation: u32,
    cache_generation: u32,
    index: u32,
    position: u32,
    tag: u32,
    batches: u32,
    words: u32,
    source_word: u32,
    require_denied: u32,
    pad: u32,
}
const STAGE_WORDS = 83u;
const COMPLETE = 1u;
const EOG = 3u;
const VERSION = 0x514c4301u;
const TILE_WORDS = 1024u;

@group(0) @binding(0) var<uniform> capture: Capture;
@group(0) @binding(1) var<storage, read> receipts: array<u32>;
@group(0) @binding(2) var<storage, read> successor_gate: array<u32>;
@group(0) @binding(3) var<storage, read_write> grid: array<u32, 3>;
@group(0) @binding(4) var<storage, read_write> finished_workgroups: atomic<u32>;
@group(0) @binding(5) var<storage, read_write> retained_stamp: array<u32, 16>;
@group(0) @binding(6) var<storage, read> source: array<u32>;
@group(0) @binding(7) var<storage, read_write> retained: array<u32>;
@group(0) @binding(8) var<storage, read> successor_lookup: array<u32>;

fn source_receipt_is_certified(slot: u32) -> bool {
    let status = receipts[slot + 12u];
    let input_stamp = receipts[slot + 10u];
    let output_stamp = receipts[slot + 11u];
    if (capture.words == 0u || capture.index >= 3u || capture.tag == 0u ||
        capture.batches == 0u || capture.batches > 67u ||
        (status != COMPLETE && status != EOG) ||
        receipts[slot] != capture.transaction.x || receipts[slot + 1u] != capture.transaction.y ||
        receipts[slot + 2u] != capture.device_epoch.x || receipts[slot + 3u] != capture.device_epoch.y ||
        receipts[slot + 4u] != capture.graph_revision.x || receipts[slot + 5u] != capture.graph_revision.y ||
        receipts[slot + 6u] != capture.model_generation || receipts[slot + 7u] != capture.cache_generation ||
        receipts[slot + 8u] != capture.index || receipts[slot + 9u] != capture.position ||
        input_stamp >> 18u != capture.tag || output_stamp >> 18u != capture.tag ||
        (input_stamp & 0x3ffffu) >= capture.words || (output_stamp & 0x3ffffu) >= capture.words ||
        receipts[slot + 13u] != capture.batches || receipts[slot + 14u] != 0u || receipts[slot + 15u] != 0u) {
        return false;
    }
    for (var i = 0u; i < 67u; i++) {
        if (receipts[slot + 16u + i] != select(0u, input_stamp, i < capture.batches)) { return false; }
    }
    return true;
}

@compute @workgroup_size(1)
fn schedule_capture() {
    grid[0] = 0u;
    grid[1] = 1u;
    grid[2] = 1u;
    atomicStore(&finished_workgroups, 0u);
    if ((capture.require_denied != 0u && (successor_gate[3] != 0u || successor_lookup[3] != 0u)) ||
        !source_receipt_is_certified(capture.index * STAGE_WORDS)) { return; }
    // If this row is being replaced, an interrupted copy cannot leave an old
    // stamp on the partially replaced row.
    retained_stamp[0] = 0u;
    grid[0] = 1u + (capture.words - 1u) / TILE_WORDS;
}

@compute @workgroup_size(128)
fn copy_logits(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let begin = group.x * TILE_WORDS + lane;
    for (var i = 0u; i < 8u; i++) {
        let word = begin + i * 128u;
        if (word < capture.words) { retained[word] = source[capture.source_word + word]; }
    }
    storageBarrier();
    if (lane == 0u) { atomicAdd(&finished_workgroups, 1u); }
}

@compute @workgroup_size(1)
fn finish_capture() {
    if (grid[0] == 0u || atomicLoad(&finished_workgroups) != grid[0]) { return; }
    let slot = capture.index * STAGE_WORDS;
    retained_stamp[0] = VERSION;
    retained_stamp[1] = capture.index + 1u;
    retained_stamp[2] = capture.transaction.x;
    retained_stamp[3] = capture.transaction.y;
    retained_stamp[4] = capture.device_epoch.x;
    retained_stamp[5] = capture.device_epoch.y;
    retained_stamp[6] = capture.prefix_revision.x;
    retained_stamp[7] = capture.prefix_revision.y;
    retained_stamp[8] = capture.graph_revision.x;
    retained_stamp[9] = capture.graph_revision.y;
    retained_stamp[10] = receipts[slot + 10u];
    retained_stamp[11] = receipts[slot + 11u];
    retained_stamp[12] = receipts[slot + 12u];
    retained_stamp[13] = capture.words;
    // The copy count and total launched workgroups are diagnostics for this lab.
    retained_stamp[14] += 1u;
    retained_stamp[15] += grid[0];
}
)wgsl";
