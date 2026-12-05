static constexpr const char * qwen4_compact_shader = R"WGSL(
const tile = 256u;
const lanes = 128u;
const retained = 64u;
const fan_in = 4u;
const top_k = 40u;

struct Ranked {
    key: u32,
    id: u32,
}

struct Params {
    vocab: u32,
    source_words: u32,
    lists: u32,
    low_tag: u32,
    high_tag: u32,
    selector_tag: u32,
    pad1: u32,
    pad2: u32,
}

struct Result {
    low_tag: u32,
    high_tag: u32,
    count: u32,
    valid: u32,
    entries: array<vec2u, top_k>,
}

@group(0) @binding(0) var<storage, read> logits: array<u32>;
// The same ping-pong buffer is an output and an input in the same compute pass.
@group(0) @binding(1) var<storage, read_write> input: array<Ranked>;
@group(0) @binding(2) var<storage, read_write> output: array<Ranked>;
@group(0) @binding(3) var<storage, read_write> invalid: atomic<u32>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage, read_write> result: Result;
@group(0) @binding(6) var<storage, read_write> bounds: array<u32>;
@group(0) @binding(7) var<storage, read_write> cutoff: u32;

var<workgroup> order: array<Ranked, tile>;
var<workgroup> ambiguous: atomic<u32>;
var<workgroup> maxima: array<u32, 1024>;

fn before(a: Ranked, b: Ranked) -> bool {
    return a.key > b.key || (a.key == b.key && a.id < b.id);
}

fn ranked(id: u32) -> Ranked {
    if (id >= params.vocab) {
        return Ranked(0u, id);
    }
    let bits = logits[params.source_words + id];
    let magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) {
        atomicOr(&invalid, 1u);
        return Ranked(0u, id);
    }
    let key = bits ^ select(0xffffffffu, 0x80000000u, (bits & 0x80000000u) == 0u);
    return Ranked(select(key, 0x80000000u, magnitude == 0u), id);
}

fn rank_tile_bounds(group: vec3u, lane: u32) {
    let id = group.x * tile + 2u * lane;
    maxima[lane] = max(ranked(id).key, ranked(id + 1u).key);
    workgroupBarrier();
    for (var stride = lanes / 2u; stride != 0u; stride /= 2u) {
        if (lane < stride) {
            maxima[lane] = max(maxima[lane], maxima[lane + stride]);
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        bounds[group.x] = maxima[0];
    }
}

fn rank_select_cutoff(lane: u32) {
    for (var i = lane; i < 1024u; i += lanes) {
        maxima[i] = 0u;
        if (i < params.lists) {
            maxima[i] = bounds[i];
        }
    }
    workgroupBarrier();
    for (var span = 2u; span <= 1024u; span *= 2u) {
        for (var stride = span / 2u; stride != 0u; stride /= 2u) {
            for (var pair = lane; pair < 512u; pair += lanes) {
                let i = 2u * pair - (pair & (stride - 1u));
                let j = i + stride;
                let a = maxima[i];
                let b = maxima[j];
                let descending = (i & span) == 0u;
                maxima[i] = select(min(a, b), max(a, b), descending);
                maxima[j] = select(max(a, b), min(a, b), descending);
            }
            workgroupBarrier();
        }
    }
    if (lane == 0u) {
        // At least 41 distinct tokens are already at or above this value,
        // since each tile contributes a different token.
        cutoff = maxima[top_k];
    }
}

fn rank_tiles(group: vec3u, lane: u32) {
    if (lane == 0u) {
        maxima[0] = u32(params.lists > top_k && bounds[group.x] < cutoff);
    }
    if (workgroupUniformLoad(&maxima[0]) != 0u) {
        if (lane < retained) {
            output[group.x * retained + lane] = Ranked(0u, 0xffffffffu);
        }
        return;
    }
    let base = group.x * tile + 2u * lane;
    order[2u * lane] = ranked(base);
    order[2u * lane + 1u] = ranked(base + 1u);
    workgroupBarrier();
    for (var span = 2u; span <= tile; span *= 2u) {
        for (var stride = span / 2u; stride != 0u; stride /= 2u) {
            let i = 2u * lane - (lane & (stride - 1u));
            let j = i + stride;
            let a = order[i];
            let b = order[j];
            if (before(b, a) == ((i & span) == 0u)) {
                order[i] = b;
                order[j] = a;
            }
            workgroupBarrier();
        }
    }
    if (lane < retained) {
        output[group.x * retained + lane] = order[lane];
    }
}

fn precedes_in_list(value: Ranked, base: u32) -> u32 {
    var lo = 0u;
    var hi = retained;
    while (lo < hi) {
        let middle = (lo + hi) / 2u;
        if (before(input[base + middle], value)) {
            lo = middle + 1u;
        } else {
            hi = middle;
        }
    }
    return lo;
}

fn merge_entry(group: u32, index: u32) {
    let first = group * fan_in;
    let list = first + index / retained;
    if (list >= params.lists) {
        return;
    }
    let value = input[list * retained + index % retained];
    if (value.key == 0u) {
        return;
    }
    var rank = index % retained;
    for (var other = first; other < min(first + fan_in, params.lists); other++) {
        if (other != list) {
            rank += precedes_in_list(value, other * retained);
        }
    }
    // Every entry has a unique ordered pair of score and vocabulary index.
    if (rank < retained) {
        output[group * retained + rank] = value;
    }
}

fn rank_merge(group: vec3u, lane: u32) {
    if (lane < retained) {
        output[group.x * retained + lane] = Ranked(0u, 0xffffffffu);
    }
    storageBarrier();
    merge_entry(group.x, lane);
    merge_entry(group.x, lane + lanes);
}

fn rank_pack(lane: u32) {
    let count = min(params.vocab, top_k);
    if (lane == 0u) {
        atomicStore(&ambiguous, atomicLoad(&invalid));
    }
    workgroupBarrier();
    // A tie within the selected set or across its last rank would be resolved
    // by the host partial_sort implementation. Keep that path for ties.
    if (lane > 0u && lane <= count && lane < params.vocab) {
        if (input[lane - 1u].key == input[lane].key) {
            atomicOr(&ambiguous, 1u);
        }
    }
    if (lane < top_k) {
        var entry = vec2u(0u);
        if (lane < count && input[lane].id < params.vocab) {
            let id = input[lane].id;
            entry = vec2u(id, logits[params.source_words + id]);
        }
        result.entries[lane] = entry;
    }
    workgroupBarrier();
    if (lane == 0u) {
        result.low_tag = params.low_tag;
        result.high_tag = params.high_tag;
        result.count = count;
        result.valid = u32(atomicLoad(&ambiguous) == 0u);
    }
}

@compute @workgroup_size(lanes)
fn tile_bounds(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    rank_tile_bounds(group, lane);
}

@compute @workgroup_size(lanes)
fn select_cutoff(@builtin(local_invocation_index) lane: u32) {
    rank_select_cutoff(lane);
}

@compute @workgroup_size(lanes)
fn tiles(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    rank_tiles(group, lane);
}

@compute @workgroup_size(lanes)
fn merge(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    rank_merge(group, lane);
}

@compute @workgroup_size(64)
fn pack(@builtin(local_invocation_index) lane: u32) {
    rank_pack(lane);
}
)WGSL";

static constexpr const char * qwen4_compact_following_entries = R"WGSL(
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
)WGSL";
