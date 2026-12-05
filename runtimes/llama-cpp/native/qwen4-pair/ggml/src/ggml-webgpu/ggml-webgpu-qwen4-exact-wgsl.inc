static constexpr const char * exact_shader = R"WGSL(struct Pair {
    key: u32,
    inverse_id: u32,
}

struct Params {
    vocab: u32,
    groups: u32,
    source_offset: u32,
    padding: u32,
}

struct Admission {
    token: u32,
    stamp: u32,
    found: u32,
    ready: u32,
}

override WIDTH: u32 = 128u;
override VALUES_PER_LANE: u32 = 8u;

@group(0) @binding(0) var<storage, read> logits: array<u32>;
@group(0) @binding(1) var<storage, read_write> partials: array<Pair>;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<uniform> admission: Admission;

var<workgroup> winners: array<Pair, WIDTH>;

fn rank(bits: u32, id: u32) -> Pair {
    let magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) {
        // CPU starts at token zero. A NaN there prevents all replacements.
        return Pair(select(0u, 0xffffffffu, id == 0u), ~id);
    }
    let sign = bits & 0x80000000u;
    let order = bits ^ select(0xffffffffu, 0x80000000u, sign == 0u);
    return Pair(select(order, 0x80000000u, magnitude == 0u), ~id);
}

fn best(a: Pair, b: Pair) -> Pair {
    let pick_b = b.key > a.key || (b.key == a.key && b.inverse_id > a.inverse_id);
    return Pair(select(a.key, b.key, pick_b), select(a.inverse_id, b.inverse_id, pick_b));
}

fn reduce(lane: u32, candidate: Pair) {
    winners[lane] = candidate;
    workgroupBarrier();
    for (var step = WIDTH / 2u; step > 0u; step /= 2u) {
        if (lane < step) {
            winners[lane] = best(winners[lane], winners[lane + step]);
        }
        workgroupBarrier();
    }
}

fn from_logits(group: u32, lane: u32) -> Pair {
    let begin = group * WIDTH * VALUES_PER_LANE;
    var winner = Pair(0u, 0u);
    for (var i = 0u; i < VALUES_PER_LANE; i++) {
        let token = begin + i * WIDTH + lane;
        if (token < params.vocab) {
            winner = best(winner, rank(logits[params.source_offset + token], token));
        }
    }
    return winner;
}

fn from_partials(lane: u32) -> Pair {
    var winner = Pair(0u, 0u);
    for (var i = lane; i < params.groups; i += WIDTH) {
        winner = best(winner, partials[i]);
    }
    return winner;
}

@compute @workgroup_size(WIDTH)
fn stage_one(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    reduce(lane, from_logits(group.x, lane));
    if (lane == 0u) {
        partials[group.x] = winners[0];
    }
}

@compute @workgroup_size(WIDTH)
fn stage_two(@builtin(local_invocation_index) lane: u32) {
    reduce(lane, from_partials(lane));
    if (lane == 0u) {
        result[0] = ~winners[0].inverse_id;
        result[1] = (params.padding << 18u) | result[0];
    }
}

@compute @workgroup_size(WIDTH)
fn following_one(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if (admission.ready == 0u || (admission.stamp >> 18u) != params.padding) { return; }
    reduce(lane, from_logits(group.x, lane));
    if (lane == 0u) {
        partials[group.x] = winners[0];
    }
}

@compute @workgroup_size(WIDTH)
fn following_two(@builtin(local_invocation_index) lane: u32) {
    if (admission.ready == 0u || (admission.stamp >> 18u) != params.padding) { return; }
    reduce(lane, from_partials(lane));
    if (lane == 0u) {
        result[0] = ~winners[0].inverse_id;
        result[1] = (params.padding << 18u) | result[0];
    }
}
)WGSL";
