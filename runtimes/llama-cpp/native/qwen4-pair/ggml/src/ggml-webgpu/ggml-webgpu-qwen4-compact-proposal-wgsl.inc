static constexpr const char * qwen4_compact_proposal_entries = R"WGSL(
const token_mask = 0x3ffffu;

struct Request {
    low_tag: u32,
    high_tag: u32,
    vocabulary: u32,
    stamp_tag: u32,
    draw: f32,
    top_p: f32,
    temperature: f32,
    reserved: u32,
}

@group(0) @binding(9) var<uniform> request: Request;
@group(0) @binding(10) var<storage, read_write> winner: vec2u;

// This token only proposes the next graph's input. The host still resolves the
// original compact packet with its authoritative sampler before publication.
fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7fffffffu) < 0x7f800000u;
}

fn select_from_packet() {
    winner = vec2u(0xffffffffu, 0u);
    let count = min(request.vocabulary, top_k);
    if (request.reserved != 0u || count == 0u || request.vocabulary > token_mask + 1u ||
        request.stamp_tag == 0u || request.stamp_tag > 0x3fffu ||
        result.low_tag != request.low_tag || result.high_tag != request.high_tag ||
        ((request.low_tag | request.high_tag) == 0u) ||
        result.count != count || result.valid != 1u ||
        !finite(request.temperature) || !(request.temperature > 0.0) ||
        !finite(request.top_p) || request.top_p < 0.0 || request.top_p > 1.0 ||
        !finite(request.draw) || request.draw < 0.0 || request.draw > 1.0) {
        return;
    }
    let maximum = bitcast<f32>(result.entries[0].y);
    var last = maximum;
    for (var i = 0u; i < count; i++) {
        let logits = bitcast<f32>(result.entries[i].y);
        if (result.entries[i].x >= request.vocabulary || !finite(logits) || (i > 0u && !(logits < last))) {
            return;
        }
        last = logits;
    }

    var weights: array<f32, top_k>;
    var kept = count;
    if (request.top_p < 1.0) {
        var total = 0.0;
        for (var i = 0u; i < count; i++) {
            weights[i] = exp(bitcast<f32>(result.entries[i].y) - maximum);
            total += weights[i];
        }
        var cumulative = 0.0;
        for (var i = 0u; i < count; i++) {
            cumulative += weights[i] / total;
            if (cumulative >= request.top_p) {
                kept = i + 1u;
                break;
            }
        }
    }

    var selected = 0u;
    if (kept > 1u) {
        let scaled_maximum = maximum / request.temperature;
        if (!finite(scaled_maximum)) { return; }
        var total = 0.0;
        for (var i = 0u; i < kept; i++) {
            let scaled = bitcast<f32>(result.entries[i].y) / request.temperature;
            if (!finite(scaled)) { return; }
            weights[i] = exp(scaled - scaled_maximum);
            total += weights[i];
        }
        let threshold = total * request.draw;
        var cumulative = 0.0;
        selected = kept - 1u;
        for (var i = 0u; i < kept; i++) {
            cumulative += weights[i];
            if (cumulative >= threshold) {
                selected = i;
                break;
            }
        }
    }
    let token = result.entries[selected].x;
    winner = vec2u(token, (request.stamp_tag << 18u) | token);
}

@compute @workgroup_size(1)
fn propose_only() {
    select_from_packet();
}

@compute @workgroup_size(64)
fn pack_and_propose(@builtin(local_invocation_index) lane: u32) {
    rank_pack(lane);
    storageBarrier();
    if (lane == 0u) {
        if (request.vocabulary == params.vocab) {
            select_from_packet();
        } else {
            winner = vec2u(0xffffffffu, 0u);
        }
    }
}

@compute @workgroup_size(64)
fn following_pack_and_propose(@builtin(local_invocation_index) lane: u32) {
    if (!following_admitted()) {
        if (lane == 0u) { winner = vec2u(0xffffffffu, 0u); }
        return;
    }
    rank_pack(lane);
    storageBarrier();
    if (lane == 0u) {
        if (request.vocabulary == params.vocab && request.stamp_tag == params.selector_tag) {
            select_from_packet();
        } else {
            winner = vec2u(0xffffffffu, 0u);
        }
    }
}
)WGSL";
