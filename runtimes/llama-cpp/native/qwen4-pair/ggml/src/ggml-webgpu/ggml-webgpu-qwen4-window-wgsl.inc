static constexpr char qwen4_window_shader[] = R"WGSL(
const SLOT_WORDS = 83u;
const HEADER_WORDS = 16u;
const PROGRESS_WORDS = 67u;
const TOKEN_MASK = 0x3ffffu;
const COMPLETE = 1u;
const MISS = 2u;
const EOG = 3u;

@group(0) @binding(0) var<uniform> plan: array<vec4<u32>, 9>;
@group(0) @binding(1) var<storage, read> base: array<u32>;
@group(0) @binding(2) var<storage, read_write> receipts: array<u32>;
@group(0) @binding(3) var<storage, read> checkpoint: array<u32>;
@group(0) @binding(4) var<storage, read_write> lookup_params: array<u32>;
@group(0) @binding(5) var<storage, read_write> selector: array<u32>;
@group(0) @binding(6) var<storage, read_write> backup_stamp: array<u32>;
@group(0) @binding(7) var<storage, read> lookup: array<u32>;
@group(0) @binding(8) var<storage, read_write> gate: array<u32>;
@group(0) @binding(9) var<storage, read> progress: array<u32>;
@group(0) @binding(10) var<storage, read> winner: array<u32>;

fn plan_word(i: u32) -> u32 { return plan[i / 4u][i % 4u]; }
fn stamp(tag: u32, token: u32) -> u32 { return (tag << 18u) | token; }

fn is_eog(token: u32) -> bool {
    for (var i = 0u; i < plan_word(16u); i++) {
        if (plan_word(17u + i) == token) { return true; }
    }
    return false;
}

@compute @workgroup_size(1)
fn advance() {
    selector[0] = 0u;
    selector[1] = 0u;
    backup_stamp[0] = 0u;
    if (checkpoint[0] != plan_word(0u) || checkpoint[1] != plan_word(1u)) { return; }

    let index = plan_word(8u);
    let prior_tag = plan_word(11u);
    var token = base[0];
    var older = plan_word(14u);
    var recent = plan_word(15u);
    if (index == 0u) {
        if (base[1] != stamp(prior_tag, token)) { return; }
    } else {
        let prior = (index - 1u) * SLOT_WORDS;
        if (receipts[prior] != plan_word(0u) || receipts[prior + 1u] != plan_word(1u) ||
            receipts[prior + 2u] != plan_word(2u) || receipts[prior + 3u] != plan_word(3u) ||
            receipts[prior + 6u] != plan_word(6u) || receipts[prior + 7u] != plan_word(7u) ||
            receipts[prior + 8u] + 1u != index || receipts[prior + 9u] + 1u != plan_word(9u) ||
            receipts[prior + 12u] != COMPLETE || receipts[prior + 10u] >> 18u != prior_tag ||
            receipts[prior + 11u] >> 18u != prior_tag) { return; }
        token = receipts[prior + 11u] & TOKEN_MASK;
        recent = receipts[prior + 10u] & TOKEN_MASK;
        older = plan_word(15u);
        if (index > 1u) { older = receipts[prior - SLOT_WORDS + 10u] & TOKEN_MASK; }
    }
    if (token >= plan_word(13u) || is_eog(token)) { return; }
    let value = stamp(plan_word(10u), token);
    selector[0] = token;
    selector[1] = value;
    backup_stamp[0] = value;
    lookup_params[4] = recent;
    lookup_params[5] = older;
}

@compute @workgroup_size(1)
fn qualify() {
    // The product lookup keeps a useful input stamp on row misses. The graph's
    // completion source is separate so a suppressed batch copies zero.
    let valid = selector[1] != 0u && lookup[0] == selector[0] && lookup[1] == selector[1] &&
                selector[1] >> 18u == plan_word(10u) && lookup[2] == 1u && lookup[3] == 1u;
    gate[0] = select(0u, selector[0], valid);
    gate[1] = select(0u, selector[1], valid);
    gate[2] = u32(valid);
    gate[3] = u32(valid);
}

@compute @workgroup_size(1)
fn certify() {
    let token = selector[0];
    let input_stamp = selector[1];
    if (input_stamp == 0u || token >= plan_word(13u) || input_stamp != stamp(plan_word(10u), token) ||
        lookup[0] != token || lookup[1] != input_stamp || lookup[2] != lookup[3] || lookup[3] > 1u) { return; }

    let ready = lookup[3] == 1u;
    if (gate[3] != u32(ready) || gate[1] != select(0u, input_stamp, ready)) { return; }
    let count = select(0u, plan_word(12u), ready);
    for (var i = 0u; i < PROGRESS_WORDS; i++) {
        if (progress[plan_word(33u) + i] != select(0u, input_stamp, i < count)) { return; }
    }
    var output_stamp = 0xffffffffu;
    var terminal = MISS;
    if (ready) {
        if (winner[0] >= plan_word(13u) || winner[1] != stamp(plan_word(10u), winner[0])) { return; }
        output_stamp = winner[1];
        terminal = select(COMPLETE, EOG, is_eog(winner[0]));
    }
    let offset = plan_word(8u) * SLOT_WORDS;
    for (var i = 0u; i < 10u; i++) { receipts[offset + i] = plan_word(i); }
    receipts[offset + 10u] = input_stamp;
    receipts[offset + 11u] = output_stamp;
    receipts[offset + 12u] = terminal;
    receipts[offset + 13u] = count;
    for (var i = 0u; i < count; i++) { receipts[offset + HEADER_WORDS + i] = progress[plan_word(33u) + i]; }
}
)WGSL";
