diagnostic(off, subgroup_uniformity);
enable f16;
enable subgroups;







// Just a very small float value.
const FLOAT_MIN: f32 = -1.0e9;

struct Params {
    offset_q: u32,
    offset_k: u32,
    offset_v: u32,
    offset_mask: u32,
    offset_sinks: u32,
    offset_dst: u32,

    // shapes of Q/K/V
    n_heads: u32,
    seq_len_q: u32,
    seq_len_kv: u32,

    // strides (in elements)
    stride_q1: u32,
    stride_q2: u32,
    stride_q3: u32,
    stride_k1: u32,
    stride_k2: u32,
    stride_k3: u32,
    stride_v1: u32,
    stride_v2: u32,
    stride_v3: u32,
    stride_mask3: u32,
    stride_mask2: u32,
    mask_ne2: u32,
    mask_ne3: u32,

    // repeat factors for K/V, e.g., MHA vs. MQA vs. GQA
    q_per_kv: u32,

    // softmax params
    scale: f32,
    max_bias: f32,
    logit_softcap: f32,
    n_head_log2: f32,
    m0: f32,
    m1: f32,

    blk_base: u32,
    blk_nblk0: u32,
    blk_nblk1: u32,

    tmp_data_base: u32,
    tmp_stats_base: u32,
    nwg: u32,
};

@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> K: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<f16>>;

@group(0) @binding(3) var<storage, read_write> mask: array<f16>;


@group(0) @binding((3 + 1)) var<storage, read_write> blk: array<u32>;

@group(0) @binding(((3 + 1) + 1)) var<storage, read_write> tmp: array<f32>;

@group(0) @binding((((3 + 1) + 1) + 1)) var<storage, read_write> dst: array<vec4<f32>>;

struct ReplayDispatch {
    x: atomic<u32>,
    y: u32,
    z: u32,
};
@group(0) @binding(7) var<storage, read_write> replay_dispatch: ReplayDispatch;
@group(0) @binding(8) var<uniform> params: Params;

// Eight heads share raw K/V packets, while only their
// original PV owner lanes retain O in registers across the physical tiles.
const HEADS: u32 = 8u;
const DIM: u32 = 256u;
const TILE: u32 = 32u;
const CHUNKS: u32 = 64u;
const ROW_WORDS: u32 = 129u;
var<workgroup> kv_bits: array<u32, TILE * ROW_WORDS>;
var<workgroup> queries: array<f32, HEADS * DIM>;
var<workgroup> probabilities: array<f32, HEADS * TILE>;
var<workgroup> masks: array<f32, TILE>;
var<workgroup> block_states: vec2<u32>;

fn load_packet(row: u32, chunk: u32) -> vec4<f32> {
    let base = row * ROW_WORDS + chunk * 2u;
    return vec4<f32>(bitcast<vec4<f16>>(vec2<u32>(kv_bits[base], kv_bits[base + 1u])));
}

fn term(row: u32, score_base: u32, apply_mask: bool) -> f32 {
    var value = probabilities[score_base + row] * params.scale;
    if (apply_mask) { value += masks[row]; }
    return value;
}

fn softmax(score_base: u32, kv_tile: u32,
           lane: u32, prev_max: f32, exp_sum: f32, apply_mask: bool) -> vec3<f32> {
    var final_max = prev_max;
    for (var offset = 0u; offset < TILE; offset += 32u) {
        let row = offset + lane;
        var value = FLOAT_MIN;
        if (kv_tile + row < params.seq_len_kv && row < TILE) {
            value = term(row, score_base, apply_mask);
        }
        final_max = subgroupMax(max(final_max, value));
    }
    var total_exp_term = 0.0;
    for (var offset = 0u; offset < TILE; offset += 32u) {
        let row = offset + lane;
        var p = 0.0;
        if (kv_tile + row < params.seq_len_kv && row < TILE) {
            p = exp(term(row, score_base, apply_mask) - final_max);
        }
        total_exp_term += subgroupAdd(p);
        if (row < TILE) { probabilities[score_base + row] = p; }
    }
    let cur_exp = exp(prev_max - final_max);
    return vec3<f32>(final_max, exp_sum * cur_exp + total_exp_term, cur_exp);
}

@compute @workgroup_size(256u)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(local_invocation_index) local_x: u32,
        @builtin(subgroup_id) head_local: u32,
        @builtin(subgroup_size) subgroup_size: u32,
        @builtin(subgroup_invocation_id) physical_lane: u32,
        @builtin(num_subgroups) num_subgroups: u32) {
    let ballot = subgroupBallot(true);
    // Reuse the not-yet-loaded query storage for one topology word per subgroup.
    // Every invocation reaches the barriers before the uniform replay decision.
    let full = subgroup_size == 32u && ballot.x == 0xffffffffu &&
        ballot.y == 0u && ballot.z == 0u && ballot.w == 0u;
    if (subgroupElect()) { queries[head_local] = select(1.0, 0.0, full); }
    workgroupBarrier();
    if (local_x == 0u) {
        var invalid = u32(num_subgroups != HEADS);
        for (var i = 0u; i < num_subgroups; i += 1u) { invalid |= u32(queries[i] != 0.0); }
        block_states = vec2<u32>(invalid, 0u);
    }
    if (workgroupUniformLoad(&block_states).x != 0u) {
        if (local_x == 0u) {
            atomicMax(&replay_dispatch.x, (params.n_heads / HEADS) * params.seq_len_q * params.nwg);
        }
        return;
    }
    var word = 0u;
    while (word < 3u && ballot[word] == 0u) { word += 1u; }
    let first_lane = word * 32u + firstTrailingBit(ballot[word]);
    let lane = physical_lane - first_lane;
    let iwg = wg_id.x % params.nwg;
    let group = wg_id.x / params.nwg;
    let groups_per_batch = params.seq_len_q * (params.n_heads / HEADS);
    let batch = group / groups_per_batch;
    let group_in_batch = group % groups_per_batch;
    let first_head = HEADS * (group_in_batch / params.seq_len_q);
    let query_row = group_in_batch % params.seq_len_q;
    let head = first_head + head_local;
    let kv_head = first_head / params.q_per_kv;
    let k_base = params.offset_k + batch * params.stride_k3 + kv_head * params.stride_k2;
    let v_base = params.offset_v + batch * params.stride_v3 + kv_head * params.stride_v2;
    let query_base = params.offset_q + batch * params.stride_q3 + query_row * params.stride_q1;
    let mask_base = params.offset_mask + (batch % params.mask_ne3) * params.stride_mask3 +
        (first_head % params.mask_ne2) * params.stride_mask2 + query_row * params.seq_len_kv;
    let score_base = head_local * TILE;
    let output_base = head_local * DIM;
    let tx_pv = lane % 4u;
    let ty_pv = lane / 4u;
    // For each subgroup's ty=0 lanes, slot i is original vec_col=4*i+tx.
    // Other lanes keep zero and never store O. The 16 vec4 slots replace the
    // per-head workgroup O without changing the PV reduction tree or K order.
    var output_values: array<vec4<f32>, 16>;
    for (var elem = local_x; elem < HEADS * DIM; elem += 256u) {
        queries[elem] = Q[query_base + (first_head + elem / DIM) * params.stride_q2 + elem % DIM];
    }
    var row_max = FLOAT_MIN;
    var exp_sum = 0.0;
    var q_checked = false;
    var q_can_skip = false;
    let row_blk_base = params.blk_base +
        ((((batch % params.mask_ne3) * params.mask_ne2 + first_head % params.mask_ne2) * params.blk_nblk1)
        + query_row) * params.blk_nblk0;
    let remaining = params.blk_nblk0 - min(params.blk_nblk0, iwg);
    let count = remaining / params.nwg + select(0u, 1u, remaining % params.nwg != 0u);
    for (var chunk = 0u; chunk < count; chunk += 32u) {
        if (local_x == 0u) {
            var live = 0u;
            var masked = 0u;
            for (var bit = 0u; bit < min(32u, count - chunk); bit += 1u) {
                let state = blk[row_blk_base + iwg + (chunk + bit) * params.nwg];
                live |= select(0u, 1u << bit, state != 0u);
                masked |= select(0u, 1u << bit, state != 2u);
            }
            block_states = vec2<u32>(live, masked);
        }
        let states = workgroupUniformLoad(&block_states);
        let dense_mixed = countOneBits(states.x & states.y) >= 4u;
        if (dense_mixed && !q_checked) {
            var q_abs_bits = 0u;
            for (var column = lane; column < DIM; column += 32u) {
                q_abs_bits = max(q_abs_bits, bitcast<u32>(queries[output_base + column]) & 0x7fffffffu);
            }
            q_can_skip = subgroupAll(q_abs_bits <= 0x71800000u) &&
                params.scale > 0.0 && params.scale <= 1.0 && params.max_bias == 0.0 && params.logit_softcap == 0.0;
            q_checked = true;
        }
        var live = states.x;
        while (live != 0u) {
            let bit = firstTrailingBit(live);
            live &= live - 1u;
            let kv_tile = (iwg + (chunk + bit) * params.nwg) * TILE;
            let kv_count = min(TILE, params.seq_len_kv - kv_tile);
            let apply_mask = (states.y & (1u << bit)) != 0u;
            for (var elem = local_x; elem < HEADS * TILE; elem += 256u) {
                probabilities[elem] = 0.0;
            }
            if (local_x < TILE && apply_mask) {
                masks[local_x] = select(0.0, f32(mask[mask_base + kv_tile + local_x]), local_x < kv_count);
            }
            for (var packet = local_x; packet < kv_count * CHUNKS; packet += 256u) {
                let row = packet / CHUNKS;
                let col = packet % CHUNKS;
                let words = bitcast<vec2<u32>>(K[(k_base + (kv_tile + row) * params.stride_k1 + col * 4u) >> 2u]);
                kv_bits[row * ROW_WORDS + col * 2u] = words.x;
                kv_bits[row * ROW_WORDS + col * 2u + 1u] = words.y;
            }
            workgroupBarrier();

            let tx = lane % 4u;
            let ty = lane / 4u;
            for (var base = 0u; base < TILE; base += 32u / 4u) {
                let row = base + ty;
                var partial = 0.0;
                let check_bits = row < kv_count && apply_mask && dense_mixed && q_can_skip &&
                    bitcast<u32>(masks[row]) == 0xff800000u;
                var nonfinite = vec2<u32>(0u);
                if (check_bits) {
                    for (var column = tx; column < CHUNKS; column += 4u) {
                        let at = row * ROW_WORDS + column * 2u;
                        let words = vec2<u32>(kv_bits[at], kv_bits[at + 1u]);
                        let exponents = words & vec2<u32>(0x7c007c00u);
                        nonfinite |= (exponents + vec2<u32>(0x04000400u)) & vec2<u32>(0x80008000u);
                    }
                }
                let flag = select(0u, 1u, any(nonfinite != vec2<u32>(0u)));
                let pair = flag | subgroupShuffle(flag, first_lane + (lane ^ 1u));
                let stripe = pair | subgroupShuffle(pair, first_lane + (lane ^ 2u));
                let need_dot = row < kv_count && (!check_bits || stripe != 0u);
                if (need_dot) {
                    for (var column = tx; column < CHUNKS; column += 4u) {
                        let q_at = output_base + column * 4u;
                        let q = vec4<f32>(queries[q_at], queries[q_at + 1u], queries[q_at + 2u], queries[q_at + 3u]);
                        partial += dot(q, load_packet(row, column));
                    }
                }
                for (var delta = 2u; delta != 0u; delta >>= 1u) {
                    let peer = subgroupShuffleDown(partial, delta);
                    if (tx < delta) { partial += peer; }
                }
                let reduced = subgroupShuffle(partial, first_lane + 4u * ty);
                if (tx == 0u && row < kv_count) { probabilities[score_base + row] = reduced; }
            }
            workgroupBarrier();

            let stats = softmax(score_base, kv_tile, lane, row_max, exp_sum, apply_mask);
            row_max = stats.x;
            exp_sum = stats.y;
            if (ty_pv == 0u) {
                for (var slot = 0u; slot < 16u; slot += 1u) {
                    output_values[slot] = output_values[slot] * stats.z;
                }
            }
            for (var packet = local_x; packet < kv_count * CHUNKS; packet += 256u) {
                let row = packet / CHUNKS;
                let col = packet % CHUNKS;
                let words = bitcast<vec2<u32>>(V[(v_base + (kv_tile + row) * params.stride_v1 + col * 4u) >> 2u]);
                kv_bits[row * ROW_WORDS + col * 2u] = words.x;
                kv_bits[row * ROW_WORDS + col * 2u + 1u] = words.y;
            }
            workgroupBarrier();

            let ne_threads = 32u / 4u;
            let nl_threads = 4u;
            for (var column = tx_pv; column < CHUNKS; column += nl_threads) {
                var lo = vec4<f32>(0.0);
                for (var cc = 0u; cc * ne_threads < TILE; cc += 1u) {
                    let row = cc * ne_threads + ty_pv;
                    if (row >= kv_count) { continue; }
                    lo += probabilities[score_base + row] * load_packet(row, column);
                }
                var x = lo.x;
                var y = lo.y;
                var z = lo.z;
                var w = lo.w;
                for (var delta = ne_threads >> 1u; delta != 0u; delta >>= 1u) {
                    let shx = subgroupShuffleDown(x, delta * nl_threads);
                    let shy = subgroupShuffleDown(y, delta * nl_threads);
                    let shz = subgroupShuffleDown(z, delta * nl_threads);
                    let shw = subgroupShuffleDown(w, delta * nl_threads);
                    if (ty_pv < delta) { x += shx; y += shy; z += shz; w += shw; }
                }
                if (ty_pv == 0u) {
                    let slot = column / nl_threads;
                    output_values[slot] = output_values[slot] + vec4<f32>(x, y, z, w);
                }
            }
            workgroupBarrier();
        }
    }
    let rid = batch * params.n_heads * params.seq_len_q + head * params.seq_len_q + query_row;
    let data_base = params.tmp_data_base + rid * (DIM * params.nwg) + iwg * DIM;
    let stats_base = params.tmp_stats_base + rid * (2u * params.nwg) + 2u * iwg;
    if (params.nwg == 1u) {
        let scale = select(0.0, 1.0 / exp_sum, exp_sum != 0.0);
        let base = params.offset_dst + batch * (DIM * params.n_heads * params.seq_len_q) +
            query_row * DIM * params.n_heads + head * DIM;
        if (ty_pv == 0u) {
            for (var slot = 0u; slot < 16u; slot += 1u) {
                let column = (slot * 4u + tx_pv) * 4u;
                dst[(base + column) >> 2u] = output_values[slot] * scale;
            }
        }
        return;
    }
    if (ty_pv == 0u) {
        for (var slot = 0u; slot < 16u; slot += 1u) {
            let column = (slot * 4u + tx_pv) * 4u;
            tmp[data_base + column] = output_values[slot].x;
            tmp[data_base + column + 1u] = output_values[slot].y;
            tmp[data_base + column + 2u] = output_values[slot].z;
            tmp[data_base + column + 3u] = output_values[slot].w;
        }
    }
    if (lane == 0u) { tmp[stats_base] = exp_sum; tmp[stats_base + 1u] = row_max; }
}
