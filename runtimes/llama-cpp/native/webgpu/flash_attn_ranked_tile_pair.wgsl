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
    index_bitmap_offset: u32,
    index_list_offset: u32,
    index_finite_offset: u32,
    index_tiles: u32,
    index_list_stride: u32,

};

@group(0) @binding(0) var<storage, read_write> Q: array<f32>;
@group(0) @binding(1) var<storage, read_write> K: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> V: array<vec4<f16>>;

@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

@group(0) @binding(4) var<storage, read_write> index_aux: array<u32>;
@group(0) @binding(6) var<uniform> params: Params;

// Process two heads over the original four-query ranked list. Unsupported topology replays the indexed path.
struct FallbackDispatch {
    x: atomic<u32>,
    y: u32,
    z: u32,
};
@group(0) @binding(5) var<storage, read_write> fallback_dispatch: FallbackDispatch;

const GROUPS: u32 = 2u;
const LANES: u32 = BICORE_QSA_PREFILL_PAIRED_WIDTH;
const THREADS: u32 = GROUPS * LANES * 4u;
const QUERIES: u32 = 4u;
const DIMENSIONS: u32 = 256u;
const VECTOR_CHUNKS: u32 = DIMENSIONS / 4u;
const TILE_ROWS: u32 = 54u;
const PHYSICAL_ROWS: u32 = 27u;
const SCORE_REGISTERS: u32 = (TILE_ROWS + LANES - 1u) / LANES;
const OUTPUT_REGISTERS: u32 = VECTOR_CHUNKS / LANES;

var<workgroup> kv_shared: array<f16, PHYSICAL_ROWS * (DIMENSIONS + 2u)>;
var<workgroup> q_shared: array<f32, GROUPS * QUERIES * DIMENSIONS>;
var<workgroup> p_shared: array<f16, GROUPS * QUERIES * TILE_ROWS>;
var<workgroup> indexed_tile: vec3<u32>;
var<workgroup> index_count: u32;
var<workgroup> head_risk: array<atomic<u32>, GROUPS>;

fn is_live(bits: vec2<u32>, row: u32) -> bool {
    return (bits[row / 32u] & (1u << (row % 32u))) != 0u;
}

fn full_bits(rows: u32) -> vec2<u32> {
    let low = min(rows, 32u);
    let high = rows - low;
    var full = vec2<u32>(0u);
    if (low != 0u) { full.x = 0xffffffffu >> (32u - low); }
    if (high != 0u) { full.y = 0xffffffffu >> (32u - high); }
    return full;
}

fn input_vec(base: u32, row: u32, col: u32, is_key: bool) -> vec4<f16> {
    if (is_key) {
        return K[(base + row * params.stride_k1 + col) >> 2u];
    }
    return V[(base + row * params.stride_v1 + col) >> 2u];
}

fn place_vec(index: u32, values: vec4<f16>, is_key: bool) {
    let row = index / VECTOR_CHUNKS;
    let col = (index % VECTOR_CHUNKS) * 4u;
    let offset = row * select(DIMENSIONS, DIMENSIONS + 2u, is_key) + col;
    kv_shared[offset] = values.x;
    kv_shared[offset + 1u] = values.y;
    kv_shared[offset + 2u] = values.z;
    kv_shared[offset + 3u] = values.w;
}

// The common rank/finite passes publish the exact mask and F16 tile before us.
// Each half is loaded once, after the previous half has been consumed.
fn stage_half(tid: u32, tile_start: u32, first: u32, count: u32, base: u32,
              is_key: bool, live_union: vec2<u32>, all_rows: bool) {
    for (var index = tid; index < count * VECTOR_CHUNKS; index += THREADS) {
        let row = first + index / VECTOR_CHUNKS;
        if (all_rows || is_live(live_union, row)) {
            let values = input_vec(base, tile_start + row, (index % VECTOR_CHUNKS) * 4u, is_key);
            place_vec(index, values, is_key);
        }
    }
}

fn any_head_risk() -> bool {
    return (atomicLoad(&head_risk[0]) | atomicLoad(&head_risk[1])) != 0u;
}

fn restores_zero(value: vec4<f32>) -> bool {
    let bits = bitcast<vec4<u32>>(value);
    let magnitude = bits & vec4<u32>(0x7fffffffu);
    return any(bits == vec4<u32>(0x80000000u)) ||
        any(magnitude - vec4<u32>(1u) < vec4<u32>(0x007fffffu));
}

fn key_dot(q_base: u32, physical_row: u32) -> f32 {
    var dot_val = 0.0;
    for (var chunk = 0u; chunk < VECTOR_CHUNKS; chunk += 1u) {
        let q_off = q_base + chunk * 4u;
        let qv = vec4<f32>(
            q_shared[q_off],
            q_shared[q_off + 1u],
            q_shared[q_off + 2u],
            q_shared[q_off + 3u]);
        let kv_off = physical_row * (DIMENSIONS + 2u) + chunk * 4u;
        let kv = vec4<f16>(
            kv_shared[kv_off],
            kv_shared[kv_off + 1u],
            kv_shared[kv_off + 2u],
            kv_shared[kv_off + 3u]);
        dot_val += dot(vec4<f32>(qv), vec4<f32>(kv));
    }
    return dot_val;
}

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(local_invocation_index) tid: u32,
        @builtin(subgroup_id) subgroup_id: u32,
        @builtin(subgroup_size) subgroup_size: u32,
        @builtin(num_subgroups) num_subgroups: u32,
        @builtin(subgroup_invocation_id) lane: u32) {
    // A workgroup whose reported width times actual group count equals all
    // original invocations has no unused subgroup slots at this uniform point.
    if (subgroup_size != LANES || num_subgroups * subgroup_size != THREADS) {
        let ordinary_grid = ((params.seq_len_q + 3u) / 4u) * params.n_heads;
        if (tid == 0u) { atomicMax(&fallback_dispatch.x, ordinary_grid); }
        return;
    }
    let groups_per_head_pair = (params.seq_len_q + QUERIES - 1u) / QUERIES;
    let groups_per_batch = groups_per_head_pair * (params.n_heads / GROUPS);
    let batch_idx = wg_id.x / groups_per_batch;
    let in_batch = wg_id.x % groups_per_batch;
    let first_head = (in_batch / groups_per_head_pair) * GROUPS;
    let q_start = (in_batch % groups_per_head_pair) * QUERIES;
    let pair_head = subgroup_id / QUERIES;
    let query_slot = subgroup_id % QUERIES;
    let query = q_start + query_slot;
    let row_active = pair_head < GROUPS && query < params.seq_len_q;
    // In the single-head control extra subgroups help stage, but never own a query.
    let owner = min(pair_head, GROUPS - 1u);
    let head_idx = first_head + owner;
    let kv_head = first_head / params.q_per_kv;
    let k_base = params.offset_k + batch_idx * params.stride_k3 + kv_head * params.stride_k2;
    let v_base = params.offset_v + batch_idx * params.stride_v3 + kv_head * params.stride_v2;
    let rank_list = params.index_list_offset + (in_batch % groups_per_head_pair) * params.index_list_stride;
    // The selector sends zero paired workgroups for unsupported masks.
    if (tid == 0u) { index_count = index_aux[rank_list]; }
    let num_tiles = workgroupUniformLoad(&index_count);
    let dst_row_stride = DIMENSIONS * params.n_heads;
    let dst_batch_stride = dst_row_stride * params.seq_len_q;
    let dst_row = params.offset_dst + batch_idx * dst_batch_stride +
                  query * dst_row_stride + head_idx * DIMENSIONS;
    let q_base = (owner * QUERIES + query_slot) * DIMENSIONS;
    let p_base = (owner * QUERIES + query_slot) * TILE_ROWS;
    for (var index = tid; index < GROUPS * QUERIES * DIMENSIONS; index += THREADS) {
        let q_row = index / DIMENSIONS;
        let q_index = q_start + q_row % QUERIES;
        let q_head = first_head + q_row / QUERIES;
        let col = index % DIMENSIONS;
        var staged_q = 0.0;
        if (q_index < params.seq_len_q) {
            let global_offset = params.offset_q + batch_idx * params.stride_q3 +
                                q_head * params.stride_q2 + q_index * params.stride_q1;
            staged_q = Q[global_offset + col] * params.scale;
        }
        q_shared[index] = staged_q;
        if ((bitcast<u32>(f32(staged_q)) & 0x7fffffffu) > 0x71800000u) {
            atomicOr(&head_risk[q_row / QUERIES], 1u);
        }
    }
    workgroupBarrier();

    var row_max = FLOAT_MIN;
    var exp_sum = 0.0;
    var out_regs: array<vec4<f32>, OUTPUT_REGISTERS>;
    for (var visit = 0u; visit < num_tiles; visit += 1u) {
        if (tid == 0u) {
            let tile = index_aux[rank_list + 2u + visit];
            var bits = vec2<u32>(0u);
            for (var q = 0u; q < QUERIES; q += 1u) {
                let token = q_start + q;
                if (token < params.seq_len_q) {
                    let at = params.index_bitmap_offset + (token * params.index_tiles + tile) * 2u;
                    bits |= vec2<u32>(index_aux[at], index_aux[at + 1u]);
                }
            }
            let risk = index_aux[params.index_finite_offset + tile];
            if ((risk & ((1u << kv_head) | (1u << (kv_head + 2u)))) != 0u) {
                for (var head = 0u; head < GROUPS; head += 1u) {
                    atomicOr(&head_risk[head], 1u);
                }
            }
            indexed_tile = vec3<u32>(tile, bits);
        }
        let indexed = workgroupUniformLoad(&indexed_tile);
        let tile = indexed.x * TILE_ROWS;
        let kv_count = min(TILE_ROWS, params.seq_len_kv - tile);
        let score_slots = (kv_count + LANES - 1u) / LANES;
        var live = vec2<u32>(0u);
        if (row_active) {
            let at = params.index_bitmap_offset + (query * params.index_tiles + indexed.x) * 2u;
            live = vec2<u32>(index_aux[at], index_aux[at + 1u]);
        }
        var masks: array<f16, SCORE_REGISTERS>;
        for (var slot = 0u; slot < SCORE_REGISTERS; slot += 1u) {
            let row = slot * LANES + lane;
            masks[slot] = bitcast<vec2<f16>>(select(0x0000fc00u, 0u, is_live(live, row))).x;
        }

        let mixed_query = any(live != full_bits(kv_count));
        var scores: array<f32, SCORE_REGISTERS>;
        var local_max = FLOAT_MIN;
        {
            let all_rows = any_head_risk();
            let skip_hidden_qk = mixed_query && atomicLoad(&head_risk[owner]) == 0u;
            for (var first = 0u; first < kv_count; first += PHYSICAL_ROWS) {
                let count = min(PHYSICAL_ROWS, kv_count - first);
                if (first != 0u) { workgroupBarrier(); }
                stage_half(tid, tile, first, count, k_base, true, indexed.yz, all_rows);
                workgroupBarrier();
                if (row_active) {
                    for (var slot = 0u; slot < score_slots; slot += 1u) {
                        let logical_row = lane + slot * LANES;
                        if (logical_row < first || logical_row >= first + count) {
                            continue;
                        }
                        if (skip_hidden_qk && !is_live(live, logical_row)) {
                            scores[slot] = f32(masks[slot]);
                            continue;
                        }
                        var score = key_dot(q_base, logical_row - first);
                        score += 1.0 * f32(masks[slot]);
                        scores[slot] = score;
                        local_max = max(local_max, score);
                    }
                }
            }
        }

        let tile_max = subgroupMax(local_max);
        let new_max = max(row_max, tile_max);
        let cur_exp = exp(row_max - new_max);
        exp_sum *= cur_exp;
        for (var reg = 0u; reg < OUTPUT_REGISTERS; reg += 1u) {
            out_regs[reg] *= cur_exp;
        }
        var local_sum = 0.0;
        for (var slot = 0u; slot < score_slots; slot += 1u) {
            let row = lane + slot * LANES;
            if (row_active && row < kv_count) {
                let p = exp(scores[slot] - new_max);
                p_shared[p_base + row] = f16(p);
                local_sum += p;
            }
        }
        if (row_active) {
            for (var reg = 0u; reg < OUTPUT_REGISTERS; reg += 1u) {
                if (restores_zero(out_regs[reg])) { atomicOr(&head_risk[owner], 1u); }
            }
        }
        // Orders the last K readers, fresh probability and per-head restore flags.
        workgroupBarrier();

        let tile_sum = subgroupAdd(local_sum);
        exp_sum += tile_sum;
        row_max = new_max;
        {
            let all_rows = any_head_risk();
            let skip_hidden_pv = mixed_query && atomicLoad(&head_risk[owner]) == 0u;
            for (var first = 0u; first < kv_count; first += PHYSICAL_ROWS) {
                let count = min(PHYSICAL_ROWS, kv_count - first);
                if (first != 0u) { workgroupBarrier(); }
                stage_half(tid, tile, first, count, v_base, false, indexed.yz, all_rows);
                workgroupBarrier();
                if (row_active) {
                    for (var reg = 0u; reg < OUTPUT_REGISTERS; reg += 1u) {
                        let chunk = lane + reg * LANES;
                        var acc = out_regs[reg];
                        for (var row = 0u; row < count; row += 1u) {
                            let logical_row = row + first;
                            if (skip_hidden_pv && !is_live(live, logical_row)) {
                                continue;
                            }
                            let p = f32(p_shared[p_base + logical_row]);
                            let offset = row * DIMENSIONS + chunk * 4u;
                            let v4 = vec4<f16>(kv_shared[offset], kv_shared[offset + 1u],
                                               kv_shared[offset + 2u], kv_shared[offset + 3u]);
                            acc += p * vec4<f32>(v4);
                        }
                        out_regs[reg] = acc;
                    }
                }
            }
        }
        // The next tile may read or overwrite any location in kv_shared or p_shared.
        workgroupBarrier();
    }

    if (row_active) {
        let inv_exp_sum = select(0.0, 1.0 / exp_sum, exp_sum != 0.0);
        for (var reg = 0u; reg < OUTPUT_REGISTERS; reg += 1u) {
            let chunk = lane + reg * LANES;
            dst[(dst_row + chunk * 4u) >> 2u] = vec4<f32>(out_regs[reg] * inv_exp_sum);
        }
    }
}
